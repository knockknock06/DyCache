"""Measure ALISA's SWA and scheduling with uncompressed FP16 KV on Fig. 18."""
import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import shutil
import statistics
import time
import traceback

import torch

from alisa_paper_engine import AlisaEngine, KV_BYTES, METHOD
from gpu_monitor import watch_gpu
from multimodel_registry import MODELS, ROOT, model_path
from run_gqa_all_sparse import choose_local_cpu
from run_multimodel_baselines import measure, measurement_lock, save, source_text
from suite_fixed60_e2e import check_exclusive

ORIGINAL = ROOT/'results'/'multimodel_baselines'/'suite1'
NATURAL = ROOT/'results'/'alisa_paper'/'fp16_suite'
CAP_GIB = 43.5
SOURCE_FILES = (
    'alisa_paper_engine.py', 'run_alisa_paper.py', 'multimodel_registry.py',
    'multimodel_engine.py', 'multimodel_kernels.py', 'multimodel_quest.py',
    'multimodel_quest.cu', 'run_multimodel_baselines.py', 'gpu_monitor.py',
    'run_gqa_all_sparse.py', 'suite_fixed60_e2e.py',
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def release_after_oom(engine):
    engine.release()
    gc.collect()
    torch.cuda.empty_cache()


def timed(engine, text, batch, warmup=16, steps=64, profile=False, audit=False):
    row = measure(engine, text, METHOD, batch, warmup, steps, profile, audit)
    start = warmup
    end = start+steps
    row.update(
        kv_cache_dtype='float16',
        kv_cache_quantized=False,
        alisa_phase=engine.phase_number,
        cpu_kv_prefix_end=engine.host_end,
        recompute_prefix_tokens=engine.recompute_end,
        cpu_kv_offload_fraction=(engine.host_end-engine.recompute_end)/engine.context,
        kv_recompute_fraction=engine.recompute_end/engine.context,
        cpu_to_gpu_kv_bytes_per_step=engine.study['cpu_to_gpu_kv_bytes'][start:end],
        recomputed_kv_rows_per_step=engine.study['recomputed_kv_rows'][start:end],
    )
    if engine.fixed_75_hit:
        rows_per_step = batch*engine.L*(engine.budget//4)
        bytes_per_row = 2*engine.D*KV_BYTES
        misses = [cpu // bytes_per_row + replay for cpu, replay in zip(
            row['cpu_to_gpu_kv_bytes_per_step'], row['recomputed_kv_rows_per_step'], strict=True)]
        assert misses == [rows_per_step]*steps, (engine.key, misses, rows_per_step)
        row.update(fixed_total_hit_rate=0.75, observed_missing_kv_rows_per_step=misses)
    return row


def place(engine, host_end, recompute_end=0):
    engine.host_end = host_end
    engine.recompute_end = recompute_end
    engine.phase_number = 3 if recompute_end else 2 if host_end else 1


@torch.inference_mode()
def calibrate(engine, text, batch, trials):
    """Time offload and prefix replay pilots from the same real prefill state."""
    engine.activate(METHOD)
    engine.allocate(METHOD, batch)
    prompts = engine.prompts(text, batch)
    initial_tokens = engine.prefill(prompts)
    initial_scores = engine.scores.clone()
    host_end = engine.host_end
    local = engine.context+engine.max_steps-host_end
    warmup, steps = 4, 8
    pilots = []
    for prefix in sorted({0, *(min(host_end, n) for n in (64, 128, 256))}):
        place(engine, host_end, prefix)
        engine.replay_ids = prompts[:, :prefix].cuda()
        engine.scores.copy_(initial_scores)
        engine.reset_study()
        tokens = initial_tokens
        elapsed = []
        trial = {'phase': engine.phase_number, 'resident_tokens': local,
                 'recompute_prefix_tokens': prefix}
        try:
            with measurement_lock(True):
                for step in range(warmup+steps):
                    torch.cuda.synchronize()
                    begin = time.perf_counter()
                    tokens = engine.decode(tokens, step)
                    torch.cuda.synchronize()
                    if step >= warmup:
                        elapsed.append(time.perf_counter()-begin)
                    assert torch.isfinite(engine.last_logits).all().item()
        except torch.cuda.OutOfMemoryError as error:
            trial.update(status='oom', reason=str(error))
        else:
            latency = statistics.mean(elapsed)*1000
            trial.update(status='pilot', mean_itl_ms=latency, warmup=warmup, steps=steps,
                         cpu_to_gpu_kv_bytes_per_step=engine.study['cpu_to_gpu_kv_bytes'][warmup:warmup+steps],
                         recomputed_kv_rows_per_step=engine.study['recomputed_kv_rows'][warmup:warmup+steps])
            pilots.append((latency, prefix))
            print('PILOT', engine.key, engine.phase_number, prefix, round(latency, 3), 'ms', flush=True)
        trials.append(trial)
    engine.release()
    check_exclusive()
    return [prefix for _, prefix in sorted(pilots)]


def plan_and_measure(engine, text, batch, out):
    # The complete target run proves Phase I capacity if it succeeds.
    trials = []
    try:
        row = timed(engine, text, batch)
    except torch.cuda.OutOfMemoryError as error:
        trials.append({'phase': 1, 'status': 'oom', 'reason': str(error)})
    else:
        trials.append({'phase': 1, 'status': 'complete',
                       'peak_reserved_gib': row['peak_reserved_gib']})
        save(out/'schedule.json', {'trials': trials, 'phase': 1})
        return row
    release_after_oom(engine)

    # Use remaining memory after weights and all fixed SWA state for history.
    resident_bytes_per_position = batch*engine.L*2*engine.D*KV_BYTES
    history = engine.context+engine.max_steps
    score_bytes = batch*engine.L*(4*history+2*engine.context*engine.max_steps)
    staging_bytes = 2*batch*engine.budget*2*engine.D*KV_BYTES
    free_bytes = CAP_GIB*2**30-torch.cuda.memory_allocated()-score_bytes-staging_bytes-1.5*2**30
    minimum_local = engine.window+engine.max_steps
    local = max(minimum_local, min(history-1, int(free_bytes/resident_bytes_per_position)))
    while True:
        place(engine, history-local)
        try:
            pilots = calibrate(engine, text, batch, trials)
        except torch.cuda.OutOfMemoryError as error:
            trials.append({'phase': 2, 'status': 'oom', 'resident_tokens': local,
                           'reason': str(error)})
        else:
            if pilots:
                break
        release_after_oom(engine)
        if local == minimum_local:
            raise RuntimeError('Minimum GPU-local window exceeded the original memory budget')
        local = max(minimum_local, local-512)

    host_end = engine.host_end
    for prefix in pilots:
        place(engine, host_end, prefix)
        try:
            row = timed(engine, text, batch)
        except torch.cuda.OutOfMemoryError as error:
            trials.append({'phase': engine.phase_number, 'status': 'oom during full run',
                           'recompute_prefix_tokens': prefix, 'reason': str(error)})
            release_after_oom(engine)
        else:
            save(out/'schedule.json', {'phase': engine.phase_number, 'resident_tokens': local,
                                      'cpu_kv_prefix_end': host_end, 'recompute_prefix_tokens': prefix,
                                      'trials': trials})
            return row
    raise RuntimeError('All offloaded schedule candidates exceeded the original memory budget')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True, choices=MODELS)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--smoke-phase', type=int, choices=(1, 2, 3), default=1)
    parser.add_argument('--fixed-75-hit', action='store_true',
                        help='Select equal numbers of GPU-resident and missing global KV rows')
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    check_exclusive()
    watch_gpu(out)
    affinity = choose_local_cpu()
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    torch.manual_seed(20261010)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    gpu = torch.cuda.get_device_properties(0)
    if not args.smoke and 'L40S' not in gpu.name:
        raise RuntimeError(f'Expected the Fig. 18 GPU, got {gpu.name}')
    memory_fraction = CAP_GIB*2**30/gpu.total_memory
    torch.cuda.set_per_process_memory_fraction(min(memory_fraction, .97) if args.smoke else memory_fraction)
    text, prompt_source = source_text()
    original = ORIGINAL/args.model
    old_runs = [read(original/'alisa'/f'run{i}.json') for i in (1, 2, 3)]
    original_provenance = read(original/'provenance.json')
    model_hash = sha(model_path(args.model)/'config.json')
    if model_hash != original_provenance['model_config_sha256']:
        raise RuntimeError('The configured checkpoint differs from the original Fig. 18 checkpoint')
    if str(torch.__version__) != original_provenance['torch']:
        raise RuntimeError('The active PyTorch build differs from the original Fig. 18 environment')
    batch = 1 if args.smoke else old_runs[0]['batch']
    context = 1536 if args.smoke else old_runs[0]['context']
    budget = old_runs[0]['budget']
    base_schedule = None
    if args.fixed_75_hit and not args.smoke:
        schedule_path = NATURAL/args.model/'schedule.json'
        base_schedule = read(schedule_path)
        if base_schedule['phase'] not in (2, 3):
            raise ValueError('The natural schedule has no nonresident tier')
    sources = out/'sources'
    sources.mkdir()
    for name in SOURCE_FILES:
        shutil.copy2(ROOT/name, sources/name)
    provenance = {
        'complete': False, 'actual_gpu_measurement': True, 'smoke_only': args.smoke,
        'model_key': args.model, 'model_label': MODELS[args.model]['label'],
        'model_path': str(model_path(args.model)), 'model_config_sha256': model_hash,
        'original_provenance_sha256': sha(original/'provenance.json'),
        'host': platform.node(), 'gpu_name': gpu.name, 'gpu_uuid': os.environ['CUDA_VISIBLE_DEVICES'],
        'cpu_affinity': affinity, 'torch': str(torch.__version__), 'cuda': torch.version.cuda,
        'prompt_source': prompt_source, 'batch': batch, 'context': context, 'budget': budget,
        'method': METHOD, 'kv_cache_dtype': 'float16', 'kv_cache_quantized': False,
        'memory_budget_gib': CAP_GIB, 'paper': 'https://arxiv.org/html/2403.17312v1',
        'source_hashes': {path.name: sha(path) for path in sources.iterdir()},
    }
    if args.fixed_75_hit:
        provenance.update(fixed_total_hit_rate=.75, fixed_global_hit_rate=.50)
        if base_schedule is not None:
            provenance['natural_schedule_sha256'] = sha(schedule_path)
    save(out/'provenance.json', provenance)
    try:
        engine = AlisaEngine(args.model, context, budget, fixed_75_hit=args.fixed_75_hit)
        if base_schedule is not None:
            place(engine, base_schedule['cpu_kv_prefix_end'], base_schedule['recompute_prefix_tokens'])
            save(out/'schedule.json', {key: base_schedule[key] for key in (
                'phase', 'resident_tokens', 'cpu_kv_prefix_end', 'recompute_prefix_tokens')}
                | {'natural_schedule_sha256': provenance['natural_schedule_sha256']})
        if args.smoke:
            if args.smoke_phase > 1 or args.fixed_75_hit:
                place(engine, 400, 64 if args.smoke_phase == 3 else 0)
            save(out/'validation.json', timed(engine, text, batch, 0, 3, audit=True))
            print('SMOKE_OK', args.model, args.smoke_phase, flush=True)
        else:
            validation = timed(engine, text, 1, 0, 20, audit=True)
            save(out/'validation.json', validation)
            print('VALIDATION_OK', args.model, flush=True)
            for repeat in (1, 2, 3):
                row = (plan_and_measure(engine, text, batch, out) if repeat == 1 and base_schedule is None
                       else timed(engine, text, batch))
                if any(row[key] != old_runs[repeat-1][key]
                       for key in ('batch', 'context', 'budget', 'warmup', 'steps', 'prompt_sha256')):
                    raise RuntimeError('Measured run does not match the Fig. 18 protocol')
                rate = batch*row['steps']/sum(row['decode_step_seconds'])
                assert math.isclose(row['tokens_s'], rate)
                save(out/f'run{repeat}.json', row)
                print('THROUGHPUT', args.model, repeat, row['alisa_phase'], rate, flush=True)
            save(out/'profile.json', timed(engine, text, batch, 8, 16, profile=True))
        check_exclusive()
        provenance.update(complete=True)
        save(out/'provenance.json', provenance)
        files = [path for path in out.rglob('*') if path.is_file()]
        save(out/'artifact_manifest.json', {str(path.relative_to(out)): sha(path) for path in files})
        if not args.smoke:
            runs = [read(out/f'run{i}.json') for i in (1, 2, 3)]
            print('MEDIAN', args.model, statistics.median(r['tokens_s'] for r in runs), flush=True)
    except BaseException:
        save(out/'failure.json', {'traceback': traceback.format_exc()})
        raise


if __name__ == '__main__':
    main()
