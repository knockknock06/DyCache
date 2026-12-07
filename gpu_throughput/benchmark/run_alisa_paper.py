"""Measure the FP16 ALISA configuration for Fig. 18."""

import argparse
import hashlib
import os
from pathlib import Path
import platform
import shutil
import statistics
import traceback

import torch

from alisa_paper_engine import AlisaEngine, KV_BYTES, METHOD
from athena_runtime import check_exclusive, choose_local_cpu
from gpu_monitor import watch_gpu
from multimodel_registry import FIGURE18, MODELS, ROOT, model_config_hash, model_path
from run_multimodel_baselines import measure, save, source_text


SOURCE_FILES = (
    'alisa_paper_engine.py', 'run_alisa_paper.py', 'multimodel_registry.py',
    'multimodel_engine.py', 'multimodel_kernels.py', 'multimodel_quest.py',
    'multimodel_quest.cu', 'run_multimodel_baselines.py', 'gpu_monitor.py',
    'athena_runtime.py',
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def timed(engine, text, batch, warmup, steps, profile=False, audit=False):
    row = measure(engine, text, METHOD, batch, warmup, steps, profile, audit)
    end = warmup + steps
    cold = engine.study['cpu_to_gpu_kv_bytes'][warmup:end]
    replay = engine.study['recomputed_kv_rows'][warmup:end]
    bytes_per_row = 2 * engine.D * KV_BYTES
    assert all(value % bytes_per_row == 0 for value in cold)
    misses = [cpu // bytes_per_row + restored for cpu, restored in zip(cold, replay, strict=True)]
    assert misses == [batch * engine.L * engine.misses] * steps, (engine.key, misses)
    row.update(
        kv_cache_dtype='float16', kv_cache_quantized=False,
        alisa_phase=engine.phase_number, cpu_kv_prefix_end=engine.host_end,
        recompute_prefix_tokens=engine.recompute_end,
        cpu_kv_offload_fraction=(engine.host_end-engine.recompute_end)/engine.context,
        kv_recompute_fraction=engine.recompute_end/engine.context,
        cpu_to_gpu_kv_bytes_per_step=cold, recomputed_kv_rows_per_step=replay,
        fixed_total_hit_rate=FIGURE18['alisa_gpu_hit_rate'], observed_missing_kv_rows_per_step=misses,
    )
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True, choices=MODELS)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    out = args.out
    config = FIGURE18
    model = config['models'][args.model]
    schedule = {field: model['alisa'][field] for field in (
        'phase', 'resident_tokens', 'cpu_kv_prefix_end', 'recompute_prefix_tokens',
    )}
    batch, context = model['batches']['ours'], config['context']
    if args.smoke:
        batch, context = 1, 1536
        schedule = {'phase': 3, 'resident_tokens': context + config['warmup'] + config['steps'] - 400,
                    'cpu_kv_prefix_end': 400, 'recompute_prefix_tokens': 64}
    gpu = torch.cuda.get_device_properties(0)
    if not args.smoke and gpu.name != 'NVIDIA L40S':
        raise RuntimeError(f'Expected NVIDIA L40S, got {gpu.name}')
    if str(torch.__version__) != config['torch']:
        raise RuntimeError(f"Expected PyTorch {config['torch']}, got {torch.__version__}")
    model_hash = model_config_hash(args.model)
    out.mkdir(parents=True, exist_ok=False)
    check_exclusive()
    watch_gpu(out)
    affinity = choose_local_cpu()
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    torch.manual_seed(20261010)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    memory_fraction = config['memory_budget_gib'] * 2**30 / gpu.total_memory
    torch.cuda.set_per_process_memory_fraction(min(memory_fraction, .97) if args.smoke else memory_fraction)
    text, prompt_source = source_text()
    sources = out/'sources'
    sources.mkdir()
    for name in SOURCE_FILES:
        shutil.copy2(ROOT/name, sources/name)
    provenance = {
        'complete': False, 'actual_gpu_measurement': True, 'smoke_only': args.smoke,
        'model_key': args.model, 'model_label': MODELS[args.model]['label'],
        'model_path': str(model_path(args.model)), 'model_config_sha256': model_hash,
        'host': platform.node(), 'gpu_name': gpu.name, 'gpu_uuid': os.environ['CUDA_VISIBLE_DEVICES'],
        'cpu_affinity': affinity, 'torch': str(torch.__version__), 'cuda': torch.version.cuda,
        'prompt_source': prompt_source, 'batch': batch, 'context': context, 'budget': config['budget'],
        'method': METHOD, 'kv_cache_dtype': 'float16', 'kv_cache_quantized': False,
        'memory_budget_gib': config['memory_budget_gib'],
        'fixed_total_hit_rate': config['alisa_gpu_hit_rate'],
        'fixed_global_hit_rate': 2 * config['alisa_gpu_hit_rate'] - 1,
        'source_hashes': {path.name: sha(path) for path in sources.iterdir()},
    }
    save(out/'provenance.json', provenance)
    save(out/'schedule.json', schedule)
    try:
        engine = AlisaEngine(args.model, context, config['budget'], schedule)
        validation = timed(engine, text, 1, 0, 3 if args.smoke else 20, audit=True)
        save(out/'validation.json', validation)
        print('VALIDATION_OK', args.model, flush=True)
        if not args.smoke:
            rates = []
            for repeat in range(1, config['repeats'] + 1):
                row = timed(engine, text, batch, config['warmup'], config['steps'])
                if row['prompt_sha256'] != model['alisa']['prompt_sha256']:
                    raise RuntimeError('Measured prompt differs from the Fig. 18 input')
                save(out/f'run{repeat}.json', row)
                rates.append(row['tokens_s'])
                print('THROUGHPUT', args.model, repeat, row['tokens_s'], flush=True)
            save(out/'profile.json', timed(engine, text, batch, 8, 16, profile=True))
            print('MEDIAN', args.model, statistics.median(rates), flush=True)
        check_exclusive()
        provenance.update(complete=True)
        save(out/'provenance.json', provenance)
        files = sorted(path for path in out.rglob('*') if path.is_file())
        save(out/'artifact_manifest.json', {str(path.relative_to(out)): sha(path) for path in files})
    except BaseException:
        save(out/'failure.json', {'traceback': traceback.format_exc()})
        raise


if __name__ == '__main__':
    main()
