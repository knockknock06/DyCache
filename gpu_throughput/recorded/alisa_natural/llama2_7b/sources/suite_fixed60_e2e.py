"""Run all fixed60 experiments in one GPU process, with a common CPU affinity."""
import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import time
import traceback
import torch
from fixed60_e2e import FixedEngine
from run_fixed60_e2e import breakdown
from run import ROOT, MODEL, write, gpu_state, run_batch, validate


def check_exclusive():
    device = os.environ['CUDA_VISIBLE_DEVICES']
    output = subprocess.check_output(['nvidia-smi', '-i', device,
        '--query-compute-apps=pid', '--format=csv,noheader,nounits'], text=True)
    foreign = [int(s.strip()) for s in output.splitlines() if s.strip().isdigit() and int(s.strip()) != os.getpid()]
    if foreign:
        raise RuntimeError(f'Other processes appeared on {device}: {foreign}; stop our experiment.')


def checked_batch(*args):
    check_exclusive()
    result = run_batch(*args)
    check_exclusive()
    return result


def choose_cpu():
    def snapshot():
        rows = {}
        for line in Path('/proc/stat').read_text().splitlines():
            key, *values = line.split()
            if key.startswith('cpu') and key[3:].isdigit():
                v = list(map(int, values))
                rows[int(key[3:])] = (sum(v[:8]), v[3]+v[4])
        return rows
    a = snapshot()
    time.sleep(.25)
    z = snapshot()
    allowed = sorted(os.sched_getaffinity(0))
    candidates = allowed[len(allowed)//2:]
    busy = {c: 1-(z[c][1]-a[c][1])/max(1,z[c][0]-a[c][0]) for c in candidates}
    cpu = min(candidates, key=lambda c: (busy[c], -c))
    os.sched_setaffinity(0, {cpu})
    return {"cpu": cpu, "sampled_busy_fraction": busy[cpu]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    source_dir = args.out/'sources'
    source_dir.mkdir()
    names = ['fixed60_e2e.py', 'run_fixed60_e2e.py', 'suite_fixed60_e2e.py', 'engine.py', 'run.py', 'cache.py', 'quest_backend.py']
    for name in names: shutil.copy2(ROOT/name, source_dir/name)
    provenance = {"host": platform.node(), "gpu_before": gpu_state(), "torch": torch.__version__,
                  "cuda": torch.version.cuda, "model": MODEL, "dtype": "float16", "budget_gib": 43.5,
                  "context": 15360, "attention_budget": 1024, "warmup": 16, "steps": 64,
                  "cuda_visible_devices": os.getenv('CUDA_VISIBLE_DEVICES'),
                  "cpu_affinity": choose_cpu(),
                  "scope": "Complete eager decoder, controlled static 60-row restoration access pattern, identical constrained attention selection for both methods. No natural miss-rate, migration-policy, or quality claim.",
                  "source_sha256": {n: hashlib.sha256((source_dir/n).read_bytes()).hexdigest() for n in names}}
    write(args.out/'provenance.json', provenance)
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    torch.manual_seed(20261006)
    try:
        check_exclusive()
        torch.cuda.set_per_process_memory_fraction(43.5*2**30/torch.cuda.get_device_properties(0).total_memory)
        engine = FixedEngine(15360, 80, budget=1024)
        text = (ROOT.parent/'codec_probe/data/wikitext_test.txt').read_text()
        folder = args.out/'validation_15k'
        folder.mkdir()
        validate(engine, text, folder, 20)
        check_exclusive()
        gc.collect()
        torch.cuda.empty_cache()
        maximum = {}
        for method in ['fullkv', 'dycache']:
            folder = args.out/(method+'_search')
            folder.mkdir()
            before = torch.cuda.memory_allocated()
            engine.allocate(method, 1)
            per_sequence = torch.cuda.memory_allocated()-before
            engine.release()
            upper = math.floor((43.5*2**30-before)/per_sequence)
            write(folder/'allocation_bound.json', {"base_bytes": before, "per_sequence_bytes": per_sequence,
                    "persistent_batch_upper_bound": upper})
            trials = []
            for batch in range(upper+1, 0, -1):
                try:
                    result = checked_batch(engine, text, method, batch, 16, 64)
                    if method == 'dycache':
                        assert all(len(m['restored_rows']) == 80*30 and set(m['restored_rows']) == {60}
                                   for m in result['cache_metrics'])
                    write(folder/f'batch{batch}.json', result)
                    write(args.out/(method+'_run1.json'), result)
                    trials.append({"batch": batch, "status": "complete"})
                    maximum[method] = batch
                    print('MAXIMUM', method, batch, result['decode_tokens_per_second'], flush=True)
                    break
                except torch.OutOfMemoryError as exc:
                    trials.append({"batch": batch, "status": "oom", "error": str(exc)})
                    exc.__traceback__ = None
                    engine.release()
                    gc.collect()
                    torch.cuda.empty_cache()
                    print('OOM', method, batch, flush=True)
                write(folder/'search.json', trials)
            write(folder/'search.json', trials)
            assert method in maximum
        # Alternate method order to reduce order/thermal drift.
        for repeat in [2, 3]:
            for method in (['dycache', 'fullkv'] if repeat == 2 else ['fullkv', 'dycache']):
                result = checked_batch(engine, text, method, maximum[method], 16, 64)
                write(args.out/f'{method}_run{repeat}.json', result)
                print('THROUGHPUT', method, repeat, result['decode_tokens_per_second'], flush=True)
        for method in ['fullkv', 'dycache']:
            check_exclusive()
            row = breakdown(engine, text, method, maximum[method], 16, 63)
            check_exclusive()
            write(args.out/(method+'_breakdown.json'), row)
            print('BREAKDOWN', method, row['mean_wall_ms'], row['mean_phases_ms'], flush=True)
        provenance['gpu_after'] = gpu_state()
        provenance['complete'] = True
        write(args.out/'provenance.json', provenance)
    except Exception as exc:
        write(args.out/'failure.json', {"error": str(exc), "traceback": traceback.format_exc()})
        raise


if __name__ == '__main__': main()
