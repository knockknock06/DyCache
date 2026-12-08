"""Reproduce the Fig. 18 data table from GPU timing records."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics

from multimodel_registry import FIGURE18, MODELS, METHODS, RECORDED


FIELDS = ('model', 'method', 'batch', 'tokens_s', 'mean_itl_ms', 'normalized_tps')


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def measured(folder, key, method, paths, batch, alisa=None):
    provenance = read(folder/'provenance.json')
    assert provenance['complete'] and provenance['actual_gpu_measurement'] and not provenance['smoke_only'], folder
    assert provenance['model_key'] == key and provenance['gpu_name'] == 'NVIDIA L40S'
    assert provenance['model_config_sha256'] == MODELS[key]['config_sha256']
    context, budget = FIGURE18['context'], FIGURE18['budget']
    warmup, steps = FIGURE18['warmup'], FIGURE18['steps']
    cap = FIGURE18['memory_budget_gib']
    assert (provenance['context'], provenance['budget'], provenance['memory_budget_gib']) == (context, budget, cap)
    assert not (folder/'failure.json').exists() and not (folder/'gpu_watchdog_stop.json').exists()
    records = [read(p) for p in paths]
    for run in records:
        assert run['status'] == 'complete' and run['model'] == key and run['method'] == method
        assert (run['batch'], run['warmup'], run['steps']) == (batch, warmup, steps)
        assert (run['context'], run['budget']) == (context, budget)
        assert run['complete_model_decode'] and not run['prefill_in_throughput']
        assert run['finite_logits_checked_after_timing']
        assert run['prompt_sha256'] == records[0]['prompt_sha256']
        assert max(run['peak_allocated_gib'], run['peak_reserved_gib']) <= cap
        samples = run['decode_step_seconds']
        assert len(samples) == steps and all(sample > 0 for sample in samples)
        assert math.isclose(run['tokens_s'], batch*steps/sum(samples))
        assert math.isclose(run['mean_itl_ms'], statistics.mean(samples)*1000)
        if alisa is not None:
            assert provenance['kv_cache_dtype'] == run['kv_cache_dtype'] == 'float16'
            assert provenance['kv_cache_quantized'] is run['kv_cache_quantized'] is False
            rate = FIGURE18['alisa_gpu_hit_rate']
            assert provenance['fixed_total_hit_rate'] == run['fixed_total_hit_rate'] == rate
            for field in ('cpu_kv_prefix_end', 'recompute_prefix_tokens', 'prompt_sha256'):
                assert run[field] == alisa[field]
            assert run['alisa_phase'] == alisa['phase']
            bytes_per_row = 4*128*run['kv_heads']
            cold = run['cpu_to_gpu_kv_bytes_per_step']
            replay = run['recomputed_kv_rows_per_step']
            assert len(cold) == len(replay) == steps
            assert all(value % bytes_per_row == 0 for value in cold)
            misses = [a//bytes_per_row+b for a,b in zip(cold,replay)]
            expected = round(budget * (1 - rate)) * batch * run['layers']
            assert misses == run['observed_missing_kv_rows_per_step'] == [expected]*steps
    return batch, statistics.median(r['tokens_s'] for r in records), statistics.median(r['mean_itl_ms'] for r in records)


def verify_manifest(folder):
    path = folder/'artifact_manifest.json'
    if path.is_file():
        for name, digest in read(path).items():
            assert sha(folder/name) == digest, (folder, name)


def summarize(baseline, controlled):
    values = {method: [] for method in METHODS}
    rows = []
    for key, spec in MODELS.items():
        base, fixed = baseline/key, controlled/key
        verify_manifest(base)
        verify_manifest(fixed)
        workload = FIGURE18['models'][key]
        batches = workload['batches']
        repeats = range(1, FIGURE18['repeats'] + 1)
        rates = {}
        for method in METHODS:
            if method == 'alisa':
                rates[method] = measured(fixed, key, 'alisa_swa_fp16',
                                         [fixed/f'run{i}.json' for i in repeats], batches['ours'],
                                         alisa=workload['alisa'])
            else:
                rates[method] = measured(base, key, method,
                                         [base/method/f'run{i}.json' for i in repeats], batches[method])
        for method, (batch, throughput, latency) in rates.items():
            normalized = throughput/rates['ours'][1]
            values[method].append(normalized)
            rows.append((spec['label'], method, batch, throughput, latency, normalized))
    medians = {method: statistics.geometric_mean(v) for method,v in values.items()}
    rows.extend(('Geomean', method, '', '', '', medians[method]) for method in METHODS)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, default=RECORDED/'baseline')
    parser.add_argument('--alisa75', type=Path, default=RECORDED/'alisa_style')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--verify-reference', action='store_true')
    args = parser.parse_args()
    if not (args.out or args.verify_reference):
        parser.error('Specify --out or --verify-reference')
    rows = summarize(args.baseline,args.alisa75)
    if args.verify_reference:
        with (RECORDED/'fig18_reference.csv').open(newline='') as handle:
            ref = list(csv.reader(handle))
        assert tuple(ref[0]) == FIELDS and len(ref) == len(rows)+1
        for a,b in zip(rows,ref[1:]):
            assert len(a) == len(b) == len(FIELDS)
            for x,y in zip(a,b):
                if isinstance(x,float):
                    assert math.isclose(x,float(y),rel_tol=1e-12), (a,b)
                else:
                    assert str(x)==y, (a,b)
        print('All 56 bundled Figure 18 rows reproduced from raw timing records.')
    if args.out:
        args.out.parent.mkdir(parents=True,exist_ok=True)
        with args.out.open('x',newline='') as handle:
            writer=csv.writer(handle)
            writer.writerow(FIELDS)
            writer.writerows(rows)
        print(args.out)


if __name__ == '__main__':
    main()
