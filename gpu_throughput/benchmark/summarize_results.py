"""Validate raw GPU timings and reproduce the final Fig. 18 data table."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics

from multimodel_registry import MODELS, METHODS, RECORDED


FIELDS = ('model', 'method', 'batch', 'tokens_s', 'mean_itl_ms', 'normalized_tps')


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def measured(folder, key, method, paths, fixed=False):
    provenance = read(folder/'provenance.json')
    assert provenance['complete'] and provenance['actual_gpu_measurement'] and not provenance['smoke_only'], folder
    assert provenance['model_key'] == key and provenance['gpu_name'] == 'NVIDIA L40S'
    assert provenance['model_config_sha256'] == MODELS[key]['config_sha256']
    assert (provenance['context'], provenance['budget'], provenance['memory_budget_gib']) == (15360, 1024, 43.5)
    assert not (folder/'failure.json').exists() and not (folder/'gpu_watchdog_stop.json').exists()
    records = [read(p) for p in paths]
    batch = records[0]['batch']
    for run in records:
        assert run['status'] == 'complete' and run['model'] == key and run['method'] == method
        assert run['batch'] == batch and run['warmup'] == 16 and run['steps'] == 64
        assert (run['context'], run['budget']) == (15360, 1024)
        assert run['complete_model_decode'] and not run['prefill_in_throughput']
        assert run['finite_logits_checked_after_timing']
        assert run['prompt_sha256'] == records[0]['prompt_sha256']
        assert max(run['peak_allocated_gib'], run['peak_reserved_gib']) <= 43.5
        samples = run['decode_step_seconds']
        assert len(samples) == 64 and all(sample > 0 for sample in samples)
        assert math.isclose(run['tokens_s'], batch*64/sum(samples))
        assert math.isclose(run['mean_itl_ms'], statistics.mean(samples)*1000)
        if fixed:
            assert provenance['kv_cache_dtype'] == run['kv_cache_dtype'] == 'float16'
            assert provenance['kv_cache_quantized'] is run['kv_cache_quantized'] is False
            assert provenance['fixed_total_hit_rate'] == run['fixed_total_hit_rate'] == .75
            bytes_per_row = 4*128*run['kv_heads']
            cold = run['cpu_to_gpu_kv_bytes_per_step']
            replay = run['recomputed_kv_rows_per_step']
            assert len(cold) == len(replay) == 64
            assert all(value % bytes_per_row == 0 for value in cold)
            misses = [a//bytes_per_row+b for a,b in zip(cold,replay)]
            assert misses == run['observed_missing_kv_rows_per_step'] == [batch*run['layers']*256]*64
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
        natural_path = RECORDED/'alisa_natural'/key/'schedule.json'
        schedule = read(fixed/'schedule.json')
        original_schedule = read(natural_path)
        assert schedule['natural_schedule_sha256'] == sha(natural_path)
        for field in ('phase','cpu_kv_prefix_end','recompute_prefix_tokens'):
            assert schedule[field] == original_schedule[field], (key, field)
        rates = {}
        for method in METHODS:
            if method == 'alisa':
                rates[method] = measured(fixed, key, 'alisa_swa_fp16',
                                         [fixed/f'run{i}.json' for i in (1,2,3)], fixed=True)
            else:
                rates[method] = measured(base, key, method,
                                         [base/method/f'run{i}.json' for i in (1,2,3)])
        # The fixed-hit ALISA batch is the historical DyCache batch.
        published = read(RECORDED/'baseline'/key/'capacity.json')['ours']['maximum_batch']
        assert rates['alisa'][0] == published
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
    parser.add_argument('--alisa75', type=Path, default=RECORDED/'alisa_hit75')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--verify-reference', action='store_true')
    args = parser.parse_args()
    if not (args.out or args.verify_reference):
        parser.error('Specify --out or --verify-reference')
    rows = summarize(args.baseline,args.alisa75)
    if args.verify_reference:
        with (RECORDED/'figure'/'data.csv').open(newline='') as handle:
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
