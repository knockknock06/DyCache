#!/usr/bin/env python3
"""Recompute the paper's Gemmini overhead numbers directly from raw run logs."""
import argparse
import csv
import json
import math
from pathlib import Path
import re

# Package root (this directory).
ROOT = Path(__file__).resolve().parent


# Read a JSON file.
def load(path):
    return json.loads(path.read_text())


# Parse one trace's run.log and return its total, GEMM and non-GEMM (system) cycle counts.
def read_trace(path):
    # Exactly one ALL_PASS summary line and no ALL_FAIL marker.
    text = (path / 'run.log').read_text()
    passed = re.findall(r'^ALL_PASS (.+)$', text, re.M)
    assert len(passed) == 1 and 'ALL_FAIL' not in text, path
    # Per-layer and per-operator cycle lines must be consistent with the summary totals.
    totals = {k: int(v) for k, v in re.findall(r'(\w+)=(\d+)', passed[0])}
    layers = [int(v) for v in re.findall(r'^ALL_LAYER \d+ (\d+)$', text, re.M)]
    operators = re.findall(r'^ALL_OP (\d+) ([0-9 ]+)$', text, re.M)
    assert len(operators) == totals['ops'] and sum(layers) == totals['cycles']
    assert [int(i) for i, _ in operators] == list(range(totals['ops']))
    # GEMM cycles are the first field of each ALL_OP line.
    gemm = sum(int(v.split()[0]) for _, v in operators)
    assert 0 <= gemm <= totals['cycles']
    # The archived result.json must agree with the parsed log.
    recorded = load(path / 'result.json')
    assert recorded['passed'] and recorded['frequency_mhz'] == 700
    assert all(recorded[k] == v for k, v in totals.items())
    return dict(cycles=totals['cycles'], gemm_cycles=gemm,
                system_cycles=totals['cycles'] - gemm, checks=totals['checks'])


# Geometric-mean overheads (in percent) over a list of matched pairs.
def aggregate(pairs):
    def overhead(field):
        return 100 * math.expm1(sum(math.log(p[field]) for p in pairs) / len(pairs))
    return dict(pairs=len(pairs),
                incremental_system_geomean_percent=overhead('system_increment_ratio'),
                total_overhead_geomean_percent=overhead('total_ratio'))


# Pair every Sparse trace with its DyCache counterpart, aggregate overheads, cross-check the archive and write outputs.
def report(raw, output):
    # Load the plan and parse all 176 unique measured traces.
    plan = load(raw / 'source_plan.json')
    traces = {key: read_trace(raw / 'cases' / ('trace_' + key)) for key in plan['cases']}
    assert len(traces) == 176 and len(plan['rows']) == 192
    # Group the 192 logical rows by (family, model, budget, decode step, batch); each group holds one row per method.
    grouped = {}
    for row in plan['rows']:
        key = (row['family'], row['model']['name'], row['source_budget'], row['decode_step'], row['source_batch'])
        group = grouped.setdefault(key, {})
        assert row['method'] not in group
        group[row['method']] = row['measurement_id']
    # Build one matched pair per group: Sparse baseline vs. DyCache ("Ours").
    pairs = []
    for (family, model, budget, step, batch), group in sorted(grouped.items()):
        a, b = (traces[group[m]] for m in ['Full KV Sparse Compute', 'Ours'])
        pairs.append(dict(family=family, model=model, source_budget=budget, decode_step=step, batch=batch,
            sparse_measurement_id=group['Full KV Sparse Compute'], dycache_measurement_id=group['Ours'],
            sparse_layer_us=a['cycles']/700, dycache_layer_us=b['cycles']/700,
            delta_system_us=(b['system_cycles']-a['system_cycles'])/700,
            total_ratio=b['cycles']/a['cycles'],
            system_increment_ratio=1+(b['system_cycles']-a['system_cycles'])/a['cycles']))
    assert len(pairs) == 96 and sum(v['checks'] for v in traces.values()) == 2682240
    # Equal logical-cell weights preserve duplicate-shape model contributions.
    groups = {'all': aggregate(pairs)}
    for field in ['family', 'model', 'source_budget', 'batch']:
        for value in sorted({p[field] for p in pairs}, key=str):
            groups[f'{field}={value}'] = aggregate([p for p in pairs if p[field] == value])
    # Every recomputed aggregate must match the archived aggregates.json to 1e-10.
    archived = load(raw / 'aggregates.json')
    for label, values in groups.items():
        for metric, value in values.items():
            assert math.isclose(value, archived[label][metric], abs_tol=1e-10), (label, metric)
    # Write pairs.csv, aggregates.json and the paper-number comparison table.
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'pairs.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(pairs[0])); writer.writeheader(); writer.writerows(pairs)
    (output / 'aggregates.json').write_text(json.dumps(groups, indent=2)+'\n')
    claims = [dict(metric=metric, paper_percent=claim, raw_percent=groups['all'][metric],
                   matches_rounded=round(groups['all'][metric], 2) == claim)
              for metric, claim in [('incremental_system_geomean_percent', .67), ('total_overhead_geomean_percent', .98)]]
    with (output / 'paper-numbers.csv').open('w', newline='') as f:
        writer=csv.DictWriter(f, fieldnames=list(claims[0])); writer.writeheader(); writer.writerows(claims)
    print('RAW_LOG_REPORT_PASS', json.dumps(groups['all']))


# Command-line entry point.
if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', type=Path, default=ROOT/'dycache/results/system_sweep_700mhz_20261007')
    parser.add_argument('--output', type=Path, required=True)
    args=parser.parse_args()
    report(args.raw.resolve(), args.output.resolve())
