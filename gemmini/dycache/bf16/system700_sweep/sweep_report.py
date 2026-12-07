"""Report matched DyCache/Sparse overhead with explicit logical sweep weights."""
import argparse
from collections import defaultdict
import csv
import importlib.util
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def load(path):
    return json.loads(Path(path).read_text())


def read(path):
    with Path(path).open() as stream:
        return list(csv.DictReader(stream))


def write_csv(path, data):
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def aggregate(pairs):
    assert pairs
    total = math.exp(sum(math.log(p['total_ratio']) for p in pairs) / len(pairs)) - 1
    system = math.exp(sum(math.log(p['system_increment_ratio']) for p in pairs) / len(pairs)) - 1
    return dict(pairs=len(pairs), total_overhead_geomean_percent=100 * total,
                incremental_system_geomean_percent=100 * system,
                min_total_overhead_percent=min(p['total_overhead_percent'] for p in pairs),
                max_total_overhead_percent=max(p['total_overhead_percent'] for p in pairs),
                min_incremental_system_percent=min(p['incremental_system_percent'] for p in pairs),
                max_incremental_system_percent=max(p['incremental_system_percent'] for p in pairs),
                negative_system_increment_pairs=sum(p['incremental_system_percent'] < 0 for p in pairs))


def summarize(out):
    out = Path(out).resolve()
    plan = load(out / 'source_plan.json')
    spec = importlib.util.spec_from_file_location('original_system700_report', HERE.parent / 'system700/report.py')
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    validation = original.summarize(out)
    assert validation['passed'] and validation['expected'] == len(plan['cases']) == 176
    traces = {r['name'].removeprefix('trace_'): r for r in read(out / 'summary.csv')}
    write_csv(out / 'traces.csv', list(traces.values()))
    workloads, ledger, grouped = [], [], defaultdict(dict)
    for row in plan['rows']:
        key = row['measurement_id']
        work, trace = plan['cases'][key], traces[key]
        source_model = row['model']
        metadata = dict(workload_id=row['workload_id'], family=row['family'], model=source_model['name'],
            source_budget=row['source_budget'], decode_step=row['decode_step'], batch=row['source_batch'],
            source_context=row['source_context'], source_restore_per_request=row['source_restore'],
            source_capacity_bytes=row['source_capacity_bytes'], source_fits_48gb=row['source_fits_48gb'],
            restore_rule=row['restore_rule'], measurement_id=key)
        workloads.append(dict(**metadata, **{k: v for k, v in trace.items() if k != 'batch'}))
        ledger.append(dict(**metadata, method=row['method'], source_hidden=source_model['hidden_size'],
            scaled_hidden=work['hidden'], hidden_ratio=work['hidden'] / source_model['hidden_size'],
            source_heads=source_model['num_heads'], scaled_heads=work['heads'], scaled_head_dim=work['head_dim'],
            source_ffn=source_model['intermediate_size'], scaled_ffn=work['intermediate'],
            source_layers=source_model['num_layers'], measured_layers=work['layers'],
            scaled_context=work['context'], scaled_budget=work['budget'],
            scaled_restore_per_request=work['restore'], total_restore_rows=work['batch'] * work['restore'],
            kv_projection_m=next(op['m'] for op in work['ops'] if op['name'] == 'kv_proj'),
            array=work['array'], page_tokens=work['page_tokens'], frequency_mhz=work['frequency_mhz'],
            logical_sram_kib=json.dumps(work['sram_kib']), physical_sp_bytes=plan['config']['scratchpad_bytes'],
            physical_acc_bytes=plan['config']['accumulator_bytes'], dma_gbps=plan['config']['dma_gbps'],
            dram_channels=1, dram_tck_ns=.75, host_bytes=work['host_bytes']))
        group = (row['family'], source_model['name'], row['source_budget'], row['decode_step'], row['source_batch'])
        grouped[group][row['method']] = (row, trace)
    assert len(workloads) == len(ledger) == 192 and len(grouped) == 96
    pairs = []
    for (family, model, budget, step, batch), values in grouped.items():
        a, b = values['Full KV Sparse Compute'], values['Ours']
        sparse, ours = a[1], b[1]
        baseline = float(sparse['total_us'])
        delta_system = float(ours['system_us']) - float(sparse['system_us'])
        ratio = float(ours['total_us']) / baseline
        pairs.append(dict(family=family, model=model, source_budget=budget, decode_step=step, batch=batch,
            sparse_measurement_id=a[0]['measurement_id'], dycache_measurement_id=b[0]['measurement_id'],
            sparse_source_fits_48gb=a[0]['source_fits_48gb'], dycache_source_fits_48gb=b[0]['source_fits_48gb'],
            sparse_layer_us=baseline, dycache_layer_us=float(ours['total_us']),
            delta_layer_us=float(ours['total_us']) - baseline,
            delta_inclusive_gemm_us=float(ours['gemm_us']) - float(sparse['gemm_us']),
            delta_system_us=delta_system, delta_hot_gather_us=float(ours['hot_gather_us']) - float(sparse['hot_gather_us']),
            delta_cold_gather_us=float(ours['cold_gather_us']) - float(sparse['cold_gather_us']),
            delta_control_us=float(ours['control_us']) - float(sparse['control_us']),
            total_ratio=ratio, total_overhead_percent=100 * (ratio - 1),
            system_increment_ratio=1 + delta_system / baseline,
            incremental_system_percent=100 * delta_system / baseline))
    write_csv(out / 'workloads.csv', workloads)
    write_csv(out / 'scaling_ledger.csv', ledger)
    write_csv(out / 'pairs.csv', pairs)
    groups = {'all': aggregate(pairs)}
    for field in ['family', 'model', 'source_budget', 'batch']:
        for value in sorted({p[field] for p in pairs}, key=str):
            groups[f'{field}={value}'] = aggregate([p for p in pairs if p[field] == value])
    for family in ['models', 'decode']:
        for budget in [1024, 2048]:
            groups[f'family={family},budget={budget}'] = aggregate([p for p in pairs if p['family'] == family and p['source_budget'] == budget])
        for batch in [1, 2, 4, 8]:
            groups[f'family={family},batch={batch}'] = aggregate([p for p in pairs if p['family'] == family and p['batch'] == batch])
    for step in [512, 1024, 2048, 3072, 4096, 5120, 6144]:
        groups[f'decode_step={step}'] = aggregate([p for p in pairs if p['family'] == 'decode' and p['decode_step'] == step])
        for budget in [1024, 2048]:
            groups[f'family=decode,budget={budget},decode_step={step}'] = aggregate([
                p for p in pairs if p['family'] == 'decode' and p['source_budget'] == budget and p['decode_step'] == step])
    for model in sorted({p['model'] for p in pairs if p['family'] == 'models'}):
        groups[f'family=models,model={model}'] = aggregate([p for p in pairs if p['family'] == 'models' and p['model'] == model])
        for budget in [1024, 2048]:
            groups[f'family=models,model={model},budget={budget}'] = aggregate([
                p for p in pairs if p['family'] == 'models' and p['model'] == model and p['source_budget'] == budget])
    (out / 'aggregates.json').write_text(json.dumps(groups, indent=2) + '\n')
    # Directly reproduce the two earlier anchors with the same actual program.
    old = {r['name']: r for r in read(ROOT / 'results/system_integration_700mhz_20261007/summary.csv')}
    anchors = []
    for pair in pairs:
        if pair['family'] != 'decode' or pair['decode_step'] != 512 or pair['source_budget'] != 1024 or pair['batch'] not in [1, 4]:
            continue
        for slug, method in [('sparse', 'Full KV Sparse Compute'), ('dycache', 'Ours')]:
            row, trace = grouped[('decode', 'Llama2-7B', 1024, 512, pair['batch'])][method]
            before = old[f'{slug}_b{pair["batch"]}_base']
            assert before['operand_sha256'] == trace['operand_sha256']
            assert abs(float(before['total_us']) - float(trace['total_us'])) < 1e-9
            anchors.append(dict(case=f'{slug}_b{pair["batch"]}_base', previous_us=before['total_us'],
                                rerun_us=trace['total_us'], exact_match=True))
    assert len(anchors) == 4
    write_csv(out / 'anchor_reproduction.csv', anchors)
    resources = load(out / 'resources.json')
    validation.update(logical_configurations=192, matched_pairs=96, unique_traces=176,
        sweep_passed=True, exact_anchor_reproductions=4,
        original_source_oom_rows=sum(not r['source_fits_48gb'] for r in plan['rows']),
        full_model_e2e=False, full_dynamic_selector=False,
        aggregation='Equal logical workload-cell weights; geomean of normalized time ratios minus one')
    (out / 'validation.json').write_text(json.dumps(validation, indent=2) + '\n')
    text = ['# 700 MHz multi-model and decode-step system overhead sweep', '',
        'Same 16×16 BF16/FP32 Gemmini/Rocket RTL, logical 64/256/256 KiB buffers, physical 512/256 KiB SP/accumulator,',
        'single-channel DDR4-2666, 21.333 GB/s DMA admission and 32 outstanding requests as the prior 2.0673% batch-4 anchor.',
        'Cold hidden states are device-resident. No host transfers are introduced in this matched DyCache/Sparse sweep.', '',
        '192 logical configurations / 96 pairs / 176 unique RTL executions. Batches: 1, 2, 4, 8. Budgets: 1024, 2048.',
        'Model family: five paper MHA models at source context 15000; decode family: Llama2-7B at all seven source checkpoints.',
        'The two source sweep families are kept separate, not expanded into an invented model×checkpoint Cartesian product.',
        'The user fixes batch; this does not reproduce the paper’s capacity-selected throughput. Original 48-GB feasibility is recorded.',
        'Qwen1.5-7B and Llama2-7B have identical supplied/scaled shapes and share deterministic operator replays.', '',
        '## Geometric means', '',
        '`total = exp(mean(log(T_DyCache / T_Sparse))) - 1`',
        '`added system = exp(mean(log(1 + (S_DyCache - S_Sparse) / T_Sparse))) - 1`, where `S = T - inclusive GEMM`.',
        'Each logical cell has equal weight; the overall combines 40 model-family and 56 decode-family pairs.', '',
        '| Group | Pairs | Added system % | Total overhead % | Total min % | Total max % |',
        '|---|---:|---:|---:|---:|---:|']
    for label, group in groups.items():
        text.append(f'| {label} | {group["pairs"]} | {group["incremental_system_geomean_percent"]:.4f} | {group["total_overhead_geomean_percent"]:.4f} | {group["min_total_overhead_percent"]:.4f} | {group["max_total_overhead_percent"]:.4f} |')
    text += ['', '## Actual scaling', '',
        'See `scaling_ledger.csv` for every source and executed shape, integer rounding, restore rows and fixed hardware parameter.',
        'Heads use ceil(source/16), head dimension is retained, hidden follows heads×head_dim, FFN rounds to a multiple of 16;',
        'context/budget divide by 16, restore uses round(source/16), batch is preserved, and one layer is measured.',
        'Model-family restore uses the supplied default 50 per request for both budgets; decode-family restore uses its supplied checkpoint table.',
        'These are source assumptions, not newly measured model/selector miss traces.', '',
        'Signed differences are retained without clipping. Four pairs have a negative net non-GEMM difference:',
        'their shorter measured hot-gather intervals offset added cold-gather/control costs. These are net timing differences',
        'under the generated physical layouts, not negative intrinsic restoration costs or an isolated per-cause DRAM attribution.', '',
        '## Checks and limitations', '',
        f'Every output checked: {validation["numerical_output_checks"]:,} FP32 values across {len(traces)} executed traces.',
        'The four earlier Sparse/DyCache batch-1/4 anchor layer times reproduce exactly (`anchor_reproduction.csv`).',
        f'CPU affinity: {len(resources["cpu_affinity"])} cores; at most 24 single-threaded workers; peak RSS {resources["peak_rss_bytes"]/1e9:.3f} GB.',
        'Per-process address space is capped at 6 GB; parent plus 24 workers has a conservative 150 GB bound.',
        'Both methods include shared gather and normal DMA costs. Reported added system is their net difference, not all communication.',
        'Gather/DRAM/command costs executed by the replay are included. Complete dynamic selection, promotion/demotion and background refill are not implemented.',
        'RTL executes independent synthetic GEMMs/gathers with NO_ACTIVATION; softmax and nonlinear activation kernels are not executed.',
        'This is synthetic single-layer operator-shape replay, not full model inference, the original 128×128/20-MB/six-channel machine, or physical timing closure.',
        'Do not classify RTL minus SCALE-Sim, overlapping DMA service sums, or GEMM minus EXE as pure communication overhead.']
    (out / 'REPORT.md').write_text('\n'.join(text) + '\n')
    overall = groups['all']
    response = ['# Suggested reviewer response: supplementary scaled system evaluation', '',
        '> We evaluated system integration using a 700 MHz Rocket/Gemmini SoC replay with a 16×16 BF16/FP32 array,',
        '> CPU/RoCC command execution, accelerator DMA, explicit scattered-page gathering and address-dependent DRAMsim3 timing.',
        '> All comparisons retain identical hardware: logical 64/256/256 KiB buffers, physical 512/256 KiB scratchpad/accumulator,',
        '> one 64-bit DDR4-2666 channel, 21.333 GB/s DMA admission and 32 outstanding requests.',
        '> Following the supplied model and decode sweep families, we evaluate five MHA model shapes and seven Llama2-7B',
        '> decode checkpoints, at sparse budgets 1024/2048 and fixed batches 1/2/4/8.',
        '> This produces 96 matched DyCache/Sparse comparisons (192 logical cells, measured with 176 RTL executions).',
        f'> Across these cells, the geometric-mean increase in non-GEMM system intervals is **{overall["incremental_system_geomean_percent"]:.4f}%**',
        f'> of the Sparse layer time. Including restoration computation and its associated memory/command costs, the',
        f'> geometric-mean increase in total layer latency is **{overall["total_overhead_geomean_percent"]:.4f}%**.',
        '> Cold hidden states reside in device DRAM, matching the paper’s MHA path; their gather reads are executed.',
        '> Ordinary DMA and DRAM stalls inside GEMM are included in total latency and are not added a second time.',
        '> These are synthetic single-layer operator replays on scaled hardware, rather than original-size full-model inference.',
        '> The complete dynamic selector, residency transitions and background host refill are outside this replay.', '',
        '## Fixed-batch geometric means', '',
        '| Batch | Matched cells | Added non-GEMM system % | Total layer increase % |',
        '|---:|---:|---:|---:|']
    for batch in [1, 2, 4, 8]:
        g = groups[f'batch={batch}']
        response.append(f'| {batch} | {g["pairs"]} | {g["incremental_system_geomean_percent"]:.4f} | {g["total_overhead_geomean_percent"]:.4f} |')
    response += ['', 'The overall uses equal logical-cell weights (40 model-family and 56 decode-family pairs).',
        'Geomeans are computed on normalized time ratios before subtracting one. Both methods already pay common communication costs.',
        'See `REPORT.md` for separate model/decode families and budgets, and `pairs.csv` for every matched comparison.',
        'The source model sweep supplies a default restore count of 50; the decode sweep supplies checkpoint-dependent counts.',
        'These are source assumptions, not captured per-model dynamic miss traces. Fixed batch does not enforce original-size 48-GB feasibility;',
        'the source capacity flags remain in `scaling_ledger.csv`. Identical Llama2-7B/Qwen1.5-7B shapes share measurements.',
        'RTL replays synthetic GEMMs/gathers with NO_ACTIVATION; softmax and nonlinear activation kernels are not executed.',
        f'Signed total differences range from {overall["min_total_overhead_percent"]:.4f}% to {overall["max_total_overhead_percent"]:.4f}%.',
        'Four pairs have negative net non-GEMM differences because shorter measured hot gathering offsets the added intervals; no values are clipped.',
        'Use these numbers with their evaluated scope; they do not establish a universal communication-overhead percentage.']
    (out / 'REVIEWER_RESPONSE.md').write_text('\n'.join(response) + '\n')
    print('PAPER_SWEEP_REPORT_PASS', json.dumps(groups['all']), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    summarize(parser.parse_args().output)
