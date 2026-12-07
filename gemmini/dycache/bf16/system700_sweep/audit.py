#!/usr/bin/env python3
"""Independently audit source sweeps, scaled operators, raw RTL and geomeans."""
import argparse
import ast
from collections import defaultdict
import configparser
import csv
from functools import lru_cache
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
import sys
import tempfile
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REPO = ROOT.parent
sys.path.insert(0, str(HERE))
import planner
import all_workloads


def load(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rows(path):
    with Path(path).open() as stream:
        return list(csv.DictReader(stream))


def equal(a, b):
    assert math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-8), (a, b)


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'results/system_sweep_700mhz_20261007')
    parser.add_argument('--workspace', action='store_true')
    parser.add_argument('--replay-payloads', action='store_true')
    args = parser.parse_args()
    out = args.output.resolve()
    for manifest in [HERE.parent / 'system/handoff/archive_manifest.json',
                     HERE.parent / 'system700/handoff/evidence_sha256.json',
                     HERE / 'handoff/evidence_sha256.json']:
        assert manifest.is_file(), manifest
        for name, digest in load(manifest).items():
            assert sha(REPO / name) == digest, name
    plan = load(out / 'source_plan.json')
    assert load(out / 'sweep_provenance.json') == plan['source_hashes']
    recorded_planner = next(Path(name) for name in plan['source_hashes']
                            if name.endswith('/system700_sweep/planner.py'))
    recorded_repo = recorded_planner.parents[3]
    for name, digest in plan['source_hashes'].items():
        assert sha(REPO / Path(name).relative_to(recorded_repo)) == digest, name
    recreated = planner.source_rows()
    assert len(recreated) == len(plan['rows']) == 192
    for expected, recorded in zip(recreated, plan['rows']):
        assert expected == {k: v for k, v in recorded.items() if k != 'measurement_id'}
    all_workloads.hashes = lambda: {}
    for row in plan['rows']:
        expected = planner.scaled(row)
        key = all_workloads.signature(expected)
        assert key == row['measurement_id']
        work = plan['cases'][key]
        for field, value in expected.items():
            if field not in ['source_hashes', 'model']:
                assert work[field] == value, (row['workload_id'], field)
    assert len(plan['cases']) == 176
    # Reexecute the pinned source tiling algorithm against the archived typed
    # SCALE-Sim reports, with the original scaled M-tile override of 128.
    tree = ast.parse((REPO / 'ref/simulator_comp.py').read_text())
    function = next(n for c in tree.body if isinstance(c, ast.ClassDef)
                    for n in c.body if isinstance(n, ast.FunctionDef) and n.name == 'run_gemm_dense')

    class ScaleM(ast.NodeTransformer):
        def visit_Constant(self, node):
            return ast.copy_location(ast.Constant(128), node) if node.value == 1024 else node

    namespace = {}
    exec(compile(ast.fix_missing_locations(ast.Module([ScaleM().visit(function)], [])),
                 str(REPO / 'ref/simulator_comp.py'), 'exec'), namespace)

    @lru_cache(None)
    def tile(m, n, k):
        directory = out / f'scaled_scalesim/{m}_{n}_{k}'
        config = configparser.ConfigParser()
        config.read(directory / 'config.cfg')
        architecture = config['architecture_presets']
        for name, value in [('arrayheight', 16), ('arraywidth', 16), ('ifmapsramszkb', 64),
                            ('filtersramszkb', 256), ('ofmapsramszkb', 256)]:
            assert architecture.getint(name) == value
        assert architecture['dataflow'] == 'ws'
        topology = rows(directory / 'gemm.csv')
        assert len(topology) == 1 and [int(topology[0][name]) for name in ['M', 'N', 'K']] == [m, n, k]
        report = rows(directory / 'focus_operator/COMPUTE_REPORT.csv')[0]
        return int({key.strip(): value.strip() for key, value in report.items()}['Total Cycles'])

    scaled_engine = SimpleNamespace(accelerator=SimpleNamespace(systolic_config={'array_height': 16, 'array_width': 16}), call_scalesim=tile)
    for work in plan['cases'].values():
        for op, timing in zip(work['ops'], work['scaled_cycles']):
            gemm = namespace['run_gemm_dense'](scaled_engine, op['m'], op['n'], op['k'])
            activation = math.ceil(op['m'] * op['activation'] / 16)
            assert timing == dict(gemm_cycles=gemm, activation_cycles=activation, reference_cycles=max(gemm, activation))
        equal(work['scalesim_compute_us'], sum(t['reference_cycles'] for t in work['scaled_cycles']) / 700)
    print('SOURCE_SCALE_PASS logical=192 unique=176 model_shapes=5 batches=1,2,4,8', flush=True)
    canonical = load(planner.CANONICAL / 'prepared.json')[0]['config']
    assert plan['config'] == canonical
    dram = configparser.ConfigParser()
    dram.read(REPO / Path(canonical['dram_config']).relative_to(recorded_repo))
    for section, name, value in [('system', 'channels', 1), ('system', 'channel_size', 8192),
        ('system', 'bus_width', 64), ('system', 'cmd_queue_size', 8), ('system', 'trans_queue_size', 32),
        ('dram_structure', 'bankgroups', 4), ('dram_structure', 'banks_per_group', 4),
        ('dram_structure', 'rows', 65536), ('dram_structure', 'columns', 1024),
        ('dram_structure', 'device_width', 8), ('dram_structure', 'BL', 8)]:
        assert dram.getint(section, name) == value
    assert dram.getfloat('timing', 'tCK') == .75
    assert dram['system']['row_buf_policy'] == 'OPEN_PAGE' and dram['system']['queue_structure'] == 'PER_BANK'
    assert load(out / 'clock.json') == load(planner.CANONICAL / 'clock.json')
    hardware_provenance = HERE / 'handoff/hardware_provenance.json'
    hardware_hashes = load(hardware_provenance)
    trace_table = {r['name']: r for r in rows(out / 'summary.csv')}
    jobs = load(out / 'prepared.json')
    assert len(jobs) == len(trace_table) == 176
    assert {j['source_id'] for j in jobs} == set(plan['cases'])
    assert {j['name'] for j in jobs} == set(trace_table)
    archived_targets = {j['source_id']: Path(j['target']).name for j in
                        load(ROOT / 'results/system_sweep_700mhz_20261007/prepared.json')}
    numerical, total_cycles, payloads, actual = 0, 0, set(), {}
    payload_module = module('sweep_replay_payload', HERE.parent / 'system700/payload.py') if args.replay_payloads else None
    with tempfile.TemporaryDirectory(prefix='dycache-sweep-audit-') as temporary:
        for job in jobs:
            key = job['source_id']
            assert job['work'] == plan['cases'][key] and job['config'] == canonical
            path = out / 'cases' / job['name']
            result, mem, manifest = (load(path / name) for name in ['result.json', 'rtl_memory.json', 'workload.json'])
            assert manifest == job['manifest'] and result['passed'] and result['frequency_mhz'] == 700
            log = (path / 'run.log').read_text()
            parsed = {k: int(v) for k, v in re.findall(r'(\w+)=(\d+)', log.split('ALL_PASS ')[1].splitlines()[0])}
            assert all(result[k] == v for k, v in parsed.items())
            assert result['cycles'] == sum(int(v) for _, v in re.findall(r'ALL_LAYER (\d+) (\d+)', log))
            assert result['checks'] == manifest['expected_checks'] == sum(e['m'] * e['n'] for e in manifest['entries'])
            numerical += result['checks']
            total_cycles += result['cycles']
            assert result['submitted'] == mem['refills_completed'] == mem['refill_bytes'] == 0 and not mem['host_trace']
            equal(mem['cpu_frequency_hz'], 700e6)
            before, after = mem['phases']
            assert abs((after['cpu_cycles'] - before['cpu_cycles']) * 1000 / 700 -
                       (after['dram_cycles'] - before['dram_cycles']) * .75) < 3
            for side in ['device', 'host']:
                traffic = mem[side].get('traffic', {})
                assert all(t['admitted'] == t['completed'] for t in traffic.values())
                channels = load(path / side / 'dramsim3.json')
                for writing, metric in [(False, 'num_read_cmds'), (True, 'num_write_cmds')]:
                    def isread(tag):
                        return tag.endswith('_read') if side == 'device' else tag == 'host_to_pcie'
                    assert sum(c[metric] for c in channels.values()) == sum(t['admitted'] for tag, t in traffic.items() if isread(tag) != writing)
            for pattern, field, names in [
                (r'ALL_OP (\d+) ([^\n]+)', 'operators', ['gemm', 'gather', 'host', 'exe', 'load', 'store']),
                (r'SYSTEM_OP (\d+) ([^\n]+)', 'system_operators', ['gather_issue', 'gather_fence', 'gemm_issue', 'gemm_fence', 'host_launch', 'host_wait'])]:
                raw = re.findall(pattern, log)
                assert len(raw) == len(result[field]) == len(manifest['entries']) == result['ops']
                for (index, values), op in zip(raw, result[field]):
                    assert int(index) == op['index'] and list(map(int, values.split())) == [op[n] for n in names]
            hot = cold = 0
            for source_op, entry, op in zip(job['work']['ops'], manifest['entries'], result['operators']):
                assert all(entry[k] == value for k, value in source_op.items())
                if entry['rows']:
                    if entry['name'] in ['qk', 'av']:
                        hot += op['gather']
                    else:
                        cold += op['gather']
            layer = result['cycles'] / 700
            gemm = sum(op['gemm'] for op in result['operators']) / 700
            table = trace_table[job['name']]
            for field in ['gather_issue', 'gather_fence', 'gemm_issue', 'gemm_fence', 'host_launch', 'host_wait']:
                equal(table[field + '_us'], sum(op[field] for op in result['system_operators']) / 700)
            microbench = {k: int(v) for k, v in re.findall(r'(\w+)=(\d+)', log.split('SYSTEM_CPU ')[1].splitlines()[0])}
            assert microbench == result['cpu_microbench']
            for field in ['commands', 'serialized', 'fences']:
                equal(table['cpu_' + field + '_ns_per_iteration'],
                      (microbench[field] - microbench['empty']) * 1000 / 700 / microbench['iterations'])
            begin_stats, end_stats = (load(path / n) for n in ['phase_0_begin.json', 'phase_0_end.json'])
            for metric in ['num_read_cmds', 'num_write_cmds', 'num_read_row_hits', 'num_write_row_hits', 'num_ref_cmds']:
                delta = sum(end_stats[channel].get(metric, 0) - begin_stats[channel].get(metric, 0)
                            for channel in end_stats)
                equal(table[metric], delta)
            equal(table['read_row_hit_percent'], 100 * float(table['num_read_row_hits']) / float(table['num_read_cmds']))
            for side in ['device', 'host']:
                for metric in ['bytes', 'admitted', 'blocked_attempts']:
                    delta = sum(t[metric] - before[side].get('traffic', {}).get(tag, {}).get(metric, 0)
                                for tag, t in after[side].get('traffic', {}).items())
                    equal(table[side + '_' + metric], delta)
            assert manifest['fp32_only_outputs'] > 0
            for op, system_op in zip(result['operators'], result['system_operators']):
                assert system_op['gemm_issue'] + system_op['gemm_fence'] <= op['gemm']
                assert system_op['gather_issue'] + system_op['gather_fence'] <= op['gather']
            for field, value in [('total_us', layer), ('gemm_us', gemm), ('system_us', layer - gemm),
                                 ('hot_gather_us', hot / 700), ('cold_gather_us', cold / 700), ('host_block_us', 0),
                                 ('control_us', layer - gemm - (hot + cold) / 700)]:
                equal(table[field], value)
            actual[key] = dict(layer=layer, gemm=gemm, system=layer - gemm)
            provenance = load(path / 'provenance.json')
            build_records = [digest for filename, digest in provenance.items()
                             if filename.endswith('/system_integration_700mhz/provenance.json')]
            assert build_records == [sha(hardware_provenance)]
            for filename, digest in provenance.items():
                if filename in hardware_hashes:
                    assert hardware_hashes[filename] == digest
            if args.workspace:
                for filename, digest in provenance.items():
                    assert sha(filename) == digest, filename
            if payload_module and key not in payloads:
                target = Path(temporary) / key
                replay = payload_module.generate(target, job['work'], 'scatter', 0)
                for field in ['payload_sha256', 'operand_sha256']:
                    assert replay[field] == manifest[field]
                archived = HERE / 'handoff/targets' / archived_targets[key] / 'all_workload.h'
                assert sha(target / 'all_workload.h') == sha(archived)
                payloads.add(key)
    pair_table = rows(out / 'pairs.csv')
    assert len(pair_table) == 96
    expected_pairs = defaultdict(dict)
    for row in plan['rows']:
        group = (row['family'], row['model']['name'], str(row['source_budget']),
                 str(row['decode_step']), str(row['source_batch']))
        assert row['method'] not in expected_pairs[group]
        expected_pairs[group][row['method']] = row
    seen_pairs = set()
    for pair in pair_table:
        group = tuple(pair[k] for k in ['family', 'model', 'source_budget', 'decode_step', 'batch'])
        assert group not in seen_pairs
        seen_pairs.add(group)
        source_pair = expected_pairs[group]
        for method, prefix in [('Full KV Sparse Compute', 'sparse'), ('Ours', 'dycache')]:
            source = source_pair[method]
            assert pair[prefix + '_measurement_id'] == source['measurement_id']
            assert pair[prefix + '_source_fits_48gb'] == str(source['source_fits_48gb'])
        a, b = (actual[pair[field]] for field in ['sparse_measurement_id', 'dycache_measurement_id'])
        equal(pair['sparse_layer_us'], a['layer'])
        equal(pair['dycache_layer_us'], b['layer'])
        equal(pair['total_ratio'], b['layer'] / a['layer'])
        equal(pair['total_overhead_percent'], 100 * (b['layer'] / a['layer'] - 1))
        equal(pair['delta_system_us'], b['system'] - a['system'])
        equal(pair['system_increment_ratio'], 1 + (b['system'] - a['system']) / a['layer'])
        equal(pair['incremental_system_percent'], 100 * (b['system'] - a['system']) / a['layer'])
        equal(pair['delta_layer_us'], b['layer'] - a['layer'])
        equal(pair['delta_inclusive_gemm_us'], b['gemm'] - a['gemm'])
        for part in ['hot_gather', 'cold_gather', 'control']:
            before = trace_table['trace_' + pair['sparse_measurement_id']]
            after = trace_table['trace_' + pair['dycache_measurement_id']]
            equal(pair['delta_' + part + '_us'], float(after[part + '_us']) - float(before[part + '_us']))
    assert seen_pairs == set(expected_pairs)
    aggregates = load(out / 'aggregates.json')
    expected_groups = {'all'}
    for field in ['family', 'model', 'source_budget', 'batch']:
        expected_groups.update(f'{field}={p[field]}' for p in pair_table)
    for family in ['models', 'decode']:
        expected_groups.update(f'family={family},budget={budget}' for budget in [1024, 2048])
        expected_groups.update(f'family={family},batch={batch}' for batch in [1, 2, 4, 8])
    for step in [512, 1024, 2048, 3072, 4096, 5120, 6144]:
        expected_groups.add(f'decode_step={step}')
        expected_groups.update(f'family=decode,budget={budget},decode_step={step}' for budget in [1024, 2048])
    for model in planner.MODELS:
        expected_groups.add(f'family=models,model={model}')
        expected_groups.update(f'family=models,model={model},budget={budget}' for budget in [1024, 2048])
    assert set(aggregates) == expected_groups
    for label, recorded in aggregates.items():
        if label == 'all':
            subset = pair_table
        elif label.startswith('decode_step='):
            value = label.split('=', 1)[1]
            subset = [p for p in pair_table if p['family'] == 'decode' and p['decode_step'] == value]
        else:
            terms = dict(term.split('=', 1) for term in label.split(','))
            if 'budget' in terms:
                terms['source_budget'] = terms.pop('budget')
            subset = [p for p in pair_table if all(p[k] == v for k, v in terms.items())]
        assert len(subset) == recorded['pairs']
        for field, name in [('total_ratio', 'total_overhead_geomean_percent'),
                            ('system_increment_ratio', 'incremental_system_geomean_percent')]:
            equal(recorded[name], 100 * (math.exp(sum(math.log(float(p[field])) for p in subset) / len(subset)) - 1))
    logical = rows(out / 'workloads.csv')
    ledger = rows(out / 'scaling_ledger.csv')
    assert len(logical) == len(ledger) == 192
    assert [r['workload_id'] for r in logical] == [r['workload_id'] for r in ledger] == [r['workload_id'] for r in plan['rows']]
    for source, entry, dimensions in zip(plan['rows'], logical, ledger):
        work = plan['cases'][source['measurement_id']]
        metadata = dict(family=source['family'], model=source['model']['name'],
                        source_budget=source['source_budget'], decode_step=source['decode_step'],
                        batch=source['source_batch'], source_context=source['source_context'],
                        source_restore_per_request=source['source_restore'],
                        source_capacity_bytes=source['source_capacity_bytes'],
                        source_fits_48gb=source['source_fits_48gb'], restore_rule=source['restore_rule'],
                        measurement_id=source['measurement_id'])
        for k, value in metadata.items():
            assert entry[k] == dimensions[k] == str(value), (source['workload_id'], k)
        for k, value in trace_table['trace_' + source['measurement_id']].items():
            if k != 'batch':
                assert entry[k] == value
        expected_dimensions = dict(method=source['method'], source_hidden=source['model']['hidden_size'],
            scaled_hidden=work['hidden'], hidden_ratio=work['hidden'] / source['model']['hidden_size'],
            source_heads=source['model']['num_heads'], scaled_heads=work['heads'], scaled_head_dim=work['head_dim'],
            source_ffn=source['model']['intermediate_size'], scaled_ffn=work['intermediate'],
            source_layers=source['model']['num_layers'], measured_layers=work['layers'],
            scaled_context=work['context'], scaled_budget=work['budget'],
            scaled_restore_per_request=work['restore'], total_restore_rows=work['batch'] * work['restore'],
            kv_projection_m=next(op['m'] for op in work['ops'] if op['name'] == 'kv_proj'),
            array=work['array'], page_tokens=work['page_tokens'], frequency_mhz=700,
            logical_sram_kib=json.dumps(work['sram_kib']), physical_sp_bytes=canonical['scratchpad_bytes'],
            physical_acc_bytes=canonical['accumulator_bytes'], dma_gbps=canonical['dma_gbps'],
            dram_channels=1, dram_tck_ns=.75, host_bytes=0)
        for k, value in expected_dimensions.items():
            assert dimensions[k] == str(value), (source['workload_id'], k)
    validation, resources = load(out / 'validation.json'), load(out / 'resources.json')
    assert validation['passed'] and validation['sweep_passed'] and validation['numerical_output_checks'] == numerical
    assert validation['logical_configurations'] == 192 and validation['matched_pairs'] == 96 and validation['unique_traces'] == 176
    assert validation['original_source_oom_rows'] == sum(not row['source_fits_48gb'] for row in plan['rows']) == 70
    assert not resources['violated'] and len(resources['cpu_affinity']) <= 32 and resources['simulator_workers'] <= 24
    assert resources['peak_rss_bytes'] < 200e9 and resources['peak_virtual_bytes'] < 200e9
    assert resources['process_address_space_limit_bytes'] <= 6e9
    anchors = rows(out / 'anchor_reproduction.csv')
    assert len(anchors) == 4
    old_traces = {r['name']: r for r in rows(planner.CANONICAL / 'summary.csv')}
    assert {a['case'] for a in anchors} == {f'{method}_b{batch}_base' for method in ['sparse', 'dycache'] for batch in [1, 4]}
    for anchor in anchors:
        equal(anchor['previous_us'], anchor['rerun_us'])
        assert anchor['exact_match'] == 'True'
        slug, batch_tag, _ = anchor['case'].split('_')
        method = 'Ours' if slug == 'dycache' else 'Full KV Sparse Compute'
        source = expected_pairs[('decode', 'Llama2-7B', '1024', '512', batch_tag[1:])][method]
        equal(anchor['previous_us'], old_traces[anchor['case']]['total_us'])
        equal(anchor['rerun_us'], actual[source['measurement_id']]['layer'])
        assert trace_table['trace_' + source['measurement_id']]['operand_sha256'] == old_traces[anchor['case']]['operand_sha256']
    completed = load(out / 'completed.json')
    assert completed['passed'] and not completed['failed'] and completed['unique_traces'] == 176
    if args.workspace:
        for filename, digest in hardware_hashes.items():
            assert sha(filename) == digest, filename
        for filename, digest in load(out / 'sweep_provenance.json').items():
            assert sha(filename) == digest, filename
    result = dict(passed=True, logical_configurations=192, unique_traces=176, matched_pairs=96,
                  numerical_output_checks=numerical, replayed_payloads=len(payloads), total_layer_cycles=total_cycles,
                  frequency_mhz=700, workspace_verified=args.workspace, audit_sha256=sha(Path(__file__)),
                  full_model_e2e=False, full_dynamic_selector=False)
    (out / 'audit.json').write_text(json.dumps(result, indent=2) + '\n')
    print('PAPER_SWEEP_AUDIT_PASS', json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
