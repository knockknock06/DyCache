"""Validate and summarize completed measurements; never synthesize GPU data."""
import argparse
import ast
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
from multimodel_registry import METHODS, MODELS


def read(p):
    return json.loads(p.read_text())


def save(p, x):
    p.write_text(json.dumps(x, indent=2) + '\n')


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def close(a, b):
    assert math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-7), (a, b)


def summarize(out):
    p = read(out/'provenance.json')
    assert p['complete'] and p['actual_gpu_measurement'] and not p['simulation'] and not p['smoke_only']
    assert p['context'] == 15360 and p['budget'] == 1024 and p['memory_budget_gib'] == 43.5
    assert set(p['methods']) == set(METHODS)
    assert not (out/'gpu_watchdog_stop.json').exists() and not (out/'failure.json').exists()
    config = read(out/'model_config.json')
    assert config['hidden_size'] == p['hidden_size'] and config['num_hidden_layers'] == p['layers']
    assert config['num_attention_heads'] == p['query_heads'] and config['num_key_value_heads'] == p['kv_heads']
    assert p['gpu_name'] == 'NVIDIA L40S'
    for factor in p['factor_provenance'].values():
        assert sha(Path(factor['path'])) == factor['sha256']
        if 'initializer_source' in factor:
            assert sha(Path(factor['initializer_source'])) == factor['initializer_sha256']
    for name, digest in p['source_hashes'].items():
        assert sha(out/'sources'/name) == digest
    # Exclusivity queries belong at measurement boundaries, never between steps.
    tree = ast.parse((out/'sources/run_multimodel_baselines.py').read_text())
    measure = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'measure')
    for loop in (n for n in ast.walk(measure) if isinstance(n, ast.For)):
        assert not any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and
                       n.func.id == 'check_exclusive' for n in ast.walk(loop))
    architecture = p['architecture']; L, B = p['layers'], None
    R = 30 if architecture == 'GQA' else 60
    ratio = .0625 if architecture == 'GQA' else .12
    policy = p['recompute_policy']
    assert policy['requested_ratio'] == ratio and policy['gpu_hot_kv_ratio'] == .1
    assert policy['cold_demand_rows_per_sequence_step'] == L*R
    assert sum(policy['rows_by_layer']) == policy['recomputed_rows_per_sequence_step'] == round(ratio*L*R)
    close(policy['actual_ratio'], sum(policy['rows_by_layer'])/(L*R))
    assert policy['full_preceding_layers_replayed'] == max(i for i, n in enumerate(policy['rows_by_layer']) if n)
    capacity = read(out/'capacity.json'); correctness = read(out/'correctness.json')
    assert correctness['passed'] and set(capacity) == set(METHODS)
    rows = {}; initial_by_variant = {}
    for method in METHODS:
        v = read(out/f'validation_{method}.json')
        assert v['steps'] == 20 and v['warmup'] == 0 and v['audit_only']
        checks = v['all_layer_attention_and_restoration_checks']
        assert len(checks) == L*20 and correctness['methods'][method]['passed']
        for s in range(20):
            assert [c['layer'] for c in checks[s*L:(s+1)*L]] == list(range(L))
        assert max(c.get('attention_relative_l2', c.get('batched_dense_attention_relative_l2', 1)) for c in checks) < .025
        if method == 'solidattention':
            assert all(c['prefetch_correction_bit_exact'] for c in checks)
        elif method != 'dense_fullkv':
            assert all(c['historical_operands_from_independent_full_prefill'] for c in checks)
        c = capacity[method]; B = c['maximum_batch']
        assert c['trials'][-1] == {'batch': B, 'status': 'complete'}
        if method in ('alisa', 'solidattention'):
            assert c['matched_to_ours'] and B == capacity['ours']['maximum_batch']
        else:
            assert not c['matched_to_ours']
            assert any(t['batch'] == B+1 and t['status'] == 'oom' for t in c['trials']), (method, c)
        runs = [read(out/method/f'run{i}.json') for i in (1, 2, 3)]
        profile = read(out/method/'breakdown.json')
        assert len({r['prompt_sha256'] for r in runs+[profile]}) == 1
        initial_by_variant.setdefault(runs[0]['variant'], []).extend(runs+[profile])
        for r in runs + [profile]:
            assert r['status'] == 'complete' and r['batch'] == B and r['model'] == p['model_key'] and r['method'] == method
            assert r['context'] == 15360 and r['budget'] == 1024 and r['layers'] == L
            assert r['complete_model_decode'] and not r['prefill_in_throughput'] and r['finite_logits_checked_after_timing']
            assert max(r['peak_allocated_gib'], r['peak_reserved_gib']) <= 43.5
            assert len(r['decode_step_seconds']) == r['steps'] and all(x > 0 for x in r['decode_step_seconds'])
            close(r['tokens_s'], B*r['steps']/sum(r['decode_step_seconds']))
            close(r['mean_itl_ms'], statistics.mean(r['decode_step_seconds'])*1000)
            assert len(r['generated_token_ids']) == r['warmup']+r['steps']
            assert all(len(tokens) == B for tokens in r['generated_token_ids'])
            if method in ('ours', 'without_rp'):
                restore = R if method == 'ours' else 922
                assert all(r['restored_rows_per_sequence_layer'][k] == restore for k in ('mean', 'min', 'max'))
                assert r['packed_projection_rows'] == B*(restore+1)
                assert r['down_projection_rows'] == (B if architecture == 'GQA' else None)
            if method == 'alisa':
                assert r['recompute_policy'] == policy
                assert r['host_to_gpu_bytes_per_step'] == B*(L*R-sum(policy['rows_by_layer']))*2*p['kv_heads']*128*2
            if method == 'solidattention':
                assert .799 < r['dynamic_prediction_hit_rate'] < .802
                assert r['host_to_gpu_bytes_per_step'] == B*L*(1024+103)*p['kv_heads']*128*4
        assert all(r['steps'] == 64 and r['warmup'] == 16 and not r['profile'] and not r['audit_only'] for r in runs)
        assert profile['steps'] == 16 and profile['warmup'] == 8 and profile['profile'] and not profile['audit_only']
        assert len(profile['phase_samples_ms']) == 16
        for sample, dt in zip(profile['phase_samples_ms'], profile['decode_step_seconds']):
            assert all(x >= -1e-5 for x in sample.values()); close(sum(sample.values()), dt*1000)
        close(sum(profile['phases_ms'].values()), profile['mean_itl_ms'])
        values = [r['tokens_s'] for r in runs]
        rows[method] = {'batch': B, 'tokens_s': statistics.median(values), 'repeat_tokens_s': values,
                        'batch_selection': 'matched_ours' if method in ('alisa', 'solidattention') else 'own_measured_maximum',
                        'maximum_batch_established': method not in ('alisa', 'solidattention'),
                        'mean_itl_ms': statistics.median(r['mean_itl_ms'] for r in runs),
                        'peak_allocated_gib': max(r['peak_allocated_gib'] for r in runs),
                        'peak_reserved_gib': max(r['peak_reserved_gib'] for r in runs),
                        'profile_mean_itl_ms': profile['mean_itl_ms'], 'phases_ms': profile['phases_ms'],
                        'run_sources': [f'{method}/run{i}.json' for i in (1, 2, 3)],
                        'profile_source': f'{method}/breakdown.json'}
        for key in ('restored_rows_per_sequence_layer', 'packed_projection_rows', 'down_projection_rows',
                    'host_to_gpu_bytes_per_step', 'dynamic_prediction_hit_rate'):
            if key in runs[0]: rows[method][key] = runs[0][key]
    for variant, runs in initial_by_variant.items():
        reference = max(runs, key=lambda r: r['batch'])['initial_token_ids']
        assert all(r['initial_token_ids'] == reference[:r['batch']] for r in runs), variant
    for row in rows.values():
        row['normalized_tps'] = row['tokens_s']/rows['ours']['tokens_s']
    result = {'complete': True, 'actual_gpu_measurement': True, 'model_key': p['model_key'],
              'model_label': p['model_label'], 'architecture': architecture, 'host': p['host'],
              'context': 15360, 'budget': 1024, 'memory_budget_gib': 43.5,
              'methods': rows, 'recompute_policy': policy, 'factor_provenance': p['factor_provenance'],
              'scope': p['scope'], 'provenance_source': 'provenance.json', 'provenance_sha256': sha(out/'provenance.json')}
    D = p['kv_heads']*128
    result['model_shape'] = {'layers': L, 'hidden_size': p['hidden_size'], 'query_heads': p['query_heads'], 'kv_heads': p['kv_heads']}
    result['restoration_shapes'] = ({'down_per_k_or_v': [D//2, p['hidden_size']], 'up_per_k_or_v': [D, D//2],
                                     'combined_latent_dim': D, 'restore_rows_per_sequence_layer': R}
                                    if architecture == 'GQA' else
                                    {'hidden_dim': p['hidden_size'], 'restore_rows_per_sequence_layer': R})
    save(out/'summary.json', result)
    with (out/'data.csv').open('w', newline='') as handle:
        writer = csv.writer(handle); writer.writerow(['model', 'architecture', 'method', 'batch', 'tokens_s', 'mean_itl_ms', 'normalized_tps'])
        for method, row in rows.items():
            writer.writerow([p['model_label'], architecture, method, row['batch'], row['tokens_s'], row['mean_itl_ms'], row['normalized_tps']])
    lines = [f"# {p['model_label']} GPU cache mechanisms", '', p['scope'], '',
             '15,360 context tokens; 1,024 sparse budget; 43.5 GiB allocator cap. '
             'Three complete-decode repetitions of 16 warm-up + 64 timed steps; prefill excluded. '
             'Independent 8/16 profiles are not rescaled to throughput latency.', '',
             '| Method | BS | Tokens/s | ITL ms | Normalized |', '|---|---:|---:|---:|---:|']
    for method, r in rows.items():
        lines.append(f"| {method} | {r['batch']} | {r['tokens_s']:.3f} | {r['mean_itl_ms']:.3f} | {r['normalized_tps']:.4f} |")
    lines += ['', f"ALISA requested {ratio*100:g}% of cold demand; actual {policy['actual_ratio']*100:.5f}% "
              f"({sum(policy['rows_by_layer'])}/{L*R} token-layer rows). Real causal replay and CPU-pinned KV DMA; no hidden backup.", '',
              'Ours restores 60 hidden rows per sequence/layer for MHA, 30 CSKV-50% latent rows for GQA. '
              'GQA Down processes only current batch rows; Up packs restoration rows. '
              'H-Cache keeps full hidden states in HBM and separately projects the selected per-head page union; '
              'its Python union/packing is included. w/o RP restores 922 rows. '
              'Dense attends the complete growing history in every layer. '
              'SolidAttention-style uses actual prefill KV, CPU pinned DRAM, previous-selection prediction '
              '(~80% dynamic overlap), complete prediction DMA and correction; predefined selection, not an official port.', '',
              'Operand checks use independent historical full-prefill KV in every layer. '
              'They do not establish model accuracy, original/CSKV quality equivalence, or natural-policy speedups. '
              'Quest static residency and forced misses are controlled; Solid uses a separate prescribed trace. '
              'Solid attends 1,024 historical tokens plus current; other sparse methods use 63 full pages plus the current partial page.', '',
              'Factor provenance: ' + json.dumps(p['factor_provenance'], ensure_ascii=False), '']
    (out/'README.md').write_text('\n'.join(lines))
    # Freeze reporting code as well as the measurement code already snapshotted.
    (out/'sources/summarize_multimodel_baselines.py').write_bytes(Path(__file__).read_bytes())
    manifest = {str(f.relative_to(out)): sha(f) for f in sorted(out.rglob('*')) if f.is_file() and f.name not in ('artifact_manifest.json', 'final_audit.json')}
    save(out/'artifact_manifest.json', manifest)
    for name, digest in read(out/'artifact_manifest.json').items():
        assert sha(out/name) == digest
    save(out/'final_audit.json', {'status': 'passed', 'real_complete_decode': True,
         'all_layer_historical_operand_checks': True, 'batch_capacity_or_matched_ours_checked': True,
         'transport_bytes_and_recompute_ratio_checked': True, 'profile_wall_accounting_checked': True,
         'three_repetition_raw_timings_checked': True, 'manifest_sha256': sha(out/'artifact_manifest.json'),
         'shared_variant_prefill_output_consistency_checked': True,
         'artifact_count': len(manifest), 'quality_equivalence_validated': False})
    print(p['model_label'], {m: (r['batch'], round(r['tokens_s'], 3)) for m, r in rows.items()}, flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--out', type=Path, required=True)
    summarize(parser.parse_args().out)
