"""Paper model/decode sweep axes with the existing 700 MHz scaled hardware."""
import copy
import importlib.util
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
BF16 = HERE.parent
ROOT = BF16.parent
sys.path.insert(0, str(BF16))
from all_workloads import scaled_graph, signature
from experiment import source_env, STEPS
from paper import model_environment

MODELS = ['OPT-6.7B', 'Llama2-7B', 'Qwen1.5-7B', 'Llama2-13B', 'Qwen1.5-14B']
BATCHES = [1, 2, 4, 8]
BUDGETS = [1024, 2048]
METHODS = ['Full KV Sparse Compute', 'Ours']
CANONICAL = ROOT / 'results/system_integration_700mhz_20261007'
SOURCES = [HERE / 'planner.py', HERE / 'runner.py', BF16 / 'all_workloads.py',
           BF16 / 'all_payload.py', BF16 / 'experiment.py', BF16 / 'paper.py',
           ROOT / 'rtl/focus_workload.py', ROOT.parent / 'ref/llm_hkv_model_sweep_throughput.py',
           ROOT.parent / 'ref/llm_hkv_decode_step_throughput.py',
           *[BF16 / 'system700' / n for n in ['run.py', 'build.py', 'payload.py', 'workload.c']]]


def source_rows():
    model_env, model_args = model_environment()
    decode_env, decode_args = source_env()
    models = {m.name: m for m in model_env['MHA_UNDER20_MODEL_SHAPES']}
    rows = []
    for family, names, steps in [('models', MODELS, [0]), ('decode', ['Llama2-7B'], STEPS)]:
        for name in names:
            model = models[name]
            for step in steps:
                for budget in BUDGETS:
                    for batch in BATCHES:
                        for method in METHODS:
                            if family == 'models':
                                args = copy.deepcopy(model_args)
                                args.frequency = 700e6
                                args.include_weight_memory = True
                                args.memory_budget_gb = 48.
                                args.attention_budget = budget
                                args.kv_fraction = budget / 10240
                                args.hidden_fraction = 1 - args.kv_fraction
                                restore = model_env['method_restore'](args, method)
                                storage = model_env['storage_for'](args, model, method, restore, batch)
                                capacity = model_env['capacity_device_bytes'](args, model, storage)
                                context = args.seq_len
                                restore_rule = 'model sweep method_restore default (Ours=50), no per-model miss trace'
                            else:
                                args = copy.deepcopy(decode_args)
                                args.attention_budget = budget
                                args.kv_fraction = budget / 10240
                                args.hidden_fraction = 1 - args.kv_fraction
                                restore = decode_env['restore_for'](args, method, step)
                                storage = decode_env['storage_for'](args, method, step, batch)
                                capacity = storage['used_device_GB'] * 1e9
                                context = decode_env['total_kv_len'](args, step)
                                restore_rule = 'decode sweep restore_for table at the source budget and checkpoint'
                            rows.append(dict(family=family, model=vars(model), method=method,
                                source_batch=batch, source_budget=budget, source_context=context,
                                source_restore=restore, decode_step=step, batch_mode='fixed_' + str(batch),
                                restore_rule=restore_rule, source_capacity_bytes=capacity,
                                source_fits_48gb=capacity <= 48e9,
                                source_status='fixed_batch_timing; original capacity recorded, not used to drop rows'))
    assert len(rows) == 192
    for i, row in enumerate(rows):
        row['workload_id'] = f'w{i:04d}'
    return rows


def scaled(row):
    work = scaled_graph(row)
    work['source_frequency_mhz'] = work['frequency_mhz']
    work['frequency_mhz'] = 700
    return work


def prepare_plan(out, engine):
    # Import the typed SCALE-Sim backend explicitly: engine also has a run.py.
    spec = importlib.util.spec_from_file_location('scaled_sweep_typed_backend', BF16 / 'run.py')
    typed = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(typed)
    backend = typed.TypedBackend(out / 'scaled_scalesim', array=16, sram_kib=[64, 256, 256], m_tile=128)
    config = copy.deepcopy(engine.load(CANONICAL / 'prepared.json')[0]['config'])
    assert config['frequency_mhz'] == 700 and config['inflight'] == 32
    source_hashes = {str(p): engine.sha(p) for p in SOURCES}
    rows, cases, jobs = source_rows(), {}, []
    for row in rows:
        work = scaled(row)
        key = signature(work)
        row['measurement_id'] = key
        if key in cases:
            continue
        work['scaled_cycles'] = [backend.operator(op) for op in work['ops']]
        work['scalesim_compute_us'] = sum(c['reference_cycles'] for c in work['scaled_cycles']) / 700
        work['scalesim_host_us'] = 0.
        work['scalesim_total_us'] = work['scalesim_compute_us']
        work['source_hashes'].update(source_hashes)
        cases[key] = work
        jobs.append(dict(name='trace_' + key, source_id=key, work=work,
                         config=copy.deepcopy(config), layout='scatter', cold_host_mode=0))
    plan = dict(rows=rows, cases=cases, config=config, source_hashes=source_hashes,
                axes=dict(models=MODELS, batches=BATCHES, budgets=BUDGETS, decode_steps=STEPS, methods=METHODS),
                scope='Paper model and decode sweep families; user-fixed B=1/2/4/8, fixed scaled hardware; not capacity-selected throughput')
    engine.write(out / 'source_plan.json', plan)
    engine.write(out / 'plan.json', jobs)
    return jobs
