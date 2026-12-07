"""Replay the supplied Focus-derived LLM operator workload without importing Torch.

The reference functions are loaded unchanged from their AST. Only their GEMM
backend is replaced: first by an operator recorder, then by SCALE-Sim or RTL.
This is a model-shape workload, not a captured model inference/page trace.
"""
import ast
import copy
from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT.parent / 'ref'
SCALE_COMMIT = '97be5876903f3fbd365be4811146748a3533eecb'


def load_definitions(path, names, namespace=None):
    tree = ast.parse(Path(path).read_text(), filename=str(path))
    selected = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names:
            selected.append(node)
        elif isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id in names for t in node.targets):
            selected.append(node)
    env = dict(math=math, dataclass=dataclass)
    if namespace:
        env.update(namespace)
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), 'exec'), env)
    return env


MODEL = load_definitions(REF / 'llm_hkv_model_sweep_throughput.py', {
    'ModelShape', 'kv_hidden', 'active_intermediate_size', 'alisa_recompute_tokens',
    'run_gemm_cached', 'gate_up_cached', 'compute_per_layer', 'expected_recompute_layers'})
DECODE = load_definitions(REF / 'llm_hkv_decode_step_throughput.py', {
    'OURS_RESTORE_SOURCE_BY_BUDGET_AND_DECODE_STEP', 'restore_for'})
METHODS = ['Full KV Sparse Compute', 'Full KV Compute', 'H-Cache', 'w/o Ours', 'Ours']
STEPS = [512, 1024, 2048, 3072, 4096, 5120, 6144]


class Operations:
    def __init__(self, items):
        self.items = items

    def __add__(self, other):
        return Operations(self.items + (other.items if isinstance(other, Operations) else []))

    def __mul__(self, factor):
        assert int(factor) == factor and factor >= 0
        return Operations(self.items * int(factor))


class Recorder:
    def run_gemm_dense(self, m, n, k):
        return Operations([dict(m=int(m), n=int(n), k=int(k), activation=0)])

    def run_gate_up_proj_act_dense(self, layer):
        return Operations([dict(m=layer['m_size'], n=2*layer['out_features'],
                                k=layer['in_features'], activation=layer['out_features'])]), 0, 0


def workload(method='Ours', decode_step=512, scale=8, head_rule='axes'):
    if method not in METHODS or decode_step not in STEPS:
        raise ValueError((method, decode_step))
    if scale not in (1, 8) or head_rule not in ('config', 'axes'):
        raise ValueError((scale, head_rule))
    # Primary shape fields are the independent inputs of the supplied script.
    # Optionally scale both attention axes; then hidden follows their product.
    heads = 32 // scale
    hidden = 4096 // scale if head_rule == 'config' else heads * (128 // scale)
    model = MODEL['ModelShape']('Llama2-7B', hidden, heads, heads, 32//scale,
                                11008//scale, 6.74)
    source_args = SimpleNamespace(attention_budget=1024, kv_fraction=.10,
        ours_restore_per_request=None, without_ours_restore_per_request=None)
    source_restore = DECODE['restore_for'](source_args, method, decode_step)
    restore = int(round(source_restore / scale))
    args = SimpleNamespace(seq_len=15000//scale + decode_step//scale,
        attention_budget=1024//scale, alisa_dram_budget_fraction=.5,
        alisa_recompute_ratio=.01, recompute_ratio=.01)
    # Cache entries and multiplied head lists share dictionary identities.
    # Clone each occurrence before attaching its semantic name/head index.
    ops = [copy.deepcopy(op) for op in MODEL['compute_per_layer'](
        args, Recorder(), {}, model, 1, method, restore).items]
    labels = ['q_proj', 'kv_proj'] + ['qk', 'av'] * heads + ['o_proj', 'gate_up', 'down']
    assert len(ops) == len(labels)
    for i, (op, label) in enumerate(zip(ops, labels)):
        op.update(name=label, ordinal=i, head=(i-2)//2 if label in ('qk', 'av') else -1)
    return dict(model=model.name, method=method, source_decode_step=decode_step,
        decode_step=decode_step//scale, prompt=15000//scale, context=args.seq_len,
        budget=args.attention_budget, hidden=hidden, heads=heads,
        head_dim=hidden//heads, layers=model.num_layers, intermediate=model.intermediate_size,
        restore=restore, source_restore=source_restore, scale=scale, head_rule=head_rule,
        hot_fraction=.10, hidden_fraction=.90, batch=1, frequency_mhz=500,
        ops=ops, trace_kind='reference_operator_shapes_with_generated_integer_operands',
        source_hashes={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in [
            REF/'llm_hkv_decode_step_throughput.py', REF/'llm_hkv_model_sweep_throughput.py',
            REF/'simulator_comp.py']})


def scaling_ledger(w):
    s = w['scale']
    rows = []
    def add(name, source, target, rule, constraint=''):
        rows.append(dict(parameter=name, source=source, target=target,
                         actual_ratio=target/source if source else None,
                         rule=rule, constraint=constraint))
    for name, a, b in [('array_height',128,16), ('array_width',128,16),
                      ('hidden',4096,w['hidden']), ('heads',32,w['heads']),
                      ('kv_heads',32,w['heads']), ('layers',32,w['layers']),
                      ('intermediate',11008,w['intermediate']), ('prompt',15000,w['prompt']),
                      ('decode_checkpoint',w['source_decode_step'],w['decode_step']),
                      ('attention_budget',1024,w['budget']), ('m_tile',1024,128)]:
        add(name,a,b,'independent input / 8' if a/b==8 else 'derived from attention axes')
    add('head_dim',128,w['head_dim'],'independent attention axis / 8' if w['head_rule']=='axes'
        else 'hidden / heads','hidden = heads * head_dim')
    add('restore_tokens',w['source_restore'],w['restore'],'round(source / 8)',
        'Reference supplies an aggregate count, not page identities; nearest integer')
    add('batch',1,1,'minimum executable integer','A fractional decode token is not executable')
    add('new_tokens_per_step',1,1,'minimum executable integer')
    add('kv_fraction',.10,.10,'dimensionless policy ratio preserved')
    add('hidden_fraction',.90,.90,'dimensionless policy ratio preserved')
    add('frequency_mhz',500,500,'fixed RTL clock')
    add('element_bytes',2,1,'fixed INT8 RTL','Original storage model counts FP16 bytes')
    add('page_tokens',16,2,'paper page granularity / 8',
        'Not present in the Python GEMM timing model; counts may not be page multiples')
    add('memory_budget_GB',48,6,'nominal capacity input / 8',
        'Not a physical allocation; fixed batch=1 and RTL address map limits apply')
    add('offload_bandwidth_GB_s',32,4,'source bandwidth / 8',
        'Ours in the source script has zero host-transfer term')
    for name, size in [('scalesim_ifmap_KiB',64),('scalesim_filter_KiB',256),('scalesim_ofmap_KiB',256)]:
        add(name,size,size/s,'Focus config / 8','SCALE-Sim buffers differ from fixed Gemmini SRAM')
    return dict(uniform_scaling_of_every_parameter=False, scale_factor='1/8', rows=rows,
        rtl_fixed=dict(scratchpad_bytes=262144, accumulator_bytes=65536,l2_bytes=524288,
                       axi_bits=64, burst_bytes=64, dtype='INT8 inputs / INT32 accumulation'),
        absent_from_source=['token/page identities','tensor values','NVMe fixed latency',
                            'NVMe queue depth','promotion/demotion decisions',
                            'DRAM bank mapping','rank window'],
        interpretation='Scale independent workload inputs; derive dependent fields; explicitly retain hardware and integer constraints.')


class FocusCycles:
    """Use the exact Focus tile/repeat algorithm and pinned SCALE-Sim backend."""
    def __init__(self, scalesim_root, config_template, directory, scale=8):
        import sys
        sys.path.insert(0, str(scalesim_root))
        from scalesim.scale_sim import scalesim
        self.scalesim = scalesim
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.template = Path(config_template).read_text()
        self.scale = scale
        self.cache = {}
        self.systolic_config = dict(array_height=128//scale, array_width=128//scale)
        tree = ast.parse((REF/'simulator_comp.py').read_text())
        node = next(x for c in tree.body if isinstance(c,ast.ClassDef)
                    for x in c.body if isinstance(x,ast.FunctionDef) and x.name=='run_gemm_dense')
        class ScaleM(ast.NodeTransformer):
            def visit_Constant(self, n):
                return ast.copy_location(ast.Constant(1024//scale),n) if n.value==1024 else n
        node = ScaleM().visit(node)
        ns = {}
        exec(compile(ast.fix_missing_locations(ast.Module([node],[])),str(REF/'simulator_comp.py'),'exec'),ns)
        self.run_gemm = ns['run_gemm_dense'].__get__(SimpleNamespace(
            accelerator=self,call_scalesim=self.call))

    def call(self, m, n, k):
        import configparser
        key = (m,n,k)
        if key not in self.cache:
            d = self.directory / ('%d_%d_%d' % key)
            d.mkdir()
            cfg = configparser.ConfigParser()
            cfg.read_string(self.template)
            arch = cfg['architecture_presets']
            arch['ArrayHeight'] = arch['ArrayWidth'] = str(128//self.scale)
            for name in ('IfmapSramSzkB','FilterSramSzkB','OfmapSramSzkB'):
                arch[name] = str(int(arch[name])//self.scale)
            cfg['general']['run_name'] = 'focus_operator'
            with (d/'config.cfg').open('w') as f:
                cfg.write(f)
            (d/'gemm.csv').write_text(f'Layer Name,M,N,K,blank\nGEMM,{m},{n},{k},-1\n')
            sim = self.scalesim(save_disk_space=True,verbose=False,config=str(d/'config.cfg'),
                topology=str(d/'gemm.csv'),input_type_gemm=True)
            sim.run_scale(top_path=str(d))
            self.cache[key] = int(sim.get_total_cycles())
        return self.cache[key]

    def operator(self, op):
        gemm = int(self.run_gemm(op['m'],op['n'],op['k']))
        activation = math.ceil(op['m']*op['activation']/(128//self.scale))
        return dict(gemm_cycles=gemm,activation_cycles=activation,
                    reference_cycles=max(gemm,activation))
