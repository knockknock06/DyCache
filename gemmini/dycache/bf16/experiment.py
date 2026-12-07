#!/usr/bin/env python3
"""Source-faithful reference sweeps and shared BF16 workload configuration."""
import argparse,ast,configparser,csv,hashlib,json,subprocess,sys
from pathlib import Path
from types import SimpleNamespace
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'rtl'))
from focus_workload import FocusCycles,MODEL,Recorder,load_definitions,REF,SCALE_COMMIT,STEPS
FOCUS=ROOT.parents[1]/'Focus'
SCALE=ROOT/'build/focus-scalesim'
TEMPLATE=FOCUS/'simulator/core/scalesim_cfg/config.cfg'
PROFILES={
 'source':dict(frequency_mhz=500,sram_kib=[64,256,256]),
 'paper':dict(frequency_mhz=700,sram_kib=[5120,5120,10240]),
}

def source_env():
    source=REF/'llm_hkv_decode_step_throughput.py'
    tree=ast.parse(source.read_text())
    names={n.name for n in tree.body if isinstance(n,ast.FunctionDef)}
    names|={t.id for n in tree.body if isinstance(n,ast.Assign) for t in n.targets if isinstance(t,ast.Name) and t.id.isupper()}
    env=load_definitions(source,names,dict(argparse=argparse,Path=Path))
    old=sys.argv
    try:
        sys.argv=[str(source)];args=env['parse_args']()
    finally:sys.argv=old
    for k,v in dict(hidden_size=4096,num_heads=32,num_kv_heads=32,num_layers=32,intermediate_size=11008,
        bytes_per_element=2,weight_gb=13.48,replacement_baselines=True).items():setattr(args,k,v)
    return env,args

class Backend(FocusCycles):
    def __init__(self,output,array=128,sram_kib=(64,256,256),m_tile=1024):
        assert subprocess.check_output(['git','-C',str(SCALE),'rev-parse','HEAD'],text=True).strip()==SCALE_COMMIT
        assert 128%array==0
        super().__init__(SCALE,TEMPLATE,output,scale=128//array)
        # FocusCycles divides template SRAM by scale. Compensate explicitly so
        # the generated SCALE-Sim config uses the shared manifest's exact values.
        cfg=configparser.ConfigParser();cfg.read_string(self.template)
        for key,value in zip(['IfmapSramSzkB','FilterSramSzkB','OfmapSramSzkB'],sram_kib):cfg['architecture_presets'][key]=str(value*self.scale)
        import io
        buf=io.StringIO();cfg.write(buf);self.template=buf.getvalue()
        assert m_tile==1024//self.scale

class Compute:
    def __init__(self,b):self.b=b
    def run_gemm_dense(self,m,n,k):return self.b.run_gemm(m,n,k)
    def run_gate_up_proj_act_dense(self,l):
        op=dict(m=l['m_size'],n=2*l['out_features'],k=l['in_features'],activation=l['out_features'])
        return self.b.operator(op)['reference_cycles'],0,0

def hashes():
    paths=[REF/'llm_hkv_decode_step_throughput.py',REF/'llm_hkv_model_sweep_throughput.py',REF/'simulator_comp.py',TEMPLATE,HERE/'experiment.py']
    return {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}

def sweep(output,profile,checkpoints,budgets):
    output.mkdir(parents=True,exist_ok=False)
    cfg=PROFILES[profile]
    backend=Backend(output/'scalesim',sram_kib=cfg['sram_kib']);comp=Compute(backend)
    env,args=source_env();args.frequency_mhz=cfg['frequency_mhz'];cache={};rows=[]
    for budget in budgets:
        args.attention_budget=budget;args.kv_fraction=budget/10240;args.hidden_fraction=1-args.kv_fraction
        for step in checkpoints:
            for batch in [1,2,4,8,None]:
                ours=env['evaluate'](args,comp,cache,args.frequency_mhz*1e6,step,'Ours',forced_batch_size=batch)
                for method in env['method_order'](args):
                    forced=batch if batch is not None else int(ours['selected_batch_size']) if method in ['ALISA','SolidAttention'] else None
                    row=dict(ours) if method=='Ours' else env['evaluate'](args,comp,cache,args.frequency_mhz*1e6,step,method,forced_batch_size=forced)
                    row.update(profile=profile,batch_mode='capacity' if batch is None else 'fixed_'+str(batch),frequency_mhz=args.frequency_mhz)
                    rows.append(row)
    with (output/'summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
    valid=dict(passed=True,cases=len(rows),profile=profile,config=cfg,scalesim_commit=SCALE_COMMIT,source_hashes=hashes(),
        limitations=['Source aggregate restoration counts; no captured page trace','Source does not time selector/softmax/DRAM queues',
        'Paper profile overrides SRAM and frequency only; baseline formulas retain source defaults',
        'Full paper figure reproduction must be assessed against its published values, not presumed'])
    (output/'validation.json').write_text(json.dumps(valid,indent=2)+'\n')
    print('REFERENCE_PASS',profile,len(rows),flush=True)

def graph(method,step=512,scale=8,budget=1024,profile='source',batch=1):
    env,args=source_env();args.attention_budget=budget;args.kv_fraction=budget/10240
    source_restore=env['restore_for'](args,method,step)
    restore=round(source_restore/scale)
    h=4096//scale;heads=32//scale;f=11008//scale;layers=32//scale
    assert h//heads==128 and f/h==11008/4096
    model=MODEL['ModelShape']('Llama2-7B-scaled',h,heads,heads,layers,f,6.74)
    args2=SimpleNamespace(seq_len=(15000+step)//scale,attention_budget=budget//scale,
        alisa_dram_budget_fraction=.5,alisa_recompute_ratio=.01,recompute_ratio=.01)
    import copy
    ops=[copy.deepcopy(x) for x in MODEL['compute_per_layer'](args2,Recorder(),{},model,batch,method,restore).items]
    names=['q_proj','kv_proj']+['qk','av']*heads+['o_proj','gate_up','down']
    assert len(ops)==len(names)
    for i,(op,name) in enumerate(zip(ops,names)):op.update(name=name,ordinal=i)
    return dict(method=method,source_checkpoint=step,scale=scale,hidden=h,heads=heads,head_dim=128,layers=layers,
        intermediate=f,context=args2.seq_len,budget=args2.attention_budget,batch=batch,restore=restore,
        source_restore=source_restore,dtype='BF16 operands; FP32 accumulation/output',array=128//scale,
        frequency_mhz=PROFILES[profile]['frequency_mhz'],sram_kib=PROFILES[profile]['sram_kib'],
        profile=profile,page_tokens=16//scale,ops=ops,source_hashes=hashes())

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--profile',choices=PROFILES,default='source')
    p.add_argument('--checkpoints',type=int,nargs='+',default=STEPS)
    p.add_argument('--budgets',type=int,nargs='+',default=[1024,2048])
    a=p.parse_args();sweep(a.output,a.profile,a.checkpoints,a.budgets)
