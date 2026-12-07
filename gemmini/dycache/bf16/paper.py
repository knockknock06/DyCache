#!/usr/bin/env python3
"""Run the supplied model-sweep functions and audit numerical paper claims."""
import argparse,ast,csv,json,math,sys
from pathlib import Path
from experiment import ROOT,REF,PROFILES,Backend,Compute,hashes,load_definitions,source_env,STEPS

def fig8(out,profile):
    out.mkdir(parents=True,exist_ok=False);env,args=source_env();cfg=PROFILES[profile]
    args.memory_budget_gb=1e9 # Ideal timing is theoretical; retain real 48-GB sweeps separately.
    comp=Compute(Backend(out/'scalesim',sram_kib=cfg['sram_kib']));cache={};rows=[]
    for budget in [1024,2048]:
        args.attention_budget=budget;args.kv_fraction=budget/10240;args.hidden_fraction=1-args.kv_fraction
        for step in STEPS:
            for batch in [1,2,4,8]:
                ideal=env['evaluate'](args,comp,cache,cfg['frequency_mhz']*1e6,step,'Full KV Sparse Compute',batch)
                for method in env['method_order'](args):
                    r=env['evaluate'](args,comp,cache,cfg['frequency_mhz']*1e6,step,method,batch)
                    r.update(profile=profile,normalized_itl=r['decode_total_ms']/ideal['decode_total_ms'],
                        theoretical_timing=True,physical_capacity_check=False)
                    rows.append(r)
    with (out/'summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    summary={str(b):{str(s):{method:geomean([r['normalized_itl'] for r in rows
        if r['budget']==b and r['decode_step']==s and r['method']==method]) for method in env['method_order'](args)}
        for s in STEPS} for b in [1024,2048]}
    (out/'geomean.json').write_text(json.dumps(summary,indent=2)+'\n')
    (out/'validation.json').write_text(json.dumps(dict(passed=True,cases=len(rows),source_hashes=hashes(),
        physical_capacity_check=False,meaning='Fig8 theoretical fixed-batch latency; 48-GB OOM checks retained in the main sweeps'),indent=2)+'\n')
    print('FIG8_TIMING_PASS',profile,len(rows),flush=True)

def model_environment():
    source=REF/'llm_hkv_model_sweep_throughput.py';tree=ast.parse(source.read_text())
    names={n.name for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
    names|={t.id for n in tree.body if isinstance(n,ast.Assign) for t in n.targets if isinstance(t,ast.Name)}
    env=load_definitions(source,names,dict(argparse=argparse,Path=Path))
    main=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main')
    setup=[]
    for n in main.body:
        setup.append(n)
        if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='args' for t in n.targets):break
    old=sys.argv
    try:
        sys.argv=[str(source)];exec(compile(ast.Module(setup,[]),str(source),'exec'),env)
    finally:sys.argv=old
    return env,env['args']

def models(out,profile):
    out.mkdir(parents=True,exist_ok=False);env,args=model_environment();cfg=PROFILES[profile]
    args.frequency=cfg['frequency_mhz']*1e6;args.include_weight_memory=True;args.memory_budget_gb=48.
    comp=Compute(Backend(out/'scalesim',sram_kib=cfg['sram_kib']));cache={};rows=[]
    models=[m for m in env['MHA_UNDER20_MODEL_SHAPES'] if m.name!='Qwen-14B']
    for budget in [1024,2048]:
        args.attention_budget=budget;args.kv_fraction=budget/10240;args.hidden_fraction=1-args.kv_fraction
        for model in models:
            ours=env['evaluate_method'](args,comp,cache,model,'Ours')
            for method in env['METHOD_ORDER']:
                forced=int(ours['selected_batch_size']) if method in ['ALISA','SolidAttention'] else None
                row=dict(ours) if method=='Ours' else env['evaluate_method'](args,comp,cache,model,method,forced)
                row.update(budget=budget,profile=profile);rows.append(row)
    with (out/'summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=sorted(set().union(*(r.keys() for r in rows))));w.writeheader();w.writerows(rows)
    (out/'validation.json').write_text(json.dumps(dict(passed=True,cases=len(rows),source_hashes=hashes(),
        arguments=vars(args),model_shapes=[vars(m) for m in models],
        limitations=['Reference model sweep default restoration=50 for both budgets; no per-model trace supplied',
            'ALISA/SolidAttention use Ours batch, matching supplied script optional comparison mode',
            'Paper profile overrides SRAM/frequency; source offload/miss formulas remain unchanged']),indent=2)+'\n')
    print('MODEL_SWEEP_PASS',profile,len(rows),flush=True)

def geomean(x):return math.exp(sum(map(math.log,x))/len(x))

def audit(source,paper,model_source,model_paper,out):
    claims={
      'fig8_ours_over_ideal':{1024:1.103,2048:1.089},
      'fig10_ours_over_sparse_throughput':{1024:1.77,2048:1.62},
      'fig9_ours_over_sparse_throughput':{1024:1.90,2048:1.61}}
    result=dict(paper_claims=claims,source={},paper_profile={},scope={
        'fig8':'Geomean over B=1,2,4,8, separately at each supplied decode checkpoint. Source OOM fields excluded and counted.',
        'fig10':'Geomean over 7 checkpoints; capacity mode with source-selected batches.',
        'fig9':'Geomean over five paper model shapes; source default restore=50; capacity mode.',
        'meaning':'Execution checks passed does not mean published numerical claims reproduced.'})
    for key,path,modelpath in [('source',source,model_source),('paper_profile',paper,model_paper)]:
        rows=list(csv.DictReader((path/'summary.csv').open()));mr=list(csv.DictReader((modelpath/'summary.csv').open()))
        summary={}
        for budget in [1024,2048]:
            subset=[r for r in rows if int(r['budget'])==budget];fig8={};oom=0
            for step in [512,1024,2048,3072,4096,5120,6144]:
                ratios=[]
                for batch in [1,2,4,8]:
                    pair={r['method']:r for r in subset if int(r['decode_step'])==step and r['batch_mode']=='fixed_'+str(batch)}
                    a,b=(pair[k]['decode_total_ms'] for k in ['Ours','Full KV Sparse Compute'])
                    if a and b and float(a)>0 and float(b)>0:ratios.append(float(a)/float(b))
                    else:oom+=1
                fig8[str(step)]=dict(geomean=geomean(ratios),valid_batches=len(ratios))
            ratios=[]
            for step in [512,1024,2048,3072,4096,5120,6144]:
                pair={r['method']:r for r in subset if int(r['decode_step'])==step and r['batch_mode']=='capacity'}
                ratios.append(float(pair['Ours']['throughput_tokens_per_s'])/float(pair['Full KV Sparse Compute']['throughput_tokens_per_s']))
            modratios=[]
            for model in sorted({r['model'] for r in mr}):
                pair={r['method']:r for r in mr if int(r['budget'])==budget and r['model']==model}
                modratios.append(float(pair['Ours']['throughput_tokens_per_s'])/float(pair['Full KV Sparse Compute']['throughput_tokens_per_s']))
            summary[str(budget)]=dict(fig8=fig8,fig8_oom_pairs=oom,fig10_ours_over_sparse=geomean(ratios),fig9_ours_over_sparse=geomean(modratios))
        result[key]=summary
    out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='mode',required=True)
    for name in ['models','fig8']:
        m=sub.add_parser(name);m.add_argument('--output',type=Path,required=True);m.add_argument('--profile',choices=PROFILES,default='source')
    a=sub.add_parser('audit')
    for key in ['source','paper','model-source','model-paper','output']:a.add_argument('--'+key,type=Path,required=True)
    args=p.parse_args()
    if args.mode=='models':models(args.output,args.profile)
    elif args.mode=='fig8':fig8(args.output,args.profile)
    else:audit(args.source,args.paper,args.model_source,args.model_paper,args.output)
