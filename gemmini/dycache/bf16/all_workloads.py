"""Enumerate every row of the reference decode/model sweeps, then scale it."""
import copy,csv,json,math
from pathlib import Path
from types import SimpleNamespace
from experiment import ROOT,REF,MODEL,Recorder,Backend,Compute,hashes,source_env,STEPS
from paper import model_environment

SLUG={'Full KV Sparse Compute':'sparse_kv','Full KV Compute':'dense_kv','ALISA':'alisa',
      'SolidAttention':'solidattention','H-Cache':'hcache','w/o Ours':'without_rp','Ours':'dycache'}

def enumerate_source(out):
    # Reuse the completed, hash-checked native reference decode sweep.
    native=ROOT/'results/bf16_source_20261006'
    validation=json.loads((native/'validation.json').read_text())
    for p,h in validation['source_hashes'].items():
        import hashlib
        assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h,p
    rows=[];env,args=model_environment()
    source_models={m.name:m for m in env['MODEL_SHAPES']+env['MHA_UNDER20_MODEL_SHAPES']}
    llama=source_models['Llama2-7B']
    with (native/'summary.csv').open() as f:
        for r in csv.DictReader(f):
            assert r['profile']=='source'
            batch=int(r['selected_batch_size'])
            if batch==0:batch=int(r['batch_mode'].split('_')[1])
            rows.append(dict(family='decode',model=vars(llama),method=r['method'],source_batch=batch,
                source_budget=int(r['budget']),source_context=int(r['total_kv_len']),source_restore=int(r['restore_hidden_per_request']),
                decode_step=int(r['decode_step']),batch_mode=r['batch_mode'],source_status=r['status'],
                source_compute_ms=float(r['compute_ms']),source_total_ms=float(r['decode_total_ms'])))
    args.frequency=500e6;args.include_weight_memory=True;args.memory_budget_gb=48.
    backend=Backend(out/'native_models_scalesim');comp=Compute(backend);cache={};native_rows=[]
    for budget in [1024,2048]:
        args.attention_budget=budget;args.kv_fraction=budget/10240;args.hidden_fraction=1-args.kv_fraction
        for model in source_models.values():
            ours=env['evaluate_method'](args,comp,cache,model,'Ours')
            for method in env['METHOD_ORDER']:
                forced=int(ours['selected_batch_size']) if method in ['ALISA','SolidAttention'] else None
                r=dict(ours) if method=='Ours' else env['evaluate_method'](args,comp,cache,model,method,forced)
                r.update(budget=budget);native_rows.append(r)
                rows.append(dict(family='models',model=vars(model),method=method,source_batch=max(1,int(r['selected_batch_size'])),
                    source_budget=budget,source_context=args.seq_len,source_restore=int(r['restore_hidden_per_request']),
                    decode_step=0,batch_mode='capacity',source_status=r.get('status','ok'),
                    source_compute_ms=r['compute_ms'],source_total_ms=r['decode_total_ms']))
    with (out/'native_models.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=sorted(set().union(*(r.keys() for r in native_rows))));w.writeheader();w.writerows(native_rows)
    assert len(source_models)==8 and len(rows)==602
    for i,r in enumerate(rows):r['workload_id']=f'w{i:04d}'
    return rows

def scaled_graph(row,scale=16):
    source=MODEL['ModelShape'](**row['model'])
    heads=math.ceil(source.num_heads/scale);hidden=heads*(source.hidden_size//source.num_heads)
    active=MODEL['active_intermediate_size'](source)
    f=max(16,int(math.floor(active*hidden/source.hidden_size/16+.5))*16)
    model=MODEL['ModelShape'](source.name+'-scaled',hidden,heads,heads,1,f,source.param_count_b)
    args=SimpleNamespace(seq_len=row['source_context']//scale,attention_budget=row['source_budget']//scale,
        alisa_dram_budget_fraction=.5,alisa_recompute_ratio=.01,recompute_ratio=.01)
    batch=row['source_batch'];restore=round(row['source_restore']/scale)
    ops=[copy.deepcopy(x) for x in MODEL['compute_per_layer'](args,Recorder(),{},model,batch,row['method'],restore).items]
    labels=[('q_proj',-1,-1),('kv_proj',-1,-1)]
    for request in range(batch):
        for head in range(heads):labels.extend([('qk',head,request),('av',head,request)])
    labels.extend([('o_proj',-1,-1),('gate_up',-1,-1),('down',-1,-1)])
    recompute=MODEL['alisa_recompute_tokens'](args) if row['method']=='ALISA' else 0
    if recompute:labels.append(('alisa_restore',-1,-1))
    assert len(ops)==len(labels),(row,len(ops),len(labels))
    for i,(op,(name,head,request)) in enumerate(zip(ops,labels)):op.update(name=name,head=head,request=request,ordinal=i)
    selected=min(args.seq_len+1,args.attention_budget)
    kv_bytes=batch*selected*2*hidden*2
    host_bytes=0;host_mode=0;miss_bytes=0
    if row['method']=='ALISA':
        host_bytes=batch*max(0,int(selected*.5)-recompute)*2*hidden*2;host_mode=1
    elif row['method']=='SolidAttention':
        host_bytes=kv_bytes;host_mode=2
        miss_bytes=math.ceil(host_bytes*.2/64)*64
    return dict(method=row['method'],model=source.name,hidden=hidden,heads=heads,head_dim=hidden//heads,
        intermediate=f,layers=1,batch=batch,restore=restore,context=args.seq_len,budget=args.attention_budget,
        recompute=recompute,ops=ops,scale=scale,array=16,page_tokens=2,frequency_mhz=500,sram_kib=[64,256,256],
        host_bytes=host_bytes,host_mode=host_mode,miss_bytes=miss_bytes,
        dtype='BF16 operands; FP32 accumulation/output',source_hashes=hashes(),
        scaling=dict(heads='ceil(source heads / 16)',head_dim='preserved',hidden='scaled heads * head_dim',
            intermediate='nearest 16 elements to preserve active FFN/hidden ratio',context='floor(source / 16)',
            budget='source / 16',restore='round(source / 16)',batch='preserved',layers='one measured layer',
            array='16x16',sram='Focus logical 64/256/256 KiB'))

def signature(w):
    import hashlib
    keys=['method','hidden','heads','intermediate','layers','batch','restore','context','budget','recompute',
          'ops','array','page_tokens','frequency_mhz','sram_kib','host_bytes','host_mode','miss_bytes']
    return hashlib.sha256(json.dumps({k:w[k] for k in keys},sort_keys=True).encode()).hexdigest()[:16]
