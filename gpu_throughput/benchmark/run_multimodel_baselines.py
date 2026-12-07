"""Real GPU measurements for one model in the seven-model cache suite."""
import argparse
from contextlib import contextmanager
import fcntl
from collections import defaultdict
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import shutil
import statistics
import time
import traceback
import torch
from datasets import Dataset
from multimodel_registry import ASSETS, PACKAGE, RECORDED, ROOT, MODELS, METHODS, model_config_hash, model_path
from multimodel_engine import Engine
from gpu_monitor import watch_gpu
from athena_runtime import check_exclusive, choose_local_cpu

def save(p,x):p.write_text(json.dumps(x,indent=2)+'\n')

def source_text():
    folder = ASSETS/'prompt'
    source = json.loads((folder/'source.json').read_text())
    source['path'] = str(folder/source['filename'])
    text = '\n\n'.join(Dataset.from_file(source['path'])['text'])
    assert hashlib.sha256(text.encode()).hexdigest()==source['text_sha256'];return text,source

@contextmanager
def measurement_lock(enabled):
    if not enabled:
        yield;return
    directory = PACKAGE/'runs'
    directory.mkdir(exist_ok=True)
    path = directory/'timing.lock'
    with path.open('a') as handle:
        start=time.perf_counter();fcntl.flock(handle,fcntl.LOCK_EX)
        print('TIMING_LOCK_WAIT_SECONDS',round(time.perf_counter()-start,3),flush=True)
        try:yield
        finally:fcntl.flock(handle,fcntl.LOCK_UN)

@torch.inference_mode()
def measure(e,text,method,batch,warmup=16,steps=64,profile=False,audit=False):
    check_exclusive();e.activate(method);e.allocate(method,batch,audit)
    prompts=e.prompts(text,batch);torch.cuda.reset_peak_memory_stats();tokens=e.prefill(prompts)
    initial=tokens.cpu().tolist();e.profile=profile
    if profile:
        e.phase_event_pool=[(torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)) for _ in range(e.L*16+10)]
        for a,z in e.phase_event_pool:a.record();z.record()
    elapsed,phases,generated=[],[],[]
    with measurement_lock(not audit):
        for s in range(warmup+steps):
            e.phase_events=[];torch.cuda.synchronize();start=time.perf_counter();tokens=e.decode(tokens,s);torch.cuda.synchronize();dt=time.perf_counter()-start
            assert torch.isfinite(e.last_logits).all().item(),{'model':e.key,'method':method,'step':s,'nonfinite_logits':True}
            generated.append(tokens.cpu().tolist())
            if s>=warmup:
                elapsed.append(dt)
                if profile:
                    p=defaultdict(float)
                    for name,a,z in e.phase_events:p[name]+=a.elapsed_time(z)
                    p['between_stages_host_sync']=dt*1000-sum(p.values());assert p['between_stages_host_sync']>=-1e-5,p
                    phases.append(dict(p))
            if (s+1)%16==0:print('STEP',e.key,method,batch,s+1,'/',warmup+steps,round(dt*1000,3),'ms',flush=True)
    row={'status':'complete','model':e.key,'method':method,'batch':batch,'context':e.context,'budget':e.budget,
         'query_heads':e.QH,'kv_heads':e.KH,'layers':e.L,'architecture':'GQA' if e.gqa else 'MHA',
         'variant':e.variant,'warmup':warmup,'steps':steps,'profile':profile,'audit_only':audit,
         'decode_step_seconds':elapsed,'tokens_s':batch*steps/sum(elapsed),'mean_itl_ms':statistics.mean(elapsed)*1000,
         'initial_token_ids':initial,'generated_token_ids':generated,'finite_logits_checked_after_timing':True,
         'prompt_sha256':hashlib.sha256(prompts.numpy().tobytes()).hexdigest(),'prefill_seconds':e.prefill_seconds,
         'peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30,'peak_reserved_gib':torch.cuda.max_memory_reserved()/2**30,
         'maximum_gpu_budget_gib':43.5,'complete_model_decode':True,'prefill_in_throughput':False}
    assert max(row['peak_allocated_gib'],row['peak_reserved_gib'])<=43.5
    if method in ('ours','without_rp','hcache'):
        values=[v for c in e.caches for v in c.metrics['restored_rows'][warmup*e.L:]]
        assert len(values)==batch*steps*e.L;row['restored_rows_per_sequence_layer']={'mean':statistics.mean(values),'min':min(values),'max':max(values)}
        if method in ('ours','without_rp'):row['packed_projection_rows']=batch*(e.R+1);row['down_projection_rows']=batch if e.gqa else None
    if method=='alisa':
        row['recompute_policy']=e.policy;row['host_to_gpu_bytes_per_step']=sum(t.numel()*2 for t in e.host_selected)
    if method=='solidattention':
        hit=[]
        for s in range(warmup,warmup+steps):
            for l in range(e.L):
                a=e.solid_positions[(s+l-1)%5][512:];b=e.solid_positions[(s+l)%5][512:]
                hit.append(float(torch.isin(b,a).float().mean()))
        row['dynamic_prediction_hit_rate']=statistics.mean(hit)
        row['host_to_gpu_bytes_per_step']=batch*e.L*(1024+103)*e.D*4
        row['scope']='Controlled previous-selection CPU prefetch, 512 local/init + 512 dynamic, ~80% dynamic prediction; correction copies 103 rows, including at most one redundant row. Real-prefill KV and complete original-weight decoder, predefined selection, not official SolidAttention or natural Quest.'
    if profile:row['phase_samples_ms']=phases;row['phases_ms']={k:statistics.mean(p[k] for p in phases) for k in phases[0]}
    if audit:
        assert len(e.audit_rows)==steps*e.L,{'method':method,'checks':len(e.audit_rows),'expected':steps*e.L}
        row['all_layer_attention_and_restoration_checks']=e.audit_rows
    e.profile=False;e.release();check_exclusive();return row

def estimate_max(e,method):
    # Conservative starting allocation estimate only; reported capacity is tested.
    if method=='hcache':payload=e.L*e.context*e.H*2
    elif method=='dense_fullkv':payload=e.L*(e.context+e.max_steps+16)*2*e.D*2
    elif method=='sparse_fullkv':payload=e.L*(e.context+e.max_steps+16)*2*e.D*2
    else:payload=e.L*e.context*(.1*2*e.D+.9*e.state_dim)*2
    metadata=0 if method=='dense_fullkv' else e.L*math.ceil((e.context+e.max_steps+16)/16/16)*2*16*e.D*2
    free=43.5*2**30-torch.cuda.memory_allocated();return max(1,int(free/(payload+metadata))+2)

def main():
    p=argparse.ArgumentParser();p.add_argument('--model',choices=list(MODELS),required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--smoke',action='store_true');p.add_argument('--methods',nargs='+',choices=METHODS,default=METHODS)
    p.add_argument('--recorded-batches', action='store_true',
                   help='Use the reported Fig. 18 batches instead of re-searching capacity')
    args=p.parse_args();out=args.out
    config_sha256 = model_config_hash(args.model)
    reference_batches = None
    if args.recorded_batches:
        recorded = RECORDED/'baseline'/args.model/'capacity.json'
        reference_batches = {name: info['maximum_batch'] for name, info in json.loads(recorded.read_text()).items()}
    if not args.smoke and reference_batches is None and 'ours' not in args.methods:
        if any(method in args.methods for method in ('alisa', 'solidattention')):
            p.error('Capacity search for ALISA and SolidAttention requires Ours or --recorded-batches')
    out.mkdir(parents=True,exist_ok=False);check_exclusive();watch_gpu(out)
    affinity=choose_local_cpu();torch.set_num_threads(1);torch.set_grad_enabled(False);torch.manual_seed(20261010)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    torch.cuda.set_per_process_memory_fraction(43.5*2**30/torch.cuda.get_device_properties(0).total_memory)
    sources=out/'sources';sources.mkdir()
    for name in ['run_multimodel_baselines.py','multimodel_engine.py','multimodel_kernels.py','multimodel_quest.py','multimodel_quest.cu','multimodel_registry.py','gpu_monitor.py','athena_runtime.py']:
        shutil.copy2(ROOT/name,sources/name)
    text,prompt_source=source_text();prov={'complete':False,'actual_gpu_measurement':True,'simulation':False,'host':platform.node(),'gpu_uuid':os.environ['CUDA_VISIBLE_DEVICES'],'gpu_name':torch.cuda.get_device_properties(0).name,'gpu_total_memory_bytes':torch.cuda.get_device_properties(0).total_memory,
        'model_key':args.model,'model_label':MODELS[args.model]['label'],'model_path':str(model_path(args.model)),
        'torch':torch.__version__,'cuda':torch.version.cuda,'cpu_affinity':affinity,'context':15360,'budget':1024,'memory_budget_gib':43.5,
        'residency':.1,'smoke_only':args.smoke,'methods':args.methods,'prompt_source':prompt_source,
        'batch_policy':'recorded' if reference_batches is not None else 'capacity search',
        'precision':'BF16 original weights/residuals/MLP; FP16 Quest Q/K/V/cache/hidden; FP16 CSKV Down/Up if GQA. BF16 reduced-precision reduction disabled.',
        'measurement':'Complete synchronized decode, prefill excluded; 3 repetitions of 16 warmup + 64 timed steps, separate 8/16 profiles; actual exposed waits, no latency subtraction or rescaling.',
        'scope':'Simplified controlled static-residency mechanisms, not official ALISA/H-Cache/SolidAttention ports or natural policy/quality validation. All layers sparse except Dense+FullKV. ALISA/SolidAttention match Ours maximum batch; remaining methods use actual maximum batch under the same 43.5 GiB allocator cap.',
        'concurrent_setup':'Independent GPUs on separate NUMA nodes may prefill concurrently; non-audit warmup/timed loops are serialized with a shared flock timing lock. Only empty GPUs used, direct-NVML exclusivity watchdog.',
        'source_hashes':{x.name:hashlib.sha256(x.read_bytes()).hexdigest() for x in sources.iterdir()}}
    save(out/'provenance.json',prov);e=None
    try:
        e=Engine(args.model);prov.update(layers=e.L,hidden_size=e.H,query_heads=e.QH,kv_heads=e.KH,head_dim=128,architecture='GQA' if e.gqa else 'MHA',recompute_policy=e.policy)
        save(out/'model_config.json',e.model.config.to_dict())
        checks={}
        for method in args.methods:
            r=measure(e,text,method,1,0,2 if args.smoke else 20,audit=True);save(out/f'validation_{method}.json',r);checks[method]={'passed':True,'checks':len(r['all_layer_attention_and_restoration_checks'])}
            print('VALIDATION',args.model,method,'passed',flush=True)
        save(out/'correctness.json',{'passed':True,'methods':checks,'scope':'Independent historical full-prefill KV operands for every restored attention layer, exact CPU prefetch/correction operands, dense batched-vs-sequence reference, finite complete logits. No quality-equivalence claim across original and CSKV weights.'})
        capacities={}
        order=['ours']+[m for m in args.methods if m!='ours']
        order=[m for m in order if m in args.methods]
        for method in order:
            folder=out/method;folder.mkdir();trials=[]
            if args.smoke or reference_batches is not None or method in ('alisa','solidattention'):
                if args.smoke:
                    bs=1
                elif reference_batches is not None:
                    bs=reference_batches[method]
                else:
                    bs=capacities['ours']['maximum_batch']
                row=measure(e,text,method,bs,1 if args.smoke else 16,2 if args.smoke else 64);trials.append({'batch':bs,'status':'complete'})
            else:
                e.activate(method);start=estimate_max(e,method)
                for bs in range(start,0,-1):
                    try:
                        row=measure(e,text,method,bs);trials.append({'batch':bs,'status':'complete'});break
                    except torch.cuda.OutOfMemoryError as exc:
                        trials.append({'batch':bs,'status':'oom','reason':str(exc)});e.release();gc.collect();torch.cuda.empty_cache();print('CAPACITY_OOM',args.model,method,bs,flush=True)
                else:raise RuntimeError(f'No runnable batch for {method}')
            capacities[method]={'maximum_batch':bs,'matched_to_ours':method in ('alisa','solidattention'),'trials':trials};save(folder/'run1.json',row)
            print('THROUGHPUT',args.model,method,1,row['tokens_s'],flush=True)
        save(out/'capacity.json',capacities)
        if not args.smoke:
            for rep in [2,3]:
                for method in order if rep==3 else order[::-1]:
                    row=measure(e,text,method,capacities[method]['maximum_batch']);save(out/method/f'run{rep}.json',row);print('THROUGHPUT',args.model,method,rep,row['tokens_s'],flush=True)
        for method in order:
            row=measure(e,text,method,capacities[method]['maximum_batch'],1 if args.smoke else 8,2 if args.smoke else 16,profile=True)
            save(out/method/'breakdown.json',row);print('BREAKDOWN',args.model,method,row['mean_itl_ms'],flush=True)
        e.release();prov.update(complete=True,factor_provenance=e.factor_provenance,model_config_sha256=config_sha256)
        save(out/'provenance.json',prov)
    except BaseException:
        save(out/'failure.json',{'traceback':traceback.format_exc()})
        if e is not None:e.profile=False;e.release()
        raise

if __name__=='__main__':
    main()
