"""GQA full-sparse throughput, maximum batch, and paired two-dense controls."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import signal
import statistics
import subprocess
import threading
import time
import traceback

import torch
from datasets import Dataset
import gqa_cskv_engine as impl
from run import ROOT, write, gpu_state, run_batch
from run_gqa_cskv import capacity, annotate
from suite_fixed60_e2e import check_exclusive
from test_gqa_cskv import kernel_test, model_test


def watch_gpu(out):
    def monitor():
        while True:
            time.sleep(2)
            try:
                check_exclusive()
            except Exception as exc:
                write(out/'gpu_watchdog_stop.json', {'reason':str(exc), 'own_pid':os.getpid()})
                os.kill(os.getpid(), signal.SIGTERM)
                return
    threading.Thread(target=monitor, daemon=True).start()


def choose_local_cpu():
    index=subprocess.check_output(['nvidia-smi','-i',os.environ['CUDA_VISIBLE_DEVICES'],
        '--query-gpu=index','--format=csv,noheader,nounits'],text=True).strip()
    topology=subprocess.check_output(['nvidia-smi','topo','-m'],text=True)
    row=next(line.split() for line in topology.splitlines() if line.startswith('GPU'+index+'\t'))
    affinity,numa=row[-3:-1]
    local=set()
    for part in affinity.split(','):
        endpoints=list(map(int,part.split('-')))
        local.update(range(endpoints[0],endpoints[-1]+1))
    candidates=sorted(local & set(os.sched_getaffinity(0)))
    assert candidates
    def snapshot():
        result={}
        for line in Path('/proc/stat').read_text().splitlines():
            key,*v=line.split()
            if key.startswith('cpu') and key[3:].isdigit():
                v=list(map(int,v));result[int(key[3:])]=(sum(v[:8]),v[3]+v[4])
        return result
    a=snapshot();time.sleep(.2);z=snapshot()
    busy={c:1-(z[c][1]-a[c][1])/max(1,z[c][0]-a[c][0]) for c in candidates}
    cpu=min(candidates,key=lambda c:(busy[c],-c))
    os.sched_setaffinity(0,{cpu})
    return {'cpu':cpu,'numa_node':int(numa),'sampled_busy_fraction':busy[cpu]}


def checked_run(engine,text,variant,method,batch):
    check_exclusive()
    result=annotate(run_batch(engine,text,method,batch,16,64),variant,engine.dense_layers)
    check_exclusive()
    assert result['peak_memory_allocated_bytes']<=43.5*2**30
    assert result['peak_memory_reserved_bytes']<=43.5*2**30
    return result


def aggregate(folder):
    rows=[json.loads(p.read_text()) for p in sorted(folder.glob('run*.json'))]
    assert rows
    return {'batch':rows[0]['batch'],'dense_layers':rows[0]['dense_layers'],
        'repeats':len(rows),'decode_tokens_per_second':statistics.median(r['decode_tokens_per_second'] for r in rows),
        'mean_itl_ms':statistics.median(sum(r['decode_step_seconds'])/len(r['decode_step_seconds'])*1000 for r in rows),
        'request_tokens_per_second_including_prefill':statistics.median(r['request_output_tokens_per_second'] for r in rows),
        'peak_allocated_gib':max(r['peak_memory_allocated_bytes'] for r in rows)/2**30,
        'peak_reserved_gib':max(r['peak_memory_reserved_bytes'] for r in rows)/2**30,
        'cache_gib_per_sequence':sum(r['cuda'] for r in rows[0]['cache_storage_bytes'])/rows[0]['batch']/2**30,
        'decode_throughput_repeats':[r['decode_tokens_per_second'] for r in rows]}


def summarize(out):
    folders=['dycache_all_sparse','original_all_sparse','dycache_2dense_reference','original_2dense_reference']
    if (out/'dycache_all_sparse_bs22').exists():folders.append('dycache_all_sparse_bs22')
    data={name:aggregate(out/name) for name in folders}
    ours=data['dycache_all_sparse'];base=data['original_all_sparse']
    old=data['dycache_2dense_reference'];oldbase=data['original_2dense_reference']
    fixed=data.get('dycache_all_sparse_bs22',ours)
    result={'measurements':data,
        'all_sparse_dycache_vs_all_sparse_baseline':ours['decode_tokens_per_second']/base['decode_tokens_per_second'],
        'all_sparse_dycache_vs_2dense_dycache':ours['decode_tokens_per_second']/old['decode_tokens_per_second'],
        'fixed_bs22_all_sparse_vs_2dense_dycache':fixed['decode_tokens_per_second']/old['decode_tokens_per_second'],
        'all_sparse_dycache_vs_2dense_baseline_diagnostic':ours['decode_tokens_per_second']/oldbase['decode_tokens_per_second'],
        'scope':'Measured uninstrumented wall time of complete simplified 32-layer decoder; decode TPS excludes prefill. Same-GPU two-dense controls use one repeat; full-sparse maximum-batch methods use three repeats. All-sparse changes the attention approximation; no quality validation against two-dense is claimed.'}
    write(out/'summary.json',result)
    lines=['# GQA CSKV-50%: all 32 decode layers sparse','',
        'Llama-3.1-8B-Instruct, L40S, FP16, 15,360-token context, 1,024-token Quest budget, 43.5 GiB common allocator budget. DyCache restores 30 latent rows per sequence in every layer; current Down has B rows and packed Up has 31B rows. Prefill remains full causal attention. Async work and actual stream waits remain in wall time.','',
        '| Configuration | BS | Decode tokens/s | Mean ITL ms | Repeats | Cache GiB/seq |',
        '|---|---:|---:|---:|---:|---:|']
    labels={'dycache_all_sparse':'DyCache, 32 sparse (maximum BS)',
        'original_all_sparse':'Full KV + Quest, 32 sparse (maximum BS)',
        'dycache_2dense_reference':'DyCache, 2 dense + 30 sparse (paired control)',
        'original_2dense_reference':'Full KV + Quest, 2 dense + 30 sparse (paired control)',
        'dycache_all_sparse_bs22':'DyCache, 32 sparse (fixed BS=22)'}
    for name,row in data.items():
        lines.append(f"| {labels[name]} | {row['batch']} | {row['decode_tokens_per_second']:.2f} | {row['mean_itl_ms']:.2f} | {row['repeats']} | {row['cache_gib_per_sequence']:.3f} |")
    lines+=['',f"All-sparse DyCache / all-sparse Full KV: **{result['all_sparse_dycache_vs_all_sparse_baseline']:.3f}x**.",
        f"All-sparse DyCache / two-dense DyCache, own maximum BS: **{result['all_sparse_dycache_vs_2dense_dycache']:.3f}x**.",
        f"Fixed BS=22, all-sparse / two-dense DyCache: **{result['fixed_bs22_all_sparse_vs_2dense_dycache']:.3f}x**.", '',
        'Throughput uses 16 warm-up + 64 measured steps per run. Full-sparse maximum batches are verified by complete prefill and all 80 decode steps; the next larger batch fails allocation or full prefill. Raw timings, generated tokens, memory measurements and capacity failures are retained. One repeat is used for the paired controls and fixed-BS diagnostic, three for the primary all-sparse methods.', '',
        'CSKV compressed-cache correctness is checked against full KV using the same factors and the same all-sparse attention policy. This does not validate quality after removing the two dense layers. Residency and 30 misses are controlled, as in the prior experiment.', '']
    if (out/'profiling/provenance.json').exists():
        lines+=['The initial throughput-only run was followed by a separate measured CUDA-event profile. Its phase timings are not rescaled to the uninstrumented decode ITL.', '',
            '- [Quest selection and decode throughput](selection_and_throughput.png)',
            '- [Latency breakdown](latency_breakdown.png)',
            '- [Detailed profile report](profile_report.md)', '',
            'The stable `restore30_suite1` result path now points to this full-sparse suite. Original two-dense figures and complete raw data are preserved in `../restore30_suite1_2dense_archive/`.', '']
    else:
        lines+=['No figures or event-instrumented breakdown are generated in this throughput-only run.', '']
    (out/'README.md').write_text('\n'.join(lines))
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();out=args.out
    out.mkdir(parents=True,exist_ok=False);sources=out/'sources';sources.mkdir()
    files=list(ROOT.glob('gqa_*.py'))+list(ROOT.glob('gqa_*.cu'))+[ROOT/n for n in [
        'run_gqa_all_sparse.py','run_gqa_cskv.py','test_gqa_cskv.py','run.py','suite_fixed60_e2e.py',
        'fixed60_e2e.py','engine.py','cache.py','quest_backend.py']]
    for path in files:shutil.copy2(path,sources/path.name)
    check_exclusive();watch_gpu(out)
    torch.set_num_threads(1);torch.set_grad_enabled(False);torch.manual_seed(20261006)
    old=json.loads((ROOT/'results/gqa_cskv50/restore30_suite1/provenance.json').read_text())
    provenance={'host':platform.node(),'gpu_uuid':os.environ['CUDA_VISIBLE_DEVICES'],
        'gpu_before':gpu_state(),'cpu_affinity':choose_local_cpu(),'torch':torch.__version__,
        'cuda':torch.version.cuda,'model':impl.MODEL,'dtype':'float16','context':15360,
        'attention_budget':1024,'memory_budget_gib':43.5,'dense_layers':0,'sparse_layers':32,
        'warmup':16,'measured_decode_steps':64,'throughput_only':True,
        'restore_rows_per_sequence_per_sparse_layer':30,'down_weight_shape':[512,4096],
        'up_weight_shape':[1024,512],'latent_shape_per_token':[2,512],
        'checkpoint_files':old['checkpoint_files'],'checkpoint_training':old['checkpoint_training'],
        'cskv_recent_exact_window':0,'quantization_bits':16,
        'source_hashes':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sources.iterdir()},
        'scope':'All 32 decode layers sparse. Same GPU and software for new runs and paired two-dense controls; full causal prefill. Controlled static 30-row restoration in every sparse layer; no quality claim.'}
    write(out/'provenance.json',provenance)
    engine=None
    try:
        torch.cuda.set_per_process_memory_fraction(43.5*2**30/torch.cuda.get_device_properties(0).total_memory)
        write(out/'kernel_correctness.json',kernel_test());check_exclusive()
        engine=impl.GQAEngine(dense_layers=0)
        arrow=Path(old['prompt_source']['path'])
        text='\n\n'.join(Dataset.from_file(str(arrow))['text'])
        assert hashlib.sha256(text.encode()).hexdigest()==old['prompt_source']['text_sha256']
        engine.prompts(text,1);provenance['prompt_source']=old['prompt_source']
        write(out/'provenance.json',provenance)
        write(out/'model_correctness.json',model_test(engine,text,8))
        maximum={}
        for variant,method,name in [('dycache','dycache','dycache_all_sparse'),('original','fullkv','original_all_sparse')]:
            check_exclusive();engine.activate(variant)
            folder=out/name;folder.mkdir()
            batch,row=capacity(engine,text,method,folder)
            annotate(row,variant,0);maximum[name]=batch;write(folder/'run1.json',row)
            print('ALL_SPARSE_CAPACITY_THROUGHPUT',name,batch,row['decode_tokens_per_second'],flush=True)
            for repeat in (2,3):
                row=checked_run(engine,text,variant,method,batch)
                write(folder/f'run{repeat}.json',row)
                print('THROUGHPUT',name,repeat,row['decode_tokens_per_second'],flush=True)
        write(out/'maximum_batches.json',maximum)
        if maximum['dycache_all_sparse']!=22:
            engine.activate('dycache');folder=out/'dycache_all_sparse_bs22';folder.mkdir()
            row=checked_run(engine,text,'dycache','dycache',22);write(folder/'run1.json',row)
            print('FIXED_BS22',row['decode_tokens_per_second'],flush=True)
        engine.release();engine.dense_layers=2
        for variant,method,batch,name in [('dycache','dycache',22,'dycache_2dense_reference'),
                                         ('original','fullkv',13,'original_2dense_reference')]:
            engine.activate(variant);folder=out/name;folder.mkdir()
            row=checked_run(engine,text,variant,method,batch);write(folder/'run1.json',row)
            print('PAIRED_2DENSE',name,row['decode_tokens_per_second'],flush=True)
        engine.release();check_exclusive()
        result=summarize(out);provenance.update(complete=True,gpu_after=gpu_state())
        write(out/'provenance.json',provenance);print('SUMMARY',json.dumps(result),flush=True)
    except Exception as exc:
        write(out/'failure.json',{'error':str(exc),'traceback':traceback.format_exc()})
        raise


if __name__=='__main__':main()
