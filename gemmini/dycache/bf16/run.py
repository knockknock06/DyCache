#!/usr/bin/env python3
"""Run source-shaped BF16 operators on the newly elaborated Gemmini SoC."""
import argparse, hashlib, json, os, re, shutil, subprocess, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from build import ROOT, BUILD, CY, ENV
from experiment import graph, Backend
from payload import generate

SIM = BUILD/'simulator-bf16'
METHODS = {'ours':'Ours','full_sparse':'Full KV Sparse Compute'}
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

class TypedBackend(Backend):
    """SCALE-Sim 1-byte element accounting -> BF16/BF16/FP32 capacity.

    Original reference sweeps deliberately retain upstream word_size=1.
    This adapter is only for the explicitly typed, scaled configuration.
    """
    def call(self,m,n,k):
        from scalesim.memory.double_buffered_scratchpad_mem import double_buffered_scratchpad
        old=double_buffered_scratchpad.set_params
        def typed(obj,*args,**kwargs):
            assert not args and kwargs.get('word_size',1)==1
            for name,width in [('ifmap_buf_size_bytes',2),('filter_buf_size_bytes',2),('ofmap_buf_size_bytes',4)]:
                kwargs[name]//=width
            return old(obj,**kwargs)
        double_buffered_scratchpad.set_params=typed
        try:return super().call(m,n,k)
        finally:double_buffered_scratchpad.set_params=old

def compile_case(target):
    upstream=CY/'generators/gemmini/software/gemmini-rocc-tests'
    common=upstream/'riscv-tests/benchmarks/common'
    # The include directory must correspond to this new BF16 elaboration.
    shutil.copytree(upstream/'include',BUILD/'include',dirs_exist_ok=True)
    shutil.copyfile(BUILD/'gemmini_params.h',BUILD/'include/gemmini_params.h')
    cmd=[ENV/'riscv-tools/bin/riscv64-unknown-elf-gcc','-O2','-std=gnu99','-mcmodel=medany',
        '-march=rv64gc','-mabi=lp64d','-nostdlib','-nostartfiles','-static',
        '-fno-builtin-printf','-fno-tree-loop-distribute-patterns','-DBAREMETAL=1',
        '-DPREALLOCATE=1','-DMULTITHREAD=1','-DID_STRING=focusbf16',
        '-I'+str(target),'-I'+str(BUILD),'-I'+str(upstream),'-I'+str(common),
        '-I'+str(upstream/'riscv-tests'),'-I'+str(upstream/'riscv-tests/env'),
        '-T',common/'test.ld',ROOT/'bf16/workload.c',
        *sorted(common.glob('*.c')),*sorted(common.glob('*.S')),
        '-lm','-lgcc','-o',target/'focus-baremetal']
    (target/'compile_command.json').write_text(json.dumps(list(map(str,cmd)),indent=2)+'\n')
    with (target/'compile.log').open('w') as f:subprocess.run(list(map(str,cmd)),stdout=f,stderr=subprocess.STDOUT,check=True)

def execute(item):
    dest,target,w,cfg=item
    dest.mkdir()
    cfg.update(payload_file=w['payload_file'],payload_base=w['payload_base'],regions=w['regions'])
    (dest/'config.json').write_text(json.dumps(cfg,indent=2)+'\n')
    shutil.copyfile(target/'workload.json',dest/'workload.json')
    provenance=json.loads((BUILD/'provenance.json').read_text())
    provenance.update({str(p):digest(p) for p in [target/'payload.bin',target/'focus-baremetal',
        target/'focus_workload.h',ROOT/'bf16/run.py',ROOT/'bf16/workload.c',ROOT/'bf16/payload.py']})
    provenance.update(w['source_hashes'])
    for p,h in provenance.items():assert digest(p)==h, 'Changed build input: '+p
    (dest/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
    env=dict(os.environ,DYCACHE_RTL_CONFIG=str(dest/'config.json'),DYCACHE_RTL_OUTPUT=str(dest))
    env.pop('DYCACHE_RTL_REFILL',None)
    elf=target/'focus-baremetal'
    cmd=[str(SIM),'+permissive','+loadmem='+str(elf),'+max-cycles=100000000','+permissive-off',str(elf)]
    start=time.monotonic();print(dest.name,'START',flush=True)
    with (dest/'run.log').open('w') as out,(dest/'simulator.log').open('w') as err:
        proc=subprocess.run(cmd,cwd=dest,env=env,stdout=out,stderr=err,timeout=14400)
    log=(dest/'run.log').read_text()
    meta=dict(passed=False,returncode=proc.returncode,wall_seconds=time.monotonic()-start)
    (dest/'run_meta.json').write_text(json.dumps(meta,indent=2)+'\n')
    assert proc.returncode==0 and 'FOCUS_PASS ' in log,log[-3000:]+(dest/'simulator.log').read_text()[-1000:]
    r={k:int(v) for k,v in re.findall(r'(\w+)=(\d+)',log.split('FOCUS_PASS ')[1].splitlines()[0])}
    r['operators']=[dict(index=int(i),**dict(zip(['gemm','gather','activation','wait','exe','load','store'],map(int,s.split()))))
        for i,s in re.findall(r'FOCUS_OP (\d+) ([^\n]+)',log)]
    r['layer_cycles']=[int(c) for _,c in re.findall(r'FOCUS_LAYER (\d+) cycles=(\d+)',log)]
    assert r['dim']==16 and r['ops']==len(w['entries'])==len(r['operators'])
    assert r['checks']==w['expected_checks'] and r['cycles']==sum(r['layer_cycles'])
    assert all(x['gemm']>0 and x['exe']>0 for x in r['operators'])
    mem=json.loads((dest/'rtl_memory.json').read_text())
    assert mem['refills_completed']==r['submitted']==sum(e['refill_bytes']>0 for e in w['entries'])
    assert len(mem['phases'])==2*w['layers']
    for side in ['host','device']:
        traffic=mem[side].get('traffic',{})
        assert all(s['completed']==s['admitted'] for s in traffic.values())
        if cfg['detailed']:
            channels=json.loads((dest/side/'dramsim3.json').read_text())
            isread=lambda k:k.endswith('_read') if side=='device' else k=='host_to_pcie'
            for write,key in [(False,'num_read_cmds'),(True,'num_write_cmds')]:
                assert sum(c[key] for c in channels.values())==sum(s['admitted'] for k,s in traffic.items() if isread(k)!=write)
    for p,h in provenance.items():assert digest(p)==h,p
    r.update(latency_us=r['cycles']/cfg['frequency_mhz'],gemm_us=sum(x['gemm'] for x in r['operators'])/cfg['frequency_mhz'],
        gather_us=sum(x['gather'] for x in r['operators'])/cfg['frequency_mhz'])
    (dest/'result.json').write_text(json.dumps(r,indent=2)+'\n')
    meta['passed']=True;(dest/'run_meta.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(dest.name,'PASS',r['latency_us'],'us',flush=True)
    return r

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--smoke',action='store_true');p.add_argument('--controls',action='store_true')
    p.add_argument('--methods',nargs='+',choices=METHODS,default=list(METHODS));p.add_argument('--jobs',type=int,default=2)
    p.add_argument('--step',type=int,default=512);p.add_argument('--budget',type=int,choices=[1024,2048],default=1024)
    a=p.parse_args();out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    base=dict(dram_config=str(ROOT/'configs/rtl_1ch.ini'),host_dram_config=str(ROOT/'configs/rtl_host_2ch.ini'),
        detailed=True,dma_gbps=128/6,inflight=32,quantum=4,host_qd=16,nvme_gbps=6.9,pcie_gbps=7.877,
        nvme_latency_ns=80000,array_dim=16,frequency_mhz=500,scratchpad_bytes=524288,accumulator_bytes=262144,
        l2_bytes=524288,axi_bits=64,trace_kind='source_shape_BF16_RTL_requests',
        host_model='No refill policy/trace in source; controls explicitly add sensitivity assumptions')
    backend=TypedBackend(out/'scalesim16_bf16',array=16,sram_kib=[64,256,256],m_tile=128)
    source_backend=Backend(out/'scalesim16_source_units',array=16,sram_kib=[64,256,256],m_tile=128)
    jobs=[];references={}
    for slug in a.methods:
        w=graph(METHODS[slug],step=a.step,budget=a.budget)
        for op in w['ops']:op['head']=(op['ordinal']-2)//2 if op['name'] in ('qk','av') else -1
        if a.smoke:
            w.update(layers=1,restore=0,ops=[dict(m=m,n=n,k=k,name='smoke'+str(i),ordinal=i,head=-1,activation=0)
                for i,(m,n,k) in enumerate([(1,16,32),(5,19,33),(1,16,1376)])])
        w['scaled_typed_cycles']=[backend.operator(op) for op in w['ops']]
        w['scaled_source_unit_cycles']=[source_backend.operator(op) for op in w['ops']]
        references[slug]=w
        variants=[('scatter',True,True,False)]
        if a.controls and not a.smoke:
            variants += [('contiguous',False,True,False),('fixed_dram',True,False,False)]
            if slug=='ours':variants += [('refill_sensitivity',True,True,True)]
        for variant,scatter,detailed,refill in variants:
            name=slug+'_'+variant
            target=BUILD/(out.name+'_'+name)
            manifest=generate(target,w,scatter=scatter,refill=refill)
            compile_case(target)
            jobs.append((out/name,target,manifest,dict(base,detailed=detailed,variant=variant)))
        if a.smoke:break
    (out/'reference.json').write_text(json.dumps(references,indent=2)+'\n')
    with ThreadPoolExecutor(max_workers=a.jobs) as pool:list(pool.map(execute,jobs))
    (out/'completed.json').write_text(json.dumps(dict(passed=True,cases=len(jobs)),indent=2)+'\n')

if __name__=='__main__':main()
