#!/usr/bin/env python3
"""Matched system overhead experiments, capped at 32 CPUs and 200 GB RAM."""
import argparse,copy,csv,hashlib,json,os,re,resource,shlex,subprocess,sys,threading,time
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from build import ROOT,OLD,BUILD,ENV,CY,build,sha,FREQUENCY_MHZ
from payload import generate

def load(p):return json.loads(Path(p).read_text())
def write(p,v):
    p=Path(p);t=p.with_suffix('.tmp');t.write_text(json.dumps(v,indent=2)+'\n');t.replace(p)

def limit_resources():
    cpus=sorted(os.sched_getaffinity(0))[:32];os.sched_setaffinity(0,cpus)
    # Preparation/compiler children are serial. Execution has at most 24
    # simulator processes + this supervisor, each with a 6 GB address-space cap.
    # Thus even mapped/private memory has a conservative <=150 GB bound.
    resource.setrlimit(resource.RLIMIT_AS,(6_000_000_000,6_000_000_000))
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
        os.environ[key]='1'
    return cpus

def process_tree(root):
    procs={}
    for p in Path('/proc').iterdir():
        if not p.name.isdigit():continue
        try:
            stat=(p/'stat').read_text().rsplit(')',1)[1].split()
            procs[int(p.name)]=(int(stat[1]),p)
        except (OSError,IndexError,ValueError):pass
    selected={root}
    while True:
        added={pid for pid,(ppid,_) in procs.items() if ppid in selected}-selected
        if not added:break
        selected|=added
    rss=vms=0
    for pid in selected:
        try:
            fields=dict(line.split(':',1) for line in (procs[pid][1]/'status').read_text().splitlines() if ':' in line)
            rss+=int(fields.get('VmRSS','0 kB').split()[0])*1024
            vms+=int(fields.get('VmSize','0 kB').split()[0])*1024
        except (OSError,KeyError,ValueError):pass
    return selected,rss,vms

def monitor(out,stop,cpus):
    peak=dict(peak_rss_bytes=0,peak_virtual_bytes=0,peak_processes=0,samples=0,
              cpu_affinity=cpus,cpu_limit=32,memory_limit_bytes=200_000_000_000,
              process_address_space_limit_bytes=6_000_000_000,simulator_workers=24,violated=False)
    while not stop.is_set():
        pids,rss,vms=process_tree(os.getpid());peak['samples']+=1
        peak['peak_rss_bytes']=max(peak['peak_rss_bytes'],rss)
        peak['peak_virtual_bytes']=max(peak['peak_virtual_bytes'],vms)
        peak['peak_processes']=max(peak['peak_processes'],len(pids))
        if rss>180_000_000_000 or vms>190_000_000_000:
            peak['violated']=True;write(out/'resources.json',peak)
            for pid in pids-{os.getpid()}:
                try:os.kill(pid,9)
                except ProcessLookupError:pass
            os._exit(2)
        write(out/'resources.json',peak);stop.wait(1)

def compile_case(target):
    upstream=CY/'generators/gemmini/software/gemmini-rocc-tests';common=upstream/'riscv-tests/benchmarks/common'
    cmd=[ENV/'riscv-tools/bin/riscv64-unknown-elf-gcc','-O2','-std=gnu99','-mcmodel=medany',
        '-march=rv64gc','-mabi=lp64d','-nostdlib','-nostartfiles','-static','-fno-builtin-printf',
        '-fno-tree-loop-distribute-patterns','-DBAREMETAL=1','-DPREALLOCATE=1','-DMULTITHREAD=1','-DID_STRING=systembf16',
        *['-I'+str(p) for p in [target,OLD,upstream,common,upstream/'riscv-tests',upstream/'riscv-tests/env']],
        '-T',common/'test.ld',HERE/'workload.c',*sorted(common.glob('*.c')),*sorted(common.glob('*.S')),
        '-lm','-lgcc','-o',target/'workload.elf']
    write(target/'compile_command.json',list(map(str,cmd)))
    with (target/'compile.log').open('w') as f:subprocess.run(list(map(str,cmd)),stdout=f,stderr=subprocess.STDOUT,check=True)

def plan(out):
    prior=ROOT/'results/bf16_all_20261006';old=load(prior/'plan.json')
    config=load(prior/'arguments.json')['config'];config['pcie_latency_ns']=1000.
    config['trace_kind']='paired_system_integration_BF16_RTL_700MHz_with_host_stage_timestamps'
    config['frequency_mhz']=FREQUENCY_MHZ
    # Config controls all retain DDR4 timing except the named variable.
    configs={}
    for name,changes in {'queue4':{'system':{'trans_queue_size':'4','cmd_queue_size':'4'}},
                         'no_refresh':{'timing':{'tREFI':'1000000000'}},
                         'close_page':{'system':{'row_buf_policy':'CLOSE_PAGE'}},
                         'two_channels':{'system':{'channels':'2'}}}.items():
        import configparser
        c=configparser.ConfigParser();c.read(config['dram_config'])
        for section,fields in changes.items():c[section].update(fields)
        dest=out/(name+'.ini')
        with dest.open('w') as f:c.write(f)
        configs[name]=str(dest)
    jobs=[]
    def add(method,batch,variant='base',cfg=None,layout='scatter',cold=0):
        r=next(r for r in old['rows'] if r['family']=='decode' and r['decode_step']==512 and
               r['source_budget']==1024 and r['method']==method and r['batch_mode']=='fixed_'+str(batch))
        w=copy.deepcopy(old['cases'][r['measurement_id']])
        w['source_frequency_mhz']=w['frequency_mhz'];w['frequency_mhz']=FREQUENCY_MHZ
        w['scalesim_compute_us']=sum(c['reference_cycles'] for c in w['scaled_cycles'])*w['layers']/FREQUENCY_MHZ
        w['scalesim_total_us']=w['scalesim_compute_us']+w['scalesim_host_us']
        slug={'Ours':'dycache','Full KV Sparse Compute':'sparse','Full KV Compute':'dense',
            'ALISA':'alisa','SolidAttention':'solid','H-Cache':'hcache','w/o Ours':'without_rp'}[method]
        jobs.append(dict(name=f'{slug}_b{batch}_{variant}',source_id=r['measurement_id'],work=w,
            config=dict(config,**(cfg or {})),layout=layout,cold_host_mode=cold))
    for batch in [1,4]:
        for method in ['Full KV Sparse Compute','Full KV Compute','Ours','ALISA','SolidAttention','H-Cache','w/o Ours']:add(method,batch)
    for method in ['Full KV Sparse Compute','Ours']:
        add(method,1,'fixed30',dict(detailed=False))
        add(method,1,'contiguous',layout='contiguous')
        add(method,1,'linear_pages',layout='linear_pages')
        for name in configs:add(method,1,name,dict(dram_config=configs[name]))
        add(method,1,'inflight1',dict(inflight=1))
        add(method,1,'dma_half',dict(dma_gbps=config['dma_gbps']/2))
    for method in ['ALISA','SolidAttention']:
        for name,cfg in [('nvme80us',dict(nvme_latency_ns=80000)),('pcie_half',dict(pcie_gbps=config['pcie_gbps']/2)),
                         ('pcie_zero_setup',dict(pcie_latency_ns=0)),('host_one_channel',dict(host_dram_config=config['dram_config']))]:
            add(method,1,name,cfg)
    for latency in [0,80000,400000]:
        for mode,label in [(1,'sync'),(2,'prefetch')]:
            add('Ours',1,f'cold_{label}_{latency}ns',dict(nvme_latency_ns=latency),cold=mode)
    assert len(jobs)==46
    write(out/'plan.json',jobs)
    return jobs

def prepare(out,jobs):
    targets={}
    for j in jobs:
        key=j['source_id']+'_'+j['layout']+'_cold'+str(j['cold_host_mode'])
        if key not in targets:
            target=BUILD/(out.name+'_'+key)
            if target.exists():
                m=load(target/'workload.json');assert sha(target/'payload.bin')==m['payload_sha256']
            else:m=generate(target,j['work'],j['layout'],j['cold_host_mode'])
            compile_case(target);targets[key]=(target,m)
        target,m=targets[key];j['target']=str(target);j['manifest']=m
    write(out/'prepared.json',jobs)
    print('PREPARED',len(jobs),'experiments',len(targets),'binaries',flush=True)

def execute(out,j):
    dest=out/'cases'/j['name'];dest.mkdir(parents=True,exist_ok=True)
    if (dest/'result.json').exists():
        provenance=load(dest/'provenance.json')
        if all(sha(p)==h for p,h in provenance.items()):return load(dest/'result.json')
        archive=out/'previous';archive.mkdir(exist_ok=True)
        dest.rename(archive/(j['name']+'_'+str(time.time_ns())))
        dest.mkdir()
    target=Path(j['target']);m=j['manifest'];cfg=dict(j['config'],payload_file=m['payload_file'],payload_base=m['payload_base'],regions=m['regions'])
    write(dest/'config.json',cfg);write(dest/'workload.json',m)
    provenance={str(p):sha(p) for p in [HERE/'run.py',HERE/'payload.py',HERE/'workload.c',BUILD/'simulator-system',
        BUILD/'provenance.json',target/'workload.elf',target/'payload.bin',target/'all_workload.h',Path(cfg['dram_config']),Path(cfg['host_dram_config'])]}
    write(dest/'provenance.json',provenance)
    env=dict(os.environ,DYCACHE_RTL_CONFIG=str(dest/'config.json'),DYCACHE_RTL_OUTPUT=str(dest))
    env.pop('DYCACHE_RTL_REFILL',None);elf=target/'workload.elf';start=time.monotonic()
    print('START',j['name'],flush=True)
    try:
        with (dest/'run.log').open('w') as log,(dest/'simulator.log').open('w') as err:
            proc=subprocess.run([str(BUILD/'simulator-system'),'+permissive','+loadmem='+str(elf),
                '+max-cycles=100000000','+permissive-off',str(elf)],cwd=dest,env=env,stdout=log,stderr=err,timeout=7200)
        log=(dest/'run.log').read_text()
        assert proc.returncode==0 and 'ALL_PASS ' in log,log[-2500:]+(dest/'simulator.log').read_text()[-1000:]
        r={k:int(v) for k,v in re.findall(r'(\w+)=(\d+)',log.split('ALL_PASS ')[1].splitlines()[0])}
        r['operators']=[dict(index=int(i),**dict(zip(['gemm','gather','host','exe','load','store'],map(int,s.split()))))
            for i,s in re.findall(r'ALL_OP (\d+) ([^\n]+)',log)]
        r['system_operators']=[dict(index=int(i),**dict(zip(['gather_issue','gather_fence','gemm_issue','gemm_fence','host_launch','host_wait'],map(int,s.split()))))
            for i,s in re.findall(r'SYSTEM_OP (\d+) ([^\n]+)',log)]
        r['cpu_microbench']={k:int(v) for k,v in re.findall(r'(\w+)=(\d+)',log.split('SYSTEM_CPU ')[1].splitlines()[0])}
        layers=[int(c) for _,c in re.findall(r'ALL_LAYER (\d+) (\d+)',log)]
        assert r['dim']==16 and r['ops']==len(m['entries'])==len(r['operators'])==len(r['system_operators'])
        assert r['checks']==m['expected_checks'] and r['cycles']==sum(layers)
        mem=load(dest/'rtl_memory.json')
        assert abs(mem['cpu_frequency_hz']-FREQUENCY_MHZ*1e6)<1,mem['cpu_frequency_hz']
        expected=sum(bool(h['bytes'])+(bool(h['miss_bytes']) if h['mode']==2 else 0) for h in m['hosts'])
        assert r['submitted']==expected==mem['refills_completed']==len(mem['host_trace'])
        assert mem['refill_bytes']==sum(h['bytes']+h['miss_bytes'] for h in m['hosts'])
        for t in mem['host_trace']:
            stages=['queued','start','nvme_done','host_write_done','host_read_done','pcie_done','device_done','data_visible','ack']
            assert all(t[a]<=t[b] for a,b in zip(stages,stages[1:])),t
            assert 'poll_first' in t and 'poll_last' in t,t
        for side in ['host','device']:
            assert all(t['admitted']==t['completed'] for t in mem[side].get('traffic',{}).values())
            if cfg['detailed']:
                channels=load(dest/side/'dramsim3.json');traffic=mem[side].get('traffic',{})
                for iswrite,metric in [(False,'num_read_cmds'),(True,'num_write_cmds')]:
                    isread=lambda tag:tag.endswith('_read') if side=='device' else tag=='host_to_pcie'
                    assert sum(c[metric] for c in channels.values())==sum(s['admitted'] for k,s in traffic.items() if isread(k)!=iswrite)
        for p,h in provenance.items():assert sha(p)==h,p
        r.update(frequency_mhz=FREQUENCY_MHZ,name=j['name'],method=m['method'],batch=m['batch'],wall_seconds=time.monotonic()-start,passed=True)
        write(dest/'result.json',r);print('PASS',j['name'],r['cycles']/FREQUENCY_MHZ,'us',flush=True)
        return r
    except Exception as e:
        write(dest/'failure.json',dict(error=str(e),wall_seconds=time.monotonic()-start))
        print('FAIL',j['name'],str(e)[-1200:],flush=True);return None

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--jobs',type=int,default=24);p.add_argument('--resume',action='store_true');p.add_argument('--smoke',action='store_true')
    a=p.parse_args();assert 1<=a.jobs<=24
    cpus=limit_resources();out=a.output.resolve();out.mkdir(parents=True,exist_ok=a.resume)
    stop=threading.Event();watch=threading.Thread(target=monitor,args=(out,stop,cpus),daemon=True);watch.start()
    try:
        if not (BUILD/'simulator-system').exists():build()
        for f,h in load(BUILD/'provenance.json').items():assert sha(f)==h,f
        write(out/'clock.json',load(BUILD/'clock.json'))
        if a.resume and (out/'prepared.json').exists():jobs=load(out/'prepared.json')
        else:jobs=plan(out);prepare(out,jobs)
        selected=jobs[:1] if a.smoke else jobs
        failed=[];done=0;started=time.monotonic()
        with ThreadPoolExecutor(max_workers=a.jobs) as pool:
            pending={pool.submit(execute,out,j):j['name'] for j in selected}
            for f in as_completed(pending):
                done+=1
                if f.result() is None:failed.append(pending[f])
                write(out/'progress.json',dict(completed=done,total=len(selected),failed=failed,wall_seconds=time.monotonic()-started))
        write(out/'completed.json',dict(passed=not failed,cases=len(selected),failed=failed,smoke=a.smoke))
        if failed:raise SystemExit(1)
    finally:stop.set();watch.join()
    from report import summarize
    summarize(out)

if __name__=='__main__':main()
