"""Validate paired evidence and report exposed time separately from service."""
import argparse,csv,json,math,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from build import sha,FREQUENCY_MHZ

def load(p):return json.loads(Path(p).read_text())
def csv_write(p,rows):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=sorted(set().union(*(r.keys() for r in rows))));w.writeheader();w.writerows(rows)

def summarize(root):
    root=Path(root);jobs=load(root/'prepared.json');rows=[];host_rows=[];operator_rows=[];checked={}
    byname={j['name']:j for j in jobs}
    def verify(path,h):
        if path not in checked:checked[path]=sha(path)
        assert checked[path]==h,path
    for j in jobs:
        dest=root/'cases'/j['name']
        if not (dest/'result.json').exists():continue
        r=load(dest/'result.json');m=load(dest/'workload.json');mem=load(dest/'rtl_memory.json')
        assert r['passed'] and r['frequency_mhz']==FREQUENCY_MHZ
        assert abs(mem['cpu_frequency_hz']-FREQUENCY_MHZ*1e6)<1
        for p,h in load(dest/'provenance.json').items():verify(p,h)
        for p,h in m['source_hashes'].items():verify(p,h)
        assert m['fp32_only_outputs']>0
        if mem['refill_bytes']:
            blob=Path(m['payload_file']).read_bytes();base=m['payload_base']
            for h in m['hosts']:
                if not h['bytes']:continue
                assert not any(blob[h['dest']-base:h['dest']-base+h['bytes']])
                assert any(blob[h['source']-base:h['source']-base+h['bytes']])
            if m['cold_host_mode']:
                assert all(not e['rows'] for e in m['entries'] if e['name']=='kv_proj')
        row=dict(frequency_mhz=FREQUENCY_MHZ,name=j['name'],method=m['method'],batch=m['batch'],total_us=r['cycles']/FREQUENCY_MHZ,
                 gemm_us=sum(o['gemm'] for o in r['operators'])/FREQUENCY_MHZ,hot_gather_us=0.,cold_gather_us=0.,host_block_us=0.,
                 operand_sha256=m['operand_sha256'],host_bytes=mem['refill_bytes'],checks=r['checks'])
        for e,o,s in zip(m['entries'],r['operators'],r['system_operators']):
            if e['rows']:row['hot_gather_us' if e['name'] in ['qk','av'] else 'cold_gather_us']+=o['gather']/FREQUENCY_MHZ
            if m['hosts'][e['layer']]['bytes']:row['host_block_us']+=o['host']/FREQUENCY_MHZ
            assert s['gemm_issue']+s['gemm_fence']<=o['gemm']
            assert s['gather_issue']+s['gather_fence']<=o['gather']
            operator_rows.append(dict(case=j['name'],operator=e['name'],index=o['index'],m=e['m'],n=e['n'],k=e['k'],
                                      gather_rows=e['rows'],**{k:v/FREQUENCY_MHZ for k,v in s.items() if k!='index'}))
        parts=['gemm_us','hot_gather_us','cold_gather_us','host_block_us']
        row['control_us']=row['total_us']-sum(row[k] for k in parts)
        assert row['control_us']>=0
        row['system_us']=row['total_us']-row['gemm_us']
        for field in ['gather_issue','gather_fence','gemm_issue','gemm_fence','host_launch','host_wait']:
            row[field+'_us']=sum(s[field] for s in r['system_operators'])/FREQUENCY_MHZ
        b=r['cpu_microbench'];n=b['iterations']
        for field in ['commands','serialized','fences']:
            row['cpu_'+field+'_ns_per_iteration']=(b[field]-b['empty'])*(1000/FREQUENCY_MHZ)/n
        row['host_service_us']=0.;row['host_after_first_poll_us']=0.
        for i,h in enumerate(mem['host_trace']):
            tck=mem['dram_tck_ns'];stages=['queued','start','nvme_done','host_write_done','host_read_done','pcie_done','device_done','data_visible','ack']
            assert all(h[a]<=h[b] for a,b in zip(stages,stages[1:]))
            hr=dict(case=j['name'],transfer=i,bytes=h['bytes'],**{k:h[k] for k in stages+['poll_first','poll_last']})
            for a,b in zip(stages,stages[1:]):hr[a+'_to_'+b+'_us']=(h[b]-h[a])*tck/1000
            hr['service_to_ack_us']=(h['ack']-h['queued'])*tck/1000
            hr['after_first_poll_us']=max(0,h['ack']-max(h['poll_first'],h['queued']))*tck/1000
            hr['before_first_poll_us']=hr['service_to_ack_us']-hr['after_first_poll_us']
            hr['hidden_before_first_poll_percent']=100*hr['before_first_poll_us']/hr['service_to_ack_us']
            row['host_service_us']+=hr['service_to_ack_us'];row['host_after_first_poll_us']+=hr['after_first_poll_us']
            host_rows.append(hr)
        before,after=mem['phases']
        total_reads=read_hits=refreshes=0
        for side in ['host','device']:
            for metric in ['bytes','admitted','blocked_attempts']:
                row[side+'_'+metric]=sum(s[metric]-before[side].get('traffic',{}).get(tag,{}).get(metric,0)
                    for tag,s in after[side].get('traffic',{}).items())
        if j['config']['detailed']:
            a=load(dest/'phase_0_begin.json');b=load(dest/'phase_0_end.json')
            for channel,st in b.items():
                for key in ['num_read_cmds','num_write_cmds','num_read_row_hits','num_write_row_hits','num_ref_cmds']:
                    row[key]=row.get(key,0)+st.get(key,0)-a[channel].get(key,0)
            total_reads=row['num_read_cmds'];read_hits=row['num_read_row_hits']
            row['read_row_hit_percent']=100*read_hits/total_reads if total_reads else 0.
        rows.append(row)
    assert rows
    pairs=[];lookup={r['name']:r for r in rows}
    for r in rows:
        base_name='_'.join(r['name'].split('_')[:2])+'_base'
        if base_name==r['name'] or base_name not in lookup:continue
        b=lookup[base_name]
        assert b['operand_sha256']==r['operand_sha256']
        if byname[r['name']]['layout'] in ['contiguous','linear_pages']:
            a=byname[r['name']]['manifest']['entries'];bb=byname[base_name]['manifest']['entries']
            assert [[e[k] for k in ['a','b','c','expected','m','n','k']] for e in a]==[[e[k] for k in ['a','b','c','expected','m','n','k']] for e in bb]
        pairs.append(dict(case=r['name'],baseline=base_name,baseline_us=b['total_us'],actual_us=r['total_us'],
                          delta_us=r['total_us']-b['total_us'],delta_percent=100*(r['total_us']/b['total_us']-1)))
    for latency in [0,80000,400000]:
        sync='dycache_b1_cold_sync_'+str(latency)+'ns';pre='dycache_b1_cold_prefetch_'+str(latency)+'ns'
        if sync not in lookup or pre not in lookup:continue
        a,b=lookup[sync],lookup[pre]
        assert a['operand_sha256']==b['operand_sha256'] and a['host_bytes']==b['host_bytes']
        pairs.append(dict(case=pre,baseline=sync,baseline_us=a['total_us'],actual_us=b['total_us'],
                          delta_us=b['total_us']-a['total_us'],delta_percent=100*(b['total_us']/a['total_us']-1)))
    comparisons=[]
    for batch in [1,4]:
        if f'sparse_b{batch}_base' not in lookup:continue
        b=lookup[f'sparse_b{batch}_base']
        for slug in ['dense','dycache','alisa','solid','hcache','without_rp']:
            if f'{slug}_b{batch}_base' not in lookup:continue
            r=lookup[f'{slug}_b{batch}_base']
            c=dict(case=r['name'],baseline=b['name'],batch=batch)
            for k in ['total_us','gemm_us','hot_gather_us','cold_gather_us','host_block_us','control_us','system_us']:
                c['delta_'+k]=r[k]-b[k]
            c['system_increment_over_sparse_percent']=100*c['delta_system_us']/b['total_us']
            c['total_increment_over_sparse_percent']=100*c['delta_total_us']/b['total_us']
            comparisons.append(c)
    csv_write(root/'summary.csv',rows)
    if pairs:csv_write(root/'pairs.csv',pairs)
    if host_rows:csv_write(root/'host_transfers.csv',host_rows)
    if comparisons:csv_write(root/'method_comparisons.csv',comparisons)
    csv_write(root/'operator_breakdown.csv',operator_rows)
    resources=load(root/'resources.json');assert not resources['violated']
    assert len(resources['cpu_affinity'])<=32 and resources['peak_rss_bytes']<200_000_000_000
    complete=len(rows)==len(jobs)
    validation=dict(passed=complete,completed=len(rows),expected=len(jobs),verified_artifacts=len(checked),
        numerical_output_checks=sum(r['checks'] for r in rows),host_transfers=len(host_rows),
        resource_limits_passed=True,frequency_mhz=FREQUENCY_MHZ,full_model_e2e=False,report_sha256=sha(__file__),
        runtime_dependencies={str(p):sha(p) for p in [Path(__file__).resolve().parents[2]/'build/bf16/include'/n
            for n in ['gemmini.h','gemmini_params.h','gemmini_testutils.h']]})
    (root/'validation.json').write_text(json.dumps(validation,indent=2)+'\n')
    text=['# 系统集成开销对照测试','',f'完成 {len(rows)}/{len(jobs)} 个配置；校验 {validation["numerical_output_checks"]:,} 个 FP32 输出。',
          '所有时间为缩小单层的模拟时间（µs）；16×16 BF16/FP32，700 MHz。',
          'CPU/RoCC、DMA、SoC 路径实际执行 RTL；PCIe/NVMe 使用时序模型。','',
          '| 方法 | batch | GEMM含普通DMA | 热KV gather | cold hidden gather | host阻塞 | 控制 | 层时间 |',
          '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        if not r['name'].endswith('_base'):continue
        text.append('| '+r['method']+' | '+str(r['batch'])+' | '+' | '.join(f'{r[k]:.3f}' for k in
            ['gemm_us','hot_gather_us','cold_gather_us','host_block_us','control_us','total_us'])+' |')
    text+=['','| 配置 | 对照 | 总时间差µs | 相对对照 |','|---|---|---:|---:|']
    for p in pairs:text.append(f'| {p["case"]} | {p["baseline"]} | {p["delta_us"]:+.3f} | {p["delta_percent"]:+.3f}% |')
    text+=['','| DyCache / Sparse同batch比较 | 额外系统区间µs | 额外系统 / Sparse层时间 | 总时间增量 |',
           '|---|---:|---:|---:|']
    for c in comparisons:
        if c['case'].startswith('dycache_'):
            text.append(f'| batch {c["batch"]} | {c["delta_system_us"]:+.3f} | {c["system_increment_over_sparse_percent"]:+.3f}% | {c["total_increment_over_sparse_percent"]:+.3f}% |')
    text+=['','| cold-hidden输入传输 | 服务至ackµs | 首次AXI轮询后未readyµs | CPU host区间µs | 层时间µs |',
           '|---|---:|---:|---:|---:|']
    for r in rows:
        if '_cold_' in r['name']:
            text.append('| '+r['name']+' | '+' | '.join(f'{r[k]:.3f}' for k in
                ['host_service_us','host_after_first_poll_us','host_block_us','total_us'])+' |')
    if 'sparse_b1_base' in lookup:
        r=lookup['sparse_b1_base']
        text+=['',f'CPU微基准（Sparse batch=1，128次，已扣空循环）：配置命令的每次增量 {r["cpu_commands_ns_per_iteration"]:.3f} ns；每次命令后同步 {r["cpu_serialized_ns_per_iteration"]:.3f} ns；空fence每次增量 {r["cpu_fences_ns_per_iteration"]:.3f} ns。',
               '这些是该Rocket/裸机循环的摊销增量，受分支/流水状态影响，不等同单条指令固定延迟或OS驱动成本。']
    text+=['','host_transfers.csv 给出 queued→start→NVMe→host写→host读→PCIe→device写→data-visible→ack 时间戳。',
           'before/after-first-poll 根据完成描述符首次 AXI 读区分；它是硬件可观察的轮询边界，CPU wait 区间另计。',
           '各请求服务时间可能重叠，不能累计后加到层时间。PCIe阶段包含其链路排队。',
           'operator_breakdown.csv 的 gemm_issue 是整个 tiled_matmul helper 调用，包含内部同步、命令生成和背压；gemm_fence 是 helper 返回后的额外 fence，常已没有等待。gather_issue也可能包含背压。这些量不能分别等同纯CPU和全部DRAM成本。',
           'CPU微基准在层计时与数值检查结束后运行，测配置指令、每指令同步及空fence，减去空循环成本。',
           'contiguous 保留地址分配、数值和无关存储布局，跳过显式gather；linear_pages保留相同gather序列，改变物理页顺序。',
           'cold-host对照用新传入hidden作为恢复GEMM实际输入；不是只在层尾检查staging。同步与预取对照搬相同字节、做相同恢复计算。',
           'cold-host与默认无host对照同时改变了hidden供应路径，因此应优先用sync/prefetch匹配差解释重叠。',
           '跨方法对照保留源数据流的合成布局：SolidAttention直接接收连续KV，Sparse/DyCache执行散页gather；层时间差包含这些打包/供应路径假设，不能解释成所有真实架构上的固定差值。',
           'fixed30保留30ns延迟；no_refresh把tREFI延长到此实验不发生刷新；这些是诊断对照，各净增量不能直接相加。','',
           'two_channels仍保留相同的全局DMA admission带宽，主要测试映射/并行性变化，不代表将端到端可用带宽直接翻倍。host通道利用率应看实际channel_requests，不能仅由配置通道数推断。','',
           f'资源：固定 {len(resources["cpu_affinity"])} 个CPU；实际峰值RSS {resources["peak_rss_bytes"]/1e9:.3f} GB；峰值进程树虚拟内存 {resources["peak_virtual_bytes"]/1e9:.3f} GB。',
           '准备/编译串行，执行最多24个单线程RTL进程。每进程6GB地址空间硬上限；24个仿真加监督进程的保守上限150GB。','',
           '范围：合成地址、shape replay、单层；不代表原128×128 BF16设计的完整模型E2E。',
           '当前bare-metal平台没有OS驱动、虚拟地址翻译/page walk、IOMMU或真实PCIe/NVMe控制器，因此这些协议/软件开销没有实测。']
    (root/'REPORT.md').write_text('\n'.join(text)+'\n')
    print('SYSTEM_REPORT',len(rows),'/',len(jobs),'resources passed',flush=True)
    return validation

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('results',type=Path);a=p.parse_args();summarize(a.results)
