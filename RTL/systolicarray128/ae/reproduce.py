#!/usr/bin/env python3
"""Portable, pinned WS128 reproduction. Standard library only."""
import argparse, csv, gzip, hashlib, json, os, re, shutil, subprocess, sys, tarfile, tempfile, time
from pathlib import Path
# Repository root of systolicarray128 and the synthesis step -> top-module map.
ROOT=Path(__file__).resolve().parents[1]
TOPS={'fma':'fpnew_bf16_fp32_fma','mesh':'sa_baseline2_bf16_fp32','om':'operand_mem_ws2m','chip':'chip_ws_std'}
# SHA-256 of a file, streamed in 4 MiB chunks.
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
# Write an object as pretty JSON, creating parent directories.
def dump(p,obj):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(obj,indent=2)+'\n')
# Run a command (echoed), optionally capturing stdout/stderr into a log file.
def call(cmd,cwd,log=None,env=None):
 print('+', ' '.join(map(str,cmd)),flush=True)
 if log:
  with Path(log).open('w') as f: subprocess.run(list(map(str,cmd)),cwd=cwd,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
 else: subprocess.run(list(map(str,cmd)),cwd=cwd,env=env,check=True)
# Expand filelist_<name>.f: drop comments, substitute ${WS128_ROOT}, check every path exists inside ROOT.
def filelist(name):
 out=[]
 for line in (ROOT/f'filelist_{name}.f').read_text().splitlines():
  line=line.strip()
  if not line or line.startswith('#'):continue
  line=line.replace('${WS128_ROOT}',str(ROOT));p=Path(line.removeprefix('+incdir+'))
  assert p.resolve().is_relative_to(ROOT) and p.exists(),line
  assert '${' not in line,line
  out.append(line)
 return out

# Integrity check: SHA256 manifest, filelists, provenance pins and the single-weight-register PE structure.
def verify():
 # every published file must match ae/SHA256.json
 m=json.loads((ROOT/'ae/SHA256.json').read_text())
 for n,h in m.items():assert sha(ROOT/n)==h,'Hash mismatch: '+n
 # all five filelists must resolve to existing in-repo paths
 for n in ('rtl','fma','mesh','om','chip'):filelist(n)
 # original-source provenance pins
 for n,h in json.loads((ROOT/'ae/PROVENANCE.json').read_text()).items():assert sha(ROOT/n)==h['sha256'],n
 # the PE must still be the single-weight-register (non double-buffered) version
 assert re.search(r'logic\s+\[W_A-1:0\]\s+w_reg', (ROOT/'sources/baseline_ws/PE/bf16_fp32/pe_baseline_bf16_fp32.sv').read_text())
 print(f'PASS: {len(m)} files; local filelists; single-weight-register PE')

# Environment check: EDA tools on PATH, PDK root set, MMMC library files present.
def doctor():
 for exe in ('vcs','genus','tclsh'):
  if not shutil.which(exe):raise RuntimeError(f'Missing {exe}; load the licensed tool environment first')
 if not os.environ.get('N28_PDK_ROOT'):raise RuntimeError('Set N28_PDK_ROOT (licensed PDK, not included)')
 # Source the unchanged library lists in tclsh; neutralize only EDA commands.
 tcl='proc unknown {args} {return {}}\nif {[catch {source {'+str(ROOT/'flow/tsmcn28_mmmc_mem.tcl')+'}} err]} {puts stderr $err; exit 1}\nputs {PASS: all MMMC library, LEF and QRC files exist}\n'
 subprocess.run(['tclsh'],input=tcl,text=True,check=True,capture_output=False)

# Build the per-step Genus environment (filelists, macro wrappers, budgets, ILM hand-offs) and save plan.json.
def plan(work,cpus):
 # expanded filelists for each step
 work.mkdir(parents=True,exist_ok=True);gen=work/'generated';gen.mkdir(exist_ok=True)
 for name in TOPS:(gen/f'{name}.f').write_text('\n'.join(filelist(name))+'\n')
 # generate the operand-memory macro wrapper and rename it for the ws2m module
 call([sys.executable,ROOT/'flow/gen_cfg_wraps.py',gen,'om','128','1','10240','mono'],ROOT)
 src=gen/'om_wrap_d128b1q10240_mono.sv';wrap=gen/'om_wrap_ws2m.sv';wrap.write_text(src.read_text().replace('operand_mem_u','operand_mem_ws2m'))
 # Synthesis flow: FMA mapped leaf -> full mesh + ILM; SRAM + ILM -> chip.
 common=dict(LEAF_NETLISTS='',MACRO_WRAPPERS='',MACRO_NETLISTS='',MACRO_MODULES='',ELAB_PARAMS='',ILM_GEN='',ILM_READS='',BUDGET_IN_DEF='0.05',BUDGET_OUT_DEF='0.05',BUDGET_IN_RULES='',BUDGET_OUT_RULES='',SYN_MAX_CPUS=str(cpus),CLK_PERIOD_NS='1.428',CLK_UNCERTAINTY_NS='0.02',MMMC_FILE=str(ROOT/'flow/tsmcn28_mmmc_mem.tcl'))
 # per-step overrides: fma leaf, mesh (fma as macro, ILM out), om (ILM out), chip (consumes both ILMs)
 jobs={}
 for name,top in TOPS.items():
  d=work/'syn'/name;e=dict(common,STEP_NAME=name,TOP_MODULE=top,FILELIST=str(gen/f'{name}.f'),REPORTS_DIR=str(d/'reports'),OUTPUTS_DIR=str(d/'outputs'))
  if name=='fma':e.update(BUDGET_IN_DEF='0.1',BUDGET_IN_RULES='c_i*:0.20')
  if name=='mesh':e.update(ELAB_PARAMS='D 128 TRI 8',ILM_GEN='1',MACRO_WRAPPERS=str(ROOT/'flow/fma_macro_wrap.sv'),MACRO_NETLISTS=str(work/'syn/fma/outputs/fpnew_bf16_fp32_fma_impl.mapped.v'),MACRO_MODULES='fpnew_bf16_fp32_fma_impl')
  if name=='om':e.update(ELAB_PARAMS='D 128 N_BLK 1 DEPTH_AB 10240 DEPTH_OB 10240',ILM_GEN='1')
  if name=='chip':e.update(ELAB_PARAMS='D 128 TRI 8 DEPTH 10240',BUDGET_IN_DEF='0',BUDGET_OUT_DEF='0',MACRO_WRAPPERS=f'{ROOT}/flow/mesh_ws_wrap_d128.sv {wrap}',ILM_READS=f'sa_baseline2_bf16_fp32_impl={work}/syn/mesh/outputs/ilm;operand_mem_ws2m_mono_impl={work}/syn/om/outputs/ilm')
  jobs[name]=e
 dump(work/'plan.json',jobs);return jobs

# Copy a (possibly gzipped) netlist while renaming exactly one module declaration.
def rename_module(src,dst,old,new):
 text=gzip.open(src,'rt').read() if str(src).endswith('.gz') else src.read_text()
 text,n=re.subn(r'\bmodule\s+'+re.escape(old)+r'\b','module '+new,text,count=1)
 assert n==1,f'Module {old} missing in {src}'
 dst.write_text(text)

# Post-process a finished step: produce the *_impl netlist / ILM + SDC that the next step imports.
def finish_leaf(d,kind):
 top=TOPS[kind];out=d/'outputs';sentinel=out/'elaborated_top.txt';old=sentinel.read_text().strip() if sentinel.exists() else top
 if kind=='fma':rename_module(out/f'{top}.mapped.v',out/f'{top}_impl.mapped.v',old,top+'_impl')
 if kind in ('mesh','om'):
  impl=top+('_mono_impl' if kind=='om' else '_impl');ilm=out/'ilm'
  candidates=list(ilm.glob(f'{top}.ilm.v'))+list(ilm.glob(f'{top}.ilm.v.gz'));assert len(candidates)==1
  rename_module(candidates[0],ilm/f'{impl}.v',old,impl)
  sdcs=list(ilm.glob('*.SS.setup_view.ilm.sdc'));assert len(sdcs)==1
  shutil.copy2(sdcs[0],ilm/f'{impl}.sdc')

# Run the four Genus steps in order (fma -> mesh -> om -> chip), skipping steps already completed with identical inputs.
def synthesis(work,cpus,selected=None):
 jobs=plan(work,cpus)
 for name,e in jobs.items():
  if selected and name not in selected:continue
  d=work/'syn'/name;d.mkdir(parents=True,exist_ok=True)
  # fingerprint = hashes of all synthesis inputs + the step environment
  fingerprint=hashlib.sha256(json.dumps({'sources':{n:h for n,h in json.loads((ROOT/'ae/SHA256.json').read_text()).items() if n.startswith(('sources/','rtl/','flow/','filelist_'))},'env':e},sort_keys=True).encode()).hexdigest()
  done=d/'SUCCESS.json'
  if done.exists():
   rec=json.loads(done.read_text());assert rec['fingerprint']==fingerprint,'Inputs changed: choose a new --work directory'
   for n,h in rec['outputs'].items():assert sha(d/n)==h
   print('Verified completed step:',name);continue
  if (d/'syn.log').exists():raise RuntimeError(f'Incomplete prior step at {d}; preserve it and use a new --work directory')
  # launch Genus with the step environment and check the log for completion
  env=dict(os.environ,**e);env['TMPDIR']=str(work/'tmp');Path(env['TMPDIR']).mkdir(exist_ok=True)
  call(['genus','-no_gui','-overwrite','-f',ROOT/'flow/run_syn_step_ilm.tcl'],d,d/'syn.log',env)
  log=(d/'syn.log').read_text(errors='replace')
  assert f'=== Done: {name} step' in log,'Incomplete synthesis'
  skipped=re.findall(r'^STEP: syn_(map|opt) skipped.*',log,re.M)
  # A chip consisting only of imported mapped ILMs is already mapped. The
  # original flow emits SYNTH-27 for syn_map, then successfully runs syn_opt.
  assert not skipped or (name=='chip' and skipped==['map'] and 'already synthesized to mapped gates' in log and "Done incrementally optimizing 'chip_ws_std" in log),skipped
  for suffix in ('area_summary','qor','power'):assert (d/f'reports/{TOPS[name]}_{suffix}.rpt').stat().st_size>100
  finish_leaf(d,name)
  # structural sanity: 16384 FMA macros in the mesh, two ILMs read by the chip
  if name=='mesh':
   assert 'STEP: locking macro module: fpnew_bf16_fp32_fma_impl' in log
   report=(d/f'reports/{TOPS[name]}_area_hier.rpt').read_text()
   assert len(re.findall(r'^\s+gen_row\[\d+\]\.gen_col\[\d+\]\.u_pe_u_fma_u_impl\s',report,re.M))==16384
  if name=='chip':assert len(re.findall(r'^STEP: read_ilm_from_files ',log,re.M))==2
  # record output hashes so a rerun can verify instead of redoing the step
  outputs={str(f.relative_to(d)):sha(f) for f in (d/'outputs').rglob('*') if f.is_file()}
  dump(done,dict(fingerprint=fingerprint,outputs=outputs,completed=time.time()))

# VCS compile of the full-RTL chip + GEMM testbench, then run the selected workloads and check PASS.
def rtl(work,depth=10240,wls=(1,)):
 d=work/f'rtl_d128_q{depth}';d.mkdir(parents=True,exist_ok=True)
 assert not (d/'compile.log').exists(),'Use a fresh --work directory for a new RTL run'
 (d/'rtl.f').write_text('\n'.join(filelist('rtl'))+'\n')
 env=dict(os.environ,TMPDIR=str(work/'tmp'));Path(env['TMPDIR']).mkdir(exist_ok=True)
 # compile with the chip configuration defines
 call(['vcs','-full64','-sverilog','-timescale=1ns/1ps','+notimingcheck','+define+CFG_D=128','+define+CFG_TRI=8',f'+define+CFG_DEPTH={depth}','-f',d/'rtl.f','-top','tb_chip_ws_std_gemm','-o','simv'],d,d/'compile.log',env)
 # run each workload; require PASS, no errors, and all 16384 outputs matched
 for wl in wls:
  call([d/'simv',f'+WL={wl}'],d,d/f'sim_wl{wl}.log',env)
  s=(d/f'sim_wl{wl}.log').read_text();assert '*** PASS ***' in s and not re.search(r'FAIL|TIMEOUT|Error-',s)
  matches=re.findall(r'golden=(\d+) matched=(\d+) stream=(\d+)',s)
  assert matches and all(a==b==c=='16384' for a,b,c in matches),matches
 dump(d/'SUCCESS.json',dict(depth=depth,workloads=list(wls),check='original tolerant unordered golden plus exact output count',logs={f.name:sha(f) for f in d.glob('*.log')}))

# Parse Genus area/QoR/power reports of one block into a flat metrics dict.
def metrics(folder,top):
 a=(folder/f'{top}_area_summary.rpt').read_text();q=(folder/f'{top}_qor.rpt').read_text();pw=(folder/f'{top}_power.rpt').read_text()
 row=re.search(r'^\S+\s+NA\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)',a,re.M);assert row
 slacks=re.findall(r'^\s*(?:SS.setup_view\s+)?(?:clk|cg_enable_group_clk)\s+(-?[\d.]+)\s+(-?[\d.]+)\s+(\d+)',q,re.M)
 # Continuation lines in QoR contain additional clock groups; report_timing is also checked.
 timing=(folder/f'{top}_timing.rpt').read_text();tm=re.search(r'Path 1: (?:MET|VIOLATED) \((-?[\d.]+) ps\)',timing)
 vals=[float(x[0]) for x in slacks] or ([float(tm[1])] if tm else []);assert vals
 powrow=re.search(r'^\s*Subtotal\s+([\deE+.\-]+)\s+([\deE+.\-]+)\s+([\deE+.\-]+)\s+([\deE+.\-]+)',pw,re.M);assert powrow
 unit=re.search(r'Power Unit:\s+(\w+)',pw)[1];scale={'W':1,'mW':.001}[unit]
 return dict(cells=int(row[1]),cell_area_um2=float(row[2]),net_area_um2=float(row[3]),reported_total_area_um2=float(row[4]),wns_ps=min(vals),vectorless_power_W=float(powrow[4])*scale)

# Aggregate mesh/om/chip metrics (archived or fresh) into ws128.json / ws128.csv.
def report(work,fresh=False):
 rows={k:metrics(work/'syn'/k/'reports' if fresh else ROOT/'reports'/k,TOPS[k]) for k in ('mesh','om','chip')}
 folder=work/'syn/chip/reports' if fresh else ROOT/'reports/chip'
 hier=(folder/'chip_ws_std_area_hier.rpt').read_text()
 # glue area = chip cell area minus the two imported ILM blocks
 def ilm_area(module):
  m=re.search(r'^\s+\S+\s+'+module+r'\s+\d+\s+([\d.]+)',hier,re.M);assert m;return float(m[1])
 glue=rows['chip']['cell_area_um2']-ilm_area('sa_baseline2_bf16_fp32_impl')-ilm_area('operand_mem_ws2m_mono_impl')
 result=dict(configuration=dict(D=128,PEs=16384,TRI=8,PE_weight_buffers=1,SRAM_banks_per_partition=2,SRAM_bytes=20*1024**2,SRAM_macros=1280,period_ns=1.428,depth_per_bank=10240),blocks=rows,top_glue_area_um2=glue,whole_chip_area_mm2=(rows['mesh']['cell_area_um2']+rows['om']['cell_area_um2']+glue)/1e6,whole_chip_wns_ps=min(v['wns_ps'] for v in rows.values()),power_method='Genus vectorless; no Joules workload measurement',source='fresh workspace' if fresh else 'archived raw Genus reports')
 out=work/'results';dump(out/'ws128.json',result)
 with (out/'ws128.csv').open('w') as f:
  writer=csv.DictWriter(f,fieldnames=['block',*rows['mesh']]);writer.writeheader();writer.writerows(dict(block=k,**v) for k,v in rows.items())
 print(json.dumps(result,indent=2));return result

# Reassemble and extract the archived raw EDA tarballs, verifying every file hash.
def unpack(work):
 m=json.loads((ROOT/'reference/RAW_MANIFEST.json').read_text());dest=work/'original';dest.mkdir(parents=True,exist_ok=True)
 for name,entry in m.items():
  parts=entry.get('archive_parts',[entry['archive']])
  with tempfile.TemporaryFile() as joined:
   for part in parts:
    with (ROOT/part).open('rb') as f:shutil.copyfileobj(f,joined)
   joined.seek(0)
   with tarfile.open(fileobj=joined,mode='r:gz') as tar:
    for item in tar:
     q=dest/item.name;assert item.isfile() and q.resolve().is_relative_to(dest)
     assert not q.exists(),f'Refusing to overwrite {q}'
     q.parent.mkdir(parents=True,exist_ok=True)
     with tar.extractfile(item) as src,q.open('wb') as out:shutil.copyfileobj(src,out)
   for f,rec in entry['files'].items():assert sha(dest/name/f)==rec['sha256']
 print('PASS: original archives extracted and verified:',dest)

# CLI entry point: dispatch one of the reproduction commands.
def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('command',choices=['verify','doctor','plan','report','unpack','rtl','synthesis','full']);ap.add_argument('--work',type=Path,default=ROOT/'work');ap.add_argument('--cpus',type=int,default=16);ap.add_argument('--depth',type=int,choices=[4096,10240],default=10240);ap.add_argument('--wl',type=int,nargs='+',choices=[1,2],default=[1]);ap.add_argument('--steps',nargs='+',choices=list(TOPS));ap.add_argument('--fresh-reports',action='store_true');args=ap.parse_args();w=args.work.resolve()
 if args.command not in ('verify','doctor'):w.mkdir(parents=True,exist_ok=True)
 if args.command=='verify':verify()
 elif args.command=='doctor':doctor()
 elif args.command=='plan':plan(w,args.cpus)
 elif args.command=='report':report(w,args.fresh_reports)
 elif args.command=='unpack':unpack(w)
 elif args.command=='rtl':verify();rtl(w,args.depth,args.wl)
 elif args.command=='synthesis':verify();doctor();synthesis(w,args.cpus,args.steps)
 else:verify();doctor();rtl(w,10240,args.wl);synthesis(w,args.cpus);report(w,True)
if __name__=='__main__':main()
