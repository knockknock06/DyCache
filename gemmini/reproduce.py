#!/usr/bin/env python3
"""Relocatable entry point for the exact 700 MHz / 96-pair paper campaign."""
import argparse, hashlib, importlib.util, json, os, re, shlex, shutil, subprocess, sys, tarfile, time
from pathlib import Path
# Package root (this directory) and the pinned Gemmini commit the hardware was generated from.
ROOT=Path(__file__).resolve().parent
COMMIT='78e280533f27f1ab35932ecab66b48870c2679b7'

# Stream a file through SHA-256 in 4 MiB chunks and return the hex digest.
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
# Read a JSON file.
def load(p):return json.loads(Path(p).read_text())
# Write a JSON file, creating parent directories as needed.
def dump(p,obj):p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(obj,indent=2)+'\n')
# Run a command in cwd, echoing it; optionally redirect all output to a log file.
def call(cmd,cwd,log=None,env=None):
 print('+',' '.join(map(str,cmd)),flush=True)
 if log:
  with Path(log).open('w') as f:subprocess.run(list(map(str,cmd)),cwd=cwd,stdout=f,stderr=subprocess.STDOUT,env=env,check=True)
 else:subprocess.run(list(map(str,cmd)),cwd=cwd,env=env,check=True)
# Check every published file against PACKAGE_SHA256.json.
def verify():
 for name,digest in load(ROOT/'PACKAGE_SHA256.json').items():assert sha(ROOT/name)==digest,name
 print('GEMMINI_PACKAGE_PASS',flush=True)
# Materialize the isolated runtime layout described by SNAPSHOT.json under work/snapshot.
def extract(work):
 verify()
 # SNAPSHOT.json maps runtime paths to published source files and their digests.
 work.mkdir(parents=True,exist_ok=True);marker=work/'EXTRACTED.json';manifest=ROOT/'SNAPSHOT.json'
 entries=load(manifest)
 # Confirm every source file still matches its recorded digest before copying.
 for entry in entries.values():assert sha(ROOT/entry['source'])==entry['sha256'],entry['source']
 # A marker records which manifest built this work directory; refuse to reuse it after package changes.
 if marker.exists():assert load(marker)['manifest_sha256']==sha(manifest),'Use a new work directory after package changes'
 else:
  # First extraction: copy each file into the snapshot, rejecting paths that escape the work directory.
  for name,entry in entries.items():
   q=work/'snapshot'/name;assert q.resolve().is_relative_to(work)
   q.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/entry['source'],q)
  dump(marker,{'manifest_sha256':sha(manifest)})
 # Re-verify the copied snapshot and write the evidence manifest the audit expects.
 snapshot=work/'snapshot';hw=snapshot/'hardware'
 for name,entry in entries.items():assert sha(snapshot/name)==entry['sha256'],name
 evidence={name.removeprefix('gemmini/'):entry['sha256'] for name,entry in entries.items() if name.startswith('gemmini/')}
 dump(snapshot/'gemmini/dycache/bf16/system700_sweep/handoff/paper_evidence_sha256.json',evidence)
 # Hardware files must match the frozen measured RTL recorded in PROVENANCE.json.
 for n,h in load(ROOT/'PROVENANCE.json')['hardware_files'].items():assert sha(hw/n)==h,n
 return snapshot/'gemmini',hw

# Run the original independent audit and the raw-log report, then check the paper's two headline numbers.
def audit(work):
 # Work on a copy of the archived raw results so the published originals stay untouched.
 repo,hw=extract(work);source=repo/'dycache/results/system_sweep_700mhz_20261007';dest=work/'evidence_audit'
 if not dest.exists():shutil.copytree(source,dest)
 # audit_paper.py runs the original audit with manifests limited to the published experiment.
 call([sys.executable,'-S',ROOT/'audit_paper.py','--repo',repo,'--output',dest],repo)
 # report.py recomputes overheads directly from the raw ALL_LAYER/ALL_OP logs.
 call([sys.executable,'-S',ROOT/'report.py','--raw',source,'--output',work/'paper-results'],repo)
 # The 96 matched pairs must reproduce 0.67% incremental system and 0.98% total overhead.
 actual=load(dest/'aggregates.json')['all'];assert actual['pairs']==96
 assert round(actual['incremental_system_geomean_percent'],2)==.67
 assert round(actual['total_overhead_geomean_percent'],2)==.98
 print('PAPER_MATCH',json.dumps(actual),flush=True)

# Extract a pinned vendor tarball into dest, rejecting archive members that escape it.
def unpack_vendor(name,dest):
 if dest.exists():return
 dest.mkdir(parents=True)
 with tarfile.open(ROOT/'vendor'/f'{name}.tar.gz') as t:
  for m in t:
   assert (dest/m.name).resolve().is_relative_to(dest)
  t.extractall(dest,filter='data')

# Rebuild the frozen measured Verilator simulator from the published RTL and bridge sources.
def build(work,jobs):
 repo,hw=extract(work);b=work/'build';b.mkdir(exist_ok=True)
 # Locate the RISC-V toolchain, host support libraries (Spike/FESVR, DRAMSim2) and Verilator.
 riscv=Path(os.environ['RISCV']).resolve();support=Path(os.environ.get('HOST_SUPPORT',str(work/'host-support' if (work/'host-support').exists() else riscv))).resolve();v=shutil.which('verilator');assert v,'Verilator 5.022 required on PATH'
 compiler=shutil.which(os.environ.get('CXX','g++'));assert compiler
 # Runtime support libraries (Spike/FESVR and DRAMSim2) are external toolchain
 # prerequisites. Their pinned sources are bundled for rebuilding on another OS.
 for f in [support/'include/fesvr/htif.h',support/'lib/libfesvr.a',riscv/'bin/riscv64-unknown-elf-gcc']:
  assert f.exists(),f
 # DRAMSim2 headers are needed by the bridge; unpack the pinned copy.
 unpack_vendor('dramsim2',work/'vendor/dramsim2');dram2=work/'vendor/dramsim2'
 # Build only the DRAMsim3 sources used by the measured adapter.
 cm=b/'dram';cm.mkdir(exist_ok=True)
 sources=[f for f in sorted((hw/'dramsim3/src').glob('*.cc')) if not re.fullmatch(r'(main|cpu|thermal.*|sp_ienv)\.cc',f.name)]
 cflags=['-O2','-std=c++17','-fPIC','-DFMT_HEADER_ONLY=1',*[f'-I{hw}/dramsim3/{d}' for d in ['src','ext/headers','ext/fmt/include']]]
 # Compile each DRAMsim3 source to an object and archive them into a static library.
 objects=[]
 for f in sources:
  o=cm/(f.stem+'.o');call([compiler,*cflags,'-c',f,'-o',o],b,cm/(f.stem+'.log'));objects.append(o)
 lib=b/'libdycache_dram.a';call(['ar','rcs',lib,*objects],b)
 # Replay the original Verilator command, dropping machine-specific flags and remapping absolute paths.
 rawcmd=load(hw/'verilate_command.json');cmd=[];skip=False
 for i,a in enumerate(rawcmd):
  if skip:skip=False;continue
  if a in ['-CFLAGS','-LDFLAGS','-Mdir','-o','-f','-j']:skip=True;continue
  if i==0:cmd.append(v);continue
  if a.startswith('+incdir+'):continue
  if a.startswith('/data2/'):
   if a.endswith('/main.cc'):a=str(repo/'dycache/rtl/main.cc')
   elif '/fpnew/' in a:a=str(hw/'fpnew'/a.split('/fpnew/',1)[1])
   else:raise RuntimeError('Unmapped build input '+a)
  cmd.append(a)
 # Rebuild the RTL filelist from hardware/system.f, pointing at the published copies.
 inputs=[]
 for line in (hw/'system.f').read_text().splitlines():
  f=Path(line);local=hw/'SimDRAM.cc' if f.name=='SimDRAM.cc' and '/rtl/' not in line else hw/'rtl'/f.name
  assert local.exists(),local;inputs.append(local)
 filetext='\n'.join(map(str,inputs))+'\n'
 if not (b/'system.f').exists() or (b/'system.f').read_text()!=filetext:(b/'system.f').write_text(filetext)
 # Include paths, C++ flags and link flags for the relocated build.
 inc=[hw,hw/'rtl',support/'include',dram2,repo/'dycache/src',repo/'dycache/rtl',*[hw/'dramsim3'/d for d in ['src','ext/headers','ext/fmt/include']]]
 cflags=['-O2','-std=c++20','-DVERILATOR','-DVL_TIME_CONTEXT','-DFMT_HEADER_ONLY=1',*['-I'+str(x) for x in inc]]
 ld=[str(lib),'-L'+str(support/'lib'),'-Wl,-rpath,'+str(support/'lib'),'-lriscv','-lfesvr','-ldramsim','-pthread','-latomic',*shlex.split(os.environ.get('HOST_LDFLAGS',''))]
 # Append the relocated outputs, flags and filelist to the Verilator command.
 cmd+=['-j',str(jobs),'-CFLAGS',shlex.join(cflags),'-LDFLAGS',shlex.join(ld),'-f',str(b/'system.f'),'-Mdir',str(b/'soc'),'-o',str(b/'simulator-system'),'+incdir+'+str(hw/'fpnew/src/common_cells/include'),'+incdir+'+str(hw/'fpnew/src/common_cells/include/common_cells')]
 # Record the exact command, then run Verilator (using the chosen C++ compiler).
 dump(b/'verilate_command.json',cmd);env=dict(os.environ,CXX=compiler)
 call(cmd,b,b/'build.log',env)
 # Copy the clock configuration and record digests of every build input and output.
 shutil.copy2(hw/'clock.json',b/'clock.json')
 dump(b/'provenance.json',{str(f):sha(f) for f in [*inputs,b/'simulator-system',b/'clock.json',b/'verilate_command.json',ROOT/'reproduce.py']})
 print('BUILD_PASS: rebuilt frozen measured RTL; no Chipyard workspace used',flush=True)

# Build Spike/FESVR and DRAMSim2 from the bundled pinned sources into work/host-support.
def support_libraries(work,jobs):
 work.mkdir(parents=True,exist_ok=True);prefix=work/'host-support';prefix.mkdir(exist_ok=True)
 # Unpack both vendor bundles.
 for name in ('spike','dramsim2'):unpack_vendor(name,work/'vendor'/name)
 # Configure, build and install Spike (provides libfesvr and the FESVR headers).
 spike=work/'vendor/spike';builddir=work/'spike-build';builddir.mkdir(exist_ok=True)
 call([spike/'configure','--prefix='+str(prefix)],builddir,builddir/'configure.log')
 call(['make','-j',str(jobs),'CXXFLAGS=-std=c++17'],builddir,builddir/'make.log')
 call(['make','install'],builddir,builddir/'install.log')
 # Build the DRAMSim2 shared library and install it next to the Spike libraries.
 dram=work/'vendor/dramsim2';call(['make','libdramsim.so','-j',str(jobs)],dram,work/'dramsim2-build.log')
 shutil.copy2(dram/'libdramsim.so',prefix/'lib/libdramsim.so')
 print('SUPPORT_PASS',prefix,flush=True)

# Import a Python file as a module under the given name.
def module(name,p):
 s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

# Execute the campaign (full rerun, prepare-only, or a two-trace smoke test) with the rebuilt simulator.
def run(work,jobs,smoke=False,prepare_only=False):
 # The simulator built by 'build' must exist and still match its recorded provenance digests.
 repo,hw=extract(work);b=work/'build';assert (b/'simulator-system').exists(),'Run build first'
 for f,h in load(b/'provenance.json').items():assert sha(f)==h,f
 # Import the original sweep runner and point its engine at the relocated build and bare-metal software.
 sys.path.insert(0,str(repo/'dycache/bf16/system700_sweep'));import runner
 engine=runner.engine;engine.BUILD=b;engine.OLD=hw/'software'
 # Cross-compile one workload target with the bare-metal RISC-V toolchain, recording the exact command.
 riscv=Path(os.environ['RISCV']).resolve();up=hw/'software';common=up/'riscv-tests/benchmarks/common'
 def compile_case(target):
  cmd=[riscv/'bin/riscv64-unknown-elf-gcc','-O2','-std=gnu99','-mcmodel=medany','-march=rv64gc','-mabi=lp64d','-nostdlib','-nostartfiles','-static','-fno-builtin-printf','-fno-tree-loop-distribute-patterns','-DBAREMETAL=1','-DPREALLOCATE=1','-DMULTITHREAD=1','-DID_STRING=systembf16',*['-I'+str(p) for p in [target,up,common,up/'riscv-tests',up/'riscv-tests/env']],'-T',common/'test.ld',repo/'dycache/bf16/system700/workload.c',*sorted(common.glob('*.c')),*sorted(common.glob('*.S')),'-lm','-lgcc','-o',target/'workload.elf']
  dump(target/'compile_command.json',list(map(str,cmd)));call(cmd,target,target/'compile.log')
 engine.compile_case=compile_case
 import planner,experiment
 # Restore the actual pinned SCALE-Sim checkout from an offline bundle.
 scale=repo/'dycache/build/focus-scalesim'
 if not scale.exists():
  scale.parent.mkdir(parents=True,exist_ok=True);call(['git','clone',ROOT/'vendor/scalesim.bundle',scale],work)
  call(['git','checkout','97be5876903f3fbd365be4811146748a3533eecb'],scale)
 experiment.SCALE=scale
 # Wrap the original planner so DRAM config paths are relocated into the snapshot and the driver digest is recorded.
 original=planner.prepare_plan
 def prepare(out,e):
  result=original(out,e)
  for j in result:
   for key in ['dram_config','host_dram_config']:
    old=j['config'][key];suffix=old.split('/gemmini/',1)[1];j['config'][key]=str(repo/suffix);assert Path(j['config'][key]).is_file()
  p=load(out/'source_plan.json');p['config']=result[0]['config'];p['ae_driver_sha256']=sha(ROOT/'reproduce.py');dump(out/'source_plan.json',p);dump(out/'plan.json',result)
  return result
 runner.prepare_plan=prepare
 # Smoke runs go to work/smoke, full reruns to work/rerun.
 out=work/('smoke' if smoke else 'rerun')
 # Smoke test: re-execute the two decode-step-512 / budget-1024 / batch-1 traces and compare with the archive.
 if smoke:
  engine.limit_resources();out.mkdir(exist_ok=False)
  plan=load(repo/'dycache/results/system_sweep_700mhz_20261007/plan.json')
  rows=load(repo/'dycache/results/system_sweep_700mhz_20261007/source_plan.json')['rows']
  ids={r['measurement_id'] for r in rows if r['family']=='decode' and r['decode_step']==512 and r['source_budget']==1024 and r['source_batch']==1}
  selected=[j for j in plan if j['source_id'] in ids];assert len(selected)==2
  # Relocate DRAM config paths, prepare the two cases, then execute and compare each against the archived result.
  comparisons=[]
  for j in selected:
   for key in ['dram_config','host_dram_config']:j['config'][key]=str(repo/j['config'][key].split('/gemmini/',1)[1])
  engine.prepare(out,selected)
  for j in selected:
   got=engine.execute(out,j);assert got and got['passed']
   before=load(repo/'dycache/results/system_sweep_700mhz_20261007/cases'/j['name']/'result.json')
   assert got['checks']==before['checks']
   comparisons.append(dict(trace=j['name'],checks=got['checks'],cycles=got['cycles'],reference_cycles=before['cycles'],exact_cycles=got['cycles']==before['cycles']))
   print('SMOKE_COMPARE',json.dumps(comparisons[-1]),flush=True)
  # Record the smoke comparison (output checks must match; cycle counts are reported as exact or not).
  dump(out/'validation.json',{'passed':True,'traces':len(selected),'comparisons':comparisons,'driver_sha256':sha(ROOT/'reproduce.py')})
 # Full campaign: hand control to the original runner (resuming if the output directory already exists).
 else:
  sys.argv=['runner.py','--output',str(out),'--jobs',str(jobs)]+(['--resume'] if out.exists() else [])+(['--prepare-only'] if prepare_only else [])
  runner.main()

# Command-line entry point: verify / extract / audit / support / build / smoke / prepare / run.
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['verify','extract','audit','support','build','smoke','prepare','run']);p.add_argument('--work',type=Path,default=ROOT/'work');p.add_argument('--jobs',type=int,default=16);a=p.parse_args();assert 1<=a.jobs<=24;w=a.work.resolve()
 if a.command=='verify':verify()
 elif a.command=='extract':extract(w)
 elif a.command=='audit':audit(w)
 elif a.command=='support':support_libraries(w,a.jobs)
 elif a.command=='build':build(w,a.jobs)
 else:run(w,a.jobs,a.command=='smoke',a.command=='prepare')
# Script entry point.
if __name__=='__main__':main()
