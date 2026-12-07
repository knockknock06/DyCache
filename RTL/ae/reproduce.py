#!/usr/bin/env python3
"""DyCache paper RTL: verification, synthesis, raw reports and figure data."""
import argparse,csv,hashlib,importlib.util,json,os,re,shutil,subprocess,sys
from pathlib import Path
# Repository root (RTL/) is one level above this ae/ directory.
ROOT=Path(__file__).resolve().parents[1]
# Read a JSON file.
def load(p):return json.loads(Path(p).read_text())
# Write a JSON file, creating parent directories as needed.
def dump(p,o):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(o,indent=2)+'\n')
# Stream a file through SHA-256 in 4 MiB chunks and return the hex digest.
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
# Run a command in cwd, echoing it; optionally redirect all output to a log file.
def call(cmd,cwd=ROOT,log=None):
 print('+',' '.join(map(str,cmd)),flush=True)
 if log:
  with log.open('w') as out:subprocess.run(list(map(str,cmd)),cwd=cwd,stdout=out,stderr=subprocess.STDOUT,check=True)
 else:subprocess.run(list(map(str,cmd)),cwd=cwd,check=True)
# Import the systolicarray128 AE driver as a module so its verify/report/synthesis helpers can be reused.
def ws_module():
 s=importlib.util.spec_from_file_location('ws128_ae',ROOT/'systolicarray128/ae/reproduce.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

# Check every published file against ae/SHA256.json, then run the systolic-array sub-verifier.
def verify():
 # Verify each file's digest and enforce the 100 MB per-file size limit.
 m=load(ROOT/'ae/SHA256.json')
 for n,h in m.items():assert sha(ROOT/n)==h,n
 assert max((ROOT/n).stat().st_size for n in m)<100*1024**2
 # Delegate to the systolicarray128 verifier and report success.
 ws_module().verify();print('ROOT_VERIFY_PASS',len(m),'files')

# Collect area/power metrics for all five hardware components and emit CSV, JSON and SVG summaries.
def hardware_report(work,fresh=False):
 # Systolic-array mesh and SRAM-buffer metrics come from the ws128 driver (archived or fresh reports).
 ws=ws_module();w=work/'ws128';w.mkdir(parents=True,exist_ok=True);sa=ws.report(w,fresh)
 rows=[]
 for kind,label in [('mesh','Systolic array'),('om','SRAM buffers')]:
  v=sa['blocks'][kind];rows.append(dict(component=label,**v,area_mm2=v['reported_total_area_um2']/1e6,power_W=v['vectorless_power_W'],source='systolicarray128/'+('fresh '+kind if fresh else f'reports/{kind}')))
 # Auxiliary units (SFU, TopK, residency arithmetic) are read from their own Genus report directories.
 for unit,top,label,rd in [('vpu128','vpu128','SFU','reports_top'),('top256','top256_sorter','TopK','reports'),('exp_win_sum','exp_win_sum','Residency arithmetic','reports')]:
  base=work/'units'/unit if fresh else ROOT/unit;v=ws.metrics(base/'syn'/rd,top)
  rows.append(dict(component=label,**v,area_mm2=v['reported_total_area_um2']/1e6,power_W=v['vectorless_power_W'],source=str(base/'syn'/rd) if fresh else f'{unit}/syn/{rd}'))
 # Write the per-component table as CSV.
 out=work/'results';out.mkdir(exist_ok=True)
 with (out/'hardware.csv').open('w') as f:
  writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
 # Totals and the share contributed by the two added blocks (TopK + residency arithmetic).
 added=rows[-2:];total_a=sum(r['area_mm2'] for r in rows);total_p=sum(r['power_W'] for r in rows)
 result=dict(components=rows,reported_total_area_mm2=total_a,rtl_vectorless_power_W=total_p,added_area_pct=100*sum(r['area_mm2'] for r in added)/total_a,added_rtl_power_pct=100*sum(r['power_W'] for r in added)/total_p,area_convention='Historical report Total-Area: cell and net fields also exported; WS wireload net area is zero, auxiliary blocks use physical-library net-area estimates.',power_convention='Genus vectorless estimates; excludes off-chip DRAM and any CACTI alternative.',paper_fig12_status='Partial correspondence: WS/SRAM/SFU match rounded component values; TopK/residency costs and total overhead do not match archived reports. The PDF DRAM power is not an RTL result.')
 dump(out/'hardware.json',result)
 # Compare recomputed totals against the paper's Fig. 12 claims and record the correspondence status.
 claims=load(ROOT/'ae/paper_fig12_claims.json')
 comparison=[dict(metric='Area total mm2',paper=claims['area_total_mm2'],reports=total_a,status='mismatch'),dict(metric='Added area percent',paper=.47,reports=result['added_area_pct'],status='mismatch'),dict(metric='Power total W',paper=claims['power_total_W'],reports=total_p,status='different scope: reports omit off-chip DRAM'),dict(metric='Added power percent',paper=.34,reports=result['added_rtl_power_pct'],status='different scope and unmatched added hardware')]
 # The figure budgets six TopK engine equivalents and assumes 12.5 W DRAM.
 # The report totals already include one synthesized TopK engine.
 topk=added[0]
 extra_a=5*topk['area_mm2'];extra_p=5*topk['power_W']
 projected_a=total_a+extra_a;projected_p=total_p+extra_p+12.5
 projected_values=(projected_a,100*(sum(r['area_mm2'] for r in added)+extra_a)/projected_a,
                   projected_p,100*(sum(r['power_W'] for r in added)+extra_p)/projected_p)
 for original,value in zip(comparison.copy(),projected_values,strict=True):
  match=round(value,2)==original['paper']
  scope='6× TopK with assumed DRAM' if 'power' in original['metric'].lower() else '6× TopK'
  status='matches manuscript rounding' if match else 'differs at manuscript precision'
  comparison.append(dict(metric=f'{original["metric"]} ({scope} projection)',paper=original['paper'],reports=value,status=status))
 with (out/'paper-comparison.csv').open('w') as f:
  wr=csv.DictWriter(f,fieldnames=list(comparison[0]));wr.writeheader();wr.writerows(comparison)
 # Standalone vector plot without an EDA or Python plotting dependency.
 svg=['<svg xmlns="http://www.w3.org/2000/svg" width="960" height="380" viewBox="0 0 960 380">','<rect width="960" height="380" fill="white"/>','<g font-family="sans-serif" font-size="13">']
 colors=['#90b1c7','#cbdca5','#f4c995','#4d8aad','#aac7d7']
 # One bar panel each for area and power, bars scaled to the panel maximum.
 for panel,(field,title) in enumerate([('area_mm2','Reported area (mm²)'),('power_W','Genus vectorless power (W)')]):
  x=20+panel*480;maximum=max(r[field] for r in rows);svg.append(f'<text x="{x}" y="28" font-size="17">{title}</text>')
  for i,(row,color) in enumerate(zip(rows,colors)):
   y=60+53*i;width=240*row[field]/maximum
   svg+= [f'<text x="{x}" y="{y}">{row["component"]}</text>',f'<rect x="{x+145}" y="{y-15}" width="{width}" height="22" fill="{color}"/>',f'<text x="{x+150+width}" y="{y}">{row[field]:.5f}</text>']
 svg+=['<text x="20" y="352">Recomputed from archived RTL reports; see paper-comparison.csv for Fig.12 correspondence.</text>','</g></svg>'];(out/'hardware.svg').write_text('\n'.join(svg)+'\n')
 print('HARDWARE_REPORT',total_a,'mm2;',total_p,'W; see',out)

# Return a scratch copy of a unit's RTL tree so new runs never overwrite the reference reports.
def unit_workspace(work,unit):
 dest=work/'units'/unit
 if dest.exists():return dest
 # Keep reference reports intact. New runs go to a separate copied RTL tree.
 shutil.copytree(ROOT/unit,dest,ignore=shutil.ignore_patterns('reports*','outputs*','*.log','simv*','csrc','__pycache__'))
 return dest

# Run the VCS testbenches of the three auxiliary units, then the systolic-array RTL simulation.
def rtl(work):
 # Each unit's tb/Makefile 'run' target must print PASS and no FAIL/TIMEOUT/Error markers.
 for unit in ('top256','exp_win_sum','vpu128'):
  d=unit_workspace(work,unit);call(['make','run'],d/'tb',d/'rtl.driver.log');s=(d/'tb/sim.log').read_text()
  assert '*** PASS ***' in s and not re.search(r'\*\*\* FAIL|TIMEOUT|Error-',s),unit
 # The systolic-array simulation is driven by its own AE script.
 call([sys.executable,ROOT/'systolicarray128/ae/reproduce.py','rtl','--work',work/'ws128'])

# Synthesize everything with Genus and then rebuild the hardware report from the fresh results.
def synthesis(work,cpus):
 # Systolic-array blocks first (hierarchical ILM flow via the ws128 driver).
 ws=ws_module();ws.doctor();ws.synthesis(work/'ws128',cpus)
 # Then each auxiliary unit's Genus script(s); vpu128 is split into a lane step and a top step.
 for unit,scripts in [('top256',['run_syn.tcl']),('exp_win_sum',['run_syn.tcl']),('vpu128',['run_syn_lane.tcl','run_syn_top.tcl'])]:
  d=unit_workspace(work,unit)
  for script in scripts:
   log=d/(script+'.log');call(['genus','-no_gui','-overwrite','-f',script],d/'syn',log)
   # A run is accepted only if Genus reached '=== Done:' with no mapping/optimization notes.
   text=log.read_text(errors='replace');assert '=== Done:' in text and not re.search(r'^STEP: syn_(map|opt) note',text,re.M),script
  # The hierarchical vpu128 top must instantiate exactly 128 lane macros.
  if unit=='vpu128':assert 'REPORT_LANE_INSTANCES: n=128' in text
 hardware_report(work,True)

# Command-line entry point: verify / report / evidence / rtl / synthesis / full.
def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('command',choices=['verify','report','evidence','rtl','synthesis','full']);ap.add_argument('--work',type=Path,default=ROOT/'ae-work');ap.add_argument('--cpus',type=int,default=16);a=ap.parse_args();w=a.work.resolve()
 # Every command except verify needs a work directory.
 if a.command!='verify':w.mkdir(parents=True,exist_ok=True)
 if a.command=='verify':verify()
 elif a.command=='report':hardware_report(w)
 elif a.command=='evidence':verify();hardware_report(w)
 elif a.command=='rtl':verify();rtl(w)
 elif a.command=='synthesis':verify();synthesis(w,a.cpus)
 elif a.command=='full':verify();rtl(w);synthesis(w,a.cpus)
# Script entry point.
if __name__=='__main__':main()
