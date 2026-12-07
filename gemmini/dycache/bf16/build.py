#!/usr/bin/env python3
"""Build a new BF16 Gemmini SoC using cached Chipyard dependencies, read-only upstream."""
import argparse, hashlib, json, os, shlex, subprocess
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
CY=Path(os.environ.get('CHIPYARD','/data2/chenyi9/pipette/chipyard'))
BUILD=ROOT/'build/bf16'
ENV=CY/'.conda-env'
JAVA=ENV/'bin/java'
CACHE=Path('/home/chenyi9/.cache/coursier/v1/https/repo1.maven.org/maven2')
def jar(group,name,version):return CACHE/Path(group.replace('.','/'))/name/version/(name+'-'+version+'.jar')
def classpath():
    f=CY/'generators/chipyard/target/streams/compile/dependencyClasspath/_global/streams/export'
    paths=[Path(x.replace('/homes/chenyi9','/home/chenyi9')) for x in f.read_text().strip().split(':')]
    paths.insert(0,CY/'generators/chipyard/target/scala-2.13/chipyard_2.13-1.6.jar')
    assert all(x.exists() for x in paths),[str(x) for x in paths if not x.exists()]
    return paths

def run(cmd,name):
    (BUILD/(name+'_command.json')).write_text(json.dumps(list(map(str,cmd)),indent=2)+'\n')
    with (BUILD/(name+'.log')).open('w') as log:
        subprocess.run(list(map(str,cmd)),cwd=BUILD,stdout=log,stderr=subprocess.STDOUT,check=True)

def elaborate():
    BUILD.mkdir(parents=True,exist_ok=True);(BUILD/'classes').mkdir(exist_ok=True)
    # WS weight storage follows weightType; expanded BF16 weights must not be
    # truncated as raw FP32 bits into BF16 registers. Integer defaults unchanged.
    source=(CY/'generators/gemmini/src/main/scala/gemmini/PE.scala').read_text()
    old='val cType = if (df == Dataflow.WS) inputType else accType'
    assert source.count(old)==1
    source=source.replace(old,'val cType = if (df == Dataflow.WS) weightType else accType')
    source=source.replace('val mac_unit = Module(new MacUnit(inputType, weightType,',
        'val macWeightType = if (inputType.isInstanceOf[Float] && inputType.getWidth == 16 && weightType.getWidth == 32) inputType else weightType\n  val mac_unit = Module(new MacUnit(inputType, macWeightType,')
    source=source.replace('.asTypeOf(weightType)', '.withWidthOf(macWeightType)')
    (BUILD/'PE.scala').write_text(source)
    source=(CY/'generators/gemmini/src/main/scala/gemmini/MeshWithDelays.scala').read_text()
    source=source.replace('new AlwaysOutTransposer(block_size, inputType)',
                          'new AlwaysOutTransposer(block_size, weightType)')
    source=source.replace('MuxCase(VecInit(a_buf.flatten), Seq(',
                          'MuxCase(VecInit(a_buf.flatten.map(_.withWidthOf(weightType))), Seq(')
    source=source.replace('transposer_out.asTypeOf(A_TYPE)',
        'VecInit(transposer_out.map(v => VecInit(v.map(_.withWidthOf(inputType))))).asTypeOf(A_TYPE)')
    # Arithmetic conversions are required; asTypeOf would truncate FP bit patterns.
    source=source.replace('  val A_TYPE =',
        '  private val arithmetic = implicitly[Arithmetic[T]]\n  import arithmetic._\n  val A_TYPE =',1)
    (BUILD/'MeshWithDelays.scala').write_text(source)
    cp=classpath();compiler=[jar('org.scala-lang',x,'2.13.16') for x in ['scala-compiler','scala-library','scala-reflect']]
    plugin=jar('org.chipsalliance','chisel-plugin_2.13.16','6.7.0')
    run([JAVA,'-Xmx8G','-cp',':'.join(map(str,compiler)),'scala.tools.nsc.Main',
         '-classpath',':'.join(map(str,cp)),'-Xplugin:'+str(plugin),'-d',BUILD/'classes',
         BUILD/'PE.scala',BUILD/'MeshWithDelays.scala',HERE/'scala/FocusBF16Config.scala'],'compile')
    cp.insert(0,BUILD/'classes')
    run([JAVA,'-Xmx16G','-cp',':'.join(map(str,cp)),'chipyard.Generator',
         '--target-dir',BUILD/'generated','--name','FocusBF16',
         '--top-module','chipyard.harness.TestHarness','--legacy-configs','dycachebf16:FocusBF16RocketConfig'],'elaborate')
    files=[HERE/'scala/FocusBF16Config.scala',BUILD/'PE.scala',*cp[1:]]
    (BUILD/'provenance.json').write_text(json.dumps({str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files if p.is_file()},indent=2)+'\n')

def lower():
    rtl=BUILD/'rtl';rtl.mkdir(exist_ok=True)
    run([ENV/'riscv-tools/bin/firtool','--format=fir',
        '--disable-annotation-unknown','--disable-annotation-classless',
        '--lowering-options=noAlwaysComb,disallowLocalVariables,disallowPortDeclSharing',
        '--annotation-file='+str(BUILD/'generated/FocusBF16.anno.json'),
        '--split-verilog','-o',rtl,BUILD/'generated/FocusBF16.fir'],'firtool')

def verilate(jobs):
    rtl=BUILD/'rtl'
    source=(rtl/'SimDRAM.cc').read_text()
    source=source.replace('#include "mm_dramsim2.h"','#include "mm_dramsim2.h"\n#include <set>\n#include "mm_dycache_v3.h"')
    source=source.replace('    if (use_dramsim)\n',
        '    if (std::getenv("DYCACHE_RTL_CONFIG"))\n'
        '      mm = new mm_dycache_t(mem_base, mem_size, word_size, line_size, backing_mem_data[chip_id][mem_base], 500000000);\n'
        '    else if (use_dramsim)\n')
    (BUILD/'SimDRAM.cc').write_text(source)
    gen=CY/'sims/verilator/generated-src/chipyard.harness.TestHarness.GemminiRocketConfig'
    files=sorted(p for p in rtl.iterdir() if p.suffix in ['.sv','.v','.cc'] and p.name!='SimDRAM.cc')
    files += [BUILD/'SimDRAM.cc']
    files += [Path(p) for p in (gen/'sim_files.common.f').read_text().splitlines() if Path(p).name in ['TestDriver.v','TestDriver.sv']]
    assert any(p.stem=='TestDriver' for p in files)
    (BUILD/'system.f').write_text('\n'.join(map(str,files))+'\n')
    old=(gen/'chipyard.harness.TestHarness.GemminiRocketConfig/VTestDriver__verFiles.dat').read_text().splitlines()[1]
    args=shlex.split(old[3:-1]);args=args[args.index('--threads'):];args=args[:args.index('-f')]
    riscv=ENV/'riscv-tools'
    inc=[riscv/'include',CY/'tools/DRAMSim2',rtl,ROOT/'src',ROOT/'rtl',ROOT/'build/dramsim3/src',ROOT/'build/dramsim3/ext/headers',ROOT/'build/dramsim3/ext/fmt/include']
    flags=['-O2','-std=c++20','-DVERILATOR','-DVL_TIME_CONTEXT','-DFMT_HEADER_ONLY=1']+['-I'+str(p) for p in inc]
    ld=[str(ROOT/'build/libdycache_dram.a'),'-L'+str(riscv/'lib'),'-Wl,-rpath,'+str(riscv/'lib'),'-lriscv','-lfesvr','-ldramsim',
        '-Wl,--dynamic-linker='+str(ENV/'x86_64-conda-linux-gnu/sysroot/lib64/ld-linux-x86-64.so.2'),
        '-Wl,-rpath,'+str(ENV/'x86_64-conda-linux-gnu/sysroot/lib64'),'-Wl,-rpath,'+str(ENV/'x86_64-conda-linux-gnu/lib'),'-pthread','-latomic']
    run([ENV/'bin/verilator','--timing','--cc','--exe','--build','-j',str(jobs),'-CFLAGS',' '.join(flags),'-LDFLAGS',' '.join(ld),
        *args,'-f',BUILD/'system.f',ROOT/'rtl/main.cc','-Mdir',BUILD/'soc','-o',BUILD/'simulator-bf16'],'verilate')
    files += [BUILD/'simulator-bf16',BUILD/'gemmini_params.h',ROOT/'rtl/mm_dycache_v3.h',ROOT/'src/memory.h',ROOT/'build/libdycache_dram.a',HERE/'build.py']
    provenance=json.loads((BUILD/'provenance.json').read_text())
    provenance.update({str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    (BUILD/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--elaborate-only',action='store_true');p.add_argument('--lower-only',action='store_true');p.add_argument('--verilate-only',action='store_true');p.add_argument('--jobs',type=int,default=16);a=p.parse_args()
    if not a.lower_only and not a.verilate_only:elaborate()
    if not a.elaborate_only and not a.verilate_only:lower()
    if not a.elaborate_only and not a.lower_only:verilate(a.jobs)
    print(BUILD/'generated')
