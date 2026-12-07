"""Re-Verilate the measured BF16 RTL at 700 MHz in an isolated build tree."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import shlex
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
BF16 = HERE.parent
ROOT = BF16.parent
OLD = ROOT / 'build/bf16'
BUILD = ROOT / 'build/system_integration_700mhz'
CY = Path('/data2/chenyi9/pipette/chipyard')
ENV = CY / '.conda-env'
FREQUENCY_MHZ = 700


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def replace_once(s, before, after):
    assert s.count(before) == 1, (before, s.count(before))
    return s.replace(before, after)


def build(jobs=16):
    assert 1 <= jobs <= 24
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:32])
    resource.setrlimit(resource.RLIMIT_AS, (6_000_000_000, 6_000_000_000))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    BUILD.mkdir(parents=True, exist_ok=True)
    original = json.loads((OLD / 'provenance.json').read_text())
    for p, digest in original.items():
        assert sha(p) == digest, 'Stale 500 MHz hardware input: ' + p
    shutil.copytree(OLD / 'rtl', BUILD / 'rtl', dirs_exist_ok=True)
    harness = BUILD / 'rtl/TestHarness.sv'
    s = replace_once(harness.read_text(), '.CLOCK_HZ(500000000)', '.CLOCK_HZ(700000000)')
    s = replace_once(s, '.PERIOD(2.000000e+00)', '.PERIOD(1.428571428571428571e+00)')
    harness.write_text(s)
    # Schedule each edge against cumulative ideal time. Rounding individual
    # half-periods to a fixed tick would otherwise bias the effective frequency.
    clock = BUILD / 'rtl/ClockSourceAtFreqMHz.v'
    s = replace_once(clock.read_text(), 'timeunit 1ns/1ps;', 'timeunit 1ns/1fs;')
    s = replace_once(s, 'always #(PERIOD/2.0) clk_i = ~clk_i & (power & ~gate);',
                    'realtime next_edge = PERIOD / 2.0;\n'
                    '  always begin\n'
                    '    #(next_edge - $realtime) clk_i = ~clk_i & (power & ~gate);\n'
                    '    next_edge = next_edge + PERIOD / 2.0;\n'
                    '  end')
    clock.write_text(s)
    handoff = BF16 / 'system/handoff/system_build'
    manifest = json.loads((BF16 / 'system/handoff/archive_manifest.json').read_text())
    for name in ['memory.h', 'mm_system.h', 'SimDRAM.cc']:
        source = handoff / name
        assert sha(source) == manifest[str(source.relative_to(ROOT.parent))]
        s = source.read_text()
        if name == 'SimDRAM.cc':
            # Consume the frequency supplied by the modified RTL memory port.
            s = replace_once(s, 'backing_mem_data[chip_id][mem_base], 500000000)',
                             'backing_mem_data[chip_id][mem_base], clock_hz)')
        if name == 'mm_system.h':
            s = replace_once(s, '{"dram_tck_ns",p->sys.device.tck},',
                             '{"dram_tck_ns",p->sys.device.tck}, {"cpu_frequency_hz",1e9/p->cpu_period},')
        (BUILD / name).write_text(s)
    # The cached Scala elaboration provides the original datapath; only the
    # harness clocks and the memory-port frequency metadata change here.
    old_files = [Path(p) for p in (OLD / 'system.f').read_text().splitlines()]
    files = []
    for p in old_files:
        if p.is_relative_to(OLD / 'rtl'):
            dest = BUILD / 'rtl' / p.relative_to(OLD / 'rtl')
        elif p == OLD / 'SimDRAM.cc':
            dest = BUILD / 'SimDRAM.cc'
        else:
            dest = BUILD / 'rtl' / p.name
            shutil.copyfile(p, dest)
        files.append(dest)
    (BUILD / 'system.f').write_text('\n'.join(map(str, files)) + '\n')
    old = json.loads((OLD / 'verilate_command.json').read_text())
    cmd = []
    for arg in old:
        arg = arg.replace(str(OLD / 'rtl'), str(BUILD / 'rtl'))
        arg = arg.replace(str(OLD / 'system.f'), str(BUILD / 'system.f'))
        arg = arg.replace(str(OLD / 'soc'), str(BUILD / 'soc'))
        arg = arg.replace(str(OLD / 'simulator-bf16'), str(BUILD / 'simulator-system'))
        cmd.append(arg)
    cmd[cmd.index('-j') + 1] = str(jobs)
    cmd[cmd.index('--timescale') + 1] = '1ns/1fs'
    flags = shlex.split(cmd[cmd.index('-CFLAGS') + 1])
    flags.insert(0, '-I' + str(BUILD))
    cmd[cmd.index('-CFLAGS') + 1] = shlex.join(flags)
    (BUILD / 'verilate_command.json').write_text(json.dumps(cmd, indent=2) + '\n')
    with (BUILD / 'build.log').open('w') as log:
        subprocess.run(cmd, cwd=BUILD, stdout=log, stderr=subprocess.STDOUT, check=True)
    metadata = dict(frequency_mhz=FREQUENCY_MHZ, cpu_frequency_hz=700_000_000,
                    main_clock_period_ns=1000 / FREQUENCY_MHZ,
                    serial_clock_period_ns=10, time_precision_fs=1,
                    edge_scheduling='Cumulative ideal edge time, rounded to 1 fs; no fixed-period rounding bias',
                    dram_tck_ns=0.75, dram_frequency_changed=False,
                    pcie_nvme_parameters_changed=False, build_jobs=jobs,
                    source_hardware_provenance_sha256=sha(OLD / 'provenance.json'))
    (BUILD / 'clock.json').write_text(json.dumps(metadata, indent=2) + '\n')
    inputs = [Path(__file__), OLD / 'provenance.json', OLD / 'verilate_command.json',
              *files, BUILD / 'memory.h', BUILD / 'mm_system.h',
              BUILD / 'clock.json', BUILD / 'verilate_command.json',
              ROOT / 'rtl/main.cc', ROOT / 'build/libdycache_dram.a', BUILD / 'simulator-system',
              handoff / 'memory.h', handoff / 'mm_system.h', handoff / 'SimDRAM.cc']
    provenance = {str(p): sha(p) for p in inputs}
    (BUILD / 'provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
    print('SYSTEM_700MHZ_BUILD_PASS', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jobs', type=int, default=16)
    build(parser.parse_args().jobs)
