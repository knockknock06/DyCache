# Gemmini: final-paper 700 MHz supplementary experiment

This folder contains the source, pre-scaling Python workloads, generated hardware,
original raw measurements and reproduction scripts for the final paper's
**0.67% incremental system overhead / 0.98% total layer overhead** experiment.
It is pinned to Gemmini commit `78e280533f27f1ab35932ecab66b48870c2679b7`.

## Evaluation paths

Run commands from the DyCache artifact root. The `dycache` Python 3.11
environment can audit the archived measurements and export the workload tables
without compiling a simulator. For a fresh measurement, use the toolchain
and commands in [Source → raw data](#source--raw-data). This is the supplementary
Rocket/Gemmini experiment and its results are reported as overhead numbers in
the paper text.

The bundled measurements come from the Baijun-hpca final-paper artifact at
commit `e2dece1c8ff4e06e31a74d9453600c41dcf2a32e`, associated with
`DyCache-final.pdf` at SHA-256
`ca6a9554d713984ba52711f0996430217c3556f0d1d20072bd37101299a6eb63`.

## Configuration and measured scope

| Item | Configuration |
|---|---|
| SoC | Rocket + 16×16 weight-stationary BF16/FP32 Gemmini, 700 MHz |
| Physical memories | 512 KiB scratchpad, 256 KiB accumulator, 512 KiB L2 |
| Logical buffers | 64 / 256 / 256 KiB |
| DRAM | One 64-bit DDR4-2666 channel, 21.333 GB/s, 32 outstanding requests |
| Sweep | 192 logical workloads, 176 unique measured traces, 96 matched pairs |
| Workloads | Five MHA model shapes; seven Llama2 decode checkpoints; batches 1/2/4/8; budgets 1024/2048 |
| Output checks | 2,682,240 FP32 values |

This is a scaled, synthetic one-layer operator replay. It executes CPU/RoCC
commands, GEMMs, scattered-page gathering, DMA and address-dependent DRAM timing
on the Rocket/Gemmini RTL.
Cold hidden states are device-resident in these matched pairs; host transfer
support exists in the shared implementation but is inactive for this campaign.

## What changed

Hardware changes relative to the original generic Gemmini flow are preserved
in the measured inputs and original build source: BF16 operands with FP32
accumulation/output; WS weight-width and transposer conversions; the 700 MHz
harness and cumulative clock-edge scheduling; a patched DRAMsim3 bridge with
per-phase counters, gather/command timing and output verification.
`dycache/bf16/build.py` and `system700/build.py` retain the original construction
logic. `hardware/` contains the exact measured generated RTL and bridge files.

This publication changes packaging, not measured arithmetic or trace data:

* Exposes the required files directly instead of retaining the mixed old capsule.
* Keeps original Python inputs in [ref/](ref/README.md), with a portable native
  and scaled workload exporter.
* Uses `reproduce.py` to relocate paths and rebuild the frozen measured RTL
  without the original Chipyard workspace. It bundles pinned Spike/FESVR,
  DRAMSim2 and SCALE-Sim support sources.
* Adds `report.py`, which recomputes overhead from raw `ALL_LAYER`/`ALL_OP` logs.
* Uses `audit_paper.py` to replace only the original audit's three
  campaign-manifest checks with the shipped dependency manifest. All numerical,
  source, memory, timing, workload and four-anchor checks remain active.
* Includes the four Sparse/DyCache batch-1/4 anchor rows used by the final
  campaign.

Original input hashes, archive identity and the exact anchor selection are
recorded in `CURATION.json`. `SNAPSHOT.json` maps published files to the isolated
runtime layout. `PACKAGE_SHA256.json` covers the published package. Shared
source files retain unused functions so their measured hashes remain
unchanged; use the supported entrypoints below, not those old machine-specific CLIs.
For the same reason the hash-pinned files under `dycache/`, `hardware/` and `ref/`
are kept byte-identical, including the Chinese Markdown strings emitted by
`dycache/bf16/system700/report.py`; only the top-level `reproduce.py`,
`report.py` and `audit_paper.py` received added English comments (2026-11-14).

## Layout

| Path | Contents |
|---|---|
| `ref/` | Original pre-scaling model/decode Python files and GEMM tiling source |
| `dycache/bf16/system700_sweep/` | Final planner, runner, report and original independent audit |
| `dycache/bf16/{all_workloads,all_payload,experiment,paper}.py` | Workload construction, scaling, payload generation and source model helpers |
| `dycache/bf16/system700/` | Measured workload C program, payload adapter and execution/reporting source |
| `dycache/rtl/` | Source-definition loader/operator recorder and Verilator entrypoint |
| `hardware/` | Measured generated RTL, BF16 headers, FPnew, bare-metal support and patched DRAMsim3 |
| `dycache/results/system_sweep_700mhz_20261007/` | Original raw trace logs, counters, plans, summaries and aggregates |
| `dycache/bf16/system700_sweep/handoff/targets/` | Original generated workload headers and manifests |
| `anchors/` | Four original matching 700 MHz Sparse/DyCache anchors and clock configuration |
| `templates/`, `vendor/` | One required SCALE-Sim template and pinned offline support dependencies |

## Source → raw data

Install Verilator **5.022**, Make, Git, C++20 compiler, bare-metal
`riscv64-unknown-elf-gcc` (**13.2.0** originally), Python 3.10.12+ with
NumPy/SciPy/tqdm, `dtc`, and Boost development libraries. Linux x86-64 is the
tested platform. Keep compiler/sysroot versions consistent. Set `RISCV` to
the cross-toolchain prefix containing `bin/riscv64-unknown-elf-gcc`.
SciPy is an additional dependency for a fresh run. Install it into `dycache`
with `python -m pip install 'scipy==1.17.1'` if needed. The evidence path below
uses the Python standard library.

From the repository root:

```bash
export RISCV=/path/to/riscv-toolchain
export PATH="$RISCV/bin:/path/to/verilator/bin:$PATH"
python3 gemmini/reproduce.py support --work "$PWD/gemmini/work/fresh" --jobs 16
python3 gemmini/reproduce.py build   --work "$PWD/gemmini/work/fresh" --jobs 16
python3 gemmini/reproduce.py smoke   --work "$PWD/gemmini/work/fresh"
python3 gemmini/reproduce.py run     --work "$PWD/gemmini/work/fresh" --jobs 16
```

`support` builds the bundled host libraries. `build` compiles the frozen
measured SystemVerilog and patched DRAM model, not an archived simulator binary.
`smoke` regenerates and executes the batch-1, step-512, budget-1024 pair.
`prepare` instead of `run` generates the entire sweep and compiles all workloads
without executing the simulators. `run` executes all traces and regenerates
`rerun/REPORT.md`, raw case logs, operator/system counters, pair tables and
aggregates. The original sweep took about 107 minutes with 24 workers;
allow about 32 CPUs and up to 200 GB RAM for the capped flow plus build time.

`CXX`, `CC` and `HOST_LDFLAGS` configure the host compiler/linker; `HOST_SUPPORT`
can point to an existing compatible support-library prefix. The generated
hardware input is sufficient to rebuild the measured simulator; Scala
elaboration is not required. The driver preserves the original raw data and
writes new measurements beneath `--work`.

## Raw data → paper numbers

No EDA, GPU, NumPy or RISC-V toolchain is needed for these commands:

```bash
python3 gemmini/reproduce.py audit --work "$PWD/gemmini/work/evidence"
python3 gemmini/report.py --output "$PWD/gemmini/work/paper-numbers"
python3 gemmini/ref/export_workloads.py --output "$PWD/gemmini/work/workloads"
```

The audit verifies 192 logical configurations, 176 measured traces, source
hashes, 96 pairs, all recorded output checks, timing, DRAM accounting and four
anchors. The report directly parses original run logs,
checks consistency with recorded results, and writes `pairs.csv`,
`aggregates.json` and `paper-numbers.csv`. For a fresh run, pass
`--raw "$PWD/gemmini/work/fresh/rerun"`; its numbers are compared against the
archived aggregates included in that run directory.

For pair i, let T be total layer time and S = T − inclusive GEMM time:

```text
total overhead = 100 × (exp(mean(log(T_DyCache / T_Sparse))) − 1)
added system   = 100 × (exp(mean(log(1 + (S_DyCache − S_Sparse) / T_Sparse))) − 1)
```

The 96 logical pairs have equal weight, including equivalent shapes that share
one trace. Signed differences are not clipped. Recomputed values are
**0.6720998849978%** and **0.9756002452492%**. They reproduce the final paper's
rounded values. There is no separate Gemmini figure in this experiment;
`paper-numbers.csv` is the direct paper-number output.

The native workload export contains 192 source rows, 48,960 original one-layer
operators, and 192 scaled forms; see [ref/README.md](ref/README.md) for scaling.

## Important functions

| File / function | Purpose |
|---|---|
| `reproduce.py: extract` | Verify and assemble the exact source/data dependency closure in a separate work directory |
| `support_libraries`, `build` | Build pinned support libraries, patched DRAMsim3 and measured RTL |
| `run`, nested `compile_case`, `prepare` | Relocate paths/toolchain, generate workloads, compile bare-metal C and invoke the original runner |
| `audit` | Run the scoped original audit and regenerate paper numbers |
| `audit_paper.py: main` | Point the original audit's manifest loop at the published dependency manifest; all numerical checks run |
| `report.py: read_trace`, `aggregate`, `report` | Parse raw cycle logs, calculate geometric means and write paper-number tables |
| `planner.py: source_rows`, `scaled`, `prepare_plan` | Generate original workload cells, scale to 16×16/700 MHz, deduplicate and plan executions |
| `all_workloads.py: scaled_graph`, `signature` | Define scaling/rounding and identify equivalent executed workloads |
| `all_payload.py: generate`, `system700/payload.py: generate` | Deterministic BF16 operands, FP32 oracle, scattered maps and workload headers |
| `bf16/run.py: TypedBackend.call` | Correct SCALE-Sim capacity accounting for 2-byte BF16 and 4-byte FP32 |
| `runner.py: checked_execute`, `main` | Validate inputs around each trace, schedule bounded workers and report results |
| `system700/run.py: prepare`, `execute`, `limit_resources`, `monitor` | Prepare binaries, run the SoC, collect raw logs and enforce CPU/memory limits |
| `system700/workload.c: gather`, `multiply` | Execute page gathering and WS GEMMs with separately recorded issue/fence intervals |
| `flush_range`, `marker`, `send`, `wait_host` | Cache flush/fences, phase markers and shared host-transfer protocol |
| `system700/workload.c: main` | Execute the layer, verify every FP32 output and emit ALL_OP/SYSTEM_OP/ALL_PASS records |
| `hardware/mm_system.h: mm_dycache_t::tick`, `command`, `complete_refills` | Connect the AXI memory port to timed memory and the shared transfer protocol |
| `sweep_report.py: summarize`, `aggregate` | Original fresh-run trace summaries, 96-pair aggregation and anchor comparison |

`validation.json` records checks performed for this publication. Open-source
licenses are retained with the vendored components.
