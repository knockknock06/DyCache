# RTL: final-paper hardware and reproduction

The hardware is the 128×128 BF16/FP32 weight-stationary array, 20 MiB ping-pong
SRAM, 128-lane FP32 SFU, streaming Top-256 selector and sliding-window rank-weight
arithmetic. These support the hardware configuration and cost discussion,
including Fig. 12 of the final paper.

## Evaluation paths

Run commands from the DyCache artifact root. Python 3.11 in the `dycache`
environment is sufficient to verify and parse the bundled reports. This path
takes a few seconds and requires no EDA tools. Both this path and the fresh
synthesis path use the documented separate block-level area calculation.

The synthesis entries are archived reports from the final-paper hardware
artifact at Baijun-hpca commit `e2dece1c8ff4e06e31a74d9453600c41dcf2a32e`.
The source package associated them with `DyCache-final.pdf` at SHA-256
`ca6a9554d713984ba52711f0996430217c3556f0d1d20072bd37101299a6eb63`.

## What changed

Measured datapaths and raw reports are unchanged. This package relocates the
units beneath `RTL/`, uses local filelists and `N28_PDK_ROOT` for licensed library
paths, and makes `ae/reproduce.py` exclusively the RTL entrypoint. The flow uses
the single-weight-register PE and the nine-stage VPU with lane-first
hierarchical synthesis.

Original array reports, mapped netlists, ILMs, databases and logs remain in
`systolicarray128/reference/raw/`, bound by `reference/RAW_MANIFEST.json`.

## Modules and functions

| Directory / module | Purpose |
|---|---|
| [`top256/`](top256/README.md): `top256_sorter` | Online BF16 selection, one candidate/cycle; shared streaming TopK datapath |
| `key_fn`, `unkey_fn`, `is_nan_fn` | Encode/decode order-preserving BF16 keys and reject NaNs |
| [`exp_win_sum/`](exp_win_sum/README.md): `exp_win_sum` | LUT exponential weighting and per-lane four-step sliding sum for Rank-Kernel residency scores |
| `gen_lut.py` | Generate the fixed-point exponential lookup package |
| [`vpu128/`](vpu128/README.md): `vpu_lane` | Nine-stage per-lane FP32 primitives, conversion and activations |
| `vpu128` | Instantiate 128 lanes; cross-lane softmax/norm reductions and broadcasts |
| `dec_f`, `enc_fp32_f`, `cast_f`, `usub_f`, `act_f`, `align_f` | Floating-point decode/encode, conversion, alignment, activation and normalization helpers |
| `gen_vpu_luts.py` | Generate approximation tables and fixed-point constants |
| [`systolicarray128/`](systolicarray128/README.md): `chip_ws_std` | Integrate mesh and input/weight/output SRAM partitions |
| `sa_baseline2_bf16_fp32`, `pe_baseline_bf16_fp32`, `fpnew_bf16_fp32_fma` | WS mesh, one resident weight per PE, BF16 multiply and FP32 accumulation |
| `operand_mem_ws2m`, `ppbuf_deep_ws2m` | Ping-pong buffers, SRAM macro banking and registered reads |
| Each unit's `tb/` | Independent functional checks before synthesis |

## Source → raw simulation and synthesis data

Run from the repository root. Requirements: Synopsys VCS X-2025.06,
Cadence Genus 25.10-p002_1, licenses, and the matching TSMC N28 PDK
(SSG 0.72 V / 125 °C setup, 700 MHz target). Other versions can change QoR.

```bash
module load vcs genus
export N28_PDK_ROOT=/path/to/pdk/N28
python3 RTL/systolicarray128/ae/reproduce.py doctor
python3 RTL/ae/reproduce.py full --work "$PWD/RTL/ae-work/fresh" --cpus 16
```

`full` runs all four testbenches, synthesizes FMA → mesh/ILM → SRAM/ILM → chip,
then TopK, exp-window, VPU lane → VPU top, and parses the fresh reports.
Use `rtl` or `synthesis` for a single phase. New files go under `--work`;
references remain intact. Use a new directory after a failed/interrupted step.
Budget at least 256 GB RAM (300 GB recommended) and roughly a day: the original
mesh synthesis took about 19 hours and 213 GB RAM.

Original Genus wall times on a dual AMD EPYC 9374F host with 16 CPUs per job

| Step | Wall time |
|---|---:|
| FMA leaf | 6 min |
| Mesh with 16,384 locked FMA macros | 19.2 h |
| SRAM buffers | 1.6 h |
| Array chip integration | 13 min |
| TopK | 13 min |
| Residency arithmetic | 35 min |
| SFU lane and 128-lane top | 30 min + 2.9 h |
| Sequential synthesis total | About 25.5 h |

Allow 26–28 hours for the full workflow including VCS and result parsing.
Licensed tools and PDK libraries are supplied by the evaluator's site. The
bundled raw reports allow the numerical check on a standard CPU host.

Raw outputs include `units/<unit>/syn/reports*/`, `units/<unit>/tb/sim.log`,
and `ws128/syn/{fma,mesh,om,chip}/{reports,outputs}`, with driver logs alongside.
The array RTL test defaults to DEPTH=10240 (20 MiB).
The testbench matches all 16,384 outputs against an independent golden within
1% relative + 0.03 absolute tolerance.

## Raw data → paper numbers and plots

```bash
python3 RTL/ae/reproduce.py evidence --work "$PWD/RTL/ae-work/evidence"
python3 RTL/systolicarray128/ae/reproduce.py unpack --work "$PWD/RTL/ae-work/raw"
```

`evidence` verifies hashes and parses original reports in
`systolicarray128/reports/{mesh,om,chip}/`, `vpu128/syn/reports_top/`,
`top256/syn/reports/` and `exp_win_sum/syn/reports/`.
It writes `results/hardware.csv`, `hardware.json`, `hardware.svg`,
`paper-comparison.csv`, and `ws128/results/ws128.{csv,json}`.
`unpack` joins the 48 MiB archive parts and verifies every extracted original
file. `full` performs the reporting on newly generated measurements.

| Source reports | Archived netlists and logs |
|---|---|
| `systolicarray128/reports/{mesh,om,chip}/` | `systolicarray128/reference/raw/` contains the split mesh archive, SRAM, chip and FMA archives, including the original Genus logs and mapped outputs. |
| `top256/syn/reports/`, `exp_win_sum/syn/reports/`, `vpu128/syn/reports_{lane,top}/` | Each unit's `reference/netlist/` holds the mapped Verilog and constraints from the same run. |

The unpacked array evidence needs about 1.1 GiB in the chosen work directory,
plus space for one joined archive in the system temporary directory.

The archived block-level RTL reports include one TopK engine and give
**74.031179851 mm²** total area and **0.25255%** added area.

For throughput provisioning, **Fig. 12 budgets six TopK engine equivalents**
by scaling the single-engine Genus area and power by six. The power panel
also assumes **12.5 W** of off-chip DRAM power. With these assumptions,
`paper-comparison.csv` reproduces the rounded main-pie totals and added shares
of **74.19 mm²**, **0.47%**, **52.26 W**, and **0.34%**. The shipped Genus
reports validate the single-engine inputs. The six-engine cost and its
throughput budget are analytical assumptions that would require a separate
integrated implementation to validate in hardware.

`hardware.svg` visualizes the archived reports. See the [Fig. 12 label record](ae/paper_fig12_claims.json)
and the [history note](ae/history/README.md) for the inset-label discrepancy.

## Reproduction script functions

| File / function | Purpose |
|---|---|
| `ae/reproduce.py: verify` | Verify RTL hashes and array source/filelist closure |
| `hardware_report` | Parse blocks, calculate costs, write CSV/JSON/SVG and compare PDF claims |
| `unit_workspace` | Copy source trees to an isolated run directory |
| `rtl`, `synthesis` | Run functional tests and final EDA sequence; reject incomplete steps |
| `systolicarray128/ae/reproduce.py: doctor` | Check VCS/Genus and required PDK paths |
| `filelist`, `plan` | Resolve sources, generate memory wrappers and four synthesis job environments |
| `synthesis`, `finish_leaf`, `rename_module` | Hierarchical synthesis, normalize mapped leaf/ILM names and validate checkpoints |
| `rtl` | Compile the full array test and check golden/count results |
| `metrics`, `report` | Parse Total-Area, cell/net area, timing and power; replace reduced ILM areas with full-block areas |
| `unpack` | Reassemble raw EDA archives and check original hashes |
| `flow/gen_cfg_wraps.py` | Generate the chosen memory geometry wrapper |
| `flow/run_syn_step_ilm.tcl` | Read constraints/libraries, synthesize blocks, emit reports and ILMs |
| `vpu128/syn/run_syn_lane.tcl`, `run_syn_top.tcl` | Map one lane, then assemble 128 locked lanes plus reduction logic |

Packaging verification is recorded in `validation.json`.
