# 128×128 weight-stationary array (one weight register per PE)

This is the monolithic 16,384-PE BF16×BF16→FP32 design synthesized in July
2026. Each PE retains **one resident weight register**. The original mesh,
FPnew, SRAM models, chip-local RTL and testbench are included. No SA-rtl
checkout or pre-existing mapped leaf is needed for a fresh run.

| Property | Configuration |
|---|---|
| Mesh | D=128, grouped triangle skew TRI=8, conventional WS |
| PE | One weight buffer; BF16 inputs, FP32 accumulation |
| SRAM | AB 5 MiB + WB 5 MiB + OB 10 MiB; two ping-pong banks each |
| Bank shape | AB/WB: 10240×2048 bits; OB: 10240×4096 bits |
| Macros | 1,280 single-port 1024×128 macros; 10 depth slices |
| Memory read latency | Three cycles including the SRAM-exit register |
| Clock | 1.428 ns, 0.020 ns uncertainty; N28 SS setup corner |

Each PE holds one resident weight register. The SRAM buffers are the measured
20 MiB implementation.

## Package changes and important functions

The datapath and original reports are unchanged. Source lists are local,
PDK lookup uses `N28_PDK_ROOT`, and the reproduction entrypoint regenerates
mapped FMA and ILM dependencies. `chip_ws_std` integrates the mesh and memory;
`pe_baseline_bf16_fp32` holds one resident weight; `operand_mem_ws2m` and
`ppbuf_deep_ws2m` implement SRAM banking. In `ae/reproduce.py`, `plan` builds
the four-step job environments, `synthesis` executes them, `finish_leaf`
normalizes mapped names, `rtl` checks outputs, `metrics`/`report` parse raw
reports, and `unpack` verifies archived evidence.

## Reproduction

Run these commands from `RTL/`, or use the repository-root commands in
[the RTL README](../README.md).

```bash
python3 systolicarray128/ae/reproduce.py verify
python3 systolicarray128/ae/reproduce.py report --work "$PWD/ae-work/ws128-reference"
python3 systolicarray128/ae/reproduce.py unpack --work "$PWD/ae-work/ws128-raw"

module load vcs genus
export N28_PDK_ROOT=/path/to/pdk/N28
python3 systolicarray128/ae/reproduce.py doctor
python3 systolicarray128/ae/reproduce.py full --work "$PWD/ae-work/ws128-fresh" --cpus 16
```

`rtl`, `synthesis`, and `plan` are available separately. `run_rtl.sh` and
`run_syn_ws_std.sh` forward arguments to these local Python entrypoints.
`rtl` defaults to DEPTH=10240; `--depth 4096` selects the 8 MiB depth.
`--wl 1 2` selects both existing workload patterns (default: WL1).

The original Tcl and constraints are used. Library paths are relocated
through `N28_PDK_ROOT`. Four synthesis steps run from scratch: FMA mapped leaf
→ full mesh and ILM → SRAM and ILM → chip reading both ILMs. The mesh freezes
the FMA leaf. Provide at least 256 GB RAM, preferably 300 GB: the original
mesh synthesis took about 19 hours and peaked at 213 GB.

## Recomputed archived results

| Full block | Area (mm²) | WNS (ps) | Genus vectorless power (W) |
|---|---:|---:|---:|
| Mesh | 31.847485068 | +46.4 | 34.1012 |
| SRAM and interface logic | 36.837088284 | +185.5 | 2.55767 |
| Chip with reduced ILMs, report scope only | 36.848935434 | +50.7 | 2.51737 |

Whole-chip area is **68.684573352 mm²**, after replacing reduced ILMs with
full blocks and retaining glue; overall WNS is **+46.4 ps**. The chip report
alone omits the full mesh. The old README's 36.80 mm² SRAM / 68.65 mm² total
used the reduced SRAM ILM. Full SRAM macro/control area is 36.5204/0.3166 mm².

Power is the original Genus vectorless estimate.
The testbench matches all 16,384 outputs against an independent golden within
1% relative + 0.03 absolute tolerance. The original simulation logs (DEPTH=4096) are retained under `reference/raw/rtl/`.

## Preserved inputs and outputs

`sources/` holds the pre-double-buffer PE/mesh/memory/FPnew closure.
`ae/PROVENANCE.json` links copied sources to original archives and hashes
(entries whose comments were translated to English on 2026-11-14 carry the
current `sha256` plus the pre-translation `archived_sha256`; code is unchanged);
`ae/SHA256.json` verifies the package. `rtl/` and `tb/` retain this repository's
chip-local design and testbench. `reports/` preserves the original reports;
mapped netlists are available inside the original raw archives below.

`reference/raw/` contains complete original FMA, mesh, SRAM and chip reports,
logs, mapped netlists, databases and ILMs. The mesh archive has 48 MiB parts
to stay below GitHub's file limit. `reference/RAW_MANIFEST.json` records original
paths, sizes and hashes; `unpack` verifies each reconstructed file.
