# exp_win_sum — sliding-window exponential sum over int8 vectors

## Final-paper package changes and functions

The measured `exp_win_sum` datapath is unchanged. `gen_lut.py` produces the lookup package; the RTL combines lookup results with a four-step per-lane FIFO sum. Packaging changes only source/library paths.

Run unit-local examples from `RTL/`. See [RTL reproduction](../README.md) for the complete source-to-data and data-to-figure commands.

Every cycle a **256×int8 vector** streams in. Each element is mapped through an
**exponential LUT** (`1.0 → e^1`) once, and the resulting exp-vector is written
into a **4-deep circular buffer** (each new vector overwrites the oldest). For
every lane an adder then sums the 4 buffered exp values (256 adders, one per lane):

```
out_vec[j] = Σ_{d=0..3} exp_buf[d][j]        for j = 0 .. 255
           = Σ over the last 4 vectors of exp_lut(input[j])
```

That is a per-lane windowed exp-sum (the shape of a softmax denominator over a
length-4 window). **2-cycle pipeline latency**, 1 vector/cycle throughput.

Reference flow: same Genus → TSMC N28 setup as `top256/` (forked from
`SA-rtl/tessera/PE/int8_int32`).

## Files

```
exp_win_sum/
├── gen_lut.py            generates exp_lut_pkg.sv (retune the exp curve here)
├── exp_lut_pkg.sv        GENERATED: int8 -> e^x fixed-point LUT (package + function)
├── exp_win_sum.sv        the design
├── filelist.f            RTL list (pkg first, then design)
├── README.md             this file
├── syn/                  Genus recipe (run_syn.tcl, chip.sdc, tsmcn28_mmmc.tcl)
└── tb/
    ├── exp_win_sum_ref.sv    independent reference (different microarchitecture)
    ├── tb_exp_win_sum.sv     DUT-vs-ref self-checking TB
    └── Makefile              VCS
```

## Run

```bash
module load genus vcs
cd exp_win_sum/tb  && make run     # -> *** PASS *** ... DUT == ref
cd exp_win_sum/syn && genus -no_gui -overwrite -log genus.log -f run_syn.tcl
```

## Interface

| Port | Dir | Width | Meaning |
|---|---|---|---|
| `clk`, `rst_n` | in | 1 | clock, async active-low reset |
| `in_valid` | in | 1 | a new vector is present this cycle |
| `in_vec` | in | `N*W_IN` = 2048 | packed int8 vector; lane j = `in_vec[j*8 +: 8]` |
| `out_valid` | out | 1 | result valid (in_valid delayed 2 cycles) |
| `out_vec` | out | `N*W_OUT` = 4608 | packed sums; lane j = `out_vec[j*18 +: 18]` |

Parameters: `N=256` lanes, `W_IN=8`, `DEPTH=4` (window), `W_LUT=16` (LUT output,
from the package), `W_OUT = W_LUT + clog2(DEPTH) = 18` (no adder overflow).

## The exp LUT (`exp_lut_pkg.sv`, generated)

`gen_lut.py` writes a synthesizable package with `exp_lut_f(int8) -> [15:0]`.
Default contract (edit `gen_lut.py` to retune):

- input code is a **signed int8 read as Q4.4** → real value `r = code/16`
- output = `round(2^4 · e^r)` as **Q12.4**, clamped to 16 bits

So the real value `1.0` (code 16) maps to `e^1` — the "1 becomes e^1" example
(`code 16 → 43`, and `43/16 = 2.69 ≈ e`). The default never saturates across the
whole int8 range (`code 127 → 44806`, `code 128(=-128) → 0`). Both the DUT and the
TB reference use this same package, so they cannot disagree about the table.

## Microarchitecture / pipeline

```
        in_vec (256×int8)
             │
   ┌─────────▼───────────────┐  stage 1 (registered)
   │ 256 exp-LUTs on the input │  exp_lut(in_vec[j])  (N LUTs, not N*DEPTH)
   │ circular buffer of exp    │  DEPTH=4 exp vectors; write = replace oldest
   │ ebuf[wptr] <= exp(in_vec) │  (wptr++ ; wraps DEPTH)
   └─────────┬───────────────┘
             │  4 stored exp values per lane
   ┌─────────▼──────────┐  stage 2 (registered out)
   │ per lane j:         │  256 × one 4-input adder
   │  Σ ebuf[d][j]       │
   └─────────┬──────────┘
             ▼
        out_vec (256×18b),  out_valid = in_valid delayed 2 cycles
```

- **Storage note (store-exp variant):** the LUT is applied **once on the input**
  (256 LUTs/cycle) and the buffer holds **exp values**. This is ~DEPTH× less
  combinational logic than storing raw int8 and LUT-ing all DEPTH on read. The TB's
  reference (`exp_win_sum_ref.sv`) uses the **store-raw** variant (raw int8 buffer,
  1024 LUTs on read) — a different microarchitecture with identical output, which
  is exactly what the cycle-by-cycle cross-check proves.
- **Warmup:** the exp buffer resets so empty slots contribute `exp_lut(0)`, so the
  first `DEPTH-1` outputs are partial windows. Downstream should treat the first few
  results as warmup (or hold `in_valid` low until primed).

### Design structure (`exp_win_sum.sv`)

Standard three-part RTL:

1. **`always_ff` (stage 1)** — LUT the incoming vector (`exp_lut_f`, 256 LUTs) and
   write the exp values into the circular buffer `ebuf_q[wptr]` (replace oldest,
   `wptr` wraps `DEPTH`); pipe `v1_q <= in_valid`.
2. **`always_comb` (stage 2 combinational)** — per lane, `sum_c[j] = Σ_d ebuf_q[d][j]`
   (the 256 four-input adders).
3. **`always_ff` (stage 2 register)** — `out_vec <= sum_c` (gated by `v1_q`),
   `v2_q <= v1_q`; `out_valid = v2_q`.

Buffer = `DEPTH*N*W_LUT` = 4·256·16 flops; adders = 256 × 4-input 16→18-bit;
LUTs = 256 (one per lane, on the input).

## Verification

`tb/tb_exp_win_sum.sv` streams ~4000 random int8 vectors (with `in_valid` bubbles)
into the DUT **and** an independent reference module (`exp_win_sum_ref.sv`, a
deliberately different microarchitecture: store-raw int8 + LUT-on-read). Every
cycle it checks `out_valid` and all 256 output lanes match.
Status: **PASS**, 3509 vector-checks (256 lanes each).

## Synthesis (Genus 25.1, TSMC N28, SS 0.72 V / 125 °C)

```bash
cd syn && genus -no_gui -overwrite -log genus.log -f run_syn.tcl
#   outputs/exp_win_sum.mapped.v      gate-level netlist
#   reports/exp_win_sum_{timing,area,power,qor}.rpt
```

Recipe: flat, high effort, clock-gating ON (buffer + output registers only update
on `in_valid` / valid pipeline stages → mapped to PDK ICGs). Clock target
`period_ns = 1.4286` (**700 MHz**, the reference PE's target) in `chip.sdc` — the
stage-2 exp-adder cloud sets the critical path; adjust as desired.

| Metric | Value |
|---|---|
| Timing @ 1.4286 ns (700 MHz) | **MET, slack +483 ps** (data path 877 ps) → f_max ≈ 1.05 GHz |
| Total area | 154 542 µm² (cell 108 765 + net 45 777) |
| Instances | 103 849 leaf: **20 996 flops + 5 ICG banks** + 82 848 combinational |
| Clock gating | 100 % of flops gated (5 wide ICG banks; `rc_gclk` fanout 4608) |
| Power | ~59.1 mW (Genus statistical estimate @ SS): register 28.9 + logic 30.2; leakage 41 % / internal 40 % / switching 18 % |

Critical path: `ebuf_q (stage-1 exp buffer) → 4-input adder → out_vec register`
(877 ps) — the stage-2 adder cloud, as expected. 700 MHz closes with ~34 %
period margin; the LUT-on-input stage is not the bottleneck.
