# vpu128 — 128-lane FP32-in / FP32-out LLM Vector Processing Unit (VPU)

## Final-paper package changes and functions

The published version retains the final nine-stage `vpu_lane` and hierarchical `vpu128` top. The datapaths and measured reports are unchanged; packaging changes source/library paths. `dec_f`, `enc_fp32_f`, `cast_f`, `usub_f`, `act_f`, and `align_f` provide decode, encode, conversion and arithmetic helpers.

Run unit-local examples from `RTL/`. See [RTL reproduction](../README.md) for the complete source-to-data and data-to-figure commands.

A TPU-style vector stage for Transformer inference: the matrix unit multiplies
BF16 operands and **accumulates in FP32**; this **128-lane SIMD unit** consumes
those FP32 accumulators, applies the requested vector op, and returns **FP32**
— with an explicit `CVT_BF16` op for the downcast that feeds the next matrix
pass (its result is the BF16 value carried in FP32 format: the top 16 output
bits ARE the BF16 word).  Grown out of the softmax-only `sfu128` (git
history) via the BF16-out fused-op VPU (also git history).

**9-stage pipeline, 1 vector/cycle, uniform 9-cycle latency for every op —
ops interleave freely cycle by cycle.**  (The norm final scale is split
across s8/s9 — s8 does the per-lane `rsqrt(var)` multiply, s9 the abs +
FP32 encode — so the cross-lane `rm` broadcast fanout no longer shares a
cycle with the 56-bit encoder; this is what lets the hierarchical top close
700 MHz.)

## Op menu (`in_op`, per vector)

FP32-exact (RNE, FTZ, no denormals):

| op | semantics | TB-measured worst error |
|---|---|---|
| `BYPASS` | y = x (identity) | exact |
| `CVT_BF16` | y = fp32(bf16_rne(x)) | one BF16 rounding |
| `RELU` | y = max(x, 0) | exact (no rounding at all) |
| `ADD` | y = x + x2 (`in_vec2`) | **0.50 ulp** (correctly rounded) |
| `MUL` | y = x · x2 (`in_vec2`) | **0.50 ulp** (correctly rounded) |

FP32 transcendental primitives (faithful):

| op | implementation | TB-measured worst error |
|---|---|---|
| `EXP` | 2^(x·log2e): Q8.30 range reduction (Q1.34 constant), 256-entry 2^f table × quadratic low-part | **0.81 ulp** |
| `RECIP` | 512-entry linearly-interpolated seed (~2⁻²⁰) + 1 Newton–Raphson | **1.21 ulp** |
| `RSQRT` | 512-entry two-octave interpolated seed + 1 Newton–Raphson (`r·(3−v·r²)/2`) | **1.43 ulp** |

Fused macro-ops (LUT-grade values, FP32 container):

| op | used for | implementation |
|---|---|---|
| `GELU` / `SILU` | FFN activations | 256-entry sign-split LUTs (~0.02 abs), relu tails |
| `SOFTMAX` | attention scores | safe softmax, base-2 LUT exp, division-free log-sum-exp; `in_kscale` folds 1/√d; −Inf masks |
| `RMSNORM` / `LAYERNORM` | norms | single-pass exact-integer cores (`V = 128·Sq − S²`, `y = D/√V`, no cancellation) + rsqrt LUT |

Not implemented, by design: **RoPE** (position-dependent, belongs upstream),
**norm affine γ/β** (folds into adjacent matmul weights at inference),
**dropout** (inference).

## Numerics of the FP32 primitives

- **EXP** — x is converted to saturating Q8.30 fixed point (|x| ≥ 128 and the
  overflow/underflow bands are pre-resolved: x ≥ 88.73 → +Inf, x ≤ −87.34 → +0
  under FTZ), multiplied by `log2(e)` in Q1.34 (38×36), split into integer k
  and fraction f; `2^f = T[f₁]·(1 + f₂ln2 + (f₂ln2)²/2)` with T a 256-entry
  27-bit table; one shared fixed→FP32 RNE encoder assembles `2^k·2^f`.
- **RECIP** — seed `r₀ = A[i] − B[i]·dm` from a 512-entry value+slope pair
  over [1,2) (interp error ~2⁻²⁰), one NR step `r₁ = r₀(2 − m·r₀)` (quadratic
  → ~2⁻⁴⁰, truncations dominate at ~1 ulp).  `1/±0 = ±Inf`, `1/±Inf = ±0`.
- **RSQRT** — the operand is normalized to `v = 1.m·2^(E&1) ∈ [1,4)` (Q2.23)
  so the exponent halving needs no √2 fixup; 512-entry two-octave
  value+slope seed, one NR step `r₁ = r₀(3 − v·r₀²)/2` with 26/29-bit
  intermediates.  IEEE specials: `rsqrt(±0) = ±Inf`, `rsqrt(x<0) = qNaN`,
  `rsqrt(+Inf) = +0`.
- **ADD** — full 24-bit alignment (up to 26-bit shift + sticky), exact
  add/subtract, single RNE rounding: correctly rounded.
- **MUL** — full 24×24 product, single RNE rounding: correctly rounded.
- All fixed-point results funnel through one shared fixed→FP32 RNE encoder
  (LZC + round-to-nearest-even + overflow→Inf / FTZ underflow→0).

## The fused reduction datapaths

**Softmax** (unchanged since `sfu128`, division- and FP-multiplier-free):

```
w[i] = (max(x) - x[i]) · kscale/2^16       Q6.8, ≥ 0
S    = Σ_j 2^(-w[j])                       Q8.16, 128-input adder tree
y[i] = 2^(-(w[i] + log2(S)))               BF16-grade, FP32 container
```

**Norms** — lanes align to the max exponent as Q2.14 integers, then exact
integer arithmetic in one pass (no cancellation): `LAYERNORM: y = (128A−S)/√(128·Sq−S²)`,
`RMSNORM: y = 128A/√(128·Sq)`; √ via leading-one + 512-entry rsqrt LUT.

## Files / Interface

```
vpu128/
├── gen_vpu_luts.py     generates vpu_lut_pkg.sv (all LUTs + fixed-point constants)
├── vpu_lut_pkg.sv      GENERATED — do not edit
├── vpu128.sv           thin top: 128 × vpu_lane + reduction/broadcast glue
├── vpu_lane.sv         one lane PE (9-stage datapath; ILM-synthesized, ×128)
├── filelist.f          RTL list (package, then lane, then top)
├── syn/                Genus recipe + reports
└── tb/                 self-checking TB (per-op FP64 refs, ULP checks) + Makefile
```

| Port | Dir | Width | Meaning |
|---|---|---|---|
| `clk`, `rst_n` | in | 1 | clock, async active-low reset |
| `in_valid` | in | 1 | a new vector is present this cycle |
| `in_op` | in | 4 | op select, travels with the vector |
| `in_vec` | in | `N*32` = 4096 | packed FP32 vector; lane j = `[j*32 +: 32]` |
| `in_vec2` | in | 4096 | second operand, read by ADD/MUL only |
| `in_kscale` | in | 17 | softmax logit scale × log2 e, Q1.16 (quasi-static) |
| `out_valid` | out | 1 | `in_valid` delayed 9 cycles |
| `out_vec` | out | 4096 | packed FP32 results |

## Pipeline

1. **s1** — register the inputs.
2. **s2** — softmax max tree ∥ norm max-exponent tree.
3. **s3** — specials resolve for every op (they ride the 32-bit result pipe);
   BYPASS/CVT/RELU/GELU/SILU complete; ADD aligns+adds; MUL multiplies;
   EXP fixes to Q8.30; RECIP/RSQRT interpolate their seeds; softmax
   FP32-subtract; norm alignment.
4. **s4** — ADD/MUL encode (done); EXP 38×36 range-reduction multiply;
   RECIP `m·r₀`; RSQRT `r₀²`; softmax `·kscale`; norm partial trees.
5. **s5** — EXP table + low-part multiply; RECIP NR multiply; RSQRT `v·r₀²`;
   softmax exp LUT + sum tree; norm tree finish, `D = 128A − S`.
6. **s6** — RECIP encode (done); EXP quadratic; RSQRT NR multiply; softmax
   log2 + encode; norm `V`.
7. **s7** — EXP/RSQRT encode (done); norm leading-one + rsqrt LUT.
8. **s8** — norm per-lane multiply `D·rsqrt(var)` (registers the product).
9. **s9** — norm abs + FP32 encode; output mux.

## Verification

`tb/tb_vpu128.sv` checks every op against FP64 references (`$exp`, `$sqrt`,
real division, Abramowitz–Stegun erf).  The five FP32 primitives are checked
in **ULPs** (ADD/MUL ≤ 1, RECIP/RSQRT ≤ 2, EXP ≤ 4) with worst-case
measurement; fused ops keep absolute tolerances (softmax 0.02, GELU/SiLU
0.03, norms alignment-quantization bound).  Directed specials per op
(NaN/±Inf/±0/subnormal FTZ, `1/±0`, `rsqrt(−x)`, `Inf−Inf`, `Inf×0`, exp
over/underflow bands, cancellation-to-ulp ADD), ~3400 per-op randoms, a
**600-vector mixed phase switching the op every vector**, and softmax
`kscale` phases at 1, 1/√64, 1/√16.

**Status: PASS — 4767 vectors, 597,364 lane-checks; measured worst errors:
ADD/MUL 0.50 ulp (correctly rounded), EXP 0.81 ulp, RECIP 1.21 ulp,
RSQRT 1.43 ulp, softmax max |err| 0.0044.**

## Synthesis (Genus 25.1, TSMC N28, SS 0.72 V / 125 °C)

**Hierarchical (ILM) two-phase flow** — the flat `vpu128` folded ~13.3 M generic
instances into one un-partitionable module (single-core genopt, OOM risk), so the
design is split into a per-lane PE (`vpu_lane`) synthesized once and instantiated
×128 by a thin top (`vpu128`) that owns only the cross-lane reduction/broadcast
network.  Clock target `period_ns = 1.4286` (**700 MHz**), clock gating ON.

```bash
cd syn
genus -no_gui -overwrite -f run_syn_lane.tcl   # phase 1: vpu_lane -> mapped netlist + reports_lane
genus -no_gui -overwrite -f run_syn_top.tcl    # phase 2: vpu128 top, reads lane netlist (dont_touch) ×128
```

**Result — 700 MHz MET, 0 violating paths, full vpu128 (128 real lanes + glue):**

| | value |
|---|---|
| f_target / result | 700 MHz (1.4286 ns) — **MET**, slack 0 ps, **0 violating paths** |
| total area (cell + net) | **5.160 mm²** (128 × `vpu_lane` 38.362 kµm² = 4.910 + reduction glue 0.250) |
| cell area | 3.431 mm² |
| power (Genus vectorless, SS) | **2.922 W** (per-lane 21.35 mW × 128 + glue) |
| leaf instances / sequential | 3,830,894 / 159,925 |
| per-lane PE (`vpu_lane`) | 38.362 kµm², 21.35 mW, MET at 700 MHz with a +50 ps hierarchical guardband |

**Closing the norm path.**  The final norm scale is `enc_fp32(|D·rsqrt(var)|)`,
where `rsqrt(var)` (`rm`) is a top reduction broadcast to all 128 lanes.  Fused
in one cycle it is ~1.35 ns of logic and the 128-fanout broadcast pushed it to
−97 ps.  The fix, in order: (1) split the multiply and the FP32 encode into two
pipeline stages (s8/s9) — but freezing the full 42-bit product forces a slow
ripple CPA (−80 ps); (2) enable **register retiming** in the lane so the
multiplier pipelines in carry-save form instead; (3) reserve an input-delay
budget on the `rm7_i`/`max2_i` broadcast operands so retiming leaves headroom for
the top fanout; (4) `dont_retime` the reduction-export flops (`x1_q`/`A3_q`/`w4_q`)
so retiming does not push per-lane logic past the export ports onto the top
reduction trees; (5) a +50 ps hierarchical setup guardband on the lane for
top-level interconnect. The published flow keeps the final lane/top scripts and reports.

Lineage for scale: the softmax-only BF16-in `sfu128` closed 700 MHz / slack 0 ps
at 273.6 kµm² / ~203 mW; this full FP32 13-op unit is ~19× that lane count with
much larger per-lane datapaths (38×36 / 24×24 multipliers, seeds, NR steps).

## References

- TPU MXU/VPU split (BF16 multiply, FP32 accumulate, FP32 128-lane vector
  unit for softmax/activations/norms):
  [Google Cloud TPU system architecture](https://docs.cloud.google.com/tpu/docs/system-architecture-tpu-vm);
  [TPU architecture, 7 generations](https://introl.com/blog/google-tpu-architecture-complete-guide-7-generations).
- Cross-checked against the gemmini normalizer/activation path
  ([ucb-bar/gemmini](https://github.com/ucb-bar/gemmini), `Normalizer.scala` /
  `AccumulatorScale.scala`; note upstream master's `iexp` body was clobbered
  by commit 2916cde — use 073e073/v0.7.0 as the softmax reference).
- Newton–Raphson reciprocal/rsqrt with table seeds, table-driven exp:
  J.-M. Muller, *Elementary Functions: Algorithms and Implementation*, 3rd
  ed., Birkhäuser, 2016.
- Softmax hardware and low-precision softmax:
  [Softermax, DAC 2021](https://arxiv.org/abs/2103.09301);
  [Blanchard, Higham & Higham, IMA J. Numer. Anal. 2021](https://academic.oup.com/imajna/article/41/4/2311/5893596).
- I-BERT integer GELU/softmax/LayerNorm:
  [Kim et al., ICML 2021](https://arxiv.org/abs/2101.01321).
