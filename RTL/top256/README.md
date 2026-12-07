# top256_sorter — streaming Top-256 (bfloat16) selection

## Final-paper package changes and functions

`top256_sorter` and its measurements are unchanged. The package relocates filelists/PDK paths only. `key_fn`/`unkey_fn` implement ordered BF16 comparison and `is_nan_fn` rejects NaNs.

Run unit-local examples from `RTL/`. See [RTL reproduction](../README.md) for the complete source-to-data and data-to-figure commands.

Hardware that consumes **one BF16 sample per cycle** from an unbounded stream and
keeps the **256 largest values** seen so far in 256 registers ("slots"), held
sorted. It is a streaming Top-K (K=256) unit — a sorted-register-array / systolic
priority queue: no matter how many values stream in, the 256 slots always hold the
current Top-256.

Reference flow: forked from `SA-rtl/tessera/PE/int8_int32` (Genus → TSMC N28, same
MMMC / SDC / filelist / VCS-tb layout).


---

## Files

```
top256/
├── top256_sorter.sv          RTL (the whole design, one module)
├── filelist.f                local RTL list for Genus & VCS
├── README.md                 this file
├── syn/
│   ├── run_syn.tcl           Genus recipe (flat, clock-gating ON)
│   ├── chip.sdc              clock + IO constraints (period_ns knob)
│   ├── tsmcn28_mmmc.tcl      TSMC N28 MMMC (std-cell only: SS/FF/TT × RVT/HVT/LVT)
│   └── reports/              original final BF16 synthesis reports
└── tb/
    ├── tb_top256_sorter.sv   self-checking TB vs an independent golden re-sort
    └── Makefile              VCS compile+run
```

## Run

```bash
module load genus vcs

# functional check (VCS)
cd top256/tb && make run          # -> *** PASS *** 2058 checks ...

# synthesis (Genus, TSMC N28)
cd top256/syn && genus -no_gui -overwrite -log genus.log -f run_syn.tcl
#   outputs/top256_sorter.mapped.v      gate-level netlist
#   outputs/top256_sorter.mapped.sdc
#   reports/top256_sorter_{timing,area,power,qor}.rpt
```

To change the target frequency, edit `period_ns` in `syn/chip.sdc`.
To change the depth, override the `N` parameter (TB and synthesis follow).

---

## Interface

| Port | Dir | Width | Meaning |
|---|---|---|---|
| `clk`, `rst_n` | in | 1 | clock, async active-low reset |
| `valid_in` | in | 1 | a new sample is present this cycle |
| `data_in` | in | `W` = 16 | the BF16 sample `{sign, exp[7:0], mant[6:0]}` |
| `count` | out | `CW` = 9 | number of valid slots, 0..256 |
| `full` | out | 1 | `count == 256` |
| `empty` | out | 1 | `count == 0` |
| `accepted` | out | 1 | this cycle's sample was kept (combinational; 0 for NaN) |
| `threshold` | out | 16 | `slot[0]` = smallest kept BF16 = current accept threshold |
| `rd_addr` | in | `AW` = 8 | read-out slot address |
| `rd_data` | out | 16 | `slot[rd_addr]` as BF16 (combinational drain port) |

**Parameters:** `N=256` (slots / K), `W=16` (bfloat16 — do not override).
`CW`, `AW` are derived (do not override).

The array is kept **sorted ascending by numeric BF16 value**: `slot[0]` = smallest
kept, `slot[count-1]` = largest. Only `slot[0..count-1]` are valid; drain the
result by sweeping `rd_addr` from 0 to `count-1`.

### BF16 comparison semantics

- Numeric IEEE ordering: `-Inf < negatives < -0 < +0 < positives < +Inf`.
  Implemented with the monotonic-key transform
  `key(a) = a[15] ? ~a : {1'b1, a[14:0]}`, after which an **unsigned integer
  compare is exactly a BF16 numeric compare** — the per-slot hardware stays one
  plain 16-bit comparator.
- **NaN inputs are dropped** (`exp == 0xFF`, `mant != 0`): never inserted,
  `accepted = 0`. ±Inf are legal samples.
- The slots store the **key form**; the transform is applied once on the input
  and inverted on the value outputs (`threshold`, `rd_data`) — this saves a
  15-bit conditional invert in front of every slot comparator.

---

## Algorithm

Every cycle, the (non-NaN) sample `x` is compared — in key space — against the
sorted array:

- **Not full** (`count < 256`) — keep every sample. Insert `x` at its sorted
  position; every slot `>= x` shifts one slot **right** (the smaller stays put,
  the larger moves right). `count++`.
- **Full** (`count == 256`)
    - `x > slot[0]`: `x` evicts the current minimum (`slot[0]`) and bubbles
      **right** to its sorted position; the slots below it shift **left**.
    - `x <= slot[0]`: `x` is below the running threshold → **dropped**.

The sequential bubbling ("compare with the right neighbour, again and again,
until sorted") is completed in **ONE cycle**: because the array is already sorted,
each slot decides locally by comparing `x` against its own and its neighbours'
**registered** (previous-cycle) values — all 256 compare-exchanges run in parallel,
no ripple. Per slot the cost is one 16-bit comparator + a 3:1 mux.

**Result:** 1 sample/cycle throughput, single-cycle latency, and a critical path
independent of `N`.

### Handling of ties (`x` equal to a slot value)

Comparisons use `>=`, and because the array is sorted the `>=x` boundary is unique.
Not full → an equal `x` is inserted at the front of the equal-run (all duplicates
kept). Full → `x` is inserted only if strictly `> slot[0]`; `x == slot[0]` (equal to
the threshold) is dropped, which is lossless (inserting an equal value would evict an
equal minimum → identical multiset). Note `-0` and `+0` are adjacent distinct codes
under the key order (`-0 < +0`) — numerically both are zero, so either surviving is
equivalent.

---

## Design structure (`top256_sorter.sv`)

Classic three-part RTL:

1. **`always_comb`** — key-converts the input, masks NaN, computes the next state
   (`slot_d[i]`, `cnt_d`). Each `slot_d[i]` is a function of `slot_q[i]`,
   `slot_q[i±1]`, `x`, and `cnt_q` only (all registered), so it is one comparator +
   mux deep, 256 in parallel. `ge_eff[i]` is the per-slot "is slot `i` ≥ `x`?" bit,
   with empty slots (`i >= count`) treated as +∞ so the same rule fills the first
   empty slot.
2. **`always_ff`** — the 4105 flip-flops (256×16 slots + 9-bit count); latches
   `slot_d`/`cnt_d` on the clock edge, async-reset to 0.
3. **`assign`** — drives the status/read-out ports from the registered state
   (un-keying `threshold` / `rd_data` back to BF16).

---

## Verification

`tb/tb_top256_sorter.sv` streams ~6000 pseudo-random 16-bit samples (with
`valid_in` bubbles and deliberately injected NaNs every ~400 samples). At 8
intermediate points plus the end it compares the **entire** DUT slot array (read
through `rd_addr`/`rd_data`) against a golden reference computed by re-sorting the
whole non-NaN input stream (by BF16 key) and taking its largest
`min(#samples, 256)` elements — a reference that shares no logic with the DUT.
A per-cycle check also asserts NaN samples are never `accepted`.

**Status: PASS — 2058 checks, 5202 kept samples, final count = 256.**

---

## Synthesis results (Genus 25.1, TSMC N28, SS 0.72 V / 125 °C)

### BF16 variant (current), 700 MHz target

| Metric | Value |
|---|---|
| Timing @ 1.4286 ns (700 MHz) | **MET, slack +7 ps** (data path 1346 ps) |
| Total area | 32 425 µm² (cell 20 991 + net 11 434) |
| Instances | 22 863 leaf: **4105 flops + 257 ICG** + 18 501 combinational |
| Clock gating | 257 ICGs, 100 % of flops gated |
| Power | ~19.5 mW (Genus statistical estimate @ SS): register 10.3 + logic 8.4 + clock 0.8 |

Critical path: `data_in → key → broadcast to the 256 slot comparators → slot_q`.
The published reports are the final 700 MHz BF16 run.
