# Original workloads before scaling

These three Python files are the exact inputs used to define the final Gemmini
model/decode workload sweep, preserved byte-for-byte from Gemmini commit
`78e280533f27f1ab35932ecab66b48870c2679b7`. They are included as visible source,
not only as scaled dimension tables. `../CURATION.json` records original hashes.

## Files and functions

| File | Important definitions | Role |
|---|---|---|
| `llm_hkv_model_sweep_throughput.py` | `ModelShape`, `MHA_UNDER20_MODEL_SHAPES`, `kv_hidden`, `active_intermediate_size` | Native model/head/FFN sizes and attention dimensions |
| same | `method_restore`, `storage_for`, `capacity_device_bytes` | Original restoration counts and device-capacity accounting |
| same | `compute_per_layer`, `run_gemm_cached`, `gate_up_cached` | Construct Q, fused K/V, QK/AV, output projection and FFN operators |
| same | `evaluate_method`, `add_geomean_rows`, `plot_grouped` | Analytical sweep and plot helpers |
| `llm_hkv_decode_step_throughput.py` | `OURS_RESTORE_SOURCE_BY_BUDGET_AND_DECODE_STEP`, `restore_for`, `total_kv_len` | Original checkpoint-dependent restoration counts and growing context length |
| same | `storage_for`, `compute_latency`, `evaluate` | Source memory/latency formulas and fixed/capacity batch evaluation |
| same | `add_geomean`, `add_normalized_throughput`, `plot` | Analytical aggregation and plotting |
| `simulator_comp.py` | `SimulatorComp.run_gemm_dense`, `call_scalesim` | Original GEMM tiling and SCALE-Sim calls; the portable driver loads needed definitions from the AST |
| `export_workloads.py: export` | Portable wrapper added for this package | Export original shapes/operators alongside the exact final scaled workloads; verify against the archived plan |

## How the native workloads become the measured sweep

1. `dycache/rtl/focus_workload.py: load_definitions` loads the original
   definitions without importing the old Torch/simulator environment.
2. `dycache/bf16/paper.py: model_environment` and
   `experiment.py: source_env` obtain model/decode parameters.
3. `dycache/bf16/system700_sweep/planner.py: source_rows` creates **192** logical
   cells: five MHA model shapes at 15K context, plus Llama2-7B at decode steps
   512, 1024, 2048, 3072, 4096, 5120, 6144; budgets 1024/2048;
   batches 1/2/4/8; Sparse and DyCache. This is two sweep families, not a
   model×checkpoint Cartesian product. Model-family DyCache restoration defaults
   to 50 rows/request; decode-family counts come from the original lookup table.
4. `all_workloads.py: scaled_graph` performs the recorded scaling; `planner.scaled`
   changes the execution clock to 700 MHz. `signature` deduplicates equivalent
   shapes into **176 measured traces**, still weighted as **96 logical pairs**.
5. `system700/payload.py: generate` and `all_payload.py: generate` create actual
   BF16 operands, scattered page maps and independent FP32 golden outputs.

| Quantity | Scaling |
|---|---|
| Query heads | `ceil(original_heads / 16)` |
| Head dimension | Preserved |
| Hidden dimension | Scaled heads × original head dimension |
| FFN width | Preserve active FFN/hidden ratio, round to nearest multiple of 16 |
| Context / sparse budget | Integer division by 16 |
| Restoration rows/request | Python `round(original_restore / 16)` |
| Batch | Preserved |
| Layers | One measured layer |
| Execution array | 16×16, BF16 inputs / FP32 outputs |
| Clock | 700 MHz (overrides the shared helper's 500 MHz default) |

The recorded source counts are the workload parameters of the reference sweep.
These input files are kept byte-identical because their definitions are imported
and hashed; reproduction uses `export_workloads.py` and `../reproduce.py`.

## Export the original and scaled workloads

From the repository root, with Python 3.10.12+ and no EDA/GPU dependencies:

```bash
python3 gemmini/ref/export_workloads.py --output "$PWD/gemmini/work/workloads"
```

Outputs are `native-workloads.json` (192 complete source parameter sets),
`native-operators.csv` (48,960 original one-layer GEMM operators), and
`scaled-workloads.json` (192 scaled forms). The script checks every native row
and scaled workload identity against the archived final experiment. It does
not execute RTL or claim a new measured latency. For compilation and execution,
follow [the Gemmini README](../README.md).

The only additions in this directory are this README and `export_workloads.py`;
the three original Python files have not been edited.
