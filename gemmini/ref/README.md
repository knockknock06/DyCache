# Rocket/Gemmini workload export

From the DyCache root with the [shared environment](../../README.md#setup) active, run the workload export.

```bash
python -B gemmini/ref/export_workloads.py --output gemmini/work/workloads
```

| Output | Contents |
| --- | --- |
| `native-workloads.json` | 192 workload definitions with native model and decode dimensions |
| `native-operators.csv` | 48,960 native one-layer operators |
| `scaled-workloads.json` | 192 workload definitions at the 16×16 array scale |

The sweep covers five MHA model shapes at 15K context and seven Llama2-7B decode checkpoints. Both families evaluate Sparse and DyCache at budgets of 1,024 and 2,048 tokens and batches of 1, 2, 4, and 8. Equivalent scaled shapes share a trace, yielding 176 unique traces and 96 logical pairs.

Scaling divides the query head count by 16 and rounds up, preserves the head dimension, and derives the hidden width from the scaled heads. It preserves the active FFN/hidden ratio and rounds FFN width to a multiple of 16. It uses integer division by 16 for context and sparse budget and Python `round(restore_rows / 16)` for restoration rows. Batch is preserved. Each trace executes one layer at 700 MHz.
