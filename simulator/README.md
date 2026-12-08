# Architecture simulator (Figs. 8–11)

Figs. 8–11 use a 128×128 systolic array, BF16 K/V, a 700 MHz clock, and a 4 GB/s backend. The workload table specifies the models, attention budgets, context lengths, batch sizes, and memory budgets. [Workload configurations](../inputs/simulator_workloads.csv)

## Setup and execution

Run from the DyCache root with the [shared environment](../README.md#setup) active. The CPU run takes about three minutes on an AMD EPYC 7763.

```bash
sha256sum -c SHA256SUMS
python -B scripts/reproduce.py
```

Python 3.11 with `venv` is also supported.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -B scripts/reproduce.py
```

For a short installation check, run only Fig. 8. Use `--verify-only` to validate CSVs from an existing run.

```bash
python -B scripts/reproduce.py --figures 8 --output-dir smoke-results
python -B scripts/reproduce.py --verify-only --output-dir results
```

## Expected results

The full run writes six CSVs to `results/` and prints six `PASS` lines. It verifies every row and field against `expected/` using relative tolerance `1e-10` and absolute tolerance `1e-9`.

| Reference table | Rows | Metric |
| --- | ---: | --- |
| [source_simulator.csv](../expected/source_simulator.csv) | 400 | Simulated latency and throughput by operating point |
| [baseline_points.csv](../expected/baseline_points.csv) | 112 | ALISA and SolidAttention timing and traffic |
| [fig08_itl_breakdown.csv](../expected/fig08_itl_breakdown.csv) | 80 | Inter-token latency by budget and batch |
| [fig09_model_throughput.csv](../expected/fig09_model_throughput.csv) | 126 | Throughput across eight models and two budgets |
| [fig10_decode_step_throughput.csv](../expected/fig10_decode_step_throughput.csv) | 112 | Throughput across seven decode steps and two budgets |
| [fig11_capacity_throughput.csv](../expected/fig11_capacity_throughput.csv) | 126 | Throughput across three context lengths and six memory configurations |

In Fig. 9, ALISA and SolidAttention have geometric means of **0.58974** and **0.54034** at a 1,000-token budget, and **0.59552** and **0.36689** at a 2,000-token budget. Both sets are normalized to DyCache.
