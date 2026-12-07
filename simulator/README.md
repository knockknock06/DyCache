# Simulator numerical artifact for Fig. 8–11

This artifact reproduces the numerical results behind the revised Fig. 8–11 in the DyCache baseline comparison. ALISA uses the capacity-driven BF16 KV policy with per-layer hidden-state backing. SolidAttention uses separate prefetch and miss-correction windows, including amortized writeback. The artifact produces and verifies CSV files.

## System and software requirements

| Item | Requirement |
| --- | --- |
| Host | Linux x86-64. Tested on Ubuntu 22.04.5 LTS with glibc 2.35 and an AMD EPYC 7763 CPU. |
| Resources | One CPU core is sufficient. Allow 4 GB of RAM and 1 GB of disk for a fresh environment and temporary files. |
| Environment | Conda and Python 3.11. The environment name is `dycache`. NumPy, pandas, tqdm, and their dependencies are pinned in `requirements.txt`. |
| Accelerator | A CPU runs the simulation. The 48 GB device capacity and 700 MHz array settings are simulated hardware parameters. |
| Downloads | Conda and PyPI access are needed for initial setup. The experiment itself uses bundled sources, model dimensions, and input tables. It runs offline without checkpoints, credentials, CUDA, CACTI, or DRAMsim3. |

SCALE-Sim is bundled under `vendor/SCALE-Sim/`, so setup requires neither Git submodules nor an external simulator checkout. Use a writable temporary directory. To select one, set `TMPDIR` before running Python.

## Setup and evaluation

Run these commands from the artifact root. The first command checks the bundled input and reference files on Linux.

```bash
sha256sum -c SHA256SUMS
conda env create -f environment.yml
conda activate dycache
python -B scripts/reproduce.py
```

If Conda is unavailable, Python 3.11 and `venv` provide an equivalent setup.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -B scripts/reproduce.py
```

The full run writes CSVs to `results/` and checks each table against `expected/`. A successful run prints six `PASS` lines and exits with code zero. A numerical mismatch exits with an error that identifies the table and offending column. The numeric comparison uses relative tolerance `1e-10` and absolute tolerance `1e-9`; documented rounding may differ across Python builds.

On the test host, a fresh run with the shared dependency pins took 175.4 seconds of workflow time with Python 3.11.18 and NumPy 2.2.6, using approximately 134 MiB peak RSS. The Fig. 8 smoke run took 18.4 seconds in the earlier test environment.

For a shorter installation check, reproduce Fig. 8 by itself. To check an existing full run without repeating the simulations, use `--verify-only`.

```bash
python -B scripts/reproduce.py --figures 8 --output-dir smoke-results
python -B scripts/reproduce.py --verify-only --output-dir results
```

## Experiment workflow

1. Load the recorded operating points in `inputs/`. They specify model dimensions, prompt length, attention budget, memory capacity, and the batch chosen for each original series.
2. Recompute the original latency at all 400 operating points with the bundled SCALE-Sim and DyCache simulator. Recompute the ALISA and SolidAttention policy costs at their 112 operating points using the fresh base compute timings. Temporary SCALE-Sim profiles are generated during the run.
3. Rebuild the complete numeric series for Fig. 8–11, including normalized values and Geomean groups where applicable. Compare each row and field to the captured reference tables.

The simulation runs the originally selected batches for each method. This is a reproduction of the plotted points. A new batch-size optimization or the real-GPU experiments are separate experiments. Figure 9 uses SA256 for both MHA and GQA. The historical GQA input directory has `sa128` in its name, and its bundled `gqa_model_sweep_config.json` records the actual SA256 configuration. The other three figures use SA128. All four use 700 MHz, BF16 KV, and a 4 GB/s backend.

The ALISA replay divides the sparse budget into recent and historical halves and estimates the historical hit count using a uniform selection probability. It retains chronological KV in device memory up to the capacity limit and evaluates I/O versus hidden-to-K/V projection for deleted entries. It yields 12 Phase I, 36 Phase II, and eight Phase III operating points. The miss counts are expectations under this scheduling model. SolidAttention uses the reported 81% dynamic-selection overlap as a proxy, producing an expected 9.5% miss fraction over the entire budget.

## Expected results

The expected tables were captured from the build whose vectors were checked against the four comparison PDFs. `source_simulator.csv` refers to the original operating points. `baseline_points.csv` refers to the revised policies and includes their device capacity, I/O, recomputation, and latency accounting. The figure tables combine those revised baseline values with the other simulated methods.

| Output | Rows | Quantity to compare |
| --- | ---: | --- |
| [`source_simulator.csv`](../expected/source_simulator.csv) | 400 | Original simulated latency and reference error, including the two Fig. 8 ALISA points originally flagged as over its device-capacity budget. |
| [`baseline_points.csv`](../expected/baseline_points.csv) | 112 | Revised ALISA and SolidAttention timing and traffic per operating point. |
| [`fig08_itl_breakdown.csv`](../expected/fig08_itl_breakdown.csv) | 80 | Stacked ITL in milliseconds and normalized to Ideal at each budget and batch. |
| [`fig09_model_throughput.csv`](../expected/fig09_model_throughput.csv) | 126 | Raw and DyCache-normalized throughput across eight models and two budgets. |
| [`fig10_decode_step_throughput.csv`](../expected/fig10_decode_step_throughput.csv) | 112 | Raw and DyCache-normalized throughput across seven decode steps and two budgets. |
| [`fig11_capacity_throughput.csv`](../expected/fig11_capacity_throughput.csv) | 126 | Decode tokens/s across three context lengths and six memory configurations. Total device capacity includes 14 GB of weights. |

Useful checkpoints for a manual review

| Operating point | Expected value |
| --- | ---: |
| Fig. 8, Llama2-7B, 15K, 1,024 token budget, BS=4, ALISA | 253.15913 ms |
| Fig. 8, same setting with BS=8, ALISA | 544.28688 ms |
| Fig. 8, same setting with BS=8, SolidAttention | 1,176.79587 ms |
| Fig. 9, 1,000 token budget, ALISA / SolidAttention throughput Geomeans | 0.58506 / 0.33102 |
| Fig. 10, 1,024 token budget, ALISA / SolidAttention throughput Geomeans | 0.66931 / 0.34650 |
| Fig. 11, 16K context, 42 GB total, ALISA / SolidAttention / DyCache | 12.41780 / 6.21590 / 19.22962 tokens/s |

## Source and provenance

- `simulator/` contains the Focus dense simulator components, CSKV compute implementation, and numeric routines used in the DyCache sweeps. The baseline replay and aggregation code were packaged from the validated experiment workflow. The Focus workspace used commit `5b4bacf8ccb7870a9ebb05ceaf00b8f863fa4007` with local DyCache additions.
- `vendor/SCALE-Sim/` contains the Python sources of the Focus SCALE-Sim fork at commit `97be5876903f3fbd365be4811146748a3533eecb`. Its license is included alongside the source.
- `inputs/` contains the original selected-batch simulator CSVs and the GQA configuration used to anchor the experiment. `expected/` is read only by the verification stage.
- `scripts/reproduce.py` is the single numerical entry point. It uses paths relative to this artifact and needs no files from the development workspace.

Reviewer metadata and evaluation steps are summarized in the [artifact appendix](../ARTIFACT_APPENDIX.md).
