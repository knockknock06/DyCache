# Rocket/Gemmini supplementary experiment

The 700 MHz Rocket/Gemmini experiment measures scaled one-layer operator traces on a 16×16 BF16/FP32 array with device-resident cold hidden states. It covers 176 unique traces and 96 matched Sparse/DyCache pairs.

## Reproduce the overhead results

From the DyCache root with the [shared environment](../README.md#setup) active, run the audit and workload export.

```bash
python -B gemmini/reproduce.py audit --work gemmini/work/evidence
python -B gemmini/ref/export_workloads.py --output gemmini/work/workloads
```

The audit checks the bundled cycle logs and writes `paper-numbers.csv` under `gemmini/work/evidence/paper-results/`. A successful run prints `RAW_LOG_REPORT_PASS` and `PAPER_MATCH`.

| Metric | Geometric-mean overhead |
| --- | ---: |
| Incremental system overhead | 0.67210% |
| Total layer overhead | 0.97560% |

The report weights all 96 pairs equally. It aggregates the total layer time ratio and the non-GEMM time difference normalized to the Sparse layer time.

The export writes 192 native workloads, 192 scaled workloads, and 48,960 native operators. See the [workload guide](ref/README.md) for the sweep and scaling.

## Run Rocket/Gemmini simulation

Use Verilator 5.022, a bare-metal `riscv64-unknown-elf-gcc` toolchain (13.2.0), a C++20 compiler, Make, Git, `dtc`, Boost headers, and the shared Python environment with SciPy. Allow up to 200 GB RAM. At 24 workers, the trace sweep takes about 107 minutes after the build.

From the DyCache root, set `RISCV` to the cross-toolchain prefix and put Verilator on your PATH.

```bash
python -m pip install 'scipy==1.17.1'
export RISCV=/path/to/riscv-toolchain
export PATH="$RISCV/bin:/path/to/verilator/bin:$PATH"
python -B gemmini/reproduce.py support --work gemmini/work/fresh --jobs 16
python -B gemmini/reproduce.py build --work gemmini/work/fresh --jobs 16
python -B gemmini/reproduce.py smoke --work gemmini/work/fresh
python -B gemmini/reproduce.py run --work gemmini/work/fresh --jobs 16
```

The driver builds support libraries and the simulator from the bundled RTL. The smoke test runs one matched pair at batch 1, decode step 512, and a 1,024-token budget. The full sweep writes raw logs and aggregate outputs under `gemmini/work/fresh/rerun/`.
