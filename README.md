# DyCache artifact evaluation

The artifact contains five evaluation components. The simulator reproduces the revised BF16 baseline comparison for Fig. 8–11. The algorithm workflow reproduces the Quest residency-capacity sweep for Fig. 16(b), and the GPU benchmark reproduces the revised Fig. 18 throughput table. The hardware components provide RTL and archived Genus reports for Fig. 12, and the supplementary 700 MHz Rocket/Gemmini study.

| Component | What to evaluate | Documentation |
| --- | --- | --- |
| `simulator/` | Fresh numerical replay of the 400 original operating points and 112 revised ALISA and SolidAttention points, followed by CSV verification. | [Simulator workflow](simulator/README.md) |
| `algorithm/` | CPU replay of the original Quest trace at seven residency capacities, with optional GPU trace regeneration. | [Figure 16(b) workflow](algorithm/README.md) |
| `gpu_throughput/` | Recompute the 56-row Fig. 18 table from raw L40S timing records, with optional fresh GPU measurements. | [Figure 18 workflow](gpu_throughput/AE_README.md) |
| `RTL/` | Archived report verification and Fig. 12 area/power accounting, with an optional fresh VCS/Genus flow. | [RTL workflow](RTL/README.md) |
| `gemmini/` | Raw-log audit of the 96 matched pairs, native workload export, and a source-to-measurement flow for evaluators with the toolchain. | [Gemmini workflow](gemmini/README.md) · [Workloads](gemmini/ref/README.md) |

## Start here

Run from the artifact root on a Linux x86-64 host. All five default CPU workflows use the same `dycache` Python 3.11 environment with NumPy 2.2.6. Allow 4 GB RAM and about 2 GB free disk for setup and the simulator and hardware outputs, plus approximately 4.0 GiB to unpack the bundled Quest trace. The trace replay requires GNU tar and Zstandard (`zstd`). [Algorithm setup and replay commands](algorithm/README.md#replay-the-released-quest-trace-on-cpu)

After cloning from GitHub, fetch the Git LFS assets and reassemble the Quest trace archive from its two parts. The algorithm workflow checks the SHA-256 of the reassembled archive against the original package.

```bash
git lfs pull
cat algorithm/dycache-fig16b-trace.tar.zst.part-{00,01} > algorithm/dycache-fig16b-trace.tar.zst
```

```bash
sha256sum -c SHA256SUMS
conda env create -f environment.yml
conda activate dycache

python -B scripts/reproduce.py
python -B RTL/ae/reproduce.py evidence --work "$PWD/RTL/ae-work/evidence"
python -B gemmini/reproduce.py audit --work "$PWD/gemmini/work/evidence"
python -B gemmini/ref/export_workloads.py --output "$PWD/gemmini/work/workloads"

(
  cd algorithm
  sha256sum -c SHA256SUMS
  mkdir -p trace
  tar --zstd -xf dycache-fig16b-trace.tar.zst -C trace
  python -B run_mha_capacity_sweep.py --replay-only --trace-dir trace \
    --output-dir results --check-reference
)

(
  cd gpu_throughput
  sha256sum -c --strict --quiet MANIFEST.sha256
  out=$(mktemp -d runs/fig18-replay.XXXXXX)
  python -B benchmark/summarize_results.py --verify-reference --out "$out/data.csv"
)
```

Install the environment once. If `dycache` is already installed, activate it and run `python -m pip install -r requirements.txt` to apply the current pins. The simulator's `SHA256SUMS` verifies the bundled inputs and expected tables. The hardware commands verify their own manifests and write outputs to their work directories. The archive evidence workflows can run offline after environment setup. A `venv` alternative and simulator-only smoke command are in the [simulator workflow](simulator/README.md).

## Expected results and scope

- **Simulator.** Six CSV tables pass their per-field comparisons against `expected/`. Fig. 8–11 use the recorded operating points and revised baseline policies. The original simulation batch selections are inputs to the comparison. [Numeric reference tables](simulator/README.md#expected-results)
- **Algorithm.** The Fig. 16(b) replay matches the original per-step counts and `capacity_sweep.csv` across all seven capacities. From 512 to 6,144 resident token slots per head, the miss rate falls from **5.48%** to **0.61%**, and mean conversion volume falls from **14.16** to **1.55 token slots per step and head**. [Reproduced CSV](algorithm/reproduced/capacity_sweep.csv) · [Metric definitions](algorithm/README.md)
- **GPU throughput.** The Fig. 18 audit reproduces all **56 rows**. With DyCache normalized to 1.0, the updated FP16 ALISA series at a fixed 75% GPU hit rate has a geometric mean of **0.42804**. [Reproduced CSV](gpu_throughput/reproduced/figure18.csv) · [Revised Fig. 18 PDF](gpu_throughput/recorded/figure/throughput_comparison.pdf)
- **RTL.** `RTL/ae-work/evidence/results/hardware.json` reports **74.031179851 mm²** total component area and **0.25255%** added area from the archived Genus reports. `paper-comparison.csv` also reproduces the Fig. 12 headline values under the paper's analytical budget of six TopK engine equivalents and 12.5 W of assumed off-chip DRAM power. [Fig. 12 accounting](RTL/README.md#raw-data--paper-numbers-and-plots)
- **Gemmini.** `gemmini/work/evidence/paper-results/paper-numbers.csv` reproduces **0.672099885% incremental system overhead** and **0.975600245% total layer overhead**, which round to **0.67%** and **0.98%**. The workload export reproduces 192 logical workloads and 48,960 native operators. [Gemmini audit and spot checks](gemmini/README.md#raw-data--paper-numbers)

## Fresh hardware runs

| Flow | Additional host tools | Original time and resources |
| --- | --- | --- |
| GPU throughput | NVIDIA L40S, Python 3.10, PyTorch 2.5.0+cu124, and model checkpoints. CUDA 12.4 toolkit for rebuilding the native library. | One exclusive L40S per job with its allocator capped at 43.5 GiB. The Athena array requests 90 minutes per model. [GPU instructions](gpu_throughput/AE_README.md#repeat-the-gpu-measurements) |
| Full RTL | Synopsys VCS, Cadence Genus, tool licenses, and matching TSMC N28 libraries. Set `N28_PDK_ROOT` to the site's PDK installation. | Allow 26–28 hours with 16 CPUs per job and at least 256 GB RAM. [RTL build instructions](RTL/README.md#source--raw-simulation-and-synthesis-data) |
| Fresh Rocket/Gemmini | Verilator 5.022, RISC-V bare-metal GCC, C++20 compiler, Make, Git, `dtc`, Boost development libraries, and SciPy. | Original trace sweep took about 107 minutes with 24 workers, plus build time. Allow up to 200 GB RAM for the capped campaign. [Gemmini build instructions](gemmini/README.md#source--raw-data) |

The source and evidence trees for the hardware components come from the curated Baijun-hpca artifact at commit `e2dece1c8ff4e06e31a74d9453600c41dcf2a32e`. Full source and archive provenance is in each component. [Artifact appendix](ARTIFACT_APPENDIX.md) · [Appendix PDF](ARTIFACT_APPENDIX.pdf) · [Manuscript appendix source](ARTIFACT_APPENDIX.tex)
