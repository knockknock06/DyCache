# DyCache Artifact Evaluation

## Setup

Use Linux x86-64 with Bash, Conda, GNU tar, and Zstandard. Allow 4 GB RAM and about 12 GiB of disk for the unpacked artifact, environment, and outputs. For a full Git checkout, allow about 5 GiB more for Git LFS objects. Installation uses Conda and PyPI. The CPU workflows run offline once the assets and environment are in place.

Clone from GitHub with Git LFS installed. The command defers large downloads until the full evaluation. The archival DOI is listed on Zenodo. [GitHub repository](https://github.com/knockknock06/DyCache.git) · [Zenodo DOI](https://doi.org/10.5281/zenodo.24915471)

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/knockknock06/DyCache.git
cd DyCache
```

Set up Python 3.11 from the DyCache root.

```bash
sha256sum -c SHA256SUMS
conda env create -f environment.yml
conda activate dycache
```

## Quick start

Run the Fig. 8 smoke test from the artifact root. It checks three CSVs under `smoke-results/` and prints three `PASS` lines. The test took about 20 seconds after setup, using only the small files in the initial clone.

```bash
python -B scripts/reproduce.py --figures 8 --output-dir smoke-results
```

## Evaluate the main results

For a Git checkout, download the LFS assets and assemble the Quest trace. An unpacked archive contains the assembled trace.

```bash
git lfs pull &&
  cat algorithm/dycache-fig16b-trace.tar.zst.part-{00,01} \
    > algorithm/dycache-fig16b-trace.tar.zst
```

Run from the DyCache root with the `dycache` environment active.

```bash
python -B scripts/reproduce.py

(
  cd acc
  sha256sum -c --strict --quiet MANIFEST.sha256
  python -B table2.py reference --out runs/reference
  cmp runs/reference/table2-reference.csv reference/table2-reference.csv
)

(
  cd algorithm
  sha256sum -c SHA256SUMS
  mkdir -p trace
  zstd -dc dycache-fig16b-trace.tar.zst | tar -xf - -C trace
  python -B run_mha_capacity_sweep.py --replay-only --trace-dir trace \
    --output-dir results --check-reference
)

(
  cd gpu_throughput
  sha256sum -c --strict --quiet MANIFEST.sha256
  mkdir -p runs
  out=$(mktemp -d runs/fig18-replay.XXXXXX)
  python -B benchmark/summarize_results.py --verify-reference --out "$out/data.csv"
)

python -B RTL/ae/reproduce.py evidence --work RTL/ae-work/evidence

python -B gemmini/reproduce.py audit --work gemmini/work/evidence
python -B gemmini/ref/export_workloads.py --output gemmini/work/workloads
```

| Result | Output and check | Guide |
| --- | --- | --- |
| Figs. 8–11 | Six simulator CSVs in `results/` checked against `expected/` (relative tolerance `1e-10`, absolute tolerance `1e-9`). About three minutes. | [Simulator](simulator/README.md) |
| Table II | The CPU workflow renders all 18 rows from reference scores and checks that the resulting CSV matches byte for byte. Fresh GPU inference and scoring follow the component guide. | [Accuracy](acc/README.md) |
| Fig. 16(b) | Exact replay checks for per-step counts and seven capacities in `algorithm/results/capacity_sweep.csv`. Miss rate falls from 5.48% to 0.61%. About one minute with 12 workers after extraction. | [Quest residency](algorithm/README.md) |
| Fig. 18 | 56 rows recomputed from archived L40S timings and checked against the bundled CSV (relative tolerance `1e-12`). The normalized FP16 ALISA geometric mean is 0.42804. | [GPU throughput](gpu_throughput/README.md) |
| Fig. 12 | `RTL/ae-work/evidence/results/paper-comparison.csv` checks four projected totals to two decimal places. Expect 74.19 mm², 52.26 W, 0.47% added area, and 0.34% added power. The projection uses six TopK engine equivalents and 12.5 W of off-chip DRAM power. | [RTL](RTL/README.md) |
| Supplementary Rocket/Gemmini | `RAW_LOG_REPORT_PASS` and `PAPER_MATCH` confirm 0.67% incremental system overhead and 0.98% total layer overhead across 96 pairs. The export writes 192 native workloads and 48,960 native operators. | [Rocket/Gemmini](gemmini/README.md) |

The component guides give hardware, software, and commands for fresh inference, throughput measurements, RTL synthesis, and Rocket/Gemmini simulation. The comparison checks above apply to the indicated CPU workflows. Fresh GPU throughput is reported separately from the archived-timing check.

The packaged workflows cover the results in the table. Standalone reproduction workflows for Figs. 13–15, 16(a), 17, and 19 are outside this artifact's scope. To try a different configuration, use the simulator's `--figures` option or the Quest sweep's `--capacities` option. Use the default settings when checking against the paper references.
