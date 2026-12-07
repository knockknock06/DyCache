# DyCache Artifact Evaluation

## Setup

Use Linux x86-64 with Conda, GNU tar, and Zstandard. Allow 4 GB RAM and about 12 GiB of disk for the unpacked artifact, environment, and outputs. Git checkouts need additional space for local LFS objects. The default workflows run offline after setup.

Download and unpack the [Zenodo package](https://doi.org/10.5281/zenodo.24915471), which includes the complete Quest trace archive. For a [Git checkout](https://github.com/knockknock06/DyCache.git), install Git LFS and join the two trace parts.

```bash
git clone https://github.com/knockknock06/DyCache.git
cd DyCache
git lfs pull &&
  cat algorithm/dycache-fig16b-trace.tar.zst.part-{00,01} \
    > algorithm/dycache-fig16b-trace.tar.zst
```

Set up Python 3.11 from the DyCache root.

```bash
sha256sum -c SHA256SUMS
conda env create -f environment.yml
conda activate dycache
```

## Reproduce the main results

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
  tar --zstd -xf dycache-fig16b-trace.tar.zst -C trace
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

| Result | Expected output | Guide |
| --- | --- | --- |
| Figs. 8–11 | Six verified simulator CSVs in `results/`. The full run takes about three minutes. | [Simulator](simulator/README.md) |
| Table II | LongBench-E table verified from archived scores. Full GPU inference is estimated at 16–20 hours on six L40S GPUs or 60–70 hours on three. | [Accuracy](acc/README.md) |
| Fig. 16(b) | Seven capacities verified in `algorithm/results/capacity_sweep.csv`. Miss rate falls from 5.48% to 0.61%. | [Quest residency](algorithm/README.md) |
| Fig. 18 | 56 rows computed from archived L40S timings. The normalized FP16 ALISA geometric mean is 0.42804. | [GPU throughput](gpu_throughput/README.md) |
| Fig. 12 | Four area and power aggregates in `RTL/ae-work/evidence/results/paper-comparison.csv`, projected using six TopK engine equivalents and 12.5 W of off-chip DRAM power. | [RTL](RTL/README.md) |
| Supplementary Rocket/Gemmini | 0.67% incremental system overhead and 0.98% total layer overhead across 96 pairs. The export writes 192 workloads and 48,960 native operators. | [Rocket/Gemmini](gemmini/README.md) |

The component guides also cover fresh GPU measurements, RTL synthesis, and Rocket/Gemmini simulation.

[Artifact Appendix (PDF)](ARTIFACT_APPENDIX.pdf) · [Artifact Appendix (Markdown)](ARTIFACT_APPENDIX.md)
