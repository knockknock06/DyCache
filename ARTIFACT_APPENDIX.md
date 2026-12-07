# DyCache Artifact Appendix

## A. Abstract

The DyCache artifact includes a hardware simulator, Quest-based cache management, GPU benchmarks, accelerator RTL, and a Rocket/Gemmini experiment. It provides workflows for Figs. 8–12, 16(b), and 18, the supplementary 700 MHz Rocket/Gemmini overhead measurements, and the LongBench-E accuracy results for Table II.

## B. Artifact check-list (meta-information)

- **Algorithm.** Quest page selection and Rank-Kernel residency prediction with a four-step rank history.
- **Programs.** Python and Bash, bundled SCALE-Sim, PyTorch with CUDA and Triton kernels, SystemVerilog RTL, and a Verilator-based Rocket/Gemmini harness.
- **Models.** OPT, Llama, Mistral, and Qwen model configurations. The Quest trace uses LongChat-7B-v1.5-32K.
- **Data.** LongBench GovReport, LongBench-E, WikiText-2 Raw v1, model operating points, per-step GPU timings, Genus synthesis reports, and Rocket/Gemmini cycle traces.
- **Metrics.** Inter-token latency, decode throughput, cache misses and conversions, component area and power, layer overhead, and accuracy. Outputs are CSV and JSON tables.
- **Resources.** Linux x86-64, 4 GB RAM, and approximately 12 GiB of disk for the package, installation, and default CPU workflows. Fresh measurements have the requirements listed below.
- **Execution and time.** Python and Bash entry points. On an AMD EPYC 7763, the simulator took 175 seconds and the Quest replay took 67 seconds with 12 workers, excluding setup and trace extraction.
- **Licenses.** The simulator and Quest code include MIT notices. Bundled dependencies carry their license notices. Upstream model and dataset terms apply.

## C. Description

### How to access

Download and unpack the artifact package from [Zenodo](https://doi.org/10.5281/zenodo.24915471), or clone the [GitHub repository](https://github.com/knockknock06/DyCache.git). The artifact includes the reference tables, inputs, and archived measurements used in the default workflows. For a Git checkout, follow the root README to fetch the LFS assets and join the Quest trace parts. [Setup](README.md#setup)

### Hardware and software dependencies

The default evaluation uses Python 3.11, NumPy 2.2.6, pandas 3.0.3, GNU tar, and Zstandard. Fresh Quest trace generation was run on an NVIDIA A100 and reserved about 25 GiB of GPU memory. Fresh throughput measurements use an exclusive 48 GB NVIDIA L40S, Python 3.10, PyTorch 2.5.0 with CUDA 12.4, Triton 3.1.0, and Transformers 4.45.2. The native CUDA build uses the CUDA 12.4 toolkit. [Quest workflow](algorithm/README.md) · [GPU workflow](gpu_throughput/README.md)

Fresh RTL runs use Synopsys VCS, Cadence Genus, and the TSMC N28 PDK. The full flow takes approximately 26–28 hours with 16 CPUs per job and at least 256 GB RAM. Fresh Rocket/Gemmini runs use Verilator 5.022 and a bare-metal RISC-V GCC toolchain. The trace sweep took about 107 minutes with 24 workers, excluding the build. The component guides list the remaining build dependencies and host requirements. [RTL workflow](RTL/README.md) · [Rocket/Gemmini workflow](gemmini/README.md)

Fresh Table II inference uses 48 GB NVIDIA L40S GPUs and two Python 3.10 environments. A LongChat worker uses two GPUs, and a Llama or Mistral worker uses one. Allow about 70 GiB for model snapshots and environments. [Accuracy setup](acc/README.md#set-up-fresh-gpu-inference)

Based on archived timings, full Table II inference takes an estimated 16–20 hours on six L40S GPUs (one LongChat worker and four GQA workers) or 60–70 hours on three (one LongChat worker and one GQA worker). Allow another 15–30 minutes for input preparation and CPU scoring. The estimates assume a ready environment, cached assets, and an active GPU allocation.

### Datasets and models

Fig. 16(b) uses LongBench GovReport sample 4, indexed from zero, with a 15,034-token prompt and 2,048 decode steps. Fig. 18 uses 15,360-token prompts from the WikiText-2 Raw v1 training split and seven models from the Llama, Mistral, and Qwen families. The package includes the Quest trace, WikiText prompt input, and CSKV factors. The GPU component's model manifest lists the base checkpoints for fresh throughput runs. [Model manifest](gpu_throughput/assets/models.json)

Table II uses the LongBench-E Qasper, GovReport, RepoBench-P, and SAMSum splits with LongChat-7B-v1.5-32K, Llama-3.1-8B-Instruct, and Mistral-7B-Instruct-v0.2. Fresh inference downloads the pinned model snapshots and dataset archive. [Accuracy asset manifest](acc/assets/manifest.json)

## D. Installation

Run the following commands from the artifact root. Installation accesses Conda and PyPI. The default CPU workflows run offline after installation.

```bash
sha256sum -c SHA256SUMS
conda env create -f environment.yml
conda activate dycache
```

The component guides document setup for the GPU, RTL, and Rocket/Gemmini toolchains.

## E. Experiment workflow

The simulator uses recorded batch sizes and model configurations to evaluate 400 operating points and 112 ALISA and SolidAttention points. The simulation uses BF16 K/V, a 700 MHz clock, and a 4 GB/s backend. The Quest replay holds the attention budget at 256 token slots per head with 16 slots per page and varies the residency capacity. The GPU benchmark uses a 1,024-token budget and records three repeats of 64 measured decode steps after 16 warmup steps. The RTL workflow parses block-level Genus reports. The Rocket/Gemmini workflow aggregates cycle counts from matched one-layer operator traces.

## F. Evaluation and expected results

### 1. Simulator (Figs. 8–11)

Run from the artifact root.

```bash
python -B scripts/reproduce.py
```

The script writes six CSVs to `results/` and checks them against `expected/`. As a spot check, the Fig. 9 geometric means at a 1,000-token budget are 0.58506 for ALISA and 0.33102 for SolidAttention, with DyCache normalized to 1.0. [Simulator workflow](simulator/README.md)

### 2. LongBench-E accuracy (Table II)

From the artifact root, enter `acc/` to render and check the archived scores on CPU.

```bash
cd acc
sha256sum -c --strict --quiet MANIFEST.sha256
python -B table2.py reference --out runs/reference
cmp runs/reference/table2-reference.csv reference/table2-reference.csv
```

The CPU workflow generates and verifies all 18 rows of Table II. The GPU workflow checks new predictions against the packaged references and covers 52 model–method–task evaluations and 14,612 predictions in the full profile. [Accuracy workflow](acc/README.md) · [Reference table](acc/reference/table2-reference.md)

### 3. Quest residency (Fig. 16(b))

From the artifact root, enter `algorithm/` and run the capacity sweep.

```bash
cd algorithm
sha256sum -c SHA256SUMS
mkdir -p trace
tar --zstd -xf dycache-fig16b-trace.tar.zst \
  -C trace
python -B run_mha_capacity_sweep.py \
  --replay-only --trace-dir trace \
  --output-dir results --check-reference
```

The replay verifies per-step counts over 960 layer/head pairs and writes `capacity_sweep.csv`. As resident capacity rises from 512 to 6,144 token slots per head, the miss rate falls from 5.48% to 0.61% and the capacity-normalized conversion rate falls from 2.76% to 0.03%. The corresponding conversion volume falls from 14.16 to 1.55 token slots per step and head. [Reference CSV](algorithm/reproduced/capacity_sweep.csv)

### 4. GPU throughput (Fig. 18)

From the artifact root, enter `gpu_throughput/` and regenerate the table.

```bash
cd gpu_throughput
sha256sum -c --strict --quiet MANIFEST.sha256
mkdir -p runs
out=$(mktemp -d runs/fig18-replay.XXXXXX)
python -B benchmark/summarize_results.py \
  --verify-reference --out "$out/data.csv"
```

The verifier checks 49 model–method points and seven geometric means. For FP16 ALISA at a fixed 75% GPU hit rate, the normalized throughput geometric mean is 0.42804. DyCache is normalized to 1.0. The figure and reference CSV are in `recorded/figure/`. [Figure and reference tables](gpu_throughput/recorded/figure/)

### 5. RTL (Fig. 12)

Run from the artifact root.

```bash
python -B RTL/ae/reproduce.py evidence \
  --work RTL/ae-work/evidence
```

The `paper-comparison.csv` output compares four aggregate values under a projection with six TopK engine equivalents and 12.5 W of off-chip DRAM power. The total is 74.19 mm² and 52.26 W, with 0.47% added area and 0.34% added power. [RTL workflow](RTL/README.md#reproduce-fig-12-results)

### 6. Rocket/Gemmini (supplementary)

Run from the artifact root.

```bash
python -B gemmini/reproduce.py audit \
  --work gemmini/work/evidence
python -B gemmini/ref/export_workloads.py \
  --output gemmini/work/workloads
```

The audit aggregates 96 matched pairs and reports 0.67% incremental system overhead and 0.98% total layer overhead under `gemmini/work/evidence/`. The export produces 192 logical workloads and 48,960 native operators. [Rocket/Gemmini workflow](gemmini/README.md#reproduce-the-overhead-results)

## G. Experiment customization

Select simulator studies with `--figures`. Set the Quest residency capacities with `--capacities`. The GPU guide documents checkpoint selection, single-model runs, and the Slurm sweep. [GPU workflow](gpu_throughput/README.md#repeat-the-gpu-measurements)

## H. Methodology

The evaluation follows the HPCA 2027 Artifact Evaluation guidelines and the IEEE reproducibility badging process. [HPCA 2027 AE guidelines](https://conf.researchr.org/track/hpca-2027/hpca-2027-artifact-evaluation)
