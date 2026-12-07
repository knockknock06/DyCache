# GPU throughput for Fig. 18

This component reproduces the seven-model GPU throughput table from raw NVIDIA L40S measurements. It includes the updated FP16 ALISA series with a fixed 75% total GPU hit rate. The revised plot and numeric data are bundled alongside the original logs, timing scripts, CUDA/Triton kernels, and allocation settings. [Figure PDF](recorded/figure/throughput_comparison.pdf) · [Figure data](recorded/figure/data.csv)

## Recompute the table on CPU

Run from the DyCache artifact root with the shared `dycache` environment active. The verifier uses the Python standard library, bundled records, and SHA-256 checksums. The package contains approximately 2.0 GB of inputs, primarily the CSKV factors used for optional GPU reruns. The table computation took about 0.1 seconds locally, excluding checksum validation.

```bash
cd gpu_throughput
sha256sum -c --strict --quiet MANIFEST.sha256
out=$(mktemp -d runs/fig18-replay.XXXXXX)
python -B benchmark/summarize_results.py --verify-reference --out "$out/data.csv"
```

Expect `All 56 bundled Figure 18 rows reproduced from raw timing records.` The verifier checks seven methods across seven models, plus seven geometric means. It recomputes throughput from 64 step timings per repeat, takes the median of three repeats, normalizes each model to DyCache, and compares the resulting table with the bundled figure data at a relative tolerance of `1e-12`. The fixed-hit ALISA check also verifies that CPU-fetched and recomputed K/V rows sum to 25% of the selected rows at each measured step.

| Method | Normalized throughput geometric mean |
| --- | ---: |
| ALISA, fixed 75% hit rate | 0.428043600950056 |
| Dense + Full KV | 0.475827676629270 |
| HCache | 0.167556599041555 |
| DyCache without residency policy | 0.564174906582862 |
| Sparse + Full KV | 0.672543479071991 |
| SolidAttention | 0.431204446561321 |
| DyCache | 1.000000000000000 |

The CPU replay performed during integration produced a byte-identical CSV. [Reproduced CSV](reproduced/figure18.csv) · [Series before the ALISA update](recorded/baseline/figure_data_before_replacement.csv)

## Repeat the GPU measurements

Use an exclusive NVIDIA L40S (SM 8.9), Python 3.10, PyTorch 2.5.0+cu124, Triton 3.1.0, and Transformers 4.45.2. The measured runs used a single 48 GB L40S and capped the PyTorch allocator at 43.5 GiB. The supplied GPU environment lock is separate from the shared CPU environment. The environment installer requires Conda and access to the package indexes. A CUDA 12.4 `nvcc` is required when rebuilding the native library. [Recorded system configuration](environment/system.json)

Create the GPU environment from this component directory and check the available model assets. The bundled files provide the WikiText prompt source and recorded CSKV factors. The base checkpoints use a local model directory or Hugging Face cache. The model manifest lists the revisions, hashes, and the Athena paths for the two Llama 2 checkpoints.

```bash
bash scripts/create_env.sh "$PWD/.env"
export DYCACHE_PYTHON="$PWD/.env/bin/python"
"$DYCACHE_PYTHON" benchmark/prepare_assets.py --bundled-only
"$DYCACHE_PYTHON" benchmark/prepare_assets.py
```

Use `DYCACHE_MODELS_DIR` for a directory with one subdirectory per model key or `DYCACHE_MODEL_<MODEL_KEY_IN_UPPERCASE>` to override selected checkpoints. Use `benchmark/prepare_assets.py --download` to fetch pinned revisions for models that list one. Gated checkpoints require the corresponding access. [Model manifest](assets/models.json) · [Original Athena guide](README.md)

Run a smoke test from a shell that has an exclusive L40S allocated. The wrapper selects the only visible GPU automatically or accepts its UUID via `CUDA_VISIBLE_DEVICES`.

```bash
smoke=$(mktemp -d runs/fig18-smoke.XXXXXX)
scripts/run_model.sh kernel-check none "$smoke/kernels.json"
scripts/run_model.sh baseline-smoke llama31_8b "$smoke/baselines"
scripts/run_model.sh alisa75-smoke llama31_8b "$smoke/alisa75"
```

On Athena, submit the seven-model Slurm array from the component directory. Set `DYCACHE_SLURM_PARTITION` or `DYCACHE_SLURM_NODE` to select the allocation. The script writes `data.csv` in the new run directory after all models finish.

```bash
scripts/submit_athena.sh "$PWD/runs/figure18_fresh"
```

The benchmark uses a 15,360-token prompt, a 1,024-token sparse attention budget, the recorded per-method batches, 16 warmup steps, and 64 measured decode steps per repeat. Fresh timing depends on the machine. Athena's archived validation covers the rebuilt CUDA kernel and the Llama3.1-8B smoke runs for all six other series and fixed-hit FP16 ALISA. [Validation log](recorded/package_validation/slurm-257792.log)
