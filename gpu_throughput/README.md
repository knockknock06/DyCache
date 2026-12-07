# GPU decode throughput (Fig. 18)

The CPU workflow recomputes the normalized throughput table from archived L40S timings. [Fig. 18 PDF](recorded/figure/throughput_comparison.pdf) · [Reference CSV](recorded/figure/data.csv)

## Recompute the table on CPU

Run from the DyCache root with the [shared environment](../README.md#setup) active.

```bash
cd gpu_throughput
sha256sum -c --strict --quiet MANIFEST.sha256
mkdir -p runs
out=$(mktemp -d runs/fig18-replay.XXXXXX)
python -B benchmark/summarize_results.py --verify-reference --out "$out/data.csv"
```

The verifier checks 49 model–method points and seven geometric means. FP16 ALISA uses a 75% GPU K/V hit rate and has a normalized geometric mean of **0.42804**, with DyCache at 1.0. [Fig. 18 configuration](assets/figure18.json)

## Repeat the GPU measurements

Use an exclusive 48 GB NVIDIA L40S, Python 3.10, PyTorch 2.5.0+cu124, Triton 3.1.0, and Transformers 4.45.2. The benchmark caps the PyTorch allocator at 43.5 GiB. From `gpu_throughput/`, install the GPU environment and verify the model assets.

```bash
bash scripts/create_env.sh "$PWD/.env"
export DYCACHE_PYTHON="$PWD/.env/bin/python"
"$DYCACHE_PYTHON" benchmark/prepare_assets.py --bundled-only
"$DYCACHE_PYTHON" benchmark/prepare_assets.py
```

Use one subdirectory per model key under `DYCACHE_MODELS_DIR`, or set `DYCACHE_MODEL_<MODEL_KEY_IN_UPPERCASE>` for a single checkpoint. Run `"$DYCACHE_PYTHON" benchmark/prepare_assets.py --download` to fetch pinned snapshots. Gated checkpoints require access. [Model manifest](assets/models.json)

Run the smoke tests with one L40S visible. Set `CUDA_VISIBLE_DEVICES` to its UUID when selecting a device.

```bash
mkdir -p runs
smoke=$(mktemp -d runs/fig18-smoke.XXXXXX)
scripts/run_model.sh kernel-check none "$smoke/kernels.json"
scripts/run_model.sh baseline-smoke llama31_8b "$smoke/baselines"
scripts/run_model.sh alisa75-smoke llama31_8b "$smoke/alisa75"
```

Run both timing configurations for one model, or submit all seven using Slurm.

```bash
scripts/run_model.sh baseline llama31_8b runs/baseline/llama31_8b
scripts/run_model.sh alisa75 llama31_8b runs/alisa75/llama31_8b

scripts/submit_athena.sh "$PWD/runs/figure18_fresh"
```

Set `DYCACHE_SLURM_PARTITION` or `DYCACHE_SLURM_NODE` for the allocation. The Slurm script writes `data.csv` when all models finish. To rebuild the native library, set `DYCACHE_REBUILD_NATIVE=1` and point `DYCACHE_NVCC` to CUDA 12.4 `nvcc` before running the kernel check.

Each repeat uses a 15,360-token prompt, a 1,024-token sparse budget, 16 warmup steps, and 64 timed decode steps. The table uses the median of three repeats and normalizes each model to DyCache. The benchmark uses controlled cache configurations and times decode after prefill.
