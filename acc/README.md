# LongBench-E accuracy (Table II)

The evaluation covers Qasper, GovReport, RepoBench-P, and SAMSum on LongChat-7B-v1.5-32K, Llama-3.1-8B-Instruct, and Mistral-7B-Instruct-v0.2. It uses 1,024- and 2,048-token attention budgets. The full plan has 60 model–method–task evaluations and 16,860 predictions. Dense inference is shared between budgets.

## Verify the archived table on CPU

Run from the DyCache root with the [shared environment](../README.md#setup) active.

```bash
cd acc
sha256sum -c --strict --quiet MANIFEST.sha256
python -B table2.py reference --out runs/reference
cmp runs/reference/table2-reference.csv reference/table2-reference.csv
```

The command checks archived scores against Table II and exports all 18 rows in CSV, Markdown, and LaTeX. It uses the published LongChat Quest+DyCache scores for those rows. [Reference table](reference/table2-reference.md) · [Score provenance](reference/archive_audit.csv)

## GPU runtime

| 48 GB L40S GPUs | Concurrent workers | Estimated inference time for the archived workload |
| --- | --- | ---: |
| 6 | One two-GPU LongChat worker and four one-GPU GQA workers | 16–20 hours |
| 3 | One two-GPU LongChat worker and one one-GPU GQA worker | 60–70 hours |

Estimates use archived generation timings totaling about 62 GQA GPU-hours and 16 elapsed hours on the two-GPU LongChat worker. The independent LongChat restoration runs add 2,248 predictions beyond the timed workload. Allow another 15–30 minutes for input preparation and CPU scoring. The estimates assume a ready environment, cached assets, and an active GPU allocation.

Slurm requests four CPU cores and 40 GiB of host RAM per GPU worker, and two cores and 16 GiB for scoring. Increase `ACC_WORKER_WALLTIME` or resume across jobs for longer runs. For three GPUs, set `ACC_GQA_WORKERS=1`.

## Set up fresh GPU inference

Use Linux x86-64, CPython 3.10 with `venv`, and a CUDA 12.4-compatible NVIDIA driver. The reference runs used 48 GB NVIDIA L40S GPUs. Allocate two GPUs on one host per full LongChat worker and one GPU per Llama or Mistral worker. Allow about 70 GiB for the model snapshots and environments.

The setup builds two environments from `environment/`. LongChat uses PyTorch 2.5.0 with CUDA 12.4, Transformers 4.45.2, and FlashAttention 2.6.3. Llama and Mistral use PyTorch 2.4.0 with CUDA 12.1 and Transformers 4.38.2. Building FlashAttention requires the CUDA 12.4 toolkit and a compatible host C++ compiler. Set `CUDA_HOME` and add `$CUDA_HOME/bin` to `PATH` for a custom toolkit location. You can also set `ACC_FLASH_ATTN_WHEEL` to a wheel matching the environment's Python, PyTorch, CUDA, and C++ ABI.

If system Python lacks `venv` or `ensurepip`, create a Conda Python 3.10 environment first.

```bash
conda create -n dycache-acc-python python=3.10
conda activate dycache-acc-python
export ACC_PYTHON="$(command -v python)"
```

From `acc/`, build and select the two runtime environments.

```bash
bash scripts/setup.sh
export ACC_GQA_PYTHON="$PWD/.env/gqa/bin/python"
export ACC_LONGCHAT_PYTHON="$PWD/.env/longchat/bin/python"
```

Set `ACC_PYTHON` before setup if your Python 3.10 executable is outside `PATH`. To reuse matching environments, point the two interpreter variables at their Python executables.

Obtain access to the gated Llama checkpoint and authenticate through `"$PWD/.env/gqa/bin/hf" auth login` or your existing Hugging Face environment. Then fetch or validate the inputs.

```bash
"$ACC_GQA_PYTHON" table2.py assets --download
```

For cached or local data, omit `--download` and optionally set `ACC_MODEL_LONGCHAT`, `ACC_MODEL_LLAMA`, `ACC_MODEL_MISTRAL`, or `ACC_LONGBENCH_ARCHIVE`. The K/V checkpoints are shared with the GPU throughput workflow. Keep the entire DyCache tree together when moving the artifact. [Asset manifest](assets/manifest.json)

## Run and verify GPU inference

Prepare a new directory on a filesystem shared by the GPU workers.

```bash
export RUN="$PWD/runs/table2-full"
"$ACC_GQA_PYTHON" table2.py prepare --run "$RUN"
```

Use `--profile smoke` to check one Qasper example per condition, or `--profile sampled` for 8,544 predictions across 30 evaluations. Add `--models longchat` to check LongChat alone. Use the default full profile for all task scores.

For LongChat Quest+DyCache, the Quest attention layers retain prefill hidden states in the model's original BF16 dtype and reconstruct prompt K/V using the original projections and RoPE at the first decode step. This run measures accuracy with reconstructed K/V under a fixed Quest budget. For Llama and Mistral, Quest+DyCache uses Quest+CSKV.

On Athena or another configured Slurm cluster, submit the run and check its progress.

```bash
scripts/submit_slurm.sh "$RUN"
"$ACC_GQA_PYTHON" table2.py status --run "$RUN"
```

The submitter starts scoring after the workers finish and writes logs to `$RUN/logs/`. Set `ACC_SLURM_PARTITION` and `ACC_SLURM_ACCOUNT` for your allocation. Set `ACC_LONGCHAT_WORKERS` and `ACC_GQA_WORKERS` to control parallelism. Resubmit the same run to resume incomplete shards.

With existing GPU allocations, run each worker in its own allocation with the assigned devices visible through `CUDA_VISIBLE_DEVICES`.

```bash
"$ACC_LONGCHAT_PYTHON" -u table2.py worker --run "$RUN" --scope longchat
"$ACC_GQA_PYTHON" -u table2.py worker --run "$RUN" --scope gqa
```

After the workers finish, score the predictions and verify the table.

```bash
"$ACC_LONGCHAT_PYTHON" table2.py score --run "$RUN" --scope longchat
"$ACC_GQA_PYTHON" table2.py score --run "$RUN" --scope gqa
"$ACC_GQA_PYTHON" table2.py table --run "$RUN" --verify-reference
```

The scorer checks prediction text hashes for all rows, token hashes for the GQA rows, and scores for complete tasks. For the LongChat restoration run, it compares new predictions with the archived Quest text hashes and scores with Table II. Outputs include `scores.csv`, `summary.json`, and the full or sampled tables. Reference differences produce a nonzero exit code.
