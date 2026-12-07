# LongBench-E accuracy (Table II)

The evaluation covers Qasper, GovReport, RepoBench-P, and SAMSum on LongChat-7B-v1.5-32K, Llama-3.1-8B-Instruct, and Mistral-7B-Instruct-v0.2. It uses 1,024- and 2,048-token attention budgets. The full plan has 52 model–method–task evaluations and 14,612 predictions. Dense inference is shared between budgets.

## Verify the archived table on CPU

Run from the DyCache root with the [shared environment](../README.md#setup) active.

```bash
cd acc
sha256sum -c --strict --quiet MANIFEST.sha256
python -B table2.py reference --out runs/reference
cmp runs/reference/table2-reference.csv reference/table2-reference.csv
```

The command generates and verifies all 18 rows of Table II in CSV, Markdown, and LaTeX. The Llama and Mistral Quest+DyCache rows use Quest+CSKV. [Reference table](reference/table2-reference.md) · [Score provenance](reference/archive_audit.csv)

## Full-profile runtime

| 48 GB L40S GPUs | Concurrent workers | Estimated inference time |
| --- | --- | ---: |
| 6 | One two-GPU LongChat worker and four one-GPU GQA workers | 16–20 hours |
| 3 | One two-GPU LongChat worker and one one-GPU GQA worker | 60–70 hours |

Estimates use archived generation timings totaling about 62 GQA GPU-hours and 16 elapsed hours on the two-GPU LongChat worker. Allow another 15–30 minutes for input preparation and CPU scoring. The estimates assume a ready environment, cached assets, and an active GPU allocation.

Slurm requests four CPU cores and 40 GiB of host RAM per GPU worker, and two cores and 16 GiB for scoring. For three GPUs, set `ACC_GQA_WORKERS=1` and increase `ACC_WORKER_WALLTIME` or resume across jobs.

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

Use `--profile smoke` in a fresh output directory to check one Qasper example per condition, or `--profile sampled` for 7,420 predictions across 26 evaluations. Use the default full profile for all task scores.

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

The scorer checks prediction text hashes for all rows, token hashes for the GQA rows, and scores for complete tasks. Outputs include `scores.csv`, `summary.json`, and the full or sampled tables. Reference differences produce a nonzero exit code.
