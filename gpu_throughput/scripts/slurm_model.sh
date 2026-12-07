#!/usr/bin/env bash
set -euo pipefail

root=$(pwd -P)
python=${DYCACHE_PYTHON:-python}
job_dir=${1:?Provide the output directory}
models=(llama2_7b qwen15_7b mistral_7b llama31_8b llama2_13b qwen15_14b qwen25_14b)
model=${models[${SLURM_ARRAY_TASK_ID:?}]}
echo "Job ${SLURM_JOB_ID:?} on $(hostname) for $model"

"$root/scripts/run_model.sh" baseline "$model" "$job_dir/baseline/$model"
"$root/scripts/run_model.sh" alisa75 "$model" "$job_dir/alisa75/$model"

(
    flock -x 9
    for key in "${models[@]}"; do
        [[ -s "$job_dir/baseline/$key/provenance.json" && -s "$job_dir/alisa75/$key/artifact_manifest.json" ]] || exit 0
    done
    [[ -f "$job_dir/data.csv" ]] || "$python" "$root/benchmark/summarize_results.py" \
        --baseline "$job_dir/baseline" --alisa75 "$job_dir/alisa75" --out "$job_dir/data.csv"
) 9>"$job_dir/aggregate.lock"
