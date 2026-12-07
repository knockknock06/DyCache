#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
if [[ $# != 1 ]]; then
    echo "Usage: $0 NEW_OUTPUT_DIRECTORY" >&2
    exit 2
fi

out=$(realpath -m -- "$1")
mkdir -- "$out"
mkdir -- "$out/logs" "$out/baseline" "$out/alisa75"
options=(--parsable --partition="${DYCACHE_SLURM_PARTITION:-athena-genai}"
         --gres=gpu:1 --cpus-per-task=4 --mem=64G --time=01:30:00
         --array=0-6%1 --job-name=dycache-fp16 --chdir="$root"
         --output="$out/logs/%A_%a.log")
if [[ -n ${DYCACHE_SLURM_NODE:-} ]]; then
    options+=(--nodelist="$DYCACHE_SLURM_NODE")
fi
job=$(sbatch "${options[@]}" "$root/scripts/slurm_model.sh" "$out")
printf '%s\n' "$job" > "$out/slurm_job_id"
printf 'Slurm job %s\nResults %s\n' "$job" "$out"
