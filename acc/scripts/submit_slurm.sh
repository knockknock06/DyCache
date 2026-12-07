#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
if [[ $# != 1 ]]; then
  echo "Usage: $0 PREPARED_RUN_DIRECTORY" >&2
  exit 2
fi
run=$(realpath -- "$1")
gqa=${ACC_GQA_PYTHON:-"$root/.env/gqa/bin/python"}
longchat=${ACC_LONGCHAT_PYTHON:-"$root/.env/longchat/bin/python"}
python=$gqa
if [[ ! -x "$python" ]]; then
  python=$longchat
fi
plan_scopes=$("$python" -B - "$run/plan.json" <<'PY'
import json, sys
with open(sys.argv[1]) as stream:
    models = json.load(stream)["models"]
print(" ".join(dict.fromkeys("longchat" if model == "longchat" else "gqa" for model in models)))
PY
)
read -r -a scopes <<< "$plan_scopes"
for scope in "${scopes[@]}"; do
  if [[ "$scope" == gqa ]]; then interpreter=$gqa; else interpreter=$longchat; fi
  if [[ ! -x "$interpreter" ]]; then
    echo "Missing $scope interpreter: $interpreter" >&2
    exit 2
  fi
done

mkdir -p "$run/logs"
partition=${ACC_SLURM_PARTITION:-athena-genai}
common=(--parsable)
if [[ -n "${ACC_SLURM_ACCOUNT:-}" ]]; then
  common+=(--account="$ACC_SLURM_ACCOUNT")
fi
dependencies=()
for scope in "${scopes[@]}"; do
  options=()
  if [[ "$scope" == longchat ]]; then
    devices=2
    workers=${ACC_LONGCHAT_WORKERS:-1}
    if [[ -n "${ACC_LONGCHAT_NODE:-}" ]]; then
      options+=(--nodelist="$ACC_LONGCHAT_NODE")
    fi
  else
    devices=1
    workers=${ACC_GQA_WORKERS:-4}
  fi
  if ! [[ "$workers" =~ ^[1-9][0-9]*$ ]]; then
    echo "Invalid $scope worker count: $workers" >&2
    exit 2
  fi
  if (( workers > 1 )); then
    options+=(--array="0-$((workers-1))")
  fi
  id=$(sbatch "${common[@]}" --partition="$partition" "${options[@]}" --job-name="table2-$scope" --gres="gpu:$devices" \
    --cpus-per-task=4 --mem=40G --time="${ACC_WORKER_WALLTIME:-24:00:00}" \
    --output="$run/logs/$scope-%j.log" "$root/scripts/slurm_worker.sh" "$root" "$run" "$scope")
  dependencies+=("${id%%;*}")
  printf '%s worker job: %s\n' "$scope" "$id"
done
dependency_list=$(IFS=:; printf '%s' "${dependencies[*]}")
id=$(sbatch "${common[@]}" --partition="${ACC_SCORE_PARTITION:-$partition}" --job-name=table2-score \
  --dependency="afterok:$dependency_list" --kill-on-invalid-dep=yes --cpus-per-task=2 --mem=16G --time=01:00:00 \
  --output="$run/logs/score-%j.log" "$root/scripts/slurm_score.sh" "$root" "$run" "${scopes[@]}")
printf 'Scoring job: %s\n' "$id"
