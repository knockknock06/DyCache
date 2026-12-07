#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 3 ]]; then
    echo "Usage: $0 {baseline|alisa75|alisa-natural|baseline-smoke|alisa75-smoke|kernel-check} MODEL OUTPUT" >&2
    exit 2
fi
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
python=${DYCACHE_PYTHON:-python}
mode=$1
model=$2
out=$3
export HF_HUB_OFFLINE=1
export CUDA_VISIBLE_DEVICES
CUDA_VISIBLE_DEVICES=$("$python" "$root/benchmark/cuda_uuid.py")

case "$mode" in
    baseline)
        exec "$python" -u "$root/benchmark/run_multimodel_baselines.py" --model "$model" --out "$out" \
            --recorded-batches --methods dense_fullkv hcache without_rp sparse_fullkv solidattention ours
        ;;
    alisa75)
        if [[ "$model" == mistral_7b ]]; then
            export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
        fi
        exec "$python" -u "$root/benchmark/run_alisa_paper.py" --model "$model" --out "$out" --fixed-75-hit
        ;;
    alisa-natural)
        exec "$python" -u "$root/benchmark/run_alisa_paper.py" --model "$model" --out "$out"
        ;;
    baseline-smoke)
        exec "$python" -u "$root/benchmark/run_multimodel_baselines.py" --model "$model" --out "$out" \
            --smoke --methods dense_fullkv hcache without_rp sparse_fullkv solidattention ours
        ;;
    alisa75-smoke)
        exec "$python" -u "$root/benchmark/run_alisa_paper.py" --model "$model" --out "$out" \
            --smoke --smoke-phase 3 --fixed-75-hit
        ;;
    kernel-check)
        exec "$python" -u "$root/benchmark/test_multimodel_kernels.py" --out "$out"
        ;;
    *)
        echo "Unknown benchmark mode: $mode" >&2
        exit 2
        ;;
esac
