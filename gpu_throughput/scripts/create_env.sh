#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
if [[ $# != 1 ]]; then
    echo "Usage: $0 NEW_CONDA_PREFIX" >&2
    exit 2
fi
prefix=$(realpath -m -- "$1")
if [[ -e "$prefix" ]]; then
    echo "Choose a new Conda prefix: $prefix" >&2
    exit 1
fi
conda create --yes --prefix "$prefix" --file "$root/environment/conda-linux-64.explicit"
"$prefix/bin/python" -m pip install --index-url https://download.pytorch.org/whl/cu124 'torch==2.5.0+cu124'
"$prefix/bin/python" -m pip install -r "$root/environment/requirements.txt"
"$prefix/bin/python" -m pip check
printf 'Benchmark interpreter %s\n' "$prefix/bin/python"
