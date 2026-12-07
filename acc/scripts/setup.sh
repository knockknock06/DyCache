#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
python=${ACC_PYTHON:-python3.10}
prefix=${1:-"$root/.env"}
choice=${2:-all}
if [[ "$choice" != all && "$choice" != longchat && "$choice" != gqa ]]; then
  echo "Usage: $0 [ENVIRONMENT_ROOT] [all|longchat|gqa]" >&2
  exit 2
fi
"$python" -c 'import sys; assert sys.version_info[:2] == (3,10), "CPython 3.10 is required"'
mkdir -p "$prefix"
prefix=$(cd -- "$prefix" && pwd)

setup_env() {
  local scope=$1 torch_version=$2 cuda_tag=$3 env_python
  "$python" -m venv "$prefix/$scope"
  env_python="$prefix/$scope/bin/python"
  "$env_python" -m pip install 'pip==25.3' 'setuptools==75.8.2' 'wheel==0.45.1' 'packaging==24.2' 'ninja==1.13.0'
  "$env_python" -m pip install --index-url "https://download.pytorch.org/whl/$cuda_tag" "torch==$torch_version+$cuda_tag"
  "$env_python" -m pip install -r "$root/environment/$scope.txt"
  if [[ "$scope" == longchat ]]; then
    if [[ -n "${ACC_FLASH_ATTN_WHEEL:-}" ]]; then
      "$env_python" -m pip install --no-deps "$ACC_FLASH_ATTN_WHEEL"
    else
      MAX_JOBS="${MAX_JOBS:-4}" "$env_python" -m pip install --no-build-isolation 'flash-attn==2.6.3'
    fi
  fi
  "$env_python" -m pip check
  (
    cd "$root"
    "$env_python" -B -c 'import sys; from runtime import verify_environment; verify_environment(sys.argv[1])' "$scope"
    if [[ "$scope" == longchat ]]; then
      "$env_python" -B -c 'import torch, flash_attn; from fastchat.model import get_conversation_template; assert get_conversation_template("vicuna")'
    fi
  )
  printf '%s interpreter: %s\n' "$scope" "$env_python"
}

if [[ "$choice" == all || "$choice" == gqa ]]; then
  setup_env gqa 2.4.0 cu121
fi
if [[ "$choice" == all || "$choice" == longchat ]]; then
  setup_env longchat 2.5.0 cu124
fi
