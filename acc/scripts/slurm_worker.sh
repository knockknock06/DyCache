#!/usr/bin/env bash
set -euo pipefail
root=$1
run=$2
scope=$3
if [[ "$scope" == gqa ]]; then
  python=${ACC_GQA_PYTHON:-"$root/.env/gqa/bin/python"}
else
  python=${ACC_LONGCHAT_PYTHON:-"$root/.env/longchat/bin/python"}
fi
exec "$python" -Bu "$root/table2.py" worker --run "$run" --scope "$scope" "${@:4}"
