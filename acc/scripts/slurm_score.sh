#!/usr/bin/env bash
set -euo pipefail
root=$1
gqa=${ACC_GQA_PYTHON:-"$root/.env/gqa/bin/python"}
longchat=${ACC_LONGCHAT_PYTHON:-"$root/.env/longchat/bin/python"}
run=$2
shift 2
for scope in "$@"; do
  python=$gqa
  if [[ "$scope" == longchat ]]; then
    python=$longchat
  fi
  "$python" -Bu "$root/table2.py" score --run "$run" --scope "$scope"
done
exec "$python" -Bu "$root/table2.py" table --run "$run" --verify-reference
