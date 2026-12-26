#!/usr/bin/env bash
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
cd "$repo"
action=${1:-help}
case "$action" in
  check|train)
    official=$(cd "${2:?Pass the path to your adapted official SuperMimic repository}" && pwd)
    if [[ ! -f "$official/src/supermimic/scripts/train.py" ]]; then
      echo "Official training entry missing in $official" >&2
      exit 1
    fi
    if [[ ! -x "${Z01_OFFICIAL_PYTHON:-$official/.venv/bin/python}" ]]; then
      (cd "$official" && uv sync --frozen --no-dev --python 3.13)
    fi
    ;;
  eval|pack) ;;
  *) echo "Usage: $0 check|train /path/to/official-supermimic   OR   $0 eval /path/to/archive.tar.gz --mode check|train"; exit 2 ;;
esac
if [[ ! -x "${Z01_B_PYTHON:-$repo/.venv/bin/python}" ]]; then
  uv sync --frozen --no-dev --python 3.12
fi
local_python=${Z01_B_PYTHON:-$repo/.venv/bin/python}
export PYTHONPATH="$repo/src${PYTHONPATH:+:$PYTHONPATH}"
if [[ "$action" == check || "$action" == train || "$action" == eval ]]; then
  "$local_python" tools/z01_compare/prepare.py
fi
exec "$local_python" tools/z01_compare/benchmark.py "$@"
