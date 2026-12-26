#!/usr/bin/env bash
# Run in the previous aligned IV-G working directory. No training or procedure changes to the runner.
set -euo pipefail
cd -- "$(dirname -- "$0")"
if [[ ! -f SHA256SUMS || ! -f tools/z01_compare/robustness.py ]]; then
    printf 'Extract the patch in the original ER_Mimic_IVG_aligned_kit folder.\n' >&2
    exit 2
fi
echo "539b4db2740aa11459aedf3b8d0f6ebd6a69d863537e3124342942a7e176b098  SHA256SUMS" | sha256sum --check --quiet -
sha256sum --check --quiet SHA256SUMS
sha256sum --check --quiet CONTINUE_SHA256SUMS
py=${PYTHON:-.venv/bin/python}
if [[ ! -x "$py" ]]; then
    echo "Pass PYTHON=/path/to/the/original/.venv/bin/python" >&2
    exit 2
fi
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
root=${1:-aligned_train}
if [[ ! -d "$root/s23001_official" ]]; then
    echo 'Pass the original aligned_train path as the first argument.' >&2
    exit 2
fi
adapter=${2:-aligned_adapter.py}
if [[ ! -f "$adapter" && -f logs/z01_robustness/aligned_adapter.py ]]; then
    adapter=logs/z01_robustness/aligned_adapter.py
fi
if [[ ! -f "$adapter" ]]; then
    echo "Pass the validated aligned_adapter.py path as the second argument." >&2
    exit 2
fi
base=logs/z01_robustness/continue01
mkdir -p "$base"
"$py" -u tools/z01_compare/ivg_continue.py --method aligned --root "$root" --adapter "$adapter" 2>&1 | tee -a "$base/console.log"
"$py" tools/z01_compare/ivg_continue_report.py --method aligned | tee "$base/verify.txt"
"$py" - <<'PY' > "$base/versions.txt"
import sys,torch,importlib.metadata as metadata
print(sys.version,torch.cuda.get_device_name())
for pkg in ['torch','mjlab','mujoco','mujoco-warp','warp-lang','numpy']:
    print(pkg,metadata.version(pkg))
PY
pkg=ER_Mimic_continue01_aligned_return.tar.gz
tar -czf "$pkg.tmp" "$base/console.log" "$base/verify.txt" "$base/versions.txt" "$base/aligned" "$base/report/aligned" CONTINUE_SHA256SUMS
mv "$pkg.tmp" "$pkg"
sha256sum "$pkg" > "$pkg.sha256"
echo "Done. Return $pkg and $pkg.sha256"
