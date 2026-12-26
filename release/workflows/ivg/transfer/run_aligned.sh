#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
root=${1:?Provide the absolute path to the aligned train directory}
adapter=${2:?Provide the absolute path to the validated inference adapter}
root=$(realpath "$root")
adapter=$(realpath "$adapter")
py=${PYTHON:-.venv/bin/python}
sha256sum --check --quiet SHA256SUMS
test -s "$adapter"
test -s provenance.md
mkdir -p logs/z01_robustness
"$py" - "$root" "$adapter" <<'PY'
import hashlib,json,sys
from pathlib import Path
root,adapter=map(Path,sys.argv[1:])
deny=set(json.loads(Path("legacy_hashes.json").read_text()).values())
for seed in range(23001,23006):
    d=root/f's{seed}_official'
    pt=d/'policy_10.pt'
    digest=hashlib.sha256(pt.read_bytes()).hexdigest()
    if digest in deny: raise RuntimeError('legacy policy '+str(pt))
    meta=json.loads((d/'trial.json').read_text())
    if meta['method']!='official' or meta['seed']!=seed: raise RuntimeError(str(d))
    if json.loads((d/'checkpoints.json').read_text())['points'][-1]['sim_steps']!=12865536: raise RuntimeError('budget')
    if json.loads((d/'complete.json').read_text())[pt.name]!=digest: raise RuntimeError('bad hash')
    for mode in ('push','payload'):
        for block in ('ivg01','ivg_high'):
            mark=Path("logs/z01_robustness")/block/'aligned'/f'{mode}_{seed}.json'
            if mark.exists():
                prior=json.loads(mark.read_text())
                if prior['actor']!=digest or prior['adapter']!=hashlib.sha256(adapter.read_bytes()).hexdigest():
                    raise RuntimeError("Existing results use a different actor/adapter. Use a fresh extraction.")
    print(seed, digest)
PY
args=(--root "$root" --adapter "$adapter" --method aligned --schedule schedule)
if [[ "${EAGER:-0}" == "1" ]]; then args+=(--eager); fi
"$py" -u tools/z01_compare/robustness.py "${args[@]}" 2>&1 | tee -a logs/z01_robustness/primary.log
"$py" tools/z01_compare/ivg_verify.py --adapter "$adapter" --primary-only
"$py" -u tools/z01_compare/robustness_extension.py "${args[@]}" 2>&1 | tee -a logs/z01_robustness/high.log
"$py" tools/z01_compare/ivg_verify.py --adapter "$adapter" | tee logs/z01_robustness/check.txt
cp "$adapter" logs/z01_robustness/aligned_adapter.py
"$py" - <<'PY' > logs/z01_robustness/environment.txt
import sys,importlib.metadata as md,torch
print(sys.version,torch.cuda.get_device_name())
for name in ['torch','mujoco','mujoco-warp','mjlab','numpy','warp-lang']:
    print(name,md.version(name))
PY
tar -czf ER_Mimic_IVG_aligned_return.tar.gz logs/z01_robustness provenance.md SHA256SUMS
sha256sum ER_Mimic_IVG_aligned_return.tar.gz > ER_Mimic_IVG_aligned_return.tar.gz.sha256
printf 'Verified. Return ER_Mimic_IVG_aligned_return.tar.gz and its .sha256 file.\n'
