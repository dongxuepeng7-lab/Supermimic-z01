from pathlib import Path
import hashlib,shutil,tarfile,json
base=Path('tmp/ivg/transfer')
out=Path("output/ER_Mimic_IVG_20261217")
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
for src in ['tools/z01_compare/robustness.py','tools/z01_compare/robustness_extension.py','tools/z01_compare/ivg_verify.py','configs/ral/z01_supermimic_comparison_v1.json','release/ral/params.csv','pyproject.toml','uv.lock','LICENSE','THIRD_PARTY_NOTICES.md','README.md','src/partymimic','assets/z01','assets/hhtools_robots/z01','Z01_v1.6_whole_body/meshes','data/motions/z01_lafan_v2_clean']:
 p=Path(src)
 (base/p).parent.mkdir(exist_ok=True,parents=True)
 if p.is_dir():
  shutil.copytree(p,base/p,dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
 else:shutil.copy2(p,base/p)
d=Path('logs/z01_compare/received/5663d34e657a391a/train')
(base/'legacy_hashes.json').write_text(json.dumps({p.name:json.loads((p/'complete.json').read_text())['policy_10.pt'] for p in sorted(d.glob('s*_official'))},indent=2))
shutil.copy2(base/'PROMPT_ZH.md',out/'PROMPT_ZH.md')
files=sorted(p.relative_to(base) for p in base.rglob('*') if p.is_file() and p.name!='SHA256SUMS' and not ('logs' in p.relative_to(base).parts or '__pycache__' in p.parts))
(base/'SHA256SUMS').write_text(''.join(f'{sha(base/f)}  {f}\n' for f in files))
archive=out/'ER_Mimic_IVG_aligned_kit.tar.gz'
with tarfile.open(archive, 'w:gz',compresslevel=5) as tar:
 for p in [*files,Path('SHA256SUMS')]:
  tar.add(base/p,arcname=str(Path("ER_Mimic_IVG_aligned_kit")/p))
(archive.with_suffix('.gz.sha256')).write_text(sha(archive)+'  '+archive.name+'\n')
print(len(files),archive.stat().st_size,sha(archive))
