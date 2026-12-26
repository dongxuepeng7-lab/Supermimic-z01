"""Copy the aligned SuperMimic Z01 sources to a new reproducibility archive. No training."""
import argparse,sys,os,hashlib,json,time,tarfile,io,subprocess
from pathlib import Path
EXPECTED={'bridge/tools/z01_compare/official.py': '4f79ed8b0251d0d00e7d669067961286eabbbeb98a781abeb0a51984c711ac9f', 'port/src/supermimic/utils/tracking_reward.py': 'd21f309c2461960389cc759841167ee0a0ebed764208f73a8f651361ff559fa1', 'port/src/supermimic/representations.py': '7c15600e79896afd7702d4e737bc65e9c9a65f8e94da1843cf7bf8a29410e5f4', 'port/src/supermimic/tasks/z01.py': 'f7c48ae3632225b61b1abfa729fd149bb2f56326a357116efa4581f55a94e09b', 'bridge/tools/z01_compare/run_effort_trial.py': 'a6d66170509f4d4ba66c6479ecb991fab5d1bb58c71b5c43b795fb08bd036af4', 'port/src/supermimic/models.py': '7c31a01365daff6d4dcd61cfbb7d3f40e642e5917bca3f13934e66b17bfb7890', 'port/src/supermimic/runners/supermimic_runner.py': '82fe99083b8a5bc0b7e77540d04e45210fb64b61e27c8c546f959a6794218b22', 'bridge/tools/z01_compare/effort_dynamics.py': '7413c4617ba146973b164752cc0b8c06dcd1a7bc308f8609fca9290c4a0e385b', 'bridge/tools/z01_compare/online_observer.py': '12b64e900640e6bfbccc5e49ef173845643e39fee2b5adf86aa2173f87021220', 'bridge/tools/z01_compare/next_frame_trial.py': '36307f9d6b5091416139e2a78151ef5a43023b503c894013a5fa63c209f2df7a', 'bridge/src/partymimic/experiments/official_policy.py': '9551dcd04082e013f8b8917ee791be33615fe2b95e8d20b33daa950531f900a5', 'bridge/src/partymimic/evaluate.py': 'e07cc319d4170428bc5674eeb6ccc19bc89d4171852f47d1854c0608298bb0f6', 'bridge/tools/z01_compare/raw_wm_next_frame_trial.py': '07696c611cf83de4685756830e37dc807674ce3618556b083e6aff5e635e1ba0'}
def sha(b):return hashlib.sha256(b).hexdigest()
cli=argparse.ArgumentParser(description=__doc__)
cli.add_argument('--port',type=Path,default=Path.home()/'project/supermimic')
cli.add_argument('--bridge',type=Path,default=Path.home()/'z01_compare_v1')
cli.add_argument('--out',type=Path,default=Path('runs/r27_full_ermimic/5080_export'))
opt=cli.parse_args()
roots={'port':opt.port.resolve(),'bridge':opt.bridge.resolve()}
inputs={}
audit={}
def add(folder,p):
    root=roots[folder]
    if not p.is_file() or p.is_symlink() or not p.resolve().is_relative_to(root):return
    rel=p.relative_to(root)
    if any(x.startswith('.') or x in ('__pycache__','logs','runs','wandb') for x in rel.parts): return
    if p.stat().st_size>50000000:return
    inputs[folder+'/'+str(rel)]=p
for name,root in roots.items():
    for filename in ('pyproject.toml','uv.lock','LICENSE','LICENSE.md','LICENSE.txt','requirements.txt'):
        add(name,root/filename)
    directories=['src/supermimic'] if name=='port' else ['tools/z01_compare','src/partymimic']
    for d in directories:
        for p in (root/d).rglob('*'):
            if p.suffix.lower() in ('.py','.yaml','.toml','.xml','.urdf','.stl','.obj','.ini','.yaml','.yml'):add(name,p)
    for p in (root/'scripts').glob('*z01*.sh'):add(name,p)
    try: audit[name+'_git']=subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True,stderr=subprocess.DEVNULL).strip()
    except Exception:audit[name+'_git']=None
audit['expected']={}
for src,h in EXPECTED.items():
    for name,base in [('port','port/'),('bridge','bridge/')]:
        if src.startswith(base):
            rel=name+'/'+src[len(base):]
            found=sha(inputs[rel].read_bytes()) if rel in inputs else None
            audit['expected'][rel]={'expected':h,'found':found,'ok':found==h}
if not inputs:sys.exit('No source files. Check --port and --bridge.')
py=roots['port']/'.venv/bin/python'
if py.is_file():
    audit['packages']=subprocess.check_output([str(py),'-IB','-c',
        'import importlib.metadata as m,json,sys;print(json.dumps(dict(python=sys.version,versions={p.name:p.version for p in m.distributions()})))'],text=True)
audit['files']={k:sha(v.read_bytes()) for k,v in inputs.items()}
audit['ok']=len(audit['expected'])==len(EXPECTED) and all(v['ok'] for v in audit['expected'].values())
opt.out.mkdir(exist_ok=True,parents=True)
archive=opt.out/('r27_aligned_sources_'+str(time.time_ns())+'.tar.gz')
with tarfile.open(archive,'x:gz') as tf:
    for k,p in inputs.items():
        data=p.read_bytes()
        if sha(data)!=audit['files'][k]: raise RuntimeError('Input changed: '+k)
        ti=tarfile.TarInfo(k);ti.size=len(data);tf.addfile(ti,io.BytesIO(data))
    data=json.dumps(audit,indent=2).encode()
    ti=tarfile.TarInfo('audit.json');ti.size=len(data);tf.addfile(ti,io.BytesIO(data))
Path(str(archive)+'.sha256').write_text(sha(archive.read_bytes())+'  '+archive.name+'\n')
print('Expected sources matched:',audit['ok'])
print('Missing or changed:',[k for k,v in audit['expected'].items() if not v['ok']])
print('Return',archive,'and its .sha256')
