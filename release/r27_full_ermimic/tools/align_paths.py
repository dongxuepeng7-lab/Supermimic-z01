from launch import R,BASE,read,write,sha,env_for,cfg
from pathlib import Path
import json,sys,os,shutil
import importlib.metadata as meta
from verify5080 import expectations
S=R/'5080/9ad66f2c22ab72a5'; C=R/'5080/config_37156997bb68fd6f'
A=R/'aligned'; B=A/'bridge'; T=B/'tools/z01_compare'; D=B/'data/z01_official_comparison_v1'
P=A/'port'; PY=BASE/'tmp/z01_supermimic_v1/supermimic/.venv/bin/python'
F=R/'config/aligned.json'
def stage():
    trail=read(S/'audit.json')
    assert trail['ok'] and read(S/'receipt.json')['filehash']==read(C/'receipt.json')['required_sources_sha256']
    for stem in ['port','bridge']:
        for src in [S,C]:
            for f in (src/stem).rglob('*'):
                if not f.is_file():continue
                dest=A/f.relative_to(src)
                dest.parent.mkdir(parents=True,exist_ok=True)
                if not dest.exists():shutil.copyfile(f,dest)
                assert sha(dest)==sha(f)
    if not (D/'clips').exists(): (D/'clips').symlink_to(R/'5080/converted/06c0fc0a5d0e0d54',target_is_directory=True)
    assert len(list((D/'clips').glob('*.npz')))==163
    files={str(f.relative_to(A)):sha(f) for prefix in [B,P] for f in prefix.rglob('*') if f.is_file()}
    assert all(files[k]==h for k,h in expectations().items())
    assert all(files[k]==h for k,h in trail['files'].items())
    data=dict(task='SuperMimic-GenCoord-Z01',implementation='official_raw_wm_next_frame',source=read(S/'receipt.json')['filehash'],
       inputs=read(C/'receipt.json')['sha256'],required=expectations(),python=str(PY),port_git=trail['port_git'],bridge_git=trail['bridge_git'],paths=files)
    if F.exists():assert read(F)==data
    else:write(F,data)
    verify()
def verify():
    p=read(F)
    assert all(sha(A/key)==h for key,h in p['paths'].items())
    ref=read(D/'task.json')['converted']
    assert len(ref)==163 and {f.name:sha(f) for f in (D/'clips').glob('*.npz')}==ref
def environment(folder):
    e=env_for(folder)
    e.update(PYTHONPATH=':'.join(map(str,[T,B/'src',P/'src',R/'tools'])),Z01_TASK_ID='SuperMimic-GenCoord-Z01',SUPERMIMIC_Z01_MOTION_DIR=str((BASE/cfg['inputs']['motion_dir']).resolve()),WANDB_DIR=str(folder),WANDB_DISABLED='true')
    return e
if __name__=='__main__':
    stage()
    print('Staging and inputs OK')
    import subprocess as sp
    test=A/'preflight';e=environment(test)
    cmd="""import sys,torch,json,importlib.metadata as m
import next_frame_trial as ff,supermimic,mjlab
print(torch.__version__, torch.cuda.get_device_name(),mjlab.__file__,supermimic.__file__)
print(ff.official.selected_task(),torch.ones(4,device='cuda').sum())
assert ff.official.selected_task()=='SuperMimic-GenCoord-Z01'
print('OK')"""
    print(sp.run([PY,'-Bu','-c',cmd],env=e,cwd=B,check=True).returncode)
