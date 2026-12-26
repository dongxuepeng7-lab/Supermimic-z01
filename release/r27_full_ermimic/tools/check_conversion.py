"""CPU-only reconstruction of the original prepare.py motion conversion, in memory."""
from pathlib import Path
from launch import R,BASE,cfg,sha,read,write
import os,sys,io,hashlib
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
import torch,numpy as np
from partymimic.rotations import quat_to_mat,so3_log
torch.set_num_threads(1)
task=read(next((R/'5080').glob('config_*/bridge/data/z01_official_comparison_v1/task.json')))
source=Path(cfg['inputs']['motion_dir'])
files=read(cfg['inputs']['per_clip_hash_source'])['motions']
def gradient(x,dt):
    g=torch.zeros_like(x)
    g[1:-1]=(x[2:]-x[:-2])/(2*dt)
    g[0]=(x[1]-x[0])/dt;g[-1]=(x[-1]-x[-2])/dt
    return g
def single(name):
    assert sha(source/name)==files[name]
    with np.load(source/name) as raw:
        pos,quat,q=(torch.from_numpy(x.copy()) for x in [raw['body_pos_w'][:,0],raw['body_quat_w'][:,0],raw['joint_pos']])
        assert raw['fps'].item()==50 and q.shape==(len(pos),26)
    rot=quat_to_mat(quat);ang=torch.empty_like(pos)
    ang[1:-1]=so3_log(rot[2:]@rot[:-2].mT)/.04
    ang[0]=so3_log(rot[1]@rot[0].T)/.02
    ang[-1]=so3_log(rot[-1]@rot[-2].T)/.02
    b=io.BytesIO()
    np.savez(b,fps=np.array([50]),joint_names=task['joints'],root_pos_w=pos,root_quat_w=quat,joint_pos=q,root_lin_vel_w=gradient(pos,.02),root_ang_vel_w=ang,joint_vel=gradient(q,.02))
    return b.getvalue()
if __name__=='__main__':
    dest=R/'5080'/'recovered_clips'
    matches=0
    for name,expected in sorted(task['converted'].items()):
        b=single(name)
        got=hashlib.sha256(b).hexdigest()
        if got==expected:
            matches+=1
            dest.mkdir(exist_ok=True)
            if not (dest/name).exists():(dest/name).write_bytes(b)
            assert sha(dest/name)==expected
        elif not matches:
            print('mismatch',name,got,expected);break
    print('matched',matches,'on',torch.__version__,np.__version__)
