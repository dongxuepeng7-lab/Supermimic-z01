"""Untimed transfer integration check, no statistical outputs and no trained weights reused."""
from launch import R,BASE,read,write,cfg,sha
from align_paths import environment,verify,PY,T,B,C,A
import subprocess as sp,time,os,signal
from pathlib import Path
pending=Path(read(R/'train/s23001_SuperMimic/current.json')['attempt'])
if (pending/'trial.json').exists():raise SystemExit('Formal job already started. Skip.')
verify()
pid=int(sp.check_output(['systemctl','--user','show','r27-aligned-first.service','-p','MainPID','--value']))
assert pid>1 and b'official_train.py' in Path(f'/proc/{pid}/cmdline').read_bytes()
d=A/'preflight'/time.strftime('untimed_%H%M%S');d.mkdir()
env=environment(d);env['TORCH_COMPILE_DISABLE']='1'
w=read(C/'reference/raw_wm_next_frame_5seeds/s23001/trial.json')
w.update(implementation=w['method'],method='port_integration_only',aligned_sources_verified=True,mode='check',seed=912,targets=[0,16*10],num_envs=16)
w['diagnostic'].update(policy_updates=1,warmup_steps=8,wm_num_batches=1,wm_batch_size=16,policy_batch_size=16)
write(d/'trial.json',w)
os.kill(pid,signal.SIGSTOP)
try:
    if (pending/'trial.json').exists():raise SystemExit('Job started; no test.')
    print('Untimed',d)
    env['Z01_TRAIN_START']=str(time.monotonic())
    with (d/'console.log').open('x') as f:
        sp.run([PY,'-Bu',R/'tools/official_worker.py',d],cwd=B,env=env,stdout=f,stderr=sp.STDOUT,check=True,timeout=420)
    print(read(d/'training_summary.json'))
finally:
    os.kill(pid,signal.SIGCONT)
