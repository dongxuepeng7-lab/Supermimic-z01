from align_paths import *
import time,subprocess
from launch import gpu_lock,apps
verify()
old=R/'train/s23001_SuperMimic/attempt_20261222_233251'
d=A/'preflight'/time.strftime('export1024_%Y%m%d_%H%M%S')
with gpu_lock():
    assert not apps()
    d.mkdir()
    shutil.copytree(old/'cache',d/'cache',symlinks=True)
    env=environment(d)
    t=read(old/'trial.json')
    t.update(mode='export_check_only',cmd=[str(PY),'-Bu',str(R/'tools/official_worker_v2.py'),str(d)])
    t['worker']=sha(t['cmd'][2])
    write(d/'trial.json',t)
    env['Z01_TRAIN_START']=str(time.monotonic())
    print(d,flush=True)
    with (d/'console.log').open('x') as f:
        p=subprocess.run(t['cmd'],cwd=B,env=env,stdout=f,stderr=subprocess.STDOUT)
    print((d/'console.log').read_text()[-980:])
    p.check_returncode()
    assert (d/'probe_audit.jsonl').exists() and 'Export check passed.' in (d/'console.log').read_text()
