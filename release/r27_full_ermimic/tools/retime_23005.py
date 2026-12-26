"""Replace only the contaminated timing measurement; never select by model performance."""
from launch import R,cfg,sha,read,write,inputs
from official_train import start
from align_paths import verify
from pathlib import Path
import time,subprocess as sp,sys,csv,fcntl,json,math
base=R/'timing_repeat'
def main():
    inputs(); verify()
    original=R/'train/s23005_SuperMimic/completed.json'
    orig=read(original)
    assert not orig['timing_clean'] and orig['returncode']==0 and orig['other_compute']
    a=Path(orig['attempt'])
    assert read(a/'audit.json')['finite'] and sha(a/'policy_10.pt')==read(a/'complete.json')['policy_10.pt']
    src=read(a/'trial.json')
    assert src['worker']==sha(R/'tools/official_worker_v2.py')
    base.mkdir(exist_ok=True)
    for index in (1,2):
        root=base/f'run{index}'
        c=root/'s23005_SuperMimic/completed.json'
        if not c.exists():start(23005,timing_root=root)
        d=read(c)
        b=Path(d['attempt'])
        assert d['returncode']==0 and read(b/'training_summary.json')==read(a/'training_summary.json')
        t=read(b/'trial.json')
        for k in set(src)-{'cmd','gpu'}:assert t[k]==src[k],k
        assert t['gpu'][:3]==src['gpu'][:3]
        assert read(b/'official_config.json')['runner']==read(a/'official_config.json')['runner']
        with (b/'gpu.csv').open() as f:gpu=list(csv.DictReader(f))
        if not d['timing_clean'] or d['other_compute'] or any(x['other_compute']!='[]' for x in gpu):
            print('Additional compute observed during timing. Retaining run and rejecting time.',flush=True)
            continue
        assert len(gpu)==d['samples']>0
        logs=[json.loads(line) for line in (b/'training.jsonl').read_text().splitlines()]
        assert [x['updates'] for x in logs]==[1]+list(range(10,5001,10))
        assert all(math.isfinite(v) for x in logs for v in x['metrics'].values())
        checks=read(b/'checkpoints.json')['points']
        assert [x['sim_steps'] for x in checks]==cfg['targets'] and checks[-1]['elapsed_s']==d['elapsed_s']
        assert all(sha(b/key)==h for key,h in read(b/'complete.json').items())
        mark=dict(seed=23005,method='SuperMimic',original=str(a.relative_to(R)),original_sha256=sha(original),
            repeat=str(b.relative_to(R)),repeat_sha256=sha(c),original_wall_min=orig['elapsed_s']/60,
            repeat_wall_min=d['elapsed_s']/60,policy_sha256=sha(a/'policy_10.pt'),
            rationale='First clean timing-only run, same seed, GPU, worker, budget and config. All scores from original run.')
        if (base/'accepted.json').exists():assert read(base/'accepted.json')==mark
        else:write(base/'accepted.json',mark)
        print('Timing repeat verified.',time.ctime(),flush=True)
        return
    raise RuntimeError('Both timing observations had concurrent compute; no eligible time.')
if __name__=='__main__':
    with (R/'queue.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
        for script in ['report.py','phase3.py']:
            sp.run([sys.executable,'-Bu',R/'tools'/script],check=True)
