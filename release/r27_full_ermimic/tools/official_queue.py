"""Serial continuation after the first aligned training worker, with no outcome-based stopping."""
import sys,time,math,subprocess as sp,json,fcntl,os
from pathlib import Path
from launch import R,BASE,read,write,inputs,sha,cfg,env_for,gpu_lock
from align_paths import verify,environment,F,PY,B
from phase12 import dest,run,report
from official_train import start
def worker_status(unit):
    return sp.run(['systemctl','--user','is-active','--quiet',unit]).returncode==0
def checked(seed):
    p=dest('SuperMimic',seed);data=read(p/'completed.json');a=Path(data['attempt'])
    assert a.parent==p
    assert read(a/'trial.json')['aligned_manifest']==sha(F)
    assert read(a/'trial.json')['gpu'][:3]==read(Path(read(dest('Full',23001)/'completed.json')['attempt'])/'trial.json')['gpu'][:3]
    assert len(read(a/'complete.json'))==22
    assert data['returncode']==0
    return a
def score(a,indices):
    points=read(a/'checkpoints.json')['points'];hashes=read(a/'complete.json');todo=[]
    for n in indices:
        f=a/points[n]['file'];out=a/f'evaluation_{n:02d}.json'
        assert hashes[f.name]==sha(f)
        if not out.exists():todo.append(dict(ckpt=str(f),out=str(out)))
    if todo:
        p=a/('score_list.json' if len(indices)==1 else 'curve_list.json')
        write(p,todo)
        run(a/'score.log',[R/'tools/official_score.py','--comparison_list',p,'--run_dir',a/'local','--plant','identified','--motion_dir',cfg['inputs']['motion_dir'],'--parameter_manifest',cfg['inputs']['params'],'--seed',0])
    for n in indices:
        z=read(a/f'evaluation_{n:02d}.json');eps=z['episodes']
        assert math.isfinite(z['norm_return']) and len(eps)==len({x['motion_id'] for x in eps})==163
        assert sum(x['complete'] for x in eps)==163-z['n_failed']
        assert not any(x['nonfinite_steps'] for x in eps)
def evaluate(a):
    with gpu_lock():
        inputs();verify()
        if not (a/'calibration.json').exists():
            print(time.ctime(),'Evaluating WM',a.name,flush=True)
            with (a/'calibrate.log').open('a') as f:
                sp.run([PY,'-Bu',R/'tools/official_metrics.py',a],env=environment(R/'evaluation/official'),cwd=B,stdout=f,stderr=sp.STDOUT,check=True)
        z=read(a/'calibration.json')
        assert len(z)==11 and len(read(a/'export_validation.json'))==11
        logs=[json.loads(x) for x in (a/'training.jsonl').read_text().splitlines() if x]
        assert [x['updates'] for x in logs]==[1]+list(range(10,5001,10))
        assert all(x['wm_updates']==5*x['updates'] for x in logs)
        bad=sum(not math.isfinite(v) for x in logs for v in x['metrics'].values())
        score(a,[10])
        write(a/'audit.json',dict(**read(a/'peak.json'),logged_updates=len(logs),bad_logged_values=bad,finite=bad==0 and all(x['finite'] and x['weights_finite'] for x in z)))
        print(time.ctime(),a.parent.name,163-read(a/'evaluation_10.json')['n_failed'],'/163',flush=True)
def main():
    for seed in cfg['seeds']:
        root=dest('SuperMimic',seed)
        if seed==23001:
            while worker_status('r27-aligned-first'):time.sleep(6)
            if not (root/'completed.json').exists():raise RuntimeError('Check official-first.log; first worker incomplete')
        if not (root/'completed.json').exists():start(seed)
        a=checked(seed)
        if not (a/'audit.json').exists():evaluate(a)
        report()
    write(R/'phase2_completed.json',dict(methods=['Full','SuperMimic','B'],seeds=cfg['seeds']))
    print(time.ctime(),'Phase 2 complete. Beginning Phase 3.',flush=True)
    sp.run([sys.executable,'-Bu',R/'tools/phase3.py'],cwd=BASE,check=True)
    print(time.ctime(),'Phase 3 complete.',flush=True)
if __name__=='__main__':
    with (R/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
