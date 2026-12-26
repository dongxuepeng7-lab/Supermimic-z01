"""R27 post-training audit and gated local queue. Run only from repository root."""
import sys,csv,math,subprocess as sp,time,statistics,traceback,fcntl
from pathlib import Path
from launch import R,BASE,cfg,sha,write,read,env_for,gpu_lock,inputs,train
I=cfg['inputs']
def dest(arm,seed):
    return R/'train'/f's{seed}_{arm}'
def checked(path):
    d=read(path/'completed.json'); a=Path(d['attempt'])
    assert a.parent==path
    record=read(a/'trial.json')
    assert record['protocol_sha256']==sha(R/'config/protocol.json') and record['source_manifest']==sha(R/'config/source.json')
    assert record['gpu'][:2]==read(Path(read(dest('Full',23001)/'completed.json')['attempt'])/'trial.json')['gpu'][:2]
    assert len(read(a/'complete.json'))==11 and read(a/'process.json')['returncode']==0
    return a
def run(log,argv):
    env=env_for(R/'evaluation')
    print(time.ctime(),str(log.relative_to(R)),flush=True)
    with log.open('a') as f:
        proc=sp.run([sys.executable,'-Bu',*map(str,argv)],env=env,cwd=BASE,stdout=f,stderr=sp.STDOUT)
    if proc.returncode:raise RuntimeError(f'{proc.returncode} {log}: '+log.read_text()[-1500:])
def score(a,indices):
    points=read(a/'checkpoints.json')['points']
    todo=[]
    for j in indices:
        ck=a/points[j]['file'];out=a/f'evaluation_{j:02d}.json'
        assert sha(ck)==read(a/'complete.json')[ck.name]
        if not out.exists():todo.append(dict(ckpt=str(ck),out=str(out)))
    if todo:
        p=a/('score_list.json' if len(indices)==1 else 'curve_list.json')
        write(p,todo)
        run(a/'score.log',['-m','partymimic.evaluate','--comparison_list',p,'--run_dir',a/'local','--plant','identified','--motion_dir',I['motion_dir'],'--parameter_manifest',I['params'],'--seed',0])
    for j in indices:
        o=read(a/f'evaluation_{j:02d}.json');eps=o['episodes']
        assert len(eps)==len(set(v['motion_id'] for v in eps))==163 and sum(v['complete'] for v in eps)==163-o['n_failed']
        assert math.isfinite(o['norm_return'])
def numeric(a):
    m=read(a/'local/numeric_audit.json')
    assert m['wm_updates']==25000
    def rows(name):
        with (a/'local'/name).open() as f:return list(csv.DictReader(f))
    rs=rows('fixed_response_metrics.csv');ts=rows('train_metrics.csv');ls=rows('train_log.csv')
    assert len(rs)==5000 and len(ts)==5001 and len(ls)==200,(len(rs),len(ts),len(ls))
    full=read(a/'trial.json')['method']=='Full'
    for j,v in enumerate(rs,1):
        assert int(v['wm_update'])==5*j and int(v['iteration'])==j
        assert math.isclose(float(v['scheduled_weight']),.05*min(1,j/250) if full else 0.)
    bad=[]
    for name,table in [('response',rs),('ledger',ts),('log',ls)]:
        for row in table:
            for key,value in row.items():
                if value and not math.isfinite(float(value)):
                    bad.append([name,row.get('iteration'),key,value])
    m['invalid_log_entries']=bad
    m['finite']=not bad and not any(m[k] for k in ['nonfinite_policy_updates','bad_wm_steps','bad_actor_steps'])
    weights=[float(x['effective_weight']) for x in rs[249:]]
    if all(map(math.isfinite,weights)):
        m.update(median_effective=statistics.median(weights),clipped_fraction=sum(x<.049999 for x in weights)/len(weights) if full else 0.,positive_steps=sum(float(x['effective_weight'])>0 for x in rs))
    write(a/'audit.json',m)
    return m
def eval_one(a):
    with gpu_lock():
        inputs()
        if not (a/'calibration.json').exists() or len(read(a/'calibration.json'))<11:
            run(a/'calibrate.log',[R/'tools/calibrate.py',a])
        score(a,[10])
        numeric(a)
def tolerance():
    base=R/'tolerance'
    base.mkdir(exist_ok=True)
    with gpu_lock():
        for k in [0,1]:
            out=base/f'backend_full_r{k}'
            if not (out/'summary.json').exists() or read(out/'summary.json')['status']!='completed':
                run(base/f'process{k}.log',['tools/ral_online_night_worker.py','--out',out,'--motions',I['motion_dir'],'--params',I['params'],'--responses',I['response_manifest_for_local_B']])
        run(base/'screen.log',[R/'tools/screen.py',base])
def gate(a):
    assess=read(a/'evaluation_10.json');cal=read(a/'calibration.json');n=read(a/'audit.json')
    ref=cfg['gate'];assert len(cal)==11 and cal[-1]['iteration']==5000
    good=dict(train_finite=n['finite'],cal_finite=all(x['finite'] and x['weights_finite'] for x in cal),
              eval_finite=not any(x['nonfinite_steps'] for x in assess['episodes']),
              completion=163-assess['n_failed']>=ref['completed_min'],response_enabled=n.get('positive_steps',0)>0,
              exclusive_gpu=read(a.parent/'completed.json')['timing_clean'])
    for k in ['E_R4','rmse32_rad']:good[k+'_decreased']=good['cal_finite'] and cal[-1][k]<cal[0][k]
    record=dict(passed=all(good.values()),checks=good,protocol_sha256=sha(R/'config/protocol.json'),source_manifest=sha(R/'config/source.json'),
                seed=23001,completed=163-assess['n_failed'],trial=str(a),criteria=ref,
                numeric=n,initial=cal[0],at_500=cal[1],final=cal[-1],tolerance=read(R/'tolerance/summary.json'))
    print('Phase 1 gate',record['passed'],good,flush=True)
    write(R/'phase1_gate.json',record)
    return record['passed']
def report():
    p=R/'tools/report.py'
    if p.exists():run(R/'report.log',[p])
def local():
    p=dest('Full',23001)
    while not (p/'completed.json').exists():
        if sp.call(['systemctl','--user','is-active','--quiet','r27-full-sanity'])!=0 and not (p/'completed.json').exists():
            raise RuntimeError('See phase1_train.log. No batch authorized.')
        time.sleep(6)
    a=checked(p)
    if not (R/'phase1_gate.json').exists():
        eval_one(a);report()
        tolerance()
        gate(a)
        report()
    if not read(R/'phase1_gate.json')['passed']:
        print('STOP. Review Phase 1. No batch started.');return
    for j,seed in enumerate(cfg['seeds']):
        for arm in (['Full','B'] if j%2==0 else ['B','Full']):
            if (arm,seed)==('Full',23001):continue
            p=dest(arm,seed)
            if not (p/'completed.json').exists():train(arm,seed)
            a=checked(p)
            if not (a/'audit.json').exists():eval_one(a)
            report()
        pair=[read(checked(dest(t,seed))/'local/run.json')['initial_module_sha256'] for t in ('Full','B')]
        assert pair[0]==pair[1], 'Paired initialization mismatch'
    write(R/'local_endpoints.json',dict(seeds=cfg['seeds'],arms=['Full','B'],aligned_baseline_pending=True))
    report()
    print('Local Phase 2 endpoints complete. Phase 3 requires aligned baseline.')
if __name__=='__main__':
    with (R/'queue.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if sys.argv[1:] == ['curves']:
            for s in cfg['seeds']:
                for arm in ('Full','B'):
                    with gpu_lock():score(checked(dest(arm,s)),list(range(10)))
                    report()
        else:local()
