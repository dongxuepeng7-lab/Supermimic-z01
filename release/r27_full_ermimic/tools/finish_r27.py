"""Publish endpoints first, then measure the intermediate closed-loop checkpoints."""
from launch import R,BASE,cfg,read,write,sha,gpu_lock,inputs,apps
from phase12 import report,score as er_score
from official_queue import worker_status,score as aligned_score
from align_paths import verify
from phase3 import check
import sys,subprocess as sp,time,csv,fcntl,math
from pathlib import Path
def table(name):
    with (R/name).open() as f:return list(csv.DictReader(f))
def validate(curves):
    assert read(R/'disturbance/validated.json')['rows']==90
    assert read(R/'phase2_completed.json')['seeds']==cfg['seeds']
    assert len(table('metrics_per_seed.csv'))==15
    assert len(table('disturbance_results.csv'))==90
    assert len(table('checkpoint_metrics.csv'))==165
    assert all(x['timing_clean']=='True' and x['finite']=='True' for x in table('metrics_per_seed.csv'))
    assert len({x['gpu_uuid'] for x in table('metrics_per_seed.csv')})==1
    assert len([x for x in table('paired_statistics.csv') if x['condition']=='primary'])==14
    figures=['Fig4_endpoints','calibration_convergence','Fig5_disturbance']
    if curves:
        assert all(x['completed'] and math.isfinite(float(x['norm_return'])) for x in table('checkpoint_metrics.csv'))
        figures.append('Fig4_convergence')
    for fig in figures:
        for ext in ('svg','png'):assert (R/'figures'/f'{fig}.{ext}').stat().st_size>1500
    assert '五对完整结果' in (R/'summary_r27.md').read_text()
def pack(name):
    p=R/(name+'.json')
    if p.exists():
        data=read(p)
        assert sha(R/data['file'])==data['sha256']
        return
    tag=name+'_'+time.strftime('%Y%m%d_%H%M%S')
    sp.run([sys.executable,'-B',R/'tools/snapshot.py',tag],cwd=BASE,check=True)
    path=R/(tag+'.tar.gz')
    write(p,dict(file=path.name,sha256=sha(path),timestamp=time.time()))
def main():
    if not (R/'disturbance/validated.json').exists():
        raise RuntimeError('Incomplete aligned queue. Inspect official-first.log and official-queue.log before resuming.')
    with gpu_lock():
        runs=check();verify()
        report();validate(False);pack('R27_endpoints')
        endpoints={(r['seed'],r['method']):sha(R/r['attempt']/'evaluation_10.json') for r in runs}
        for r in runs:
            a=R/r['attempt']
            while apps():time.sleep(15)
            print(time.ctime(),r['method'],r['seed'],'score intermediate checkpoints',flush=True)
            fn=aligned_score if r['method']=='SuperMimic' else er_score
            fn(a,list(range(10)))
            assert sha(a/'evaluation_10.json')==endpoints[r['seed'],r['method']]
            eps=read(a/'evaluation_10.json')['episodes']
            for j in range(10):
                ep=read(a/f'evaluation_{j:02d}.json')['episodes']
                assert [(x['motion_id'],x['planned_s'],x['eval_seed']) for x in ep]==[(x['motion_id'],x['planned_s'],x['eval_seed']) for x in eps]
                assert not any(x['nonfinite_steps'] for x in ep)
            report()
        validate(True);pack('R27_complete')
        print(time.ctime(),'Finished all R27 evaluations and verified both archives',flush=True)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Validation required')
    while worker_status('r27-aligned-queue') or worker_status('r27-aligned-first'):time.sleep(15)
    with (R/'queue.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        main()
