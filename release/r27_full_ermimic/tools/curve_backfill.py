"""Score one untimed R27 checkpoint at a time only while the first clock is blocked by desktop load."""
import csv,os,subprocess as sp,sys,time,signal,fcntl,math
from pathlib import Path
from launch import R,cfg,read,write,sha,inputs,query,apps
from phase12 import run,report,dest,checked
mark=R/'backfill_hold.json'
def first():
    pid=int(sp.check_output(['systemctl','--user','show','r27-aligned-first','-p','MainPID','--value']))
    if pid<2:return None
    p=Path('/proc')/str(pid)
    if not (p/'cmdline').exists() or os.fsencode(R/'tools/official_train.py') not in (p/'cmdline').read_bytes().split(b'\0'):return None
    current=Path(read(dest('SuperMimic',23001)/'current.json')['attempt'])
    if (current/'trial.json').exists():return None
    return pid
def release():
    if not mark.exists():return
    pid=read(mark)['pid']
    p=Path('/proc')/str(pid)
    if pid>1 and (p/'cmdline').exists() and os.fsencode(R/'tools/official_train.py') in (p/'cmdline').read_bytes().split(b'\0'):
        os.kill(pid,signal.SIGCONT)
    mark.unlink(missing_ok=True)
def blocked():
    if first() is None or apps():return False
    util,mem=map(int,query('gpu','utilization.gpu,memory.used')[0])
    return util>=35 and mem<4800
def fill(a,j):
    name=f'policy_{j:02d}.pt'
    assert read(a/'checkpoints.json')['points'][j]['file']==name
    assert sha(a/name)==read(a/'complete.json')[name]
    out=a/f'evaluation_{j:02d}.json'
    if out.exists():return
    plan=a/f'intermediate_{j:02d}.json'
    write(plan,[dict(ckpt=str(a/name),out=str(out))])
    i=cfg['inputs']
    run(a/'curve_scoring.log',['-m','partymimic.evaluate','--comparison_list',plan,'--run_dir',a/'local','--plant','identified','--motion_dir',i['motion_dir'],'--parameter_manifest',i['params'],'--seed',0])
    result=read(out)
    eps=result['episodes'];final=read(a/'evaluation_10.json')['episodes']
    assert len(eps)==163 and all(x['nonfinite_steps']==0 for x in eps) and math.isfinite(result['norm_return'])
    assert sum(x['complete'] for x in eps)==163-result['n_failed']
    assert [(x['motion_id'],x['planned_s'],x['eval_seed']) for x in eps]==[(x['motion_id'],x['planned_s'],x['eval_seed']) for x in final]
    print(time.ctime(),a.parent.name,j,163-result['n_failed'],'/163',flush=True)
def main():
    inputs()
    for j in range(10):
        for s in cfg['seeds']:
            for m in ('Full','B'):
                a=checked(dest(m,s))
                if (a/f'evaluation_{j:02d}.json').exists():continue
                if first() is None:return
                time.sleep(16)
                if first() is None:return
                samples=[]
                for _ in range(6):
                    if first() is None or apps():return
                    samples.append(blocked())
                    time.sleep(2)
                if sum(samples)<4 or not blocked():return
                pid=first()
                if not pid:return
                write(mark,dict(pid=pid))
                try:
                    os.kill(pid,signal.SIGSTOP)
                    time.sleep(.15)
                    if first()!=pid or apps():return
                    assert Path(f'/proc/{pid}/stat').read_text().split(') ')[1][0]=='T'
                    fill(a,j)
                finally:release()
                report()
if __name__=='__main__':
    if '--recover' in sys.argv:release()
    else:main()
