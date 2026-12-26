"""R27 aligned SuperMimic, same GPU, cache, monitoring cadence, and transition targets."""
from launch import R,BASE,read,write,inputs,sha,cfg,apps,query,gpu_lock,wait_idle
from align_paths import environment,verify,PY,C,B,F,S,A
import sys,time,os,csv,json,statistics,subprocess as sp
from pathlib import Path

def start(seed, *, timing_root=None):
    assert seed in cfg['seeds'] and read(R/'phase1_gate.json')['passed']
    assert read(R/'local_endpoints.json')['seeds']==cfg['seeds']
    lock=gpu_lock()
    inputs();verify()
    arm='SuperMimic';root=(R/'train' if timing_root is None else timing_root)/f's{seed}_{arm}'
    if (root/'completed.json').exists():raise FileExistsError(root)
    dest=root/time.strftime('attempt_%Y%m%d_%H%M%S')
    dest.mkdir(parents=True)
    env=environment(dest)
    ref=C/'reference/raw_wm_next_frame_5seeds'/f's{seed}'
    trial=read(ref/'trial.json')
    assert trial['method']=='official_raw_wm_next_frame' and trial['mode']=='train' and trial['seed']==seed and trial['targets']==cfg['targets']
    worker=R/'tools/official_worker_v2.py'
    cmd=[str(PY),'-Bu',str(worker),str(dest)]
    write(root/'current.json',dict(attempt=str(dest)))
    print('Waiting for identical idle GPU criterion',dest,time.ctime(),flush=True)
    gpu=wait_idle()
    assert gpu[:3]==read(Path(read(R/'train/s23001_Full/completed.json')['attempt'])/'trial.json')['gpu'][:3]
    run=trial|dict(method=arm,implementation=trial['method'],aligned_sources_verified=True,
        reference_sha256=sha(ref/'trial.json'),protocol_sha256=sha(R/'config/protocol.json'),
        aligned_manifest=sha(F),source_manifest=sha(R/'config/source.json'),worker=sha(worker),
        gpu=gpu,cmd=cmd,commit=cfg['git'],port_commit=read(F)['port_git'],bridge_commit=read(F)['bridge_git'])
    write(dest/'trial.json',run)
    print('Starting',str(dest),gpu,time.ctime(),flush=True)
    peak=0;contamination=[];samples=[]
    with (dest/'console.log').open('x') as log,(dest/'gpu.csv').open('x') as file:
        w=csv.writer(file)
        w.writerow(['elapsed_s','used_MiB','gpu_pct','power_W','temperature_C','other_compute'])
        start=time.monotonic();env['Z01_TRAIN_START']=str(start)
        proc=sp.Popen(cmd,stdout=log,stderr=sp.STDOUT,env=env,cwd=B)
        write(dest/'pid.json',{'pid':proc.pid,'start':time.time()})
        while proc.poll() is None:
            try:
                gm=query('gpu','memory.used,utilization.gpu,power.draw,temperature.gpu')[0]; extras=apps(proc.pid)
                if extras:contamination.append([time.monotonic()-start,extras])
                peak=max(peak,int(gm[0]));samples.append(int(gm[1]))
                w.writerow([round(time.monotonic()-start,2),*gm,json.dumps(extras)]);file.flush()
            except Exception as exc:print('GPU sample failure:',exc,flush=True)
            try:proc.wait(timeout=4)
            except sp.TimeoutExpired:pass
        end=time.monotonic()
    status=dict(returncode=proc.returncode,through_process_exit_s=end-start,other_compute=contamination,peak_device_used_MiB=peak,samples=len(samples),gpu_mean_pct=statistics.mean(samples) if samples else None)
    write(dest/'process.json',status)
    if proc.returncode!=0:raise RuntimeError((dest/'console.log').read_text()[-2400:])
    audit=[json.loads(line) for line in (dest/'probe_audit.jsonl').read_text().splitlines()]
    assert [x['checkpoint'] for x in audit]==[f'policy_{j:02d}' for j in range(11)]
    assert all(x['exact_replay']==0 for x in audit)
    l=read(dest/'training_summary.json');clock=read(dest/'checkpoints.json')
    assert l==read(ref/'training_summary.json')
    assert [p['sim_steps'] for p in clock['points']]==cfg['targets'] and l['wm_updates']==25000 and l['policy_updates']==5000
    assert clock['gpu']==gpu[0] and clock['torch']=='2.15.0+cu132'
    config=read(dest/'official_config.json');prior=read(ref/'official_config.json')
    assert config['runner']==prior['runner'] and config['task']==prior['task']
    keys=[p['file'] for p in clock['points']]+[f'wm_{n:02d}.pt' for n in range(11)]
    write(dest/'complete.json',{key:sha(dest/key) for key in keys})
    (dest/'local').mkdir(exist_ok=True)
    write(dest/'local/run.json',dict(**l,env_steps=l['sim_steps'],training_seed=seed,status='completed'))
    result=dict(attempt=str(dest),elapsed_s=clock['points'][-1]['elapsed_s'],timing_clean=not contamination and bool(samples),**status)
    write(root/'completed.json',result)
    print('Complete',result,flush=True)
if __name__=='__main__':start(int(sys.argv[1]))
