"""Fixed-budget R27 single-GPU training. Each invocation creates a new attempt."""
import time,sys,os,subprocess as sp,hashlib,json,csv,statistics,shlex,fcntl
from pathlib import Path
R=Path(__file__).resolve().parents[1]; BASE=R.parents[1]
os.chdir(BASE)
def read(f):return json.loads(Path(f).read_text())
def write(f,v):
    f=Path(f);tmp=f.with_suffix('.tmp')
    tmp.write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False)+'\n'); tmp.replace(f)
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
cfg=read(R/'config/protocol.json')
def query(key,fields):
    return [[x.strip() for x in line.split(',')] for line in sp.check_output(['nvidia-smi',f'--query-{key}={fields}','--format=csv,noheader,nounits'],text=True).strip().splitlines() if line.strip()]
def env_for(folder):
    e=dict(os.environ)
    for k in ('PM_HOOK','PM_HOOK_AT','TORCH_COMPILE_DISABLE','TORCH_LOGS','PYTHONOPTIMIZE','PYTHONHOME','TORCHINDUCTOR_FORCE_DISABLE_CACHES'):e.pop(k,None)
    e.update(PYTHONDONTWRITEBYTECODE='1',PYTHONPATH=str(R/'src')+':'+str(BASE/'tools')+':'+str(R/'tools'),CUDA_VISIBLE_DEVICES='0',WANDB_MODE='disabled',PYTHONUNBUFFERED='1',
             TORCHINDUCTOR_COMPILE_THREADS='4',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='2',PYTHONHASHSEED='0')
    for k in ('TORCHINDUCTOR_CACHE_DIR','TRITON_CACHE_DIR','WARP_CACHE_PATH','CUDA_CACHE_PATH','XDG_CACHE_HOME','TMPDIR','MPLCONFIGDIR','TORCH_EXTENSIONS_DIR','TORCH_HOME','NUMBA_CACHE_DIR'):
        f=folder/'cache'/k
        f.mkdir(parents=True,exist_ok=True)
        e[k]=str(f)
    return e
def gpu_lock():
    lock=(R/'gpu.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    return lock
def apps(own=-1):
    return [x for x in query('compute-apps','pid,process_name,used_gpu_memory') if int(x[0])!=own and not x[1].endswith('gnome-remote-desktop-daemon')]
def inputs():
    for p,h in read(R/'config/source.json').items():
        if sha(R/p)!=h:raise ValueError('Changed training code '+p)
    assert sha(cfg['base'])==cfg['base_sha256']
    i=cfg['inputs']
    assert sha(i['params'])==i['params_sha256'] and sha(i['response_manifest_for_local_B'])==i['response_manifest_sha256']
def wait_idle():
    recent=[]
    while True:
        other=apps()
        g=query('gpu','name,uuid,driver_version,utilization.gpu,memory.used,memory.total')[0]
        assert g[0]=='NVIDIA GeForce RTX 3090'
        recent.append(int(g[3]))
        if len(recent)>=5 and not other and max(recent[-5:])<35 and int(g[4])<4800:return g
        if other: print("Waiting for GPU",other,flush=True)
        time.sleep(2 if not other else 15)
def train(arm,seed):
    assert arm in cfg['groups'] and seed in cfg['seeds']
    if (arm,seed)!=('Full',23001):
        gate=read(R/'phase1_gate.json')
        assert gate['passed'] and gate['protocol_sha256']==sha(R/'config/protocol.json') and gate['source_manifest']==sha(R/'config/source.json')
    lock=gpu_lock();inputs()
    root=R/'train'/f's{seed}_{arm}'
    if (root/'completed.json').exists():raise FileExistsError(root)
    settings=cfg['train']|cfg['groups'][arm]
    stamp=time.strftime('%Y%m%d_%H%M%S')
    dest=root/('attempt_'+stamp)
    dest.mkdir(parents=True)
    env=env_for(dest)
    i=cfg['inputs']
    cmd=[sys.executable,'-B','-u','-m','partymimic.train','--seed',str(seed),'--motion_dir',i['motion_dir'],
         '--parameter_manifest',i['params'],'--response_manifest',i['response_manifest_for_local_B'],
         '--log_dir',str(dest/'local'),'--comparison_dir',str(dest),'--online_response','--r27_fixed']
    for name,val in settings.items():
        if isinstance(val,bool):cmd.append(('--' if val else '--no-')+name)
        else:cmd.extend(['--'+name,str(val)])
    write(root/'current.json',{'attempt':str(dest)})
    gpu=wait_idle()
    run=dict(seed=seed,method=arm,gpu=gpu,targets=cfg['targets'],num_envs=settings['num_envs'],protocol_sha256=sha(R/'config/protocol.json'),source_manifest=sha(R/'config/source.json'),cmd=cmd,mode='train',commit=cfg['git'])
    write(dest/'trial.json',run)
    print('Starting',str(dest),gpu,flush=True)
    peak=0;contamination=[];samples=[]
    with (dest/'console.log').open('x') as log,(dest/'gpu.csv').open('x') as file:
        w=csv.writer(file)
        w.writerow(['elapsed_s','used_MiB','gpu_pct','power_W','temperature_C','other_compute'])
        start=time.monotonic();env['Z01_TRAIN_START']=str(start)
        proc=sp.Popen(cmd,stdout=log,stderr=sp.STDOUT,env=env,cwd=BASE)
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
    ledger=read(dest/'local/run.json');clock=read(dest/'checkpoints.json')
    assert ledger['status']=='completed' and ledger['policy_updates']==5000 and ledger['wm_updates']==25000 and ledger['env_steps']==12865536
    assert [p['sim_steps'] for p in clock['points']]==cfg['targets']
    assert [p['iteration'] for p in clock['points']]==list(range(0,5001,500))
    assert ledger['motion_sha256']==i['motion_sha256'] and ledger['asset_sha256']==i['asset_tree_sha256']
    write(dest/'complete.json',{p['file']:sha(dest/p['file']) for p in clock['points']})
    result=dict(attempt=str(dest),elapsed_s=clock['points'][-1]['elapsed_s'],timing_clean=not contamination and bool(samples),**status)
    write(root/'completed.json',result)
    print('Complete',result,flush=True)
if __name__=='__main__':train(sys.argv[1],int(sys.argv[2]))
