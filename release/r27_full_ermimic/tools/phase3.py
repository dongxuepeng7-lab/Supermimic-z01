"""Execute only after full 5-seed same-GPU Phase 2. No historical actor is eligible."""
from launch import R,BASE,cfg,read,write,sha,gpu_lock,inputs
from records import collect,methods,complete,seeds
from phase12 import run,report
import sys
from types import SimpleNamespace
from pathlib import Path
def check():
    inputs()
    assert read(R/'phase1_gate.json')['passed']
    metrics,_=collect()
    assert len(metrics)==15 and all(complete([r for r in metrics if r['method']==m]) for m in methods)
    assert len({r['gpu_uuid'] for r in metrics})==1 and all(r['timing_clean'] for r in metrics)
    for path,h in read(R/'config/ivg27_manifest.json').items():assert sha(R/path)==h
    actors={m:{str(r['seed']):r['checkpoint_sha256'] for r in metrics if r['method']==m} for m in methods}
    p=R/'config/ivg27/actors.json'
    if not p.exists():write(p,actors)
    assert read(p)==actors
    return metrics
def worker(mode):
    assert mode in ('payload','continue')
    sys.path.insert(0,str(R/'tools/ivg27'))
    import torch,robustness as core,ivg_continue as push
    assert sha(core.__file__)==push.CORE_SHA and sha(push.PLAN/'events.csv')==push.SCHEDULE_SHA
    torch.set_num_threads(3)
    # Match the common closed-loop scorer for all methods, including the sham.
    torch.backends.cuda.matmul.allow_tf32=True
    print('Closed-loop allow_tf32',torch.backends.cuda.matmul.allow_tf32,flush=True)
    core.N=core.C*4 if mode=='payload' else push.L*push.K
    with torch.no_grad():
        env,init,events=core.init_env(push.PLAN)
        assert len(events)==77
        t=core.body(env,core.TORSO)
        mass=float(init['body_mass'][0,t])
        assert round(mass*0.30,2)==4.16
        print('Torso kg, added kg',mass,mass*0.30,flush=True)
        for s in seeds:
            for m in methods:
                args=SimpleNamespace(method=m,root=R/'train',out=R/'disturbance',schedule=push.PLAN,redo=False,eager=False,
                    adapter=R/'tools/ivg27/aligned_adapter.py' if m=='SuperMimic' else None)
                if mode=='payload':core.run(env,init,events,args,s,mode)
                else:push.evaluate(env,events,args,s)
if __name__=='__main__':
    if not __debug__:raise ValueError('Run with validation enabled')
    if len(sys.argv)==1:
        with gpu_lock():
            rows=check(); d=R/'disturbance';d.mkdir(exist_ok=True)
            for mode in ('payload','continue'):run(d/f'{mode}.log',[__file__,mode])
            from perturb_stats import tabulate
            output=tabulate(rows)
            write(d/'validated.json',dict(actors=sha(R/'config/ivg27/actors.json'),rows=len(output),seeds=seeds))
            report()
    else:
        check();worker(sys.argv[1])
