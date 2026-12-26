import csv,json,sys,hashlib,os,platform,subprocess,statistics,importlib.metadata as md
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parents[1]
P=R/'phase0'
root=R.parents[1]
os.chdir(root)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def j(p):return json.loads(Path(p).read_text())
def save(p,x):Path(p).write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n')
def run(*cmd):return subprocess.check_output(cmd,text=True).strip()
def inventory(files):return {str(p):sha(p) for p in files}
def hashed(d):return hashlib.sha256(json.dumps(d,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
conf='configs/ral/z01_supermimic_comparison_v1.json'
src=j(conf); inp=src['inputs']; seeds=src['training_seeds']
assert seeds==list(range(23001,23006))
snap=Path('logs/z01_compare/received/5663d34e657a391a/train')
aligned=next(Path('logs/z01_robustness/received').glob('b283*/logs/z01_robustness/source_records'))
prior=[]
for s in seeds:
 for method,base in [('B',snap/f's{s}_B'),('unaligned',snap/f's{s}_official'),('aligned',aligned/f's{s}')]:
    ck=j(base/'checkpoints.json')
    assert ck['points'][-1]['sim_steps']==12865536 and len(ck['points'])==11 and j(base/'trial.json')['seed']==s
    completed=163-j(base/'evaluation_10.json')['n_failed']
    if method!='unaligned':
        assert j(base/'complete.json')['policy_10.pt']==j('configs/ral/ivg_continue/actors.json')[method][str(s)]
    if method=='B':
        assert sha(base/'policy_10.pt')==j(base/'complete.json')['policy_10.pt']
        a=j(base/'local/args.json')
        assert all(v==a[k] for k,v in src['training'].items())
    if method=='aligned':
        summary=j(base/'training_summary.json')
        assert summary['wm_updates']==25000 and summary['policy_updates']==5000
    prior.append(dict(seed=s,method=method,path=str(base),gpu=ck['gpu'],torch=ck['torch'],cuda=ck['cuda'],completed=completed,historical_seconds=ck['points'][-1]['elapsed_s'],clock_reusable=False))
save(P/'historical_inventory.json',prior)
print([(k,[r['completed'] for r in prior if r['method']==k]) for k in ('B','aligned','unaligned')])
assert sha(inp['params'])==inp['params_sha256'] and sha(inp['response_manifest_for_local_B'])==inp['response_manifest_sha256']
r=next(r for r in csv.DictReader(open(inp['params'])) if r['joint_id']=='left_ankle_pitch' and r['param_id']=='damping')
assert float(r['effective_value'] if 'effective_value' in r else list(r.values())[8])==0 and int(r['enabled'])==1
m={f.name:sha(f) for f in sorted(Path(inp['motion_dir']).glob('*.npz'))}
assert len(m)==163 and hashed(m)==inp['motion_sha256']
assets=inventory(sorted(p for base in ('assets/z01','Z01_v1.6_whole_body') for p in Path(base).rglob('*') if p.is_file() and p.suffix.lower()!='.usd'))
assert hashed(assets)==inp['asset_tree_sha256']
resp=Path(inp['response_manifest_for_local_B']); meta=j(resp)
assert meta['params_sha256']==inp['params_sha256'] and meta['output_scales']=={'q_rad':.01,'qd_rad_s':.1}
sets=[]
for split,n in [('fit',400),('cal',116)]:
 f=resp.parent/meta['splits'][split]['file']
 assert sha(f)==meta['splits'][split]['sha256']
 with np.load(f,allow_pickle=False) as z:
    assert z['a_plus'].shape==(n,32,26) and all(np.isfinite(z[k]).all() for k in z if z[k].dtype.kind in 'fiu')
    sets.append(set(z['session_id'].astype(str)))
assert not sets[0]&sets[1]
assert not (sets[0]|sets[1])&set(meta['splits']['test']['session_ids'])
evidence=[]
for idx in range(2):
 file=Path('logs/ral_online_8h/online_night01_3090')/f'backend_full_r{idx}/summary.json'
 obj=j(file); blocks=obj['blocks'];cfg=obj['config']
 assert len(blocks)==516
 save(R/'config/backend_516.json',cfg)
 row={'path':str(file),'sha256':sha(file),'total':len(blocks),'failed':sum(not x['passed'] for x in blocks)}
 for kind in ('response','forward','repeat'):
    row[kind]=sum(any((y['cross_response_rmse']>y['response_limit'] if kind=='response' else y['gpu_repeat_response_rmse']>y['repeat_limit'] if kind=='repeat' else y['forward_scaled_rmse']>cfg['forward_scaled_rmse_max']) for y in x['backend']+x['archived_to_training']) for x in blocks)
 evidence.append(row)
print(evidence)
save(P/'prior_tolerance.json',evidence)
C=src['archived']['C_effective_settings']
training=src['training'].copy()
training.update({k:v for k,v in C.items() if k.startswith('response_')})
assert training['wm_only_iters']==0 and training['iterations']==5000 and training['lr']==.0004 and training['friction_speed']==.01
config=dict(base=conf,base_sha256=sha(conf),git=run('git','rev-parse','HEAD'),inputs=inp,seeds=seeds,targets=src['comparison']['checkpoint_transition_targets'],train=training,groups={'Full':{'experiment_group':'C','response_weight':.05},'B':{'experiment_group':'B','response_weight':0.0}},gate={'sanity_seed':23001,'completed_min':139,'reference':'existing primary threshold 139/163; historical B 143-149','trajectory':'compare update 5000 to random initialization on the same 116 cal blocks; also show all 11 checkpoints and change vs update 500','require_finite':True,'no_outcome_stop_after_passing':True},timing='cold local process launch to synchronous policy + WM checkpoint availability, includes prefill, compile, checkpoint IO; evaluation separate',response='fixed pre-existing CPU MuJoCo 400 fit labels, 116 cal only, no new teacher workload, not identical data supervision',test_accessed=False)
save(R/'config/protocol.json',config)
save(P/'audit.json',dict(commit=config['git'],dirty_tracked=run('git','status','--porcelain','-uno'),params_row=r,original_source=inventory(Path('src/partymimic').rglob('*.py')),tools=inventory([Path('tools')/t for t in ['ral_backend_check.py','ral_structure_metrics.py','z01_compare/benchmark.py','z01_compare/report.py','z01_compare/robustness.py','z01_compare/ivg_continue.py']]),motions=m,assets=assets,env={pkg:md.version(pkg) for pkg in ['mujoco','mujoco-warp','mjlab','torch','warp-lang','numpy','scipy']},gpu=run('nvidia-smi','--query-gpu=name,uuid,driver_version,utilization.gpu,memory.used,memory.total','--format=csv'),python=sys.version))
print('OK R27 inputs',r)
