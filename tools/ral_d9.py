"""Nine-hour multi-seed D cross-fitting campaign with explicit calibrated/fallback outcomes."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time

import ral_cd as base
import ral_cd_nine_hour as nine
from ral_cd_full_night import paired_summary, validate_evaluation
from ral_eight_hour import ROOT, atomic_json, digest, read

CONFIG = ROOT/'configs/ral/d_nine_hour_v1.json'
BASE_CONTRACT = base.contract
ADDITIONS = ('tools/ral_d9.py','tools/ral_d9_worker.py','tools/ral_d9_math.py',
             'configs/ral/d_nine_hour_v1.json','scripts/ral_3090_d9.sh','scripts/ral_5080_d9.sh')


def frozen_contract(params,motions):
    plan=read(CONFIG)
    return dict(BASE_CONTRACT(params,motions),d9_files={n:digest(ROOT/n) for n in ADDITIONS},
                d9_inputs=base.tree_hashes(ROOT/plan['inputs']),
                reused_dv2_files={n:digest(ROOT/n) for n in ('tools/ral_dv2_worker.py','tools/ral_dv2_math.py')})


def check_inputs(a,p):
    if p['hours']!=9 or p['horizons']!=[4,8,16,32] or p['training']['iterations']!=150:
        raise ValueError('Prespecified campaign changed')
    if p['formal_results'] or p['response_test_accessed']:
        raise ValueError('Development protocol only')
    manifest=read(a.inbox/'manifest.json')
    if digest(a.inbox/'manifest.json')!=p['input_manifest_sha256']:
        raise ValueError('Input manifest changed')
    for n,h in manifest['files'].items():
        if digest(a.inbox/n)!=h:raise ValueError('Source input changed: '+n)
    current=frozen_contract(a.params,a.motions);source=manifest['source_contract']
    for k in ('code_sha256','asset_sha256','params_sha256','motions','files','versions'):
        if current[k]!=source[k]:raise ValueError('Source contract changed: '+k)
    for n,h in p['required_existing_files_sha256'].items():
        if digest(ROOT/n)!=h:raise ValueError('Original dependency changed: '+n)
    for n in ('tools/ral_dv2_worker.py','tools/ral_dv2_math.py'):
        if digest(ROOT/n)!=source['dv2_files'][n]:raise ValueError('Frozen Context changed')
    import torch
    if not torch.cuda.is_available() or a.machine not in torch.cuda.get_device_name():
        raise ValueError('GPU does not match machine role')


class Queue(nine.Queue):
    def worker(self,kind,seed,out,**kw):
        cmd=[sys.executable,'-u',ROOT/'tools/ral_d9_worker.py',kind,'--inputs',self.a.inbox,
             '--params',self.a.params,'--motions',self.a.motions,'--config',CONFIG,
             '--machine',self.a.machine,'--seed',seed,'--out',out]
        for k,v in kw.items():cmd+=['--'+k.replace('_','-'),v]
        return cmd,out


def matrix(p,machine):
    return [(s,v,sc) for s in p['machines'][machine]['seeds']
            for v in ['C_parent_live']+p['variants'] for sc in p['evaluation']['scenarios']]


def report(p,machine,state):
    cells={};aliased=[];measured=0
    for e in state['evaluations'].values():
        if e.get('repeatability_only'):continue
        cells.setdefault(str(e['seed']),{}).setdefault(e['variant'],{})[e['scenario']]=e['completion_percent']
        if e.get('alias_of'):aliased.append(dict(seed=e['seed'],variant=e['variant'],scenario=e['scenario'],alias_of=e['alias_of']))
        else:measured+=1
    missing=[dict(seed=s,variant=v,scenario=sc) for s,v,sc in matrix(p,machine) if sc not in cells.get(str(s),{}).get(v,{})]
    active=[int(s) for s,x in state.get('selector_reports',{}).items() if x['status']=='ready']
    # Fallback identities are auditable cells, not adaptive-D evidence or extra seeds.
    controls=[v for v in ['C_parent_live']+p['variants'] if v!='D_cf']
    contrasts={v:paired_summary(cells,'D_cf',v,p['evaluation']['primary_scenarios'],active) for v in controls}
    full_active=len(active)==len(p['machines'][machine]['seeds'])
    complete_effects=all(x['n']==len(active) for x in contrasts.values()) and bool(active)
    positive=full_active and complete_effects and all(x['mean_pp']>0 for x in contrasts.values())
    repeats=[]
    for e in state['evaluations'].values():
        if e.get('repeatability_only'):
            original=cells.get(str(e['seed']),{}).get(e['variant'],{}).get(e['scenario'])
            repeats.append(dict(seed=e['seed'],scenario=e['scenario'],original_percent=original,
                                repeated_percent=e['completion_percent'],difference_pp=None if original is None else e['completion_percent']-original))
    expected_repeats=len(p['machines'][machine]['seeds'])*len(p['evaluation']['repeat_parent_scenarios'])
    return dict(status=state['status'],machine=machine,completion_percent=cells,
                matrix=dict(expected=len(matrix(p,machine)),measured=measured,aliased=len(aliased),
                            resolved=measured+len(aliased),missing=missing,aliases=aliased),
                selector_reports=state.get('selector_reports',{}),adaptive_seed_ids=active,
                adaptive_only_paired_effects=contrasts,all_planned_seeds_adaptive=full_active,
                all_adaptive_primary_contrasts_positive=bool(positive),superiority_proven=False,
                parent_repeatability=dict(expected=expected_repeats,completed=len(repeats),results=repeats),
                blocked=state.get('blocked',{}),failures=state.get('failures',{}),
                pairing_verified=state.get('pairing_verified',{}),formal_results=False,response_test_accessed=False,
                interpretation='Compare GPUs separately. Fallback aliases are the same fixed checkpoint, not additional training/evaluation or adaptive evidence. Cal gating is empirical, not a certified return bound. Selected-subset effects must not be presented as all-seed superiority. Parent reruns measure numerical repeatability, not independent training seeds.')


def summarize(q):
    r=report(q.plan,q.a.machine,q.state)
    r.update(active_seconds=q.used(),budget_hours=q.plan['hours'])
    atomic_json(q.a.out/'summary.json',r)
    return r


def verify_pairing(q,seed,variants):
    import numpy as np
    runs={v:q.a.out/q.state['models'][str(seed)][v] for v in variants}
    records=[read(p/'run.json') for p in runs.values()]
    for k in ('init_sha256','start_schedule_sha256','input_manifest_sha256','selector_sha256','labels_sha256',
              'anchor_ids_sha256','anchor_rows','completed_updates','computed_steps','training'):
        if any(r[k]!=records[0][k] for r in records[1:]):raise ValueError('Pairing changed: '+k)
    if 'D_cf' in runs and 'C_perm_cf' in runs:
        with np.load(runs['D_cf'].parent/'schedule.npz') as d,np.load(runs['C_perm_cf'].parent/'schedule.npz') as c:
            if not np.array_equal(np.sort(d['horizons'],axis=1),np.sort(c['horizons'],axis=1)):
                raise ValueError('Permutation changed per-update horizon counts')
    q.state['pairing_verified'][str(seed)]={'variants':variants,'verified':True};q.save()


def train_seed(q,seed):
    ss=str(seed)
    parent=q.job(f's{seed}_parent',lambda f:q.worker('live',seed,f/'run'))
    models=q.state['models'].setdefault(ss,{})
    models['C_parent_live']=str(parent.relative_to(q.a.out));q.save()
    labels=q.job(f's{seed}_labels',lambda f:q.worker('labels',seed,f/'labels'))
    selector=q.job(f's{seed}_selector',lambda f:q.worker('selector',seed,f/'selector',labels=labels))
    sr=read(selector/'selector.json');q.state['selector_reports'][ss]=sr;q.save();summarize(q)
    if sr['status']=='blocked_insufficient_fit':
        q.state['blocked'][ss]=sr['reasons'];q.save();return
    variants=q.plan['variants'] if sr['status']=='ready' else [v for v in q.plan['variants'] if v.startswith('C_fixed')]
    completed=[]
    for v in variants:
        def check(path):
            r=read(path/'run.json');snap=read(path/'u150/run.json')
            if r['status']!='completed' or r['smoke_only'] or r['completed_updates']!=150:
                raise ValueError('Incomplete training')
            if snap['checkpoint_sha256']!=digest(path/'u150/last.pt') or snap['completed_updates']!=150:
                raise ValueError('Checkpoint integrity failure')
        try:
            path=q.job(f's{seed}_train_{v}',lambda f,v=v:q.worker('train',seed,f/'run',labels=labels,selector=selector,variant=v),check=check)
        except RuntimeError as e:
            entry=q.state['jobs'][q.state['current']]
            tail=(q.a.out/entry['log']).read_text(errors='replace')[-5000:]
            if 'Common all-fit action-drift guard exceeded' not in tail:raise
            q.state['failures'][f'{seed}_{v}']=str(e);q.save();continue
        models[v]=str((path/'u150').relative_to(q.a.out));completed.append(v);q.save()
    if len(completed)==len(variants):verify_pairing(q,seed,variants)
    if sr['status']=='fallback_fixed':
        fallback=f"C_fixed{sr['fallback_horizon']}"
        if fallback in models:
            for v in ['D_cf','C_perm_cf']:
                models[v]=models[fallback]
                q.state['aliases'][f'{seed}_{v}']=fallback
            q.save()


def evaluate(q,seed,v,scenario,repeat=False):
    ss=str(seed);models=q.state['models'].get(ss,{})
    if v not in models:return
    alias=q.state['aliases'].get(f'{seed}_{v}')
    name=f's{seed}_eval_{scenario}_{v}'+('_repeat' if repeat else '')
    if alias:
        source=f's{seed}_eval_{scenario}_{alias}'
        if source not in q.state['evaluations']:evaluate(q,seed,alias,scenario)
        e=dict(q.state['evaluations'][source],variant=v,alias_of=source)
        if e['checkpoint_sha256']!=digest(q.a.out/models[v]/'last.pt'):raise ValueError('Fallback identity changed')
        q.state['evaluations'][name]=e;q.save();summarize(q);return
    run=q.a.out/models[v];ck=run/'last.pt';h=digest(ck)
    def check(path):
        r=read(path);validate_evaluation(r,scenario,h,q.state['contract']['motions'])
        initial=r['scenario_readback']['initial_state_sha256'];params=r['scenario_readback']['effective_parameters']
        if q.state.setdefault('initial_states',{}).setdefault(ss,initial)!=initial:raise ValueError('Initial state differs')
        if q.state.setdefault('scenario_parameters',{}).setdefault(scenario,params)!=params:raise ValueError('Plant parameters differ')
        r.update(checkpoint_weights='live FP32',stage=q.plan['stage'],training_seed=seed,
                 variant=v,repeatability_only=repeat,original_certified_D=False)
        atomic_json(path,r)
    path=q.job(name,lambda f:([sys.executable,'-u',ROOT/'tools/ral_stress_eval.py','--run',run,'--checkpoint',ck,
                             '--params',q.a.params,'--motions',q.a.motions,'--scenario',scenario,
                             '--out',f/'evaluation.json'],f/'evaluation.json'),check=check)
    r=read(path)
    q.state['evaluations'][name]=dict(seed=seed,variant=v,scenario=scenario,checkpoint_sha256=h,
        result=str(path.relative_to(q.a.out)),sha256=digest(path),repeatability_only=repeat,
        completion_percent=100*sum(bool(e['complete']) for e in r['episodes'])/len(r['episodes']))
    q.save();summarize(q)


def work(q):
    for k in ['selector_reports','blocked','aliases','failures','pairing_verified']:
        q.state.setdefault(k,{})
    seeds=q.plan['machines'][q.a.machine]['seeds']
    order=['C_parent_live','C_fixed4','C_fixed8','C_fixed16','C_fixed32','D_cf','C_perm_cf']
    for seed in seeds:
        train_seed(q,seed)
        # Finish an entire seed's main comparison before moving to the next seed.
        for sc in q.plan['evaluation']['primary_scenarios']:
            for v in order:evaluate(q,seed,v,sc)
    for seed in seeds:
        for sc in q.plan['evaluation']['scenarios']:
            if sc not in q.plan['evaluation']['primary_scenarios']:
                for v in order:evaluate(q,seed,v,sc)
    for seed in seeds:
        for sc in q.plan['evaluation']['repeat_parent_scenarios']:
            evaluate(q,seed,'C_parent_live',sc,repeat=True)
    r=summarize(q)
    q.state['status']='completed_with_missing_cells' if r['matrix']['missing'] else 'completed_with_fallbacks' if q.state['aliases'] else 'completed'


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--machine',choices=['3090','5080'],required=True);p.add_argument('--session',default='d9_01')
    for flag in ['check-inputs','status','continue-session']:p.add_argument('--'+flag,action='store_true')
    a=p.parse_args();os.chdir(ROOT)
    if not re.fullmatch(r'[A-Za-z0-9_-]+',a.session):p.error('Unsafe session')
    plan=read(CONFIG);a.out=ROOT/'logs/ral_d9'/f'{a.session}_{a.machine}'
    a.params=ROOT/'release/ral/params.csv';a.motions=ROOT/'data/motions/z01_lafan_v2_clean';a.inbox=ROOT/plan['inputs'];a.after=None
    if a.status:
        if not (a.out/'status.json').exists():p.error('尚未启动：'+str(a.out))
        s=read(a.out/'status.json');print(json.dumps({k:s.get(k) for k in ['status','current','budget_used_seconds','reason','aliases','blocked','failures']},ensure_ascii=False,indent=2));return
    check_inputs(a,plan)
    if a.check_inputs:
        print(json.dumps(dict(ready=True,machine=a.machine,seeds=plan['machines'][a.machine]['seeds'],hours=9,
                              maximum_unique_cells=len(matrix(plan,a.machine)),gpu_training_started=False),indent=2));return
    launch=ROOT/'logs/ral_d9/launchers';launch.mkdir(parents=True,exist_ok=True)
    with (launch/f'{a.session}_{a.machine}.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        visible=os.environ.get('CUDA_VISIBLE_DEVICES','0')
        gpulock=ROOT/'logs/ral_8h'/('.gpu_'+hashlib.sha256(visible.encode()).hexdigest()[:12]+'.lock')
        with base.gpu_lock(gpulock) as fd:
            base.contract=frozen_contract
            q=Queue(a,plan,fd,time.monotonic());launcher=launch/f'{a.session}_{a.machine}.json'
            atomic_json(launcher,dict(status='running',pid=os.getpid(),machine=a.machine,started_unix=time.time()))
            try:work(q)
            except nine.BudgetFinished as e:q.state.update(status='budget_exhausted',reason=str(e))
            except BaseException as e:q.state.update(status='stopped',reason=str(e));raise
            finally:
                q.state['finished_unix']=time.time();q.save()
                try:summarize(q);base.review_package(q)
                except Exception as e:q.state['review_package_error']=str(e);q.save()
                atomic_json(launcher,dict(status=q.state['status'],pid=os.getpid(),machine=a.machine,finished_unix=time.time()))
    print('Final status: '+q.state['status'],flush=True)


if __name__=='__main__':main()
