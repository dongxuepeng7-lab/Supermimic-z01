"""Three-hour C continuation / empirical motion-conditioned D pilot, with complete paired reporting."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import statistics as st
import sys
import time
import numpy as np
import ral_cd as base
import ral_cd_nine_hour as nine
from ral_cd_full_night import validate_evaluation, verify_train
from ral_eight_hour import ROOT, read, digest, atomic_json, output_size

CONFIG=ROOT/'configs/ral/motion_three_hour_v1.json'
ADDITIONS=('tools/ral_motion3h.py','tools/ral_motion3h_worker.py','tools/ral_motion3h_math.py','tools/ral_motion3h_joint.py','tools/ral_motion3h_pairs.py',
           'configs/ral/motion_three_hour_v1.json','scripts/ral_3090_motion3h.sh','scripts/ral_5080_motion3h.sh')
BASE_CONTRACT=base.contract


def check_inputs(a,p):
    if p['hours']!=3 or p['seeds']!=[501,505] or p['training']['iterations']!=150:
        raise ValueError('Prespecified pilot changed')
    for name,h in p['required_existing_files_sha256'].items():
        if digest(ROOT/name)!=h:raise ValueError('Frozen dependency differs: '+name)
    if digest(a.inbox/'manifest.json')!=p['input_manifest_sha256']:raise ValueError('Parent manifest differs')
    manifest=read(a.inbox/'manifest.json')
    for seed in p['seeds']:
        for field in ['parent','split']:
            entry=manifest['parents'][str(seed)]
            if digest(a.inbox/entry[field])!=entry[field+'_sha256']:raise ValueError('Parent input changed')
    current=BASE_CONTRACT(a.params,a.motions)
    for key in current:
        if current[key]!=manifest['source_contract'][key]:raise ValueError('Base code/data/version changed: '+key)
    if a.machine=='5080':
        spec=p['source_5080']
        if not (a.source/'status.json').is_file():
            raise FileNotFoundError('需要原始 d9_01_5080 完整目录，review包没有模型和fit.npz：'+str(a.source))
        if digest(a.source/'status.json')!=spec['status_sha256']:raise ValueError('Reviewed D9 source changed')
        for name,h in spec['files'].items():
            if not (a.source/name).is_file() or digest(a.source/name)!=h:
                raise ValueError('Missing/changed original D9 model/data: '+str(a.source/name))
        source=read(a.source/'status.json')
        if any(source['contract'][k]!=v for k,v in current.items()):raise ValueError('Cross-device source mismatch')
    import torch
    if not torch.cuda.is_available() or a.machine not in torch.cuda.get_device_name():
        raise ValueError('Machine role does not match CUDA GPU')
    return current


class Queue(nine.Queue):
    def guard(self,_pid=None):
        base.Queue.guard(self,_pid)
        if self.used()>=self.total_seconds-self.reserve:
            raise nine.BudgetFinished('三小时预算进入收尾；保留已完成任务，未完成项标记 missing')
        if time.monotonic()-self.last_size_check>=30:
            self.last_size_check=time.monotonic();size=output_size(self.a.out)
            self.state['output_gib']=size/2**30
            if size>=self.plan['max_output_gib']*2**30:raise RuntimeError('Output cap reached')
            self.save()

    def worker(self,kind,seed,out,**kw):
        cmd=[sys.executable,'-u',ROOT/'tools/ral_motion3h_worker.py',kind,'--source',self.a.source,
             '--inputs',self.a.inbox,'--params',self.a.params,'--motions',self.a.motions,
             '--config',CONFIG,'--seed',seed,'--out',out]
        for k,v in kw.items():cmd+=['--'+k.replace('_','-'),v]
        return cmd,out


def expected(p,machine):
    profile=p['machines'][machine]
    return [(s,v,sc,r) for s in p['seeds'] for v in profile['variants'] for sc in profile['scenarios'] for r in profile['repeats']]


def aggregate(p,machine,state):
    profile=p['machines'][machine];scope=profile['primary_scope']
    cells={(e['seed'],e['variant'],e['scenario'],e['evaluation_repeat']):e for e in state['evaluations'].values()}
    missing=[dict(seed=s,variant=v,scenario=sc,repeat=r) for s,v,sc,r in expected(p,machine) if (s,v,sc,r) not in cells]
    per_seed={};metrics={};effects={}
    for seed in p['seeds']:
        by_variant={}
        for v in profile['variants']:
            keys=[(seed,v,sc,r) for sc in profile['scenarios'] for r in profile['repeats']]
            if all(k in cells for k in keys):
                by_variant[v]=st.mean(cells[k]['completion_by_scope'][scope]['percent'] for k in keys)
        per_seed[str(seed)]=by_variant
    for v in profile['variants']:
        values=[per_seed[str(s)][v] for s in p['seeds'] if v in per_seed[str(s)]]
        metrics[v]=dict(n=len(values),mean_percent=st.mean(values) if values else None,sample_sd=st.stdev(values) if len(values)>1 else None)
    target='D_motion' if machine=='5080' else 'C_response_h4'
    for v in profile['variants']:
        if v==target:continue
        pairs=[dict(seed=s,difference_pp=per_seed[str(s)][target]-per_seed[str(s)][v]) for s in p['seeds'] if target in per_seed[str(s)] and v in per_seed[str(s)]]
        values=[x['difference_pp'] for x in pairs]
        effects[v]=dict(n=len(values),per_seed=pairs,mean_pp=st.mean(values) if values else None,sample_sd=st.stdev(values) if len(values)>1 else None)
    identifiable=machine=='5080' and all(state.get('selectors',{}).get(str(s),{}).get('assignment_identifiable',False) for s in p['seeds'])
    controls=['C_fixed4','C_fixed8','C_fixed16','C_fixed32','C_perm_motion'] if machine=='5080' else ['C_no_response']
    positive=not missing and all(effects[v]['mean_pp'] is not None and effects[v]['mean_pp']>0 for v in controls)
    return dict(status=state['status'],machine=machine,primary_scope=scope,
                matrix=dict(expected=len(expected(p,machine)),completed=len(cells),missing=missing),
                completion_primary=metrics,completion_per_seed=per_seed,paired_effects=effects,
                all_seeds_assignment_identifiable=bool(identifiable),positive_primary_pilot=bool(positive and (machine!='5080' or identifiable)),
                selectors=state.get('selectors',{}),pairing=state.get('pairing',{}),response_results=state.get('response_results',{}),
                superiority_proven=False,formal_results=False,response_test_accessed=False,
                interpretation=p['decision_rules'],active_seconds=state.get('budget_used_seconds',0),budget_hours=3)


def summarize(q):
    result=aggregate(q.plan,q.a.machine,q.state);atomic_json(q.a.out/'summary.json',result);return result


def register(q,seed,variant,run,ck,weights,origin='campaign',new_updates=0):
    root=q.a.out if origin=='campaign' else q.a.source
    q.state['models'].setdefault(str(seed),{})[variant]=dict(origin=origin,run=str(run.relative_to(root)),
            checkpoint=ck.name,checkpoint_sha256=digest(ck),weights=weights,new_updates=new_updates,
            metadata=read(run/'run.json') if (run/'run.json').is_file() else {})
    q.save()


def evaluate(q,seed,variant,scenario,repeat):
    m=q.state['models'][str(seed)][variant];root=q.a.out if m['origin']=='campaign' else q.a.source
    run=root/m['run'];ck=run/m['checkpoint'];h=m['checkpoint_sha256']
    if digest(ck)!=h:raise ValueError('Model changed before evaluation')
    name=f's{seed}_eval_{scenario}_{variant}_r{repeat}'
    def check(path):
        r=read(path);validate_evaluation(r,scenario,h,q.state['contract']['motions'])
        rb=r['scenario_readback']
        if q.state.setdefault('initial_states',{}).setdefault(str(seed),rb['initial_state_sha256'])!=rb['initial_state_sha256']:
            raise ValueError('Unpaired evaluator initial state')
        if q.state.setdefault('scenario_parameters',{}).setdefault(scenario,rb['effective_parameters'])!=rb['effective_parameters']:
            raise ValueError('Unpaired plant parameters')
        r.update(stage=q.plan['stage'],variant=variant,training_seed=seed,evaluation_repeat=repeat,checkpoint_weights=m['weights'])
        atomic_json(path,r)
    path=q.job(name,lambda f:([sys.executable,'-u',ROOT/'tools/ral_stress_eval.py','--run',run,'--checkpoint',ck,
                              '--params',q.a.params,'--motions',q.a.motions,'--scenario',scenario,'--out',f/'evaluation.json'],f/'evaluation.json'),check)
    r=read(path);split=read(q.a.inbox/f's{seed}/split.json')
    groups={k:set(split['splits'][k]['session_ids']) for k in ['fit','cal','test']}
    groups.update(selector_holdout=groups['cal']|groups['test'],all=set.union(*groups.values()))
    stats={}
    for label,sessions in groups.items():
        rows=[e for e in r['episodes'] if e['motion_id'].split('__seg')[0] in sessions]
        if not rows:raise ValueError('Empty evaluation scope')
        stats[label]=dict(clips=len(rows),complete=sum(int(e['complete']) for e in rows),percent=100*sum(int(e['complete']) for e in rows)/len(rows))
    q.state['evaluations'][name]=dict(seed=seed,variant=variant,scenario=scenario,evaluation_repeat=repeat,
        result=str(path.relative_to(q.a.out)),sha256=digest(path),checkpoint_sha256=h,completion_by_scope=stats)
    q.save();summarize(q)


def c_seed(q,seed):
    parent=q.a.inbox/f's{seed}/parent.pt';split=q.a.inbox/f's{seed}/split.json'
    parent_run=q.job(f's{seed}_parent',lambda f:q.worker('parent',seed,f/'run'))
    register(q,seed,'C_parent_EMA',parent_run,parent_run/'last.pt','EMA')
    def oldworker(kind,out,checkpoint,**kw):
        cmd=[sys.executable,'-u',ROOT/'tools/ral_cd_worker.py',kind,'--checkpoint',checkpoint,'--params',q.a.params,
             '--motions',q.a.motions,'--config',CONFIG,'--seed',seed,'--out',out]
        for k,v in kw.items():cmd+=['--'+k.replace('_','-'),v]
        return cmd,out
    pairs=q.job(f's{seed}_native_pairs',lambda f:q.worker('pairs',seed,f/'pairs'))
    variants=[('C_no_response','B'),('C_response_h4','C')]
    if q.plan['seeds'].index(seed)%2:variants.reverse()
    initial=None
    for variant,group in variants:
        def command(folder,group=group):
            cmd=base.train_command(parent,group,pairs/'manifest.json',folder/'run',q.a.params,q.a.motions,q.plan)
            return [sys.executable,'-u',ROOT/'tools/ral_motion3h_joint.py',*cmd[4:]],folder/'run'
        run=q.job(f's{seed}_train_{variant}',command,
                  lambda run,group=group:verify_train(run,parent,q.plan,group))
        modules=read(run/'run.json')['initial_module_sha256']
        if initial is not None and initial!=modules:raise ValueError('C response/control initialization differs')
        initial=modules;register(q,seed,variant,run,run/'ckpt_002000.pt','EMA',new_updates=1900)
        result=q.job(f's{seed}_{variant}_cal_response',lambda f,run=run:oldworker('responses',f/'responses.json',run/'ckpt_002000.pt',responses=pairs/'manifest.json'))
        q.state.setdefault('response_results',{})[f'{seed}_{variant}']=read(result)
    q.state.setdefault('pairing',{})[str(seed)]=dict(initial_modules_identical=True,iterations=2000,policy_updates=1900,wm_updates=10000,common_parent='C',only_response_weight_differs=True)
    q.save()


def d_seed(q,seed):
    old=read(q.a.source/'status.json')
    for v in ['C_parent_live','C_fixed4','C_fixed8','C_fixed16','C_fixed32']:
        run=q.a.source/old['models'][str(seed)][v]
        register(q,seed,v,run,run/'last.pt','live FP32',origin='d9')
    selector=q.job(f's{seed}_selector',lambda f:q.worker('selector',seed,f/'selector'))
    q.state.setdefault('selectors',{})[str(seed)]=read(selector/'selector.json');q.save()
    for v in ['D_motion','C_perm_motion']:
        def check(run):
            r=read(run/'run.json');snap=read(run/'u150/run.json')
            if r['status']!='completed' or r['completed_updates']!=150 or r['smoke_only'] or digest(run/'u150/last.pt')!=snap['checkpoint_sha256']:
                raise ValueError('Incomplete adaptive training')
        run=q.job(f's{seed}_train_{v}',lambda f,v=v:q.worker('train',seed,f/'run',selector=selector,variant=v),check)
        register(q,seed,v,run/'u150',run/'u150/last.pt','live FP32',new_updates=150)
    records=[q.state['models'][str(seed)][v]['metadata'] for v in q.plan['machines']['5080']['variants'] if v!='C_parent_live']
    for key in ['init_sha256','start_schedule_sha256','input_manifest_sha256','labels_sha256','anchor_rows','anchor_ids_sha256','completed_updates','computed_steps','training']:
        if any(r[key]!=records[0][key] for r in records):raise ValueError('Reused fixed/new D pairing differs: '+key)
    a=q.a.out/q.state['models'][str(seed)]['D_motion']['run'];b=q.a.out/q.state['models'][str(seed)]['C_perm_motion']['run']
    with np.load(a.parent/'schedule.npz') as d,np.load(b.parent/'schedule.npz') as perm:
        if not np.array_equal(d['ids'],perm['ids']) or not np.array_equal(np.sort(d['horizons'],axis=1),np.sort(perm['horizons'],axis=1)):
            raise ValueError('Shuffled control changed starts/window histogram')
    q.state.setdefault('pairing',{})[str(seed)]=dict(verified=True,reused_fixed_checkpoints=4,new_actor_runs=2,updates=150,per_update_shuffle_histogram_identical=True)
    q.save()


def work(q):
    profile=q.plan['machines'][q.a.machine]
    for seed in q.plan['seeds']:
        (c_seed if q.a.machine=='3090' else d_seed)(q,seed)
        # Complete balanced independent-seed blocks before using another seed's budget.
        for repeat in profile['repeats']:
            for sc in profile['scenarios']:
                vs=profile['variants'];shift=(q.plan['seeds'].index(seed)+repeat)%len(vs)
                for v in vs[shift:]+vs[:shift]:evaluate(q,seed,v,sc,repeat)
    r=summarize(q);q.state['status']='completed' if not r['matrix']['missing'] else 'completed_with_missing_cells'


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--machine',choices=['3090','5080'],required=True);p.add_argument('--session',default='motion3h01')
    p.add_argument('--source',type=Path)
    for flag in ['check-inputs','status','continue-session']:p.add_argument('--'+flag,action='store_true')
    a=p.parse_args();os.chdir(ROOT)
    if not re.fullmatch(r'[A-Za-z0-9_-]+',a.session):p.error('Unsafe session')
    plan=read(CONFIG);a.out=ROOT/'logs/ral_motion3h'/f'{a.session}_{a.machine}'
    a.params=ROOT/'release/ral/params.csv';a.motions=ROOT/'data/motions/z01_lafan_v2_clean';a.inbox=ROOT/plan['inputs'];a.after=None
    a.source=(a.source or ROOT/plan['source_5080']['default']).resolve()
    if a.status:
        if not (a.out/'status.json').is_file():p.error('尚未启动：'+str(a.out))
        s=read(a.out/'status.json');r=read(a.out/'summary.json') if (a.out/'summary.json').is_file() else None
        print(json.dumps({k:s.get(k) for k in ['status','current','budget_used_seconds','reason','review_package_error']},ensure_ascii=False,indent=2))
        if r:print(json.dumps(dict(matrix=r['matrix'],completion_primary=r['completion_primary'],paired_effects=r['paired_effects'],positive_primary_pilot=r['positive_primary_pilot']),ensure_ascii=False,indent=2))
        return
    check_inputs(a,plan)
    if a.check_inputs:
        print(json.dumps(dict(ready=True,machine=a.machine,hours=3,seeds=plan['seeds'],evaluations=len(expected(plan,a.machine)),gpu_training_started=False)));return
    launch=ROOT/'logs/ral_motion3h/launchers';launch.mkdir(parents=True,exist_ok=True)
    with (launch/f'{a.session}_{a.machine}.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        gpulock=ROOT/'logs/ral_8h'/('.gpu_'+hashlib.sha256(os.environ.get('CUDA_VISIBLE_DEVICES','0').encode()).hexdigest()[:12]+'.lock')
        with base.gpu_lock(gpulock) as fd:
            def contract(params,motions):
                return dict(BASE_CONTRACT(params,motions),motion3h_files={n:digest(ROOT/n) for n in ADDITIONS},
                            input_manifest_sha256=digest(a.inbox/'manifest.json'),
                            source_status_sha256=digest(a.source/'status.json') if a.machine=='5080' else None)
            base.contract=contract;q=Queue(a,plan,fd,time.monotonic());launcher=launch/f'{a.session}_{a.machine}.json'
            atomic_json(launcher,dict(status='running',pid=os.getpid(),started_unix=time.time(),machine=a.machine))
            try:work(q)
            except nine.BudgetFinished as e:q.state.update(status='budget_exhausted',reason=str(e).replace('九小时','三小时'))
            except BaseException as e:q.state.update(status='stopped',reason=str(e));raise
            finally:
                q.state['finished_unix']=time.time();q.save()
                try:summarize(q);base.review_package(q)
                except Exception as e:q.state['review_package_error']=str(e);q.save()
                atomic_json(launcher,dict(status=q.state['status'],pid=os.getpid(),finished_unix=time.time(),machine=a.machine))
    print('Final status: '+q.state['status'],flush=True)


if __name__=='__main__':main()
