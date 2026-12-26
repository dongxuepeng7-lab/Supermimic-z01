"""D_v2 task-gradient study: native calibration, paired actor training and portable evaluation."""
import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import sys
import tarfile
import tempfile
import time

import ral_cd as base
import ral_cd_nine_hour as nine
from ral_cd_full_night import validate_evaluation, paired_summary
from ral_eight_hour import ROOT, atomic_json, digest, read

CONFIG=ROOT/'configs/ral/dv2_task_gradient_v1.json'
WORKER=ROOT/'tools/ral_dv2_worker.py'
ADDITIONS=('tools/ral_dv2.py','tools/ral_dv2_worker.py','tools/ral_dv2_math.py',
           'configs/ral/dv2_task_gradient_v1.json','scripts/ral_3090_dv2.sh','scripts/ral_5080_dv2.sh')
BASE_CONTRACT=base.contract


def frozen_contract(params,motions):
    return dict(BASE_CONTRACT(params,motions),dv2_files={n:digest(ROOT/n) for n in ADDITIONS})


def validate_plan(p):
    if p['horizons']!=[4,8,16,32] or p['seeds']!=[501,505,509,513,517]:raise ValueError('Prespecified horizons/seeds differ')
    if p['variants']!=['C_fixed4','C_fixed8','C_fixed16','C_fixed32','D_v2','C_perm_v2']:raise ValueError('Paired arms differ')
    if p['response_test_accessed'] or p['formal_results']:raise ValueError('Development protocol only')
    if p['labels']['directions']<p['quality']['min_valid_directions']:raise ValueError('Insufficient directions')
    if not 0<p['selector']['max_cal_relative_error']<1:raise ValueError('Selector must improve on zero-gradient error reference')
    if p['machine_variants']['5080']!=p['variants'] or p['machine_variants']['3090']!=['C_fixed16','D_v2','C_perm_v2']:raise ValueError('Prespecified machine arms differ')


def active_variants(q):
    machine='5080' if q.a.evaluate_handoff else q.a.machine
    return q.plan['machine_variants'][machine]


def active_scenarios(q):
    machine='5080' if q.a.evaluate_handoff else q.a.machine
    return q.plan['evaluation']['machine_scenarios'][machine]


def check_inputs(a,p):
    validate_plan(p)
    for name,h in p['required_existing_files_sha256'].items():
        if digest(ROOT/name)!=h:raise ValueError('Existing dependency changed: '+name)
    contract=frozen_contract(a.params,a.motions)
    if contract['code_sha256']!=p['required_code_sha256']:raise ValueError('Parent training source changed')
    if a.evaluate_handoff:
        if not a.evaluate_handoff.is_dir() or not list(a.evaluate_handoff.glob('dv2_5080_s*.tar.gz')):
            raise FileNotFoundError('请先放入5080模型交接包及sha256：'+str(a.evaluate_handoff))
        return dict(contract=contract,pins={})
    profile=p['sources'][a.machine];status=a.source/'status.json'
    if not status.is_file():raise FileNotFoundError('需要完整CD04目录及权重，不能使用review包：'+str(status))
    if digest(status)!=profile['status_sha256']:raise ValueError('CD04 source status differs')
    old=read(status)
    for key in ('code_sha256','asset_sha256','params_sha256','motions','files','versions'):
        if old['contract'][key]!=contract[key]:raise ValueError('Source contract differs: '+key)
    pins={'status.json':digest(status)}
    for ss,source in profile['parents'].items():
        for path,h in [(source['run']+'/ckpt_002000.pt',source['checkpoint_sha256']),(source['split'],source['split_sha256'])]:
            if not (a.source/path).is_file() or digest(a.source/path)!=h:raise ValueError('Missing/changed source: '+str(a.source/path))
            pins[path]=h
    return dict(contract=contract,pins=pins)


class Queue(nine.Queue):
    def __init__(self,a,p,fd,started,inputs):
        self.inputs=inputs
        super().__init__(a,p,fd,started)
        self.state.setdefault('selectors',{});self.state.setdefault('labels',{});self.state.setdefault('blocked',{})
        self.state.setdefault('independent_failures',{})
        if 'mode' in self.state and self.state['mode']!=a.mode:raise ValueError('Cannot change session mode')
        self.state.update(mode=a.mode,input_pins=inputs['pins'],source_root=str(a.source),source_machine='5080' if a.evaluate_handoff else a.machine)
        self.save()

    def worker(self,kind,checkpoint,seed,folder,result,**kwargs):
        cmd=[sys.executable,'-u',WORKER,kind,'--checkpoint',checkpoint,'--params',self.a.params,
             '--motions',self.a.motions,'--config',CONFIG,'--seed',seed,'--out',result]
        for k,v in kwargs.items():cmd+=['--'+k.replace('_','-'),v]
        return cmd,result

    def independent(self,name,fn):
        try:
            out=fn();self.state['independent_failures'].pop(name,None);return out
        except RuntimeError as e:
            if ': failed，' not in str(e):raise
            entry=self.state['jobs'][self.state['current']]
            tail=(self.a.out/entry['log']).read_text(errors='replace')[-10000:]
            # Only the prespecified per-arm drift stop is recoverable. Integrity,
            # numerical, evaluator and implementation failures stop the queue.
            if 'Common trust-region guard exceeded; incomplete branch retained' not in tail:raise
            self.state['independent_failures'][name]=str(e);self.save();return None


def summarize(q):
    cells={}
    for e in q.state['evaluations'].values():cells.setdefault(str(e['seed']),{}).setdefault(e['variant'],{})[e['scenario']]=e['completion_percent']
    variants=['C_parent_live']+active_variants(q);missing=[];blocked=[]
    if q.a.mode!='calibrate':
        for seed in q.plan['seeds']:
            for v in variants:
                for sc in active_scenarios(q):
                    if sc in cells.get(str(seed),{}).get(v,{}):continue
                    cell=dict(seed=seed,variant=v,scenario=sc)
                    (blocked if str(seed) in q.state['blocked'] and v!='C_parent_live' else missing).append(cell)
    contrasts=[('D_v2',v) for v in variants if v!='D_v2']
    selectors={ss:read(q.a.out/path/'selector.json') for ss,path in q.state['selectors'].items()}
    out=dict(status=q.state['status'],machine=q.a.machine,mode=q.a.mode,active_seconds=q.used(),budget_hours=q.plan['hours'],
             completion_percent=cells,selectors=selectors,blocked=q.state['blocked'],failures=q.state['independent_failures'],
             matrix=dict(expected=0 if q.a.mode=='calibrate' else len(variants)*len(q.plan['seeds'])*len(active_scenarios(q)),completed=len(q.state['evaluations']),missing=missing,blocked=blocked),
             paired_effects={a+'_minus_'+b:paired_summary(cells,a,b,q.plan['evaluation']['primary_scenarios'],q.plan['seeds']) for a,b in contrasts},
             formal_results=False,response_test_accessed=False,
             interpretation='D_v2 empirical task-gradient selection, not certified D. Blocked and missing are never zero. GPU cohorts not pooled; unseen-motion/hardware claims unsupported.')
    atomic_json(q.a.out/'summary.json',out);return out


def check_pairing(q,seed):
    runs={v:read(q.a.out/p/'run.json') for v,p in q.state['models'][str(seed)].items() if v in active_variants(q)}
    if len(runs)!=len(active_variants(q)):return
    for key in ['init_sha256','start_schedule_sha256','labels_sha256','selector_sha256','completed_updates','computed_steps']:
        if len({r[key] for r in runs.values()})!=1:raise ValueError('Window pairing differs: '+key)
    a,b=runs['D_v2'],runs['C_perm_v2']
    if a['assigned_steps']!=b['assigned_steps']:raise ValueError('D/permutation budget differs')
    rows={v:list(csv.DictReader((q.a.out/q.state['models'][str(seed)][v]/'train_metrics.csv').open())) for v in ['D_v2','C_perm_v2']}
    for x,y in zip(rows['D_v2'],rows['C_perm_v2']):
        if any(x[k]!=y[k] for k in ['assigned_steps','computed_steps']+[f'h{h}_count' for h in q.plan['horizons']]):raise ValueError('Per-update horizon histograms differ')
    q.state['seeds'].setdefault(str(seed),{})['pairing_verified']=True;q.save()


def export_handoff(q,seed):
    # One immutable seed at a time; user can transfer without waiting for other seeds.
    models=q.state['models'].get(str(seed),{})
    selected={}
    for v,run in models.items():
        for name in ['last.pt','args.json','run.json']:
            path=q.a.out/run/name
            if path.is_file():selected[f'models/{v}/{name}']=path
    if str(seed) in q.state['selectors']:
        selected['selector.json']=q.a.out/q.state['selectors'][str(seed)]/'selector.json'
    if not selected:return
    handoff=q.a.out/'handoff';handoff.mkdir(exist_ok=True);target=handoff/f'dv2_5080_s{seed}.tar.gz'
    manifest=dict(schema_version=1,seed=seed,source_machine=q.a.machine,contract=q.state['contract'],
                  models=list(models),files={k:digest(v) for k,v in selected.items()},blocked=q.state['blocked'].get(str(seed)),
                  pairing_verified=q.state['seeds'].get(str(seed),{}).get('pairing_verified',False),formal_results=False)
    if target.is_file():
        previous=q.state['handoffs'].get(str(seed))
        if previous and previous['sha256']==digest(target):return
        raise ValueError('Handoff already exists without matching ledger')
    m=handoff/f's{seed}_manifest.json';atomic_json(m,manifest);selected['manifest.json']=m
    tmp=target.with_suffix('.tmp')
    with tarfile.open(tmp,'w:gz',compresslevel=1) as t:
        for name,path in sorted(selected.items()):t.add(path,arcname=f's{seed}/{name}',recursive=False)
    tmp.replace(target);h=digest(target);Path(str(target)+'.sha256').write_text(f'{h}  {target.name}\n')
    q.state['handoffs'][str(seed)]=dict(file=str(target.relative_to(q.a.out)),sha256=h);q.save()


def unpack_handoff(q,archive):
    if not Path(str(archive)+'.sha256').is_file() or digest(archive)!=Path(str(archive)+'.sha256').read_text().split()[0]:raise ValueError('Handoff checksum differs')
    with tarfile.open(archive) as t:
        members=t.getmembers();names=[m.name for m in members]
        if len(set(names))!=len(names) or sum(m.size for m in members)>8*2**30:raise ValueError('Duplicate/oversized archive')
        if any(not m.isfile() or PurePosixPath(m.name).is_absolute() or '..' in PurePosixPath(m.name).parts for m in members):raise ValueError('Unsafe handoff path')
        roots={PurePosixPath(n).parts[0] for n in names}
        if len(roots)!=1:raise ValueError('Multiple handoff roots')
        root=next(iter(roots));manifest=json.load(t.extractfile(root+'/manifest.json'));seed=manifest['seed']
        if root!=f's{seed}' or seed not in q.plan['seeds'] or manifest['source_machine']!='5080':raise ValueError('Wrong handoff source')
        if set(manifest['models'])-set(['C_parent_live']+q.plan['variants']):raise ValueError('Unexpected model variant')
        for key,value in q.state['contract'].items():
            if manifest['contract'][key]!=value:raise ValueError('Handoff contract differs: '+key)
        expected={root+'/'+n for n in manifest['files']}|{root+'/manifest.json'}
        if set(names)!=expected:raise ValueError('Handoff inventory differs')
        cache=q.a.out/'imports'/root
        if not cache.exists():
            cache.parent.mkdir(parents=True,exist_ok=True)
            with tempfile.TemporaryDirectory(dir=cache.parent) as temp:
                dest=Path(temp)
                for m in members:
                    rel=str(PurePosixPath(m.name).relative_to(root));raw=t.extractfile(m).read()
                    if rel!='manifest.json' and hashlib.sha256(raw).hexdigest()!=manifest['files'][rel]:raise ValueError('Handoff file hash mismatch')
                    path=dest/rel;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(raw)
                # TemporaryDirectory itself cannot be moved while keeping its cleanup safe.
                import shutil
                shutil.copytree(dest,cache)
        for rel,h in manifest['files'].items():
            if digest(cache/rel)!=h:raise ValueError('Imported file changed')
    q.state['models'][str(seed)]={v:str((cache/'models'/v).relative_to(q.a.out)) for v in manifest['models']}
    if manifest['blocked']:q.state['blocked'][str(seed)]=manifest['blocked']
    q.save();return seed


def train_seed(q,seed):
    source=q.plan['sources'][q.a.machine]['parents'][str(seed)];parent=q.a.source/source['run']/'ckpt_002000.pt';split=q.a.source/source['split']
    if digest(parent)!=source['checkpoint_sha256'] or digest(split)!=source['split_sha256']:raise ValueError('Source changed after preflight')
    labels=q.job(f's{seed}_labels',lambda folder:q.worker('labels',parent,seed,folder,folder/'labels',split=split))
    q.state['labels'][str(seed)]=str(labels.relative_to(q.a.out));q.save()
    selector=q.job(f's{seed}_selector',lambda folder:q.worker('selector',parent,seed,folder,folder/'selector',labels=labels))
    q.state['selectors'][str(seed)]=str(selector.relative_to(q.a.out));r=read(selector/'selector.json')
    if r['status']!='ready':q.state['blocked'][str(seed)]={'reason':r['status'],'detail':r.get('reasons',r.get('reason'))}
    q.state['seeds'][str(seed)]={'calibration_status':r['status']};q.save();summarize(q)
    if q.a.mode=='calibrate':return
    models=q.state['models'].setdefault(str(seed),{})
    live=q.job(f's{seed}_parent_live',lambda folder:q.worker('live',parent,seed,folder,folder/'run'))
    models['C_parent_live']=str(live.relative_to(q.a.out));q.save()
    if r['status']=='ready':
        candidates=active_variants(q);shift=q.plan['seeds'].index(seed)%len(candidates)
        for v in candidates[shift:]+candidates[:shift]:
            def verify(run):
                meta=read(run/'run.json')
                if meta['status']!='completed' or meta['completed_updates']!=q.plan['training']['iterations'] or meta['smoke_only']:raise ValueError('Incomplete/smoke actor')
                if meta['checkpoint_sha256']!=digest(run/'last.pt'):raise ValueError('Actor checksum differs')
            run=q.independent(f's{seed}_{v}',lambda v=v:q.job(f's{seed}_{v}',lambda folder:q.worker('train',parent,seed,folder,folder/'run',labels=labels,selector=selector,variant=v),check=verify))
            if run is not None:models[v]=str(run.relative_to(q.a.out));q.save()
        check_pairing(q,seed)
    if q.a.machine=='5080':export_handoff(q,seed)


def evaluate(q,seed,v,sc):
    run=q.a.out/q.state['models'][str(seed)][v];ck=run/'last.pt';h=digest(ck)
    def check(path):
        r=read(path);validate_evaluation(r,sc,h,q.state['contract']['motions'])
        initial=r['scenario_readback']['initial_state_sha256'];params=r['scenario_readback']['effective_parameters']
        if q.state.setdefault('common_eval_initial_state',initial)!=initial:raise ValueError('Initial state mismatch')
        if q.state.setdefault('scenario_readbacks',{}).setdefault(sc,params)!=params:raise ValueError('Scenario parameter mismatch')
        r.update(checkpoint_weights='live FP32',variant=v,training_seed=seed,stage=q.plan['stage'],original_certified_D=False)
        atomic_json(path,r)
    name=f's{seed}_eval_{sc}_{v}'
    path=q.job(name,lambda folder:([sys.executable,'-u',ROOT/'tools/ral_stress_eval.py','--run',run,'--checkpoint',ck,'--params',q.a.params,'--motions',q.a.motions,'--scenario',sc,'--out',folder/'evaluation.json'],folder/'evaluation.json'),check=check)
    r=read(path);q.state['evaluations'][name]=dict(seed=seed,variant=v,scenario=sc,result=str(path.relative_to(q.a.out)),checkpoint_sha256=h,sha256=digest(path),completion_percent=100*sum(bool(x['complete']) for x in r['episodes'])/len(r['episodes']));q.save();summarize(q)


def work(q):
    if q.a.evaluate_handoff:
        for seed in q.plan['seeds']:
            path=q.a.evaluate_handoff/f'dv2_5080_s{seed}.tar.gz'
            if path.exists():unpack_handoff(q,path)
        if not q.state['models']:raise FileNotFoundError('没有可评估的5080交接包；需要模型包及sha256，不是review包')
    else:
        for seed in q.plan['seeds']:train_seed(q,seed)
    if q.a.mode!='calibrate':
        # Complete five-condition seed pairs first, before the reference appendix.
        primary=q.plan['evaluation']['primary_scenarios']
        batches=[[sc for sc in active_scenarios(q) if sc in primary],[sc for sc in active_scenarios(q) if sc not in primary]]
        for scenarios in batches:
            for seed in q.plan['seeds']:
                for sc in scenarios:
                    for v in ['C_parent_live']+active_variants(q):
                        if v in q.state['models'].get(str(seed),{}):q.independent(f's{seed}_eval_{sc}_{v}',lambda seed=seed,v=v,sc=sc:evaluate(q,seed,v,sc))
    result=summarize(q)
    if q.a.mode=='calibrate':q.state['status']='completed_calibration'
    elif result['matrix']['missing'] or result['failures']:q.state['status']='completed_with_missing_or_failed_cells'
    else:q.state['status']='completed_with_blocked_candidates' if q.state['blocked'] else 'completed'
    q.state['finished_unix']=time.time();q.save();summarize(q)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--machine',choices=['3090','5080'],required=True);p.add_argument('--session',default='dv2_01')
    p.add_argument('--source',type=Path);p.add_argument('--evaluate-handoff',type=Path)
    p.add_argument('--mode',choices=['calibrate','full','evaluate'])
    for flag in ['check-inputs','status','continue-session']:p.add_argument('--'+flag,action='store_true')
    a=p.parse_args();os.chdir(ROOT)
    if not re.fullmatch(r'[A-Za-z0-9_-]+',a.session):p.error('Unsafe session')
    a.mode=a.mode or ('evaluate' if a.evaluate_handoff else 'full')
    if (a.mode=='evaluate')!=bool(a.evaluate_handoff):p.error('evaluate mode requires --evaluate-handoff, other modes do not')
    if a.evaluate_handoff:a.evaluate_handoff=a.evaluate_handoff.resolve()
    a.source=(a.source or ROOT/'logs/ral_cd9'/f'cd04_full_{a.machine}').resolve()
    a.out=ROOT/'logs/ral_dv2'/f'{a.session}_{a.machine}';a.params=ROOT/'release/ral/params.csv';a.motions=ROOT/'data/motions/z01_lafan_v2_clean';a.inbox=a.evaluate_handoff or a.source;a.after=None
    if a.status:
        if not (a.out/'status.json').exists():p.error('任务尚未启动：'+str(a.out))
        s=read(a.out/'status.json');print(json.dumps({k:s.get(k) for k in ['status','mode','current','budget_used_seconds','blocked','independent_failures','reason']},ensure_ascii=False,indent=2));return
    plan=read(CONFIG);inputs=check_inputs(a,plan)
    if a.check_inputs:print(json.dumps(dict(ready=True,machine=a.machine,mode=a.mode,source=str(a.source),verified_source_files=len(inputs['pins']),hours=plan['hours'],gpu_work_started=False),ensure_ascii=False,indent=2));return
    launch=ROOT/'logs/ral_dv2/launchers';launch.mkdir(parents=True,exist_ok=True)
    with (launch/f'{a.session}_{a.machine}.lock').open('a+') as launchlock:
        fcntl.flock(launchlock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        visible=os.environ.get('CUDA_VISIBLE_DEVICES','0');lock=ROOT/'logs/ral_8h'/('.gpu_'+hashlib.sha256(visible.encode()).hexdigest()[:12]+'.lock')
        with base.gpu_lock(lock) as fd:
            import torch
            if not torch.cuda.is_available() or a.machine not in torch.cuda.get_device_name():raise ValueError('GPU型号与任务不符')
            base.contract=frozen_contract;base.CONFIG=CONFIG
            q=Queue(a,plan,fd,time.monotonic(),inputs);launcher=launch/f'{a.session}_{a.machine}.json'
            atomic_json(launcher,dict(status='running',pid=os.getpid(),machine=a.machine,mode=a.mode,started_unix=time.time(),queue_status=str(a.out/'status.json')))
            try:work(q)
            except nine.BudgetFinished as e:q.state.update(status='budget_exhausted',reason=str(e))
            except BaseException as e:q.state.update(status='stopped',reason=str(e));raise
            finally:
                q.state['finished_unix']=time.time();q.save()
                try:summarize(q);base.review_package(q)
                except Exception as e:q.state['review_package_error']=str(e);q.save()
                atomic_json(launcher,dict(status=q.state['status'],pid=os.getpid(),machine=a.machine,mode=a.mode,finished_unix=time.time(),queue_status=str(a.out/'status.json')))
    print('Final status: '+q.state['status'],flush=True)


if __name__=='__main__':main()
