"""Motion-conditioned training windows selected from fit-only closed-loop scout outcomes."""
import argparse
import copy
import csv
import shutil
import time
from pathlib import Path
import numpy as np
import torch
from ral_eight_hour import read, digest, atomic_json
from ral_dv2_worker import Context, tensors, load_data
from ral_d9_worker import schedule
from ral_motion3h_math import FEATURES, descriptor, fit_tree, predict, crossfit, fit_outcomes


def selector(source, inputs, motions, seed, out, cfg, smoke=False):
    state=read(source/'status.json')
    split=read(inputs/f's{seed}/split.json')
    groups={k:set(split['splits'][k]['session_ids']) for k in ['fit','cal','test']}
    if any(groups[a]&groups[b] for a,b in [('fit','cal'),('fit','test'),('cal','test')]):
        raise ValueError('Motion session leakage')
    paths=sorted(motions.glob('*.npz'))
    all_names=[p.stem for p in paths]
    fit_names=[n for n in all_names if n.split('__seg')[0] in groups['fit']]
    features={p.stem:descriptor(p) for p in paths}
    x=np.array([features[n] for n in fit_names])
    sessions=np.array([n.split('__seg')[0] for n in fit_names])
    evals={}; hashes={}
    for h in cfg['horizons']:
        for sc in cfg['scout_scenarios']:
            record=state['evaluations'][f's{seed}_eval_{sc}_C_fixed{h}']
            path=source/record['result']
            if digest(path)!=record['sha256'] or record.get('alias_of'):
                raise ValueError('Scout result changed or aliased')
            evals[h,sc]=read(path);hashes[record['result']]=digest(path)
    y,p=fit_outcomes(evals,fit_names,cfg['horizons'],cfg['scout_scenarios'])
    choices,folds=crossfit(x,y,p,sessions,cfg['selector'])
    model=fit_tree(x,y,p,sessions,cfg['selector'])
    pred=predict(model,np.array([features[n] for n in all_names]))
    by_name=dict(zip(fit_names,np.asarray(cfg['horizons'])[choices].tolist()))
    labels=source/state['jobs'][f's{seed}_labels']['result']
    arrays=load_data(labels,'fit')
    names=[str(b).rsplit(':',1)[0] for b in arrays['block_id']]
    if not set(names)<=set(fit_names) or not set(arrays['session_id'])<=groups['fit']:
        raise ValueError('Actor pool contains selector holdout')
    assigned=np.array([by_name[n] for n in names]);accepted=arrays['eligible'].astype(bool)
    if not accepted.any():raise ValueError('No paired actor starts')
    out.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(out/'assignment.npz',horizons=assigned,accepted=accepted)
    hist={str(h):int(((assigned==h)&accepted).sum()) for h in cfg['horizons']}
    report=dict(status='fitted_empirical',method='reference_motion_descriptor_tree',seed=seed,
                config_sha256=cfg['_config_sha256'],source_status_sha256=digest(source/'status.json'),
                input_manifest_sha256=digest(inputs/'manifest.json'),labels_sha256=digest(labels/'manifest.json'),
                fit_array_sha256=digest(labels/'fit.npz'),checkpoint_sha256=digest(inputs/f's{seed}/parent.pt'),
                assignment_sha256=digest(out/'assignment.npz'),features=FEATURES,model=model,folds=folds,
                fit_motion_names=fit_names,fit_motion_choices=by_name,
                reference_feature_choices={n:int(h) for n,h in zip(all_names,np.asarray(cfg['horizons'])[pred])},
                actor_fit_histogram=hist,assignment_identifiable=sum(v>0 for v in hist.values())>=2,
                source_fit_scout_completion_means=y.mean(0).tolist(),
                source_fit_oof_routed_completion=float(y[np.arange(len(y)),choices].mean()),
                scout_result_sha256=hashes,selection_reads_only_fit_outcomes=True,
                interpretation='Scout OOF routing is a selector diagnostic, NOT a measured new D policy. One shared actor is trained using OOF windows; no run-time checkpoint switching. Constant maps are retained and marked nonidentifiable.',
                smoke_only=smoke,formal_results=False,response_test_accessed=False)
    atomic_json(out/'selector.json',report)
    atomic_json(out/'fit_scout_table.json',dict(names=fit_names,features=x.tolist(),completion=y.tolist(),progress=p.tolist(),horizons=cfg['horizons']))
    print('Fitted selector; eligible-state horizon counts:',hist,flush=True)


def training_inputs(source,inputs,selector_path,seed,cfg,smoke):
    state=read(source/'status.json');r=read(selector_path/'selector.json')
    labels=source/state['jobs'][f's{seed}_labels']['result']
    expected=dict(config_sha256=cfg['_config_sha256'],source_status_sha256=digest(source/'status.json'),
                  labels_sha256=digest(labels/'manifest.json'),fit_array_sha256=digest(labels/'fit.npz'),
                  checkpoint_sha256=digest(inputs/f's{seed}/parent.pt'),
                  input_manifest_sha256=digest(inputs/'manifest.json'),assignment_sha256=digest(selector_path/'assignment.npz'))
    if any(r[k]!=v for k,v in expected.items()) or r['smoke_only']!=smoke:
        raise ValueError('Selector/data/protocol mismatch')
    data=load_data(labels,'fit')
    with np.load(selector_path/'assignment.npz',allow_pickle=False) as z:
        assigned,accepted=z['horizons'],z['accepted']
    if not np.array_equal(accepted,data['eligible']) or not set(assigned)<=set(cfg['horizons']):
        raise ValueError('Paired starts or horizons differ')
    fit=set(read(inputs/f's{seed}/split.json')['splits']['fit']['session_ids'])
    if not set(data['session_id'])<=fit:raise ValueError('Holdout in actor training')
    return data,assigned,accepted,labels,r


def train(ctx,source,inputs,selector_path,out,cfg,seed,variant,smoke=False):
    from partymimic.experiments.runtime import state_hash,object_hash
    arrays,assigned,accepted,labels,selector_record=training_inputs(source,inputs,selector_path,seed,cfg,smoke)
    data=tensors(arrays);w=cfg['training'];steps=2 if smoke else w['iterations'];bs=8 if smoke else w['batch_size']
    mapped={'D_motion':'D_cf','C_perm_motion':'C_perm_cf'}[variant]
    starts,horizons=schedule(accepted,assigned,mapped,seed,steps,bs)
    out.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(out/'schedule.npz',ids=starts,horizons=horizons,anchor_ids=np.arange(len(accepted)))
    frozen=state_hash({'wm':ctx.wm,'critic':ctx.critic});initial=state_hash({'pi':ctx.pi,'wm':ctx.wm,'critic':ctx.critic})
    initial_actor=state_hash({'pi':ctx.pi})
    with torch.no_grad():reference=ctx.action(data['obs_hist'],data['f']).detach().clone()
    ctx.pi.requires_grad_(True);optimizer=torch.optim.Adam(ctx.pi.parameters(),lr=w['lr'])
    args=copy.deepcopy(ctx.a)
    args.update(experiment_group='D' if variant=='D_motion' else 'C-perm',window_variant=variant,
                motion_conditioned_empirical=True,parent_checkpoint_sha256=ctx.ckpt_hash)
    run=dict(status='running',variant=variant,training_seed=seed,init_sha256=initial,
             parent_checkpoint_sha256=ctx.ckpt_hash,input_manifest_sha256=digest(inputs/'manifest.json'),
             selector_sha256=digest(selector_path/'selector.json'),labels_sha256=digest(labels/'manifest.json'),
             frozen_world_model=True,frozen_critic=True,fit_accepted=int(accepted.sum()),fit_total=len(accepted),
             anchor_rows=len(accepted),anchor_ids_sha256=object_hash(list(range(len(accepted)))),
             training=w,batch_size=bs,dense_computed_horizon=32,new_env_steps=0,actor_weights='live FP32',
             assignment_identifiable=selector_record['assignment_identifiable'],smoke_only=smoke,
             formal_results=False,response_test_accessed=False,gpu=torch.cuda.get_device_name())
    rows=[];started=time.monotonic();atomic_json(out/'run.json',run)
    try:
        for it,(ids,h) in enumerate(zip(starts,horizons),1):
            batch={k:v[torch.as_tensor(ids,device='cuda:0')] for k,v in data.items()}
            scores=ctx.objectives(batch,cfg['horizons']);idx=torch.as_tensor(np.searchsorted(cfg['horizons'],h),device='cuda:0')
            objective=scores.gather(1,idx[:,None]).squeeze(1)
            action=ctx.action(data['obs_hist'],data['f']);drift=((action-reference)*ctx.alpha).square().mean()
            loss=-objective.mean()+w['trust_penalty']*drift/w['trust_scale_rad']**2
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite actor objective')
            optimizer.zero_grad();loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(ctx.pi.parameters(),w['gradient_clip'],error_if_nonfinite=True)
            optimizer.step()
            with torch.no_grad():post=((ctx.action(data['obs_hist'],data['f'])-reference)*ctx.alpha).square().mean().sqrt()
            if not torch.isfinite(post) or post.item()>w['max_action_drift_rad']:
                raise ValueError('Post-update all-fit action drift guard exceeded')
            rows.append(dict(iteration=it,loss=float(loss.detach()),objective=float(objective.detach().mean()),
                             action_drift_rad=float(post),grad_norm=float(norm),assigned_steps=int(h.sum()),
                             computed_steps=len(h)*32,**{f'h{v}_count':int((h==v).sum()) for v in cfg['horizons']}))
            if it%w['log_every']==0 or it==steps:print(f'{variant} {it}/{steps}; all-fit drift={post.item():.6g}',flush=True)
        if state_hash({'wm':ctx.wm,'critic':ctx.critic})!=frozen or state_hash({'pi':ctx.pi})==initial_actor:
            raise ValueError('Frozen modules changed or actor did not update')
        folder=out/f'u{steps:03d}';folder.mkdir()
        args.update(window_iterations=steps)
        torch.save(dict(pi=ctx.pi.state_dict(),pi_live=ctx.pi.state_dict(),wm=ctx.wm.state_dict(),
                        critic=ctx.critic.state_dict(),args=args,iteration=steps,sim_steps=ctx.ck['sim_steps']),folder/'last.pt')
        atomic_json(folder/'args.json',args)
        snapshot=dict(run,status='completed',completed_updates=steps,start_schedule_sha256=object_hash(starts.tolist()),
                      horizon_schedule_sha256=object_hash(horizons.tolist()),computed_steps=steps*bs*32,
                      assigned_steps=int(horizons.sum()),final_all_fit_action_drift_rad=post.item(),checkpoint_sha256=digest(folder/'last.pt'))
        atomic_json(folder/'run.json',snapshot);run['status']='completed'
    finally:
        if run['status']=='running':run['status']='failed_or_interrupted'
        run.update(completed_updates=len(rows),wall_seconds=time.monotonic()-started)
        with (out/'train_metrics.csv').open('w') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]) if rows else ['iteration']);writer.writeheader();writer.writerows(rows)
        atomic_json(out/'run.json',run)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('kind',choices=['selector','train','parent','pairs'])
    for n in ['source','inputs','motions','params','config','out']:p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--selector',type=Path);p.add_argument('--seed',type=int,required=True)
    p.add_argument('--variant',choices=['D_motion','C_perm_motion']);p.add_argument('--smoke',action='store_true')
    a=p.parse_args();cfg=read(a.config);cfg['_config_sha256']=digest(a.config)
    if digest(a.inputs/'manifest.json')!=cfg['input_manifest_sha256']:raise ValueError('Input manifest differs')
    parent=a.inputs/f's{a.seed}/parent.pt';torch.manual_seed(a.seed)
    if a.kind=='selector':selector(a.source,a.inputs,a.motions,a.seed,a.out,cfg,a.smoke)
    elif a.kind=='pairs':
        from ral_motion3h_pairs import build_native_pairs
        build_native_pairs(parent,a.params,a.motions,a.inputs/f's{a.seed}/split.json',a.out,
                           seed=a.seed+7301,**cfg['pairs'])
    elif a.kind=='parent':
        ck=torch.load(parent,map_location='cpu',weights_only=False)
        a.out.mkdir(parents=True,exist_ok=False);shutil.copyfile(parent,a.out/'last.pt')
        atomic_json(a.out/'args.json',ck['args'])
        atomic_json(a.out/'run.json',dict(status='completed',checkpoint_sha256=digest(parent),weights='EMA',new_updates=0))
    else:
        ctx=Context(parent,a.params,a.motions)
        train(ctx,a.source,a.inputs,a.selector,a.out,cfg,a.seed,a.variant,a.smoke)


if __name__=='__main__':main()
