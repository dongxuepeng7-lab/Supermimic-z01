"""D_v2 native task-derivative calibration and matched frozen-C actor branches.

The old source modules/protocols remain unchanged. This is an empirical,
finite-direction development study, never a certified policy-gradient bound.
"""
import argparse
import copy
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from ral_eight_hour import atomic_json, digest, read
from ral_dv2_math import derivative_labels, fit_ridge, assign_horizons, calibrate_selector


class Context:
    def __init__(self, checkpoint, params, motions):
        from partymimic.experiments.cli import load_context
        from partymimic.networks import Policy, Critic, policy_kwargs
        from partymimic.mdp import inv_dim
        import partymimic.networks as networks
        import partymimic.rotations as rotations
        rotations.ELEMENTWISE = True
        networks.RunningNorm.no_sync = True
        self.ck, self.robot, self.layout, self.wm, self.motion, self.mdp = load_context(checkpoint, params, motions, 'cuda:0')
        self.a = copy.deepcopy(self.ck['args'])
        if self.a['experiment_group'] != 'C' or self.a['wm_amp'] != 'none':
            raise ValueError('Requires the prespecified FP32 C parent')
        # All D_v2 actors, critics, calibration and parent controls use FP32.
        networks.AMP_DTYPE = None
        self.a['amp'] = 'none'
        self.a['parameter_manifest'] = str(params)
        self.a['motion_dir'] = str(motions)
        self.device = 'cuda:0'
        a = self.a
        widths = lambda k: tuple(map(int, a[k].split(',')))
        self.pi = Policy(self.mdp.obs_dim, self.motion.goal_dim(a['goal_frames']), self.robot.num_joints,
                         hist=a['hist'], enc_hidden=widths('enc_hidden'), dec_hidden=widths('dec_hidden'),
                         **policy_kwargs(a, self.robot)).to(self.device)
        self.pi.load_state_dict(self.ck.get('pi_live', self.ck['pi']))
        self.critic = Critic(inv_dim(self.robot.num_joints) + self.mdp.critic_extra + self.motion.goal_dim(a['goal_frames'])).to(self.device)
        self.critic.load_state_dict(self.ck['critic'])
        for m in [self.wm, self.pi, self.critic]: m.eval(); m.requires_grad_(False)
        self.alpha = torch.tensor(self.robot.action_scale_list(), device=self.device)
        torch.backends.cuda.matmul.allow_tf32 = False
        self.ckpt_hash = digest(checkpoint)

    def value(self, state, f, xi):
        return self.critic(torch.cat((self.mdp.critic_features(state, f, self.layout.normalize(xi)), self.motion.goal(f, self.a['goal_frames'])), -1))

    def reward(self, state, f, action, previous):
        return self.mdp.reward(state, f, action, previous, w_contact=self.a['contact_reward'],
                               w_joint_velocity=self.a['joint_velocity_penalty'], velocity_margin=self.a['joint_velocity_margin'])

    def action(self, hist, f, params=None):
        args = (hist, self.motion.goal(f, self.a['goal_frames']))
        out = self.pi(*args) if params is None else torch.func.functional_call(self.pi, params, args)
        return out.clamp(-20, 20)

    def objectives(self, data, horizons, params=None):
        from partymimic.mdp import unflatten_state
        S, previous, f, hist, xi = unflatten_state(data['s']), data['a_prev'], data['f'], data['obs_hist'], data['xi']
        total = torch.zeros(len(f), device=f.device)
        alive = torch.ones_like(total)
        results = []
        xi_n = self.layout.normalize(xi)
        for t in range(max(horizons)):
            action = self.action(hist, f, params)
            S = self.wm.step(S, action, previous, xi_n)
            f = f + 1
            total = total + self.a['gamma']**t * alive * self.reward(S, f, action, previous)
            alive = alive * (1 - self.mdp.soft_termination(S, f))
            if t + 1 in horizons:
                results.append(total + self.a['gamma']**(t+1) * alive * self.value(S, f, xi))
            hist = torch.cat((hist[:, 1:], self.mdp.obs(S, action, xi, f).unsqueeze(1)), 1)
            previous = action
        return torch.stack(results, -1)

    @torch.no_grad()
    def features(self, data):
        from partymimic.mdp import unflatten_state
        p, R, v, w, q, qd = S = unflatten_state(data['s'])
        bp, _, bv, _ = self.mdp.kin.forward(*S)
        f = data['f']; clips = self.motion.clip_id[f]
        phase = (f - self.motion.clip_start[clips]).float() / (self.motion.clip_end[clips] - self.motion.clip_start[clips]).clamp(min=1)
        act = self.action(data['obs_hist'], f)
        margin = torch.minimum(q - self.mdp.kin.q_lo, self.mdp.kin.q_hi - q).min(-1).values
        # No future physics/contact labels enter these current-state features.
        return torch.cat((p[:, 2:3], R[:, 2, :], v, w,
                          qd.square().mean(-1, keepdim=True).sqrt(),
                          bp[:, self.mdp.feet, 2], bv[:, self.mdp.feet, 2],
                          ((act-data['a_prev'])*self.alpha).square().mean(-1,keepdim=True).sqrt(),
                          margin[:, None], torch.sin(2*math.pi*phase)[:,None], torch.cos(2*math.pi*phase)[:,None]), -1)


def tensors(arrays, device='cuda:0'):
    return {k: torch.as_tensor(arrays[k], device=device, dtype=torch.long if k=='f' else torch.float32)
            for k in ('s','a_prev','xi','f','obs_hist')}


def build_labels(ctx, split_path, out, cfg, seed, smoke=False):
    from partymimic.env import TrackingSim, make_sim
    from partymimic.experiments.native_pairs import NativeStepper, integration_snapshot, restore
    from partymimic.mdp import flatten_state, unflatten_state
    from partymimic.experiments.runtime import state_hash
    lc=cfg['labels'];H=lc['reference_horizon'];a=ctx.a
    split=read(split_path)
    if digest(split_path)!=ctx.ck['args']['response_manifest_sha256'] or split['motion_hashes']!=ctx.motion.input_hashes:
        raise ValueError('Source split/checkpoint/motions differ')
    groups={k:set(split['splits'][k]['session_ids']) for k in ('fit','cal','test')}
    if any(groups[x]&groups[y] for x,y in [('fit','cal'),('fit','test'),('cal','test')]):raise ValueError('Session leakage')
    rng=np.random.default_rng(seed+1701);jobs=[]
    for i,name in enumerate(ctx.motion.names):
        session=name.split('__seg')[0]
        part=next((k for k in ['fit','cal'] if session in groups[k]),None)
        if part is None:continue
        low=int(ctx.motion.clip_start[i]);high=int(ctx.motion.clip_end[i])-lc['pre_roll']-H-2
        if high<=low:raise ValueError('Reference clip too short')
        for j in range(lc['blocks_per_clip']):jobs.append(dict(split=part,session_id=session,block_id=f'{name}:{j}',frame=int(rng.integers(low,high))))
    if smoke:
        # Small correctness probe only; never admitted as experiment data.
        jobs=[next(j for j in jobs if j['split']==part) for part in ('fit','cal')]
    out.mkdir(parents=True,exist_ok=False);started=time.time()
    N=a['num_envs'];env=TrackingSim(make_sim(ctx.robot),N,ctx.robot,ctx.motion,ctx.mdp,'cuda:0',gamma=a['gamma'],randomize=True,reset_noise=True,fail_reset=a['fail_reset'],div_k=a['div_k'],div_tau=a['div_tau'])
    if env.pipe.stateful or env.push_enabled or ctx.robot.has_action_delay:raise ValueError('Unsupported stateful sensors/actuators or pushes')
    step=NativeStepper(env);ids=torch.arange(N,device='cuda:0');directions=[]
    gen=torch.Generator(device='cuda:0').manual_seed(seed+6701)
    base={k:v.detach() for k,v in ctx.pi.named_parameters()}
    for _ in range(lc['directions']):
        direction={k:torch.randn(v.shape,device=v.device,generator=gen) for k,v in base.items()}
        norm=sum(v.square().sum() for v in direction.values()).sqrt()
        directions.append({k:v/norm for k,v in direction.items()})
    buckets={k:[] for k in ('fit','cal')};n_phys=3*N;batch_records=[];direction_scales=[]
    for offset in range(0,len(jobs),N):
        selected=jobs[offset:offset+N];padded=selected+[selected[0]]*(N-len(selected));M=len(selected)
        frames=torch.tensor([x['frame'] for x in padded],device='cuda:0')
        with torch.no_grad():
            env.reset(ids,frames);hist=ctx.mdp.obs(env.state(),env.a_prev,env.xi,env.f)[:,None].repeat(1,a['hist'],1)
            for _ in range(lc['pre_roll']):
                act=ctx.action(hist,env.f);state=unflatten_state(step(act));env.a_prev.copy_(act);env.f.add_(1)
                hist=torch.cat((hist[:,1:],ctx.mdp.obs(state,act,env.xi,env.f)[:,None]),1)
            data=dict(s=flatten_state(env.state()).clone(),a_prev=env.a_prev.clone(),xi=env.xi.clone(),f=env.f.clone(),obs_hist=hist.clone())
            snap=integration_snapshot(env);terminated=ctx.mdp.termination(unflatten_state(data['s']),data['f']).cpu().numpy()
            features=ctx.features(data).cpu().numpy()
        n_phys+=N*lc['pre_roll']
        def physical(params):
            nonlocal n_phys
            with torch.no_grad():
                restore(snap)
                hist=data['obs_hist'].clone();previous=data['a_prev'].clone();f=data['f'].clone()
                # Explicit variables, not env bookkeeping, carry the same history
                # in every branch. The native step owns physics only.
                total=torch.zeros(N,device='cuda:0');alive=torch.ones_like(total)
                for t in range(H):
                    action=ctx.action(hist,f,params);S=unflatten_state(step(action));f=f+1
                    total+=a['gamma']**t*alive*ctx.reward(S,f,action,previous)
                    alive*=1-ctx.mdp.termination(S,f).float()
                    hist=torch.cat((hist[:,1:],ctx.mdp.obs(S,action,data['xi'],f)[:,None]),1);previous=action
                boot=a['gamma']**H*alive*ctx.value(S,f,data['xi'])
                n_phys+=N*H
                return torch.stack((total+boot,total),-1).cpu().numpy()
        reference0=physical(base);reference1=physical(base)
        actual=np.zeros((M,lc['directions'],3,2),dtype=np.float64)
        raw_returns=np.zeros_like(actual)
        model=np.zeros((M,lc['directions'],len(cfg['horizons'])),dtype=np.float64)
        scales=[];jvp_fd=[]
        for di,direction in enumerate(directions):
            # Normalize parameter direction by its initial joint-target RMS effect.
            zero=torch.zeros((),device='cuda:0')
            if offset==0:
                fit_ids=[i for i,j in enumerate(selected) if j['split']=='fit'][:64]
                if not fit_ids:raise ValueError('Need fit starts to normalize perturbation directions')
                small={k:v[fit_ids] for k,v in data.items()}
                def action_fn(t):return ctx.action(small['obs_hist'],small['f'],{k:base[k]+t*direction[k] for k in base})*ctx.alpha
                _,da=torch.autograd.functional.jvp(action_fn,zero,torch.ones_like(zero))
                scale=float(da.square().mean().sqrt())
                if not math.isfinite(scale) or scale<1e-8:raise ValueError('Degenerate policy direction')
                direction={k:v/scale for k,v in direction.items()}
                directions[di]=direction;direction_scales.append(scale)
            scales.append(direction_scales[di])
            for ri,eps in enumerate([lc['epsilons_rad'][0],lc['epsilons_rad'][0],lc['epsilons_rad'][1]]):
                for si,sign in enumerate([1,-1]):
                    values=physical({k:base[k]+sign*eps*direction[k] for k in base})
                    actual[:,di,ri,si]=values[:M,0];raw_returns[:,di,ri,si]=values[:M,1]
            for begin in range(0,M,lc['imag_batch']):
                batch={k:v[begin:min(begin+lc['imag_batch'],M)] for k,v in data.items()}
                def fn(t):return ctx.objectives(batch,cfg['horizons'],{k:base[k]+t*direction[k] for k in base})
                _,jac=torch.autograd.functional.jvp(fn,zero,torch.ones_like(zero))
                model[begin:begin+len(jac),di]=jac.detach().cpu().numpy()
                if smoke and begin==0:
                    # Finite-amplitude sanity check on the differentiable graph.
                    with torch.no_grad():fd=(fn(zero+1e-3)-fn(zero-1e-3))/(2e-3)
                    rel=float((jac-fd).square().mean().sqrt()/fd.square().mean().sqrt().clamp(min=1e-5))
                    jvp_fd.append(rel)
                del jac
            print(f'labels batch {offset//N} direction {di+1}/{lc["directions"]}; rows {M}',flush=True)
        quality=derivative_labels(actual,lc['epsilons_rad'],model,terminated[:M],cfg['quality'])
        with torch.no_grad():v0=ctx.value(unflatten_state(data['s']),data['f'],data['xi']).cpu().numpy()
        arrays={k:v[:M].cpu().numpy() for k,v in data.items()}
        arrays.update(features=features[:M],physical_returns=actual,physical_unbootstrapped_returns=raw_returns,
                      model_derivatives=model,terminated_at_start=terminated[:M],baseline_return=reference0[:M,0],
                      baseline_unbootstrapped_return=reference0[:M,1],baseline_repeat_difference=reference0[:M,0]-reference1[:M,0],
                      critic_value=v0[:M],**quality)
        for k,v in arrays.items():
            if v.dtype.kind in 'fiu' and not np.isfinite(v).all():raise FloatingPointError('Nonfinite label field '+k)
        for i,job in enumerate(selected):buckets[job['split']].append(dict(**{k:v[i] for k,v in arrays.items()},session_id=job['session_id'],block_id=job['block_id']))
        np.savez_compressed(out/f'integration_{offset//N:03d}.npz',**{k:v.cpu().numpy() for k,(_,v) in snap.items()},xi=data['xi'].cpu().numpy(),f=data['f'].cpu().numpy(),a_prev=data['a_prev'].cpu().numpy(),obs_hist=data['obs_hist'].cpu().numpy())
        batch_records.append(dict(valid_rows=M,direction_initial_action_rms=scales,jvp_fd_relative_errors_smoke_only=jvp_fd))
        if smoke and (not jvp_fd or max(jvp_fd)>.25):raise ValueError('Imagined AD/FD smoke discrepancy; do not promote')
    entries={};summaries={}
    for part,rows in buckets.items():
        arrays={k:np.asarray([r[k] for r in rows]) for k in rows[0]}
        path=out/f'{part}.npz';np.savez_compressed(path,**arrays)
        entries[part]=dict(file=path.name,sha256=digest(path),blocks=len(rows),session_ids=sorted(set(arrays['session_id'])))
        summaries[part]=dict(blocks=len(rows),eligible=int(arrays['eligible'].sum()),eligible_fraction=float(arrays['eligible'].mean()),
                             baseline_repeat_abs_max=float(np.abs(arrays['baseline_repeat_difference']).max()),
                             critic_bootstrapped_bellman_residual_mean=float((arrays['baseline_return']-arrays['critic_value']).mean()))
    entries['test']=dict(session_ids=sorted(groups['test']),status='locked_not_generated')
    direction_file=out/'directions.pt';torch.save(directions,direction_file)
    meta=dict(schema_version=1,status='completed',kind='dv2_task_gradient_labels',checkpoint_sha256=ctx.ckpt_hash,
              source_split_sha256=digest(split_path),params_sha256=ctx.ck['args']['parameter_manifest_sha256'],
              motion_hashes=ctx.motion.input_hashes,motion_names=ctx.motion.names,seed=seed,splits=entries,
              config=cfg,config_sha256=cfg['_config_sha256'],gpu=torch.cuda.get_device_name(),actor_precision='FP32',
              num_envs=N,reference_horizon=H,physical_terminal='hard tracking termination; common frozen critic bootstrap at T',
              imagined_terminal='existing soft termination; same frozen critic at each H',
              objective_scope='physical64-step bootstrapped finite objective; not infinite-horizon truth; unbootstrapped returns retained',
              observation_noise=False,randomized_physics=True,window_label_scope='finite sampled parameter directions; not full gradient certification',
              snapshots=batch_records,summaries=summaries,physical_env_transitions=n_phys,wall_seconds=time.time()-started,
              source_modules_sha256=state_hash({'wm':ctx.wm,'critic':ctx.critic,'pi':ctx.pi}),
              direction_file=direction_file.name,direction_sha256=digest(direction_file),smoke_only=smoke,formal_results=False,response_test_accessed=False)
    atomic_json(out/'manifest.json',meta)


def load_data(folder,part):
    meta=read(folder/'manifest.json');entry=meta['splits'][part];path=folder/entry['file']
    if digest(path)!=entry['sha256']:raise ValueError('Labels changed')
    with np.load(path,allow_pickle=False) as z:return {k:z[k] for k in z.files}


def fit_selector(folder,out,cfg):
    meta=read(folder/'manifest.json')
    if meta['smoke_only']:raise ValueError('Smoke labels cannot fit experimental selector')
    if meta['config_sha256']!=cfg['_config_sha256']:raise ValueError('Label configuration differs')
    fit=load_data(folder,'fit');cal=load_data(folder,'cal')
    if set(fit['session_id'])&set(cal['session_id']):raise ValueError('Fit/cal leakage')
    out.mkdir(parents=True,exist_ok=False)
    try:model=fit_ridge(fit['features'],fit['risk'],fit['eligible'],fit['session_id'],cfg['selector']['ridge'])
    except ValueError as e:
        atomic_json(out/'selector.json',dict(status='blocked_insufficient_fit',reason=str(e),labels_sha256=digest(folder/'manifest.json'),smoke_only=False));return
    model.update(cfg['selector'],horizons=cfg['horizons'])
    cal_report=calibrate_selector(model,cal,model)
    h,accept,pred=assign_horizons(model,fit['features'],model)
    accept &= fit['eligible']
    counts={str(v):int(((h==v)&accept).sum()) for v in cfg['horizons']}
    diverse=sum(n>=cfg['selector']['min_fit_horizon_blocks'] for n in counts.values())>=2
    reasons=list(cal_report['reasons'])
    if accept.sum()<cfg['selector']['min_fit_accepted']:reasons.append('insufficient_fit_starts')
    if not diverse:reasons.append('degenerate_fit_assignment')
    weights={v:float(n/max(accept.sum(),1)) for v,n in counts.items()}
    record=dict(status='ready' if not reasons else 'blocked_selector_validation',reasons=reasons,
                model=model,calibration=cal_report,fit_histogram=counts,fit_horizon_fractions=weights,
                fit_accepted=int(accept.sum()),fit_total=len(accept),fit_coverage=float(accept.mean()),
                labels_sha256=digest(folder/'manifest.json'),checkpoint_sha256=meta['checkpoint_sha256'],
                config_sha256=cfg['_config_sha256'],selection_fit_only=True,original_certified_D=False,
                formal_results=False,response_test_accessed=False,smoke_only=False)
    atomic_json(out/'selector.json',record)
    np.savez_compressed(out/'fit_assignment.npz',horizons=h,accepted=accept,predicted_risk=pred)
    record['assignment_sha256']=digest(out/'fit_assignment.npz');atomic_json(out/'selector.json',record)
    print(json.dumps({k:record[k] for k in ['status','reasons','fit_accepted','fit_histogram','calibration']},indent=2),flush=True)


def train_actor(ctx,labels,selector,out,cfg,seed,variant,smoke=False):
    from partymimic.experiments.runtime import state_hash, object_hash
    meta=read(labels/'manifest.json');record=read(selector/'selector.json')
    if not smoke:
        if meta['smoke_only'] or record['status']!='ready':raise ValueError('Validated development selector required')
        if meta['config_sha256']!=cfg['_config_sha256'] or record['config_sha256']!=cfg['_config_sha256']:raise ValueError('Training/selector configuration differs')
        if digest(labels/'manifest.json')!=record['labels_sha256'] or meta['checkpoint_sha256']!=ctx.ckpt_hash:raise ValueError('Label/parent mismatch')
        if digest(selector/'fit_assignment.npz')!=record['assignment_sha256']:raise ValueError('Assignment changed')
    arrays=load_data(labels,'fit');data=tensors(arrays)
    with np.load(selector/'fit_assignment.npz',allow_pickle=False) as z:assigned=z['horizons'];accepted=z['accepted']
    pool=np.flatnonzero(accepted)
    if not len(pool):raise ValueError('No accepted starts')
    out.mkdir(parents=True,exist_ok=False);a=copy.deepcopy(ctx.a);w=cfg['training']
    a.update(experiment_group='D' if variant=='D_v2' else 'C-perm' if variant=='C_perm_v2' else 'C',window_variant=variant,window_iterations=w['iterations'],dv2=True)
    frozen=state_hash({'wm':ctx.wm,'critic':ctx.critic});initial=state_hash({'pi':ctx.pi,'wm':ctx.wm,'critic':ctx.critic})
    pi0=copy.deepcopy(ctx.pi).requires_grad_(False);ctx.pi.requires_grad_(True)
    optimizer=torch.optim.Adam(ctx.pi.parameters(),lr=w['lr']);rng=np.random.default_rng(seed+201);perm=np.random.default_rng(seed+90201)
    rows=[];schedule=[];horizon_schedule=[];started=time.time();status='running'
    atomic_json(out/'args.json',a)
    run=dict(status=status,variant=variant,training_seed=seed,parent_checkpoint_sha256=ctx.ckpt_hash,init_sha256=initial,
             frozen_world_model=True,frozen_critic=True,selector_sha256=digest(selector/'selector.json'),
             labels_sha256=digest(labels/'manifest.json'),fit_accepted=len(pool),fit_total=len(accepted),
             candidate_horizons=cfg['horizons'],iterations=w['iterations'],lr=w['lr'],batch_size=w['batch_size'],
             dense_computed_horizon=max(cfg['horizons']),trust_penalty=w['trust_penalty'],trust_scale_rad=w['trust_scale_rad'],
             new_env_steps=0,actor_weights='live FP32',formal_results=False,response_test_accessed=False,smoke_only=smoke)
    try:
        for it in range(w['iterations']):
            ids=rng.choice(pool,w['batch_size'],replace=True);h=assigned[ids].copy()
            if variant=='C_perm_v2':h=h[perm.permutation(len(h))]
            if variant.startswith('C_fixed'):h[:]=int(variant.removeprefix('C_fixed'))
            batch={k:v[torch.as_tensor(ids,device='cuda:0')] for k,v in data.items()}
            scores=ctx.objectives(batch,cfg['horizons']);index=torch.as_tensor(np.searchsorted(cfg['horizons'],h),device='cuda:0')
            objective=scores.gather(1,index[:,None]).squeeze(1)
            action=ctx.action(batch['obs_hist'],batch['f'])
            with torch.no_grad():reference=pi0(batch['obs_hist'],ctx.motion.goal(batch['f'],a['goal_frames'])).clamp(-20,20)
            drift=((action-reference)*ctx.alpha).square().mean()
            loss=-objective.mean()+w['trust_penalty']*drift/w['trust_scale_rad']**2
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite actor loss')
            optimizer.zero_grad();loss.backward();norm=torch.nn.utils.clip_grad_norm_(ctx.pi.parameters(),1,error_if_nonfinite=True);optimizer.step()
            rows.append(dict(iteration=it+1,loss=float(loss.detach()),objective=float(objective.detach().mean()),
                             action_drift_rad=float(drift.detach().sqrt()),grad_norm=float(norm),assigned_steps=int(h.sum()),computed_steps=len(h)*max(cfg['horizons']),
                             **{f'h{v}_count':int((h==v).sum()) for v in cfg['horizons']}))
            schedule.append(ids.tolist());horizon_schedule.append(h.tolist())
            if (it+1)%w['log_every']==0:print(f'{variant} update {it+1}/{w["iterations"]} drift {rows[-1]["action_drift_rad"]:.6g} rad',flush=True)
            if rows[-1]['action_drift_rad']>w['max_action_drift_rad']:raise ValueError('Common trust-region guard exceeded; incomplete branch retained')
        if state_hash({'wm':ctx.wm,'critic':ctx.critic})!=frozen:raise ValueError('Frozen modules changed')
        if any(not torch.isfinite(p).all() for p in ctx.pi.parameters()):raise FloatingPointError('Nonfinite actor weights')
        ck=dict(pi=ctx.pi.state_dict(),pi_live=ctx.pi.state_dict(),wm=ctx.wm.state_dict(),critic=ctx.critic.state_dict(),args=a,iteration=w['iterations'],sim_steps=ctx.ck['sim_steps'])
        torch.save(ck,out/'last.pt');status='completed'
    finally:
        if rows:
            with (out/'train_metrics.csv').open('w') as f:
                writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        np.savez_compressed(out/'schedule.npz',ids=np.asarray(schedule),horizons=np.asarray(horizon_schedule))
        run.update(status=status if status=='completed' else 'interrupted_or_failed',completed_updates=len(rows),
                   start_schedule_sha256=object_hash(schedule),horizon_schedule_sha256=object_hash(horizon_schedule),
                   assigned_steps=sum(x['assigned_steps'] for x in rows),computed_steps=sum(x['computed_steps'] for x in rows),
                   wall_seconds=time.time()-started)
        if (out/'last.pt').is_file():run['checkpoint_sha256']=digest(out/'last.pt')
        atomic_json(out/'run.json',run)


def export_live(ctx,out):
    out.mkdir(parents=True,exist_ok=False)
    ck=dict(ctx.ck);ck['pi']=copy.deepcopy(ck['pi_live']);ck['args']=ctx.a
    torch.save(ck,out/'last.pt');atomic_json(out/'args.json',ctx.a)
    atomic_json(out/'run.json',dict(status='completed',parent_checkpoint_sha256=ctx.ckpt_hash,
                                  checkpoint_sha256=digest(out/'last.pt'),actor_weights='live FP32',new_updates=0,formal_results=False))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('kind',choices=['labels','selector','train','live'])
    for name in ['checkpoint','params','motions','config','out']:p.add_argument('--'+name,type=Path,required=True)
    for name in ['split','labels','selector']:p.add_argument('--'+name,type=Path)
    p.add_argument('--seed',type=int,required=True);p.add_argument('--variant');p.add_argument('--smoke',action='store_true')
    a=p.parse_args();cfg=read(a.config);cfg['_config_sha256']=digest(a.config)
    torch.manual_seed(a.seed)
    if a.kind=='selector':fit_selector(a.labels,a.out,cfg);return
    ctx=Context(a.checkpoint,a.params,a.motions)
    if a.kind=='labels':build_labels(ctx,a.split,a.out,cfg,a.seed,a.smoke)
    elif a.kind=='train':
        if a.variant not in cfg['variants']:raise ValueError('Unknown variant')
        train_actor(ctx,a.labels,a.selector,a.out,cfg,a.seed,a.variant,a.smoke)
    else:export_live(ctx,a.out)


if __name__=='__main__':main()
