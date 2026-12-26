"""D9 candidate: native task-aligned labels, cross-fitted selector, matched actor training.

Collector derives from frozen ral_dv2_worker; native restoration and finite-difference
semantics are unchanged. All modifications are additive to preserve old experiments.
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
from ral_dv2_worker import Context, tensors, load_data, export_live
from ral_dv2_math import derivative_labels
from ral_d9_math import select


def fit_direction_ids(jobs, seed, count):
    sessions = sorted({x['session_id'] for x in jobs if x['split'] == 'fit'})
    if not sessions:
        raise ValueError('No fit states for derivative directions')
    by_session = {s:[i for i,j in enumerate(jobs) if j['split']=='fit' and j['session_id']==s] for s in sessions}
    rng = np.random.default_rng(seed + 9801)
    return [int(rng.choice(by_session[sessions[k % len(sessions)]])) for k in range(count)]


def adam_directions(ctx, data, horizons):
    # First Adam ascent step (zero anchor gradient at the parent), measured on fit
    # observations only. Fixed directions are then shared by fit/cal measurements.
    params = {k:v.detach().clone().requires_grad_(True) for k,v in ctx.pi.named_parameters()}
    scores = ctx.objectives(data, horizons, params)
    directions = []
    for i in range(len(horizons)):
        grads = torch.autograd.grad(scores[:,i].mean(), tuple(params.values()),
                                    retain_graph=i+1<len(horizons), allow_unused=True)
        gs = {k:torch.zeros_like(v) if g is None else g.detach() for (k,v),g in zip(params.items(),grads)}
        norm = sum(g.square().sum() for g in gs.values()).sqrt()
        clip = torch.minimum(torch.ones_like(norm), 1 / norm.clamp(min=1e-12))
        d = {k:(g*clip)/(g.abs()*clip+1e-8) for k,g in gs.items()}
        dn = sum(v.square().sum() for v in d.values()).sqrt()
        if not torch.isfinite(dn) or dn < 1e-8:
            raise ValueError('Degenerate fit-derived Adam direction')
        directions.append({k:v/dn for k,v in d.items()})
    return directions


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
    rng=np.random.default_rng(seed+271801);jobs=[]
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
    N=16 if smoke else a['num_envs'];env=TrackingSim(make_sim(ctx.robot),N,ctx.robot,ctx.motion,ctx.mdp,'cuda:0',gamma=a['gamma'],randomize=True,reset_noise=True,fail_reset=a['fail_reset'],div_k=a['div_k'],div_tau=a['div_tau'])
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
        if offset == 0:
            fit_ids = fit_direction_ids(selected, seed, lc['direction_fit_batch'])
            directions[:4] = adam_directions(ctx, {k:v[fit_ids] for k,v in data.items()}, cfg['horizons'])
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
                fit_ids=fit_direction_ids(selected, seed, lc['direction_fit_batch'])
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
    meta=dict(schema_version=1,status='completed',kind='d9_task_aligned_gradient_labels',checkpoint_sha256=ctx.ckpt_hash,
              source_split_sha256=digest(split_path),params_sha256=ctx.ck['args']['parameter_manifest_sha256'],
              motion_hashes=ctx.motion.input_hashes,motion_names=ctx.motion.names,seed=seed,splits=entries,
              config=cfg,config_sha256=cfg['_config_sha256'],gpu=torch.cuda.get_device_name(),actor_precision='FP32',
              num_envs=N,reference_horizon=H,physical_terminal='hard tracking termination; common frozen critic bootstrap at T',
              imagined_terminal='existing soft termination; same frozen critic at each H',
              objective_scope='physical64-step bootstrapped finite objective; not infinite-horizon truth; unbootstrapped returns retained',
              observation_noise=False,randomized_physics=True,window_label_scope='finite sampled parameter directions; not full gradient certification',
              snapshots=batch_records,summaries=summaries,physical_env_transitions=n_phys,wall_seconds=time.time()-started,
              source_modules_sha256=state_hash({'wm':ctx.wm,'critic':ctx.critic,'pi':ctx.pi}),
              direction_file=direction_file.name,direction_sha256=digest(direction_file),direction_design=lc['direction_design'],direction_fit_block_ids=[jobs[i]['block_id'] for i in fit_direction_ids(jobs[:N],seed,lc['direction_fit_batch'])],smoke_only=smoke,formal_results=False,response_test_accessed=False)
    atomic_json(out/'manifest.json',meta)


def fit_selector(labels, out, cfg):
    meta = read(labels / 'manifest.json')
    if meta['smoke_only'] or meta['config_sha256'] != cfg['_config_sha256']:
        raise ValueError('Smoke labels or source protocol mismatch')
    fit, cal = load_data(labels, 'fit'), load_data(labels, 'cal')
    result, assignment = select(fit, cal, cfg['selector'], cfg['horizons'])
    out.mkdir(parents=True, exist_ok=False)
    result.update(labels_sha256=digest(labels/'manifest.json'), config_sha256=cfg['_config_sha256'],
                  checkpoint_sha256=meta['checkpoint_sha256'], smoke_only=False, response_test_accessed=False)
    if assignment is not None:
        np.savez_compressed(out/'fit_assignment.npz', **assignment)
        result['assignment_sha256'] = digest(out/'fit_assignment.npz')
    atomic_json(out/'selector.json', result)
    print(json.dumps({k:result.get(k) for k in ['status','reasons','fit_eligible','fit_histogram','fallback_horizon','fit_oof','calibration']}, indent=2), flush=True)


def training_inputs(ctx, labels, selector, cfg, smoke):
    meta, record = read(labels/'manifest.json'), read(selector/'selector.json')
    if not smoke and (meta['smoke_only'] or record['smoke_only']):
        raise ValueError('Smoke input cannot train experiment')
    if (meta['config_sha256'] != cfg['_config_sha256'] or record['config_sha256'] != cfg['_config_sha256']
            or record['labels_sha256'] != digest(labels/'manifest.json')
            or meta['checkpoint_sha256'] != ctx.ckpt_hash
            or record['checkpoint_sha256'] != ctx.ckpt_hash
            or record['assignment_sha256'] != digest(selector/'fit_assignment.npz')):
        raise ValueError('Frozen training inputs differ')
    groups = [set(meta['splits'][k]['session_ids']) for k in ('fit','cal','test')]
    if any(groups[i] & groups[j] for i,j in [(0,1),(0,2),(1,2)]):
        raise ValueError('Session leakage')
    arrays = load_data(labels, 'fit')
    with np.load(selector/'fit_assignment.npz', allow_pickle=False) as z:
        assigned, accepted = z['horizons'], z['accepted']
    if not np.array_equal(accepted, arrays['eligible']) or not set(assigned) <= set(cfg['horizons']):
        raise ValueError('Unexpected training pool or horizons')
    if not accepted.any():
        raise ValueError('No quality-valid fit starts')
    return arrays, assigned, accepted


def schedule(accepted, assigned, variant, seed, steps, batch_size):
    rng, perm = np.random.default_rng(seed+201), np.random.default_rng(seed+90201)
    pool = np.flatnonzero(accepted)
    starts, horizons = [], []
    for _ in range(steps):
        ids = rng.choice(pool, batch_size, replace=True)
        h = assigned[ids].copy()
        if variant == 'C_perm_cf':
            h = h[perm.permutation(len(h))]
        elif variant.startswith('C_fixed'):
            h[:] = int(variant.removeprefix('C_fixed'))
        elif variant != 'D_cf':
            raise ValueError('Unknown variant')
        starts.append(ids)
        horizons.append(h)
    return np.asarray(starts), np.asarray(horizons)


def train(ctx, inputs, labels, selector, out, cfg, machine, seed, variant, smoke=False):
    from partymimic.experiments.runtime import state_hash, object_hash
    arrays, assigned, accepted = training_inputs(ctx, labels, selector, cfg, smoke)
    if variant in ('D_cf','C_perm_cf') and read(selector/'selector.json')['status'] != 'ready':
        raise ValueError('Adaptive D requires comparative validation; fallback uses verified fixed model')
    data = tensors(arrays)
    w = cfg['training']
    checkpoints = [1, 2] if smoke else [cfg['training']['iterations']]
    steps, bs = max(checkpoints), 8 if smoke else w['batch_size']
    starts, horizons = schedule(accepted, assigned, variant, seed, steps, bs)
    out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(out / 'schedule.npz', ids=starts, horizons=horizons,
                        anchor_ids=np.arange(len(accepted)))
    frozen = state_hash({'wm': ctx.wm, 'critic': ctx.critic})
    initial = state_hash({'pi': ctx.pi, 'wm': ctx.wm, 'critic': ctx.critic})
    initial_actor = state_hash({'pi': ctx.pi})
    # The anchor includes rejected fit states, but never cal/test states.
    # Cached parent outputs are immutable; no extra physics labels are used.
    with torch.no_grad():
        reference = ctx.action(data['obs_hist'], data['f']).detach().clone()
    ctx.pi.requires_grad_(True)
    optimizer = torch.optim.Adam(ctx.pi.parameters(), lr=w['lr'])
    args = copy.deepcopy(ctx.a)
    args.update(experiment_group='D' if variant == 'D_cf' else 'C-perm' if variant == 'C_perm_cf' else 'C',
                window_variant=variant, d9=True, parent_checkpoint_sha256=ctx.ckpt_hash)
    run = dict(status='running', variant=variant, training_seed=seed, machine=machine,
               init_sha256=initial, parent_checkpoint_sha256=ctx.ckpt_hash,
               input_manifest_sha256=digest(inputs / 'manifest.json'),
               selector_sha256=digest(selector / 'selector.json'),
               labels_sha256=digest(labels / 'manifest.json'),
               frozen_world_model=True, frozen_critic=True,
               fit_accepted=int(accepted.sum()), fit_total=len(accepted), anchor_rows=len(accepted),
               anchor_ids_sha256=object_hash(list(range(len(accepted)))),
               anchor_session_ids=sorted(set(arrays['session_id'].tolist())),
               training=w, batch_size=bs, planned_checkpoints=checkpoints, snapshots={}, selector_status=read(selector/'selector.json')['status'],
               dense_computed_horizon=max(cfg['horizons']), new_env_steps=0,
               actor_weights='live FP32', source_calibration_device=machine,
               formal_results=False, response_test_accessed=False, smoke_only=smoke)
    rows = []
    started = time.monotonic()
    atomic_json(out / 'run.json', run)
    try:
        for it, (ids, h) in enumerate(zip(starts, horizons), 1):
            batch = {k: v[torch.as_tensor(ids, device='cuda:0')] for k, v in data.items()}
            scores = ctx.objectives(batch, cfg['horizons'])
            index = torch.as_tensor(np.searchsorted(cfg['horizons'], h), device='cuda:0')
            objective = scores.gather(1, index[:, None]).squeeze(1)
            action = ctx.action(data['obs_hist'], data['f'])
            drift = ((action - reference) * ctx.alpha).square().mean()
            loss = -objective.mean() + w['trust_penalty'] * drift / w['trust_scale_rad']**2
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite actor loss')
            optimizer.zero_grad()
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(ctx.pi.parameters(), w['gradient_clip'], error_if_nonfinite=True)
            optimizer.step()
            # Guard AFTER the update, including the last saved update.
            with torch.no_grad():
                post = ((ctx.action(data['obs_hist'], data['f']) - reference) * ctx.alpha).square().mean().sqrt()
            if not torch.isfinite(post):
                raise FloatingPointError('Nonfinite post-update action drift')
            rows.append(dict(iteration=it, loss=float(loss.detach()), objective=float(objective.detach().mean()),
                             action_drift_rad=float(post), grad_norm=float(norm),
                             assigned_steps=int(h.sum()), computed_steps=len(h) * max(cfg['horizons']),
                             **{f'h{v}_count': int((h == v).sum()) for v in cfg['horizons']}))
            if post.item() > w['max_action_drift_rad']:
                raise ValueError('Common all-fit action-drift guard exceeded')
            if it % w['log_every'] == 0 or it == steps:
                print(f'{variant} {it}/{steps}; all-fit action drift={post.item():.6g} rad', flush=True)
            if it in checkpoints:
                if state_hash({'wm': ctx.wm, 'critic': ctx.critic}) != frozen:
                    raise ValueError('Frozen WM/critic changed')
                if state_hash({'pi': ctx.pi}) == initial_actor:
                    raise ValueError('Actor did not update')
                if any(not torch.isfinite(v).all() for v in ctx.pi.state_dict().values()):
                    raise FloatingPointError('Nonfinite actor state')
                folder = out / f'u{it:03d}'
                folder.mkdir()
                a = dict(args, window_iterations=it)
                torch.save(dict(pi=ctx.pi.state_dict(), pi_live=ctx.pi.state_dict(),
                                wm=ctx.wm.state_dict(), critic=ctx.critic.state_dict(), args=a,
                                iteration=it, sim_steps=ctx.ck['sim_steps']), folder / 'last.pt')
                atomic_json(folder / 'args.json', a)
                snapshot = dict(run, status='completed', snapshots={}, completed_updates=it,
                                start_schedule_sha256=object_hash(starts[:it].tolist()),
                                horizon_schedule_sha256=object_hash(horizons[:it].tolist()),
                                computed_steps=it * bs * max(cfg['horizons']),
                                assigned_steps=int(horizons[:it].sum()),
                                final_all_fit_action_drift_rad=post.item(),
                                checkpoint_sha256=digest(folder / 'last.pt'))
                atomic_json(folder / 'run.json', snapshot)
                run['snapshots'][str(it)] = folder.name
            run['completed_updates'] = it
            atomic_json(out / 'run.json', run)
        run['status'] = 'completed'
    finally:
        if run['status'] == 'running':
            run['status'] = 'interrupted_or_failed'
        run.update(completed_updates=len(rows), wall_seconds=time.monotonic() - started)
        with (out / 'train_metrics.csv').open('w') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ['iteration'])
            writer.writeheader()
            writer.writerows(rows)
        atomic_json(out / 'run.json', run)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('kind', choices=['labels','selector','train','live'])
    for name in ['inputs','params','motions','config','out']:
        p.add_argument('--'+name, type=Path, required=True)
    for name in ['labels','selector']:
        p.add_argument('--'+name, type=Path)
    p.add_argument('--machine', choices=['3090','5080'], required=True)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--variant')
    p.add_argument('--smoke', action='store_true')
    a=p.parse_args();cfg=read(a.config);cfg['_config_sha256']=digest(a.config)
    manifest=read(a.inputs/'manifest.json')
    if digest(a.inputs/'manifest.json')!=cfg['input_manifest_sha256']:
        raise ValueError('Input manifest changed')
    source=manifest['parents'][str(a.seed)]
    for name in ('parent','split'):
        if digest(a.inputs/source[name])!=source[name+'_sha256']:
            raise ValueError('Source input changed: '+name)
    torch.manual_seed(a.seed)
    if a.kind=='selector':
        fit_selector(a.labels,a.out,cfg)
        return
    ctx=Context(a.inputs/source['parent'],a.params,a.motions)
    if a.kind=='labels':
        build_labels(ctx,a.inputs/source['split'],a.out,cfg,a.seed,a.smoke)
    elif a.kind=='live':
        export_live(ctx,a.out)
    else:
        if a.variant not in cfg['variants']:
            raise ValueError('Variant differs')
        train(ctx,a.inputs,a.labels,a.selector,a.out,cfg,a.machine,a.seed,a.variant,a.smoke)


if __name__=='__main__':
    main()

