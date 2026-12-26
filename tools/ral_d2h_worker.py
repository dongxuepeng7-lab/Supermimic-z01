"""Short, matched D_v2 continuation with parent-action anchoring on ALL fit states."""
import argparse
import copy
import csv
import time
from pathlib import Path

import numpy as np
import torch

from ral_dv2_worker import Context, tensors, load_data, export_live
from ral_dv2_math import assign_horizons
from ral_eight_hour import atomic_json, digest, read


def verified_fit(inputs, cfg):
    manifest = read(inputs / 'manifest.json')
    if digest(inputs / 'manifest.json') != cfg['input_manifest_sha256']:
        raise ValueError('Input manifest changed')
    for name, h in manifest['files'].items():
        if digest(inputs / name) != h:
            raise ValueError('Input changed: ' + name)
    meta = read(inputs / 'labels/manifest.json')
    selector = read(inputs / 'selector/selector.json')
    source_hash = digest(inputs / 'source_config.json')
    if any(x['config_sha256'] != source_hash for x in (meta, selector)):
        raise ValueError('Original selector/label protocol differs')
    if (meta['smoke_only'] or selector['smoke_only'] or selector['status'] != 'ready'
            or selector['labels_sha256'] != digest(inputs / 'labels/manifest.json')
            or meta['checkpoint_sha256'] != digest(inputs / 'parent.pt')
            or selector['checkpoint_sha256'] != meta['checkpoint_sha256']
            or selector['assignment_sha256'] != digest(inputs / 'selector/fit_assignment.npz')):
        raise ValueError('Unvalidated or mismatched source')
    fit = load_data(inputs / 'labels', 'fit')
    groups = [set(meta['splits'][k]['session_ids']) for k in ('fit', 'cal', 'test')]
    if any(groups[i] & groups[j] for i, j in ((0, 1), (0, 2), (1, 2))):
        raise ValueError('Fit/cal/test session leakage')
    if set(fit['session_id']) != groups[0]:
        raise ValueError('Fit sessions differ')
    h, accept, _ = assign_horizons(selector['model'], fit['features'], selector['model'])
    accept &= fit['eligible']
    with np.load(inputs / 'selector/fit_assignment.npz', allow_pickle=False) as z:
        if not np.array_equal(z['horizons'], h) or not np.array_equal(z['accepted'], accept):
            raise ValueError('Frozen selector assignment differs')
    if (len(fit['f']), int(accept.sum())) != (400, 76):
        raise ValueError('Prespecified eligible case changed')
    return fit, h, accept


def schedule(accepted, assigned, variant, seed, steps, batch_size):
    rng = np.random.default_rng(seed + 201)
    perm = np.random.default_rng(seed + 90201)
    pool = np.flatnonzero(accepted)
    starts, horizons = [], []
    for _ in range(steps):
        ids = rng.choice(pool, batch_size, replace=True)
        h = assigned[ids].copy()
        if variant == 'C_perm_v2':
            h = h[perm.permutation(len(h))]
        elif variant == 'C_fixed16':
            h[:] = 16
        elif variant != 'D_v2':
            raise ValueError('Unknown variant')
        starts.append(ids)
        horizons.append(h)
    return np.asarray(starts), np.asarray(horizons)


def train(ctx, inputs, out, cfg, machine, variant, smoke=False):
    from partymimic.experiments.runtime import state_hash, object_hash
    arrays, assigned, accepted = verified_fit(inputs, cfg)
    data = tensors(arrays)
    w = cfg['training']
    checkpoints = [1, 2] if smoke else cfg['machines'][machine]['checkpoints']
    steps, bs = max(checkpoints), 8 if smoke else w['batch_size']
    starts, horizons = schedule(accepted, assigned, variant, cfg['seed'], steps, bs)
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
    args.update(experiment_group='D' if variant == 'D_v2' else 'C-perm' if variant == 'C_perm_v2' else 'C',
                window_variant=variant, dv2=True, d2h=True, parent_checkpoint_sha256=ctx.ckpt_hash)
    run = dict(status='running', variant=variant, training_seed=cfg['seed'], machine=machine,
               init_sha256=initial, parent_checkpoint_sha256=ctx.ckpt_hash,
               input_manifest_sha256=digest(inputs / 'manifest.json'),
               selector_sha256=digest(inputs / 'selector/selector.json'),
               labels_sha256=digest(inputs / 'labels/manifest.json'),
               frozen_world_model=True, frozen_critic=True,
               fit_accepted=int(accepted.sum()), fit_total=len(accepted), anchor_rows=len(accepted),
               anchor_ids_sha256=object_hash(list(range(len(accepted)))),
               anchor_session_ids=sorted(set(arrays['session_id'].tolist())),
               training=w, batch_size=bs, planned_checkpoints=checkpoints, snapshots={},
               dense_computed_horizon=max(cfg['horizons']), new_env_steps=0,
               actor_weights='live FP32', source_calibration_device='3090',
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
    p.add_argument('kind', choices=['train', 'live'])
    for k in ('inputs', 'config', 'params', 'motions', 'out'):
        p.add_argument('--' + k, type=Path, required=True)
    p.add_argument('--machine', choices=['3090', '5080'], required=True)
    p.add_argument('--variant', choices=['D_v2', 'C_fixed16', 'C_perm_v2'])
    p.add_argument('--smoke', action='store_true')
    a = p.parse_args()
    cfg = read(a.config)
    verified_fit(a.inputs, cfg)
    torch.manual_seed(cfg['seed'])
    ctx = Context(a.inputs / 'parent.pt', a.params, a.motions)
    if a.kind == 'live':
        export_live(ctx, a.out)
    else:
        train(ctx, a.inputs, a.out, cfg, a.machine, a.variant, a.smoke)


if __name__ == '__main__':
    main()
