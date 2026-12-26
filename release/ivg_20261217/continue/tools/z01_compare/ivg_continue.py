"""Frozen push-to-end evaluation. Reuses the previous IV-G policy, plant and event definitions."""

import argparse
import json
import math
import time
from pathlib import Path

import torch
import robustness as core

HERE = Path(__file__).resolve().parent
PLAN = Path("configs/ral/ivg_continue")
OUT = Path("logs/z01_robustness/continue01")
# Second zero-force branch measures replay variation and is never pooled with the primary control.
FORCES = (0, 60, 100, 140, 200, 300, 400, 0)
K, L = len(FORCES), 77
SCHEDULE_SHA = "8b93e7103c18319df1ac9adcf3d15caf3d81706260a77c235ef7b5178961ac3f"
ADAPTER_SHA = "6ee4a592b8cfc65983db024adb567134c097fc4f3bf56b05435ad7c1b85db2d6"
CORE_SHA = "a390f84a4dea24b4c259ac62ae0032734d37948f87add9574bc778ce0bacc96c"
DEV = core.DEV
PULSE = core.PULSE
JOINTS = [
    f"{s}_{j}" for s in core.SIDES for j in ("knee_pitch", "ankle_pitch", "ankle_roll")
]


def identity(args, seed):
    method = args.method
    folder = args.root / f"s{seed}_{'official' if method == 'aligned' else 'B'}"
    actor = core.sha(folder / "policy_10.pt")
    if actor != json.loads((PLAN / "actors.json").read_text())[method][str(seed)]:
        raise ValueError(f"Wrong frozen actor for {method} seed {seed}")
    cfg = json.loads(core.CONFIG.read_text())["inputs"]
    return dict(
        schema="push_to_end_v1",
        method=method,
        seed=seed,
        actor=actor,
        adapter=core.sha(args.adapter) if args.adapter else None,
        script=core.sha(__file__),
        core=core.sha(core.__file__),
        events=core.sha(PLAN / "events.csv"),
        config=core.sha(core.CONFIG),
        params=core.sha(cfg["params"]),
        forces=list(FORCES),
        gpu=torch.cuda.get_device_name(),
        eager=args.eager,
    )


def evaluate(env, events, args, seed):
    out = args.out / args.method
    out.mkdir(exist_ok=True, parents=True)
    path = out / f"continue_{seed}.csv"
    mark = path.with_suffix(".json")
    meta = identity(args, seed)
    if mark.exists():
        prior = json.loads(mark.read_text())
        if core.sha(path) != prior["csv"] or any(
            prior.get(k) != v for k, v in meta.items()
        ):
            raise ValueError("Stale/incompatible run. Choose a fresh --out.")
        print("Verified prior run", seed, flush=True)
        return
    start = time.monotonic()
    print("Starting", args.method, seed, meta["actor"][:12], flush=True)
    torch.manual_seed(0)
    n = K * L
    m, sim = env.motion, env.sim

    def col(key):
        return torch.tensor([e[key] for e in events], device=DEV).repeat(K)

    clips = col("clip")
    frames = m.clip_start[clips]
    ends = m.clip_end[clips]
    td, onset, next_td = col("td"), col("onset"), col("next_td")
    assert bool((onset + PULSE + core.FOLLOW <= ends - frames).all())
    ids = torch.arange(n, device=DEV)
    done, failed = env.done_eval, env.failed_eval
    done.zero_()
    failed.zero_()
    env.reset(ids, frames.clone())
    sim.data.xfrc_applied[:].zero_()
    torch.cuda.synchronize()
    xi = env.xi.clone()
    actor, directory, digest = core.frozen_actor(
        args.root, args.method, seed, env, args.adapter
    )
    assert digest == meta["actor"]
    magnitude = torch.tensor(FORCES, device=DEV).repeat_interleave(L)
    force = torch.stack((col("fx"), col("fy")), 1) * magnitude[:, None]
    masses = sim.model.body_mass[:]
    field = force[:, None, :] * (masses / masses.sum(1, keepdim=True))[:, :, None]
    torch.testing.assert_close(field.sum(1), force, rtol=1e-5, atol=3e-5)
    force_applied = sim.data.xfrc_applied[:, :, :2]
    dofs = env.robot.indexing.joint_v_adr[
        [env.robot.joint_names.index(j) for j in JOINTS]
    ]
    model = sim.mj_model
    jids = [list(model.jnt_dofadr).index(i) for i in dofs.tolist()]
    limits = torch.tensor(
        model.jnt_actfrcrange[jids, 1], device=DEV, dtype=torch.float32
    )
    assert limits.tolist() == [330, 75, 75] * 2 and model.jnt_actfrclimited[jids].all()
    assert model.na == 0 and not env.pipe.stateful and not env.randomize
    assert (
        env.mdp.cfg.term_height == 0.25 and env.mdp.cfg.term_tilt == 0.8 and env.J == 26
    )
    count = lambda: torch.zeros_like(ids)
    steps, pulses, samples, post_count, reason = (
        count(),
        count(),
        count(),
        count(),
        count(),
    )
    impulse = torch.zeros((n, 2), device=DEV)
    sat = torch.zeros((n, len(JOINTS)), device=DEV, dtype=torch.long)
    # All branches inherit the exact unperturbed state and pre-pulse tracking history.
    shared = [
        sim.data.qpos[:],
        sim.data.qvel[:],
        sim.data.qacc_warmstart[:],
        env.a_prev,
        steps,
        done,
        failed,
        reason,
        sat,
        samples,
        *actor.branch_state,
    ]
    held = torch.zeros((n, env.J), device=DEV)
    post_sse = torch.zeros(n, device=DEV, dtype=torch.float64)
    held_sse = torch.zeros_like(post_sse)
    wrong_frame = torch.zeros_like(done)

    def step():
        fork = env.f - frames == onset
        for tensor in shared:
            view = tensor.view(K, L, -1)
            view[1:].copy_(torch.where(fork[:L, None], view[:1], view[1:]))
        alive = ~done
        wrong_frame.logical_or_(
            alive & ((env.f != frames + steps) | (m.clip_id[env.f] != clips))
        )
        held.copy_(torch.where(fork[:, None], env.robot.data.joint_pos, held))
        a = actor()
        pulsing = alive & (steps >= onset) & (steps < onset + PULSE)
        post = alive & (steps >= onset + PULSE)
        in_step = alive & (steps >= td) & (steps < next_td)
        force_applied.copy_(field * pulsing[:, None, None])
        pulses.add_(pulsing)
        samples.add_(in_step * core.DECIMATION)
        env.robot.set_joint_position_target(
            env.default_q + env.xi[:, 1 : 1 + env.J] + env.alpha * a
        )
        for _ in range(core.DECIMATION):
            env.scene.write_data_to_sim()
            sim.step()
            impulse.add_(force_applied.sum(1) * core.PHYSICS_DT)
            actual = sim.data.qfrc_actuator[:, dofs].abs()
            sat.add_(in_step[:, None] & (actual >= limits - 1e-4))
            env.scene.update(core.PHYSICS_DT)
        state = env.state()
        f1 = env.f + 1
        ref = m.q[f1]
        finite = torch.isfinite(sim.data.qpos[:]).all(1) & torch.isfinite(
            sim.data.qvel[:]
        ).all(1)
        bad_height = (m.root_p[f1, 2] - state[0][:, 2]).abs() > 0.25
        bad_tilt = (m.root_R[f1, 2, 2] - state[1][:, 2, 2]).abs() > 0.8
        term = env.mdp.termination(state, f1) | ~finite
        reason.add_(
            torch.where(
                alive & term,
                bad_height.long() + 2 * bad_tilt.long() + 4 * (~finite).long(),
                0,
            )
        )
        post_count.add_(post & finite)
        post_sse.add_(torch.where(post & finite, (state[4] - ref).square().sum(1), 0.0))
        held_sse.add_(torch.where(post & finite, (held - ref).square().sum(1), 0.0))
        steps.add_(alive)
        failed.logical_or_(alive & term)
        done.logical_or_(term | (f1 >= ends))
        env.f.copy_(torch.minimum(f1, ends - 1))
        env.a_prev.copy_(a)
        env.ep_step.add_(1)

    graph = None
    for i in range(int((ends - frames).max())):
        if i == 4 and not args.eager:
            graph, keep = core.capture(env, step)
        if graph is None:
            step()
        else:
            graph.replay()
        if i in (99, 999) or (i + 1) % 3000 == 0:
            print(
                seed,
                i + 1,
                round(time.monotonic() - start, 2),
                "s, active",
                int((~done).sum()),
                flush=True,
            )
        if (i + 1) % 512 == 0 and bool(done.all()):
            break
    torch.cuda.synchronize()
    assert bool(done.all()) and torch.equal(env.xi, xi) and not bool(wrong_frame.any())
    assert bool((failed == (reason > 0)).all()) and not bool((reason >= 4).any())
    assert bool((failed | (frames + steps == ends)).all())
    assert bool((pulses == (steps - onset).clamp(0, PULSE)).all())
    assert bool((post_count == (steps - onset - PULSE).clamp_min(0)).all())
    assert bool((pulses.view(K, L).gt(0) == pulses[:L].gt(0)).all())
    torch.testing.assert_close(
        impulse, force * pulses[:, None] * 0.02, rtol=1e-5, atol=1e-5
    )
    assert core.sha(directory / "policy_10.pt") == digest
    values = [
        x.tolist()
        for x in (
            steps,
            ends - frames,
            pulses,
            post_count,
            reason,
            impulse.norm(dim=1),
            post_sse,
            held_sse,
            samples,
            sat,
        )
    ]
    rows = []
    for i, (
        steps_i,
        total,
        applied,
        post_n,
        why,
        ns,
        err,
        hold,
        step_n,
        limit_n,
    ) in enumerate(zip(*values)):
        branch, idx = divmod(i, L)
        e = events[idx]
        trigger = e["onset"]
        reached = steps_i > trigger
        full = bool(reached and applied == PULSE and steps_i == total and why == 0)
        moving = bool(post_n and err < hold)
        past = trigger + PULSE + core.FOLLOW
        row = dict(
            method=args.method,
            seed=seed,
            branch=branch,
            force_N=FORCES[branch],
            motion=e["motion"],
            support=e["support"],
            onset=trigger,
            total_steps=total,
            steps=steps_i,
            reached=int(reached),
            pulse_frames=applied,
            impulse_Ns=ns,
            post_steps=post_n,
            survived_1s=int(steps_i > past or (steps_i == past and not why)),
            reached_end=int(full),
            beats_hold=int(moving),
            complete=int(full and moving),
            cause=["end", "height", "tilt", "height_and_tilt"][why]
            if not full or moving
            else "hold_guard",
            after_pulse_s=post_n * 0.02,
            planned_after_pulse_s=(total - trigger - PULSE) * 0.02,
            post_sse=err,
            hold_sse=hold,
            rmse_rad=math.sqrt(err / (26 * post_n)) if post_n else "",
            hold_rmse_rad=math.sqrt(hold / (26 * post_n)) if post_n else "",
            substeps=step_n,
        )
        row.update({j + "_sat": x for j, x in zip(JOINTS, limit_n)})
        rows.append(row)
    core.write_rows(path, rows)
    meta.update(
        csv=core.sha(path),
        runtime_s=time.monotonic() - start,
        continuous_reference_checked=True,
    )
    tmp = mark.with_suffix(".tmp")
    tmp.write_text(json.dumps(meta, indent=2))
    tmp.replace(mark)
    print(
        "Done",
        seed,
        round(meta["runtime_s"], 2),
        "s, reached",
        sum(x["reached"] for x in rows[:L]),
        "completed",
        [sum(x["complete"] for x in rows[j : j + L]) for j in range(0, n, L)],
        flush=True,
    )


@torch.no_grad()
def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--method", choices=("B", "aligned"), default="B")
    cli.add_argument(
        "--root",
        type=Path,
        default=Path("logs/z01_compare/received/5663d34e657a391a/train"),
    )
    cli.add_argument("--adapter", type=Path)
    cli.add_argument(
        "--seeds", type=int, nargs="+", choices=core.SEEDS, default=core.SEEDS
    )
    cli.add_argument("--out", type=Path, default=OUT)
    cli.add_argument("--eager", action="store_true")
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    if (
        core.sha(PLAN / "events.csv") != SCHEDULE_SHA
        or core.sha(core.__file__) != CORE_SHA
    ):
        raise ValueError("Mismatched IV-G evaluator or schedule")
    if args.method == "aligned" and (
        not args.adapter or core.sha(args.adapter) != ADAPTER_SHA
    ):
        raise ValueError("Expected the verified IV-G aligned adapter")
    for seed in args.seeds:
        identity(args, seed)
    torch.set_num_threads(3)
    core.N = L * K
    env, _, events = core.init_env(PLAN)
    assert len(events) == L
    for seed in args.seeds:
        evaluate(env, events, args, seed)


if __name__ == "__main__":
    main()
