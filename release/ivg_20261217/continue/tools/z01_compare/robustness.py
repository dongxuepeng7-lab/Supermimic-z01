"""Frozen Z01 evaluation. Run from repo root. No training, parameter fitting, or online adaptation."""

import argparse
import csv
import hashlib
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import torch
import warp as wp
from mjlab.managers.event_manager import RecomputeLevel, requires_model_fields
from mjlab.sim.sim_data import TorchArray

import partymimic.networks as networks
from partymimic.dr import XiLayout
from partymimic.env import DECIMATION, PHYSICS_DT, TrackingSim, make_sim
from partymimic.experiments.parameters import parameterized_robot
from partymimic.kinematics import Kinematics
from partymimic.mdp import MDP
from partymimic.motion import MotionLib
from partymimic.networks import Policy, policy_kwargs
from partymimic.robot import get_robot

DEV = "cuda:0"
CONFIG = Path("configs/ral/z01_supermimic_comparison_v1.json")
C = 163
SEEDS = list(range(23001, 23006))
SIDES = ["left", "right"]
LEGS = [
    f"{side}_{part}_link"
    for side in SIDES
    for part in (
        "hip_pitch",
        "hip_roll",
        "hip_yaw",
        "knee_pitch",
        "ankle_pitch",
        "ankle_roll",
    )
]
TORSO = "waist_pitch_link"
FORCES = [0, 60, 100, 140]
LOADS = [0, 0, 15, 30]
PULSE, FOLLOW = 5, 50  # 20 ms control frames
N = C * 4


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_rows(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def burst_events(m, robot):
    """First reference stance with a complete step, full pulse and one second of follow-up."""
    m.set_ref_contact(
        [robot.tracked_bodies.index(f"{s}_ankle_roll_link") for s in SIDES]
    )
    contact = m.ref_contact.cpu().numpy().astype(bool)
    velocity = m.root_v[:, :2].cpu().numpy()
    events = []
    for clip, (name, start, length) in enumerate(
        zip(m.names, m.clip_start.tolist(), m.clip_len.tolist())
    ):
        if not name.startswith(("walk", "run", "sprint")):
            continue
        mask = contact[start : start + length]
        candidates = []
        for foot in range(2):
            edges = np.diff(mask[:, foot].astype(int))
            other = np.flatnonzero(np.diff(mask[:, 1 - foot].astype(int)) == 1) + 1
            ends = np.flatnonzero(edges == -1) + 1
            for td in np.flatnonzero(edges == 1) + 1:
                if td < 25 or not (ends > td).any() or not (other > td).any():
                    continue
                release = int(ends[ends > td][0])
                next_td = int(other[other > td][0])
                onset = (int(td) + release) // 2
                if not (
                    8 <= next_td - td <= 40
                    and onset + PULSE <= min(next_td, release)
                    and onset + PULSE + FOLLOW < length
                    and not mask[onset, 1 - foot]
                ):
                    continue
                v = velocity[start + onset - 5 : start + onset + 6].mean(0)
                speed = float(np.linalg.norm(v))
                if speed < 0.5:
                    continue
                candidates.append(
                    dict(
                        clip=clip,
                        motion=name,
                        support=SIDES[foot],
                        td=int(td),
                        toe_off=release,
                        next_td=next_td,
                        onset=onset,
                        speed=speed,
                        fx=float(-v[1] / speed),
                        fy=float(v[0] / speed),
                    )
                )
                break
        if candidates:
            events.append(min(candidates, key=lambda e: e["onset"]))
    if not events:
        raise RuntimeError("No gait events")
    return events


def frozen_actor(root, method, seed, env, adapter):
    directory = root / f"s{seed}_{'B' if method == 'B' else 'official'}"
    path = directory / "policy_10.pt"
    meta = json.loads((directory / "trial.json").read_text())
    if meta["seed"] != seed or meta["method"] != ("B" if method == "B" else "official"):
        raise ValueError("trial identity")
    digest = sha(path)
    if digest != json.loads((directory / "complete.json").read_text())[path.name]:
        raise ValueError("checkpoint SHA-256")
    if (
        json.loads((directory / "checkpoints.json").read_text())["points"][-1][
            "sim_steps"
        ]
        != 12865536
    ):
        raise ValueError("wrong budget")
    ck = torch.load(path, map_location=DEV, weights_only=True)
    if method != "B":
        if adapter is None:
            raise ValueError(
                "Aligned SuperMimic requires its own verified inference adapter"
            )
        legacy = Path(
            f"logs/z01_compare/received/5663d34e657a391a/train/s{seed}_official/complete.json"
        )
        if legacy.exists() and digest == json.loads(legacy.read_text())[path.name]:
            raise ValueError("Unaligned legacy checkpoint")
        spec = importlib.util.spec_from_file_location("aligned_actor", adapter)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.make_actor(ck, env), directory, digest
    a = ck["args"]
    robot, m = env.spec, env.motion
    k, h = a["goal_frames"], a["hist"]
    networks.AMP_DTYPE = torch.bfloat16 if a["amp"] == "bf16" else None

    def widths(key):
        return tuple(map(int, a[key].split(",")))

    pi = Policy(
        env.mdp.obs_dim,
        m.goal_dim(k),
        robot.num_joints,
        hist=h,
        enc_hidden=widths("enc_hidden"),
        dec_hidden=widths("dec_hidden"),
        **policy_kwargs(a, robot),
    ).to(DEV)
    pi.load_state_dict(ck["pi"])
    pi.eval().requires_grad_(False)
    hist = env.observe().unsqueeze(1).repeat(1, h, 1)

    def predict():
        hist.copy_(torch.cat((hist[:, 1:], env.observe().unsqueeze(1)), dim=1))
        return pi(hist, m.goal(env.f, k))

    predict.branch_state = (hist,)
    return predict, directory, digest


@requires_model_fields("body_mass", "body_inertia", recompute=RecomputeLevel.set_const)
def plant_fields():
    """mjlab registers all dependent constants for the per-world mass and inertia arrays."""


def init_env(schedule):
    cfg = json.loads(CONFIG.read_text())["inputs"]
    if sha(cfg["params"]) != cfg["params_sha256"]:
        raise ValueError("identified plant mismatch")
    r = parameterized_robot(get_robot("z01"), cfg["params"], "identified")
    k = Kinematics(r, DEV)
    m = MotionLib.from_dir(cfg["motion_dir"], r, k, DEV)
    m.set_interface("joint", r.tracked_bodies)
    assert len(m.names) == C and DECIMATION == 4 and PHYSICS_DT == 0.005
    mdp = MDP(
        k,
        m,
        torch.tensor(r.default_joint_pos_list(), device=DEV),
        XiLayout(r, DEV).dim,
        r.sensing,
    )
    env = TrackingSim(make_sim(r), N, r, m, mdp, DEV, eval_mode=True, randomize=False)
    assert (
        not env.pipe.stateful
        and not env.push_enabled
        and env.sim.mj_model.opt.timestep == 0.005
    )
    env.sim.expand_model_fields(plant_fields.model_fields)
    torch.cuda.synchronize()
    # Preserve the exact unperturbed constants (including CPU-to-Warp roundoff).
    initial = {
        key: getattr(env.sim.model, key)[:].clone()
        for key in plant_fields.model_fields
        if getattr(env.sim.wp_model, key).size
    }
    events = burst_events(m, r)
    if schedule:
        with (schedule / "events.csv").open() as stream:
            saved = list(csv.DictReader(stream))
        for e in saved:
            for key in ("td", "toe_off", "next_td", "clip", "onset"):
                e[key] = int(e[key])
            for key in ("speed", "fx", "fy"):
                e[key] = float(e[key])
            if m.names[e["clip"]] != e["motion"]:
                raise ValueError("motion order mismatch")
        events = saved
    return env, initial, events


def body(env, name):
    return int(env.robot.indexing.body_ids[env.robot.body_names.index(name)])


def set_plant(env, initial, seed, mode, out, schedule):
    sim = env.sim
    for key, value in initial.items():
        getattr(sim.model, key)[:].copy_(value)
    t = body(env, TORSO)
    legs = [body(env, n) for n in LEGS]
    if mode == "payload":
        factors = (
            np.random.default_rng(seed)
            .uniform(0.8, 1.2, (C, len(legs)))
            .astype(np.float32)
        )
        if schedule:
            with (schedule / f"link_factors_{seed}.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            if [row["motion"] for row in rows] != env.motion.names:
                raise ValueError("factor motion order")
            fixed = np.array([[row[n] for n in LEGS] for row in rows], dtype=np.float32)
            np.testing.assert_array_equal(fixed, factors)
            factors = fixed
        write_rows(
            out / f"link_factors_{seed}.csv",
            [
                dict(motion=m, **dict(zip(LEGS, row)))
                for m, row in zip(env.motion.names, factors)
            ],
        )
        mul = torch.as_tensor(factors, device=DEV)[:, :, None]
        for i in range(1, 4):
            sl = slice(i * C, (i + 1) * C)
            sim.model.body_mass[:][sl, t] = initial["body_mass"][sl, t] * (
                1 + LOADS[i] / 100
            )
            sim.model.body_inertia[:][sl, legs] = (
                initial["body_inertia"][sl, legs] * mul
            )
        torch.cuda.synchronize()
        sim.recompute_constants(RecomputeLevel.set_const)
        torch.cuda.synchronize()
        for key, value in initial.items():
            getattr(sim.model, key)[:C].copy_(value[:C])
        for i in range(1, 4):
            sl = slice(i * C, (i + 1) * C)
            torch.testing.assert_close(
                sim.model.body_inertia[:][sl, legs],
                initial["body_inertia"][sl, legs] * mul,
            )
            torch.testing.assert_close(
                sim.model.body_mass[:][sl, t],
                initial["body_mass"][sl, t] * (1 + LOADS[i] / 100),
            )
    torch.testing.assert_close(
        sim.model.body_subtreemass[:, body(env, "base_link")],
        sim.model.body_mass[:].sum(1),
    )
    print(
        "torso kg",
        sim.model.body_mass[::C, t].tolist(),
        "total kg",
        sim.model.body_mass[:].sum(1)[::C].tolist(),
        flush=True,
    )


def capture(env, step):
    graph = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    original, graph_mode = TorchArray.__setitem__, env.sim.use_cuda_graph
    env.sim.use_cuda_graph = False
    # Same stream binding as collect_graphed_step in partymimic.train.
    TorchArray.__setitem__ = lambda self, idx, v: self._tensor.__setitem__(idx, v)
    try:
        with torch.cuda.graph(graph, capture_error_mode="thread_local"):
            stream = wp.stream_from_torch(torch.cuda.current_stream())
            with wp.ScopedStream(stream, sync_enter=False, sync_exit=False):
                wp.capture_begin(stream=stream, external=True)
                try:
                    step()
                finally:
                    keep = wp.capture_end(stream=stream)
    finally:
        TorchArray.__setitem__, env.sim.use_cuda_graph = original, graph_mode
    torch.cuda.synchronize()
    return graph, keep


def run(env, initial, events, args, seed, mode):
    tic = time.monotonic()
    out = args.out / args.method
    out.mkdir(exist_ok=True, parents=True)
    result = out / f"{mode}_{seed}.csv"
    manifest = result.with_suffix(".json")
    if manifest.exists() and not args.redo:
        mark = json.loads(manifest.read_text())
        if sha(result) != mark["csv"] or sha(__file__) != mark["script"]:
            raise ValueError("existing run changed, use another output directory")
        return
    torch.manual_seed(0)
    sim, m = env.sim, env.motion
    set_plant(env, initial, seed, mode, out, args.schedule)
    ids = torch.arange(N, device=DEV)
    env.done_eval.zero_()
    env.failed_eval.zero_()
    env.reset(ids, m.clip_start.repeat(4))
    sim.data.xfrc_applied[:].zero_()
    torch.cuda.synchronize()
    original_xi = env.xi.clone()
    actor, directory, digest = frozen_actor(
        args.root, args.method, seed, env, args.adapter
    )
    push = mode == "push"
    print(f"Start {args.method} {seed} {mode} {digest[:12]}", flush=True)
    ends = m.clip_end.repeat(4)
    frames = m.clip_start.repeat(4)
    event_by_id = {e["clip"]: e for e in events}

    def col(key, default=-100):
        return torch.tensor(
            [event_by_id.get(i, {}).get(key, default) for i in range(C)], device=DEV
        ).repeat(4)

    onset, td, next_td = col("onset"), col("td"), col("next_td")
    intensity = torch.tensor(FORCES, device=DEV).repeat_interleave(C)
    force = torch.stack((col("fx", 0.0), col("fy", 0.0)), 1) * intensity[:, None]
    masses = sim.model.body_mass[:]
    force_map = force[:, None, :] * (masses / masses.sum(1, keepdim=True))[:, :, None]
    torch.testing.assert_close(force_map.sum(1), force, atol=3e-5, rtol=1e-5)
    joints = [
        f"{s}_{j}" for s in SIDES for j in ["knee_pitch", "ankle_pitch", "ankle_roll"]
    ]
    jidx = [env.robot.joint_names.index(n) for n in joints]
    dofs = env.robot.indexing.joint_v_adr[jidx]
    model = sim.mj_model
    jids = [list(model.jnt_dofadr).index(d) for d in dofs.tolist()]
    limits = torch.tensor(
        model.jnt_actfrcrange[jids, 1], device=DEV, dtype=torch.float32
    )
    assert limits.tolist() == [330, 75, 75] * 2 and model.jnt_actfrclimited[jids].all()
    done, failed = env.done_eval, env.failed_eval
    if push:
        done.copy_(onset < 0)
    steps = torch.zeros_like(ids)
    sse = torch.zeros(N, device=DEV)
    pulse_frames = torch.zeros_like(ids)
    samples = torch.zeros_like(ids)
    sat = torch.zeros((N, 6), device=DEV, dtype=torch.long)
    peak = torch.zeros_like(sat, dtype=torch.float32)
    invalid = torch.zeros_like(done)
    if push:
        # Branch at the perturbation, before computing the next action. Independent
        # GPU rollouts can drift even under identical inputs well before the push.
        assert sim.mj_model.na == 0 and not env.pipe.stateful
        shared = (
            sim.data.qpos[:],
            sim.data.qvel[:],
            sim.data.qacc_warmstart[:],
            env.a_prev,
            steps,
            done,
            failed,
            invalid,
            sse,
            samples,
            sat,
            peak,
            *actor.branch_state,
        )
        assert all(t.size(0) == N for t in shared)
        impulse = torch.zeros((N, 2), device=DEV)
    duration = (
        int((onset + PULSE + FOLLOW).max()) if push else int(m.clip_len.max()) - 1
    )

    def step():
        if push:
            fork = env.f - frames == onset
            for tensor in shared:
                view = tensor.view(4, C, -1)
                view[1:].copy_(torch.where(fork[:C, None], view[:1], view[1:]))
        a = actor()
        alive = ~done
        if push:
            pulsing = alive & (steps >= onset) & (steps < onset + PULSE)
            in_step = alive & (steps >= td) & (steps < next_td)
            sim.data.xfrc_applied[:, :, :2].copy_(force_map * pulsing[:, None, None])
            pulse_frames.add_(pulsing)
            samples.add_(in_step * DECIMATION)
        # TrackingSim.step_core without training-only reward computation, with 5 ms torque samples.
        env.robot.set_joint_position_target(
            env.default_q + env.xi[:, 1 : 1 + env.J] + env.alpha * a
        )
        for _ in range(DECIMATION):
            env.scene.write_data_to_sim()
            sim.step()
            if push:
                impulse.add_(sim.data.xfrc_applied[:, :, :2].sum(1) * PHYSICS_DT)
                actual = sim.data.qfrc_actuator[:, dofs].abs()
                sat.add_((actual >= limits - 1e-4) & in_step[:, None])
                peak.copy_(torch.maximum(peak, actual * in_step[:, None]))
            env.scene.update(PHYSICS_DT)
        state = env.state()
        f1 = env.f + 1
        eq = state[4] - m.q[f1]
        finite = (
            torch.isfinite(eq).all(1)
            & torch.isfinite(state[2]).all(1)
            & torch.isfinite(state[0]).all(1)
        )
        invalid.logical_or_(alive & ~finite)
        term = env.mdp.termination(state, f1) | ~finite
        sse.add_(torch.where(alive & finite, eq.square().sum(1), 0.0))
        steps.add_(alive)
        failed.logical_or_(alive & term)
        done.logical_or_(term | (f1 >= ends))
        if push:
            done.logical_or_(steps >= onset + PULSE + FOLLOW)
        env.f.copy_(torch.minimum(f1, ends - 1))
        env.a_prev.copy_(a)
        env.ep_step.add_(1)

    graph = None
    for index in range(duration):
        if index == 4 and not args.eager:
            graph, keep = capture(env, step)
        if graph is not None:
            graph.replay()
        else:
            step()
        if index in (99, 999) or (index + 1) % 3000 == 0:
            print(
                index + 1,
                "elapsed",
                round(time.monotonic() - tic, 2),
                "live",
                int((~done).sum()),
                flush=True,
            )
        if (index + 1) % 256 == 0 and bool(done.all()):
            break
    torch.cuda.synchronize()
    assert bool(done.all()) and torch.equal(original_xi, env.xi)
    assert not bool(invalid.any()), "nonfinite simulation"
    assert digest == sha(directory / "policy_10.pt")
    complete = (~failed).cpu().tolist()
    counts = steps.cpu().tolist()
    sqerrors = sse.cpu().tolist()
    if push:
        torch.testing.assert_close(
            impulse, force * pulse_frames[:, None] * 0.02, rtol=1e-5, atol=1e-5
        )
        applied = impulse.norm(dim=1).tolist()
        samples, sat, peak = samples.tolist(), sat.tolist(), peak.tolist()
        pulses = pulse_frames.tolist()
        write_rows(out / "events.csv", events)
    rows = []
    for i in range(N):
        level, c = divmod(i, C)
        r = dict(
            method=args.method,
            seed=seed,
            motion=m.names[c],
            level=level,
            steps=counts[i],
            sse_rad2=sqerrors[i],
            n_angles=counts[i] * env.J,
        )
        if push:
            if c not in event_by_id:
                continue
            e = event_by_id[c]
            r.update(
                force_N=FORCES[level],
                onset=e["onset"],
                support=e["support"],
                reached=int(counts[i] > e["onset"]),
                survived=int(complete[i]),
                pulse_frames=pulses[i],
                impulse_Ns=applied[i],
                substeps=samples[i],
                planned_substeps=DECIMATION * (e["next_td"] - e["td"]),
            )
            assert pulses[i] == min(PULSE, max(0, counts[i] - e["onset"]))
            assert not r["survived"] or counts[i] == e["onset"] + PULSE + FOLLOW
            for j, name in enumerate(joints):
                r[f"{name}_sat"] = sat[i][j]
                r[f"{name}_peak_Nm"] = peak[i][j]
        else:
            r.update(
                payload_pct=LOADS[level],
                inertia=int(level != 0),
                complete=int(complete[i]),
            )
            assert not complete[i] or counts[i] == int(m.clip_len[c]) - 1
        rows.append(r)
    meta = dict(
        script=sha(__file__),
        csv="",
        seed=seed,
        mode=mode,
        actor=digest,
        method=args.method,
        config=sha(CONFIG),
        params=sha(json.loads(CONFIG.read_text())["inputs"]["params"]),
        gpu=torch.cuda.get_device_name(),
        adapter=sha(args.adapter) if args.adapter else None,
        seconds=time.monotonic() - tic,
    )
    if not push and (directory / "evaluation_10.json").exists():
        ref = json.loads((directory / "evaluation_10.json").read_text())["episodes"]
        baseline = {r["motion_id"]: r["complete"] for r in ref}
        assert set(baseline) == set(m.names)
        meta["archive"] = sum(baseline.values())
        meta["nominal_differences"] = [
            r["motion"] for r in rows[:C] if baseline[r["motion"]] != r["complete"]
        ]
    if push:
        assert all(
            r["reached"] == rows[i % len(events)]["reached"] for i, r in enumerate(rows)
        )
    print(
        "Finished",
        [
            sum(r["survived" if push else "complete"] for r in rows if r["level"] == i)
            for i in range(4)
        ],
        meta,
        flush=True,
    )
    write_rows(result, rows)
    meta["csv"] = sha(result)
    manifest.write_text(json.dumps(meta, indent=2))


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("logs/z01_compare/received/5663d34e657a391a/train"),
    )
    parser.add_argument("--out", type=Path, default=Path("logs/z01_robustness/ivg01"))
    parser.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=SEEDS)
    parser.add_argument("--mode", choices=["both", "push", "payload"], default="both")
    parser.add_argument("--method", choices=["B", "aligned"], default="B")
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--schedule", type=Path)
    parser.add_argument("--eager", action="store_true")
    parser.add_argument("--redo", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(3)
    env, initial, events = init_env(args.schedule)
    print(
        "Events", len(events), "last onset", max(e["onset"] for e in events), flush=True
    )
    for seed in args.seeds:
        for mode in ["push", "payload"] if args.mode == "both" else [args.mode]:
            run(env, initial, events, args, seed, mode)


if __name__ == "__main__":
    main()
