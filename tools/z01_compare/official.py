"""Use the registered 5080 Z01 task and upstream learners. Run in the official environment."""

import dataclasses
import importlib
import json
import os
import sys
from pathlib import Path

import mujoco
import numpy as np
import torch
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg
import mjlab.tasks  # noqa: F401 - registers built-in tasks
import supermimic.tasks  # noqa: F401 - registers official tasks
from mjlab.tasks.registry import list_tasks
from mjlab.utils.lab_api.math import matrix_from_quat
from supermimic.envs.world_model_env import sample_start
from supermimic.representations import goal_window_indices
from supermimic.runners.supermimic_runner import Ratio, SuperMimicRunner
from supermimic.scripts.train import TrainConfig
from supermimic.scripts.train_utils import create_env, setup_device
from supermimic.utils.helpers import extract_action_scale_offset

from partymimic.experiments.comparison_clock import ComparisonClock
from partymimic.experiments.official_policy import features


def selected_task():
    if module := os.environ.get("Z01_REGISTER_MODULE"):
        importlib.import_module(module)
    choices = [t for t in list_tasks() if "z01" in t.lower()]
    task = os.environ.get("Z01_TASK_ID")
    if not task:
        matches = [t for t in choices if "gencoord" in t.lower()]
        if len(matches) == 1:
            task = matches[0]
        elif len(choices) == 1:
            task = choices[0]
    if task not in list_tasks() or "maxcoord" in task.lower():
        raise ValueError(
            f"Set Z01_TASK_ID to the port's GenCoord task; registered Z01 tasks: {choices}. "
            "If registration lives outside supermimic.tasks, set Z01_REGISTER_MODULE."
        )
    return task


def apply_identified_controller(env_cfg, task):
    """Install the frozen B controller on the port's robot, retaining its links and geometry."""
    robot_cfg = env_cfg.scene.entities["robot"]
    original = robot_cfg.spec_fn

    def spec():
        model = original()
        for actuator in list(model.actuators):
            model.delete(actuator)
        for name, values in task["actuators"].items():
            joint = model.joint(name)
            joint.armature = values["armature"]
            joint.frictionloss = values["frictionloss"]
            joint.damping = [values["damping"], 0.0, 0.0]
        return model

    drives = tuple(
        BuiltinPositionActuatorCfg(
            target_names_expr=(name,),
            stiffness=v["kp"],
            damping=v["kd"],
            effort_limit=v["effort"],
            armature=v["armature"],
        )
        for name, v in task["actuators"].items()
    )
    articulation = (
        dataclasses.replace(
            robot_cfg.articulation, actuators=drives, soft_joint_pos_limit_factor=0.9
        )
        if robot_cfg.articulation is not None
        else EntityArticulationInfoCfg(
            actuators=drives, soft_joint_pos_limit_factor=0.9
        )
    )
    env_cfg.scene.entities["robot"] = dataclasses.replace(
        robot_cfg,
        spec_fn=spec,
        articulation=articulation,
        init_state=dataclasses.replace(
            robot_cfg.init_state,
            pos=(0.0, 0.0, task["height"]),
            joint_pos=task["standing"],
            joint_vel={".*": 0.0},
        ),
    )
    env_cfg.actions["joint_pos"].scale = task["scale"]
    env_cfg.actions["joint_pos"].use_default_offset = True


def audit(env, task, source):
    base = env.unwrapped
    robot = base.scene["robot"]
    term = base.action_manager.get_term("joint_pos")
    cmd = base.command_manager.get_term("motion")
    names = task["joints"]
    motion = cmd.motion
    errors = []

    def check(key, value, expected):
        if not np.allclose(value, expected, rtol=1e-5, atol=1e-6):
            errors.append(f"{key}: got {value}; expected {expected}")

    if list(robot.joint_names) != names or list(term.target_names) != names:
        errors.append(
            f"Joint/action order: {list(robot.joint_names)} / {list(term.target_names)}"
        )
    if (
        list(cmd.cfg.body_names) != task["bodies"]
        or cmd.cfg.anchor_body_name != task["bodies"][0]
    ):
        errors.append(
            f"Tracking bodies / anchor: {cmd.cfg.body_names} / {cmd.cfg.anchor_body_name}"
        )
    if (
        motion.motion_names != [p.stem for p in source]
        or motion.time_step_total != 233935
    ):
        errors.append(
            f"Loaded {len(motion.motion_names)} clips and {motion.time_step_total} frames"
        )
    check("reference fps", motion.fps, 50)
    check("control dt", base.step_dt, 0.02)
    check("physics dt", base.cfg.sim.mujoco.timestep, 0.005)
    for key, expected in (("anchor_pos", 0.25), ("anchor_ori", 0.8)):
        check(key, base.cfg.terminations[key].params["threshold"], expected)
    scale, offset = extract_action_scale_offset(env)
    check(
        "action scale",
        scale.cpu().numpy().reshape(-1),
        [task["scale"][n] for n in names],
    )
    check(
        "action offset",
        offset.cpu().numpy().reshape(-1),
        [task["standing"][n] for n in names],
    )
    model = base.sim.mj_model
    act_ids = np.array(model.actuator_trnid)[:, 0]
    for name, signature in task["rigid_bodies"].items():
        body = model.body("robot/" + name)
        for field, values in signature.items():
            check(name + "." + field, getattr(body, field), values)
    for name in names:
        expected = task["actuators"][name]
        jid = model.joint("robot/" + name).id
        dof = model.jnt_dofadr[jid]
        for key in ("armature", "damping", "frictionloss"):
            check(
                f"{name}.{key}",
                np.asarray(getattr(model, "dof_" + key)[dof]).reshape(-1)[0],
                expected[key],
            )
        ids = np.flatnonzero(act_ids == jid)
        if len(ids) != 1:
            errors.append(f"{name} has {len(ids)} actuators")
            continue
        aid = ids[0]
        check(name + ".kp", model.actuator_gainprm[aid, 0], expected["kp"])
        check(name + ".kd", -model.actuator_biasprm[aid, 2], expected["kd"])
        bounds = []
        if model.actuator_forcelimited[aid]:
            bounds.append(model.actuator_forcerange[aid])
        if model.jnt_actfrclimited[jid]:
            bounds.append(model.jnt_actfrcrange[jid])
        if bounds:
            check(
                name + ".effort",
                [max(row[0] for row in bounds), min(row[1] for row in bounds)],
                [-expected["effort"], expected["effort"]],
            )
        else:
            errors.append(name + " has no effort limit")
    if errors:
        raise ValueError("Z01 runtime differences:\n" + "\n".join(errors))


@torch.no_grad()
def export_actor(path, runner):
    model = runner.policy_learner.actor
    sensor, goal_norm = model.obs_normalizer, model.goal_normalizers["motion"]
    obs = runner.env.get_observations()
    full = obs["full_state"][:8]
    times = runner.motion_cmd.time_steps[: len(full)].clone()
    aux = runner._representation.extract_aux_state(full)
    native = runner._build_sim_obs_td(
        runner._representation.represent(full),
        aux,
        obs["actor"][: len(full)],
        times,
        runner._sim_context.read(runner.env.unwrapped)[: len(full)],
    )
    x = model(native)
    pos, quat, q, v, w, qd = torch.split(full, [3, 4, 26, 3, 3, 26], -1)
    motion = runner.motion
    idx = goal_window_indices(motion, times)
    p, g = features(
        (pos, matrix_from_quat(quat), v, w, q, qd),
        motion.joint_pos[idx],
        motion.joint_vel[idx],
        matrix_from_quat(motion.root_quat_w[idx]),
    )
    torch.testing.assert_close(p, native["history"][:, 0], atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(g, native["goal_motion"], atol=2e-5, rtol=2e-5)
    torch.save(
        dict(
            format="supermimic_z01_rep_state_v1",
            widths=runner.cfg.actor_hidden_dims,
            latent=runner.cfg.latent_dim,
            encoder=model.encoders["motion"].state_dict(),
            decoder=model.decoder.state_dict(),
            obs_mean=sensor._mean,
            obs_scale=sensor._std + sensor.eps,
            goal_mean=goal_norm._mean,
            goal_scale=goal_norm._std + goal_norm.eps,
            probe=dict(obs=p, goal=g, actions=x),
        ),
        path,
    )


def main(root):
    trial = json.loads((root / "trial.json").read_text())
    task_id = selected_task()
    setup = TrainConfig.from_task(task_id)
    data = Path("data/z01_official_comparison_v1")
    task = json.loads((data / "task.json").read_text())
    (root / "port.json").write_text(
        json.dumps(
            dict(
                selected=task_id,
                other_tasks=[t for t in list_tasks() if "z01" in t.lower()],
                original_motion=str(setup.env.commands["motion"].motion_file),
                joint_count=len(task["joints"]),
                upstream=__import__("supermimic").__file__,
                mjlab=__import__("mjlab").__file__,
            ),
            indent=2,
        )
    )
    clips = sorted((data / "clips").resolve().glob("*.npz"))
    apply_identified_controller(setup.env, task)
    setup.env.commands["motion"].motion_file = [str(f) for f in clips]
    setup.env.commands["motion"].sampling_mode = "external"
    # Shared Z01 simulation settings. The official learner retains its native
    # imagined reward and state representation; these are part of the method.
    setup.env.decimation = 4
    setup.env.episode_length_s = 10
    setup.env.scene.env_spacing = 0.0
    setup.env.sim.nconmax, setup.env.sim.njmax = 128, 500
    for k, v in dict(
        timestep=0.005,
        integrator="implicitfast",
        cone="pyramidal",
        solver="newton",
        iterations=100,
        ls_iterations=50,
        tolerance=1e-6,
        ccd_iterations=35,
    ).items():
        setattr(setup.env.sim.mujoco, k, v)
    for k, std in dict(
        motion_global_root_pos=0.3,
        motion_global_root_ori=0.4,
        motion_body_pos=0.3,
        motion_body_ori=0.4,
    ).items():
        setup.env.rewards[k].params["std"] = std * 0.35
    events = setup.env.events
    events["base_com"].params.update(ranges={i: (-0.025, 0.025) for i in range(3)})
    events["base_com"].params["asset_cfg"].body_names = ("waist_pitch_link",)
    events["foot_friction"].params["asset_cfg"].geom_names = ".*"
    events["foot_friction"].params["ranges"] = (0.3, 1.2)
    events["encoder_bias"].params["bias_range"] = (-0.01, 0.01)
    events["encoder_bias"].mode = "reset"
    cfg = setup.runner
    if (
        cfg.representation != "gencoord"
        or cfg.actor_obs != "rep_state"
        or cfg.history_length != 1
    ):
        raise ValueError(
            "The common actor adapter expects GenCoord / rep_state / history_length=1"
        )
    if (
        cfg.slot_mix.get("motion") != 1
        or cfg.wm.horizon != 8
        or cfg.policy.horizon != 32
    ):
        raise ValueError("Expected motion-only, WM8/H32")
    smoke = trial["mode"] == "check"
    if smoke:
        cfg.wm.num_batches = cfg.policy.num_batches = 1
        cfg.wm.batch_size = cfg.policy.batch_size = 16
        cfg.buffer_size = 64
    cfg.max_iterations = trial["targets"][-1] // trial["num_envs"]
    device = setup_device("cuda:0")
    setup.env.seed = trial["seed"]
    torch.manual_seed(trial["seed"])
    print(
        f"{task_id}: {len(clips)} canonical clips, GPU {torch.cuda.get_device_name()}",
        flush=True,
    )
    env = create_env(setup.env, trial["num_envs"], device)
    try:
        audit(env, task, clips)
        (root / "official_config.json").write_text(
            json.dumps(
                dict(
                    task=task_id,
                    runner=dataclasses.asdict(cfg),
                    env=dataclasses.asdict(setup.env),
                ),
                default=str,
                indent=2,
            )
        )
        sim = env.unwrapped.sim
        floor = np.flatnonzero(sim.mj_model.geom_type == int(mujoco.mjtGeom.mjGEOM_PLANE))
        if not len(floor):
            raise ValueError("Expected a flat ground plane in the Z01 tracking task")
        sim.model.geom_friction[:, floor.tolist(), 0] = 0.3
        runner = SuperMimicRunner(env, cfg, task_id, device=device)
        clock = ComparisonClock(root)
        env.reset()
        runner._seed_sim_history()
        clock.checkpoint(0, 0, lambda p: export_actor(p, runner))
        clock.mark("first_collection_start")
        ratio = Ratio(
            env.num_envs
            / cfg.wm.num_batches
            / cfg.wm.batch_size
            / cfg.wm.horizon
            * cfg.replay_ratio
        )
        steps = updates = 0
        with (root / "training.jsonl").open("w") as log:
            for it in range(cfg.max_iterations):
                steps += runner.step()
                count = ratio(it) if not smoke else int(it == cfg.max_iterations - 1)
                for _ in range(count):
                    if runner.replay_buffer.num_transitions < cfg.wm.horizon:
                        continue
                    wm = (
                        runner.replay_buffer.sample(cfg.wm.horizon, cfg.wm.batch_size)
                        for _ in range(cfg.wm.num_batches)
                    )
                    starts = (
                        sample_start(
                            runner.replay_buffer,
                            cfg.history_length,
                            cfg.policy.batch_size,
                        )
                        for _ in range(cfg.policy.num_batches)
                    )
                    losses = runner.world_model_learner.update(
                        wm
                    ) | runner.policy_learner.update(starts)
                    if updates == 0:
                        clock.mark("first_policy_update_completed")
                    updates += 1
                    if updates == 1 or updates % 10 == 0 or smoke:
                        log.write(
                            json.dumps(
                                dict(
                                    steps=steps,
                                    updates=updates,
                                    metrics={k: float(v) for k, v in losses.items()},
                                ),
                                allow_nan=False,
                            )
                            + "\n"
                        )
                        log.flush()
                # Release upstream logging buffers at the native diagnostic interval.
                if (it + 1) % cfg.log_interval == 0:
                    runner.logger.ep_extras.clear()
                clock.checkpoint(steps, it + 1, lambda p: export_actor(p, runner))
        if not updates or clock.next != len(trial["targets"]):
            raise RuntimeError("Incomplete checkpoint / update schedule")
    finally:
        env.close()


if __name__ == "__main__":
    main(Path(sys.argv[1]))
