"""Freeze the shared Z01 task and convert each clip independently with the local velocity convention."""

import json
import os
from pathlib import Path

import mujoco
import numpy as np
import torch

from partymimic.experiments.parameters import read_manifest, sha256
from partymimic.experiments.protocol import asset_hash
from partymimic.motion import _gradient
from partymimic.robot import get_robot
from partymimic.rotations import quat_to_mat, so3_log
from partymimic.z01.z01_constants import actuator_of

CONFIG = Path("configs/ral/z01_supermimic_comparison_v1.json")
OUT = Path("data/z01_official_comparison_v1")


def prepare():
    cfg = json.loads(CONFIG.read_text())["inputs"]
    archives = json.loads(Path(cfg["per_clip_hash_source"]).read_text())["motions"]
    source = Path(cfg["motion_dir"])
    files = {p.name: sha256(p) for p in sorted(source.glob("*.npz"))}
    if (
        files != archives
        or len(files) != 163
        or asset_hash() != cfg["asset_tree_sha256"]
    ):
        raise ValueError(
            "Robot assets or the 163 original clips differ from the frozen inputs"
        )
    for field, digest in (
        ("params", "params_sha256"),
        ("response_manifest_for_local_B", "response_manifest_sha256"),
    ):
        if sha256(cfg[field]) != cfg[digest]:
            raise ValueError(f"Changed input: {cfg[field]}")
    robot = get_robot("z01")
    model = mujoco.MjModel.from_xml_path(robot.mjcf_path)
    rows = read_manifest(cfg["params"], robot)
    values = {(r["joint_id"], r["param_id"]): float(r["effective_A"]) for r in rows}
    actuators = {}
    for name in robot.joint_names:
        actuators[name] = {
            k: values[name, k] for k in ("armature", "damping", "frictionloss")
        }
        actuators[name].update({k: actuator_of(name)[k] for k in ("kp", "kd")})
        actuators[name]["effort"] = float(
            model.jnt_actfrcrange[model.joint(name).id, 1]
        )
    dest = OUT / "clips"
    dest.mkdir(parents=True, exist_ok=True)
    for name in files:
        with np.load(source / name) as raw:
            pos, quat, q = (
                torch.from_numpy(x.copy())
                for x in (
                    raw["body_pos_w"][:, 0],
                    raw["body_quat_w"][:, 0],
                    raw["joint_pos"],
                )
            )
            if raw["fps"].item() != 50 or q.shape != (len(pos), 26):
                raise ValueError(name)
        rot = quat_to_mat(quat)
        ang = torch.empty_like(pos)
        ang[1:-1] = so3_log(rot[2:] @ rot[:-2].mT) / 0.04
        ang[0] = so3_log(rot[1] @ rot[0].T) / 0.02
        ang[-1] = so3_log(rot[-1] @ rot[-2].T) / 0.02
        with (dest / (name + ".tmp")).open("wb") as f:
            np.savez(
                f,
                fps=np.array([50]),
                joint_names=robot.joint_names,
                root_pos_w=pos,
                root_quat_w=quat,
                joint_pos=q,
                root_lin_vel_w=_gradient(pos, 0.02),
                root_ang_vel_w=ang,
                joint_vel=_gradient(q, 0.02),
            )
        os.replace(dest / (name + ".tmp"), dest / name)
    if set(files) != {p.name for p in dest.glob("*.npz")}:
        raise ValueError("Unexpected clips in converted directory")
    rigid_bodies = {}
    for i in range(1, model.nbody):
        body = model.body(i)
        rigid_bodies[body.name] = {
            key: np.asarray(getattr(body, key)).tolist()
            for key in ("mass", "inertia", "ipos", "pos", "quat")
        }
    task = dict(
        rigid_bodies=rigid_bodies,
        joints=robot.joint_names,
        bodies=robot.tracked_bodies,
        actuators=actuators,
        scale=robot.action_scale,
        standing=robot.default_joint_pos,
        height=float(model.key("standing").qpos[2]),
        converted={name: sha256(dest / name) for name in files},
    )
    (OUT / "task.json").write_text(json.dumps(task, indent=2))
    print(f"Verified and converted {len(files)} clips for {robot.num_joints} joints.")


if __name__ == "__main__":
    torch.set_num_threads(1)
    prepare()
