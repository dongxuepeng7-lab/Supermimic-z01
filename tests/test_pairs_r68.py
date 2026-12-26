"""The R68 table is an opt-in Z01 plant, independent of the R27 archive."""

import json
import unittest
from pathlib import Path

import torch

from partymimic.dr import XiLayout
from partymimic.experiments.models import ActuatorWorldModel
from partymimic.experiments.parameters import (
    nominal_parameters, parameterized_robot, read_manifest, sha256,
)
from partymimic.experiments.response import ResponseData
from partymimic.robot import get_robot


PARAMS = Path("release/ral/params_r68.csv")
PAIRS = Path("data/ral_pairs_r68/manifest.json")
TABLE = {
    # Reflected inertia, viscous damping, Coulomb friction at the joint output.
    "left_hip_pitch":   (0.012011,  4.840868, 1.388000),
    "left_hip_roll":    (0.023042, 13.492700, 1.477300),
    "left_knee_pitch":  (0.292000,  0.416000, 2.505000),
    "left_ankle_pitch": (0.104700,  0.011343, 0.638200),
    "right_hip_pitch":  (0.0103004, 4.293868, 1.330309),
    "right_hip_yaw":    (0.010100,  0.634100, 0.248000),
    "right_knee_pitch": (0.205700,  0.000790, 3.706800),
}


class R68Parameters(unittest.TestCase):
    def test_only_four_overrides(self):
        robot = get_robot("z01")
        source = json.loads(Path("release/ral/sources/pairs_r68.json").read_text())
        self.assertEqual(sha256(source["base"]), source["base_sha256"])
        old, new = (read_manifest(path, robot) for path in (source["base"], PARAMS))
        changed = set()
        for before, after in zip(old, new, strict=True):
            for field in ("joint_id", "param_id", "effective_A0", "enabled", "unit"):
                self.assertEqual(before[field], after[field])
            if before != after:
                self.assertEqual(float(before["effective_A"]), 0)
                self.assertGreater(float(after["effective_A"]), 0)
                changed.add((after["joint_id"], after["param_id"]))
        self.assertEqual(changed, {
            ("left_hip_pitch", "armature"), ("left_hip_roll", "armature"),
            ("right_hip_pitch", "armature"), ("left_ankle_pitch", "damping"),
        })

    def test_compiled_plant_and_actuator_inputs(self):
        robot = parameterized_robot(get_robot("z01"), PARAMS, "identified")
        actual = nominal_parameters(robot)
        model = ActuatorWorldModel(robot, XiLayout(robot, "cpu"), "actuator", (32, 32))
        for name, expected in TABLE.items():
            self.assertEqual(tuple(actual[name][k] for k in ("armature", "damping", "frictionloss")), expected)
            j = robot.joint_names.index(name)
            values = torch.stack((model.armature[j], model.damping[j], model.friction[j]))
            torch.testing.assert_close(values, torch.tensor(expected), rtol=0, atol=0)

    @unittest.skipUnless(PAIRS.exists(), "R68 pairs are generated locally")
    def test_frozen_pair_binding(self):
        robot = parameterized_robot(get_robot("z01"), PARAMS, "identified")
        layout = XiLayout(robot, "cpu")
        for split, count in (("fit", 400), ("cal", 116)):
            data = ResponseData(PAIRS, split, robot, layout, sha256(PARAMS))
            self.assertEqual((data.count, data.horizon), (count, 32))
        with self.assertRaisesRegex(ValueError, "different frozen plant"):
            ResponseData(PAIRS, "fit", robot, layout, sha256("release/ral/params.csv"))
