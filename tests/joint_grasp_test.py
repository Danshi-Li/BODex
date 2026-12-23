"""Shared C checks on dense states, including the single allowed contact window."""

import unittest
from types import SimpleNamespace

import mujoco as mj
import numpy as np
import torch
from cpu_g3 import Failure, Scene
from g3_joint import check_joint_path
from g3_world import JointWorld


class DummyScene:
    goal = np.zeros(29)

    def __init__(self):
        self.checked = []
        self.hits = {}

    def fk(self, q):
        return q[:3], None

    def collision(self, q, *, allow_hand_object, report):
        step = len(self.checked)
        self.checked.append((q.copy(), allow_hand_object))
        return self.hits.get(step)


class JointGraspTest(unittest.TestCase):
    def test_reverse_collision_queries_on_both_legs(self):
        world = JointWorld.__new__(JointWorld)
        world.clearance = 0.002
        world.hand = torch.tensor([[[False, True, False]]])
        world.grasp = torch.tensor(False)
        spheres = torch.zeros(2, 4, 3, 4)
        spheres[..., 3] = torch.tensor([0.01, 0.02, -1.0])
        palm = torch.zeros(2, 4, 3)
        palm[0, :, 0] = torch.tensor([0, .009, .013, .003])
        state = SimpleNamespace(robot_spheres=spheres, ee_pos_seq=palm)
        envs = torch.arange(2)
        seen = []

        def query(q, env, progress):
            self.assertIs(env, envs)
            seen.append(q[..., 3].clone())
            return q[..., 3].sum(-1)

        cost = SimpleNamespace(forward=query, speed_dt=.02)
        for kind in ("cost", "constraint"):
            rollout = SimpleNamespace(**{"primitive_collision_" + kind: cost, "object_" + kind: cost})
            for grasp in (False, True):
                seen.clear()
                world.grasp.fill_(grasp)
                world(rollout, state, envs, 1.0, kind)
                table, target = seen
                torch.testing.assert_close(table, spheres[..., 3] + torch.tensor([.002, .002, 0]))
                expected = spheres[..., 3].clone()
                if grasp:
                    expected[0, :2, 1] = -1
                    expected[1, :, 1] = -1
                torch.testing.assert_close(target, expected)

    def test_clearance_includes_terminal_hand_but_not_object(self):
        s = Scene.__new__(Scene)
        s.m = mj.MjModel.from_xml_string("""
        <mujoco><worldbody>
          <geom name="table-g3_table_0" type="box" size=".4 .4 .02" pos="0 0 -.02"/>
          <body name="finger" pos="0 0 .0515">
            <joint type="slide" axis="0 0 1" range="-.04 .04"/>
            <geom type="sphere" size=".05"/>
          </body>
          <body name="target" pos=".099 0 .0515">
            <geom type="sphere" size=".05"/>
          </body>
        </worldbody></mujoco>""")
        s.d = mj.MjData(s.m)
        s.addr, s.limits = s.m.jnt_qposadr, s.m.jnt_range.T
        s.robot, s.hand, s.obj, s.mount = {1}, {1}, {2}, set()
        q = np.zeros(1)
        for mm in (1, 2, 0):
            s.set_table_clearance(0.001 * mm)
            expected = "table_clearance" if mm == 2 else None
            self.assertEqual(s.collision(q, allow_hand_object=True), expected)
            self.assertEqual(s.collision(q - .002, allow_hand_object=True), "table")
        self.assertEqual(s.collision(q), "object")
        s.hand = set()
        self.assertEqual(s.collision(q, allow_hand_object=True), "object")
        for bad in (-1, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                s.set_table_clearance(bad)

    def setUp(self):
        self.scene = DummyScene()
        self.q = np.zeros((3, 29))
        self.q[:, 0] = [0.005, 0.03, 0]
        self.q[:, 7] = [0.0, 0.9, 0]
        self.report = {}

    def test_contiguous_suffix_only(self):
        check_joint_path(self.scene, self.q, self.report)
        self.assertEqual(self.report["control_samples"], 11)
        self.assertEqual(self.report["contact_start"], 8)
        for j, (pose, skip) in enumerate(self.scene.checked):
            self.assertEqual(skip, j >= 8)
            self.assertAlmostEqual(pose[7], 0.18 * min(j, 10 - j))

    def test_hits_between_saved_frames(self):
        for i, cause in [(2, "object"), (7, "table"), (8, "table"), (9, "self"), (10, "limit")]:
            with self.subTest(step=i):
                scene = DummyScene()
                scene.hits[i] = cause
                with self.assertRaisesRegex(Failure, "path_" + cause):
                    check_joint_path(scene, self.q, self.report)
                self.assertEqual(self.report["collision_step"], i)

    def test_invalid_goal(self):
        for j, cause in [(0, "palm_goal"), (28, "finger_goal")]:
            q = self.q.copy()
            q[-1, j] = 0.02
            with self.assertRaisesRegex(Failure, cause):
                check_joint_path(self.scene, q, self.report)


if __name__ == "__main__":
    unittest.main()
