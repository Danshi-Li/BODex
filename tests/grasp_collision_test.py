"""Regression checks for the G3 grasp-end scene collision convention."""

import os
import unittest
from unittest.mock import patch

import mujoco as mj
import numpy as np
from cpu_g3 import Scene
from g3_fingers import GraspClosure, grasp_collision_enabled, near_end


class GraspCollisionTest(unittest.TestCase):
    def test_mask_in_forward_direction(self):
        self.assertEqual([i for i in range(32) if near_end(i, 32, 2)], [30, 31])
        self.assertEqual([i for i in range(101) if near_end(i, 101, 2)], list(range(94, 101)))
        self.assertFalse(near_end(100, 101, 0))

    @patch.dict(os.environ, {"BODEX_IGNORE_NEAR_GRASP_COLLISION": "0"})
    def test_strict_switch(self):
        self.assertFalse(grasp_collision_enabled())

    @patch.dict(
        os.environ,
        {
            "BODEX_FINGER_CLOSE_FRAC": "",
            "BODEX_FINGER_CLOSE_STEPS": "",
            "BODEX_FINGER_CLOSE_KNOTS": "6,6",
            "BODEX_CLOSE_PREGRASP_COLLISION": "1",
            "BODEX_FINGER_CLOSE_PROFILE": "smoothstep",
        },
    )
    def test_collision_proxy_and_actual_fingers(self):
        start = np.zeros(29)
        pre = np.ones(29) * 0.2
        goal = np.ones(29) * 0.5
        closure = GraspClosure(start, goal, pre, np.random.default_rng(123))
        np.testing.assert_equal(closure.proxy(goal, 27, 32)[7:], start[7:])
        np.testing.assert_equal(closure.proxy(goal, 28, 32)[7:], pre[7:])
        q = np.zeros((60, 29))
        q[:, 0] = np.linspace(0, 1, 60)
        actual, info = closure.close(q)
        np.testing.assert_equal(q[:, 7:], 0.0)
        np.testing.assert_equal(actual[:, :7], q[:, :7])
        np.testing.assert_equal(actual[0], start)
        np.testing.assert_equal(actual[-1, 7:], goal[7:])
        self.assertEqual(info["close_pregrasp_knots"], 4)

    @patch.dict(
        os.environ,
        {
            "BODEX_FINGER_CLOSE_FRAC": "",
            "BODEX_FINGER_CLOSE_STEPS": "4,4",
            "BODEX_FINGER_CLOSE_PROFILE": "smoothstep",
            "BODEX_COLLISION_FINGER_CLOSE": "1",  # Old launch scripts may still set this.
        },
    )
    def test_fingers_share_smoothstep_even_with_legacy_flag(self):
        start = np.linspace(-0.1, 0.1, 29)
        goal = start[::-1].copy()
        closure = GraspClosure(start, goal, start, np.random.default_rng(123))
        q = np.zeros((7, 29))
        q[:, 0] = np.linspace(0, 1, 7)
        actual, info = closure.close(q)
        progress = np.array([0, 0, 0, 0.15625, 0.5, 0.84375, 1])[:, None]
        expected = start[7:] + progress * (goal[7:] - start[7:])
        np.testing.assert_allclose(actual[:, 7:], expected, atol=1e-12)
        np.testing.assert_array_equal(actual[:, :7], q[:, :7])
        self.assertEqual(info["finger_close_steps"], 4)
        self.assertEqual(info["finger_close_profile"], "smoothstep")
        self.assertNotIn("collision_finger_close", info)

    def test_only_hand_scene_contacts_are_masked(self):
        # Minimal MuJoCo scene: two independently movable bodies above a plane.
        s = Scene.__new__(Scene)
        s.m = mj.MjModel.from_xml_string("""
        <mujoco><worldbody>
          <geom type="plane" size="1 1 .1"/>
          <body name="arm" pos="0 0 .2">
            <joint type="slide" axis="0 0 1" range="-1 1"/>
            <geom type="sphere" size=".05"/>
          </body>
          <body name="finger" pos="0 0 .4">
            <joint type="slide" axis="0 0 1" range="-1 1"/>
            <geom type="sphere" size=".05"/>
          </body>
        </worldbody></mujoco>""")
        s.d = mj.MjData(s.m)
        s.addr, s.limits = s.m.jnt_qposadr, s.m.jnt_range.T
        s.robot, s.hand, s.obj, s.mount = {1, 2}, {2}, set(), set()
        finger_hit = np.array([0, -0.36])
        report = {}
        self.assertEqual(s.collision(finger_hit), "table")
        self.assertIsNone(s.collision(finger_hit, skip_hand_world=True, report=report))
        self.assertAlmostEqual(report["max_hand_table_mm"], 10.0)
        self.assertEqual(report["hand_table_link"], "finger")
        for q, expected in [((-0.16, 0), "table"), ((0, -0.2), "self"), ((0, -2), "limit")]:
            self.assertEqual(s.collision(np.array(q), skip_hand_world=True), expected)


if __name__ == "__main__":
    unittest.main()
