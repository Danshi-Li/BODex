"""CPU-only checks for the actual Mink and OMPL bindings."""

import unittest

import mujoco as mj
import numpy as np
from ompl import geometric as og

from example_grasp.cpu_paths import OMPL_PLANNERS, mink_path, ompl_path, seed_ompl


class LibraryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        seed_ompl(84)

    def test_mink_frame_task(self):
        model = mj.MjModel.from_xml_string("""
        <mujoco><worldbody><body name="hand">
          <joint name="slide" type="slide" axis="1 0 0" range="-1 1"/>
          <geom type="sphere" size="0.01"/>
        </body></worldbody></mujoco>
        """)
        target = np.array([0.3, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
        args = model, np.zeros(1), np.array([0]), np.array([[-0.8], [0.8]]), "hand"
        path = mink_path(*args, target)
        self.assertAlmostEqual(path[0, 0], 0.0)
        self.assertAlmostEqual(path[-1, 0], target[0], delta=1e-5)
        self.assertLessEqual(np.abs(np.diff(path[:, 0])).max(), 0.08 + 1e-9)
        target[0] = 0.95
        self.assertIsNone(mink_path(*args, target))

    def test_official_planners(self):
        self.assertIs(OMPL_PLANNERS["ompl_rrt_connect"], og.RRTConnect)
        self.assertIs(OMPL_PLANNERS["ompl_prm"], og.PRM)

    def test_detour(self):
        start = np.array([-0.8, 0.0])
        goal = -start
        bounds = np.array([[-1.0, -1.0], [1.0, 1.0]])
        for name in OMPL_PLANNERS:
            with self.subTest(planner=name):
                path = ompl_path(name, start, goal, bounds, lambda q: q @ q > 0.04)
                self.assertIsNotNone(path)
                np.testing.assert_allclose(path[[0, -1]], [start, goal], atol=1e-8)
                self.assertTrue((abs(path) <= 1).all())
                self.assertTrue((np.linalg.norm(path, axis=1) > 0.20).all())

    def test_no_approximate_paths(self):
        for name in OMPL_PLANNERS:
            with self.subTest(planner=name):
                path = ompl_path(
                    name,
                    np.array([-0.8, 0.0]),
                    np.array([0.8, 0.0]),
                    np.array([[-1.0, -1.0], [1.0, 1.0]]),
                    lambda q: abs(q[0]) > 0.15,
                    timeout=0.04,
                )
                self.assertIsNone(path)


if __name__ == "__main__":
    unittest.main()
