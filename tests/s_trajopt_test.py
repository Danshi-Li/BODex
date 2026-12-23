"""The initialization changes the quadrature, never the objective or its time scaling."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.sparse import csr_matrix

from g3_s import trajopt as tr


class Geometry:
    """Fixed geometry isolates the analytic spline residual from timing."""
    def __init__(self, cost):
        self.tol = .001
        self.anchor = None

    def __call__(self, path):
        n = len(path)
        self.z = np.zeros((n, 3))
        self.rot = Rotation.identity(n)
        self.ax = np.zeros(n)
        self.rad = np.zeros((n, 3))
        self.entered = np.zeros(n, dtype=bool)
        self.dp = np.zeros((n - 1, 3))
        self.speed = np.zeros((n - 1, 2))
        self.j = np.zeros((n, 6, 7))
        self.r = np.full((n, 4), -.008)
        self.g = np.zeros((n, 4, 29))
        self.r[1, 0] = .001
        return self

    def velocity_jac(self):
        zero = np.zeros((len(self.z) - 1, 2, 7))
        return zero, zero


class UnifiedObjectiveTest(TestCase):
    def test_both_initializations_share_fixed_arm_and_finger_weights(self):
        goal = tr.start + np.linspace(-.2, .2, tr.J)
        scene = SimpleNamespace(pre=np.r_[0.,0.,0.,1.,0.,0.,0.],
                                goal=np.r_[.1,0.,0.,1.,0.,0.,0.])
        cost = SimpleNamespace(midweights=np.ones(tr.N), rotation=Rotation.identity(),
                               axis=np.array([1.,0.,0.]), proj=np.diag([0.,1.,1.]))
        nodes = np.linspace(tr.start, goal, 3)
        with (
            patch.object(tr, "setup", return_value=(cost,np.linspace(tr.start,goal,tr.N))),
            patch.object(tr, "JointCost", return_value=cost),
            patch.object(tr, "qmat", return_value=np.tile([[-4.],[4.]], (1,tr.J))),
            patch.object(tr, "timing", return_value=3.2),
            patch.object(tr, "Geometry", Geometry),
        ):
            direct = tr.Motion(scene, goal, .1)
            vamp = tr.Motion(scene, goal, .1, vertices=nodes, via_index=1)
        self.assertEqual((len(direct.points), len(vamp.points)), (88, 30))
        self.assertIs(type(direct), type(vamp))
        ref = tr.M @ direct.init[:-1]
        self.assertGreater(np.linalg.norm(ref.reshape(-1,tr.J)[:, :7]),0)
        self.assertGreater(np.linalg.norm(ref.reshape(-1,tr.J)[:, 7:]),0)
        for motion in (direct, vamp):
            for seconds in (2.4, 4.8):
                x = direct.init.copy()
                x[-1] = seconds / 4
                v, ptr, col, data, n = motion.eval(x, True)
                np.testing.assert_allclose(v[:len(ref)], ref, atol=1.e-13)
                jac = csr_matrix((data, col, ptr),shape=(len(v),len(x)))
                self.assertEqual(jac[:len(ref),-1].nnz, 0)
                self.assertAlmostEqual(motion.eval(x,False),v[:n] @ v[:n] + np.maximum(v[n:],0).sum())
                self.assertAlmostEqual(v[-1], .470 * 3 / motion.substeps)
