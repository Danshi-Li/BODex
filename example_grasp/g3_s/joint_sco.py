"""Joint 29-DoF CPU trajectory optimization, via upstream TrajOpt SCO / OSQP.
The two boundary nodes are constants, never edited after the solve.
"""

import copy
import numpy as np
import mujoco as mj
from scipy.sparse import diags, kron, vstack
from scipy.spatial.transform import Rotation
from scipy.interpolate import PchipInterpolator
from .grid import via
from cpu_g3 import Failure
from .robot import start
from .clearance import check_pose

N = 30
V = N - 7
J = 29
UNIT = np.eye(3)


def qmat(s):
    # Joint limits including the same arm buffer as Mink.
    lim = s.limits.copy()
    lim[:, :7] = s.bounds
    # Keep the NLP feasible set a little inside the exact simulator bounds.
    # OSQP has finite feasibility tolerance. The endpoints stay fixed.
    lim[0, 7:] += 1e-4
    lim[1, 7:] -= 1e-4
    return np.tile(lim, (1, N - 2))


def differences():
    eye_n = np.eye(N)

    def diff(order, wa, wf):
        weights = np.r_[np.full(7, wa), np.full(22, wf)]
        return kron(np.diff(eye_n, n=order, axis=0), diags(weights), format="csr")

    # Fixed native nodes, with end velocities penalized in the same optimization.
    edge = eye_n[[1, -1]] - eye_n[[0, -2]]
    return vstack(
        [
            diff(1, 1.0, 0.45),
            diff(2, 4.0, 2.0),
            diff(3, 38.0, 8.0),
            kron(edge, diags(np.r_[np.full(7, 5.0), np.full(22, 2.0)])),
        ],
        format="csr",
    )


SMOOTH = differences()


def cross(v):
    x, y, z = v
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def log_jac(phi):
    a = np.linalg.norm(phi)
    W = cross(phi)
    k = 1 / 12 if a < 1e-4 else (1 - 0.5 * a / np.tan(0.5 * a)) / a**2
    return UNIT - 0.5 * W + k * (W @ W)


class JointCost:
    def __init__(self, s, mid, axis):
        self.s = s
        self.mid = mid
        self.axis = axis
        self.proj = UNIT - np.outer(axis, axis)
        self.rotation = Rotation.from_quat(np.roll(mid[3:7], -1)).inv()
        self.midweights = np.exp(-0.5 * ((np.arange(N) - V) / 0.95) ** 2)
        self.midweights = np.sqrt(self.midweights / self.midweights.sum())
        # Keep optimizer contact margins separate from acceptance checks.
        self.model = copy.copy(s.m)
        self.model.opt.solver = mj.mjtSolver.mjSOL_NEWTON
        self.model.opt.noslip_iterations = 0
        self.d = mj.MjData(self.model)
        self.d.qpos[:] = s.d.qpos


def arm_goal(s):
    ik = s.ik(s.goal, start[:7])
    if ik is None:
        seed = s.ik(s.pre, start[:7])
        if seed is not None:
            ik = s.ik(s.goal, seed[-1])
    if ik is None:
        raise Failure("target_ik")
    q = np.r_[ik[-1], s.goal[7:]]
    check_pose(s, q, "goal")
    return q


def setup(s, goal, alpha):
    mid, axis = via(s.pre, s.goal, alpha)
    guess = s.ik(mid, goal[:7])
    if guess is None:
        guess = s.ik(mid, start[:7])
    obj = JointCost(s, mid, axis)
    path = np.linspace(start, goal, N)
    if guess is not None:
        path[:, :7] = PchipInterpolator(
            [0, V, N - 1], np.stack([start[:7], guess[-1], goal[:7]])
        )(np.arange(N))
    return obj, path
