"""Paired stratified draws. Pregrasp and grasp have alpha=0 and 1 respectively."""

import numpy as np
from scipy.spatial.transform import Rotation, Slerp
GAP = 0.003
TOL = 0.010
COS = float(np.cos(np.deg2rad(15.0) / 2))


def endpoint_gap(distance):
    """Regrasp clearance and its derivative, for palm distances in metres."""
    width = .030 - .012
    u = np.clip((distance - .012) / width, 0., 1.)
    return GAP * u * (2 - u), 2 * GAP * (1 - u) * (u > 0) / width


def reached(pos, quat, mid):
    return np.linalg.norm(pos - mid[:3]) <= TOL and abs(quat @ mid[3:7]) >= COS


def via(pre, goal, alpha):
    v = goal[:3] - pre[:3]
    axis = v / np.linalg.norm(v)
    rot = Rotation.from_quat(np.roll(np.array([pre[3:7], goal[3:7]]), -1, axis=1))
    quat = np.roll(Slerp([0.0, 1.0], rot)(alpha).as_quat(), 1)
    return np.r_[pre[:3] + alpha * v, quat], axis
