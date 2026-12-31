"""Vertical clearance for a translating and rotating G3 grasp."""

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from .objects import PALM_BODY, active_pose


def carried_boxes(env, state):
    """Per collision geom, return the centre and half axes relative to the pivot.

    Retain the measured finger configuration under load. The IK reference
    moves this envelope rigidly. MuJoCo still checks the actual articulated
    hand, arm and object independently during execution.
    """
    model = env._model
    data = mj.MjData(model)
    data.qpos[:] = state
    mj.mj_fwdPosition(model, data)
    bodies = {model.body(PALM_BODY).id, env._obj_active_bodyid}
    for i in range(1, model.nbody):
        if model.body_parentid[i] in bodies:
            bodies.add(i)
    ids = np.flatnonzero(np.isin(model.geom_bodyid, list(bodies))
                         & ((model.geom_contype | model.geom_conaffinity) != 0))
    local = model.geom_aabb[ids]
    rot = data.geom_xmat[ids].reshape(-1, 3, 3)
    centres = data.geom_xpos[ids] + (rot @ local[:, :3, None])[:, :, 0]
    axes = rot * local[:, None, 3:]
    return centres - active_pose(env, state)[:3], axes


def required_rise(boxes, bounds, origin, delta, rotvec, progress, clearance):
    """Minimum lift for each transfer interval, in metres from the squeeze.

    Enclose each rotated box at the midpoint and bound its motion to either
    endpoint. The Z bounds now include changing heights as the hand tilts.
    The vertical trajectory is checked separately against the returned rise.
    """
    centres, axes = boxes
    mid = .5 * (progress[1:] + progress[:-1])
    rot = Rotation.from_rotvec(mid[:, None] * rotvec).as_matrix()
    translation = np.r_[delta, 0.]
    pivot = origin + mid[:, None] * translation
    centre = pivot[:, None, :] + centres @ rot.transpose(0, 2, 1)
    half = np.abs(rot[:, None] @ axes).sum(axis=-1)
    # For each world axis e, |e · (omega x point)| <= |e x omega| * radius.
    radius = np.linalg.norm(centres, axis=1) + np.linalg.norm(axes, axis=1).sum(axis=1)
    rate = np.linalg.norm(np.cross(np.eye(3), rotvec), axis=1)
    travel = np.abs(translation) + radius[:, None] * rate
    half += .5 * np.diff(progress)[:, None, None] * travel
    lo, hi = centre - half, centre + half
    bottom = lo[:, :, 2]
    required = np.zeros(len(mid))
    limiting = None
    for index, (low, high) in enumerate(bounds):
        inside = ((lo[:, :, :2] <= high[:2]) & (hi[:, :, :2] >= low[:2])).all(axis=-1)
        need = np.where(inside, high[2] + clearance - bottom, 0.).max(axis=1)
        if need.max() > required.max():
            limiting = index
        np.maximum(required, need, out=required)
    return required, limiting


def geometry(env, items, state):
    """Collect the fixed grasp and obstacle boxes once per squeeze."""
    if not items:
        return None
    return carried_boxes(env, state), np.asarray([item["bounds_m"] for item in items]), [item["key"] for item in items]


def corridor(geometry, obj, goal, rotvec, clearance, report):
    """Build the sweep for one candidate displacement and rotation."""
    delta = goal[:2] - obj[:2]
    if not np.any(rotvec) and not np.any(delta):
        return None
    scene = geometry()
    if scene is None:
        return None
    boxes, bounds, keys = scene

    def sweep(progress):
        required, limiting = required_rise(boxes, bounds, obj[:3], delta, rotvec,
                                           progress, clearance)
        report.update(required_rise_m=float(required.max()), clearance_mm=clearance * 1000)
        if limiting is not None:
            report["limiting_key"] = keys[limiting]
        return required

    return sweep
