"""Joint-space G3 grasp planning and shared validation for 29-DoF commands."""

import mink
import mujoco as mj
import numpy as np

from cpu_g3 import CONTACT_ZONE, Failure
from cpu_paths import mink_path, ompl_path
from traj_detour import is_arm_detour

CONTROL_STEPS = 5  # Dexonomy control points per 30 Hz command interval


def in_contact_zone(scene, q):
    return np.linalg.norm(scene.fk(q)[0] - scene.goal[:3]) <= CONTACT_ZONE


def check_joint_path(scene, trajectory, report):
    """Check the actual interpolated commands with no open-hand proxy.

    Allow hand-object contact in the final connected 12 mm region only. Never
    suppress self collision, limits, arm or wrist contacts. Record hand-table
    depths separately from the subsequent 300 Hz simulation measurements.
    """
    q = np.asarray(trajectory, dtype=np.float64)
    if q.ndim != 2 or q.shape[1] != 29 or len(q) < 2 or not np.isfinite(q).all():
        raise Failure("invalid_trajectory")
    if not np.allclose(q[-1, 7:], scene.goal[7:], atol=2e-5, rtol=0):
        raise Failure("finger_goal")
    dense = np.linspace(q[:-1], q[1:], CONTROL_STEPS, endpoint=False, axis=1)
    dense = np.vstack((dense.reshape(-1, 29), q[-1]))
    first = len(dense)
    while first and in_contact_zone(scene, dense[first - 1]):
        first -= 1
    report.update(
        contact_start=first, control_samples=len(dense), max_hand_table_mm=0.0
    )
    if first == len(dense):
        raise Failure("palm_goal")
    for i, command in enumerate(dense):
        hit = scene.collision(command, allow_hand_object=i >= first, report=report)
        if hit:
            report["collision_step"] = i
            raise Failure("path_" + hit)


class _FixedSceneLimit(mink.CollisionAvoidanceLimit):
    """Adapt Mink 0.0.13 velocity bounds to its displacement QP on the G3."""

    def compute_qp_inequalities(self, configuration, dt):
        result = super().compute_qp_inequalities(configuration, dt)
        active = np.isfinite(result.h)
        if not active.any():
            return mink.Constraint()
        # The evaluation object's free joint follows the robot's 29 DoFs.
        # Remove its columns so the QP cannot move it away from the fingers.
        jac = result.G[active]
        jac[:, 29:] = 0
        # This Mink version returns gain * distance / dt for collision bounds.
        return mink.Constraint(G=jac, h=result.h[active] * dt)


def _mink_limits(scene, phase):
    m = scene.m
    moving = np.flatnonzero(scene.moving_geoms).tolist()
    obj = [i for i, b in enumerate(m.geom_bodyid) if b in scene.obj and m.geom_contype[i]]
    arm = [i for i in moving if m.geom_bodyid[i] not in scene.hand]
    hand = [i for i in moving if m.geom_bodyid[i] in scene.hand]
    table = _FixedSceneLimit(
        m, [(moving, scene.table_geoms)],
        minimum_distance_from_collisions=scene.table_clearance,
        collision_detection_distance=scene.table_clearance + 0.04,
    )
    if not table.geom_id_pairs:
        raise ValueError("No active robot/table geometry pairs")
    arm_object = _FixedSceneLimit(
        m, [(arm, obj)], minimum_distance_from_collisions=0.0,
        collision_detection_distance=0.04,
    )
    hand_object = _FixedSceneLimit(
        m, [(hand, obj)], minimum_distance_from_collisions=0.0,
        collision_detection_distance=0.04,
    )

    # mj_geomDistance can report a positive value on overlapping meshes in
    # MuJoCo 3.3.3. Guard each QP iterate with the native contact manifold.
    table_ids = set(scene.table_geoms)

    def active(cfg):
        mj.mj_fwdPosition(m, cfg.data)
        for contact in cfg.data.contact:
            a, b = contact.geom
            if a in table_ids:
                a, b = b, a
            if b in table_ids and m.geom_bodyid[a] in scene.robot:
                reason = "table_clearance" if contact.dist > 0 else "table"
                raise Failure(phase + "_" + reason)
        near = phase == "grasp" and np.linalg.norm(cfg.data.xpos[scene.palm] - scene.goal[:3]) <= CONTACT_ZONE
        return [table, arm_object] if near else [table, arm_object, hand_object]

    return active


def _mink_leg(scene, start, goal, phase):
    q = scene.d.qpos.copy()
    q[scene.addr] = start
    path = mink_path(
        scene.m,
        q,
        scene.addr[:7],
        scene.bounds,
        scene.m.body(scene.palm).name,
        goal,
        fingers=scene.addr[7:],
        scene_limits=_mink_limits(scene, phase),
    )
    if path is None:
        raise Failure(phase + "_ik")
    return path


def joint_path(method, scene, start, seed, detour):
    """Plan both legs in 29 dimensions, with the actual pregrasp as waypoint."""
    if not hasattr(scene, "table_geoms"):
        scene.set_table_clearance(scene.table_clearance)
    if method == "mink":
        first = _mink_leg(scene, start, scene.pre, "pregrasp")
        second = _mink_leg(scene, first[-1], scene.goal, "grasp")
    else:
        via, end = scene.endpoints(
            start, np.random.default_rng(seed), "grasp", joint=True
        )
        bounds = scene.limits.copy()
        bounds[:, :7] = scene.bounds

        def valid(q):
            return scene.collision(q, allow_hand_object=in_contact_zone(scene, q)) is None

        first = ompl_path(
            method,
            start,
            via,
            bounds,
            lambda q: scene.collision(q) is None,
            simplify_vertices=True,
        )
        if first is None:
            raise Failure("pregrasp_search")
        second = ompl_path(method, via, end[-1], bounds, valid, simplify_vertices=True)
        if second is None:
            raise Failure("grasp_search")
    raw = np.vstack((first, second[1:]))
    if is_arm_detour(raw, **detour)[0]:
        raise Failure("detour")
    approach = scene.retime(first)
    q = np.vstack((approach, scene.retime(second)[1:]))
    return raw, q, len(approach) - 1
