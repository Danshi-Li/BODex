"""Resolve the three G3 hand targets once, before choosing a trajectory solver."""

import numpy as np
from .clearance import fixed_hand, check_pose, table_hit, neighbor_hit, CLEARANCE
from cpu_g3 import Failure
from .joint_sco import arm_goal
from .robot import start

PHASES = ("pregrasp_qpos", "grasp_qpos", "squeeze_qpos")


def translate(rec, s, um):
    out = dict(rec)
    for key in PHASES:
        # G3 uses a yaw-only change of basis. Z is shared between the frames.
        for field in (key, key + "_urdf"):
            if field in rec:
                value = out[field] = rec[field].copy()
                value[:, 2] += um / 1e6
    s.pre, s.goal = out[PHASES[0]][0], out[PHASES[1]][0]
    s.tabletop = float(out["g3_tabletop_z"].item())
    return out


def resolve(rec, s):
    """Return a fresh record, validated goal, lift in µm and IK correction in µm."""

    def clear(um):
        saved = s.goal
        try:
            for name in PHASES:
                s.goal = rec[name][0].copy()
                s.goal[2] += um / 1e6
                if fixed_hand(s).get("signed_mm", 1000 * s.table_clearance) < 1:
                    return False
            return True
        finally:
            s.goal = saved

    s.set_table_clearance(0.015)
    try:
        hi = 0
        if not clear(0):
            hi = 500
            while not clear(hi):
                hi += 500
            lo = hi - 500
            while hi - lo > 1:
                mid = (lo + hi) // 2
                if clear(mid):
                    hi = mid
                else:
                    lo = mid
    finally:
        s.set_table_clearance(CLEARANCE)
    while not clear(hi):
        hi += 1
    check_pose(s, getattr(s, "start", start), "start")
    initial = s.d.qpos.copy()
    # Hard grasp-level screening: with the hand model alone (no arm) at the exact lifted grasp pose, the planning clearance to every
    # surrounding object must hold. (Pregrasp and squeeze poses are not screened: the squeeze deliberately presses into the scene.) Checked before the arm IK, whose collision test lumps neighbors and table into "goal_table".
    out = translate(rec, s, hi)
    saved_goal = s.goal
    try:
        for name in PHASES[1:2]:
            s.goal = out[name][0].copy()
            fixed_hand(s)
            hit = neighbor_hit(s)
            if hit:
                exc = Failure("goal_neighbor")
                exc.detail = dict(hit, phase=name)
                raise exc
    finally:
        s.goal = saved_goal
    for extra in range(21):
        s.d.qpos[:] = initial
        out = translate(rec, s, hi + extra)
        if not clear(hi + extra):
            continue
        try:
            q = arm_goal(s)
        except Failure as exc:
            # This retry is only for microscopic hand IK residuals.
            if (
                str(exc) != "goal_table_clearance"
                or table_hit(s, s.d, hand=True).get("signed_mm", 0.0) < 0.98
            ):
                raise
            continue
        return out, q, hi + extra, extra
    raise Failure("goal_table_clearance")
