"""Distance and pose tests on controller intervals and on recorded moving-object states."""

import hashlib

import numpy as np
import mujoco as mj
from cpu_g3 import Failure
from .grid import GAP, TOL, COS

TABLE, ROBOT, CLUTTER = 1, 2, 4


def approach_key(s, states, mid):
    """Identify one verified 300 Hz prefix, including the actual collision model.

    Change the version when altering approach acceptance rules. Never use a
    downsampled trajectory or a source pathname to authorize a cache hit.
    """
    model = np.zeros(mj.mj_sizeModel(s.m), dtype=np.uint8)
    mj.mj_saveModel(s.m, buffer=model)
    digest = hashlib.sha256(b"G3-S-approach-v1")
    digest.update(mj.__version__.encode())
    digest.update(model)
    for value in ((GAP, TOL, COS), s.goal, mid, states):
        digest.update(np.ascontiguousarray(value, dtype=np.float64))
    return digest.hexdigest()


def environment_hit(s):
    """Classify all current contacts together, with table violations first."""
    # Geometry membership is fixed for the lifetime of this planning scene.
    flags = getattr(s, "_environment_flags", None)
    if flags is None:
        flags = np.zeros(len(s.m.geom_bodyid), dtype=np.uint8)
        flags[list(s.table_geoms)] = TABLE
        flags[np.isin(s.m.geom_bodyid, list(s.robot))] = ROBOT
        flags[list(s.obstacle_geoms)] = CLUTTER
        s._environment_flags = flags
    pairs = s.d.contact.geom
    kinds = flags[pairs[:, 0]] | flags[pairs[:, 1]]
    if np.any(kinds == (TABLE | ROBOT)):  # Include positive clearance margins.
        return "table"
    if np.any(kinds == (ROBOT | CLUTTER)):
        return "neighbor_collision"
    return None


def check_environment(s):
    hit = environment_hit(s)
    if hit:
        raise Failure(hit)


def geom_sets(s):
    m = s.m

    def parts(group):
        return np.flatnonzero(
            np.isin(m.geom_bodyid, list(group))
            & ((m.geom_contype | m.geom_conaffinity) != 0)
        )

    hand = parts(s.hand)
    obj = parts(s.obj)
    h, o = np.meshgrid(hand, obj, indexing="ij")
    collide = (m.geom_contype[h] & m.geom_conaffinity[o]) | (
        m.geom_conaffinity[h] & m.geom_contype[o]
    )
    return h[collide != 0], o[collide != 0]


def measure(s, q, mid, hz, init, *, check_environment_contacts=False):
    obj = s.obj_adr
    m, d = s.m, s.d
    h, o = geom_sets(s)
    assert len(h) > 0
    bounds = m.geom_rbound[h] + m.geom_rbound[o]
    d.qpos[:] = init
    out = np.empty((len(q), 6))
    first_link = None
    for i, pose in enumerate(q):
        d.qpos[: len(pose)] = pose
        mj.mj_fwdPosition(m, d)
        if check_environment_contacts:
            check_environment(s)
        pos = d.xpos[s.palm]
        best = 0.020
        dv = d.geom_xpos[h] - d.geom_xpos[o]
        possible = np.flatnonzero(np.einsum("ij,ij->i", dv, dv) < (bounds + best) ** 2)
        for j in possible:
            best = min(best, mj.mj_geomDistance(m, d, int(h[j]), int(o[j]), best, None))
            if best <= 0:
                break
        hit = False
        for c in d.contact:
            if c.dist > 0:
                continue
            b, k = m.geom_bodyid[c.geom]
            if b in s.obj:
                b, k = k, b
            if b in s.hand and k in s.obj:
                hit = True
                best = 0.0
                if first_link is None:
                    first_link = m.body(b).name
                break
        out[i] = [
            np.linalg.norm(pos - mid[:3]) * 1000,
            abs(d.xquat[s.palm] @ mid[3:7]),
            np.linalg.norm(pos - s.goal[:3]) * 1000,
            max(0.0, 1000 * best),
            np.linalg.norm(d.qpos[obj:obj+2] - init[obj:obj+2]) * 1000,
            float(hit),
        ]
    match = (out[:, 0] <= 1000 * TOL) & (out[:, 1] >= COS)
    idx = np.flatnonzero(match)
    entered = bool(len(idx))
    j = idx[0] if entered else len(out) - 1
    # Include the first matching sample, never interpret the final goal as a fallback.
    pre = out[: j + 1, 3]
    t = lambda k: float((len(out) - 1 - k) / hz)
    contact = np.flatnonzero(out[:, 5])
    r = dict(
        enter=entered,
        closest_mm=float(min(out[:, 0])),
        gap_mm=float(pre.min()),
        min_all_mm=float(min(out[:, 3])),
        touch_before=bool(out[: j + 1, 5].any()),
        contact_prior12=bool(out[out[:, 2] > 12.0, 5].any()),
        moved_before_mm=float(max(out[: j + 1, 4])),
        obj_xy_mm=float(out[:, 4].max()),
        gap_ext_mm=float(out[(np.arange(len(out)) <= j) | (out[:, 2] > 12.0), 3].min()),
    )
    if entered:
        r.update(arrival_s=t(j), arrival_gap_mm=float(pre[-1]))
    if len(contact):
        r.update(
            link=first_link,
            touch_s=t(contact[0]),
            touch_goal_mm=float(out[contact[0], 2]),
        )
    outside = np.flatnonzero(out[:, 2] > 12.0)
    if len(outside):
        r["gap_to12_mm"] = float(np.min(out[: outside[-1] + 1, 3]))
    return r, out
