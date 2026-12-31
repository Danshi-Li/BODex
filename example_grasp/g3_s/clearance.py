"""Fixed grasp screening and hard table validation. All distances are in metres."""

import numpy as np
import mujoco as mj
from cpu_g3 import Failure

CLEARANCE = 0.001


def fixed_hand(s):
    # Freeze the fingers at their requested goal and rigidly place the palm
    # in the exact requested SE(3), even if no arm IK exists. Query only
    # hand-table contacts. Neither the scene nor any solver state is mutated.
    m = s.m
    d = mj.MjData(m)
    d.qpos[:] = s.d.qpos
    d.qpos[7:29] = s.goal[7:]
    mj.mj_fwdPosition(m, d)
    target = np.empty(9)
    mj.mju_quat2Mat(target, s.goal[3:7].copy())
    rot = target.reshape(3, 3) @ d.xmat[s.palm].reshape(3, 3).T
    off = s.goal[:3] - rot @ d.xpos[s.palm]
    bodies = sorted(s.hand)
    geoms = np.flatnonzero(np.isin(m.geom_bodyid, bodies))
    for pos, mat, idx in [
        (d.xpos, d.xmat, bodies),
        (d.xipos, d.ximat, bodies),
        (d.geom_xpos, d.geom_xmat, geoms),
    ]:
        pos[idx] = pos[idx] @ rot.T + off
        mat[idx] = (rot @ mat[idx].reshape(-1, 3, 3)).reshape(-1, 9)
    for b in bodies:
        mj.mju_mat2Quat(d.xquat[b], d.xmat[b])
    np.testing.assert_allclose(d.xpos[s.palm], s.goal[:3], atol=1e-10, rtol=0)
    mj.mj_collision(m, d)
    s._fixed_d = d  # neighbor_hit() reads the same contact set
    return table_hit(s, d, hand=True)


def neighbor_hit(s):
    """Hand geoms against the surrounding (static) objects at the exact pose of the last fixed_hand() call.

    Contacts are listed up to the neighbors' planning clearance (G3_NEIGHBOR_CLEARANCE_MM, default 1 mm), so any hit violates it."""
    m, d = s.m, s._fixed_d
    neighbors, hand = set(s.neighbors), set(s.hand)
    hits = []
    for c in d.contact:
        a, b = (int(m.geom_bodyid[c.geom[0]]), int(m.geom_bodyid[c.geom[1]]))
        if b in hand:
            a, b = b, a
        if a in hand and b in neighbors:
            hits.append((float(c.dist * 1000), m.body(a).name, m.body(b).name))
    if not hits:
        return None
    mm, part, other = min(hits)
    return dict(mm=round(mm, 3), part=part, neighbor=other)


def table_hit(s, d, hand=False):
    m = s.m
    tab = set(s.table_geoms)
    parts = s.hand if hand else s.robot
    hits = []
    for c in d.contact:
        a, b = c.geom
        if a in tab:
            a, b = b, a
        if b in tab and m.geom_bodyid[a] in parts:
            hits.append((float(c.dist * 1000), m.body(m.geom_bodyid[a]).name))
    if not hits:
        return dict(status="clear")
    dist, link = min(hits)
    return dict(
        status="table" if dist <= 0 else "table_clearance", signed_mm=dist, part=link
    )


def check_pose(s, q, prefix):
    hit = s.collision(q, allow_hand_object=(prefix == "goal"))
    tab = table_hit(s, s.d) if hit != "limit" else dict(status="clear")
    if tab["status"] != "clear":
        hit = tab["status"]
    if hit:
        raise Failure(prefix + "_" + hit)


def preflight(s):
    s.set_table_clearance(CLEARANCE)
    info = fixed_hand(s)
    if info["status"] != "clear":
        raise Failure("fixed_" + info["status"])
