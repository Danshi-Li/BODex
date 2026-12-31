"""Object state and contacts in Dexonomy's G3 evaluator."""

import mujoco as mj
import numpy as np

from cpu_g3 import Failure
from g3_side import SIDE

PALM_BODY = f"hand-{SIDE}_hand_C_MC"


def active_joint(env):
    m = env._model
    joint = m.body_jntadr[env._obj_active_bodyid]
    if joint < 29 or m.jnt_type[joint] != mj.mjtJoint.mjJNT_FREE:
        raise Failure("unexpected_sim_layout")
    return joint


def active_pose(env, states):
    """A view into one snapshot or an entire tape, preserving scene order."""
    q = 29 if states.shape[-1] == 36 else env._model.jnt_qposadr[active_joint(env)]
    return states[..., q:q + 7]


def contact_groups(env):
    """Keep the active object distinct from other free bodies in the evaluator."""
    cat = env._force_categories()
    if env._model.nq == 36:
        return cat
    m = env._model
    cat = cat.copy()
    cat[(cat == 2) & (m.geom_bodyid != env._obj_active_bodyid)] = 3
    return cat


def vertices(m, d, g):
    """Collision mesh in world coordinates. Use the local bounding box for primitives."""
    if m.geom_type[g] == mj.mjtGeom.mjGEOM_MESH:
        mesh = m.geom_dataid[g]
        start = m.mesh_vertadr[mesh]
        points = m.mesh_vert[start:start + m.mesh_vertnum[mesh]]
    else:
        box = m.geom_aabb[g]
        corners = 2 * np.indices((2, 2, 2)).reshape(3, -1).T - 1
        points = box[:3] + corners * box[3:]
    return points @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]


def obstacles(env, state):
    """Measured bounds at squeeze. Each container wall blocks travel separately."""
    m = env._model
    d = mj.MjData(m)
    d.qpos[:] = state
    mj.mj_fwdPosition(m, d)
    items = []
    for j in range(29, m.njnt):
        body = m.jnt_bodyid[j]
        if body == env._obj_active_bodyid:
            continue
        ids = np.flatnonzero((m.geom_bodyid == body) & ((m.geom_contype | m.geom_conaffinity) != 0))
        if not len(ids):
            continue
        points = np.concatenate([vertices(m, d, g) for g in ids])
        key = m.body(body).name.removeprefix("obj-").removesuffix("world")
        items.append(dict(key=key, bounds_m=[points.min(0), points.max(0)]))
    for g in range(m.ngeom):
        name = m.geom(g).name
        if name.startswith("table-container-"):
            points = vertices(m, d, g)
            items.append(dict(key=name, wall=True, bounds_m=[points.min(0), points.max(0)]))
    return items
