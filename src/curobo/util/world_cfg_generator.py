import functools
import os
import zlib

import copy

import numpy as np
import transforms3d
import trimesh
from glob import glob
from scipy.spatial import ConvexHull, cKDTree

from torch.utils.data import Dataset, DataLoader
from torch.utils.data._utils.collate import default_collate

try:
    from curobo.util.logger import log_warn
    from curobo.util_file import load_json, load_scene_cfg, join_path, get_assets_path
except ImportError:
    from bodex_paths import load_json, load_scene_cfg, join_path, get_assets_path, log_warn


def numpy_quaternion_to_matrix(quaternions: np.ndarray) -> np.ndarray:
    """
    Convert rotations given as quaternions to rotation matrices.

    Args:
        quaternions: quaternions with real part first,
            as tensor of shape (..., 4).

    Returns:
        Rotation matrices as tensor of shape (..., 3, 3).
    """
    r, i, j, k = np.split(quaternions, 4, -1)

    two_s = 2.0 / (quaternions * quaternions).sum(-1, keepdims=True)

    o = np.stack(
        (
            1 - two_s * (j * j + k * k),
            two_s * (i * j - k * r),
            two_s * (i * k + j * r),
            two_s * (i * j + k * r),
            1 - two_s * (i * i + k * k),
            two_s * (j * k - i * r),
            two_s * (i * k - j * r),
            two_s * (j * k + i * r),
            1 - two_s * (i * i + j * j),
        ),
        -1,
    )

    return o.reshape(quaternions.shape[:-1] + (3, 3))


class GraspConfigDataset(Dataset):
    def __init__(self, type, template_path, start, end):
        assert type == "grasp"
        template_path = join_path(get_assets_path(), template_path)
        self.grasp_path_lst = np.random.permutation(sorted(glob(template_path, recursive=True)))[
            start:end
        ]
        log_warn(
            f"From {template_path} get {len(self.grasp_path_lst)} grasps. Start: {start}, End: {end}."
        )
        return

    def __len__(self):
        return len(self.grasp_path_lst)

    def __getitem__(self, index):
        full_path = self.grasp_path_lst[index]
        cfg = np.load(full_path, allow_pickle=True).item()
        scene_cfg = load_scene_cfg(cfg["scene_path"][0])
        for k, v in cfg.items():
            cfg[k] = v[0]
        cfg["save_prefix"] = scene_cfg["scene_id"] + "_"
        return cfg


# Nominal tabletop at z=0.77. Each grasp picks one of the fixed scales recorded
# for its table asset in G3_TABLE_SCALE_FILE; the object is lifted onto the
# scaled tabletop. The cuboid is thick enough that its bottom sits on the z=0
# ground. Object bottoms stay on that top.
G3_TABLE_DIMS = [0.50, 0.66, 0.77]
G3_TABLE_POSE = [0.70, -0.45, 0.385, 1, 0, 0, 0.0]
G3_POSE_SHIFT = np.array([-0.10, -0.45, 0.77])
# omni_chassis_joint is mounted with rpy 0 on both g3_sharpa and g3_sharpa_left,
# so the URDF chassis origin is (0, -0.45, 0) and its +X is world +X.
G3_BASE_POS = np.array([0.0, -0.45, 0.0])
# Nominal chassis offset from the URDF origin, per arm side. X is half of the
# 0.1475 m the fitted chassis spheres can advance before touching the table;
# Y moves the chassis 5 cm toward the arm's side so its shoulder nears the object.
G3_NOMINAL_OFFSET = {"right": (0.074, 0.05), "left": (0.074, -0.05)}
G3_BASE_XY_RADIUS = 0.10
# Random chassis offset along +X beyond the nominal offset stays below this, so
# the chassis spheres keep clear of the table.
G3_BASE_MAX_FORWARD = 0.05
# Base yaw (deg): truncated normal (mean, low, high). It turns the arm's shoulder
# toward the table.
G3_BASE_YAW_DEG = {"right": (10.0, -5.0, 25.0), "left": (-10.0, -25.0, 5.0)}
# Arm link1 origin in the robot root frame at the nominal (unrandomized) G3 posture.
G3_SHOULDER_POS = {
    "right": np.array([0.0527, -0.6584, 1.1408]),
    "left": np.array([0.0527, -0.2416, 1.1408]),
}
G3_GRASP_YAW_LIMIT = np.deg2rad(60.0)
# plan_mogen_dexonomy rejects a pregrasp palm farther than this from the shoulder.
G3_MAX_REACH = 0.6
# Object XY randomization on the tabletop, done after the chassis is sampled.
# Palm targets keep this margin inside G3_MAX_REACH, and the object centre stays
# at least G3_OBJ_MIN_REACH_XY from the shoulder in XY so the arm need not fold
# tight. The object footprint keeps G3_OBJ_EDGE_MARGIN inside the tabletop edge.
G3_OBJ_REACH_MARGIN = 0.03
G3_OBJ_MIN_REACH_XY = 0.25
G3_OBJ_EDGE_MARGIN = 0.02
G3_OBJ_XY_TRIES = 64
# The object centre must sit over a tabletop cell within G3_TABLETOP_TOL of the
# tabletop height. Its footprint may cover shallow dips down to G3_TABLETOP_DIP
# below it (decomposition noise), but no edge, hole or raised cell. The
# heightmap has G3_TOP_GRID_STEP cells once the table is placed.
G3_TABLETOP_TOL = 0.01
G3_TABLETOP_DIP = 0.03
G3_TOP_GRID_STEP = 0.01
G3_TABLETOP_Z = G3_TABLE_POSE[2] + 0.5 * G3_TABLE_DIMS[2]
# Edge of the cuboid nearest the robot: x = G3_TABLE_FRONT_X, centred at G3_TABLE_POSE[1].
G3_TABLE_FRONT_X = G3_TABLE_POSE[0] - 0.5 * G3_TABLE_DIMS[0]
# Each <id>/simready_asset holds assets/Table_<id>/ (visual mesh and
# normalization.json in the asset frame: +X toward the user-facing long edge,
# Z up, legs at z=0) and model/decomposition/*.stl (convex collision pieces in
# the 3DGS scene frame).
G3_TABLE_ASSET_DIR = os.path.abspath(
    os.environ.get(
        "BODEX_G3_TABLE_ASSET_DIR",
        os.path.join(os.path.dirname(__file__), "../../../../../assets/object/table_3dgs"),
    )
)
# Each <name>/ holds config.json and model/ either directly or under
# simready_asset/. Meshes are in the asset frame: Z up, legs at z=0, centred in
# XY. No side is marked as user-facing, so one of the two long edges is picked.
G3_TABLE_MESH_DIR = os.path.abspath(
    os.environ.get(
        "BODEX_G3_TABLE_MESH_DIR",
        os.path.join(os.path.dirname(__file__), "../../../../../assets/object/table_mesh"),
    )
)
# {"assets": {"3dgs" | "mesh": {<asset dir name>: {"top_z", "tabletop_z", "scale"}}}}
# with three fixed scales per asset; scale * top_z = tabletop_z.
G3_TABLE_SCALE_FILE = os.path.abspath(
    os.environ.get(
        "BODEX_G3_TABLE_SCALE_FILE",
        os.path.join(os.path.dirname(__file__), "../../../../../assets/object/table_scales.json"),
    )
)
# plan_mogen_dexonomy reserves 64 cuRobo mesh slots; the object takes one.
G3_TABLE_MAX_PIECES = 48


def _g3_pose_shift(tabletop_z=None):
    shift = G3_POSE_SHIFT.copy()
    if tabletop_z is not None:
        shift[2] = tabletop_z
    return shift


def _g3_turn_pose(pose, tabletop_z=None):
    out = np.array(pose, dtype=np.float64, copy=True).reshape(-1)
    out[:3] += _g3_pose_shift(tabletop_z)
    return out


def _g3_turn_qpos(qpos, tabletop_z=None):
    out = np.array(qpos, dtype=np.float64, copy=True)
    out[..., :3] += _g3_pose_shift(tabletop_z)
    return out


def _g3_cuboid_table(tabletop_z=None):
    """Dims and pose of the fallback cuboid whose top is at tabletop_z."""
    z = G3_TABLETOP_Z if tabletop_z is None else float(tabletop_z)
    dims = [G3_TABLE_DIMS[0], G3_TABLE_DIMS[1], z]
    pose = np.array(G3_TABLE_POSE, dtype=np.float64)
    pose[2] = 0.5 * z
    return dims, pose


def _g3_heightmap(convex_vertices, top_z):
    """Top surface height of a table on an XY grid, in its unscaled asset frame.

    Each piece is a convex hull, so its top over (x, y) is the lowest upward
    face plane there. The grid step is G3_TOP_GRID_STEP once the asset is scaled
    so top_z lands on G3_TABLETOP_Z; cells over no piece get -inf.
    """
    lo = np.min([v.min(0) for v in convex_vertices], axis=0)
    hi = np.max([v.max(0) for v in convex_vertices], axis=0)
    step = G3_TOP_GRID_STEP * top_z / G3_TABLETOP_Z
    gx, gy = np.meshgrid(np.arange(lo[0], hi[0] + step, step), np.arange(lo[1], hi[1] + step, step))
    xy = np.stack([gx.ravel(), gy.ravel()], axis=1)
    height = np.full(len(xy), -np.inf)
    for vert in convex_vertices:
        inside = np.all((xy >= vert.min(0)[:2]) & (xy <= vert.max(0)[:2]), axis=1)
        if not inside.any():
            continue
        try:
            eq = ConvexHull(vert).equations
        except Exception:
            continue
        p = xy[inside]
        up, down = eq[eq[:, 2] > 1e-6], eq[eq[:, 2] < -1e-6]
        wall = eq[np.abs(eq[:, 2]) <= 1e-6]
        top = ((-(p @ up[:, :2].T) - up[:, 3]) / up[:, 2]).min(1)
        ok = np.ones(len(p), dtype=bool)
        if len(down):
            ok &= top >= ((-(p @ down[:, :2].T) - down[:, 3]) / down[:, 2]).max(1) - 1e-9
        if len(wall):
            ok &= np.all(p @ wall[:, :2].T + wall[:, 3] <= 1e-9, axis=1)
        height[np.flatnonzero(inside)[ok]] = np.maximum(height[inside][ok], top[ok])
    return xy, height


def _g3_tabletop_support(heightmap, rot, offset, scale, tabletop_z):
    """Where an object can rest on a placed table, in the table frame.

    `rot` (2x2) and `offset` place the asset-frame grid; heights scale by
    `scale`. `on_top` holds the cells the object centre may sit over and
    `blocked` the cells its footprint must avoid.
    """
    xy, height = heightmap
    xy = xy @ np.asarray(rot).T + np.asarray(offset)
    rel = height * scale - tabletop_z
    on_top = np.abs(rel) <= G3_TABLETOP_TOL
    blocked = (rel > G3_TABLETOP_TOL) | (rel < -G3_TABLETOP_DIP)
    if not on_top.any():
        return None
    return {
        "lo": xy[on_top].min(0),
        "hi": xy[on_top].max(0),
        "grid_lo": xy.min(0),
        "grid_hi": xy.max(0),
        "on_top": cKDTree(xy[on_top]),
        "blocked": cKDTree(xy[blocked]) if blocked.any() else None,
    }


def _yaw_matrix(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _signed_angle(xy, ref_xy):
    v = np.asarray(xy, dtype=np.float64)
    r = np.asarray(ref_xy, dtype=np.float64)
    v = v / np.linalg.norm(v)
    r = r / np.linalg.norm(r)
    return float(np.arctan2(r[0] * v[1] - r[1] * v[0], np.dot(r, v)))


def _g3_rng(path):
    """Per-grasp generator. BODEX_G3_ROUND > 0 gives retries of a grasp new samples."""
    key = str(path)
    round_id = int(os.environ.get("BODEX_G3_ROUND", "0"))
    if round_id:
        key += f"#round{round_id}"
    return np.random.default_rng(zlib.adler32(key.encode("utf-8")) & 0xFFFFFFFF)


def _g3_randomize_base_enabled():
    return os.environ.get("BODEX_RANDOMIZE_G3_BASE", "1").lower() not in ("0", "false", "no")


def _g3_side(hand_name):
    return "left" if "left" in str(hand_name) else "right"


def _truncated_normal(rng, mean, std, low, high):
    """Rejection sampling of a normal restricted to [low, high]."""
    x = float(rng.normal(mean, std))
    while not low <= x <= high:
        x = float(rng.normal(mean, std))
    return x


def _g3_base_yaw_std():
    return np.deg2rad(float(os.environ.get("BODEX_G3_BASE_YAW_STD_DEG", "10")))


def _clutter_base_forward():
    """Clutter mode: how far (m) the chassis distribution is moved toward the table. The largest chassis x offset stays the same
    (the random forward allowance shrinks by this amount), so the chassis spheres still clear the table."""
    return float(os.environ.get("BODEX_CLUTTER_BASE_FORWARD", "0")) if _clutter_mode() else 0.0


def _g3_nominal_offset(side):
    x, y = G3_NOMINAL_OFFSET[side]
    return np.array([x + _clutter_base_forward(), y])


def _sample_g3_base(rng, side):
    """Chassis XY inside a 10 cm disk around the nominal offset, and a truncated-normal yaw.

    The disk is cut at G3_BASE_MAX_FORWARD along +X by rejection.
    """
    while True:
        theta = float(rng.uniform(0.0, 2.0 * np.pi))
        radius = G3_BASE_XY_RADIUS * np.sqrt(float(rng.uniform(0.0, 1.0)))
        if radius * np.cos(theta) <= G3_BASE_MAX_FORWARD - _clutter_base_forward():
            break
    mean, low, high = np.deg2rad(G3_BASE_YAW_DEG[side])
    yaw = _truncated_normal(rng, mean, _g3_base_yaw_std(), low, high)
    nominal = _g3_nominal_offset(side)
    return nominal + np.array([radius * np.cos(theta), radius * np.sin(theta)]), yaw


def _g3_grasp_yaw_std():
    return np.deg2rad(float(os.environ.get("BODEX_G3_GRASP_YAW_STD_DEG", "20")))


def _g3_grasp_yaw(rng, hand_z_xy, ref_xy):
    """Sample a yaw that sets the angle from ref_xy to the projected hand +Z.

    The target angle is a normal centered on ref_xy, truncated to +-60 deg.
    """
    target = _truncated_normal(rng, 0.0, _g3_grasp_yaw_std(), -G3_GRASP_YAW_LIMIT, G3_GRASP_YAW_LIMIT)
    if np.linalg.norm(hand_z_xy) < 1e-8:
        return 0.0
    current = _signed_angle(hand_z_xy, ref_xy)
    return target - current


def _rotate_poses(poses, pivot, rot):
    out = np.array(poses, dtype=np.float64, copy=True)
    flat = out.reshape(-1, out.shape[-1])
    flat[:, :3] = pivot + np.einsum("ij,nj->ni", rot, flat[:, :3] - pivot)
    mats = numpy_quaternion_to_matrix(flat[:, 3:7])
    mats = np.einsum("ij,njk->nik", rot, mats)
    flat[:, 3:7] = np.stack([transforms3d.quaternions.mat2quat(m) for m in mats], axis=0)
    return flat.reshape(out.shape)


def _into_nominal_base(poses, base_xy, base_yaw):
    """Rewrite world poses into the nominal chassis frame.

    The chassis has already been moved by base_xy and yawed by base_yaw. The
    robot model stays at the nominal URDF pose, so the scene is expressed in
    that frame. This does not change the angle between the hand and the
    randomized chassis +X.
    """
    rot = _yaw_matrix(-base_yaw)
    origin = G3_BASE_POS + np.array([base_xy[0], base_xy[1], 0.0])
    out = np.array(poses, dtype=np.float64, copy=True)
    flat = out.reshape(-1, out.shape[-1])
    flat[:, :3] = G3_BASE_POS + np.einsum("ij,nj->ni", rot, flat[:, :3] - origin)
    mats = numpy_quaternion_to_matrix(flat[:, 3:7])
    mats = np.einsum("ij,njk->nik", rot, mats)
    flat[:, 3:7] = np.stack([transforms3d.quaternions.mat2quat(m) for m in mats], axis=0)
    return flat.reshape(out.shape)


def _g3_base_pose(base_delta):
    """Robot root pose in the table frame after moving the chassis by base_delta.

    The chassis origin goes to G3_BASE_POS + (dx, dy) and turns by yaw about it;
    this is the inverse of _into_nominal_base.
    """
    if base_delta is None:
        return np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
    dx, dy, yaw = base_delta
    pos = G3_BASE_POS + np.array([dx, dy, 0.0]) - _yaw_matrix(yaw) @ G3_BASE_POS
    return np.array([*pos, np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])


def _g3_shoulder(shoulder_root, base_delta):
    """Shoulder in the table frame for this chassis pose; shoulder_root is in the robot root frame."""
    root = _g3_base_pose(base_delta)
    return root[:3] + _yaw_matrix(base_delta[2]) @ np.asarray(shoulder_root, dtype=np.float64)


def _g3_align_grasp_yaw(cfg, scene_cfg, rng, shoulder_xy):
    """Spin the object and its grasp poses together around the object's vertical axis.

    The target grasp's Sharpa +Z, projected onto the XY plane, ends at a sampled
    angle from the shoulder-to-object direction. `shoulder_xy` is in the table
    frame, after the chassis pose has been sampled; spinning about the object
    does not change that direction.
    """
    grasp = np.asarray(cfg["grasp_qpos"], dtype=np.float64)
    hand_rot = numpy_quaternion_to_matrix(grasp.reshape(-1, grasp.shape[-1])[-1, 3:7])
    obj_name = scene_cfg["task"]["obj_name"]
    obj_pose = np.asarray(scene_cfg["scene"][obj_name]["pose"], dtype=np.float64)
    to_obj = obj_pose[:2] + G3_POSE_SHIFT[:2] - shoulder_xy
    yaw = _g3_grasp_yaw(rng, hand_rot[:2, 2], to_obj)
    rot = _yaw_matrix(yaw)
    pivot = obj_pose[:3].copy()
    scene_cfg["scene"][obj_name]["pose"] = _rotate_poses(obj_pose, pivot, rot)
    if "obj_pose" in cfg:
        cfg["obj_pose"] = _rotate_poses(np.asarray(cfg["obj_pose"]), pivot, rot).reshape(-1)
    for key in ("pregrasp_qpos", "grasp_qpos", "squeeze_qpos"):
        if key not in cfg:
            continue
        cfg[key] = _rotate_poses(cfg[key], pivot, rot)
    return yaw


_G3_GRASP_KEYS = ("pregrasp_qpos", "grasp_qpos", "squeeze_qpos")


def _g3_randomize_obj_xy_enabled():
    return os.environ.get("BODEX_RANDOMIZE_G3_OBJ_XY", "1").lower() not in ("0", "false", "no")


@functools.lru_cache(maxsize=None)
def _g3_obj_xy_radius(file_path, scale, quat):
    """XY radius of the posed object mesh about its origin; spinning about Z keeps it."""
    vert = np.asarray(trimesh.load(file_path, force="mesh").vertices) * np.asarray(scale)
    vert = vert @ numpy_quaternion_to_matrix(np.asarray(quat)).T
    return float(np.linalg.norm(vert[:, :2], axis=1).max())


def _g3_shift_obj_xy(cfg, scene_cfg, delta_xy):
    """Move the object and its grasp poses together by delta_xy in place."""
    obj_cfg = scene_cfg["scene"][scene_cfg["task"]["obj_name"]]
    obj_cfg["pose"] = np.array(obj_cfg["pose"], dtype=np.float64, copy=True)
    obj_cfg["pose"][:2] += delta_xy
    if "obj_pose" in cfg:
        cfg["obj_pose"] = np.array(cfg["obj_pose"], dtype=np.float64, copy=True)
        cfg["obj_pose"].reshape(-1)[:2] += delta_xy
    for key in _G3_GRASP_KEYS:
        if key in cfg:
            cfg[key] = np.array(cfg[key], dtype=np.float64, copy=True)
            cfg[key][..., :2] += delta_xy


def _g3_palm_targets(cfg, tabletop_z):
    """Table-frame palm positions the arm must reach: the two pregrasp frames that
    plan_mogen_dexonomy checks, plus the grasp and squeeze frames."""
    pos = []
    for key, rows in (("pregrasp_qpos", slice(0, 2)), ("grasp_qpos", slice(None)), ("squeeze_qpos", slice(None))):
        if key in cfg:
            q = np.asarray(cfg[key], dtype=np.float64)
            pos.append(q.reshape(-1, q.shape[-1])[rows, :3])
    return np.concatenate(pos, axis=0) + _g3_pose_shift(tabletop_z)


def _g3_place_obj_xy(cfg, scene_cfg, rng, yaw_rng, shoulder, table):
    """Move the object to a random XY on the tabletop that this chassis pose reaches.

    Called after the chassis is sampled and before _g3_align_grasp_yaw. The
    object centre must be over the tabletop and its footprint plus
    G3_OBJ_EDGE_MARGIN clear of edges, holes and anything raised (see
    _g3_tabletop_support), and after the grasp
    yaw is aligned every palm target must stay within
    G3_MAX_REACH - G3_OBJ_REACH_MARGIN of the shoulder (table frame, see _g3_shoulder).
    Candidates are uniform in the reachable part of the top. Z is unchanged.
    Returns the applied XY offset; zero when no candidate is found.
    """
    support = table.get("top_support")
    if support is None:
        log_warn(f"No tabletop at {table['tabletop_z']:.3f} m on {table['id']}; keeping the scene XY")
        return np.zeros(2)
    tabletop_z = table["tabletop_z"]
    obj_name = scene_cfg["task"]["obj_name"]
    obj_cfg = scene_cfg["scene"][obj_name]
    obj_pose = np.asarray(obj_cfg["pose"], dtype=np.float64)
    radius = _g3_obj_xy_radius(
        obj_cfg["file_path"],
        tuple(np.asarray(obj_cfg["scale"], dtype=np.float64).reshape(-1).tolist()),
        tuple(obj_pose[3:7].tolist()),
    )
    clearance = radius + G3_OBJ_EDGE_MARGIN

    reach = G3_MAX_REACH - G3_OBJ_REACH_MARGIN
    obj_xy = obj_pose[:2] + G3_POSE_SHIFT[:2]
    palm = _g3_palm_targets(cfg, tabletop_z)
    # Bound on the object centre's XY distance from the shoulder: the palm
    # targets keep their XY offsets from it, and none is below the lowest one.
    palm_off = np.linalg.norm(palm[:, :2] - obj_xy, axis=1).max()
    drop = shoulder[2] - palm[:, 2].min()
    if drop >= reach:
        log_warn(f"No reachable tabletop XY for {obj_name}; keeping the scene XY")
        return np.zeros(2)
    reach_xy = np.sqrt(reach**2 - max(drop, 0.0) ** 2) + palm_off
    lo = np.maximum.reduce([support["lo"], support["grid_lo"] + clearance, shoulder[:2] - reach_xy])
    hi = np.minimum.reduce([support["hi"], support["grid_hi"] - clearance, shoulder[:2] + reach_xy])
    if np.any(lo >= hi):
        log_warn(f"No reachable tabletop XY for {obj_name}; keeping the scene XY")
        return np.zeros(2)

    for _ in range(G3_OBJ_XY_TRIES):
        xy = rng.uniform(lo, hi)
        dist_xy = np.linalg.norm(xy - shoulder[:2])
        if dist_xy < G3_OBJ_MIN_REACH_XY or dist_xy > reach_xy:
            continue
        if support["on_top"].query(xy)[0] > G3_TOP_GRID_STEP:
            continue
        if support["blocked"] is not None and support["blocked"].query(xy)[0] < clearance:
            continue
        delta = xy - obj_xy
        trial_cfg = {k: cfg[k] for k in (*_G3_GRASP_KEYS, "obj_pose") if k in cfg}
        trial_scene = {"task": scene_cfg["task"], "scene": {obj_name: dict(obj_cfg)}}
        _g3_shift_obj_xy(trial_cfg, trial_scene, delta)
        _g3_align_grasp_yaw(trial_cfg, trial_scene, copy.deepcopy(yaw_rng), shoulder[:2])
        palm = _g3_palm_targets(trial_cfg, tabletop_z)
        if np.linalg.norm(palm - shoulder, axis=1).max() <= reach:
            _g3_shift_obj_xy(cfg, scene_cfg, delta)
            return delta
    log_warn(f"No reachable tabletop XY for {obj_name}; keeping the scene XY")
    return np.zeros(2)


# ---------------------------------------------------------------------------------------------------------------------
# Clutter mode (BODEX_SCENE_MODE=clutter): every object of the scene is loaded (no container) and the scene moves as one rigid
# body, so the relative poses of the objects never change. Tabletop experiments do not use any of this.
def _clutter_mode():
    return os.environ.get("BODEX_SCENE_MODE", "tabletop").lower() == "clutter"


def _clutter_clearance():
    """Extra distance (m) the arm/hand must keep from NON-target objects; 0 = plain collision-free."""
    return float(os.environ.get("BODEX_CLUTTER_CLEARANCE", "0"))


G3_CLUTTER_XY_TRIES = 128


def _clutter_objects(scene_cfg):
    """Everything that moves with the scene: rigid objects and (pile) the static container."""
    return [(k, v) for k, v in scene_cfg["scene"].items() if v.get("type") in ("rigid_object", "clutter_container")]


def _clutter_footprints(scene_cfg):
    """{key: XY radius of the posed object about its own origin}."""
    out = {}
    for key, o in _clutter_objects(scene_cfg):
        if o["type"] != "rigid_object":
            continue
        pose = np.asarray(o["pose"], dtype=np.float64)
        out[key] = _g3_obj_xy_radius(
            o["file_path"], tuple(np.asarray(o["scale"], dtype=np.float64).reshape(-1).tolist()), tuple(pose[3:7].tolist())
        )
    return out


def _clutter_shift_xy(cfg, scene_cfg, delta_xy):
    """Move every object and the grasp poses together by delta_xy in place."""
    for _, o in _clutter_objects(scene_cfg):
        o["pose"] = np.array(o["pose"], dtype=np.float64, copy=True)
        o["pose"][:2] += delta_xy
    if "obj_pose" in cfg:
        cfg["obj_pose"] = np.array(cfg["obj_pose"], dtype=np.float64, copy=True)
        cfg["obj_pose"].reshape(-1)[:2] += delta_xy
    for key in _G3_GRASP_KEYS:
        if key in cfg:
            cfg[key] = np.array(cfg[key], dtype=np.float64, copy=True)
            cfg[key][..., :2] += delta_xy


def _clutter_align_grasp_yaw(cfg, scene_cfg, rng, shoulder_xy):
    """_g3_align_grasp_yaw for a clutter scene: spin ALL objects with the grasp about the target's vertical axis."""
    grasp = np.asarray(cfg["grasp_qpos"], dtype=np.float64)
    hand_rot = numpy_quaternion_to_matrix(grasp.reshape(-1, grasp.shape[-1])[-1, 3:7])
    target = scene_cfg["task"]["obj_name"]
    obj_pose = np.asarray(scene_cfg["scene"][target]["pose"], dtype=np.float64)
    to_obj = obj_pose[:2] + G3_POSE_SHIFT[:2] - shoulder_xy
    yaw = _g3_grasp_yaw(rng, hand_rot[:2, 2], to_obj)
    rot = _yaw_matrix(yaw)
    pivot = obj_pose[:3].copy()
    for _, o in _clutter_objects(scene_cfg):
        o["pose"] = _rotate_poses(np.asarray(o["pose"], dtype=np.float64), pivot, rot)
    if "obj_pose" in cfg:
        cfg["obj_pose"] = _rotate_poses(np.asarray(cfg["obj_pose"]), pivot, rot).reshape(-1)
    for key in _G3_GRASP_KEYS:
        if key in cfg:
            cfg[key] = _rotate_poses(cfg[key], pivot, rot)
    return yaw


def _clutter_edge_margin():
    """Clearance (m) kept between every object footprint and the tabletop edge / holes / raised parts."""
    return float(os.environ.get("BODEX_CLUTTER_EDGE_MARGIN", str(G3_OBJ_EDGE_MARGIN)))


def _clutter_all_on_table(scene_cfg, radii, support):
    """Every object centre is over the tabletop and its footprint clears edges, holes and anything raised.

    Scene poses are in the scene frame; the table support lives in the table frame (scene + G3_POSE_SHIFT)."""
    margin = _clutter_edge_margin()
    has_container = any(o["type"] == "clutter_container" for _, o in _clutter_objects(scene_cfg))
    for key, o in _clutter_objects(scene_cfg):
        if has_container and o["type"] == "rigid_object":
            continue  # the objects stand inside the container: the container standing on the table is the condition
        if o["type"] == "clutter_container":
            # Every outer corner of the container must stand on the table (with the same margin).
            from dexonomy.util.clutter_scene import container_xy_hull

            pose = np.asarray(o["pose"], dtype=np.float64)
            hull = container_xy_hull(o["parts"])
            rot = numpy_quaternion_to_matrix(pose[3:7])[:2, :2]
            margin = float(os.environ.get("BODEX_CLUTTER_CONTAINER_MARGIN", "0.03"))
            for pt in hull @ rot.T + pose[:2] + G3_POSE_SHIFT[:2]:
                if np.any(pt < support["grid_lo"] + margin) or np.any(pt > support["grid_hi"] - margin):
                    return False
                if np.any(pt < support["lo"]) or np.any(pt > support["hi"]):
                    return False
                if support["on_top"].query(pt)[0] > G3_TOP_GRID_STEP:
                    return False
                if support["blocked"] is not None and support["blocked"].query(pt)[0] < margin:
                    return False
            continue
        xy = np.asarray(o["pose"], dtype=np.float64)[:2] + G3_POSE_SHIFT[:2]
        clearance = radii[key] + margin
        if np.any(xy < support["grid_lo"] + clearance) or np.any(xy > support["grid_hi"] - clearance):
            return False
        if np.any(xy < support["lo"]) or np.any(xy > support["hi"]):
            return False
        if support["on_top"].query(xy)[0] > G3_TOP_GRID_STEP:
            return False
        if support["blocked"] is not None and support["blocked"].query(xy)[0] < clearance:
            return False
    return True


def _clutter_min_reach_xy():
    """Smallest shoulder-to-target XY distance (m) of a clutter placement (default G3_OBJ_MIN_REACH_XY)."""
    return float(os.environ.get("BODEX_CLUTTER_MIN_REACH_XY", str(G3_OBJ_MIN_REACH_XY)))


def _clutter_place_retries():
    """How many (table, chassis, placement) draws a clutter scene gets before it is called unplaceable (default 4; 1 = the
    old single draw). The first draw is the unconditioned one."""
    return max(1, int(os.environ.get("BODEX_CLUTTER_PLACE_RETRIES", "4")))


def _clutter_place_xy(cfg, scene_cfg, rng, yaw_rng, shoulder, table):
    """_g3_place_obj_xy for a clutter scene. The target is moved to a random reachable XY of the tabletop, the whole scene
    follows and is spun about the target (grasp yaw alignment); the draw is kept only if EVERY object ends up on the table.
    Returns the XY offset, or None when no draw keeps all objects on the table (the caller must treat the scene as unplaceable)."""
    support = table.get("top_support")
    if support is None:
        return None
    tabletop_z = table["tabletop_z"]
    target = scene_cfg["task"]["obj_name"]
    radii = _clutter_footprints(scene_cfg)
    t_pose = np.asarray(scene_cfg["scene"][target]["pose"], dtype=np.float64)
    reach = G3_MAX_REACH - G3_OBJ_REACH_MARGIN
    obj_xy = t_pose[:2] + G3_POSE_SHIFT[:2]
    palm = _g3_palm_targets(cfg, tabletop_z)
    palm_off = np.linalg.norm(palm[:, :2] - obj_xy, axis=1).max()
    drop = shoulder[2] - palm[:, 2].min()
    if drop >= reach:
        return None
    reach_xy = np.sqrt(reach**2 - max(drop, 0.0) ** 2) + palm_off
    lo = np.maximum(support["lo"], shoulder[:2] - reach_xy)
    hi = np.minimum(support["hi"], shoulder[:2] + reach_xy)
    if np.any(lo >= hi):
        return None
    for _ in range(G3_CLUTTER_XY_TRIES):
        xy = rng.uniform(lo, hi)
        dist_xy = np.linalg.norm(xy - shoulder[:2])
        if dist_xy < _clutter_min_reach_xy() or dist_xy > reach_xy:
            continue
        delta = xy - obj_xy
        trial_cfg = {k: cfg[k] for k in (*_G3_GRASP_KEYS, "obj_pose") if k in cfg}
        trial_scene = {
            "task": scene_cfg["task"],
            "scene": {k: (dict(v) if v.get("type") in ("rigid_object", "clutter_container") else v) for k, v in scene_cfg["scene"].items()},
        }
        _clutter_shift_xy(trial_cfg, trial_scene, delta)
        _clutter_align_grasp_yaw(trial_cfg, trial_scene, copy.deepcopy(yaw_rng), shoulder[:2])
        if not _clutter_all_on_table(trial_scene, radii, support):
            continue
        palm = _g3_palm_targets(trial_cfg, tabletop_z)
        if np.linalg.norm(palm - shoulder, axis=1).max() <= reach:
            _clutter_shift_xy(cfg, scene_cfg, delta)
            return delta
    return None


def _inflated_mesh(file_path, scale, margin):
    """Object-frame vertices/faces of the scaled mesh grown by `margin` along the vertex normals (non-target obstacles)."""
    mesh = trimesh.load(file_path, force="mesh", process=False)
    vert = np.asarray(mesh.vertices, dtype=np.float64) * np.asarray(scale, dtype=np.float64).reshape(-1)
    mesh = trimesh.Trimesh(vert, np.asarray(mesh.faces), process=False)
    vert = vert + np.asarray(mesh.vertex_normals) * margin
    return vert, np.asarray(mesh.faces)


@functools.lru_cache(maxsize=None)
def _g3_table_asset_lst():
    """(kind, asset_dir) of every table_3dgs ("3dgs") and table_mesh ("mesh") asset."""
    asset_lst = sorted(
        ("3dgs", os.path.dirname(os.path.dirname(p)))
        for p in glob(join_path(G3_TABLE_ASSET_DIR, "*/simready_asset/collision_parameters.json"))
    )
    if os.path.isdir(G3_TABLE_MESH_DIR):
        asset_lst += sorted(
            ("mesh", e.path)
            for e in os.scandir(G3_TABLE_MESH_DIR)
            if e.is_dir() and not e.name.startswith("_")
        )
    if len(asset_lst) == 0:
        raise FileNotFoundError(f"No table asset under {G3_TABLE_ASSET_DIR} or {G3_TABLE_MESH_DIR}")
    return asset_lst


@functools.lru_cache(maxsize=None)
def _read_g3_table_asset(asset_dir):
    """Collision pieces of a table_3dgs asset in its unscaled asset frame."""
    table_id = os.path.basename(asset_dir)
    simready = join_path(asset_dir, "simready_asset")
    norm = load_json(join_path(simready, f"assets/Table_{table_id}/normalization.json"))
    coll = load_json(join_path(simready, "collision_parameters.json"))
    scene_to_asset = np.asarray(norm["scene_to_asset_column_vector"], dtype=np.float64)

    top_z = (scene_to_asset @ np.r_[coll["table"]["top_center"], 1.0])[2]
    pieces = {}
    for prim in coll["disabled_source_colliders"]:
        if f"/Table_{table_id}/" not in prim:
            continue
        name = prim.split("/")[-1]
        m = trimesh.load(join_path(simready, f"model/decomposition/{name}.stl"), force="mesh")
        m.apply_transform(scene_to_asset)
        pieces[name] = (np.asarray(m.vertices), np.asarray(m.faces))
    return {
        "id": table_id,
        "top_z": top_z,
        "front_x": norm["local_bounds"][1][0],
        "pieces": pieces,
        "heightmap": _g3_heightmap([v for v, _ in pieces.values()], top_z),
    }


def _load_g3_table_asset(asset_dir, scale=None):
    """Place one table asset where the G3 cuboid was.

    The asset is scaled uniformly by `scale` (default: fitted tabletop centre
    at G3_TABLETOP_Z), then yawed by pi so its user-facing
    long edge faces the robot (-X) and lies on x = G3_TABLE_FRONT_X, centred at
    G3_TABLE_POSE[1]. The legs stay on the z=0 ground. Returns the asset pose
    and the convex collision pieces, both in the table frame.
    """
    raw = _read_g3_table_asset(asset_dir)
    scale = G3_TABLETOP_Z / raw["top_z"] if scale is None else float(scale)
    tabletop_z = scale * raw["top_z"]
    pose = np.array(
        [G3_TABLE_FRONT_X + scale * raw["front_x"], G3_TABLE_POSE[1], 0.0, 0.0, 0.0, 0.0, 1.0]
    )
    rot = np.diag([-scale, -scale, scale])
    pieces = {
        name: (vert @ rot.T + pose[:3], faces) for name, (vert, faces) in raw["pieces"].items()
    }
    return {
        "id": raw["id"],
        "asset_dir": asset_dir,
        "scale": scale,
        "pose": pose,
        "pieces": pieces,
        "tabletop_z": tabletop_z,
        "top_support": _g3_tabletop_support(
            raw["heightmap"], rot[:2, :2], pose[:2], scale, tabletop_z
        ),
    }


def _table_mesh_root(asset_dir):
    simready = join_path(asset_dir, "simready_asset")
    return simready if os.path.isfile(join_path(simready, "config.json")) else asset_dir


def _solid_pieces(meshes, thickness=0.005):
    """Drop line-like pieces and turn flat ones into slabs, so every piece has a hull."""
    out = []
    for m in meshes:
        v = np.asarray(m.vertices, dtype=np.float64)
        if len(v) < 4:
            continue
        _, _, axes = np.linalg.svd(v - v.mean(0), full_matrices=False)
        ext = np.ptp((v - v.mean(0)) @ axes.T, axis=0)
        if ext[1] < 1e-4:
            continue
        if ext[2] < 1e-4:
            off = 0.5 * thickness * axes[2]
            m = trimesh.Trimesh(np.concatenate([v - off, v + off])).convex_hull
        out.append(m)
    return out


def _table_mesh_collision(root, cfg):
    """Connected components of a table_mesh collision mesh, in the asset frame.

    Uses the convex decomposition, else the convex hull, else the hull of the
    visual mesh.
    """
    model = cfg.get("model", {})
    for key in ("convex_decomposition_path", "convex_hull_path", "obj_path"):
        rel = model.get(key)
        if not rel or not os.path.isfile(join_path(root, rel)):
            continue
        m = trimesh.load(join_path(root, rel), force="mesh")
        if key == "obj_path":
            return [m.convex_hull]
        return _solid_pieces(m.split(only_watertight=False)) or [m.convex_hull]
    raise FileNotFoundError(f"No collision mesh under {root}")


def _cap_table_pieces(meshes, max_pieces):
    """Keep the largest pieces and concatenate the rest into one mesh."""
    if len(meshes) <= max_pieces:
        return meshes
    meshes = sorted(meshes, key=lambda m: -float(np.prod(m.extents + 1e-3)))
    return meshes[: max_pieces - 1] + [trimesh.util.concatenate(meshes[max_pieces - 1 :])]


@functools.lru_cache(maxsize=None)
def _read_g3_mesh_table_asset(asset_dir, *, include_uncapped=False):
    """Capped collision pieces, XY bounds and tabletop height of a table_mesh asset.

    With BODEX_G3_TABLE_CACHE_DIR set, the parsed asset is also kept on disk so that a new process (or a worker
    restart) does not re-split the meshes and rebuild the heightmap (about 0.2 s per asset, 1000+ assets)."""
    cache_dir = os.environ.get("BODEX_G3_TABLE_CACHE_DIR")
    if not cache_dir or include_uncapped:
        return _read_g3_mesh_table_asset_uncached(asset_dir, include_uncapped=include_uncapped)
    import hashlib
    import pickle

    root = _table_mesh_root(asset_dir)
    stamp = f"{os.path.abspath(asset_dir)}|{G3_TABLE_MAX_PIECES}|{os.path.getmtime(join_path(root, 'config.json'))}"
    path = os.path.join(
        cache_dir, f"{os.path.basename(os.path.normpath(asset_dir))}_{hashlib.sha1(stamp.encode()).hexdigest()[:12]}.pkl"
    )
    try:
        with open(path, "rb") as f:
            return pickle.load(f)
    except Exception:
        pass
    raw = _read_g3_mesh_table_asset_uncached(asset_dir)
    try:
        os.makedirs(cache_dir, exist_ok=True)
        tmp = f"{path}.tmp{os.getpid()}"
        with open(tmp, "wb") as f:
            pickle.dump(raw, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, path)
    except OSError:
        pass
    return raw


def _read_g3_mesh_table_asset_uncached(asset_dir, *, include_uncapped=False):
    root = _table_mesh_root(asset_dir)
    cfg = load_json(join_path(root, "config.json"))
    meshes = _table_mesh_collision(root, cfg)
    lo = np.min([m.bounds[0] for m in meshes], axis=0)
    hi = np.max([m.bounds[1] for m in meshes], axis=0)

    support = cfg.get("extra_info", {}).get("scene_support", {})
    top_z = float(support.get("height_m", hi[2]))
    pieces = [
        (np.asarray(m.vertices), np.asarray(m.faces))
        for m in _cap_table_pieces(meshes, G3_TABLE_MAX_PIECES)
    ]
    result = {
        "lo": lo,
        "hi": hi,
        "top_z": top_z,
        "pieces": pieces,
        "heightmap": _g3_heightmap([np.asarray(m.vertices) for m in meshes], top_z),
    }
    if include_uncapped:
        # MuJoCo uses every solid component, including the ones joined above.
        result["uncapped"] = {
            f"piece{i:03d}": (np.asarray(m.vertices), np.asarray(m.faces))
            for i, m in enumerate(meshes)
        }
    return result


def _load_g3_mesh_table_asset(asset_dir, side, scale=None):
    """Place one table_mesh asset where the G3 cuboid was, like _load_g3_table_asset.

    The asset is scaled uniformly by `scale` (default: tabletop at
    G3_TABLETOP_Z), then yawed so the long edge on the `side` (+1 or -1) of its
    short axis faces the robot (-X) and lies on x = G3_TABLE_FRONT_X, centred
    at G3_TABLE_POSE[1]. The legs stay on the z=0 ground.
    """
    raw = _read_g3_mesh_table_asset(asset_dir)
    lo, hi = raw["lo"], raw["hi"]
    scale = G3_TABLETOP_Z / raw["top_z"] if scale is None else float(scale)
    tabletop_z = scale * raw["top_z"]
    # Outward normal of the user-facing long edge, turned onto -X.
    if hi[0] - lo[0] >= hi[1] - lo[1]:
        normal = np.array([0.0, side])
    else:
        normal = np.array([side, 0.0])
    yaw = np.pi - np.arctan2(normal[1], normal[0])
    yaw = float(np.arctan2(np.sin(yaw), np.cos(yaw)))
    rot = scale * _yaw_matrix(yaw)
    corners = np.array([[x, y, 0.0] for x in (lo[0], hi[0]) for y in (lo[1], hi[1])])
    xy = (corners @ rot.T)[:, :2]
    pose = np.array(
        [
            G3_TABLE_FRONT_X - xy[:, 0].min(),
            G3_TABLE_POSE[1] - 0.5 * (xy[:, 1].min() + xy[:, 1].max()),
            0.0,
            np.cos(yaw / 2),
            0.0,
            0.0,
            np.sin(yaw / 2),
        ]
    )
    pieces = {
        f"piece{i:03d}": (vert @ rot.T + pose[:3], faces)
        for i, (vert, faces) in enumerate(raw["pieces"])
    }
    table_id = os.path.basename(os.path.normpath(asset_dir))
    return {
        "id": table_id,
        "asset_dir": asset_dir,
        "scale": scale,
        "pose": pose,
        "pieces": pieces,
        "tabletop_z": tabletop_z,
        "top_support": _g3_tabletop_support(
            raw["heightmap"], rot[:2, :2], pose[:2], scale, tabletop_z
        ),
    }


@functools.lru_cache(maxsize=None)
def _g3_table_scales():
    return load_json(G3_TABLE_SCALE_FILE)["assets"]


G3_MIN_SHOULDER_GAP = {"right": 0.32, "left": 0.30}


def _g3_min_shoulder_gap(side=None):
    """Minimum (shoulder height - tabletop height) in m: the default joint distribution of robot and table.

    Below about 0.3 m the arm's start posture hits the table (start-clearance pass rate ~0, measured), so the table is drawn
    conditioned on the shoulder height. Defaults per arm side (the left arm tolerates 0.02 m less); BODEX_G3_MIN_SHOULDER_GAP
    overrides both sides and 0 turns the constraint off."""
    env = os.environ.get("BODEX_G3_MIN_SHOULDER_GAP")
    if env not in (None, ""):
        return float(env)
    return G3_MIN_SHOULDER_GAP.get(side, 0.0)


def _sample_g3_table(path, max_tabletop_z=None):
    """Pick a table asset and a scale per grasp, independent of the chassis and
    yaw samples.

    Every table_3dgs and table_mesh asset is equally likely. A table_mesh asset
    then faces the robot with either long edge, equally likely. The scale is
    one of the fixed scales of that asset in G3_TABLE_SCALE_FILE, equally likely.

    max_tabletop_z (m) conditions the draw on the shoulder height: (asset, scale) pairs whose tabletop is higher are
    redrawn (the first draw is the unconditioned one, so max_tabletop_z=None or an accepted first draw is unchanged).
    The recorded tabletop_z of each scale is used, so rejected tables are never loaded.
    """
    asset_lst = _g3_table_asset_lst()
    rng = _g3_rng(f"{path}#table")
    scale_rng = _g3_rng(f"{path}#tabletop")
    best = None
    for _ in range(1 if max_tabletop_z is None else 64):
        kind, asset_dir = asset_lst[int(rng.integers(len(asset_lst)))]
        name = os.path.basename(os.path.normpath(asset_dir))
        scales = _g3_table_scales()[kind].get(name)
        if scales is None:
            raise KeyError(f"No fixed scale for {kind} table {name} in {G3_TABLE_SCALE_FILE}")
        k = int(scale_rng.integers(len(scales["scale"])))
        tz = scales.get("tabletop_z")
        if max_tabletop_z is None or tz is None:
            break
        if best is None or tz[k] < best[3]:
            best = (kind, asset_dir, scales["scale"][k], tz[k])
        if tz[k] <= max_tabletop_z:
            break
    else:
        kind, asset_dir, scale_k, _ = best
        scales = {"scale": [scale_k]}
        k = 0
    scale = scales["scale"][k]
    if kind == "mesh":
        return _load_g3_mesh_table_asset(asset_dir, int(rng.choice([-1, 1])), scale)
    return _load_g3_table_asset(asset_dir, scale)



def scenecfg2worldcfg(scene_cfg):
    world_cfg = {}
    g3_table = os.environ.get("BODEX_FINITE_TABLE") == "g3"
    tabletop_z = scene_cfg.get("g3_tabletop_z")
    for obj_name, obj_cfg in scene_cfg["scene"].items():
        if obj_cfg["type"] == "rigid_object":
            if "mesh" not in world_cfg:
                world_cfg["mesh"] = {}
            pose = _g3_turn_pose(obj_cfg["pose"], tabletop_z) if g3_table else obj_cfg["pose"]
            if g3_table and scene_cfg.get("g3_base_delta") is not None:
                dx, dy, yaw = scene_cfg["g3_base_delta"]
                pose = _into_nominal_base(pose, (dx, dy), yaw)
            if _clutter_mode() and _clutter_clearance() > 0 and obj_name != scene_cfg["task"]["obj_name"]:
                vertices, faces = _inflated_mesh(obj_cfg["file_path"], obj_cfg["scale"], _clutter_clearance())
                world_cfg["mesh"][scene_cfg["scene_id"] + obj_name] = {"pose": pose, "vertices": vertices, "faces": faces}
                continue
            world_cfg["mesh"][scene_cfg["scene_id"] + obj_name] = {
                "scale": obj_cfg["scale"],
                "pose": pose,
                "file_path": obj_cfg["file_path"],
                "urdf_path": obj_cfg["urdf_path"],
            }
        elif obj_cfg["type"] == "clutter_container":
            world_cfg.setdefault("mesh", {})
            pose = _g3_turn_pose(obj_cfg["pose"], tabletop_z) if g3_table else obj_cfg["pose"]
            if g3_table and scene_cfg.get("g3_base_delta") is not None:
                dx, dy, yaw = scene_cfg["g3_base_delta"]
                pose = _into_nominal_base(pose, (dx, dy), yaw)
            # One mesh for the whole container (its convex pieces merged): the planner's mesh cache is limited and a
            # scene that needs more meshes than the cache holds makes it rebuild the cache (CUDA illegal memory access).
            parts = obj_cfg["parts"]
            offsets = np.cumsum([0] + [len(v) for v, _ in parts[:-1]])
            world_cfg["mesh"][f"{scene_cfg['scene_id']}{obj_name}"] = {
                "pose": pose,
                "vertices": np.concatenate([v for v, _ in parts], 0),
                "faces": np.concatenate([f + o for (_, f), o in zip(parts, offsets)], 0),
            }
        elif obj_cfg["type"] == "plane":
            assert obj_cfg["pose"][3] == 1
            if g3_table and scene_cfg.get("g3_table") is not None:
                table = scene_cfg["g3_table"]
                if "mesh" not in world_cfg:
                    world_cfg["mesh"] = {}
                for name, (vertices, faces) in table["pieces"].items():
                    pose = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
                    if scene_cfg.get("g3_base_delta") is not None:
                        dx, dy, yaw = scene_cfg["g3_base_delta"]
                        pose = _into_nominal_base(pose, (dx, dy), yaw)
                    world_cfg["mesh"][f"g3_table_{table['id']}_{name}"] = {
                        "pose": pose,
                        "vertices": vertices,
                        "faces": faces,
                    }
                continue
            if "cuboid" not in world_cfg:
                world_cfg["cuboid"] = {}
            if g3_table:
                table_dims, table_pose = _g3_cuboid_table(tabletop_z)
                if scene_cfg.get("g3_base_delta") is not None:
                    dx, dy, yaw = scene_cfg["g3_base_delta"]
                    table_pose = _into_nominal_base(table_pose, (dx, dy), yaw)
            else:
                table_dims = [5.0, 5.0, 0.2]
                table_pose = [0.0, 0.0, -0.1, 1, 0, 0, 0.0]
            world_cfg["cuboid"]["table"] = {
                "dims": table_dims,
                "pose": table_pose,
            }
        else:
            raise NotImplementedError("Unsupported object type")
    return world_cfg


def _qpos_to_urdf(hand_name, qpos):
    """Palm+hand qpos in the robot/URDF joint order used by cuRobo IK."""
    v = np.asarray(qpos, dtype=np.float64)
    if v.ndim == 1:
        v = v.reshape(1, -1)
    if hand_name == "real_shadow":
        urdf = np.concatenate([v[:, :7], v[:, -5:], v[:, 7:-5]], axis=-1)
        tmp_rot = numpy_quaternion_to_matrix(v[:, 3:7])
        urdf[:, :3] += (tmp_rot @ np.array([0, 0, 0.034]).reshape(1, 3, 1)).squeeze(-1)
        return urdf
    if hand_name in ("sharpa", "sharpa_left", "g3_sharpa"):
        return np.array(v, copy=True)
    raise NotImplementedError


class DexonomyConfigDataset(Dataset):
    #: Arm shoulder in the robot root frame for the G3 posture of the next load.
    #: The planner sets it when it draws a posture; None uses G3_SHOULDER_POS.
    g3_shoulder_pos = None
    #: True: load() stops right after the clutter placement draw and returns {"clutter_unplaceable": bool}.
    probe_only = False

    def __init__(self, type, template_path, start, end):
        assert type == "dexonomy"
        np.random.seed(0)
        if template_path.endswith(".txt") and os.path.isfile(template_path):
            with open(template_path) as f:
                path_lst = [line.rstrip("\n") for line in f if line.strip()]
        else:
            path_lst = glob(template_path, recursive=True)
        self.grasp_path_lst = np.random.permutation(sorted(path_lst))[start:end]
        log_warn(
            f"From {template_path} get {len(self.grasp_path_lst)} grasps. Start: {start}, End: {end}."
        )
        return

    def __len__(self):
        return len(self.grasp_path_lst)

    def _hand_xml(self, hand_name):
        relative = {
            "sharpa": "assets/hand/sharpa/right.xml",
            "g3_sharpa": "assets/hand/sharpa/right.xml",
            "sharpa_left": "assets/hand/sharpa_left/left.xml",
        }.get(hand_name)
        if relative is None:
            return None
        root = os.path.abspath(__file__)
        for _ in range(8):
            root = os.path.dirname(root)
            candidate = os.path.join(root, relative)
            if os.path.isfile(candidate):
                return candidate
        return None

    def _squeeze_env(self, hand_name):
        """Floating hand used only to turn contact wrenches into a squeeze and check limits."""
        cached = getattr(self, "_squeeze_envs", None)
        if cached is None:
            cached = {}
            self._squeeze_envs = cached
        if hand_name in cached:
            return cached[hand_name]
        xml = self._hand_xml(hand_name)
        if xml is None:
            cached[hand_name] = None
            return None
        os.environ.setdefault("MUJOCO_GL", "egl")
        from dexonomy.sim.basic import HandCfg
        from dexonomy.sim.mujoco_env import MuJoCo_EvalCfg, MuJoCo_EvalEnv

        cached[hand_name] = MuJoCo_EvalEnv(
            hand_cfg=HandCfg(xml, freejoint=True),
            sim_cfg=MuJoCo_EvalCfg(miu_coef=(0.6, 0.02)),
            debug_render=False,
            debug_view=False,
            hard=False,
        )
        return cached[hand_name]

    def _raise_min_finger_force(self, cfg):
        """Default squeeze for a trajectory: max the weakest required contact force.

        ``BODEX_RAISE_MIN_FORCE=0`` keeps the squeeze stored in the grasp file.
        """
        if os.environ.get("BODEX_RAISE_MIN_FORCE", "1").lower() in ("0", "false", "no"):
            return
        if not isinstance(cfg, dict) or "squeeze_qpos" not in cfg:
            return
        try:
            from dexonomy.qp.min_force import raised_squeeze_qpos

            env = self._squeeze_env(cfg.get("hand_name"))
            if env is None:
                return
            updated = raised_squeeze_qpos(env, cfg)
        except Exception as exc:
            log_warn(f"keep stored squeeze; min-force raise failed: {exc}")
            return
        if updated is None:
            return
        stored = np.asarray(cfg["squeeze_qpos"])
        cfg["squeeze_qpos"] = np.asarray(updated, dtype=stored.dtype).reshape(stored.shape)

    def __getitem__(self, index):
        return self.load(index)

    def load(self, index, resample=0):
        """Load one grasp scene. resample > 0 draws a new table, chassis and object
        placement for the same grasp; resample = 0 gives the default samples.

        A list line may be "<grasp path>\\t<sample tag>". The tag gives each draw
        of a grasp its own output file and its own table, chassis and object samples.
        """
        full_path, _, sample_tag = str(self.grasp_path_lst[index]).partition("\t")
        seed_key = f"{full_path}#{sample_tag}" if sample_tag else full_path
        if resample:
            seed_key = f"{seed_key}#resample{resample}"
        prefix = full_path.split("succ_grasp/")[-1].split("grasp_data/")[-1].split("grasp.npy")[0]
        if os.path.isabs(prefix):
            prefix = os.path.relpath(prefix, "/")
        if sample_tag:
            prefix = f"{prefix}{sample_tag}_"
        try:
            cfg = np.load(full_path, allow_pickle=True).item()
        except FileNotFoundError:
            # Upstream stages may delete grasps after the file list was built.
            log_warn(f"Grasp file disappeared: {full_path}")
            return {"save_prefix": prefix, "missing": True}

        # Original grasp frame, before the G3 palm rotation below.
        self._raise_min_finger_force(cfg)

        scene_path = str(cfg["scene_path"])
        if not os.path.isabs(scene_path):
            scene_path = join_path(get_assets_path(), f"../{scene_path}")
        clutter = _clutter_mode()
        if clutter:
            from dexonomy.util.clutter_scene import load_clutter_scene_cfg

            scene_cfg = load_clutter_scene_cfg(scene_path, int(np.asarray(cfg["target_index"]).reshape(-1)[0]))
        else:
            scene_cfg = load_scene_cfg(scene_path)

        if os.environ.get("BODEX_FINITE_TABLE") == "g3":
            sharpa = cfg["hand_name"] in ("sharpa", "sharpa_left", "g3_sharpa")
            side = _g3_side(cfg["hand_name"])
            shoulder_root = G3_SHOULDER_POS[side] if self.g3_shoulder_pos is None else self.g3_shoulder_pos
            # Optional joint constraint: the tabletop stays at least BODEX_G3_MIN_SHOULDER_GAP below the shoulder (the
            # arm's start posture hits the table otherwise), so the table is drawn conditioned on the shoulder height.
            gap = _g3_min_shoulder_gap(side)
            max_tz = float(shoulder_root[2]) - gap if (gap > 0 and sharpa) else None
            tries = _clutter_place_retries() if (clutter and sharpa) else 1
            for attempt in range(tries):
                # attempt 0 uses the original streams; a clutter scene that cannot be placed gets a new table and chassis draw
                key = seed_key if attempt == 0 else f"{seed_key}#try{attempt}"
                table = _sample_g3_table(key, max_tz)
                if not sharpa:
                    break
                # Sample the chassis pose first. Object alignment then uses the
                # shoulder of that chassis pose.
                rng = _g3_rng(key)
                if _g3_randomize_base_enabled():
                    base_xy, base_yaw = _sample_g3_base(rng, side)
                else:
                    base_xy, base_yaw = _g3_nominal_offset(side), 0.0
                base_delta = (float(base_xy[0]), float(base_xy[1]), float(base_yaw))
                shoulder = _g3_shoulder(shoulder_root, base_delta)
                if not clutter:
                    break
                # Then place the object where that chassis pose reaches. Its own
                # stream leaves the chassis and grasp yaw samples unchanged.
                obj_xy_delta = _clutter_place_xy(cfg, scene_cfg, _g3_rng(f"{key}#objxy"), rng, shoulder, table)
                if obj_xy_delta is not None:
                    break
            seed_key = key
            tabletop_z = table["tabletop_z"]
            scene_cfg["g3_table"] = table
            scene_cfg["g3_tabletop_z"] = tabletop_z
            if sharpa:
                scene_cfg["g3_base_delta"] = base_delta
                if clutter:
                    cfg["clutter_unplaceable"] = obj_xy_delta is None
                    if self.probe_only:
                        # Placement feasibility only (used by the trajectory prefilter): same table, chassis and
                        # object-XY draws as a real load, nothing after them.
                        return {"clutter_unplaceable": obj_xy_delta is None}
                    if obj_xy_delta is None and os.environ.get("BODEX_CLUTTER_FAST_FAIL", "0").lower() not in (
                        "0",
                        "false",
                        "no",
                    ):
                        # The planner discards this draw anyway: skip the yaw alignment, the pose conversions and the
                        # world mesh build. It needs only what _save_generation_failure reads.
                        return {
                            "save_prefix": prefix,
                            "scene_path": str(cfg["scene_path"]),
                            "clutter_unplaceable": True,
                        }
                    if obj_xy_delta is None:
                        # No draw keeps every object on the table: leave the scene as is, the planner resamples the table.
                        obj_xy_delta = np.zeros(2)
                        _clutter_align_grasp_yaw(cfg, scene_cfg, rng, shoulder[:2])
                    else:
                        _clutter_align_grasp_yaw(cfg, scene_cfg, rng, shoulder[:2])
                    cfg["g3_obj_xy_delta"] = np.asarray(obj_xy_delta, dtype=np.float64)
                else:
                    if _g3_randomize_obj_xy_enabled():
                        obj_xy_delta = _g3_place_obj_xy(
                            cfg, scene_cfg, _g3_rng(f"{seed_key}#objxy"), rng, shoulder, table
                        )
                        cfg["g3_obj_xy_delta"] = np.asarray(obj_xy_delta, dtype=np.float64)
                    _g3_align_grasp_yaw(cfg, scene_cfg, rng, shoulder[:2])
            for key in ("pregrasp_qpos", "grasp_qpos", "squeeze_qpos"):
                if key not in cfg:
                    continue
                cfg[key] = _g3_turn_qpos(cfg[key], tabletop_z)
            # Saved poses live in the table frame: the table is fixed and the
            # robot root is placed at g3_base_pose.
            obj_name = scene_cfg["task"]["obj_name"]
            base_delta = scene_cfg.get("g3_base_delta")
            cfg["g3_obj_pose"] = _g3_turn_pose(scene_cfg["scene"][obj_name]["pose"], tabletop_z)
            if clutter:
                # Table-frame poses of every object, so the evaluation rebuilds the same scene.
                items = _clutter_objects(scene_cfg)
                cfg["g3_clutter_keys"] = "|".join(k for k, _ in items)
                cfg["g3_clutter_poses"] = np.stack([_g3_turn_pose(o["pose"], tabletop_z) for _, o in items])
            cfg["g3_tabletop_z"] = np.array([tabletop_z], dtype=np.float64)
            # Pose of the table asset frame; the asset is scaled by g3_table_scale.
            cfg["g3_table_pose"] = table["pose"].copy()
            cfg["g3_table_scale"] = np.array([table["scale"]], dtype=np.float64)
            cfg["g3_table_asset"] = table["asset_dir"]
            cfg["g3_base_pose"] = _g3_base_pose(base_delta)
            if base_delta is not None:
                cfg["g3_base_delta"] = np.array(base_delta, dtype=np.float64)
                # cuRobo keeps the robot at its URDF pose, so IK and planning
                # targets are expressed in the robot root frame.
                dx, dy, yaw = base_delta
                cfg["_table_frame_qpos"] = {
                    key: cfg[key]
                    for key in ("pregrasp_qpos", "grasp_qpos", "squeeze_qpos")
                    if key in cfg
                }
                for key in cfg["_table_frame_qpos"]:
                    cfg[key] = _into_nominal_base(cfg[key], (dx, dy), yaw)
                if "obj_pose" in cfg:
                    shifted = _g3_turn_pose(cfg["obj_pose"], tabletop_z)
                    cfg["obj_pose"] = _into_nominal_base(shifted, (dx, dy), yaw).reshape(-1)

        for src_key, dst_key in (
            ("pregrasp_qpos", "pregrasp_qpos_urdf"),
            ("grasp_qpos", "grasp_qpos_urdf"),
        ):
            if src_key in cfg:
                cfg[dst_key] = _qpos_to_urdf(cfg["hand_name"], cfg[src_key])
        # *_qpos_urdf keeps the robot-frame targets for IK; the saved
        # grasp keys go back to the table frame.
        cfg.update(cfg.pop("_table_frame_qpos", {}))

        cfg["world_cfg"] = scenecfg2worldcfg(scene_cfg)
        cfg["save_prefix"] = prefix
        return cfg


class WorldConfigDataset(Dataset):

    def __init__(self, type, template_path, start, end):
        assert type == "scene_cfg"
        scene_cfg_path = join_path(get_assets_path(), template_path)
        self.scene_path_lst = np.random.permutation(sorted(glob(scene_cfg_path)))[start:end]
        log_warn(
            f"From {scene_cfg_path} get {len(self.scene_path_lst)} scene cfgs. Start: {start}, End: {end}."
        )
        return

    def __len__(self):
        return len(self.scene_path_lst)

    def __getitem__(self, index):
        scene_path = self.scene_path_lst[index]
        scene_cfg = load_scene_cfg(scene_path)
        scene_id = scene_cfg["scene_id"]

        obj_name = scene_cfg["task"]["obj_name"]
        obj_cfg = scene_cfg["scene"][obj_name]
        obj_scale = obj_cfg["scale"]
        obj_pose = obj_cfg["pose"]

        json_data = load_json(obj_cfg["info_path"])
        obj_rot = transforms3d.quaternions.quat2mat(obj_pose[3:])
        gravity_center = obj_pose[:3] + obj_rot @ json_data["gravity_center"] * obj_scale
        obb_length = np.linalg.norm(obj_scale * json_data["obb"]) / 2

        return {
            "scene_path": scene_path,
            "world_cfg": scenecfg2worldcfg(scene_cfg),
            "manip_name": scene_id + obj_name,
            "obj_gravity_center": gravity_center,
            "obj_obb_length": obb_length,
            "save_prefix": f"{scene_id}_",
        }


def _world_config_collate_fn(list_data):
    if "world_cfg" in list_data[0]:
        world_cfg_lst = [i.pop("world_cfg") for i in list_data]
    else:
        world_cfg_lst = None
    ret_data = default_collate(list_data)
    if world_cfg_lst is not None:
        ret_data["world_cfg"] = world_cfg_lst
    return ret_data


def get_world_config_dataloader(configs, batch_size):
    if configs["type"] == "scene_cfg":
        dataset = WorldConfigDataset(**configs)
    elif configs["type"] == "grasp":
        dataset = GraspConfigDataset(**configs)
    elif configs["type"] == "dexonomy":
        dataset = DexonomyConfigDataset(**configs)
    else:
        raise NotImplementedError

    dataloader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False, collate_fn=_world_config_collate_fn
    )
    return dataloader

