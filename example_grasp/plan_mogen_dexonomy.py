# Standard Library
import time
import os
import sys
import math
import datetime
import copy
import gc
import warnings
import xml.etree.ElementTree as ET

_EX_DIR = os.path.dirname(os.path.abspath(__file__))
if _EX_DIR not in sys.path:
    sys.path.insert(0, _EX_DIR)
import traj_detour

# Third Party
import torch
import numpy as np
import argparse

# CuRobo
from curobo.geom.sdf.world import WorldConfig
from curobo.types.base import TensorDeviceType
from curobo.cuda_robot_model.cuda_robot_model import CudaRobotModel
from curobo.cuda_robot_model.types import KinematicsTensorConfig
from curobo.types.robot import JointState, RobotConfig
from curobo.types.math import Pose
from curobo.wrap.reacher.motion_gen import MotionGen, MotionGenConfig, MotionGenPlanConfig
from curobo.wrap.reacher.ik_solver import IKSolverConfig, IKSolver
from curobo.wrap.model.robot_world import RobotWorld, RobotWorldConfig
from curobo.util.world_cfg_generator import (
    G3_MAX_REACH,
    G3_SHOULDER_POS,
    _world_config_collate_fn,
    get_world_config_dataloader,
)
from curobo.util.save_helper import SaveHelper
from curobo.util.traj_retime import retime_by_ee_speed
from curobo.util.logger import setup_logger, log_warn
from curobo.util_file import (
    get_assets_path,
    get_manip_configs_path,
    get_robot_configs_path,
    join_path,
    load_yaml,
)

torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

import numpy as np
import random

seed = 123
np.random.seed(seed)
torch.manual_seed(seed)
random.seed(seed)

# Approach frames are played back at this rate; the wrist limits in
# retime_by_ee_speed (12.5 cm/s, 45 deg/s) are enforced per frame.
APPROACH_FPS = 30.0

# At the first trajectory frame (mogen_init) every arm and hand sphere must keep
# this clearance from the table and the object, and the other spheres must not
# collide with them. Otherwise the scene is resampled, up to
# INIT_CLEARANCE_TRIES scenes per grasp. Planning itself uses no clearance.
INIT_CLEARANCE = 0.025
INIT_CLEARANCE_TRIES = 20


class PlanningFailureError(Exception):
    pass


def _load_world_info(dataset, index, resample=0):
    try:
        item = dataset.load(index, resample)
    except FileNotFoundError as e:
        log_warn(f"Skip grasp {index}: {e}")
        return {"missing": True}
    world_info_dict = _world_config_collate_fn([item])
    if "missing" not in world_info_dict:
        for k, v in world_info_dict.items():
            if "qpos" in k or k == "scene_path":
                world_info_dict[k] = v[0]
    return world_info_dict


def _arm_hand_sphere_idx(kinematics):
    """Enabled spheres of links that move with an actuated joint: the planned arm
    and its hand. Fixed links such as the chassis, torso and the other arm are left out."""
    cfg = kinematics.kinematics_config
    actuated = (cfg.joint_map_type != -1).view(1, -1)
    moving_link = ((cfg.link_chain_map != 0) & actuated).any(dim=-1)
    sphere_idx = cfg.link_sphere_idx_map.long()
    return torch.nonzero(moving_link[sphere_idx] & (cfg.link_spheres[:, 3] > 0)).view(-1)


def _init_clearance_ok(checker, sphere_idx, qpos):
    spheres = checker.get_kinematics(qpos.view(1, -1)).link_spheres_tensor.clone()
    spheres[:, sphere_idx, 3] += INIT_CLEARANCE
    return float(checker.get_collision_constraint(spheres.unsqueeze(1)).max()) == 0.0


# Fixed joints of the G3 URDF. Head joints are at 0. Leg joints use the ready
# pose, and each trajectory adds a sampled rotation about the joint axis.
_G3_HEAD_JOINTS = ("head_joint1", "head_joint2")
_G3_LEG_JOINTS = ("leg_joint1", "leg_joint2", "leg_joint3")
_G3_LEG_OFFSET = np.array([0.02, 0.07, 0.05])
# Below about -6 the crouched arm starts within INIT_CLEARANCE of the table for
# nearly every scene; above about +4 IK misses most grasps.
_G3_LEG_SCALE_RANGE = (-6.0, 4.0)
_GOLDEN = (math.sqrt(5.0) - 1.0) / 2.0


def _rpy_matrix(rpy):
    """URDF fixed-axis rpy: R = Rz(yaw) Ry(pitch) Rx(roll)."""
    roll, pitch, yaw = rpy
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
    )


class _G3PostureSampler:
    """Draws a new G3 head/leg posture for every trajectory.

    The robot models are built once from the nominal URDF. A posture is applied
    by overwriting the fixed transforms of the head and leg joints in every live
    kinematics model of the arm (MotionGen and its solvers, IK, RobotWorld), in
    place, so captured CUDA graphs stay valid. Postures are the joint-axis
    rotations in _G3_HEAD_JOINTS + _G3_LEG_JOINTS order, which evaluation and
    rendering apply to the same fixed joints of the G3 MJCF.

    ``shoulder`` is the origin of ``shoulder_link`` in the robot root frame at
    the current posture, for the reach checks that use G3_SHOULDER_POS.
    """

    def __init__(self, urdf_path, shoulder_link, nominal_shoulder):
        seed = os.environ.get("BODEX_G3_POSTURE_SEED")
        self._rng = np.random.default_rng(int(seed)) if seed else np.random.default_rng()
        # Leg scales follow a golden-ratio sequence from a random start, so any
        # run of consecutive trajectories covers the range evenly.
        self._leg_u = float(self._rng.uniform())
        root = ET.parse(urdf_path).getroot()
        joint_of = {j.find("child").get("link"): j for j in root.findall("joint")}
        self._origin = {}
        for name in _G3_HEAD_JOINTS + _G3_LEG_JOINTS:
            joint = root.find(f"./joint[@name='{name}']")
            self._origin[joint.find("child").get("link")] = _joint_origin(joint)
        self._shoulder_chain = []
        link = shoulder_link
        while link in joint_of:
            self._shoulder_chain.insert(0, (link, _joint_origin(joint_of[link])))
            link = joint_of[link].find("parent").get("link")
        self._targets = {}
        self.posture = np.zeros(len(self._origin))
        self.scale = 0.0
        self.shoulder = self._shoulder_pos()
        if not np.allclose(self.shoulder, nominal_shoulder, atol=1e-3):
            raise RuntimeError(
                f"{shoulder_link} at {self.shoulder} in {urdf_path}, expected {nominal_shoulder}"
            )

    def register_models(self):
        """Find kinematics models built since the last call and give them the current posture."""
        with warnings.catch_warnings():
            # isinstance on deprecated torch.distributed aliases emits FutureWarning.
            warnings.simplefilter("ignore", FutureWarning)
            models = [obj for obj in gc.get_objects() if isinstance(obj, KinematicsTensorConfig)]
        for obj in models:
            idx_map = obj.link_name_to_idx_map or {}
            if not all(link in idx_map for link in self._origin):
                continue
            ft = obj.fixed_transforms
            if ft.data_ptr() in self._targets:
                continue
            rows = [idx_map[link] for link in self._origin]
            nominal = torch.as_tensor(np.stack(list(self._origin.values())), dtype=ft.dtype)
            if not torch.allclose(ft[rows].cpu(), nominal, atol=1e-5):
                raise RuntimeError("G3 kinematics model does not match the nominal URDF joints")
            self._targets[ft.data_ptr()] = (ft, rows)
        log_warn(f"G3 posture applies to {len(self._targets)} kinematics models")
        self._write()

    def next(self):
        """Draw the posture of the next trajectory and write it into every model."""
        self._leg_u = (self._leg_u + _GOLDEN) % 1.0
        lo, hi = _G3_LEG_SCALE_RANGE
        self.scale = lo + (hi - lo) * self._leg_u
        head = np.array([self._rng.uniform(-0.5, 0.5), self._rng.uniform(0.2, 0.49)])
        self.posture = np.concatenate([head, self.scale * _G3_LEG_OFFSET])
        self.shoulder = self._shoulder_pos()
        self._write()
        return self.posture

    def _posed(self):
        """Fixed transforms of the posture joints, keyed by child link."""
        out = {}
        for (link, mat), delta in zip(self._origin.items(), self.posture):
            c, s = np.cos(delta), np.sin(delta)
            rot = np.eye(4)
            rot[:2, :2] = [[c, -s], [s, c]]
            out[link] = mat @ rot
        return out

    def _shoulder_pos(self):
        posed = self._posed()
        mat = np.eye(4)
        for link, origin in self._shoulder_chain:
            mat = mat @ posed.get(link, origin)
        return mat[:3, 3]

    def _write(self):
        mats = np.stack(list(self._posed().values()))
        for ft, rows in self._targets.values():
            ft[rows] = torch.as_tensor(mats, dtype=ft.dtype, device=ft.device)


def _joint_origin(joint):
    origin = joint.find("origin")
    mat = np.eye(4)
    if origin is not None:
        mat[:3, :3] = _rpy_matrix([float(v) for v in origin.get("rpy", "0 0 0").split()])
        mat[:3, 3] = [float(v) for v in origin.get("xyz", "0 0 0").split()]
    return mat


def _generation_failure_path(save_mogen, prefix) -> str:
    if isinstance(prefix, (list, tuple)):
        prefix = prefix[0]
    fail_root = os.path.join(os.path.dirname(save_mogen.save_folder.rstrip(os.sep)), "gen_fail")
    return os.path.join(fail_root, f"{prefix}grasp.npy")


def _save_generation_failure(save_mogen, world_info_dict, pose, g3_posture=None) -> None:
    """Keep a short pose clip so a failed plan can still be rendered."""

    prefix = world_info_dict["save_prefix"]
    scene_path = world_info_dict.get("scene_path")
    if isinstance(scene_path, (list, tuple, np.ndarray)):
        scene_path = scene_path[0]
    pose_np = pose.detach().cpu().numpy() if torch.is_tensor(pose) else np.asarray(pose)
    pose_np = np.asarray(pose_np, dtype=np.float32)
    if pose_np.ndim == 3:
        pose_np = pose_np[0]
    if pose_np.ndim == 1:
        pose_np = np.repeat(pose_np[None], 20, axis=0)
    save_path = _generation_failure_path(save_mogen, prefix)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    record = {"scene_path": str(scene_path), "robot_pose": pose_np, "gen_status": "fail"}
    if g3_posture is not None:
        record["g3_posture"] = np.asarray(g3_posture, dtype=np.float64).reshape(1, -1)
    np.save(save_path, record)
    log_warn(f"Saved failed generation to {save_path}")



def get_armhand_qpos(
    arm_ik: IKSolver,
    hand_pose_qpos,
    retract_qpos,
    arm_dof=None,
    extra_seeds=None,
    init_ah_qpos=None,
):
    seed = retract_qpos.view(1, 1, -1)[..., : arm_ik.kinematics.dof]
    if extra_seeds is not None:
        seed = torch.cat([seed, extra_seeds], dim=1)
    return_seeds = min(8, int(seed.shape[1]))
    ik_result = arm_ik.solve_single(
        Pose.from_list(hand_pose_qpos.view(-1)[:7]),
        seed_config=seed,
        retract_config=retract_qpos.view(1, -1)[:, : arm_ik.kinematics.dof],
        num_seeds=seed.shape[1],
        return_seeds=return_seeds,
    )
    ref = init_ah_qpos if init_ah_qpos is not None else retract_qpos
    solution = traj_detour.pick_ik_near_init(
        ik_result.success, ik_result.solution, ref, arm_dof=arm_dof
    )
    if solution is None:
        raise PlanningFailureError("IK fails")
    armhand_qpos = torch.cat([solution, hand_pose_qpos.view(1, -1)[:, 7:]], dim=-1)
    return armhand_qpos  # [1, n]


def _approach_target_qpos(world_info_dict, tensor_args, approach_to_grasp):
    key = "grasp_qpos_urdf" if approach_to_grasp else "pregrasp_qpos_urdf"
    if key not in world_info_dict:
        raise PlanningFailureError(f"Missing {key}")
    qpos = tensor_args.to_device(world_info_dict[key])
    if qpos.ndim == 1:
        qpos = qpos.view(1, -1)
    return qpos


def _env_int_range(name, default):
    try:
        lo, hi = (int(v) for v in os.environ.get(name, default).split(","))
    except ValueError:
        lo, hi = (int(v) for v in default.split(","))
    lo = max(1, lo)
    return lo, max(lo, hi)


def _finger_close_cfg():
    """How the approach closes fingers onto the grasp.

    Default: each trajectory draws K uniformly from ``BODEX_FINGER_CLOSE_KNOTS``
    (``"4,8"``, inclusive) TrajOpt waypoints at the grasp end. Fingers leave
    ``mogen_init`` at reverse-plan waypoint K (0 = grasp) and reach the grasp at
    waypoint 1, the last one before the start dwell, along
    ``_finger_close_profile``; the retimed frames follow the same path position.
    MotionGen plans with open ``mogen_init`` fingers. Setting
    ``BODEX_FINGER_CLOSE_STEPS`` closes over the last N retimed frames instead
    (``"10,20"`` was the previous default), and ``BODEX_FINGER_CLOSE_FRAC`` over
    the last fraction of frames (``0`` interpolates over the whole path).

    Returns ``("knots", (lo, hi))``, ``("frac", f)``, ``("steps", (lo, hi))`` or
    ``None`` when disabled.

    On G3 Sharpa the written close is then checked in MuJoCo. A schedule that
    stays within 1 mm is kept; otherwise each finger is retimed to avoid
    contact before the grasp frame. ``BODEX_COLLISION_FINGER_CLOSE=0`` skips
    that pass.
    """
    frac = os.environ.get("BODEX_FINGER_CLOSE_FRAC")
    if frac is not None and frac.strip() != "":
        try:
            frac = max(0.0, min(1.0, float(frac)))
        except ValueError:
            frac = 0.2
        return ("frac", frac) if frac > 0.0 else None
    if os.environ.get("BODEX_FINGER_CLOSE_STEPS", "").strip():
        return ("steps", _env_int_range("BODEX_FINGER_CLOSE_STEPS", "10,20"))
    return ("knots", _env_int_range("BODEX_FINGER_CLOSE_KNOTS", "4,8"))


FINGER_CLOSE_PROFILES = ("linear", "ease_in", "smoothstep")


def _finger_close_profile():
    """Timing of the finger closure, ``BODEX_FINGER_CLOSE_PROFILE``.

    ``smoothstep`` (3s^2 - 2s^3, default) starts and ends at rest. ``linear``
    moves at constant speed. ``ease_in`` (s^2) starts at rest and reaches the
    grasp at twice the linear speed. With the legacy ``BODEX_FINGER_CLOSE_FRAC``
    set, the default is ``linear`` so that variable restores the old behavior.
    """
    default = "linear" if os.environ.get("BODEX_FINGER_CLOSE_FRAC", "").strip() else "smoothstep"
    profile = os.environ.get("BODEX_FINGER_CLOSE_PROFILE", default).strip().lower()
    return profile if profile in FINGER_CLOSE_PROFILES else default


def _shape_close_alpha(s, profile):
    if profile == "ease_in":
        return s * s
    if profile == "smoothstep":
        return s * s * (3.0 - 2.0 * s)
    return s


def _finger_close_desc(cfg):
    profile = _finger_close_profile()
    if cfg[0] == "frac":
        return f"last {cfg[1]:.2f} of the retimed approach, {profile}"
    if cfg[0] == "knots":
        return (
            f"last {cfg[1][0]}-{cfg[1][1]} TrajOpt waypoints (random per traj) "
            f"at the grasp end, {profile}"
        )
    return (
        f"last {cfg[1][0]}-{cfg[1][1]} frames (random per traj) of the retimed approach, {profile}"
    )


def _finger_close_start(t, cfg):
    """Frame where fingers leave ``mogen_init``; they reach the grasp at ``t - 1``."""
    if cfg[0] == "frac":
        if cfg[1] >= 1.0:
            return 0
        start = int(math.floor((1.0 - cfg[1]) * t))
    else:
        start = t - 1 - random.randint(*cfg[1])
    return min(t - 2, max(0, start))


def _close_fingers_from(robot_pose, init_qpos, grasp_qpos, arm_dof, t0, profile="linear"):
    """Hold init fingers up to frame ``t0``, then blend to grasp at the last frame
    along ``profile`` (see ``_finger_close_profile``)."""
    dof = int(arm_dof) if arm_dof is not None else 7
    if robot_pose.shape[-1] <= dof or robot_pose.shape[0] == 0:
        return robot_pose
    init_h = init_qpos.reshape(-1)[dof : robot_pose.shape[-1]]
    grasp_h = grasp_qpos.reshape(-1)[dof : robot_pose.shape[-1]]
    out = robot_pose.clone()
    t = int(robot_pose.shape[0])
    if t == 1:
        alpha = out.new_ones(t)
    else:
        idx = torch.arange(t, device=out.device, dtype=out.dtype)
        alpha = ((idx - t0) / max(t - 1 - t0, 1)).clamp(0.0, 1.0)
        alpha = _shape_close_alpha(alpha, profile)
    out[:, dof:] = (1.0 - alpha[:, None]) * init_h + alpha[:, None] * grasp_h
    return out


def _knot_path_index(n_raw, knot, keep_grasp_end):
    """Index into the flipped plan (see ``_flip_reverse_plan``) of reverse-plan
    TrajOpt waypoint ``knot``; waypoints 0-1 are the start dwell."""
    offset = 0 if keep_grasp_end else 2
    return float(min(max((n_raw - 1) - (knot - offset), 0), n_raw - 1))


def _close_fingers_along(robot_pose, progress, init_qpos, grasp_qpos, arm_dof, p0, p1, profile):
    """Fingers hold init up to path index ``p0`` and reach grasp at ``p1``.

    ``progress`` is each frame's fractional index into the plan waypoints.
    Returns the poses and the last frame still at init fingers.
    """
    dof = int(arm_dof) if arm_dof is not None else 7
    if robot_pose.shape[-1] <= dof or robot_pose.shape[0] == 0:
        return robot_pose, 0
    init_h = init_qpos.reshape(-1)[dof : robot_pose.shape[-1]]
    grasp_h = grasp_qpos.reshape(-1)[dof : robot_pose.shape[-1]]
    progress = progress.to(device=robot_pose.device, dtype=robot_pose.dtype)
    alpha = ((progress - p0) / max(p1 - p0, 1e-6)).clamp(0.0, 1.0)
    alpha = _shape_close_alpha(alpha, profile)
    out = robot_pose.clone()
    out[:, dof:] = (1.0 - alpha[:, None]) * init_h + alpha[:, None] * grasp_h
    t0 = max(int((progress <= p0).sum()) - 1, 0)
    return out, t0


def _flip_reverse_plan(position, keep_grasp_end: bool):
    """Flip grasp→retract TrajOpt waypoints to retract→grasp.

    TrajOpt repeats the start (first two steps) and goal (last two) so
    finite-difference vel/acc are zero. ``[2:-2]`` drops those dwells when the
    plan already ends at the approach target. Reverse planning puts the grasp
    at the unflipped start, so dropping ``[2:]`` would end short of grasp.
    """
    while position.ndim > 2 and position.shape[0] == 1:
        position = position[0]
    if position.ndim == 3:
        position = position[0]
    if position.shape[0] > 4:
        position = position[:-2] if keep_grasp_end else position[2:-2]
    return torch.flip(position, [0])


def _snap_last_to_qpos(robot_pose, qpos):
    goal = qpos.reshape(-1).to(device=robot_pose.device, dtype=robot_pose.dtype)
    if robot_pose.shape[0] == 0 or robot_pose.shape[-1] != goal.shape[-1]:
        return robot_pose
    out = robot_pose.clone()
    out[-1] = goal
    return out


def _ik_approach_goal(arm_ik, target_qpos, init_ah_qpos, arm_dof, extra_seeds):
    """IK the approach endpoint. Returns (plan_qpos, end_qpos, vel).

    ``end_qpos`` keeps the target hand joints (pregrasp or grasp). MotionGen may
    then replace those fingers with ``mogen_init`` when
    ``BODEX_FINGER_CLOSE_FRAC`` is positive.
    """
    if target_qpos.shape[0] >= 2:
        q1 = get_armhand_qpos(
            arm_ik,
            target_qpos[1],
            init_ah_qpos.clone(),
            arm_dof,
            extra_seeds,
            init_ah_qpos=init_ah_qpos,
        )
        q0 = get_armhand_qpos(
            arm_ik, target_qpos[0], q1, arm_dof, extra_seeds, init_ah_qpos=init_ah_qpos
        )
        smooth_dof = 8 if arm_dof is None else int(arm_dof)
        if (q1[:, :smooth_dof] - q0[:, :smooth_dof]).abs().max() > 0.1:
            raise PlanningFailureError("Non-smooth IK fails")
        vel = (q0 - q1) / 0.02 / 10
        end_qpos = q0
    else:
        end_qpos = get_armhand_qpos(
            arm_ik,
            target_qpos[0],
            init_ah_qpos.clone(),
            arm_dof,
            extra_seeds,
            init_ah_qpos=init_ah_qpos,
        )
        vel = torch.zeros_like(end_qpos)
    return end_qpos, end_qpos, vel


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "-c",
        "--manip_cfg_file",
        type=str,
        default="fc_leap.yml",
        help="config file path",
    )

    parser.add_argument(
        "-f",
        "--save_folder",
        type=str,
        default=None,
        help="If None, use join_path(manip_cfg_file[:-4], $TIME) as save_folder",
    )

    parser.add_argument(
        "-m",
        "--save_mode",
        choices=["usd", "npy", "usd+npy", "none"],
        default="npy",
        help="Method to save results",
    )

    parser.add_argument(
        "-k",
        "--skip",
        action="store_false",
        help="If True, skip existing files. (default: True)",
    )
    parser.add_argument(
        "--randomize-g3-base",
        action=argparse.BooleanOptionalAction,
        default=os.environ.get("BODEX_RANDOMIZE_G3_BASE", "1").lower()
        not in ("0", "false", "no"),
        help=(
            "Before aligning the object, move the G3 chassis by at most 10 cm "
            "in XY (at most 5 cm forward) around its nominal offset and yaw it by a truncated normal "
            "(right arm: 10 deg in [-5, 25]; left arm: -10 deg in [-25, 5]). "
            "Default: enabled. Disable with --no-randomize-g3-base."
        ),
    )
    parser.add_argument(
        "--approach-to-grasp",
        action=argparse.BooleanOptionalAction,
        default=os.environ.get("BODEX_APPROACH_TO_GRASP", "1").lower()
        not in ("0", "false", "no"),
        help=(
            "Plan the approach to the grasp pose instead of the pregrasp "
            "waypoints. Default: enabled. Disable with --no-approach-to-grasp."
        ),
    )
    parser.add_argument(
        "--ignore-near-grasp-collision",
        action=argparse.BooleanOptionalAction,
        default=os.environ.get("BODEX_IGNORE_NEAR_GRASP_COLLISION", "1").lower()
        not in ("0", "false", "no"),
        help=(
            "Zero scene-collision weight on the grasp frame and the neighboring "
            "frame during trajopt. Default: enabled."
        ),
    )
    parser.add_argument(
        "--close-pregrasp-collision",
        action=argparse.BooleanOptionalAction,
        default=os.environ.get("BODEX_CLOSE_PREGRASP_COLLISION", "0").lower()
        not in ("0", "false", "no"),
        help=(
            "With waypoint finger closing over K waypoints, collision-check the "
            "floor(2K/3) waypoints nearest the grasp (and the start state) with "
            "the pregrasp fingers instead of the open mogen_init fingers. "
            "Default: disabled (open fingers everywhere)."
        ),
    )

    args = parser.parse_args()
    os.environ["BODEX_RANDOMIZE_G3_BASE"] = "1" if args.randomize_g3_base else "0"
    os.environ["BODEX_APPROACH_TO_GRASP"] = "1" if args.approach_to_grasp else "0"
    os.environ["BODEX_IGNORE_NEAR_GRASP_COLLISION"] = (
        "1" if args.ignore_near_grasp_collision else "0"
    )
    os.environ["BODEX_CLOSE_PREGRASP_COLLISION"] = "1" if args.close_pregrasp_collision else "0"
    approach_to_grasp = bool(args.approach_to_grasp)
    ignore_near_grasp_collision = bool(args.ignore_near_grasp_collision)
    close_pregrasp_collision = bool(args.close_pregrasp_collision)

    setup_logger("warn")
    if approach_to_grasp:
        log_warn("Approach target: grasp (skip pregrasp waypoints)")
    if ignore_near_grasp_collision:
        log_warn("Trajopt ignores scene collision on grasp and the neighboring frame")
    tensor_args = TensorDeviceType()
    manip_config_data = load_yaml(join_path(get_manip_configs_path(), args.manip_cfg_file))

    if args.save_folder is not None:
        save_folder = args.save_folder
    elif manip_config_data["exp_name"] is not None:
        save_folder = os.path.join(
            args.manip_cfg_file[:-4], manip_config_data["exp_name"], "traj_data"
        )
    else:
        save_folder = os.path.join(
            args.manip_cfg_file[:-4],
            datetime.datetime.now().strftime("%Y_%m_%d_%H_%M_%S"),
            "traj_data",
        )

    assert manip_config_data["world"]["type"] == "dexonomy"
    log_warn(f"Load dexonomy grasp pose from {manip_config_data['world']['template_path']}!")
    _fc = _finger_close_cfg()
    if _fc is not None:
        log_warn(
            f"Finger close {_finger_close_desc(_fc)}; "
            "MotionGen uses mogen_init fingers"
        )
    if close_pregrasp_collision:
        if _fc is not None and _fc[0] == "knots" and manip_config_data.get("arm_dof") is not None:
            log_warn(
                "Collision of the last floor(2K/3) closing waypoints uses pregrasp fingers"
            )
        else:
            log_warn("--close-pregrasp-collision needs waypoint finger closing; ignored")
            close_pregrasp_collision = False

    world_generator = get_world_config_dataloader(manip_config_data["world"], 1)

    save_mogen = SaveHelper(
        robot_file=manip_config_data["robot_file_with_arm"],
        save_folder=save_folder,
        task_name="grasp",
        mode=args.save_mode,
    )

    # Initialize hand forward kinematic model
    robot_config_data = load_yaml(
        join_path(get_robot_configs_path(), manip_config_data["robot_file"])
    )["robot_cfg"]
    hand_robocfg = RobotConfig.from_dict(robot_config_data)
    hand_model = CudaRobotModel(hand_robocfg.kinematics)

    init_ah_qpos = tensor_args.to_device(manip_config_data["mogen_init"]).view(1, -1)
    init_state = JointState.from_position(init_ah_qpos)
    arm_dof = manip_config_data.get("arm_dof", None)
    robot_file_with_arm = str(manip_config_data["robot_file_with_arm"])
    # g3_sharpa.yml (right) and g3_left_sharpa.yml (left).
    is_g3_sharpa = os.path.basename(robot_file_with_arm).startswith("g3_") and (
        "sharpa" in robot_file_with_arm
    )
    side = "left" if "left" in robot_file_with_arm else "right"
    shoulder_pos = None
    if arm_dof == 7 and "g3_" in robot_file_with_arm:
        shoulder_pos = tensor_args.to_device(G3_SHOULDER_POS[side]).view(1, 3)

    # Table assets add one mesh per convex piece and differ in piece count.
    # CUDA graphs fix the collision cache size, so reserve room up front.
    collision_cache = (
        {"obb": 4, "mesh": 64} if os.environ.get("BODEX_FINITE_TABLE") == "g3" else None
    )

    robot_config_data = load_yaml(
        join_path(get_robot_configs_path(), manip_config_data["robot_file_with_arm"])
    )["robot_cfg"]
    g3_posture = None
    posture_sampler = None
    if is_g3_sharpa:
        urdf_path = robot_config_data["kinematics"]["urdf_path"]
        if not os.path.isabs(urdf_path):
            urdf_path = join_path(get_assets_path(), urdf_path)
        posture_sampler = _G3PostureSampler(
            urdf_path, f"{side}_arm_base_link", G3_SHOULDER_POS[side]
        )
        lo, hi = _G3_LEG_SCALE_RANGE
        log_warn(
            f"G3 posture: new per trajectory, leg scale in [{lo:+g}, {hi:+g}]; "
            "reach checks use the shoulder of that posture"
        )
    # MotionGen keeps the full link list. IK below narrows robot_config_data.
    arm_robot_cfg = copy.deepcopy(robot_config_data)

    # Only the G3 table scenes are randomized, so other scenes get a single try.
    init_clearance_tries = (
        int(os.environ.get("BODEX_INIT_CLEARANCE_TRIES", str(INIT_CLEARANCE_TRIES)))
        if os.environ.get("BODEX_FINITE_TABLE") == "g3"
        else 1
    )

    tst = time.time()
    mg = None
    arm_iksolver = None
    init_checker = None
    dataset = world_generator.dataset
    for index in range(len(dataset)):
        sst = time.time()
        for resample in range(init_clearance_tries):
            # The posture comes first: object placement in the scene and the
            # reach check below use the shoulder of that posture.
            if posture_sampler is not None:
                g3_posture = posture_sampler.next()
                dataset.g3_shoulder_pos = posture_sampler.shoulder
                shoulder_pos = tensor_args.to_device(posture_sampler.shoulder).view(1, 3)
            world_info_dict = _load_world_info(dataset, index, resample)
            if "missing" in world_info_dict:
                break
            world_model = [WorldConfig.from_dict(world_info_dict["world_cfg"][0])]
            if init_checker is None:
                init_checker = RobotWorld(
                    RobotWorldConfig.load_from_config(
                        copy.deepcopy(arm_robot_cfg),
                        world_model[0],
                        tensor_args=tensor_args,
                        n_meshes=64,
                        collision_activation_distance=0.0,
                    )
                )
                init_sphere_idx = _arm_hand_sphere_idx(init_checker.kinematics)
                if posture_sampler is not None:
                    posture_sampler.register_models()
            else:
                init_checker.update_world(world_model[0])
            if _init_clearance_ok(init_checker, init_sphere_idx, init_ah_qpos):
                break
            leg = "" if posture_sampler is None else f" leg scale {posture_sampler.scale:+.2f}"
            log_warn(
                f"Initial arm/hand pose within {INIT_CLEARANCE} m of the scene "
                f"(resample {resample}{leg}), {world_info_dict['save_prefix'][0]}"
            )
        else:
            log_warn(
                f"No scene keeps the initial pose {INIT_CLEARANCE} m clear after "
                f"{init_clearance_tries} tries, {world_info_dict['save_prefix'][0]}"
            )
            _save_generation_failure(save_mogen, world_info_dict, init_ah_qpos, g3_posture)
            continue
        if "missing" in world_info_dict:
            continue

        if arm_iksolver is None:
            # IK only places the palm. Finger joints are copied from the grasp, and
            # those links are in contact with the object, so adding them here makes
            # the collision check reject a valid grasp.
            if arm_dof == 7:
                palm = (
                    "left_hand_C_MC"
                    if "left" in str(manip_config_data["robot_file_with_arm"])
                    else "right_hand_C_MC"
                )
                ik_link_names = [palm]
            else:
                ik_link_names = list(hand_model.transfered_link_name)
            robot_config_data["kinematics"]["link_names"] = ik_link_names
            robot_config_data["kinematics"]["ee_link"] = ik_link_names[0]
            ik_robot_cfg = RobotConfig.from_dict(robot_config_data, tensor_args)
            ik_config = IKSolverConfig.load_from_robot_config(
                ik_robot_cfg,
                world_model[0],
                tensor_args=tensor_args,
                high_precision=True,
                collision_activation_distance=0.0,
                self_collision_check=arm_dof != 7,
                self_collision_opt=arm_dof != 7,
                collision_cache=collision_cache,
            )
            arm_iksolver = IKSolver(ik_config)
            extra_seeds = None
            if arm_dof == 7:
                limits = arm_iksolver.kinematics.get_joint_limits().position
                low, high = limits[0], limits[1]
                extra_seeds = traj_detour.j1_window_extra_seeds(low, high, init_ah_qpos)
                # The updated ready pose sits near the table, so gradient IK from
                # that seed often stops in a colliding arm shape. Keep one seed at
                # the earlier collision-free elbow pose so the palm target is still
                # reachable. The trajectory still begins at mogen_init.
                if is_g3_sharpa:
                    prior = torch.zeros_like(extra_seeds[:, :1, :])
                    elbow = (
                        1.240364
                        if "left" in str(manip_config_data["robot_file_with_arm"])
                        else -1.240364
                    )
                    prior[..., 0] = init_ah_qpos.reshape(-1)[0]
                    prior[..., 3] = elbow
                    extra_seeds = torch.cat([extra_seeds, prior], dim=1)
            if posture_sampler is not None:
                posture_sampler.register_models()
        else:
            arm_iksolver.update_world(world_model)

        if mg is None:
            motion_gen_cfg = MotionGenConfig.load_from_robot_config(
                arm_robot_cfg,
                world_model=world_model[0],
                collision_activation_distance=0.0,
                self_collision_check=arm_dof != 7,
                collision_cache=collision_cache,
                ignore_near_grasp_collision=ignore_near_grasp_collision,
            )
            mg = MotionGen(motion_gen_cfg)
            if posture_sampler is not None:
                posture_sampler.register_models()

            def _ee_fk(q):
                state = mg.kinematics.get_state(q)
                return state.ee_position, state.ee_quaternion
        else:
            mg.update_world(world_model[0])

        target_qpos = _approach_target_qpos(
            world_info_dict, tensor_args, approach_to_grasp
        )
        failure_pose = init_ah_qpos
        try:
            if shoulder_pos is not None:
                palm = target_qpos[:2, :3] if target_qpos.shape[0] >= 2 else target_qpos[:, :3]
                reach = torch.linalg.norm(palm - shoulder_pos, dim=-1).max()
                if reach > G3_MAX_REACH:
                    raise PlanningFailureError(f"Out of reach {float(reach):.3f} m")
            plan_qpos, end_qpos, plan_vel = _ik_approach_goal(
                arm_iksolver,
                target_qpos,
                init_ah_qpos,
                arm_dof,
                extra_seeds,
            )
            finger_close = _finger_close_cfg()
            close_profile = _finger_close_profile()
            close_knots = (
                random.randint(*finger_close[1])
                if finger_close is not None and finger_close[0] == "knots"
                else None
            )
            pregrasp_knots = 0
            grasp_plan_qpos = plan_qpos
            if finger_close is not None and arm_dof is not None:
                # MotionGen sees an open hand at the grasp palm so the reverse
                # start is not in finger-object collision. Fingers are written
                # onto the approach below.
                plan_qpos = plan_qpos.clone()
                plan_qpos[..., int(arm_dof) :] = init_ah_qpos[..., int(arm_dof) :]
                plan_vel = torch.zeros_like(plan_qpos)
            failure_pose = plan_qpos
            if close_pregrasp_collision and close_knots is not None and arm_dof is not None:
                pregrasp_knots = (2 * close_knots) // 3
                pregrasp = _approach_target_qpos(world_info_dict, tensor_args, False)[0]
                check_qpos = plan_qpos.reshape(-1).clone()
                check_qpos[int(arm_dof) :] = pregrasp.reshape(-1)[7:]
                hand_dof = torch.arange(check_qpos.shape[0], device=check_qpos.device) >= int(
                    arm_dof
                )
                mg.set_near_grasp_hand_override(check_qpos, hand_dof, pregrasp_knots)
            else:
                mg.set_near_grasp_hand_override()

            # Motion planning
            target_state = JointState.from_numpy(
                position=plan_qpos,
                velocity=plan_vel,
                joint_names=mg.kinematics.joint_names,
            )
            plan_cfg = MotionGenPlanConfig(
                enable_finetune_trajopt=False,
                num_trajopt_seeds=4,
                max_attempts=1,
                ignore_near_grasp_collision=ignore_near_grasp_collision,
            )
            if arm_dof == 7 and is_g3_sharpa:
                # Try a short joint-space seed first. The ready pose is tucked
                # beside the table, so fall back to the graph planner if that
                # linear seed cannot reach it.
                plan_cfg = MotionGenPlanConfig(
                    enable_finetune_trajopt=False,
                    num_trajopt_seeds=4,
                    max_attempts=4,
                    enable_graph=False,
                    enable_graph_attempt=1,
                    timeout=8.0,
                    ignore_near_grasp_collision=ignore_near_grasp_collision,
                )
            mogen_result = mg.plan_single_js(
                start_state=target_state,
                goal_state=init_state,
                plan_config=plan_cfg,
            )
            if sum(mogen_result.success) == 0:
                log_warn(f"MoGen fails status={mogen_result.status}")
                raise PlanningFailureError("MoGen fails")
        except PlanningFailureError as e:
            log_warn(e, world_info_dict["save_prefix"][0])
            _save_generation_failure(save_mogen, world_info_dict, failure_pose, g3_posture)
            continue

        robot_pose = _flip_reverse_plan(
            mogen_result.optimized_plan.position, keep_grasp_end=approach_to_grasp
        )
        n_raw = int(robot_pose.shape[0])
        path_progress = torch.arange(n_raw, device=robot_pose.device, dtype=robot_pose.dtype)
        if arm_dof == 7:
            world_info_dict["robot_pose_raw"] = robot_pose
            detour, detour_m = traj_detour.is_arm_detour(
                robot_pose, joint_names=mg.kinematics.joint_names, arm_dof=arm_dof
            )
            if detour:
                log_warn(traj_detour.format_detour(detour_m), world_info_dict["save_prefix"][0])
                _save_generation_failure(save_mogen, world_info_dict, robot_pose, g3_posture)
                continue
            robot_pose, path_progress = retime_by_ee_speed(
                robot_pose, _ee_fk, fps=APPROACH_FPS, return_progress=True
            )
            world_info_dict["approach_fps"] = np.array([APPROACH_FPS])
        if finger_close is not None and arm_dof is not None:
            n_frame = int(robot_pose.shape[0])
            if close_knots is not None:
                robot_pose, close_t0 = _close_fingers_along(
                    robot_pose,
                    path_progress,
                    init_ah_qpos,
                    grasp_plan_qpos,
                    arm_dof,
                    _knot_path_index(n_raw, close_knots, approach_to_grasp),
                    _knot_path_index(n_raw, 1, approach_to_grasp),
                    close_profile,
                )
                world_info_dict["finger_close_knots"] = np.array([close_knots])
                world_info_dict["close_pregrasp_knots"] = np.array([pregrasp_knots])
            else:
                close_t0 = _finger_close_start(n_frame, finger_close)
                robot_pose = _close_fingers_from(
                    robot_pose,
                    init_ah_qpos,
                    grasp_plan_qpos,
                    arm_dof,
                    close_t0,
                    close_profile,
                )
            world_info_dict["finger_close_steps"] = np.array([n_frame - 1 - close_t0])
            world_info_dict["finger_close_profile"] = [close_profile]
        if approach_to_grasp:
            robot_pose = _snap_last_to_qpos(robot_pose, grasp_plan_qpos)
        if (
            finger_close is not None
            and arm_dof is not None
            and is_g3_sharpa
            and os.environ.get("BODEX_COLLISION_FINGER_CLOSE", "1").strip().lower()
            not in ("0", "false", "no")
        ):
            from dexonomy.util.collision_finger_close import apply_collision_finger_close

            robot_pose, close_profile, close_kind = apply_collision_finger_close(
                robot_pose, world_info_dict, close_t0, close_profile, side
            )
            world_info_dict["finger_close_profile"] = [close_profile]
            if close_kind not in ("keep", "disabled"):
                log_warn(f"Finger close {close_kind}")
        world_info_dict["robot_pose"] = robot_pose
        world_info_dict["approach_target"] = ["grasp" if approach_to_grasp else "pregrasp"]
        if g3_posture is not None:
            world_info_dict["g3_posture"] = g3_posture.reshape(1, -1)
        world_info_dict["world_model"] = world_model
        world_info_dict.pop("world_cfg")
        if "usd" not in args.save_mode:
            hand_name = world_info_dict["hand_name"][0]
            if hand_name == "real_shadow":
                world_info_dict["robot_pose"] = torch.cat(
                    [
                        world_info_dict["robot_pose"][:, :8],
                        world_info_dict["robot_pose"][:, 13:],
                        world_info_dict["robot_pose"][:, 8:13],
                    ],
                    axis=-1,
                )
            elif hand_name in ("sharpa", "sharpa_left", "g3_sharpa"):
                pass
            else:
                raise NotImplementedError
        save_mogen.save_piece(world_info_dict)
        log_warn(f"Sinlge Time (mogen): {time.time()-sst}")
    log_warn(f"Total Time: {time.time()-tst}")
