"""Dexonomy motion generation on official cuRobo v0.9.0."""

from __future__ import annotations

import argparse
import copy
import datetime
import importlib.util
import math
import os
import random
import sys
import tempfile
import time
import xml.etree.ElementTree as ET

import numpy as np
import torch

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from bodex_paths import (  # noqa: E402
    BODEX_ROOT,
    get_assets_path,
    get_manip_configs_path,
    join_path,
    load_yaml,
    log_warn,
)
from robot_yaml import (  # noqa: E402
    load_converted_robot_cfg,
    set_tool_frames,
    set_urdf_path,
)
from save_npy import SaveNpyHelper  # noqa: E402

from curobo.collision_checking import RobotCollisionChecker, RobotCollisionCheckerCfg  # noqa: E402
from curobo.inverse_kinematics import InverseKinematics, InverseKinematicsCfg  # noqa: E402
from curobo.motion_planner import MotionPlanner, MotionPlannerCfg  # noqa: E402
from curobo.scene import Scene  # noqa: E402
from curobo.types import DeviceCfg, GoalToolPose, JointState, Pose  # noqa: E402


def _load_bodex_module(name: str, rel_path: str):
    path = os.path.join(BODEX_ROOT, rel_path)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


world_cfg_generator = _load_bodex_module(
    "bodex_world_cfg_generator",
    os.path.join("src", "curobo", "util", "world_cfg_generator.py"),
)
traj_retime = _load_bodex_module(
    "bodex_traj_retime",
    os.path.join("src", "curobo", "util", "traj_retime.py"),
)
traj_detour = _load_bodex_module(
    "bodex_traj_detour",
    os.path.join("example_grasp", "traj_detour.py"),
)

G3_MAX_REACH = world_cfg_generator.G3_MAX_REACH
G3_SHOULDER_POS = world_cfg_generator.G3_SHOULDER_POS
_world_config_collate_fn = world_cfg_generator._world_config_collate_fn
get_world_config_dataloader = world_cfg_generator.get_world_config_dataloader
retime_by_ee_speed = traj_retime.retime_by_ee_speed

torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

seed = 123
np.random.seed(seed)
torch.manual_seed(seed)
random.seed(seed)

APPROACH_FPS = 30.0
INIT_CLEARANCE = 0.025
INIT_CLEARANCE_TRIES = 20

_G3_HEAD_JOINTS = ("head_joint1", "head_joint2")
_G3_LEG_JOINTS = ("leg_joint1", "leg_joint2", "leg_joint3")
_G3_LEG_OFFSET = np.array([0.02, 0.07, 0.05])


class PlanningFailureError(Exception):
    pass


def _load_world_info(dataset, index, resample=0):
    world_info_dict = _world_config_collate_fn([dataset.load(index, resample)])
    if "missing" not in world_info_dict:
        for k, v in world_info_dict.items():
            if "qpos" in k or k == "scene_path":
                world_info_dict[k] = v[0]
    return world_info_dict


def _planned_side(tool_frames):
    name = tool_frames[0] if tool_frames else ""
    return "left" if str(name).startswith("left_") else "right"


def _arm_hand_sphere_idx(kinematics, side: str):
    cfg = kinematics.config.kinematics_config
    prefixes = (
        (
            "left_arm",
            "left_hand",
            "left_thumb",
            "left_index",
            "left_middle",
            "left_ring",
            "left_pinky",
        )
        if side == "left"
        else (
            "right_arm",
            "right_hand",
            "right_thumb",
            "right_index",
            "right_middle",
            "right_ring",
            "right_pinky",
        )
    )
    keep = torch.zeros(
        cfg.total_spheres, dtype=torch.bool, device=cfg.link_spheres.device
    )
    for name, link_idx in cfg.link_name_to_idx_map.items():
        if str(name).startswith(prefixes):
            keep |= cfg.link_sphere_idx_map == link_idx
    enabled = cfg.link_spheres[0, :, 3] > 0
    return torch.nonzero(keep & enabled).view(-1)


def _init_clearance_ok(checker, sphere_idx, qpos):
    spheres = checker.get_kinematics(qpos.view(1, 1, -1)).robot_spheres.clone()
    spheres[:, :, sphere_idx, 3] += INIT_CLEARANCE
    return float(checker.get_collision_constraint(spheres).max()) == 0.0


def _rpy_matrix(rpy):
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


def _matrix_rpy(rotation):
    pitch = np.arctan2(-rotation[2, 0], np.hypot(rotation[0, 0], rotation[1, 0]))
    if abs(np.cos(pitch)) < 1e-8:
        return 0.0, float(pitch), float(np.arctan2(-rotation[0, 1], rotation[1, 1]))
    roll = np.arctan2(rotation[2, 1], rotation[2, 2])
    yaw = np.arctan2(rotation[1, 0], rotation[0, 0])
    return float(roll), float(pitch), float(yaw)


def _sample_g3_posture(rng):
    head = np.array([rng.uniform(-0.5, 0.5), rng.uniform(0.2, 0.49)])
    # Below about -6 the crouched arm starts too close to the table; above about +4 IK misses.
    scale = float(rng.uniform(-6.0, 4.0))
    return head, scale * _G3_LEG_OFFSET, scale


def _rotate_fixed_joint(joint, delta):
    origin = joint.find("origin")
    rpy = np.array([float(v) for v in origin.get("rpy").split()])
    c, s = np.cos(delta), np.sin(delta)
    rotated = _rpy_matrix(rpy) @ np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    origin.set("rpy", " ".join(f"{v:.16g}" for v in _matrix_rpy(rotated)))


def _randomize_g3_posture_urdf(urdf_path):
    seed = os.environ.get("BODEX_G3_POSTURE_SEED")
    rng = np.random.default_rng(int(seed)) if seed else np.random.default_rng()
    head, leg_delta, scale = _sample_g3_posture(rng)
    tree = ET.parse(urdf_path)
    root = tree.getroot()
    for name, delta in zip(_G3_HEAD_JOINTS, head):
        _rotate_fixed_joint(root.find(f"./joint[@name='{name}']"), float(delta))
    for name, delta in zip(_G3_LEG_JOINTS, leg_delta):
        _rotate_fixed_joint(root.find(f"./joint[@name='{name}']"), float(delta))
    out_path = os.path.join(tempfile.gettempdir(), f"g3_posture_{os.getpid()}.urdf")
    tree.write(out_path, xml_declaration=True, encoding="utf-8")
    log_warn(
        "G3 posture: "
        f"head_joint1={head[0]:+.4f} head_joint2={head[1]:+.4f} "
        f"leg scale={scale:+.4f} leg delta={np.array2string(leg_delta, precision=4)} "
        f"urdf={out_path}"
    )
    return out_path, np.concatenate([head, leg_delta])


def _generation_failure_path(save_mogen, prefix) -> str:
    if isinstance(prefix, (list, tuple)):
        prefix = prefix[0]
    fail_root = os.path.join(os.path.dirname(save_mogen.save_folder.rstrip(os.sep)), "gen_fail")
    return os.path.join(fail_root, f"{prefix}grasp.npy")


def _save_generation_failure(save_mogen, world_info_dict, pose, g3_posture=None) -> None:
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


def _as_scene(world_cfg):
    if isinstance(world_cfg, list):
        world_cfg = world_cfg[0]
    return Scene.create(world_cfg)


def _update_checker_world(checker, scene):
    collision = getattr(checker, "scene_model", None)
    if collision is not None and hasattr(collision, "load_collision_model"):
        collision.load_collision_model(scene)
        return
    if hasattr(checker, "load_collision_model"):
        checker.load_collision_model(scene)


def _disable_rollout_self_collision(rollout_cfg):
    getter = getattr(rollout_cfg, "get_cost_manager_configs", None)
    if not callable(getter):
        return
    for cost_cfg in getter():
        disable = getattr(cost_cfg, "disable_self_collision", None)
        if callable(disable):
            disable()


def _disable_metrics_self_collision(cfg):
    """Zero post-check self-collision, matching BODex v1 self_collision_check=False.

    InverseKinematicsCfg.create only disables optimizer self-collision. Success
    still reads metrics_base.yml, which keeps a 5000 self-collision weight.
    """
    seen = set()

    def walk(obj):
        if obj is None:
            return
        obj_id = id(obj)
        if obj_id in seen:
            return
        seen.add(obj_id)
        _disable_rollout_self_collision(obj)
        for name in (
            "metrics_rollout_config",
            "core_cfg",
            "ik_solver_config",
            "trajopt_solver_config",
            "prm_graph_planner_config",
            "rrt_graph_planner_config",
            "resources_config",
            "rollout_config",
        ):
            walk(getattr(obj, name, None))

    walk(cfg)


def _g3_ik_lbfgs_iters():
    # BODex v1 high_precision uses 200 LBFGS steps. v0.9.0 inner_iters is 80,
    # so 240 is the nearest multiple that still overshoots 200.
    return 240


def get_armhand_qpos(
    arm_ik,
    palm_name,
    device_cfg,
    hand_pose_qpos,
    retract_qpos,
    arm_dof=None,
    extra_seeds=None,
    init_ah_qpos=None,
):
    dof = arm_ik.kinematics.dof
    pose = Pose.from_list(hand_pose_qpos.view(-1)[:7].tolist(), device_cfg=device_cfg)
    goal = GoalToolPose.from_poses(
        {palm_name: pose},
        ordered_tool_frames=arm_ik.kinematics.tool_frames,
    )
    current = JointState.from_position(retract_qpos.view(1, -1)[:, :dof])
    seed_config = current.position.view(1, 1, -1)
    if extra_seeds is not None:
        seed_config = torch.cat([seed_config, extra_seeds], dim=1)
    ik_result = arm_ik.solve_pose(
        goal_tool_poses=goal,
        current_state=current,
        seed_config=seed_config,
        return_seeds=min(8, int(seed_config.shape[1])),
    )
    ref = init_ah_qpos if init_ah_qpos is not None else retract_qpos
    solution = traj_detour.pick_ik_near_init(
        ik_result.success, ik_result.solution, ref, arm_dof=arm_dof
    )
    if solution is None:
        raise PlanningFailureError("IK fails")
    return torch.cat([solution, hand_pose_qpos.view(1, -1)[:, 7:]], dim=-1)


def _finger_close_cfg():
    """How the retimed approach closes fingers onto the grasp.

    Default: each trajectory draws N uniformly from ``BODEX_FINGER_CLOSE_STEPS``
    (``"10,20"``, inclusive, frames at ``APPROACH_FPS``) and fingers move only
    in the last N frames, along ``_finger_close_profile``. MotionGen plans with
    open ``mogen_init`` fingers. Setting ``BODEX_FINGER_CLOSE_FRAC`` switches to
    closing over the last fraction of frames instead (``0.2`` was the previous
    default); ``0`` interpolates grasp fingers over the whole path.

    Returns ``("frac", f)``, ``("steps", (lo, hi))`` or ``None`` when disabled.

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
    try:
        lo, hi = (int(v) for v in os.environ.get("BODEX_FINGER_CLOSE_STEPS", "10,20").split(","))
    except ValueError:
        lo, hi = 10, 20
    lo = max(1, lo)
    return ("steps", (lo, max(lo, hi)))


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


def _approach_target_qpos(world_info_dict, device_cfg, approach_to_grasp):
    key = "grasp_qpos_urdf" if approach_to_grasp else "pregrasp_qpos_urdf"
    if key not in world_info_dict:
        raise PlanningFailureError(f"Missing {key}")
    qpos = device_cfg.to_device(world_info_dict[key])
    if qpos.ndim == 1:
        qpos = qpos.view(1, -1)
    return qpos


def _ik_approach_goal(
    arm_ik,
    palm_name,
    device_cfg,
    target_qpos,
    init_ah_qpos,
    arm_dof,
    extra_seeds,
):
    """IK the approach endpoint. Hand joints stay at the target (pregrasp or grasp)."""
    if target_qpos.shape[0] >= 2:
        q1 = get_armhand_qpos(
            arm_ik,
            palm_name,
            device_cfg,
            target_qpos[1],
            init_ah_qpos.clone(),
            arm_dof,
            extra_seeds,
            init_ah_qpos=init_ah_qpos,
        )
        q0 = get_armhand_qpos(
            arm_ik,
            palm_name,
            device_cfg,
            target_qpos[0],
            q1,
            arm_dof,
            extra_seeds,
            init_ah_qpos=init_ah_qpos,
        )
        smooth_dof = 8 if arm_dof is None else int(arm_dof)
        if (q1[:, :smooth_dof] - q0[:, :smooth_dof]).abs().max() > 0.1:
            raise PlanningFailureError("Non-smooth IK fails")
        vel = (q0 - q1) / 0.02 / 10
        end_qpos = q0
    else:
        end_qpos = get_armhand_qpos(
            arm_ik,
            palm_name,
            device_cfg,
            target_qpos[0],
            init_ah_qpos.clone(),
            arm_dof,
            extra_seeds,
            init_ah_qpos=init_ah_qpos,
        )
        vel = torch.zeros_like(end_qpos)
    return end_qpos, end_qpos, vel


def _as_traj_qpos(pos):
    """Squeeze cuRobo v0.9.0 plan tensors to Dexonomy ``(T, dof)``."""
    if pos is None:
        return None
    while pos.ndim > 2 and pos.shape[0] == 1:
        pos = pos[0]
    if pos.ndim == 3:
        pos = pos[0]
    if pos.ndim == 1:
        pos = pos.view(1, -1)
    if pos.ndim != 2:
        raise PlanningFailureError(
            f"Expected trajectory (T, dof), got shape {tuple(pos.shape)}"
        )
    return pos


def _scalar_bool(value):
    if value is None:
        return None
    if torch.is_tensor(value):
        if value.numel() == 0:
            return None
        return bool(value.reshape(-1)[0].item())
    return bool(value)


def _constraint_hits(metrics):
    hits = []
    if metrics is None:
        return hits
    bag = getattr(metrics, "costs_and_constraints", None)
    if bag is None:
        return hits
    for collection in (bag.constraints, bag.hybrid_costs_constraints):
        if collection is None:
            continue
        for name, values in zip(collection.names, collection.values):
            if values is None or not torch.is_tensor(values) or values.numel() == 0:
                continue
            vmax = float(values.reshape(-1).max().item())
            if vmax > 0:
                hits.append(f"{name}={vmax:.3g}")
    return hits


def _limit_overshoots(traj, limits, joint_names):
    hits = []
    if traj is None or limits is None:
        return hits
    checks = (
        ("vel", "velocity", getattr(limits, "velocity", None)),
        ("acc", "acceleration", getattr(limits, "acceleration", None)),
        ("jerk", "jerk", getattr(limits, "jerk", None)),
        ("torque", "joint_torque", getattr(limits, "effort", None)),
    )
    names = list(joint_names or [])
    for label, attr, bounds in checks:
        values = getattr(traj, attr, None)
        if values is None and attr == "joint_torque":
            continue
        if values is None or bounds is None:
            continue
        hi = bounds[1].abs().clamp(min=1e-8)
        ratio = values.abs().reshape(-1, values.shape[-1]).max(dim=0).values / hi
        worst = int(torch.argmax(ratio).item())
        worst_ratio = float(ratio[worst].item())
        if worst_ratio > 1.0 + 1e-4:
            jn = names[worst] if worst < len(names) else str(worst)
            hits.append(f"{label}:{jn}={worst_ratio:.2f}x")
    return hits


def _format_mogen_fail(result, mg=None):
    if result is None:
        return "result=None"
    parts = []
    debug = getattr(result, "debug_info", None)
    if isinstance(debug, dict):
        src = debug.get("trajectory_source")
        if src:
            parts.append(f"src={src}")
        val = debug.get("validation")
        if isinstance(val, dict):
            for key in ("path_valid", "collision_valid", "limits_and_dynamics_valid"):
                ok = _scalar_bool(val.get(key))
                if ok is not None:
                    parts.append(f"{key}={ok}")
    duration = getattr(result, "timeopt_duration", None)
    if duration is not None and torch.is_tensor(duration) and duration.numel():
        dur = float(duration.reshape(-1)[0].item())
        parts.append("timeopt_duration=nan" if dur != dur else f"timeopt_duration={dur:.3f}s")
    metrics = getattr(result, "interpolated_metrics", None) or getattr(result, "metrics", None)
    hits = _constraint_hits(metrics)
    if hits:
        parts.append("metrics[" + ",".join(hits) + "]")
    traj = getattr(result, "interpolated_trajectory", None) or getattr(
        result, "js_solution", None
    )
    state = getattr(metrics, "state", None) if metrics is not None else None
    limits = None
    joint_names = []
    if mg is not None:
        try:
            limits = mg.kinematics.get_joint_limits()
        except Exception:
            limits = None
        joint_names = list(getattr(mg.kinematics, "joint_names", []) or [])
    overshoots = _limit_overshoots(traj, limits, joint_names)
    if state is not None:
        overshoots.extend(
            hit
            for hit in _limit_overshoots(state, limits, joint_names)
            if hit not in overshoots
        )
        js = getattr(state, "joint_state", None)
        if js is not None:
            overshoots.extend(
                hit
                for hit in _limit_overshoots(js, limits, joint_names)
                if hit not in overshoots
            )
    if overshoots:
        parts.append("overshoot[" + ",".join(overshoots) + "]")
    return " ".join(parts) if parts else str(debug)


def _plan_position(result):
    if result is None:
        return None
    success = getattr(result, "success", None)
    if success is None or int(torch.count_nonzero(success).item()) == 0:
        return None
    if hasattr(result, "get_interpolated_plan"):
        plan = result.get_interpolated_plan()
        pos = plan.position
    elif getattr(result, "js_solution", None) is not None:
        pos = result.js_solution.position
    else:
        pos = result.solution
    return _as_traj_qpos(pos)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--manip_cfg_file", type=str, default="fc_leap.yml")
    parser.add_argument("-f", "--save_folder", type=str, default=None)
    parser.add_argument(
        "-m",
        "--save_mode",
        choices=["usd", "npy", "usd+npy", "none"],
        default="npy",
    )
    parser.add_argument("-k", "--skip", action="store_false")
    parser.add_argument(
        "--randomize-g3-base",
        action=argparse.BooleanOptionalAction,
        default=os.environ.get("BODEX_RANDOMIZE_G3_BASE", "1").lower()
        not in ("0", "false", "no"),
    )
    parser.add_argument(
        "--approach-to-grasp",
        action=argparse.BooleanOptionalAction,
        default=os.environ.get("BODEX_APPROACH_TO_GRASP", "1").lower()
        not in ("0", "false", "no"),
        help=(
            "Plan the approach to the grasp pose instead of the pregrasp "
            "waypoints. Default: enabled."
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
    args = parser.parse_args()
    os.environ["BODEX_RANDOMIZE_G3_BASE"] = "1" if args.randomize_g3_base else "0"
    os.environ["BODEX_APPROACH_TO_GRASP"] = "1" if args.approach_to_grasp else "0"
    os.environ["BODEX_IGNORE_NEAR_GRASP_COLLISION"] = (
        "1" if args.ignore_near_grasp_collision else "0"
    )
    approach_to_grasp = bool(args.approach_to_grasp)
    ignore_near_grasp_collision = bool(args.ignore_near_grasp_collision)

    device_cfg = DeviceCfg()
    manip_path = args.manip_cfg_file
    if not os.path.isabs(manip_path):
        manip_path = join_path(get_manip_configs_path(), manip_path)
    manip_config_data = load_yaml(manip_path)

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
    log_warn("cuRobo backend: official v0.9.0")
    if approach_to_grasp:
        log_warn("Approach target: grasp (skip pregrasp waypoints)")
    if ignore_near_grasp_collision:
        log_warn("Trajopt ignores scene collision on grasp and the neighboring frame")

    world_generator = get_world_config_dataloader(manip_config_data["world"], 1)

    init_ah_qpos = device_cfg.to_device(manip_config_data["mogen_init"]).view(1, -1)
    init_state = JointState.from_position(init_ah_qpos)
    arm_dof = manip_config_data.get("arm_dof", None)
    robot_file_with_arm = str(manip_config_data["robot_file_with_arm"])
    is_g3_sharpa = os.path.basename(robot_file_with_arm).startswith("g3_") and (
        "sharpa" in robot_file_with_arm
    )
    side = "left" if "left" in robot_file_with_arm else "right"
    shoulder_pos = None
    if arm_dof == 7 and "g3_" in robot_file_with_arm:
        shoulder_pos = device_cfg.to_device(G3_SHOULDER_POS[side]).view(1, 3)

    collision_cache = (
        {"cuboid": 8, "mesh": 64} if os.environ.get("BODEX_FINITE_TABLE") == "g3" else None
    )

    arm_robot_cfg = load_converted_robot_cfg(robot_file_with_arm)
    g3_posture = None
    if is_g3_sharpa:
        urdf_path = arm_robot_cfg["kinematics"]["urdf_path"]
        if not os.path.isabs(urdf_path):
            urdf_path = join_path(get_assets_path(), urdf_path)
        urdf_path, g3_posture = _randomize_g3_posture_urdf(urdf_path)
        arm_robot_cfg = set_urdf_path(arm_robot_cfg, urdf_path)

    if arm_dof == 7:
        palm = "left_hand_C_MC" if side == "left" else "right_hand_C_MC"
    else:
        palm = arm_robot_cfg["kinematics"]["tool_frames"][0]
    ik_robot_cfg = set_tool_frames(arm_robot_cfg, [palm])

    save_mogen = SaveNpyHelper(save_folder=save_folder, task_name="grasp")
    init_clearance_tries = (
        int(os.environ.get("BODEX_INIT_CLEARANCE_TRIES", str(INIT_CLEARANCE_TRIES)))
        if os.environ.get("BODEX_FINITE_TABLE") == "g3"
        else 1
    )

    tst = time.time()
    mg = None
    arm_iksolver = None
    init_checker = None
    extra_seeds = None
    dataset = world_generator.dataset
    for index in range(len(dataset)):
        sst = time.time()
        world_info_dict = _load_world_info(dataset, index)
        if "missing" in world_info_dict:
            continue

        for resample in range(init_clearance_tries):
            if resample > 0:
                world_info_dict = _load_world_info(dataset, index, resample)
                if "missing" in world_info_dict:
                    break
            scene = _as_scene(world_info_dict["world_cfg"])
            if init_checker is None:
                init_checker = RobotCollisionChecker(
                    RobotCollisionCheckerCfg.load_from_config(
                        robot_config=copy.deepcopy(arm_robot_cfg),
                        scene_model=scene,
                        device_cfg=device_cfg,
                        n_meshes=64,
                        n_cuboids=8,
                        collision_activation_distance=0.0,
                    )
                )
                init_sphere_idx = _arm_hand_sphere_idx(
                    init_checker.kinematics, _planned_side(init_checker.kinematics.tool_frames)
                )
            else:
                _update_checker_world(init_checker, scene)
            if _init_clearance_ok(init_checker, init_sphere_idx, init_ah_qpos):
                break
            log_warn(
                f"Initial arm/hand pose within {INIT_CLEARANCE} m of the scene "
                f"(resample {resample}), {world_info_dict['save_prefix'][0]}"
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

        scene = _as_scene(world_info_dict["world_cfg"])
        if arm_iksolver is None:
            ik_num_seeds = 32
            if arm_dof == 7:
                ik_num_seeds = 34 if is_g3_sharpa else 33
            ik_self_collision = arm_dof != 7
            ik_kwargs = dict(
                robot=copy.deepcopy(ik_robot_cfg),
                scene_model=scene,
                collision_cache=collision_cache,
                device_cfg=device_cfg,
                num_seeds=ik_num_seeds,
                optimizer_collision_activation_distance=0.0,
                self_collision_check=ik_self_collision,
            )
            if not ik_self_collision:
                ik_kwargs["override_optimizer_num_iters"] = {"lbfgs": _g3_ik_lbfgs_iters()}
            ik_cfg = InverseKinematicsCfg.create(**ik_kwargs)
            if not ik_self_collision:
                _disable_metrics_self_collision(ik_cfg)
                log_warn(
                    "G3 IK: metrics self-collision disabled, "
                    f"LBFGS iters={_g3_ik_lbfgs_iters()}"
                )
            arm_iksolver = InverseKinematics(ik_cfg)
            if arm_dof == 7:
                limits = arm_iksolver.kinematics.get_joint_limits().position
                low, high = limits[0], limits[1]
                extra_seeds = traj_detour.j1_window_extra_seeds(low, high, init_ah_qpos)
                if is_g3_sharpa:
                    prior = torch.zeros_like(extra_seeds[:, :1, :])
                    elbow = 1.240364 if side == "left" else -1.240364
                    prior[..., 0] = init_ah_qpos.reshape(-1)[0]
                    prior[..., 3] = elbow
                    extra_seeds = torch.cat([extra_seeds, prior], dim=1)
        else:
            arm_iksolver.update_world(scene)

        if mg is None:
            mg_self_collision = arm_dof != 7
            mg_cfg = MotionPlannerCfg.create(
                robot=copy.deepcopy(arm_robot_cfg),
                scene_model=scene,
                collision_cache=collision_cache,
                device_cfg=device_cfg,
                self_collision_check=mg_self_collision,
                optimizer_collision_activation_distance=0.0,
                num_trajopt_seeds=4,
                interpolation_dt=0.01,
                enable_timeopt=True,
                ignore_near_grasp_collision=ignore_near_grasp_collision,
            )
            if not mg_self_collision:
                _disable_metrics_self_collision(mg_cfg)
            mg = MotionPlanner(mg_cfg)
            save_mogen.joint_names = list(mg.kinematics.joint_names)
            init_state.joint_names = list(mg.kinematics.joint_names)
            tool_frame = mg.kinematics.tool_frames[0]

            def _ee_fk(q, _mg=mg, _frame=tool_frame):
                if q.ndim == 1:
                    q = q.view(1, -1)
                state = _mg.kinematics.compute_kinematics(
                    JointState.from_position(q, joint_names=_mg.kinematics.joint_names)
                )
                pose = state.tool_poses.get_link_pose(_frame)
                pos = pose.position
                quat = pose.quaternion
                if pos.ndim == 3:
                    pos = pos.reshape(-1, 3)
                    quat = quat.reshape(-1, 4)
                return pos, quat

            try:
                mg.warmup(enable_graph=True, num_warmup_iterations=1)
            except Exception as exc:
                log_warn(f"MotionPlanner warmup skipped: {exc}")
        else:
            mg.update_world(scene)

        target_qpos = _approach_target_qpos(
            world_info_dict, device_cfg, approach_to_grasp
        )
        failure_pose = init_ah_qpos
        try:
            if shoulder_pos is not None:
                palm_xyz = target_qpos[:2, :3] if target_qpos.shape[0] >= 2 else target_qpos[:, :3]
                reach = torch.linalg.norm(palm_xyz - shoulder_pos, dim=-1).max()
                if reach > G3_MAX_REACH:
                    raise PlanningFailureError(f"Out of reach {float(reach):.3f} m")
            plan_qpos, end_qpos, plan_vel = _ik_approach_goal(
                arm_iksolver,
                palm,
                device_cfg,
                target_qpos,
                init_ah_qpos,
                arm_dof,
                extra_seeds,
            )
            finger_close = _finger_close_cfg()
            close_profile = _finger_close_profile()
            grasp_plan_qpos = plan_qpos
            if finger_close is not None and arm_dof is not None:
                plan_qpos = plan_qpos.clone()
                plan_qpos[..., int(arm_dof) :] = init_ah_qpos[..., int(arm_dof) :]
                plan_vel = torch.zeros_like(plan_qpos)
            failure_pose = plan_qpos

            target_state = JointState.from_position(
                plan_qpos,
                joint_names=mg.kinematics.joint_names,
            )
            target_state.velocity = plan_vel
            g3_plan = arm_dof == 7 and is_g3_sharpa
            max_attempts = 4 if g3_plan else 1
            # Attempt 0 is a short joint-space seed; graph starts at attempt 1.
            enable_graph_attempt = 1
            mogen_result = mg.plan_cspace(
                goal_state=init_state,
                current_state=target_state,
                max_attempts=max_attempts,
                enable_graph_attempt=enable_graph_attempt,
                finetune_attempts=1 if g3_plan else 0,
                ignore_near_grasp_collision=ignore_near_grasp_collision,
            )
            robot_pose = _plan_position(mogen_result)
            if robot_pose is None:
                log_warn(f"MoGen fails status={_format_mogen_fail(mogen_result, mg)}")
                raise PlanningFailureError("MoGen fails")
        except PlanningFailureError as e:
            log_warn(e, world_info_dict["save_prefix"][0])
            _save_generation_failure(save_mogen, world_info_dict, failure_pose, g3_posture)
            continue

        robot_pose = _flip_reverse_plan(robot_pose, keep_grasp_end=approach_to_grasp)
        if arm_dof == 7:
            world_info_dict["robot_pose_raw"] = robot_pose
            detour, detour_m = traj_detour.is_arm_detour(
                robot_pose, joint_names=mg.kinematics.joint_names, arm_dof=arm_dof
            )
            if detour:
                log_warn(traj_detour.format_detour(detour_m), world_info_dict["save_prefix"][0])
                _save_generation_failure(save_mogen, world_info_dict, robot_pose, g3_posture)
                continue
            robot_pose = retime_by_ee_speed(robot_pose, _ee_fk, fps=APPROACH_FPS)
            world_info_dict["approach_fps"] = np.array([APPROACH_FPS])
        if finger_close is not None and arm_dof is not None:
            n_frame = int(robot_pose.shape[0])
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
        world_info_dict["robot_pose"] = _as_traj_qpos(robot_pose)
        world_info_dict["approach_target"] = ["grasp" if approach_to_grasp else "pregrasp"]
        if g3_posture is not None:
            world_info_dict["g3_posture"] = g3_posture.reshape(1, -1)
        world_info_dict.pop("world_cfg", None)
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
