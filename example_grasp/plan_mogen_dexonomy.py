# Standard Library
import time
import os
import sys
import datetime
import copy

_EX_DIR = os.path.dirname(os.path.abspath(__file__))
if _EX_DIR not in sys.path:
    sys.path.insert(0, _EX_DIR)
import traj_detour
from g3_fingers import (
    _close_fingers_along,
    _close_fingers_from,
    _finger_close_cfg,
    _finger_close_desc,
    _finger_close_profile,
    _finger_close_start,
    _knot_path_index,
)
from g3_posture import G3PostureSampler as _G3PostureSampler, _G3_LEG_SCALE_RANGE

# Third Party
import torch
import numpy as np
import argparse

# CuRobo
from curobo.geom.sdf.world import WorldConfig
from curobo.types.base import TensorDeviceType
from curobo.cuda_robot_model.cuda_robot_model import CudaRobotModel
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
    return _collate_world(item)


def _collate_world(item):
    world_info_dict = _world_config_collate_fn([item.copy()])
    if "missing" not in world_info_dict:
        for k, v in world_info_dict.items():
            if "qpos" in k or k == "scene_path":
                world_info_dict[k] = v[0]
    return world_info_dict


def _index_stream(dataset, sampler=None, heartbeat=None):
    """Indices of the grasps to plan.

    Without a sampler this is range(len(dataset)): the fixed list of the config, once. With a persistent sampler the
    dataset list is replaced by a freshly drawn batch whenever the previous one is done, until the stop file
    BODEX_PERSIST_STOP exists. The models built by the loop body stay alive across batches."""
    if sampler is None:
        yield from range(len(dataset))
        return
    stop = os.environ.get("BODEX_PERSIST_STOP")
    while not (stop and os.path.exists(stop)):
        dataset.grasp_path_lst = np.array(sampler.draw())
        for i in range(len(dataset)):
            if heartbeat:
                with open(heartbeat, "a"):
                    os.utime(heartbeat, None)
            yield i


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


def parse_args(argv=None):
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

    parser.add_argument(
        "--persistent_index",
        type=str,
        default=None,
        help=(
            "Persistent worker: keep the models loaded and keep drawing small batches of grasps from this index "
            "(dexonomy/script/traj_prefilter.py) until the stop file BODEX_PERSIST_STOP appears, instead of planning "
            "the fixed list of the config once. Needs --succ_traj_dir."
        ),
    )
    parser.add_argument("--persistent_batch", type=int, default=48, help="grasps per drawn batch")
    parser.add_argument("--worker_id", type=int, default=0, help="persistent worker number (sampler seed, tags)")
    parser.add_argument("--succ_traj_dir", type=str, default=None, help="succ_traj folder whose counts weight the draws")
    parser.add_argument(
        "--no_type_weight",
        action="store_true",
        help="persistent: draw scene types uniformly instead of with probability proportional to exp(-10 p)",
    )
    parser.add_argument("--heartbeat", type=str, default=None, help="persistent: file touched at every grasp")

    return parser.parse_args(argv)


def build_planner(args, *, batch_size=1, joint=False, table_clearance=0.0, native_solver=None):
    """Keep CUDA solvers alive across requests from the CLI or the mixed planner."""
    os.environ["BODEX_RANDOMIZE_G3_BASE"] = "1" if args.randomize_g3_base else "0"
    os.environ["BODEX_APPROACH_TO_GRASP"] = "1" if args.approach_to_grasp else "0"
    os.environ["BODEX_IGNORE_NEAR_GRASP_COLLISION"] = (
        "1" if args.ignore_near_grasp_collision else "0"
    )
    os.environ["BODEX_CLOSE_PREGRASP_COLLISION"] = "1" if args.close_pregrasp_collision else "0"
    approach_to_grasp = bool(args.approach_to_grasp)
    ignore_near_grasp_collision = bool(args.ignore_near_grasp_collision)
    close_pregrasp_collision = bool(args.close_pregrasp_collision)

    if joint and (not approach_to_grasp or close_pregrasp_collision):
        raise ValueError("Joint planning requires a grasp goal without a proxy hand")
    setup_logger("warn")
    if joint:
        from g3_world import JointWorld, split_world
        log_warn(f"Joint planning, table clearance {1000 * table_clearance:g} mm throughout")
    elif approach_to_grasp:
        log_warn("Approach target: grasp (skip pregrasp waypoints)")
    if ignore_near_grasp_collision and not joint:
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
    _fc = None if joint else _finger_close_cfg()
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
    # Clutter mode adds one mesh per scene object (up to ~12 objects, the container merged into one mesh) on top of the table pieces.
    n_cache_meshes = 128 if os.environ.get("BODEX_SCENE_MODE", "tabletop").lower() == "clutter" else 64
    collision_cache = (
        {"obb": 4, "mesh": n_cache_meshes} if os.environ.get("BODEX_FINITE_TABLE") == "g3" else None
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

    mg = None
    arm_iksolver = None
    init_checker = None
    init_sphere_idx = extra_seeds = None
    dataset = world_generator.dataset

    def prepare_world(index, item):
        nonlocal init_checker, init_sphere_idx, shoulder_pos, g3_posture
        for resample in range(init_clearance_tries if item is None else 1):
            # The posture comes first: object placement in the scene and the
            # reach check below use the shoulder of that posture.
            if posture_sampler is not None:
                g3_posture = (
                    posture_sampler.next() if item is None else posture_sampler.apply(item["g3_posture"])
                )
                dataset.g3_shoulder_pos = posture_sampler.shoulder
                shoulder_pos = tensor_args.to_device(posture_sampler.shoulder).view(1, 3)
            world_info_dict = (
                _load_world_info(dataset, index, resample) if item is None else _collate_world(item)
            )
            if "missing" in world_info_dict:
                break
            if "clutter_unplaceable" in world_info_dict and bool(
                np.asarray(world_info_dict["clutter_unplaceable"]).reshape(-1)[0]
            ):
                # Clutter mode: no placement keeps every object on this table; draw another table/chassis.
                log_warn(
                    f"Clutter scene does not fit on the sampled table (resample {resample}), "
                    f"{world_info_dict['save_prefix'][0]}"
                )
                continue
            world_model = [WorldConfig.from_dict(world_info_dict["world_cfg"][0])]
            if init_checker is None:
                init_checker = RobotWorld(
                    RobotWorldConfig.load_from_config(
                        copy.deepcopy(arm_robot_cfg),
                        world_model[0],
                        tensor_args=tensor_args,
                        n_meshes=n_cache_meshes,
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
            if item is not None:
                raise PlanningFailureError("start_clearance")
            log_warn(
                f"No scene keeps the initial pose {INIT_CLEARANCE} m clear after "
                f"{init_clearance_tries} tries, {world_info_dict['save_prefix'][0]}"
            )
            _save_generation_failure(save_mogen, world_info_dict, init_ah_qpos, g3_posture)
            return
        if "missing" in world_info_dict:
            return

        return world_info_dict, world_model

    def load_solvers(world_model):
        nonlocal arm_iksolver, extra_seeds, mg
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
                n_collision_envs=batch_size if batch_size > 1 else None,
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
        elif batch_size == 1:
            arm_iksolver.update_world(world_model)

        motion_world = world_model[0]
        if joint:
            motion_world, obj = split_world(motion_world)
        if mg is None:
            motion_gen_cfg = MotionGenConfig.load_from_robot_config(
                arm_robot_cfg,
                world_model=motion_world,
                trajopt_particle_opt=not joint,
                collision_activation_distance=0.0,
                self_collision_check=arm_dof != 7,
                collision_cache=collision_cache,
                n_collision_envs=batch_size if batch_size > 1 else None,
                ignore_near_grasp_collision=ignore_near_grasp_collision and not joint,
            )
            mg = MotionGen(motion_gen_cfg)
            if joint:
                mg.joint_world = JointWorld(mg, table_clearance, batch_size)
            if posture_sampler is not None:
                posture_sampler.register_models()
        elif batch_size == 1:
            mg.update_world(motion_world)
        if joint and batch_size == 1:
            mg.joint_world.update([obj])

    def plan_one(index=None, *, item=None, detour_options=None):
        sst = time.time()
        prepared = prepare_world(index, item)
        if prepared is None:
            return
        world_info_dict, world_model = prepared
        load_solvers(world_model)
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
            pre_position = None
            if joint:
                pre_qpos = _ik_approach_goal(
                    arm_iksolver, _approach_target_qpos(world_info_dict, tensor_args, False),
                    init_ah_qpos, arm_dof, extra_seeds,
                )[0]
            plan_qpos, end_qpos, plan_vel = _ik_approach_goal(
                arm_iksolver,
                target_qpos,
                init_ah_qpos,
                arm_dof,
                extra_seeds,
            )
            finger_close = None if joint else _finger_close_cfg()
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
                    max_attempts=4 if item is None else 1,
                    enable_graph=False,
                    enable_graph_attempt=1,
                    timeout=8.0,
                    ignore_near_grasp_collision=ignore_near_grasp_collision,
                )
            retract = init_state
            if joint:
                # Both reverse legs are full 29-DoF solves. Do not exempt the
                # pregrasp leg. Keep its own plan config (MotionGen mutates it).
                retract = JointState.from_position(pre_qpos)
                mg.joint_world.grasp.fill_(False)
                plan_cfg.ignore_near_grasp_collision = False
                pre_cfg = plan_cfg.clone()
                first = mg.plan_single_js(retract, init_state, pre_cfg)
                if not first.success.item():
                    raise PlanningFailureError(f"pregrasp_{first.status.name}")
                pre_position = first.optimized_plan.position.clone()
                mg.joint_world.grasp.fill_(True)
            mogen_result = mg.plan_single_js(
                start_state=target_state,
                goal_state=retract,
                plan_config=plan_cfg,
            )
            if sum(mogen_result.success) == 0:
                log_warn(f"MoGen fails status={mogen_result.status}")
                if joint:
                    raise PlanningFailureError(f"grasp_{mogen_result.status.name}")
                raise PlanningFailureError("MoGen fails")
        except PlanningFailureError as e:
            if item is not None:
                raise
            log_warn(e, world_info_dict["save_prefix"][0])
            _save_generation_failure(save_mogen, world_info_dict, failure_pose, g3_posture)
            return

        return finish(item, world_info_dict, world_model, mogen_result.optimized_plan.position,
                      grasp_plan_qpos, finger_close, close_profile, close_knots, pregrasp_knots,
                      detour_options, g3_posture, sst, pre_position)

    def finish(item, world_info_dict, world_model, position, grasp_plan_qpos, finger_close,
               close_profile, close_knots, pregrasp_knots, detour_options, g3_posture, sst, pre_position=None):
        def _ee_fk(q):
            state = mg.kinematics.get_state(q)
            return state.ee_position, state.ee_quaternion

        # The mixed planner compares the same endpoint, including pregrasp.
        keep_end = approach_to_grasp or item is not None
        robot_pose = _flip_reverse_plan(position, keep_grasp_end=keep_end)
        if joint:
            first = _flip_reverse_plan(pre_position, keep_grasp_end=True)
            second = robot_pose
            if (first[-1] - second[0]).abs().max() > 1e-4:
                raise PlanningFailureError("pregrasp_discontinuity")
            robot_pose = torch.cat((first, second[1:]))
        n_raw = int(robot_pose.shape[0])
        path_progress = torch.arange(n_raw, device=robot_pose.device, dtype=robot_pose.dtype)
        if arm_dof == 7:
            world_info_dict["robot_pose_raw"] = robot_pose
            detour, detour_m = traj_detour.is_arm_detour(
                robot_pose, joint_names=mg.kinematics.joint_names, arm_dof=arm_dof,
                **(detour_options or {}),
            )
            if detour:
                if item is not None:
                    raise PlanningFailureError("detour")
                log_warn(traj_detour.format_detour(detour_m), world_info_dict["save_prefix"][0])
                _save_generation_failure(save_mogen, world_info_dict, robot_pose, g3_posture)
                return
            if joint:
                # Each segment comes to rest at its own endpoint, as on CPU.
                a = retime_by_ee_speed(first, _ee_fk, fps=APPROACH_FPS)
                b = retime_by_ee_speed(second, _ee_fk, fps=APPROACH_FPS)
                robot_pose = torch.cat((a, b[1:]))
                via_index = len(a) - 1
            else:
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
                    _knot_path_index(n_raw, close_knots, keep_end),
                    _knot_path_index(n_raw, 1, keep_end),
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
        if keep_end:
            robot_pose = _snap_last_to_qpos(robot_pose, grasp_plan_qpos)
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
        if item is not None:
            from curobo.util.save_helper import dict_piece, dict_select

            output = dict_piece(dict_select(world_info_dict, save_mogen.npy_save_key), 0, 1)
            output["joint_names"] = save_mogen.kin_model.joint_names
            if joint:
                output["pregrasp_index"] = via_index
            return output
        from dexonomy.util import traj_gate

        _pf = traj_gate.prefilter_reason(robot_pose)
        if _pf is not None:
            log_warn(f"Prefilter drop {world_info_dict['save_prefix'][0]}: {_pf}")
            return
        # the same succ_grasp can be drawn again in a later pass and then overwrites its traj_data file: count only new files
        _existed = save_mogen.exist_piece(world_info_dict["save_prefix"])
        save_mogen.save_piece(world_info_dict)
        if not _existed:
            traj_gate.note_planned()
        log_warn(f"Single Time (mogen): {time.time()-sst}")

    def plan_many(items, detour_options):
        """Native multi-world IK followed by reverse joint-space TrajOpt."""
        from g3_batch import solve

        results = [None] * len(items)
        rows = []
        for i, item in enumerate(items):
            try:
                info, models = prepare_world(None, item)
                target = _approach_target_qpos(info, tensor_args, approach_to_grasp)
                reach = torch.linalg.norm(target[:2, :3] - shoulder_pos, dim=-1).max()
                if reach > G3_MAX_REACH:
                    raise PlanningFailureError(f"Out of reach {float(reach):.3f} m")
                rows.append((i, info, models[0], target))
            except PlanningFailureError as exc:
                results[i] = str(exc)
        if not rows:
            return results

        load_solvers([rows[0][2]])
        if native_solver is not None:
            return native_solver(rows, batch_size, posture_sampler, mg, arm_iksolver,
                                 init_ah_qpos, extra_seeds, tensor_args, results)
        finger_close = None if joint else _finger_close_cfg()
        profile = _finger_close_profile()
        solutions = solve(rows, batch_size, posture_sampler, mg, arm_iksolver,
                          init_ah_qpos, extra_seeds, finger_close is not None, joint=joint)
        for (i, info, model, _), solution in zip(rows, solutions):
            if isinstance(solution, str):
                results[i] = solution
                continue
            posture = posture_sampler.apply(items[i]["g3_posture"])
            knots = (random.randint(*finger_close[1])
                     if finger_close is not None and finger_close[0] == "knots" else None)
            try:
                position, endpoint, pre_position = solution
                results[i] = finish(items[i], info, [model], position, endpoint, finger_close,
                                    profile, knots, 0, detour_options, posture, None, pre_position)
            except PlanningFailureError as exc:
                results[i] = str(exc)
        return results

    if batch_size > 1:
        if not is_g3_sharpa or close_pregrasp_collision or not ignore_near_grasp_collision:
            raise ValueError("Use --batch-size 1 for non-default G3 collision overrides")
        from g3_posture import load_batched_kinematics
        load_batched_kinematics()
        return dataset, plan_many
    return dataset, plan_one


if __name__ == "__main__":
    args = parse_args()
    dataset, plan_one = build_planner(args)
    sampler = None
    if args.persistent_index:
        from dexonomy.util.traj_sampler import PersistentSampler

        sampler = PersistentSampler(
            args.persistent_index,
            args.succ_traj_dir,
            worker_id=args.worker_id,
            batch=args.persistent_batch,
            type_weight=not args.no_type_weight,
            log=log_warn,
        )
    tst = time.time()
    from dexonomy.util import traj_gate

    for index in _index_stream(dataset, sampler, args.heartbeat):
        traj_gate.wait_backlog(log_warn)
        plan_one(index)
    log_warn(f"Total Time: {time.time()-tst}")
