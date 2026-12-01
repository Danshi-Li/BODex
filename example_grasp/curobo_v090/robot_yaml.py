"""Convert a BODex v1 robot yaml into a cuRobo v0.9.0 kinematics dict."""

from __future__ import annotations

import copy
import os
from typing import Any, Dict

from bodex_paths import get_assets_path, get_robot_configs_path, join_path, load_yaml

_KINEMATICS_KEEP = {
    "base_link",
    "tool_frames",
    "collision_link_names",
    "collision_spheres",
    "collision_sphere_buffer",
    "self_collision_buffer",
    "self_collision_ignore",
    "debug",
    "asset_root_path",
    "mesh_link_names",
    "grasp_contact_link_names",
    "load_tool_frames_with_mesh",
    "urdf_path",
    "lock_joints",
    "extra_links",
    "add_object_link",
    "use_external_assets",
    "external_asset_path",
    "external_robot_configs_path",
    "extra_collision_spheres",
    "load_collision_spheres",
    "num_envs",
    "cspace",
    "load_meshes",
    "use_global_cumul",
    "format_version",
}

_CSPACE_KEEP = {
    "joint_names",
    "default_joint_position",
    "cspace_distance_weight",
    "null_space_weight",
    "null_space_maximum_distance",
    "max_acceleration",
    "max_jerk",
    "velocity_scale",
    "acceleration_scale",
    "jerk_scale",
    "position_limit_clip",
}


def _inline_collision_spheres(kin: Dict[str, Any], robot_cfg_dir: str) -> None:
    spheres = kin.get("collision_spheres")
    if not isinstance(spheres, str):
        return
    loaded = load_yaml(join_path(robot_cfg_dir, spheres))
    if isinstance(loaded, dict) and "collision_spheres" in loaded:
        loaded = loaded["collision_spheres"]
    kin["collision_spheres"] = loaded


def convert_robot_cfg(robot_cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Return ``{"kinematics": ...}`` that KinematicsLoaderCfg can consume."""
    data = copy.deepcopy(robot_cfg)
    if "robot_cfg" in data:
        data = data["robot_cfg"]
    kin = data.get("kinematics", data)
    ee_link = kin.get("ee_link")
    if "tool_frames" not in kin:
        if not ee_link:
            raise ValueError("robot yaml has neither tool_frames nor ee_link")
        kin["tool_frames"] = [ee_link]

    _inline_collision_spheres(kin, get_robot_configs_path())

    cspace = kin.get("cspace")
    if isinstance(cspace, dict):
        if "default_joint_position" not in cspace and "retract_config" in cspace:
            cspace["default_joint_position"] = cspace.pop("retract_config")
        kin["cspace"] = {k: v for k, v in cspace.items() if k in _CSPACE_KEEP}

    kin = {k: v for k, v in kin.items() if k in _KINEMATICS_KEEP}
    kin["format_version"] = 2.0
    kin.setdefault("external_asset_path", get_assets_path())
    kin.setdefault("external_robot_configs_path", get_robot_configs_path())
    return {"kinematics": kin}


def load_converted_robot_cfg(path: str) -> Dict[str, Any]:
    if not os.path.isabs(path):
        path = join_path(get_robot_configs_path(), path)
    return convert_robot_cfg(load_yaml(path))


def set_urdf_path(robot_cfg: Dict[str, Any], urdf_path: str) -> Dict[str, Any]:
    robot_cfg = copy.deepcopy(robot_cfg)
    robot_cfg["kinematics"]["urdf_path"] = urdf_path
    return robot_cfg


def set_tool_frames(robot_cfg: Dict[str, Any], tool_frames) -> Dict[str, Any]:
    robot_cfg = copy.deepcopy(robot_cfg)
    robot_cfg["kinematics"]["tool_frames"] = list(tool_frames)
    return robot_cfg
