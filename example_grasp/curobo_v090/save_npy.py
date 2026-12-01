"""Write Dexonomy-compatible npy results without BODex USD helpers."""

from __future__ import annotations

import os
from typing import Dict, List, Optional

import numpy as np
import torch

from bodex_paths import get_output_path, log_warn

NPY_SAVE_KEY = [
    "robot_pose",
    "robot_pose_raw",
    "approach_fps",
    "approach_target",
    "finger_close_steps",
    "finger_close_profile",
    "pregrasp_qpos",
    "grasp_qpos",
    "n_evo",
    "squeeze_qpos",
    "world_cfg",
    "manip_name",
    "scene_path",
    "g3_obj_pose",
    "g3_table_pose",
    "g3_table_dims",
    "g3_table_scale",
    "g3_table_asset",
    "g3_tabletop_z",
    "g3_base_pose",
    "g3_base_delta",
    "g3_obj_xy_delta",
    "g3_posture",
    "contact_point",
    "contact_frame",
    "contact_force",
    "grasp_error",
    "dist_error",
    "pene_error",
]


def _to_numpy(value):
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        return value.detach().to("cpu").numpy()
    if isinstance(value, np.ndarray):
        return value
    if isinstance(value, dict):
        return {k: _to_numpy(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_numpy(v) for v in value]
    return value


def dict_piece(d: Dict, piece_id: int, piece_num: int):
    new_d = {}
    for k, v in d.items():
        if isinstance(v, dict):
            new_d[k] = dict_piece(v, piece_id, piece_num)
        elif v is not None:
            each = len(v) // piece_num
            new_d[k] = v[piece_id * each : (piece_id + 1) * each]
            if each == 1 and isinstance(new_d[k][0], str):
                new_d[k] = new_d[k][0]
        else:
            new_d[k] = None
    return new_d


def dict_select(d: Dict, keys: List, cpu_numpy: bool = True):
    new_d = {}
    for k in keys:
        if k not in d:
            continue
        new_d[k] = d[k]
        if cpu_numpy and isinstance(new_d[k], torch.Tensor):
            new_d[k] = new_d[k].cpu().numpy()
    return new_d


class SaveNpyHelper:
    def __init__(self, save_folder: str, task_name: str = "grasp", joint_names: Optional[List[str]] = None):
        if os.path.isabs(save_folder):
            self.save_folder = save_folder
        else:
            self.save_folder = os.path.abspath(os.path.join(get_output_path(), save_folder))
        self.task_name = task_name
        self.joint_names = joint_names

    def save_piece(self, world_info_dict: Dict) -> None:
        file_prefix_lst = world_info_dict["save_prefix"]
        npy_dict = dict_select(world_info_dict, NPY_SAVE_KEY)
        for i, file_prefix in enumerate(file_prefix_lst):
            self._save_npy(dict_piece(npy_dict, i, len(file_prefix_lst)), file_prefix)

    def _save_npy(self, save_dict: Dict, file_prefix: str) -> str:
        save_dict["joint_names"] = self.joint_names
        save_path = os.path.join(self.save_folder, file_prefix + self.task_name + ".npy")
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        np.save(save_path, save_dict)
        log_warn(f"Save results to {save_path}")
        return save_path
