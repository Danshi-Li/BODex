"""Path helpers that point at the BODex content tree, not cuRobo v0.9.0 assets."""

from __future__ import annotations

import json
import os
import re
from typing import Dict, Union

import numpy as np
import yaml
from yaml import SafeLoader as Loader

Loader.add_implicit_resolver(
    "tag:yaml.org,2002:float",
    re.compile(
        r"""^(?:
    [-+]?(?:[0-9][0-9_]*)\.[0-9_]*(?:[eE][-+]?[0-9]+)?
    |[-+]?(?:[0-9][0-9_]*)(?:[eE][-+]?[0-9]+)
    |\.[0-9_]+(?:[eE][-+][0-9]+)?
    |[-+]?[0-9][0-9_]*(?::[0-5]?[0-9])+\.[0-9_]*
    |[-+]?\.(?:inf|Inf|INF)
    |\.(?:nan|NaN|NAN))$""",
        re.X,
    ),
    list("-+0123456789."),
)

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
BODEX_ROOT = os.path.abspath(os.path.join(_THIS_DIR, "..", ".."))
CONTENT_PATH = os.path.join(BODEX_ROOT, "src", "curobo", "content")


def log_warn(*args, **kwargs):
    print(*args, **kwargs)


def get_content_path() -> str:
    return CONTENT_PATH


def get_configs_path() -> str:
    return os.path.join(CONTENT_PATH, "configs")


def get_assets_path() -> str:
    return os.path.join(CONTENT_PATH, "assets")


def get_manip_configs_path() -> str:
    return os.path.join(get_configs_path(), "manip")


def get_robot_configs_path() -> str:
    return os.path.join(get_configs_path(), "robot")


def get_output_path() -> str:
    return os.path.join(get_assets_path(), "output")


def join_path(path1: str, path2: str) -> str:
    if not isinstance(path2, str):
        return path2
    if os.path.isabs(path2):
        return path2
    return os.path.join(path1, path2)


def load_yaml(file_path: Union[str, Dict]) -> Dict:
    if isinstance(file_path, str):
        with open(file_path) as file_p:
            return yaml.load(file_p, Loader=Loader)
    return file_path


def write_yaml(data: Dict, file_path: str) -> None:
    with open(file_path, "w") as file:
        yaml.dump(data, file)


def load_json(file_path):
    if isinstance(file_path, str):
        with open(file_path) as file_p:
            return json.load(file_p)
    return file_path


def load_scene_cfg(scene_path):
    scene_cfg = np.load(scene_path, allow_pickle=True).item()

    def update_relative_path(d: dict):
        for k, v in d.items():
            if isinstance(v, dict):
                update_relative_path(v)
            elif k.endswith("_path") and isinstance(v, str):
                d[k] = os.path.join(os.path.dirname(scene_path), v)

    update_relative_path(scene_cfg["scene"])
    return scene_cfg
