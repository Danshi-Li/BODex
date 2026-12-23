"""Sampling and path-quality policy shared by G3 planning and analysis."""

import math
import random

import numpy as np
from scipy.spatial.transform import Rotation

FAMILIES = ("curobo", "mink", "ompl")
SPACES = ("wrist_mm", "palm_mm", "palm_deg", "arm_rad")


def _require_keys(mapping, keys):
    if not isinstance(mapping, dict) or set(mapping) != set(keys):
        raise ValueError(f"Expected keys {keys}, got {mapping!r}")


def _number(x):
    return type(x) in (float, int) and math.isfinite(x)


class Policy:
    def __init__(self, cfg):
        _require_keys(cfg, ("weights", "ompl_planner", "max_lengths", "detour"))
        weights = cfg["weights"]
        _require_keys(weights, FAMILIES)
        if not all(_number(w) and w >= 0 for w in weights.values()):
            raise ValueError("Weights must be finite and nonnegative")
        total = sum(weights.values())
        if not total or not math.isfinite(total):
            raise ValueError("Set a positive finite total weight")
        self.probabilities = {k: weights[k] / total for k in FAMILIES if weights[k]}
        self.ompl = cfg["ompl_planner"]
        if self.ompl not in ("ompl_rrt_connect", "ompl_prm"):
            raise ValueError("Unknown OMPL planner")
        self.limits = cfg["max_lengths"]
        _require_keys(self.limits, SPACES)
        if any(
            x is not None and (not _number(x) or x <= 0) for x in self.limits.values()
        ):
            raise ValueError("Each max length must be positive and finite or null")
        detour = cfg["detour"]
        _require_keys(detour, ("ratio", "max_deviation_mm"))
        if not all(_number(x) and x > 0 for x in detour.values()):
            raise ValueError("Invalid wrist detour limits")
        self.detour = {
            "ratio_th": detour["ratio"],
            "max_dev_th": detour["max_deviation_mm"] / 1000,
        }

    def order(self, seed):
        """One weighted draw and, only on failure, one weighted alternative."""
        rng = random.Random(seed)
        pool = self.probabilities.copy()
        for _ in range(2):
            name = rng.choices(list(pool), weights=list(pool.values()))[0]
            yield name
            if len(pool) > 1:
                del pool[name]

    def violations(self, lengths):
        return [
            key
            for key, cap in self.limits.items()
            if not np.isfinite(lengths[key]) or (cap is not None and lengths[key] > cap)
        ]


def path_lengths(q, wrist_mm, palm_mm, palm_wxyz):
    """Cumulative variation at the saved frame rate, independently for each space."""

    def length(values):
        steps = np.diff(np.asarray(values, dtype=float), axis=0)
        return float(np.linalg.norm(steps, axis=1).sum())

    rot = Rotation.from_quat(np.roll(palm_wxyz, -1, axis=1))
    angles = (rot[:-1].inv() * rot[1:]).magnitude()
    return {
        "wrist_mm": length(wrist_mm),
        "palm_mm": length(palm_mm),
        "palm_deg": float(np.rad2deg(angles.sum())),
        "arm_rad": length(q[:, :7]),
    }
