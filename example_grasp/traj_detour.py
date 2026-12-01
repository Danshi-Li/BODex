"""Wrist-path detour checks and IK helpers for G3 approach planning."""

from __future__ import annotations

import os
import xml.etree.ElementTree as ET

import numpy as np
import torch

DETOUR_RATIO = 1.5
DETOUR_MAX_DEV = 0.12
J1_NEAR_RAD = float(np.deg2rad(90.0))
ARM_DOF = 7

_BODEX_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_URDF = {
    "right": os.path.join(
        _BODEX_ROOT,
        "src/curobo/content/assets/robot/g3_sharpa/g3_right_sharpa.urdf",
    ),
    "left": os.path.join(
        _BODEX_ROOT,
        "src/curobo/content/assets/robot/g3_sharpa/g3_left_sharpa.urdf",
    ),
}
_ORIGINS = {}


def _rpy_to_R(rpy):
    r, p, y = rpy
    cr, sr = np.cos(r), np.sin(r)
    cp, sp = np.cos(p), np.sin(p)
    cy, sy = np.cos(y), np.sin(y)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
    )


def _origin_T(origin_el):
    xyz = np.zeros(3)
    rpy = np.zeros(3)
    if origin_el is not None:
        if origin_el.get("xyz"):
            xyz = np.fromstring(origin_el.get("xyz"), sep=" ")
        if origin_el.get("rpy"):
            rpy = np.fromstring(origin_el.get("rpy"), sep=" ")
    T = np.eye(4)
    T[:3, :3] = _rpy_to_R(rpy)
    T[:3, 3] = xyz
    return T


def _parse_arm_origins(urdf_path, prefix):
    joints = {}
    for j in ET.parse(urdf_path).getroot().findall("joint"):
        name = j.get("name") or ""
        if name.startswith(prefix) and j.get("type") == "revolute":
            joints[name] = _origin_T(j.find("origin"))
    names = [f"{prefix}{i}" for i in range(1, ARM_DOF + 1)]
    missing = [n for n in names if n not in joints]
    if missing:
        raise RuntimeError(f"{urdf_path} missing {missing}")
    return [joints[n] for n in names]


def _origins(side):
    if side not in _ORIGINS:
        prefix = "left_arm_joint" if side == "left" else "right_arm_joint"
        _ORIGINS[side] = _parse_arm_origins(_URDF[side], prefix)
    return _ORIGINS[side]


def _rot_z_batch(q):
    c = np.cos(q)
    s = np.sin(q)
    T = np.zeros((q.shape[0], 4, 4), dtype=np.float64)
    T[:, 0, 0] = c
    T[:, 0, 1] = -s
    T[:, 1, 0] = s
    T[:, 1, 1] = c
    T[:, 2, 2] = 1.0
    T[:, 3, 3] = 1.0
    return T


def _fk_wrist(q, origins):
    T = np.broadcast_to(np.eye(4), (q.shape[0], 4, 4)).copy()
    for i, o in enumerate(origins):
        T = T @ o @ _rot_z_batch(q[:, i])
    return T[:, :3, 3]


def arm_side_from_names(joint_names):
    names = list(joint_names or [])
    if any(str(n).startswith("left_arm_joint") for n in names):
        return "left"
    return "right"


def _as_numpy_qpos(qpos):
    if torch.is_tensor(qpos):
        q = qpos.detach().cpu().numpy()
    else:
        q = np.asarray(qpos)
    q = np.asarray(q, dtype=np.float64)
    if q.ndim == 1:
        q = q.reshape(1, -1)
    while q.ndim > 2:
        q = q.reshape(-1, q.shape[-1])
    return q


def _arm_moving_prefix(q, arm_dof=ARM_DOF):
    if q.shape[0] < 3:
        return q
    dq = np.linalg.norm(np.diff(q[:, :arm_dof], axis=0), axis=1)
    moving = np.where(dq > 1e-5)[0]
    if moving.size == 0:
        return q[:1]
    return q[: moving[-1] + 2]


def detour_metrics(qpos, joint_names=None, arm_dof=ARM_DOF):
    """Wrist chord ratio and max deviation of an arm trajectory.

    ``qpos`` is ``(T, dof)``. Trailing frozen-arm frames are dropped.
    """
    q = _arm_moving_prefix(_as_numpy_qpos(qpos), arm_dof=arm_dof)
    if q.shape[0] < 2 or q.shape[1] < arm_dof:
        return None
    p = _fk_wrist(q[:, :arm_dof], _origins(arm_side_from_names(joint_names)))
    chord = float(np.linalg.norm(p[-1] - p[0]))
    plen = float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())
    ratio = plen / max(chord, 1e-6)
    v = p[-1] - p[0]
    vlen = float(np.linalg.norm(v))
    if vlen < 1e-8:
        max_dev = float(np.linalg.norm(p - p[0], axis=1).max())
    else:
        t = ((p - p[0]) @ v) / (vlen * vlen)
        proj = p[0] + np.clip(t, 0.0, 1.0)[:, None] * v
        max_dev = float(np.linalg.norm(p - proj, axis=1).max())
    j1 = np.unwrap(q[:, 0])
    return {
        "n": int(q.shape[0]),
        "chord": chord,
        "plen": plen,
        "ratio": float(ratio),
        "max_dev": max_dev,
        "j1_travel": float(j1.max() - j1.min()),
    }


def is_arm_detour(
    qpos,
    joint_names=None,
    arm_dof=ARM_DOF,
    ratio_th=DETOUR_RATIO,
    max_dev_th=DETOUR_MAX_DEV,
):
    metrics = detour_metrics(qpos, joint_names=joint_names, arm_dof=arm_dof)
    if metrics is None:
        return False, metrics
    hit = metrics["ratio"] > ratio_th and metrics["max_dev"] > max_dev_th
    return bool(hit), metrics


def format_detour(metrics):
    if not metrics:
        return "arm detour"
    return (
        f"Arm detour ratio={metrics['ratio']:.2f} "
        f"max_dev={metrics['max_dev']:.3f}m "
        f"(th {DETOUR_RATIO:g}/{DETOUR_MAX_DEV:g}m)"
    )


def j1_window_extra_seeds(low, high, init_q, n=32, j1_span=J1_NEAR_RAD):
    """Random IK seeds with shoulder pan kept near the ready pose."""
    extra = low + (high - low) * torch.rand(
        (1, n, low.numel()), device=low.device, dtype=low.dtype
    )
    j1_init = init_q.reshape(-1)[0].to(dtype=extra.dtype, device=extra.device)
    lo = torch.maximum(low[0], j1_init - j1_span)
    hi = torch.minimum(high[0], j1_init + j1_span)
    extra[..., 0] = lo + (hi - lo) * torch.rand(
        (1, n), device=extra.device, dtype=extra.dtype
    )
    return extra


def pick_ik_near_init(success, solution, init_q, arm_dof=None, j1_limit=J1_NEAR_RAD):
    """Pick a successful IK whose ``j1`` is closest to the ready pose."""
    if solution is None:
        return None
    sol = solution
    if torch.is_tensor(sol):
        pass
    else:
        sol = torch.as_tensor(sol)
    while sol.ndim > 2 and sol.shape[0] == 1:
        sol = sol[0]
    if sol.ndim == 3:
        sol = sol.reshape(-1, sol.shape[-1])
    if sol.ndim == 1:
        sol = sol.view(1, -1)
    if success is None:
        suc = torch.ones(sol.shape[0], dtype=torch.bool, device=sol.device)
    else:
        suc = success.reshape(-1).to(dtype=torch.bool)
        if suc.numel() == 1 and sol.shape[0] > 1:
            if not bool(suc[0].item()):
                return None
            suc = torch.ones(sol.shape[0], dtype=torch.bool, device=sol.device)
        elif suc.numel() != sol.shape[0]:
            n = min(int(suc.numel()), int(sol.shape[0]))
            suc = suc[:n]
            sol = sol[:n]
    if suc.numel() == 0 or not bool(suc.any().item()):
        return None
    cand = sol[suc]
    dof = cand.shape[-1] if arm_dof is None else min(int(arm_dof), cand.shape[-1])
    init_j1 = init_q.reshape(-1)[0].to(device=cand.device, dtype=cand.dtype)
    dj1 = (cand[:, 0] - init_j1).abs()
    near = dj1 <= j1_limit
    if bool(near.any().item()):
        cand = cand[near]
        dj1 = dj1[near]
    idx = int(torch.argmin(dj1).item())
    picked = cand[idx : idx + 1]
    if dof < picked.shape[-1]:
        picked = picked[:, :dof]
    return picked
