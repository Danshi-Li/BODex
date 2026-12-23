"""Grasp clearance in metres for reverse TrajOpt knots, and a forward replay check."""

import numpy as np
import torch
from .grid import GAP, TOL, COS

ZONE = 0.012


def margins(xyz, alignment, mid, end, delayed):
    # Execution goes from the last knot to the first. Latch the first *joint* hit.
    hit = ((xyz - mid[..., :3]).square().sum(-1) <= TOL**2) & (alignment.abs() >= COS)
    hits = hit.float()
    earlier = hits.flip(1).cumsum(1).flip(1) - hits
    before = earlier < 0.5
    distance = torch.linalg.vector_norm(xyz - end, dim=-1)
    anchor = (distance * (hit & before)).sum(-1, keepdim=True)
    u = ((distance - ZONE) / (anchor - ZONE).clamp_min(1e-6)).clamp(0.0, 1.0)
    # 1 - (1-u)^2 retains more clearance early in the approach.
    post = GAP * (u + delayed * u * (1.0 - u))
    return before, torch.where(before, GAP, post)


def penalty(signed_center, radii, margin):
    # Warp ESDF is positive *inside* the mesh, without query radius. Retain
    # cuRobo's 3 mm quadratic-to-linear loss width while moving its activation.
    error = torch.relu(signed_center + (radii + margin.unsqueeze(-1)))
    return torch.where(error > GAP, error - 0.5 * GAP, (0.5 / GAP) * error.square())


def profile(t, delayed=False):
    """Independent check on execution-order arrays, in mm. j=-1 means missed."""
    hits = np.flatnonzero((t[:, 0] <= 1000 * TOL) & (t[:, 1] >= COS))
    m = np.full(len(t), 1000 * GAP)
    if not len(hits):
        return -1, m
    j = int(hits[0])
    d = t[:, 2] - 1000 * ZONE
    u = np.clip(d[j + 1 :] / max(d[j], 0.001), 0.0, 1.0)
    m[j + 1 :] *= u * (2 - u) if delayed else u
    return j, m


def audit(t, delayed=False):
    j, m = profile(t, delayed)
    valid = j >= 0 and t[: j + 1, 3].min() >= 1000 * GAP
    after = (np.arange(len(t)) > j) & (t[:, 2] > 1000 * ZONE)
    worst = float(np.max(m[after] - t[after, 3], initial=0.0)) if valid else None
    return bool(valid and worst == 0 and not t[after, 5].any()), worst
