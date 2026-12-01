import math

import torch


def trapezoid_progress(total: float, fps: float, accel: float) -> torch.Tensor:
    """Rest-to-rest samples at ``fps`` of a path parameter ``s`` in [0, total].

    ``s`` is measured in seconds at the speed limit, so ds/dt <= 1 keeps the
    limits and |d2s/dt2| <= ``accel`` (1/s) bounds the acceleration. Returns
    increasing samples whose first and last values are 0 and ``total``.
    """
    v_peak = min(1.0, math.sqrt(accel * total))
    t_ramp = v_peak / accel
    duration = 2.0 * t_ramp + (total - v_peak * t_ramp) / v_peak
    n_seg = max(int(math.ceil(duration * fps - 1e-6)), 1)
    tau = torch.linspace(0, duration, n_seg + 1, dtype=torch.float64)
    s_ramp = 0.5 * accel * t_ramp**2
    s = torch.where(
        tau < t_ramp,
        0.5 * accel * tau**2,
        torch.where(
            tau > duration - t_ramp,
            total - 0.5 * accel * (duration - tau) ** 2,
            s_ramp + v_peak * (tau - t_ramp),
        ),
    )
    s[0], s[-1] = 0.0, total
    return s


def retime_by_ee_speed(
    qpos: torch.Tensor,
    fk,
    fps: float = 30.0,
    max_lin_vel: float = 0.125,
    max_ang_vel: float = math.radians(45.0),
    max_lin_acc: float = 0.25,
    dense: int = 32,
    return_progress: bool = False,
):
    """Resample a joint-space path at ``fps`` so the end effector stays under both speed limits.

    The motion starts and ends at rest. Acceleration is bounded by
    ``max_lin_acc`` for translation and by the same ramp time for rotation
    (``max_lin_acc / max_lin_vel * max_ang_vel``).

    Args:
        qpos: (N, D) waypoints, executed in order.
        fk: callable mapping (M, D) joints to ((M, 3) position, (M, 4) wxyz quaternion).
        fps: output frame rate; consecutive output frames are 1 / fps apart.
        max_lin_vel: end-effector translation limit, m/s.
        max_ang_vel: end-effector rotation limit, rad/s.
        max_lin_acc: end-effector translation acceleration limit, m/s^2.
        dense: samples per input segment used to measure the end-effector path.
        return_progress: also return, per output frame, its fractional index
            into ``qpos`` (0 at the first waypoint, N - 1 at the last).

    Returns:
        (K, D) frames whose first and last rows equal the input endpoints, and
        the (K,) progress when ``return_progress`` is set.
    """
    if qpos.shape[0] < 2:
        if return_progress:
            return qpos, torch.zeros(qpos.shape[0], device=qpos.device, dtype=qpos.dtype)
        return qpos
    alpha = torch.linspace(0, 1, dense + 1, device=qpos.device, dtype=qpos.dtype)[:-1]
    seg = qpos[:-1, None] + alpha[None, :, None] * (qpos[1:] - qpos[:-1])[:, None]
    path = torch.cat([seg.reshape(-1, qpos.shape[-1]), qpos[-1:]], dim=0)

    pos, quat = fk(path)
    pos, quat = pos.double(), quat.double()
    d_lin = torch.linalg.norm(pos[1:] - pos[:-1], dim=-1)
    # acos(|dot|) loses the small per-sample angles; the chord form stays accurate.
    chord = torch.minimum(
        torch.linalg.norm(quat[1:] - quat[:-1], dim=-1),
        torch.linalg.norm(quat[1:] + quat[:-1], dim=-1),
    )
    d_ang = 4.0 * torch.asin((chord / 2).clamp(max=1.0))
    dt = torch.maximum(d_lin / max_lin_vel, d_ang / max_ang_vel)
    t = torch.cat([torch.zeros_like(dt[:1]), torch.cumsum(dt, 0)])

    if float(t[-1]) <= 0:
        out = qpos[[0, -1]]
        if return_progress:
            return out, torch.tensor(
                [0.0, qpos.shape[0] - 1.0], device=qpos.device, dtype=qpos.dtype
            )
        return out
    t_out = trapezoid_progress(float(t[-1]), fps, max_lin_acc / max_lin_vel).to(t.device)
    idx = torch.searchsorted(t, t_out, right=True).clamp(1, path.shape[0] - 1)
    t0, t1 = t[idx - 1], t[idx]
    w = ((t_out - t0) / (t1 - t0).clamp(min=1e-12)).unsqueeze(-1).to(qpos.dtype)
    out = path[idx - 1] + w * (path[idx] - path[idx - 1])
    out[0], out[-1] = qpos[0], qpos[-1]
    if not return_progress:
        return out
    progress = ((idx - 1).to(qpos.dtype) + w.squeeze(-1)) / dense
    progress[0], progress[-1] = 0.0, qpos.shape[0] - 1.0
    return out, progress
