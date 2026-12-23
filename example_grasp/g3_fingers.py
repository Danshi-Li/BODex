"""BODex G3 finger-closing profiles shared by cuRobo and CPU planning."""

import math
import os
import random

import torch

# MotionGen defaults. Reverse TrajOpt pads two stationary knots at retract.
G3_HORIZON = 32
G3_IGNORE_KNOTS = 2
# Only the hand can touch the grasp target in the final connected region.
CONTACT_ZONE = 0.012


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
    the last fraction of frames (``0`` disables the closing overlay).

    Returns ``("knots", (lo, hi))``, ``("frac", f)``, ``("steps", (lo, hi))`` or
    ``None`` when disabled.

    All finger joints share one progress curve. Contact checks do not
    rewrite the timing of individual fingers.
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
        start = math.floor((1.0 - cfg[1]) * t)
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


def near_end(step, length, knots):
    """Forward-direction equivalent of ArmBase._head_steps for a reversed plan."""
    count = (length * knots + G3_HORIZON - 1) // G3_HORIZON
    return step >= length - count


def grasp_collision_enabled():
    return (
        os.environ.get("BODEX_IGNORE_NEAR_GRASP_COLLISION", "1").lower() not in ("0", "false", "no")
        and _finger_close_cfg() is not None
    )


class GraspClosure:
    """Apply the G3 open-hand planning convention to a forward CPU approach."""

    def __init__(self, start, goal, pre, rng):
        self.initial = start
        self.goal = goal
        self.pre = pre
        self.cfg = _finger_close_cfg()
        self.knots = None
        self.pre_knots = 0
        if self.cfg[0] == "knots":
            lo, hi = self.cfg[1]
            self.knots = int(rng.integers(lo, hi + 1))
            if os.environ.get("BODEX_CLOSE_PREGRASP_COLLISION", "0").lower() in (
                "1",
                "true",
                "yes",
            ):
                self.pre_knots = (2 * self.knots) // 3

    def proxy(self, q, step, length):
        # Only the collision checker sees this posture.
        check = q.copy()
        fingers = self.pre if near_end(step, length, self.pre_knots) else self.initial
        check[7:] = fingers[7:]
        return check

    def close(self, q):
        pose = torch.from_numpy(q)
        start = torch.from_numpy(self.initial)
        goal = torch.from_numpy(self.goal)
        profile = _finger_close_profile()
        if self.knots is not None:
            # Mink iterates and OMPL vertices are unevenly spaced. Map the
            # retained TrajOpt knot range to the CPU plan's retimed frames.
            n_raw = G3_HORIZON - 2
            progress = torch.linspace(0, n_raw - 1, len(q), dtype=pose.dtype)
            pose, t0 = _close_fingers_along(
                pose,
                progress,
                start,
                goal,
                7,
                _knot_path_index(n_raw, self.knots, True),
                _knot_path_index(n_raw, 1, True),
                profile,
            )
        else:
            t0 = _finger_close_start(len(q), self.cfg)
            pose = _close_fingers_from(pose, start, goal, 7, t0, profile)
        return pose.numpy(), {
            "finger_close_profile": profile,
            "finger_close_steps": len(q) - 1 - t0,
            "finger_close_knots": self.knots,
            "close_pregrasp_knots": self.pre_knots,
        }
