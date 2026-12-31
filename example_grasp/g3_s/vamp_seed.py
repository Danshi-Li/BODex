"""VAMP supplies geometric seeds only. TrajOpt optimizes all 29 joints."""
import time
import numpy as np
import vamp_g3
from cpu_g3 import Failure
from .robot import start
from .clearance import check_pose
from .grid import via, reached

FPS = 30
LINEAR, ANGULAR, JOINT = 0.124, np.deg2rad(44.8), 1.97
CAUSE = ("clear", "self", "table", "object", "gap")


def attach(s):
    assert np.array_equal(s.addr, np.arange(29)) and len(s.obj) == 1  # target only; neighbors are static world
    assert s.hand == set(range(s.palm, max(s.hand) + 1))
    assert len(s.mount) == 2
    try:
        return vamp_g3.Scene(
            s.m,
            s.d,
            s.palm,
            next(iter(s.obj)),
            s.m.body("hand-torso_base_link").id,
            s.goal[:3],
        )
    except ValueError as exc:
        # Older native builds only accept the first free joint as target.
        if "floating target first" in str(exc) or "one floating target" in str(exc):
            raise Failure("vamp_needs_rebuild") from exc
        raise


def duration(s, a, b):
    # Lower bound on constant joint-space interpolation time from sampled FK.
    n = max(8, int(np.ceil(np.linalg.norm(b[:7] - a[:7]) / 0.02)))
    p, r = map(np.array, zip(*(s.fk(x) for x in np.linspace(a, b, n + 1))))
    v = np.linalg.norm(np.diff(p, axis=0), axis=1)
    w = 2 * np.arccos(np.clip(abs((r[1:] * r[:-1]).sum(axis=1)), 0, 1))
    return max(
        float(n * v.max() / LINEAR),
        float(n * w.max() / ANGULAR),
        float(abs(b - a).max() / JOINT),
    )


def waypoint(s, robot, goal, alpha, rng, diag):
    mid, _ = via(s.pre, s.goal, alpha)
    guess = s.ik(mid, goal[:7])
    if guess is None:
        guess = s.ik(mid, start[:7])
    if guess is None:
        raise Failure("via_ik")
    # For a fixed arm IK, choose among collision-free intermediate hand states.
    # The first proposal minimizes integrated squared finger speed for fixed
    # segment durations. Additional samples allow independent finger motion.
    arm = guess[-1]
    t0, t1 = duration(s, start[:7], arm), duration(s, arm, goal[:7])
    ratio = t0 / (t0 + t1)
    diag["ratio"] = ratio
    f0, fg = start[7:], goal[7:]
    frac = np.r_[ratio, np.linspace(0.35, 0.95, 7), rng.uniform(0.3, 1, 24)]
    fingers = f0 + frac[:, None] * (fg - f0)
    fingers[8:] += rng.normal(size=(24, 22)) * 0.15
    fingers = np.clip(fingers, s.limits[0, 7:] + 1e-6, s.limits[1, 7:] - 1e-6)
    energy = ((fingers - f0) ** 2).sum(axis=1) / t0 + ((fg - fingers) ** 2).sum(
        axis=1
    ) / t1
    samples = np.column_stack(
        (np.tile(arm, (len(frac), 1)), fingers[np.argsort(energy)])
    )
    for k in range(0, len(samples), 8):
        codes = [v[0] for v in robot.probe(samples[k : k + 8], True)]
        if not k:
            diag["initial_via"] = CAUSE[codes[0]]
        if 0 in codes:
            idx = k + codes.index(0)
            diag["via_rank"] = idx
            return samples[idx]
    raise Failure("via_" + diag["initial_via"])


def first_radius(s, nodes, mid):
    """Freeze the first hit on leg one using the controller's 150 Hz grid.

    RRTC grows in both directions. The full approach leg is conservatively
    planned at 3 mm. This query assigns no timings to the optimizer output.
    """
    offset = 0
    for a, b in zip(nodes, nodes[1:]):
        ticks = max(1, int(np.ceil(FPS * duration(s, a, b)))) * 5
        for k, row in enumerate(np.linspace(a, b, ticks + 1)):
            pos, quat = s.fk(row)
            if reached(pos, quat, mid):
                return float(np.linalg.norm(pos - s.goal[:3])), offset + k
        offset += ticks
    raise Failure("via_missed")


def search_nodes(s, goal, alpha, seed, diag):
    t0 = time.perf_counter()
    if np.any(goal < s.limits[0]) or np.any(goal > s.limits[1]):
        raise Failure("goal_limit")
    check_pose(s, goal, "goal")
    if s.collision(start):
        raise Failure("start_collision")
    robot = attach(s)
    mid = waypoint(s, robot, goal, alpha, np.random.default_rng(seed), diag)
    diag["setup_seconds"] = time.perf_counter() - t0
    paths = []
    for j, (a, b) in enumerate(((start, mid), (mid, goal))):
        result = robot.search(a, b, seed + j, j == 0, 128)
        path = np.array(result.pop("path"))
        diag["leg" + str(j)] = result
        if not len(path):
            raise Failure(("approach", "grasp")[j] + "_search")
        # Convert only internal float nodes. Keep exact double query endpoints.
        if not np.allclose(path[[0, -1]], [a, b], rtol=0, atol=1e-5):
            raise AssertionError("VAMP endpoints changed")
        paths.extend(path[1:-1])
        paths.append(b)
        if j == 0:
            diag["via_index"] = len(paths)
            pose, _ = via(s.pre, s.goal, alpha)
            robot.anchor, idx = first_radius(s, [start, *paths], pose)
            diag.update(anchor_mm=robot.anchor * 1000, first_index_150=idx)
    nodes = np.vstack([start, *paths])
    diag["geometric_seconds"] = time.perf_counter() - t0
    return nodes
