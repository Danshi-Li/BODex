"""CPU scene ownership, command checks and the independent MuJoCo verifier."""

import os
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

import mujoco as mj
import numpy as np
import torch
from cpu_g3 import Failure
from dexonomy.sim import MuJoCo_EvalEnv
from g3_cache import install
from g3_joint import check_joint_path
from plan_mogen_cpu import config, configure_tables, evaluate, prepare, relative_name, trajectory_record
from plan_mogen_mixed import check_lengths
from traj_detour import is_arm_detour

from .batch_margin import audit
from .clearance import table_hit
from .gap_check import measure
from .grid import via
from .height import resolve
from .robot import names, start, urdf

scenes = {}


def initialize(cache, policy, devices=None):
    global limits, hand, gpu
    os.environ["CUDA_VISIBLE_DEVICES"] = devices.get() if devices is not None else ""
    configure_tables()
    torch.set_num_threads(1)
    if devices is None:
        install(cache)
        limits = policy
        hand = config().hand.arm_hand
    else:
        from .gpu import Planner
        gpu = Planner(policy)


def batch(batch_id, items):
    t = time.perf_counter()
    raw = gpu.run(items)
    meta = dict(gpu_device=os.environ["CUDA_VISIBLE_DEVICES"], gpu_pid=os.getpid(), batch_id=batch_id,
                batch_fill=len(items), batch_seconds=time.perf_counter() - t)
    return [(meta, path) for path in raw]


def setup(source, seed, draws):
    t = time.perf_counter()
    try:
        rec, s, draw, _ = prepare(source, None, seed, start, hand, names, urdf,
                                  draws, "grasp", solve_ik=False)
        # This model is used for kinematics and contact queries only. Avoid
        # assembling a quadratic dual constraint matrix on mesh-heavy tables.
        # The independent lift simulation keeps its original solver settings.
        s.m.opt.solver = mj.mjtSolver.mjSOL_NEWTON
        s.m.opt.noslip_iterations = 0
        initial = s.d.qpos.copy()
        rec, goal, shift, _ = resolve(rec, s)
        scenes[source] = rec, s, goal, initial
        result = dict(draw=draw, shift_mm=shift / 1000)
    except Failure as exc:
        result = dict(failure=str(exc))
        if getattr(exc, "detail", None):
            result["detail"] = exc.detail
    except (RuntimeError, mj.FatalError) as exc:
        if "mj_stackAlloc" not in str(exc):
            raise
        result = dict(failure="mj_stack")
    return dict(result, prep_seconds=time.perf_counter() - t)


def release(source):
    scenes.pop(source, None)


def record(source):
    return scenes[source][0]


def solve(source, method, alpha, seed):
    from .trajopt import Motion, solve_sco

    _, s, goal, initial = scenes[source]
    s.d.qpos[:] = initial
    stats = {}
    nodes = None
    if method == "vamp_trajopt":
        from .vamp_seed import search_nodes
        nodes = search_nodes(s, goal, alpha, seed, stats)
    elif method != "trajopt":
        raise ValueError(f"Unknown CPU method {method}")
    motion = Motion(s, goal, alpha, vertices=nodes, via_index=stats.get("via_index"))
    return solve_sco(motion, stats)


def margin(s, seq, mid, hz, initial, stage):
    report, samples = measure(s, seq, mid, hz, initial)
    if not audit(samples, True)[0] or report["contact_prior12"]:
        raise Failure(stage + "_margin")
    return report


def command(source, attempt, raw):
    rec, s, _, initial = scenes[source]
    s.d.qpos[:] = initial
    method, alpha = attempt["method"], attempt["alpha"]
    if isinstance(raw, str):
        raise Failure(raw)
    if not np.allclose(raw[0], start, atol=1e-4):
        raise Failure("start_error")
    if is_arm_detour(raw, **limits.detour)[0]:
        raise Failure("detour")
    q = s.retime(raw.astype(float)) if method == "curobo" else raw
    if np.max(np.abs(np.diff(q, axis=0))) * 30 > 2.00001:
        raise Failure("joint_speed")
    check_lengths(s, q, limits, attempt)
    if np.linalg.norm(s.fk(q[-1])[0] - s.goal[:3]) >= 0.002:
        raise Failure("palm_goal")
    check_joint_path(s, q, attempt)
    mid, _ = via(s.pre, s.goal, alpha)
    fine = np.linspace(q[:-1], q[1:], 5, endpoint=False, axis=1).reshape(-1, 29)
    margin(s, np.vstack([fine, q[-1]]), mid, 150, initial, "cmd")
    data = trajectory_record(rec, raw, q, None, names, method, "grasp")
    data.pop("finger_close_steps")
    data.pop("pregrasp_index")
    data.update(attempt=attempt["number"], path_lengths=attempt["lengths"],
                finger_close_profile="joint", alpha=alpha, table_clearance_mm=1.0)
    return data


def candidate(source, attempt, seed, raw=None):
    t = time.perf_counter()
    attempt["planner_pid"] = os.getpid()
    try:
        if attempt["method"] != "curobo":
            raw = solve(source, attempt["method"], attempt["alpha"], seed)
        t1 = time.perf_counter()
        data = command(source, attempt, raw)
        attempt["post_seconds"] = time.perf_counter() - t1
        return attempt, data
    except Failure as exc:
        attempt["failure"] = str(exc)
    except (RuntimeError, mj.FatalError) as exc:
        if "mj_stackAlloc" not in str(exc):
            raise
        attempt["failure"] = "mj_stack"
    finally:
        attempt["cpu_seconds"] = time.perf_counter() - t
    return attempt, None


def simulate(data):
    """Run the stock lift test in isolation. Never publish a provisional lift."""
    t = time.perf_counter()
    states = []
    step = MuJoCo_EvalEnv.step_sim

    def trace(env, substep):
        if not states:
            states.append(env._data.qpos.copy())
        for _ in range(substep):
            step(env, 1)
            states.append(env._data.qpos.copy())

    with tempfile.TemporaryDirectory(prefix="g3-eval-") as work:
        root = Path(work)
        path = root / "traj_data" / "candidate.npy"
        path.parent.mkdir()
        np.save(path, data)
        with patch.object(MuJoCo_EvalEnv, "step_sim", trace):
            lifted = evaluate(path, root)
        saved = (root / "succ_traj" / path.name).read_bytes() if lifted else None
    meta = dict(lift=lifted, eval_pid=os.getpid(), eval_start=t, eval_seconds=time.perf_counter() - t)
    return meta, np.asarray(states) if lifted else None, saved


def validate(source, alpha, frames, states):
    _, s, _, _ = scenes[source]
    mid, _ = via(s.pre, s.goal, alpha)
    n = (frames - 1) * 10 + 1
    if len(states) < n or not np.isfinite(states).all():
        return dict(failure="incomplete_sim")
    try:
        report = margin(s, states[:n], mid, 300, states[0], "sim")
    except Failure as exc:
        return dict(failure=str(exc))
    if report["obj_xy_mm"] > 1:
        return dict(failure="push", obj_xy_mm=report["obj_xy_mm"])
    for y in states:
        s.d.qpos[:] = y
        mj.mj_fwdPosition(s.m, s.d)
        if table_hit(s, s.d)["status"] != "clear":
            return dict(failure="table")
    return dict(obj_xy_mm=report["obj_xy_mm"], table_clear=True, sim_ok=True)


def publish(source, output, data, saved):
    rel = relative_name(source)
    path = output / "traj_data" / rel
    dest = output / "succ_traj" / rel
    for folder in (path.parent, dest.parent):
        folder.mkdir(parents=True, exist_ok=True)
    # the evaluator scans traj_data while the planner writes: rename the finished file into place
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    with open(tmp, "wb") as f:
        np.save(f, data)
    os.replace(tmp, path)
    dest.write_bytes(saved)
    return str(path)
