"""CPU scene ownership, command checks and the independent MuJoCo verifier."""

import copy
import os
import tempfile
import time
from contextlib import ExitStack
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import mujoco as mj
import numpy as np
import torch
from cpu_g3 import Failure
from dexonomy.sim import MuJoCo_EvalEnv
from g3_cache import install
from g3_joint import check_joint_path
from g3_side import SIDE
from plan_mogen_cpu import config, configure_tables, evaluate, prepare, relative_name, trajectory_record
from plan_mogen_mixed import check_lengths
from traj_detour import is_arm_detour

from .batch_margin import audit
from . import post_lift
from .gap_check import approach_key, environment_hit, measure
from .grid import endpoint_gap, via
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
    report, samples = measure(s, seq, s.goal[:7] if mid is None else mid, hz, initial,
                              check_environment_contacts=stage == "sim")
    if mid is None:
        gap, _ = endpoint_gap(samples[:, 2] * .001)
        valid = np.all(1000 * gap <= samples[:, 3])
    else:
        valid, _ = audit(samples, True)
    if not valid or report["contact_prior12"]:
        raise Failure(stage + "_margin")
    return report


def command(source, attempt, raw):
    rec, s, _, initial = scenes[source]
    s.d.qpos[:] = initial
    method, alpha = attempt["method"], attempt["alpha"]
    if isinstance(raw, str):
        raise Failure(raw)
    if not np.allclose(raw[0], getattr(s, "start", start), atol=1e-4):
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
    mid = None if alpha is None else via(s.pre, s.goal, alpha)[0]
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


def simulate(data, motion=None, *, reference=None, before_step=None, after_step=None, begin=None):
    """Run the stock lift test in isolation. Never publish a provisional lift."""
    t = time.perf_counter()
    states = []
    step = MuJoCo_EvalEnv.step_sim
    live = None
    meta = dict(eval_pid=os.getpid(), eval_start=t)
    checkpoint = None

    def capture_hold(env, *args, retarget_from_hold, **kwargs):
        nonlocal checkpoint
        # Dexonomy can replay or stretch the approach during closed-loop
        # evaluation. A new pass must never inherit a previous pass's tape.
        states.clear()
        checkpoint = None
        if len(args) > 1:
            frames = 1 + sum(kind == "joint_angle" for kind in args[1])
            meta["approach_frames"] = frames
            if begin is not None:
                begin((frames - 1) * env._cfg.ctrl_step * env._cfg.ctrl_substep)
        if not motion:
            return eval_move(env, *args, retarget_from_hold=retarget_from_hold, **kwargs)

        # Dexonomy asks for the lift target immediately after the squeeze.
        # Preserve all simulator state here, including velocities and contacts.
        def target(held):
            nonlocal checkpoint
            goal = retarget_from_hold(held)
            checkpoint = (copy.copy(env._data), len(states), float(goal[2] - held[2]))
            return goal

        return eval_move(env, *args, retarget_from_hold=target, **kwargs)

    def trace(env, substep):
        nonlocal live
        live = env
        if not states:
            states.append(env._data.qpos.copy())
        for _ in range(substep):
            if before_step is not None:
                before_step(env)
            step(env, 1)
            if after_step is not None:
                after_step(env)
            states.append(env._data.qpos.copy())

    with tempfile.TemporaryDirectory(prefix="g3-eval-") as work:
        root = Path(work)
        path = root / "traj_data" / "candidate.npy"
        path.parent.mkdir()
        np.save(path, data)
        success = root / "succ_traj" / path.name
        with ExitStack() as stack:
            stack.enter_context(patch.object(MuJoCo_EvalEnv, "step_sim", trace))
            if motion or begin is not None:
                eval_move = MuJoCo_EvalEnv.eval_move
                stack.enter_context(patch.object(MuJoCo_EvalEnv, "eval_move", capture_hold))
            lifted = evaluate(path, root)
            # The optional slip branch reuses exactly the stock lift command
            # tape. Transport starts anew from the squeeze checkpoint.
            keep_failed = after_step is not None
            before_step = after_step = None
            if lifted and motion:
                rollout = np.load(success, allow_pickle=True).item()
                for key in ("target_index", "target_oid", "target_asset_id"):
                    if key in data:
                        rollout[key] = data[key]
                # Keep the independent lift verdict, but publish only the
                # continuous branch starting at the same physical grasp.
                if checkpoint is None:
                    raise RuntimeError("Missing Dexonomy squeeze checkpoint")
                live._data, count, lift = checkpoint
                interval = live._cfg.ctrl_step * live._cfg.ctrl_substep
                frames, remainder = divmod(count - 1, interval)
                if remainder or frames < 1 or lift <= 0.:
                    raise RuntimeError("Expected a frame-aligned upward lift")
                if reference is not None:
                    from .saved import verify_replay
                    verify_replay(reference, rollout, frames)
                    rollout = {**reference, **{k: data[k] for k in ("target_index", "target_oid", "target_asset_id") if k in data}}
                del states[count:]
                for key in ("traj_state_qpos", "traj_ctrl_qpos"):
                    rollout[key] = rollout[key][:frames]
                report = meta["post_lift"] = dict(start_step=len(states))
                try:
                    post_lift.extend(live, rollout, motion, report, lift=lift)
                except Failure as exc:
                    meta["failure"] = report["failure"] = str(exc)
                else:
                    np.save(success, rollout)
        saved = success.read_bytes() if lifted and "failure" not in meta else None
    meta.update(lift=lifted, eval_seconds=time.perf_counter() - t)
    return meta, np.asarray(states) if lifted or keep_failed else None, saved


def _finger_ids(s):
    """Map each Sharpa finger segment and pad to its digit, excluding the palm."""
    fingers = {}
    for body in s.hand:
        name = s.m.body(body).name
        for digit in ("thumb", "index", "middle", "ring", "pinky"):
            if name.startswith(f"hand-{SIDE}_{digit}_"):
                fingers[body] = digit
                break
    return fingers


def validate(source, alpha, frames, states, post=None, cache_prefix=False):
    _, s, _, _ = scenes[source]
    mid = None if alpha is None else via(s.pre, s.goal, alpha)[0]
    n = (frames - 1) * 10 + 1
    if len(states) < n or not np.isfinite(states).all():
        return dict(failure="incomplete_sim")
    try:
        report = margin(s, states[:n], mid, 300, states[0], "sim")
    except Failure as exc:
        return dict(failure=str(exc))
    if report["obj_xy_mm"] > 1:
        return dict(failure="push", obj_xy_mm=report["obj_xy_mm"])
    failure = check_suffix(s, states, n, post)
    if failure:
        return failure
    verdict = dict(obj_xy_mm=report["obj_xy_mm"], table_clear=True, sim_ok=True)
    if cache_prefix and mid is not None:
        verdict["approach_key"] = approach_key(s, states[:n], mid)
    return verdict


def check_suffix(s, states, n, post):
    """Check the simulated suffix after an accepted prefix."""
    if len(states) <= n or not np.isfinite(states[n:]).all():
        return dict(failure="incomplete_sim")
    # During the first millimetres of the lift the object is still
    # supported by the table. Once raised, never allow contact again.
    z = s.obj_adr + 2
    leaving_table = post is not None
    fingers = _finger_ids(s) if post is not None else {}

    def collision(reason, step, contact=None):
        result = dict(failure=reason)
        if reason.startswith("post_lift_"):
            result["collision_s"] = (step - post["start_step"] + 1) / 300
            if contact is not None:
                result["collision_pair"] = [
                    s.m.geom(g).name or s.m.body(s.m.geom_bodyid[g]).name for g in contact.geom
                ]
        return result

    # The approach was checked during margin measurement, including its last sample.
    for i, y in enumerate(states[n:], n):
        s.d.qpos[:] = y
        mj.mj_fwdPosition(s.m, s.d)
        carrying = post is not None and i >= post["start_step"]
        hit = environment_hit(s)
        if not carrying:
            if hit:
                return dict(failure=hit)
            continue
        if hit == "table":
            return collision("post_lift_table", i)
        if leaving_table and y[z] > states[post["start_step"] - 1, z] + .005:
            leaving_table = False
        # Preserve the first offending contact, including the exact pair.
        held = False
        for contact in s.d.contact:
            a, b = s.m.geom_bodyid[contact.geom]
            if b in s.obj:
                a, b = b, a
            if any(g in s.obstacle_geoms for g in contact.geom):
                # Resting neighbours often contact one another and the table.
                if a in s.robot or b in s.robot or (a in s.obj and not leaving_table):
                    return collision("post_lift_obstacle", i, contact)
                continue
            if a in s.obj:
                if leaving_table and any(g in s.table_geoms for g in contact.geom):
                    continue
                if b not in s.hand:
                    return collision("post_lift_object_collision", i, contact)
                held |= contact.dist <= 0
            if a in s.robot and b in s.robot and {a, b} != s.mount:
                between_fingers = a in fingers and b in fingers and fingers[a] != fingers[b]
                # Allow 0.1 mm between distinct fingers, 0.01 mm elsewhere.
                if contact.dist < (-1e-4 if between_fingers else -1e-5):
                    return collision("post_lift_self", i, contact)
        if i == len(states) - 1 and not held:
            return dict(failure="post_lift_lost_contact")
    return None


def publish(source, output, data, saved):
    rel = relative_name(source)
    path = output / "traj_data" / rel
    dest = output / "succ_traj" / rel
    for folder in (path.parent, dest.parent):
        folder.mkdir(parents=True, exist_ok=True)
    if "post_lift" in data:
        rollout = np.load(BytesIO(saved), allow_pickle=True).item()
        data["post_lift_qpos"] = rollout["traj_ctrl_qpos"][data["post_lift"]["start_frame"]:]
    # the evaluator scans traj_data while the planner writes: rename the finished file into place
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    with open(tmp, "wb") as f:
        np.save(f, data)
    os.replace(tmp, path)
    dest.write_bytes(saved)
    return str(path)
