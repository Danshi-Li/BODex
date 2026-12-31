"""Continue an existing G3 success without sampling a world or planning an approach."""

import pickle
import zlib
from io import BytesIO
from itertools import islice
from pathlib import Path
from time import perf_counter

import mujoco as mj
import numpy as np

from cpu_g3 import Failure
from . import drop, post_lift, worker


def sources(path, limit=None, stop=None):
    """Use only stored trajectories. Directory scans start from the success side."""
    if path.is_dir():
        path = path.absolute()
        base = next((p for p in (path, *path.parents) if p.name in {"traj_data", "succ_traj"}), None)
        if base is None:
            root = path / "succ_traj"
        else:
            root = base.with_name("succ_traj") / path.relative_to(base)
        if not root.is_dir():
            raise ValueError("Expected a saved run, traj_data or succ_traj directory")
        paths = root.rglob("*_grasp.npy")
    elif path.suffix == ".npy":
        paths = [path]
    else:
        paths = (Path(s.strip()) for s in path.read_text().splitlines() if s.strip())
    for source in islice(paths, limit):
        if stop is not None and stop.exists():
            return
        yield source.absolute()


def pair(source):
    """Map either half of a trajectory, or its exact source grasp, to a saved pair."""
    root = next((p for p in source.parents if p.name in {"traj_data", "succ_traj", "succ_grasp"}), None)
    if root is None:
        raise Failure("expected_saved_trajectory")
    rel = source.relative_to(root)
    path = root.parent / "traj_data" / rel
    success = root.parent / "succ_traj" / rel
    if path.is_file() and success.is_file():
        return path, success
    if root.name == "succ_grasp" and path.name.endswith("_grasp.npy"):
        # Stream output appends a sample stamp. Never substitute a different
        # grasp of the same target, even when it has a successful trajectory.
        stem = path.name.removesuffix("_grasp.npy")
        for candidate in sorted(path.parent.glob(stem + "_s*_grasp.npy")):
            rollout = success.with_name(candidate.name)
            if rollout.is_file():
                return candidate, rollout
    raise Failure("missing_saved_pair")


def load_pair(path, success):
    data = np.load(path, allow_pickle=True).item()
    ref = np.load(success, allow_pickle=True).item()
    if not isinstance(data, dict) or not isinstance(ref, dict):
        raise Failure("invalid_saved_pair")
    fields = ("scene_path", "g3_table_asset", "g3_table_pose", "g3_table_scale",
              "g3_base_pose", "g3_posture", "g3_obj_pose", "g3_clutter_keys",
              "g3_clutter_poses", "g3_tabletop_z")
    if any(k not in data or k not in ref for k in fields) or "target_index" not in data:
        raise Failure("incomplete_saved_scene")
    if any(not np.array_equal(data[k], ref[k]) for k in fields):
        raise Failure("saved_scene_mismatch")
    for k in ("target_index", "target_oid", "target_asset_id"):
        if k in ref and (k not in data or np.asarray(ref[k]).item() != np.asarray(data[k]).item()):
            raise Failure("saved_target_mismatch")
    if (data.get("approach_target") != "grasp" or data.get("alpha") is None
            or list(data.get("joint_names", [])) != list(worker.names)):
        raise Failure("expected_s_grasp_for_side")
    if "post_lift" in data or "post_lift" in ref:
        raise Failure("already_extended")
    robot = np.asarray(data["robot_pose"])
    ctrl = np.asarray(ref["traj_ctrl_qpos"])
    state = np.asarray(ref["traj_state_qpos"])
    n = len(robot) - 1
    if (n < 1 or robot.shape != (n + 1, 29) or ctrl.shape != (len(state), 29)
            or state.ndim != 2 or len(state) <= n or not np.isfinite(ctrl).all()
            or not np.isfinite(state).all() or not np.isfinite(robot).all()
            or not np.allclose(robot[1:], ctrl[:n], atol=1e-7, rtol=0)):
        raise Failure("saved_approach_mismatch")
    # succ_traj starts after the first interval. The initial command is only
    # present in traj_data, along with the squeeze and lift specifications.
    data["robot_pose"] = np.vstack((robot[:1], ctrl[:n]))
    return data, ref


def verify_replay(ref, replay, frames):
    """Check the unchanged prefix, including all free objects, before branching."""
    for k in ("traj_ctrl_qpos", "traj_state_qpos"):
        expected, actual = ref[k][:frames], replay[k][:frames]
        if (len(expected) != frames or expected.shape != actual.shape
                or not np.allclose(expected, actual, rtol=0, atol=1e-7)):
            raise Failure("saved_replay_mismatch")


def process(source, output, base_seed, settings):
    start = perf_counter()
    row = dict(source=str(source), attempts=[])
    try:
        path, success = pair(source)
        # Either half of the same pair must produce the same continuation.
        seed = zlib.crc32(str(path).encode(), base_seed)
        row.update(saved_input=str(path), saved_rollout=str(success), seed=seed)
        data, ref = load_pair(path, success)
    except Failure as exc:
        row["failure"] = str(exc)
        return row
    except (OSError, KeyError, TypeError, ValueError, EOFError, pickle.UnpicklingError) as exc:
        row["failure"] = "missing_saved_pair" if isinstance(exc, FileNotFoundError) else "invalid_saved_pair"
        row["detail"] = str(exc)
        return row

    motion = post_lift.for_source(settings, seed)
    method = "saved_squeeze" if motion is None else "saved_" + motion["mode"]
    attempt = dict(method=method, number=1)
    row["attempts"].append(attempt)
    try:
        if motion is None:
            capture = drop.GraspCapture(data)
            meta, states, saved = capture.simulate()
        else:
            meta, states, saved = worker.simulate(data, motion, reference=ref)
        attempt.update(meta)
        if not meta["lift"]:
            raise Failure("saved_lift_failed")
        if "failure" in meta:
            return row
        if motion is None:
            verify_replay(ref, np.load(BytesIO(saved), allow_pickle=True).item(), capture.split // 10)
            dest = output / "regrasp" / "rollouts" / worker.relative_name(source).with_suffix(".npz")
            report = drop.generate(path, dest, None, capture=capture)
            row["regrasp"] = report
            if "failure" in report:
                raise Failure(report["failure"])
        else:
            # The existing approach has already passed upstream validation.
            # Only the new motion needs a collision check at every substep.
            scene = drop.query_scene(data)
            post = meta["post_lift"]
            check = worker.check_suffix(scene, states, post["start_step"], post)
            if check:
                attempt.update(check)
                return row
            data["post_lift"] = post
            row["file"] = worker.publish(source, output, data, saved)
        row["selected"] = method
    except Failure as exc:
        attempt["failure"] = str(exc)
    except (RuntimeError, mj.FatalError) as exc:
        if "mj_stackAlloc" not in str(exc):
            raise
        attempt["failure"] = "sim_mj_stack"
    finally:
        attempt["seconds"] = perf_counter() - start
    return row
