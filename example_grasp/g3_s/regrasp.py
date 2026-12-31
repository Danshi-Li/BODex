"""Plan the local recovery and resume Dexonomy from the settled physics state."""

import copy
from time import perf_counter
from unittest.mock import patch

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from cpu_g3 import Failure
from g3_side import HAND_NAME
from .objects import active_pose
from . import trajopt, worker
from .height import PHASES


def retarget(rec, obj):
    """Preserve all three object-relative poses, including full squeeze."""
    def rotation(pose):
        return Rotation.from_quat(np.roll(pose[3:7], -1))

    old = rec["g3_obj_pose"].reshape(7)
    delta = rotation(obj) * rotation(old).inv()
    out = dict(rec, hand_name=HAND_NAME, g3_obj_pose=obj[None].copy())
    for name in PHASES:
        pose = rec[name][0].copy()
        pose[:3] = obj[:3] + delta.apply(pose[:3] - old[:3])
        pose[3:7] = np.roll((delta * rotation(pose)).as_quat(), 1)
        out[name] = pose[None]
    return out


def resume(data, live):
    # The verifier builds a fresh model. Keep its normal squeeze, lift and
    # success test, replacing only its initial reset with the settled state.
    flag = mj.mjtState.mjSTATE_INTEGRATION
    state = np.empty(mj.mj_stateSize(live._model, flag))
    mj.mj_getState(live._model, live._data, state, flag)
    original = worker.MuJoCo_EvalEnv.eval_move
    commands = []

    def evaluate(env, *args, **kwargs):
        def restore(q, *unused, **options):
            m, d = env._model, env._data
            if mj.mj_stateSize(m, flag) != len(state):
                raise Failure("resume_model")
            mj.mj_setState(m, d, state, flag)
            mj.mj_forward(m, d)
            np.testing.assert_array_equal(d.qpos, live._data.qpos)
            np.testing.assert_array_equal(d.qvel, live._data.qvel)
            np.testing.assert_allclose(d.ctrl, q, atol=1e-6, rtol=0)

        with patch.object(env, "reset_qpos", restore):
            return original(env, *args, **kwargs)

    def record(env):
        commands.append(env._data.ctrl.copy())

    with patch.object(worker.MuJoCo_EvalEnv, "eval_move", evaluate):
        meta, states, _ = worker.simulate(data, before_step=record, begin=lambda _: commands.clear())
    if not meta["lift"]:
        raise Failure("lift_failed")
    if len(states) != len(commands) + 1:
        raise Failure("incomplete_sim")
    return states, np.stack(commands), meta.get("approach_frames", len(data["robot_pose"]))


def continue_lift(rec, live, trial, scene):
    d = live._data
    rec = retarget(rec, active_pose(live, d.qpos))
    if "g3_clutter_keys" in rec:
        # The evaluator rebuilds all objects before restoring the exact integration state.
        keys = str(np.asarray(rec["g3_clutter_keys"]).item()).split("|")
        poses = np.asarray(rec["g3_clutter_poses"]).reshape(-1, 7).copy()
        for i, key in enumerate(keys):
            if key != "container":
                addr = live._model.joint(f"{key}_freejoint").qposadr[0]
                poses[i] = d.qpos[addr:addr + 7]
        rec["g3_clutter_poses"] = poses
    # Same meshes, base, joints and tabletop. The free object's landed pose
    # belongs to MjData. Give each retry independent kinematics and goals.
    s = copy.copy(scene)
    s.d = mj.MjData(s.m)
    s.d.qpos[:] = d.qpos
    s.pre, s.goal = rec["pregrasp_qpos"][0], rec["grasp_qpos"][0]
    s.start = d.ctrl.copy()
    s.recovery = dict(physical="slip")
    rec["g3_start_qpos"] = s.start[None].copy()
    if not s.start_clear(s.start):
        raise Failure("start_clearance")
    rec, goal, _, _ = worker.resolve(rec, s)
    initial = d.qpos.copy()
    initial[s.addr] = s.start
    s.d.qpos[:] = initial
    t = perf_counter()
    try:
        raw = trajopt.solve_sco(trajopt.Motion(s, goal, None), {})
    finally:
        trial["trajopt_s"] = perf_counter() - t

    slot = object()
    worker.scenes[slot] = rec, s, goal, initial
    try:
        attempt = dict(method="trajopt", number=1, alpha=None)
        t = perf_counter()
        try:
            data = worker.command(slot, attempt, raw)
        finally:
            trial["command_s"] = perf_counter() - t
        t = perf_counter()
        try:
            states, controls, frames = resume(data, live)
        finally:
            trial["lift_sim_s"] = perf_counter() - t
        t = perf_counter()
        check = worker.validate(slot, None, frames, states)
        trial["validate_s"] = perf_counter() - t
        if not check.get("sim_ok"):
            raise Failure(check["failure"])
        trial["lift_mm"] = float(1000 * (states[-1, s.obj_adr + 2] - states[0, s.obj_adr + 2]))
        return states, controls
    finally:
        worker.release(slot)
