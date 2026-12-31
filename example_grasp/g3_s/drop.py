"""Recover from a simulated slip or a failed lift in the original evaluator."""

import copy
import os
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import mujoco as mj
import numpy as np

from cpu_g3 import Failure, Scene
from g3_side import HAND_NAME
from .objects import active_joint, contact_groups
from . import worker
from .clearance import CLEARANCE
from .gap_check import approach_key, check_environment
from .grid import via

HZ = 300
MIN_MM, TARGET_MM, MAX_MM = 20, 40, 60
FREE_STEPS = 8


def search(attempts, probe, recover):
    """Only height guides bisection. Recovery feasibility need not be monotone."""
    lo, hi = 0, 1000
    for _ in range(8):
        mid = (lo + hi) // 2
        trial = dict(ratio=mid / 1000)
        attempts.append(trial)
        t = perf_counter()
        status, peak = probe(trial)
        trial.update(search_s=perf_counter() - t, status=status, peak_mm=peak)
        if status == "slip":
            t = perf_counter()
            try:
                result = recover(trial)
            except Failure as exc:
                trial["failure"] = str(exc)
            else:
                trial["accepted"] = True
                return result
            finally:
                trial["recovery_s"] = perf_counter() - t
        if status == "held" or peak >= TARGET_MM:
            hi = mid
        else:
            lo = mid
    raise Failure("no_valid_regrasp")


def filter_support_contacts(s):
    """In a kinematic query only, skip the target resting on the table.

    These checks consume robot and obstacle contacts. The physical simulator
    and independent lift verifier have separate, unmodified models. Give the
    tabletop its own bit and reproduce its previous partners except the target.
    Fall back to all pairs for nonstandard table masks.
    """
    m = s.m
    bit = 1 << 29
    table = s.table_geoms
    types, affinities = m.geom_contype, m.geom_conaffinity
    if np.any((types | affinities) & bit):
        return
    if np.any(types[table] != types[table[0]]) or np.any(affinities[table] != affinities[table[0]]):
        return
    partner = ((types & affinities[table[0]]) | (affinities & types[table[0]])) != 0
    partner[np.isin(m.geom_bodyid, list(s.obj))] = False
    types[table] = bit
    affinities[table] = 0
    affinities[partner] |= bit
    # Body masks are conservative broad-phase summaries.
    m.body_contype[m.geom_bodyid[table]] |= bit
    m.body_conaffinity[m.geom_bodyid[partner]] |= bit


def query_scene(rec):
    """Collision model with the exact stored placement and hand posture."""
    s = Scene(dict(rec, hand_name=HAND_NAME), worker.hand, worker.names)
    s.m.opt.solver = mj.mjtSolver.mjSOL_NEWTON
    s.m.opt.noslip_iterations = 0
    s.set_table_clearance(CLEARANCE)
    return s


def prefix_scene(rec, prefix, validated_key):
    """A landed recovery can omit support contacts in its kinematic checks."""
    s = query_scene(rec)
    mid, _ = via(s.pre, s.goal, rec["alpha"])
    match = bool(validated_key and approach_key(s, prefix, mid) == validated_key)
    filter_support_contacts(s)
    return s, match


def verify_prefix(s, rec, prefix, matched):
    """Legacy runs have no key. Only a publishable branch needs this check."""
    if matched:
        return
    mid, _ = via(s.pre, s.goal, rec["alpha"])
    report, samples = worker.measure(s, prefix, mid, HZ, prefix[0], check_environment_contacts=True)
    if (not worker.audit(samples, True)[0] or report["contact_prior12"]
            or report["obj_xy_mm"] > 1):
        raise Failure("initial_gap")


class GraspCapture:
    """Process-local snapshot and target tape from the independent lift test."""

    def __init__(self, rec):
        self.rec = rec
        self.split = (len(rec["robot_pose"]) - 1) * 10
        self.forces = {}
        self.commands = []
        self.setup_s = None
        self.prefix = None

    def begin(self, split):
        self.split = split
        self.commands.clear()
        self.forces.clear()

    def simulate(self, motion=None):
        apply_force = worker.MuJoCo_EvalEnv.set_active_obj_ext_fdir

        def force(env, direction):
            self.forces[len(self.commands)] = np.array(direction)
            return apply_force(env, direction)

        def record(env):
            if not self.commands:
                self.setup_s = perf_counter() - t
            if len(self.commands) == self.split:
                self.env = env
                # Include warm starts, contacts, applied forces and velocities.
                self.checkpoint = copy.copy(env._data)
            self.commands.append(env._data.ctrl.copy())

        t = perf_counter()
        with patch.object(worker.MuJoCo_EvalEnv, "set_active_obj_ext_fdir", force):
            meta, states, saved = worker.simulate(self.rec, motion, before_step=record, begin=self.begin)
        if meta["lift"] and "failure" not in meta:
            self.prefix = states[:self.split + 1]
        return meta, states, saved


class Recovery:
    """Common simulation, braking, clearance checks and continuous handoff."""

    # Single-target G3 layout. Clutter may place the active joint anywhere.
    qadr = vadr = 29

    def bind_target(self, env):
        if env._model.nq != 36:
            j = active_joint(env)
            self.qadr = int(env._model.jnt_qposadr[j])
            self.vadr = int(env._model.jnt_dofadr[j])
        self.cat = contact_groups(env)

    def step(self):
        self.env.step_sim(1)
        d = self.env._data
        self.states.append(d.qpos.copy())
        self.controls.append(d.ctrl.copy())
        pair = self.cat[d.contact.geom]
        codes = pair.min(axis=1) * 10 + pair.max(axis=1)
        if 1 in codes or 13 in codes or d.warning.number.any() or not np.isfinite(d.qpos).all():
            raise Failure("table_or_sim_warning")
        return 12 in codes, 2 in codes or 23 in codes  # grip, support

    def brake(self, trial):
        # Called directly at detection, before another original lift step.
        d, m = self.env._data, self.env._model
        start = d.ctrl.copy()
        v = (start[:7] - self.controls[-11][:7]) * 30
        fingers = d.qpos[7:29].copy()
        fingers += .10 * (self.rec["pregrasp_qpos"][0, 7:] - fingers)
        fingers = np.clip(fingers, m.jnt_range[7:29, 0] + .0002, m.jnt_range[7:29, 1] - .0002)
        finger_time = max(.17, 1.5 * np.max(abs(fingers - start[7:])) / 1.95)
        low, high = m.jnt_range[:7].T
        room = np.where(v > 0, high - .002 - start[:7], start[:7] - low - .002)
        bound = 2 * room / np.maximum(abs(v), 1e-7)
        # If one joint must stop early, give the other joints more time to
        # clear the object. Never set a different duration by scene ID.
        duration = .36 if min(bound) < .17 else .17
        stop = np.clip(bound, .03, duration)
        quiet = 0
        for j in range(1, 361):
            t = np.minimum(1., j / (stop * HZ))
            arm = start[:7] + v * stop * (t - t**3 + .5 * t**4)
            u = min(1., j / (finger_time * HZ))
            hand = start[7:] + (u * u * (3 - 2 * u)) * (fingers - start[7:])
            self.env.set_ctrl(np.r_[arm, hand], "joint_angle")
            self.env.set_active_obj_ext_fdir(np.array([0., 0., -1.]))
            grip, ground = self.step()
            if grip:
                raise Failure("recontact")
            if ground:
                trial.setdefault("landing", len(self.states) - 1)
            settled = (ground and np.linalg.norm(d.qvel[self.vadr:self.vadr + 3]) < .015
                       and np.linalg.norm(d.qvel[self.vadr + 3:self.vadr + 6]) < .18)
            quiet = quiet + 1 if settled else 0
            if quiet >= 9 and j >= max(72, duration * HZ, finger_time * HZ):
                break
        else:
            raise Failure("rest")
        trial["switch"] = len(self.states) - 1
        for i in (trial["landing"], trial["switch"]):
            if np.linalg.norm(self.states[i][self.qadr:self.qadr + 2] - self.origin[:2]) >= .05:
                raise Failure("large_drift")

    def join(self, states, controls):
        np.testing.assert_array_equal(states[0], self.states[-1])
        return dict(states=np.concatenate((self.states, states[1:])),
                    controls=np.concatenate((self.controls, controls)))

    def check_suffix(self, start=None):
        s = self.scene
        # Physical contacts alone don't prove the 1 mm clearance. Recheck
        # every changed pose, including the brake, but never the common prefix.
        for q in self.states[self.split if start is None else start:]:
            s.d.qpos[:] = q
            mj.mj_fwdPosition(s.m, s.d)
            check_environment(s)
        if not s.start_clear(self.states[-1][:29]):
            raise Failure("measured_clearance")


class Drop(Recovery):
    """One input owns the checkpoint, command tape and common prefix.

    All indices denote the state *after* applying the corresponding control.
    Only the suffix beginning at 'split' can change across attempts.
    """

    def __init__(self, rec, report, validated_key=None, *, capture=None):
        if rec.get("approach_target") != "grasp" or rec.get("alpha") is None:
            raise Failure("expected_s_grasp")
        report["shared_grasp"] = capture is not None
        if capture is None:
            capture = GraspCapture(rec)
            t = perf_counter()
            capture.simulate()
            report.update(nominal_s=perf_counter() - t, nominal_setup_s=capture.setup_s)
        else:
            report.update(nominal_s=0., nominal_setup_s=0.)
        self.rec = rec
        self.split = capture.split
        self.origin = rec["g3_obj_pose"].reshape(7)
        commands = capture.commands
        if capture.prefix is None or len(commands) <= self.split or self.split < 10:
            raise Failure("nominal_lift")
        self.env, self.checkpoint = capture.env, capture.checkpoint
        self.forces, self.prefix = capture.forces, capture.prefix
        m = self.env._model
        if m.nu != 29 or m.nq < 36 or (m.nq - 29) % 7 or not np.isclose(m.opt.timestep * HZ, 1.):
            raise Failure("unexpected_sim_layout")
        self.bind_target(self.env)
        self.nominal = np.stack(commands)
        self.states = list(self.prefix[1:])
        self.controls = commands[:self.split]
        self.anchor = self.controls[-1][7:]
        np.testing.assert_array_equal(self.states[-1], self.checkpoint.qpos)
        self.scene = None
        self.key = validated_key
        self.report = report
        report.update(prefix_steps=self.split, prefix_s=0.)

    def run(self):
        attempts = self.report["attempts"]
        result = search(attempts, self.probe, self.recover)
        t = perf_counter()
        try:
            verify_prefix(self.scene, self.rec, self.prefix, self.report["prefix_reused"])
        except Failure as exc:
            attempts[-1].pop("accepted")
            attempts[-1]["failure"] = str(exc)
            raise
        finally:
            self.report["prefix_s"] = perf_counter() - t
        return result

    def probe(self, trial):
        self.env._data = d = copy.copy(self.checkpoint)
        del self.states[self.split:]
        del self.controls[self.split:]
        peak = 0.
        free = 0
        suffix = self.nominal[self.split:].copy()
        suffix[:, 7:] = self.anchor + (suffix[:, 7:] - self.anchor) * trial["ratio"]
        for i, ctrl in enumerate(suffix, self.split):
            # Dexonomy applies gravity on its own control schedule. The force
            # for the split step itself is already part of the checkpoint.
            if i != self.split and i in self.forces:
                self.env.set_active_obj_ext_fdir(self.forces[i])
            d.ctrl[:] = ctrl
            grip, ground = self.step()
            if grip and not ground:
                peak = max(peak, float(1000 * (d.qpos[self.qadr + 2] - self.origin[2])))
                if peak > MAX_MM:
                    return "high", peak
            if grip or peak < MIN_MM:
                free = 0
            elif free or not ground:
                free += 1
                if free == 1:
                    trial["release"] = i
                    trial.pop("landing", None)
                if ground and "landing" not in trial:
                    trial["landing"] = i
                if free >= FREE_STEPS and d.qvel[self.vadr + 2] < -.04:
                    trial["detect"] = i
                    return "slip", peak
        return ("held" if peak >= MIN_MM else "low"), peak

    def recover(self, trial):
        from .regrasp import continue_lift

        t = perf_counter()
        try:
            self.brake(trial)
            if self.scene is None:
                self.scene, self.report["prefix_reused"] = prefix_scene(self.rec, self.prefix, self.key)
            self.check_suffix()
        finally:
            trial["handoff_s"] = perf_counter() - t
        states, controls = continue_lift(self.rec, self.env, trial, self.scene)
        return self.join(states, controls)


def target_fields(rec):
    return {k: rec[k] for k in ("scene_path", "target_index", "target_oid", "target_asset_id",
                                 "g3_clutter_keys", "g3_clutter_poses") if k in rec}


def write_rollout(dest, result, **fields):
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part.npz")
    try:
        np.savez(tmp, **result, hz=HZ, **fields)
        tmp.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)


def generate(path, dest, key, *, capture=None):
    """One publication path for offline replay and live recovery branches."""
    t = perf_counter()
    report = dict(input=str(path), mode="squeeze", attempts=[], prefix_reused=None)
    rec = capture.rec if capture is not None else np.load(path, allow_pickle=True).item()
    try:
        branch = Drop(rec, report, key, capture=capture)
        result = branch.run()
    except Failure as exc:
        report["failure"] = str(exc)
    except (RuntimeError, mj.FatalError) as exc:
        if "mj_stackAlloc" not in str(exc):
            raise
        report["failure"] = "sim_mj_stack"
    else:
        trial = report["attempts"][-1]
        write_rollout(dest, result, split=branch.split, ratio=trial["ratio"],
                      **target_fields(rec),
                      **{k: trial[k] for k in ("release", "detect", "landing", "switch")})
        report["file"] = str(dest)
    report["seconds"] = perf_counter() - t
    return report


# A scheduler lease owns exactly one isolated evaluation process until the
# coordinator publishes or rejects its ordinary trajectory. No MjData is sent
# through multiprocessing and a rejected attempt cannot seed the next input.
_pending = None


def evaluate(source, data, motion, natural_candidates=None):
    global _pending
    if _pending is not None:
        raise RuntimeError("Unreleased grasp checkpoint")
    if natural_candidates is None:
        capture = GraspCapture(data)
    else:
        from .natural import NaturalCapture
        capture = NaturalCapture(source, data, natural_candidates)
    meta, states, saved = capture.simulate(motion)
    if capture.prefix is not None:
        _pending = (source, capture)
    return meta, states, saved


def discard():
    global _pending
    _pending = None


def finish(source, path, output, key):
    if _pending is None or _pending[0] != source:
        raise RuntimeError("Missing matching grasp checkpoint")
    _, capture = _pending
    discard()
    rel = worker.relative_name(Path(source))
    root = output / "regrasp"
    dest = root / "rollouts" / rel.with_suffix(".npz")
    if isinstance(capture, GraspCapture):
        report = generate(path, dest, key, capture=capture)
    else:
        report = capture.finish(root / "first_attempt" / rel, dest, key)
    report["eval_pid"] = os.getpid()
    return report
