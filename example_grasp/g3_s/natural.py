"""Branch from a failed stock lift without modifying the grasp or replaying it."""

import copy
from heapq import nsmallest
from time import perf_counter

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from cpu_g3 import Failure
from . import drop, regrasp, worker
from .height import PHASES
from .objects import PALM_BODY


def alternatives(source):
    """Rank different grasps in the original object frame, before scene sampling."""
    original = np.load(source, allow_pickle=True).item()
    a = original["grasp_qpos"][0]
    orientation = Rotation.from_quat(np.roll(a[3:7], -1))
    for path in source.parent.glob("*_grasp.npy"):
        if path == source:
            continue
        try:
            other = np.load(path, allow_pickle=True).item()
        except FileNotFoundError:
            continue
        if (str(other.get("scene_path")) != str(original["scene_path"])
                or not np.array_equal(np.asarray(other.get("target_index")).reshape(-1),
                                      np.asarray(original.get("target_index")).reshape(-1))
                or other.get("hand_name") != original["hand_name"]):
            continue
        if any(np.shape(other.get(k)) != (1, 29) or not np.isfinite(other[k]).all()
               or np.linalg.norm(other[k][0, 3:7]) < 1e-8 for k in PHASES):
            continue
        b = other["grasp_qpos"][0]
        delta = orientation.inv() * Rotation.from_quat(np.roll(b[3:7], -1))
        mm = float(1000 * np.linalg.norm(a[:3] - b[:3]))
        degrees = float(np.rad2deg(delta.magnitude()))
        fingers = float(np.sqrt(np.mean((a[7:] - b[7:]) ** 2)))
        if mm + degrees + fingers < 1e-6:
            continue
        score = mm / 30 + degrees / 20 + fingers / .25
        yield score, path, other, dict(distance_mm=mm, angle_deg=degrees, finger_rms=fingers)


class NaturalCapture(drop.Recovery):
    """Keep at most one exact post-step snapshot until the nominal verdict."""

    def __init__(self, source, rec, limit):
        self.source, self.rec, self.limit = source, rec, limit
        self.origin = rec["g3_obj_pose"].reshape(7)
        self.begin((len(rec["robot_pose"]) - 1) * 10)

    def begin(self, split):
        self.split = split
        self.controls = []
        self.prefix = self.event = self.fk = None
        self.peak = 0.
        self.free = 0
        self.invalid = False

    def record(self, env):
        d = env._data
        i = len(self.controls)
        self.controls.append(d.ctrl.copy())
        if i < self.split - 1:
            return
        if i == self.split - 1:
            self.bind_target(env)
            self.grasp_qpos = d.qpos.copy()
            return
        pair = self.cat[d.contact.geom]
        codes = pair.min(axis=1) * 10 + pair.max(axis=1)
        if 1 in codes or 13 in codes or d.warning.number.any():
            self.invalid = True
        self.observe(env, i, 12 in codes, 2 in codes or 23 in codes)

    def raised_hand(self, env):
        # xpos after mj_step can be one integration step behind qpos. Run FK
        # on separate data only for a possible miss, never on the live state.
        m = env._model
        if self.fk is None:
            self.fk = mj.MjData(m)
            self.palm = m.body(PALM_BODY).id
            self.fk.qpos[:] = self.grasp_qpos
            mj.mj_kinematics(m, self.fk)
            self.start_z = float(self.fk.xpos[self.palm, 2])
        self.fk.qpos[:] = env._data.qpos
        mj.mj_kinematics(m, self.fk)
        return self.fk.xpos[self.palm, 2] - self.start_z >= .060

    def observe(self, env, i, grip, ground):
        d = env._data
        self.empty = ground and not grip
        if self.event is not None and self.event["kind"] == "slip":
            return
        if grip:
            if not ground:
                self.peak = max(self.peak, float(1000 * (d.qpos[self.qadr + 2] - self.origin[2])))
            self.free = 0
            self.event = None
            return
        if self.event is not None:
            return
        if self.peak >= drop.MIN_MM:
            if not ground or self.free:
                self.free += 1
            if self.free == 1:
                self.release = i
                self.landing = None
            if ground and self.free and self.landing is None:
                self.landing = i
            if self.free < drop.FREE_STEPS or d.qvel[self.vadr + 2] >= -.04:
                return
            self.event = dict(kind="slip", release=self.release, detect=i)
            if self.landing is not None:
                self.event["landing"] = self.landing
        else:
            self.free += 1
            if (not ground or self.free < drop.FREE_STEPS or
                    (i - self.split - drop.FREE_STEPS) % 3 or not self.raised_hand(env)):
                return
            self.event = dict(kind="miss", detect=i)
        # ctrl and applied forces already change before the next step.
        self.env = env
        self.checkpoint = copy.copy(d)

    def simulate(self, motion):
        meta, states, saved = worker.simulate(self.rec, motion, after_step=self.record, begin=self.begin)
        if meta["lift"]:
            return meta, states, saved
        if (self.invalid or self.event is None or
                (self.event["kind"] == "miss" and not self.empty)):
            return meta, None, None
        cut = self.event["detect"]
        self.prefix = states[:self.split + 1]
        self.states = list(states[1:cut + 2])
        del self.controls[cut + 1:]
        self.env._data = self.checkpoint
        meta["natural_event"] = self.event["kind"]
        return meta, states, None

    def retry(self, report, key):
        from curobo.util.world_cfg_generator import DexonomyConfigDataset, load_scene_cfg

        self.brake(report)
        self.scene, matched = drop.prefix_scene(self.rec, self.prefix, key)
        report["prefix_reused"] = matched
        drop.verify_prefix(self.scene, self.rec, self.prefix, matched)
        self.check_suffix(start=report["detect"] + 1 if matched else self.split)
        if not self.scene.start_clear(self.env._data.ctrl):
            raise Failure("start_clearance")

        # Only transfer object-relative poses. Loading a new G3 scene for the
        # alternate grasp would resample the table, base and object placement.
        path = str(self.rec["scene_path"])
        if "target_index" in self.rec:
            from dexonomy.util.clutter_scene import load_clutter_scene_cfg
            world = load_clutter_scene_cfg(path, int(np.asarray(self.rec["target_index"]).item()))
        else:
            world = load_scene_cfg(path)
        pose = np.asarray(world["scene"][world["task"]["obj_name"]]["pose"]).reshape(1, 7)
        for _, path, candidate, trial in nsmallest(self.limit, alternatives(self.source)):
            trial["source"] = str(path)
            report["attempts"].append(trial)
            dataset = DexonomyConfigDataset("dexonomy", str(path), None, None)
            dataset._raise_min_finger_force(candidate)
            rec = dict(self.rec, g3_obj_pose=pose)
            for name in PHASES:
                rec[name] = np.array(candidate[name], dtype=float)
            try:
                states, controls = regrasp.continue_lift(rec, self.env, trial, self.scene)
            except Failure as exc:
                trial["failure"] = str(exc)
                continue
            trial["accepted"] = True
            report["second"] = str(path)
            return self.join(states, controls)
        raise Failure("no_valid_regrasp" if report["attempts"] else "no_alternative")

    def finish(self, first, dest, key):
        t = perf_counter()
        report = dict(input=str(self.source), mode="natural", attempt=self.rec["attempt"],
                      shared_grasp=True, prefix_reused=None, peak_mm=self.peak,
                      attempts=[], **self.event)
        try:
            result = self.retry(report, key)
        except Failure as exc:
            report["failure"] = str(exc)
        except (RuntimeError, mj.FatalError) as exc:
            if "mj_stackAlloc" not in str(exc):
                raise
            report["failure"] = "sim_mj_stack"
        else:
            first.parent.mkdir(parents=True, exist_ok=True)
            np.save(first, self.rec)
            drop.write_rollout(dest, result, split=self.split, first=str(self.source),
                               **drop.target_fields(self.rec),
                               second=report["second"], kind=report["kind"],
                               release=report.get("release", -1), detect=report["detect"],
                               landing=report["landing"], switch=report["switch"])
            report.update(first_attempt=str(first), file=str(dest))
        report["seconds"] = perf_counter() - t
        return report
