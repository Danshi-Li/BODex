"""CPU kinematics and geometric checks for the G3 right Sharpa approach."""

from __future__ import annotations

import itertools
import os

import mujoco as mj
import numpy as np
import torch
from cpu_paths import mink_path, ompl_path
from g3_side import HAND_NAME, SIDE
from dexonomy.op.eval_data import _shift_g3_tabletop
from dexonomy.sim import HandCfg, MuJoCo_EvalCfg, MuJoCo_EvalEnv
from dexonomy.util.file_util import load_scene_cfg
from g3_fingers import CONTACT_ZONE, G3_IGNORE_KNOTS, GraspClosure, grasp_collision_enabled, near_end
from traj_detour import is_arm_detour

from curobo.util.traj_retime import retime_by_ee_speed

FPS = 30
ARM = 7
MAX_CONTACT = 0.005


HAND_NAMES = ("sharpa_left", "g3_sharpa_left", "g3_left_sharpa") if SIDE == "left" else ("sharpa", "g3_sharpa")
assert SIDE in ("right", "left")


class Failure(Exception):
    """Expected infeasibility, distinct from an input or model error."""


class Scene:
    def __init__(self, record, hand_cfg, joint_names):
        if "target_index" in record:
            # Clutter scene: the scene path is a folder; every object is rebuilt, the target is the one grasped.
            from dexonomy.util.clutter_scene import load_clutter_scene_cfg

            world = load_clutter_scene_cfg(
                str(record["scene_path"]), int(np.asarray(record["target_index"]).reshape(-1)[0]),
                container=os.environ.get("G3_CLUTTER_CONTAINER", "pile"),
            )
        else:
            world = load_scene_cfg(str(record["scene_path"]))
            if sum(o["type"] == "rigid_object" for o in world["scene"].values()) != 1:
                raise ValueError("Expected a single tabletop target")
        _shift_g3_tabletop(record, world)
        env = MuJoCo_EvalEnv(
            hand_cfg=HandCfg(arm_flag=True, **hand_cfg),
            scene_cfg=world,
            sim_cfg=MuJoCo_EvalCfg(multiccd=True, hand_self_collision=True),
            debug_render=False,
            debug_view=False,
        )
        self.m, self.d = env._model, env._data
        m = self.m
        self.palm = m.body(f"hand-{SIDE}_hand_C_MC").id
        joints = [m.joint("hand-" + name).id for name in joint_names]
        self.addr = m.jnt_qposadr[joints]
        self.limits = m.jnt_range[joints].T
        self.bounds = self.limits[:, :ARM] + np.array([[0.1], [-0.1]])
        if record["hand_name"] not in HAND_NAMES:
            raise ValueError(f"Expected {SIDE} Sharpa")
        for key in ("grasp_qpos", "pregrasp_qpos", "squeeze_qpos"):
            values = record[key]
            if values.shape != (1, 29) or not np.isfinite(values).all():
                raise ValueError(f"Expected one finite 29D pose for {key}")
        self.goal = record["grasp_qpos"][0]
        self.pre = record["pregrasp_qpos"][0]
        self.closure = None
        self.close_info = {}
        objs = {i for i in range(m.nbody) if m.body(i).name.startswith("obj-")}
        # Dexonomy preserves scene order, including targets after another free body.
        target = int(env._obj_active_bodyid)
        self.obj = {target} & objs
        self.obj_adr = int(m.jnt_qposadr[m.body_jntadr[target]])
        self.neighbors = objs - self.obj
        self.obstacle_geoms = {g for g in range(m.ngeom)
                               if m.geom_bodyid[g] in self.neighbors or m.geom(g).name.startswith("table-container-")}
        self.robot = {i for i in range(m.nbody) if m.body(i).name.startswith("hand-")}
        self.hand = {self.palm}
        for i in range(1, m.nbody):
            if m.body_parentid[i] in self.hand:
                self.hand.add(i)
        # Dexonomy normally checks finger self-contact but disables arm-body
        # collisions. Enable moving arm/hand against the torso and opposite arm.
        moving = {i for i in self.robot if m.body_weldid[i] != 0}
        self.moving_geoms = np.isin(m.geom_bodyid, list(moving)) & (m.geom_contype != 0)
        fixed = self.robot - moving - {m.body(f"hand-{SIDE}_arm_base_link").id}
        fixed_geoms = np.isin(m.geom_bodyid, list(fixed)) & (m.geom_contype != 0)
        m.geom_contype[fixed_geoms] |= 4
        m.body_contype[list(fixed)] |= 4
        m.geom_conaffinity[self.moving_geoms] |= 4
        m.body_conaffinity[list(moving)] |= 4
        # Bits 3..7 pair each proximal arm link with distal links separated
        # by at least three joints, plus the hand. Keep neighboring housings out.
        arm = [m.body(f"hand-{SIDE}_arm_link{i}").id for i in range(1, 8)]
        for offset, link in enumerate(arm[:5]):
            distal = set(arm[offset + 3 :]) | self.hand
            bit = 1 << (offset + 3)
            m.geom_contype[self.moving_geoms & (m.geom_bodyid == link)] |= bit
            m.body_contype[link] |= bit
            m.geom_conaffinity[self.moving_geoms & np.isin(m.geom_bodyid, list(distal))] |= bit
            m.body_conaffinity[list(distal)] |= bit
        # The first link is seated inside the torso at its mounting joint.
        self.mount = {m.body(f"hand-{SIDE}_arm_link1").id, m.body("hand-torso_base_link").id}
        if not self.obj or not np.allclose(
            env.get_active_obj_pose()[:3], record["g3_obj_pose"].reshape(7)[:3], atol=1e-6
        ):
            raise ValueError("Object pose mismatch")

    table_clearance = 0.0

    def set_table_clearance(self, distance):
        """Expand only the planning table's MuJoCo contact margin, in metres."""
        if not np.isfinite(distance) or distance < 0:
            raise ValueError("Expected a nonnegative finite table clearance")
        m = self.m
        self.table_geoms = [
            j for j in range(m.ngeom)
            if m.geom(j).name.startswith("table-g3_table")
            and (m.geom_contype[j] or m.geom_conaffinity[j])
        ]
        if not self.table_geoms:
            raise ValueError("Missing G3 collision table")
        self.table_clearance = float(distance)
        m.geom_margin[self.table_geoms] = distance
        # Clutter: surrounding objects keep the same planning clearance (G3_NEIGHBOR_CLEARANCE_MM overrides it).
        if self.neighbors:
            gap = float(os.environ.get("G3_NEIGHBOR_CLEARANCE_MM", "1.0")) / 1000
            ng = np.flatnonzero(np.isin(m.geom_bodyid, list(self.neighbors)) & ((m.geom_contype | m.geom_conaffinity) != 0))
            m.geom_margin[ng] = gap
            for body in self.neighbors:
                m.body_margin[body] = m.geom_margin[m.geom_bodyid == body].max()
        # MuJoCo culls body pairs before narrow-phase contact generation.
        for body in np.unique(m.geom_bodyid[self.table_geoms]):
            m.body_margin[body] = m.geom_margin[m.geom_bodyid == body].max()

    def fk(self, q):
        self.d.qpos[self.addr[:ARM]] = q[:ARM]
        mj.mj_kinematics(self.m, self.d)
        return self.d.xpos[self.palm].copy(), self.d.xquat[self.palm].copy()

    def batch_fk(self, path):
        p, r = zip(*(self.fk(q) for q in path.numpy()))
        return torch.from_numpy(np.asarray(p)), torch.from_numpy(np.asarray(r))

    def ik(self, target, seed):
        qpos = self.d.qpos.copy()
        qpos[self.addr[:ARM]] = seed
        return mink_path(
            self.m, qpos, self.addr[:ARM], self.bounds, self.m.body(self.palm).name, target
        )

    def collision(self, q, terminal=False, *, skip_hand_world=False,
                  allow_hand_object=False, report=None):
        if not np.isfinite(q).all() or np.any(q < self.limits[0]) or np.any(q > self.limits[1]):
            return "limit"
        m, d = self.m, self.d
        d.qpos[self.addr] = q
        mj.mj_fwdPosition(m, d)
        for contact in d.contact:
            a, b = m.geom_bodyid[contact.geom]
            if a not in self.robot:
                a, b = b, a
            if a not in self.robot:
                continue  # resting object-table contact
            if b in self.robot:
                if {a, b} != self.mount and contact.dist < -1e-5:
                    return "self"
            elif b not in self.obj:
                if report is not None and a in self.hand:
                    depth = float(-1000 * contact.dist)
                    if depth > report.get("max_hand_table_mm", 0.0):
                        report["max_hand_table_mm"] = depth
                        report["hand_table_link"] = m.body(a).name
                if not (skip_hand_world and a in self.hand):
                    return "table_clearance" if contact.dist > 0 else "table"
            elif a in self.hand and (skip_hand_world or allow_hand_object):
                continue
            else:
                if (
                    not terminal
                    or a not in self.hand
                    or contact.dist < -MAX_CONTACT
                    or np.linalg.norm(d.xpos[self.palm] - self.goal[:3]) > CONTACT_ZONE
                ):
                    return "object"
        return None

    def start_clear(self, start):
        if self.collision(start):
            return False
        # Query distances only against the scene. Inflating every robot geom
        # here also inflates finger self-contact and can exhaust MuJoCo's arena.
        m, d = self.m, self.d
        scene = np.isin(m.geom_bodyid, [0, *self.obj, *self.neighbors]) & (
            (m.geom_contype | m.geom_conaffinity) != 0
        )
        planes = m.geom_type == mj.mjtGeom.mjGEOM_PLANE
        for i in np.flatnonzero(self.moving_geoms):
            radii = m.geom_rbound[i] + m.geom_rbound + 0.025
            near = np.linalg.norm(d.geom_xpos - d.geom_xpos[i], axis=1) <= radii
            for j in np.flatnonzero(scene & (planes | near)):
                if mj.mj_geomDistance(m, d, i, j, 0.025, None) < 0.025:
                    return False
        return True

    def endpoints(self, start, rng, target, *, joint=False):
        """Use the ready-pose Mink rollout as a local baseline when available.

        A restart can supply an IK goal for OMPL. Its intermediate states must
        never be used as a motion from the actual start.
        """
        seeds = np.vstack([start[:ARM], rng.uniform(*self.bounds, (12, ARM))])
        self.closure = (
            GraspClosure(start, self.goal, self.pre, rng)
            if target == "grasp" and not joint and grasp_collision_enabled()
            else None
        )
        cause = "pregrasp_ik"
        for i, seed in enumerate(seeds):
            approach = self.ik(self.pre, seed)
            if approach is None:
                continue
            # Only the legacy closing overlay needs an open-hand proxy.
            fingers = start[ARM:] if self.closure else self.pre[ARM:]
            pre = np.r_[approach[-1], fingers]
            hit = self.collision(pre)
            if hit:
                cause = "pregrasp_" + hit
                if hit == "self":
                    continue
                break
            close = None
            if target == "grasp":
                arm = self.ik(self.goal, pre[:ARM])
                if arm is None:
                    cause = "grasp_ik"
                    continue
                close = self.with_fingers(arm, pre, start if self.closure else self.goal)
                hit = self.collision(
                    close[-1], terminal=True, allow_hand_object=joint,
                    skip_hand_world=self.closure is not None,
                )
                if hit:
                    cause = "grasp_" + hit
                    if hit == "self":
                        continue
                    break
            self.direct = approach if i == 0 else None
            return pre, close
        raise Failure(cause)

    @staticmethod
    def with_fingers(arm, start, goal):
        # Parameterize finger closure by arm travel. Mink's IK iterates get
        # progressively closer together, so iteration count is not elapsed time.
        distance = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(arm, axis=0), axis=1))]
        if distance[-1] < 1e-10:
            return np.stack([start, np.r_[arm[-1], goal[ARM:]]])
        fingers = start[ARM:] + (distance / distance[-1])[:, None] * (goal[ARM:] - start[ARM:])
        return np.column_stack([arm, fingers])

    def retime(self, path):
        frames = retime_by_ee_speed(
            torch.from_numpy(path),
            self.batch_fk,
            fps=FPS,
            dense=6,
            max_lin_vel=0.124,
            max_ang_vel=np.deg2rad(44.8),
        )
        q = frames.numpy()
        # A small wrist displacement can still involve fast elbow motion.
        stretch = np.abs(np.diff(q[:, :ARM], axis=0)).max() * FPS / 2.0
        if stretch <= 1:
            return q
        t = np.arange(len(q))
        x = np.linspace(0, t[-1], int(np.ceil(t[-1] * stretch)) + 1)
        return np.stack([np.interp(x, t, col) for col in q.T], axis=1)

    def plan(self, name, start, pre, close, attempts, *, detour_options=None):
        a, b = start[:ARM], pre[:ARM]

        def valid(arm):
            # Estimate the fingers for OMPL's state checker. Validate the
            # complete, retimed 29-DoF trajectory independently below.
            u = np.clip((arm - a) @ (b - a) / max((b - a) @ (b - a), 1e-10), 0, 1)
            return self.collision(np.r_[arm, start[ARM:] + u * (pre[ARM:] - start[ARM:])]) is None

        cause = "search"
        for _ in range(1 if name == "mink" else attempts):
            self.close_info = {}
            if name == "mink":
                arm = self.direct
                if arm is None:
                    raise Failure("mink_restart_required")
            else:
                arm = ompl_path(name, a, b, self.bounds, valid)
                if arm is None:
                    continue
            poses = self.with_fingers(arm, start, pre)
            raw = poses if close is None else np.vstack([poses, close[1:]])
            if is_arm_detour(raw, **(detour_options or {}))[0]:
                cause = "detour"
                continue
            approach = self.retime(poses)
            traj = approach if close is None else np.vstack([approach, self.retime(close)[1:]])
            hit = self.validate(traj, len(approach) - 1)
            if hit is None and is_arm_detour(traj, **(detour_options or {}))[0]:
                hit = "detour"
            if hit is None and self.closure:
                traj, self.close_info = self.closure.close(traj)
                self.close_info["max_hand_table_mm"] = 0.0
                hit = self.check_contacts(traj, len(approach) - 1, final_fingers=True)
            if hit is None:
                return raw, traj, len(approach) - 1
            cause = "path_" + hit
        raise Failure(cause)

    def validate(self, traj, pre_index):
        # Dexonomy interpolates each 30 Hz command into five control points.
        pos, quat = self.batch_fk(torch.from_numpy(traj))
        if (
            np.linalg.norm(np.diff(pos.numpy(), axis=0), axis=1).max() * FPS > 0.125
            or abs((quat[1:] * quat[:-1]).sum(1)).min() < np.cos(np.pi / (8 * FPS))
            or np.abs(np.diff(traj[:, :ARM], axis=0)).max() * FPS > 2.000001
        ):
            return "velocity"
        return self.check_contacts(traj, pre_index)

    def check_contacts(self, traj, pre_index, *, final_fingers=False):
        """Check the planning proxy, then audit the delivered posture separately."""
        steps = 5
        length = (len(traj) - 1) * steps + 1
        samples = itertools.chain.from_iterable(
            np.linspace(a, b, steps, endpoint=False) for a, b in itertools.pairwise(traj)
        )
        for i, q in enumerate(itertools.chain(samples, [traj[-1]])):
            if final_fingers:
                hit = self.collision(q, skip_hand_world=True, report=self.close_info)
            elif self.closure:
                hit = self.collision(
                    self.closure.proxy(q, i, length),
                    skip_hand_world=near_end(i, length, G3_IGNORE_KNOTS),
                )
            else:
                hit = self.collision(
                    q, terminal=pre_index < len(traj) - 1 and i >= pre_index * steps
                )
            if hit:
                return hit
        return None
