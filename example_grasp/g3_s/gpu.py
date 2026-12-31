"""One resident cuRobo process per card. Each slot has a distinct G3 scene and S target."""

import os

os.environ["DISABLE_GRASP_SYN"] = "true"
import numpy as np
import torch
from scipy.interpolate import PchipInterpolator
from .grid import via
import plan_mogen_dexonomy as g
from g3_batch import _worlds, _ik, _check_fk
from g3_world import split_world
from g3_side import MANIP
from .batch_gap import MeshGap
from curobo.rollout.rollout_base import Goal
from curobo.rollout.arm_base import ArmBase
from curobo.types.robot import JointState

base_cost = ArmBase.cost_fn


class Planner:
    def __init__(self, size):
        self.size = size
        self.gap = None
        self.mid = torch.zeros((size, 7), device="cuda")
        self.axis = torch.zeros((size, 3), device="cuda")
        t = torch.arange(32, device="cuda", dtype=torch.float32)
        self.way = torch.softmax(-0.5 * ((t - 7) / 0.95).square(), dim=0)
        self.taper = ((10 - t) / 4).clamp(0, 1)
        self.seen = set()

        def cost(
            rollout, state, action_batch=None, opt_progress=1.0, return_list=False
        ):
            costs = base_cost(rollout, state, action_batch, opt_progress, return_list)
            if return_list and state.state_seq.position.shape[1:] == (32, 29):
                xyz, quat = state.ee_pos_seq, state.ee_quat_seq
                n = len(xyz)
                assert n % size == 0
                env = torch.arange(
                    size, device=xyz.device, dtype=torch.int32
                ).repeat_interleave(n // size)
                mid = self.mid[env.long(), None, :]
                axis = self.axis[env.long(), None, :]
                alignment = (quat * mid[..., 3:]).sum(-1)
                pose = 2.4e6 * (xyz - mid[..., :3]).square().sum(-1) + 2e4 * (
                    1 - alignment.square()
                )
                delta = xyz[:, :-1] - xyz[:, 1:]
                fwd = (delta * axis).sum(-1, keepdim=True)
                planar = (delta - fwd * axis).square().sum(-1) + torch.relu(
                    -fwd.squeeze(-1)
                ).square()
                extra = self.gap.terms(state, mid, alignment, env)
                costs.append(
                    self.way * pose
                    + 1.4e7 * self.taper * torch.nn.functional.pad(planar, (1, 0))
                    + extra
                )
                self.seen.add((n, xyz.requires_grad))
            return costs

        ArmBase.cost_fn = cost
        _, self.call = g.build_planner(
            g.parse_args(["-c", MANIP, "--approach-to-grasp"]),
            batch_size=size,
            joint=True, table_clearance=0.001, native_solver=self.solve,
        )

    def solve(self, rows, size, sampler, mg, ik, initial, extra, args, results):
        padded = rows + [rows[-1]] * (size - len(rows))
        models = _worlds(padded)
        postures = [info["g3_posture"].reshape(-1).numpy() for _, info, _, _ in padded]
        tables, objects = zip(*(split_world(m) for m in models))
        mg.reset(reset_seed=False)
        mg.joint_world.update(list(objects))
        mg.joint_world.grasp.fill_(True)
        mg.set_near_grasp_hand_override()
        mg.set_ignore_near_grasp_collision(False)
        assert mg.joint_world.clearance == 0.001
        if self.gap is None:
            self.gap = MeshGap(mg, args, size)
            self.gap.fade.fill_(1.0)
            self.gap.delayed.fill_(1.0)
            self.gap.smooth.fill_(1.0)
        for checker, worlds in (
            (mg.world_coll_checker, tables),
            (ik.world_coll_checker, models),
            (self.gap.world, objects),
        ):
            checker.clear_cache()
            checker.load_batch_collision_model(list(worlds))
        target = torch.stack([t[0] for _, _, _, t in padded])
        pre = torch.stack(
            [info["pregrasp_qpos_urdf"].reshape(-1, 29)[0] for _, info, _, _ in padded]
        ).to(initial)
        pre_np, goal_np = (
            pre.cpu().numpy().astype(float),
            target.cpu().numpy().astype(float),
        )
        ids = [i for i, _, _, _ in padded]
        mids, axes = zip(
            *(via(p, g_, self.alphas[i]) for i, p, g_ in zip(ids, pre_np, goal_np))
        )
        self.mid.copy_(torch.as_tensor(np.array(mids)))
        self.axis.copy_(torch.as_tensor(np.array(axes)))
        self.gap.end.copy_(target[:, :3])
        init = initial.repeat(size, 1)
        issues = {}
        with sampler.batch(postures):
            q, failed = _ik(ik, target, init, extra, initial)
            issues = {j: "target_ik" for j in failed}
            hint, bad = _ik(
                ik, torch.cat((self.mid, target[:, 7:]), 1), q, extra, initial
            )
            fk = mg.kinematics.get_state(q)
            err = (
                torch.linalg.vector_norm(fk.ee_position - target[:, :3], dim=-1)
                .cpu()
                .numpy()
            )
            align = (fk.ee_quaternion * target[:, 3:7]).sum(-1).abs().cpu().numpy()
        if not self.seen:
            _check_fk(mg.kinematics, sampler, postures, q)
        for j in range(len(rows)):
            if j in issues:
                continue
            if err[j] >= 0.002 or align[j] <= 0.999:
                issues[j] = "palm_goal"
                continue
            sampler.apply(postures[j])
            if not mg.check_start_state(
                JointState.from_position(q[j : j + 1]), ignore_world_collision=True
            )[0]:
                issues[j] = "bad_start"
        solver = mg.js_trajopt_solver
        n = solver.num_seeds
        current = JointState.from_numpy(
            position=q,
            velocity=torch.zeros_like(q),
            joint_names=mg.kinematics.joint_names,
        )
        goal = JointState.from_position(init)
        seed_goal = Goal(
            current_state=current.repeat_seeds(n), goal_state=goal.repeat_seeds(n)
        )
        seeds = (
            solver.get_seed_set(seed_goal, num_seeds=1, batch_mode=False)
            .reshape(size, n, solver.action_horizon, 29)
            .clone()
        )
        h = seeds.shape[2]
        knots = torch.stack([q[:, :7], hint[:, :7], init[:, :7]]).cpu().numpy()
        for j, x in enumerate(np.linspace(4, 7, n)):
            interp = PchipInterpolator([0.0, x, h - 1.0], knots, axis=0)(np.arange(h))
            for b in bad:
                interp[:, b] = seeds[b, j, :, :7].cpu().numpy()
            seeds[:, j, :, :7].copy_(torch.from_numpy(interp.transpose(1, 0, 2)))
        with sampler.batch(postures):
            result = solver.solve_batch_env(
                Goal(current_state=current, goal_state=goal),
                seed_traj=seeds.reshape(size * n, h, 29).contiguous(),
                num_seeds=n,
            )
        assert any(grad for n_, grad in self.seen), self.seen
        ok = result.success.cpu().numpy().reshape(-1)
        data = result.solution.position.detach().cpu()
        for j, (idx, _, _, _) in enumerate(rows):
            results[idx] = issues.get(j) or (
                g._flip_reverse_plan(data[j], True).numpy().copy()
                if ok[j]
                else "trajopt_failed"
            )
        return results

    def run(self, items):
        self.alphas = [alpha for _, alpha in items]
        return self.call([rec for rec, _ in items], {})
