"""G3 batch adapter for BODex's cuRobo solvers."""

import copy
import os

import torch
import traj_detour
from curobo.rollout.rollout_base import Goal
from curobo.types.math import Pose
from curobo.types.robot import JointState


def _worlds(rows):
    # Warp's mesh cache uses name alone, including for meshes of different
    # sizes. Give every slot its own names, including padding slots.
    worlds = []
    for i, (_, _, model, _) in enumerate(rows):
        world = copy.copy(model)
        world.mesh = [copy.copy(m) for m in model.mesh]
        for mesh in world.mesh:
            mesh.name = f"env{i}_{mesh.name}"
        worlds.append(world)
    return worlds


def _ik(solver, target, retract, extra, initial):
    ref = retract[:, : solver.kinematics.dof].contiguous()
    seed = torch.cat([ref[:, None], extra.expand(len(target), -1, -1)], dim=1)
    result = solver.solve_batch_env(
        Pose(
            position=target[:, :3].contiguous(), quaternion=target[:, 3:7].contiguous()
        ),
        seed_config=seed,
        retract_config=ref,
        num_seeds=seed.shape[1],
        return_seeds=min(8, seed.shape[1]),
    )
    q = initial.repeat(len(target), 1)
    failures = set()
    for i in range(len(q)):
        arm = traj_detour.pick_ik_near_init(
            result.success[i], result.solution[i], initial, arm_dof=7
        )
        if arm is None:
            failures.add(i)
        else:
            q[i, :7] = arm.reshape(-1)
            q[i, 7:] = target[i, 7:]
    return q, failures


def _check_fk(model, sampler, postures, q):
    # Compare the complete robot, including fixed links, under different
    # postures and with multiple flattened seed/time entries per slot.
    expected = []
    for posture, qi in zip(postures, q):
        sampler.apply(posture)
        state = model.get_state(qi[None])
        expected.append((state.ee_position.clone(), state.link_spheres_tensor.clone()))
    with sampler.batch(postures):
        state = model.get_state(q.repeat_interleave(3, dim=0))
        for actual, pieces in zip(
            (state.ee_position, state.link_spheres_tensor), zip(*expected)
        ):
            ref = torch.cat(pieces).repeat_interleave(3, dim=0)
            torch.testing.assert_close(actual, ref, rtol=1e-5, atol=1e-6)
    print(
        f"Verified FK and spheres for {len(q)} slots, {len(q) * 3} states", flush=True
    )


def solve(rows, size, sampler, mg, ik, initial, extra, open_hand, *, joint=False):
    """Use a fixed CUDA graph shape. Padded slots and failed IK never emit plans."""
    valid_count = len(rows)
    padded = rows + [rows[-1]] * (size - valid_count)
    models = _worlds(padded)
    postures = [info["g3_posture"].reshape(-1).numpy() for _, info, _, _ in padded]
    if any(len(m.mesh) > 64 or len(m.cuboid or []) > 4 for m in models):
        raise ValueError("G3 world exceeds the BODex collision cache")
    mg.reset(reset_seed=False)
    motion_models = models
    if joint:
        from g3_world import split_world
        tables, objects = zip(*(split_world(world) for world in models))
        mg.joint_world.update(list(objects))
        motion_models = list(tables)
    for checker, worlds in ((ik.world_coll_checker, models), (mg.world_coll_checker, motion_models)):
        checker.clear_cache()
        checker.load_batch_collision_model(worlds)
    mg.set_near_grasp_hand_override()
    mg.set_ignore_near_grasp_collision(not joint)

    targets = [t for _, _, _, t in padded]
    initial_batch = initial.repeat(size, 1)
    errors = {}
    with sampler.batch(postures):
        if joint:
            pre = torch.stack(
                [
                    info["pregrasp_qpos_urdf"].reshape(-1, 29)[0]
                    for _, info, _, _ in padded
                ]
            ).to(initial)
            via, failed = _ik(ik, pre, initial_batch, extra, initial)
            errors.update((i, "pregrasp_ik") for i in failed)
        retract = initial_batch
        two = [i for i, t in enumerate(targets) if len(t) >= 2]
        if two:
            second = torch.stack([t[min(1, len(t) - 1)] for t in targets])
            previous, failed = _ik(ik, second, initial_batch, extra, initial)
            retract = initial_batch.clone()
            retract[two] = previous[two]
            errors.update((i, "IK fails") for i in two if i in failed)
        target = torch.stack([t[0] for t in targets])
        endpoint, failed = _ik(ik, target, retract, extra, initial)
        errors.update((i, "IK fails") for i in failed)
    velocity = torch.zeros_like(endpoint)
    for i in two:
        if i not in errors and (retract[i, :7] - endpoint[i, :7]).abs().max() > 0.1:
            errors[i] = "Non-smooth IK fails"
        velocity[i] = (endpoint[i] - retract[i]) / 0.02 / 10
    start = endpoint.clone()
    if open_hand:
        start[:, 7:] = initial[:, 7:]
        velocity.zero_()
    if os.environ.get("BODEX_VERIFY_BATCH") == "1":
        _check_fk(mg.kinematics, sampler, postures, start)
        _check_fk(ik.kinematics, sampler, postures, start[:, :7].contiguous())
    for i in range(valid_count):
        if i in errors:
            continue
        sampler.apply(postures[i])
        check = JointState.from_position(start[i : i + 1])
        if not mg.check_start_state(check, ignore_world_collision=True)[0]:
            errors[i] = "MoGen fails"
    if all(i in errors for i in range(valid_count)):
        return [errors[i] for i in range(valid_count)]

    def segment(start, velocity, goal_q):
        # Reproduce plan_single_js's reverse linear seeds and joint-space goal.
        # MotionGen.plan_batch_env would instead solve a Cartesian goal.
        solver = mg.js_trajopt_solver
        n = solver.num_seeds
        current = JointState.from_numpy(
            position=start, velocity=velocity, joint_names=mg.kinematics.joint_names
        )
        goal = JointState.from_position(goal_q)
        seed_goal = Goal(
            current_state=current.repeat_seeds(n), goal_state=goal.repeat_seeds(n)
        )
        seeds = solver.get_seed_set(seed_goal, num_seeds=1, batch_mode=False)
        with sampler.batch(postures):
            result = solver.solve_batch_env(
                Goal(current_state=current, goal_state=goal),
                seed_traj=seeds.reshape(size * n, solver.action_horizon, -1)
                .contiguous()
                .clone(),
                num_seeds=n,
            )
        return result.success.clone(), result.solution.position.clone()

    first = None
    goal_q = initial_batch
    if joint:
        mg.joint_world.grasp.fill_(False)
        ok, first = segment(via, torch.zeros_like(via), initial_batch)
        for i in range(valid_count):
            if not ok[i]:
                errors.setdefault(i, "pregrasp_TRAJOPT_FAIL")
        goal_q = via
        mg.joint_world.grasp.fill_(True)
    ok, last = segment(start, velocity, goal_q)
    return [
        errors.get(i, "grasp_TRAJOPT_FAIL" if joint else "MoGen fails")
        if i in errors or not ok[i]
        else (
            last[i].clone(),
            endpoint[i : i + 1].clone(),
            first[i].clone() if joint else None,
        )
        for i in range(valid_count)
    ]
