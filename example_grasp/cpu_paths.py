"""Adapters to upstream Mink differential IK and OMPL geometric planning."""

from __future__ import annotations

import mink
import numpy as np
from ompl import base as ob
from ompl import geometric as og
from ompl import util as ou

OMPL_PLANNERS = {"ompl_rrt_connect": og.RRTConnect, "ompl_prm": og.PRM}
PLANNERS = ("mink", *OMPL_PLANNERS)


def seed_ompl(seed):
    # OMPL's RNG seed is process-global and must precede construction of any planner.
    ou.setLogLevel(ou.LOG_WARN)
    ou.RNG.setSeed(seed or 1)


def mink_path(model, qpos, arm_addresses, bounds, palm_name, target, *, fingers=None,
              scene_limits=None):
    """Track the palm and, for joint planning, the requested finger posture."""
    configuration = mink.Configuration(model, qpos)
    task = mink.FrameTask(
        palm_name,
        "body",
        position_cost=1.0,
        orientation_cost=0.2,
        gain=0.4,
        lm_damping=1e-3,
    )
    task.set_target(
        mink.SE3.from_rotation_and_translation(mink.SO3(target[3:7]), target[:3])
    )
    joint_limits = mink.ConfigurationLimit(model)
    joint_limits.lower[arm_addresses], joint_limits.upper[arm_addresses] = bounds
    speeds = {
        model.joint(i).name: 2.0
        for i, a in enumerate(model.jnt_qposadr)
        if a in arm_addresses
    }
    limits = [joint_limits, mink.VelocityLimit(model, speeds)]
    tasks = [task]
    addresses = arm_addresses
    if fingers is not None:
        addresses = np.r_[arm_addresses, fingers]
        dofs = model.jnt_dofadr[model.dof_jntid[: len(addresses)]]
        if not np.array_equal(addresses, dofs):
            raise ValueError("Expected scalar arm and finger joints in G3 order")
        weights = np.zeros(model.nv)
        weights[dofs[len(arm_addresses) :]] = 1.0
        hand = mink.PostureTask(model, cost=weights, gain=0.4)
        posture = qpos.copy()
        posture[fingers] = target[7:]
        hand.set_target(posture)
        tasks.append(hand)
    path = [qpos[addresses].copy()]
    dt = 0.04
    for _ in range(80):
        active = scene_limits(configuration) if scene_limits is not None else []
        error = task.compute_error(configuration)
        fingers_ok = (
            fingers is None or np.max(abs(configuration.q[fingers] - target[7:])) < 1e-6
        )
        if (
            fingers_ok
            and np.linalg.norm(error[:3]) <= 1e-5
            and np.linalg.norm(error[3:]) <= 5e-5
        ):
            return np.asarray(path)
        try:
            velocity = mink.solve_ik(
                configuration,
                tasks,
                dt,
                solver="daqp",
                limits=limits + active,
                damping=1e-5,
                safety_break=True,
            )
        except mink.NoSolutionFound:
            return None
        configuration.integrate_inplace(velocity, dt)
        path.append(configuration.q[addresses].copy())
    return None


def ompl_path(
    name, start, goal, bounds, valid, timeout=0.5, *, simplify_vertices=False
):
    """Return only exact, checked OMPL solutions, with native path smoothing."""
    n = len(start)
    space = ob.RealVectorStateSpace(n)
    limits = ob.RealVectorBounds(n)
    for i in range(n):
        limits.setLow(i, float(bounds[0, i]))
        limits.setHigh(i, float(bounds[1, i]))
    space.setBounds(limits)
    space.setLongestValidSegmentFraction(min(0.5, 0.04 / space.getMaximumExtent()))
    setup = og.SimpleSetup(space)

    def array(state):
        return np.array([state[i] for i in range(n)])

    setup.setStateValidityChecker(lambda state: bool(valid(array(state))))
    a, b = space.allocState(), space.allocState()
    for i in range(n):
        a[i], b[i] = float(start[i]), float(goal[i])
    setup.setStartAndGoalStates(a, b)
    planner = OMPL_PLANNERS[name](setup.getSpaceInformation())
    if isinstance(planner, og.RRTConnect):
        planner.setRange(0.28)
    setup.setPlanner(planner)
    setup.solve(timeout)
    if not setup.haveExactSolutionPath():
        return None
    path = setup.getSolutionPath()
    simplifier = setup.getPathSimplifier()
    if simplify_vertices:
        simplifier.reduceVertices(path)
    if path.length() > 1.6 * np.linalg.norm(goal - start):
        simplifier.partialShortcutPath(path)
    simplifier.smoothBSpline(path, 3)
    path.interpolate(30)
    if not path.check():
        return None
    return np.stack([array(path.getState(i)) for i in range(path.getStateCount())])
