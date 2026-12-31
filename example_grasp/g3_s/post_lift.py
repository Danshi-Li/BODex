"""Continuous lift and object-centred transport for a verified G3 grasp."""

from functools import cache

import mink
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from cpu_g3 import FPS, Failure

from . import transport_height
from .objects import PALM_BODY, active_pose, obstacles, vertices


PALM_SPEED = .125  # m/s
PREVIEW_FRAMES = 8
PREVIEW_ITERATIONS = 4
RAMP_SECONDS = 1.
OVERLAP_FRACTION = .58
MAX_HOVER_MM = 150.
PREFERRED_REACH = .90
MAX_REACH = .95
RANDOM_CANDIDATES = 8
ROTATION_CANDIDATES = 8
RISE_MM = (100., 250.)
TRANSLATION_ONLY_PROB = {"random": .10, "above": .30}
RANDOM_ROTATION_ONLY_PROB = .20


def add_arguments(parser):
    group = parser.add_argument_group("S post-lift motion")
    group.add_argument("--post-lift", choices=("none", "mink", "random", "above"), default="none",
                       help="Mink relative motion, seeded random motion, or hover over a settled object")
    group.add_argument("--post-lift-yaw-deg", type=float,
                       help="Use a fixed world-Z rotation instead of sampling SO(3) in random and above")
    target = group.add_mutually_exclusive_group()
    target.add_argument("--post-lift-offset-mm", nargs=3, type=float, metavar=("DX", "DY", "DZ"),
                        help="Displace the lifted object's origin in world axes")
    target.add_argument("--post-lift-above-m", nargs=3, type=float, metavar=("X", "Y", "Z"),
                        help="World reference point below the desired hover location")
    group.add_argument("--post-lift-rise-mm", nargs=2, type=float, metavar=("MIN", "MAX"),
                       help="Nominal lift range for random/above motion (default 100 250)")
    group.add_argument("--post-lift-rotation-candidates", type=int,
                       help="SO(3) samples for the wrist reach screen (default 8, one IK rollout)")
    group.add_argument("--post-lift-height-mm", type=float,
                       help="Minimum gap above a settled object (default 50) or exact height above a point (100)")
    group.add_argument("--post-lift-max-height-mm", type=float,
                       help="Maximum gap above a settled object (default 150)")
    group.add_argument("--post-lift-radius-mm", type=float,
                       help="Final horizontal tolerance for above and mink in mm (default 15)")
    group.add_argument("--post-lift-clearance-mm", type=float,
                       help="Vertical buffer while passing over tabletop obstacles (default 20)")


def options(args):
    values = {k.removeprefix("post_lift_"): v for k, v in vars(args).items()
              if k.startswith("post_lift_") and v is not None}
    if args.post_lift == "none":
        if values:
            raise ValueError("Post-lift options require --post-lift mink, random or above")
        return None
    if args.closure != "s":
        raise ValueError("Post-lift motion requires --closure s")
    if not all(np.isfinite(v).all() for v in values.values()):
        raise ValueError("Post-lift options must be finite")
    if values.setdefault("clearance_mm", 20.) < 0:
        raise ValueError("Post-lift clearance must be nonnegative")
    if args.post_lift in ("random", "above"):
        low, high = values.setdefault("rise_mm", RISE_MM)
        if not 50. <= low <= high:
            raise ValueError("Expected 50 <= minimum rise <= maximum rise in mm")
        if values.setdefault("rotation_candidates", ROTATION_CANDIDATES) < 1:
            raise ValueError("Expected at least one rotation candidate")
    elif "rise_mm" in values or "rotation_candidates" in values:
        raise ValueError("Lift range and rotation candidates require random or above motion")
    if "max_height_mm" in values and args.post_lift != "above":
        raise ValueError("--post-lift-max-height-mm requires --post-lift above")
    if args.post_lift == "random":
        if any(k in values for k in ("above_m", "offset_mm", "height_mm")):
            raise ValueError("--post-lift random samples its own target")
    elif args.post_lift == "above":
        if "above_m" in values or "offset_mm" in values:
            raise ValueError("--post-lift above selects its target from the tabletop")
        values.setdefault("height_mm", 50.)
        if values.setdefault("max_height_mm", MAX_HOVER_MM) <= values["height_mm"]:
            raise ValueError("Maximum hover height must exceed minimum hover height")
    elif "height_mm" in values and "above_m" not in values:
        raise ValueError("--post-lift-height-mm requires --post-lift-above-m")
    if "above_m" in values:
        values.setdefault("height_mm", 100.)
    values.setdefault("radius_mm", 15.)
    if values["radius_mm"] <= 0 or values.get("height_mm", 100.) <= 0:
        raise ValueError("Post-lift radius and hover height must be positive")
    if args.post_lift == "mink":
        values.setdefault("yaw_deg", 0. if "above_m" in values or "offset_mm" in values else 15.)
    if abs(values.get("yaw_deg", 0.)) > 180:
        raise ValueError("Post-lift yaw must be in [-180, 180] degrees")
    if (args.post_lift == "mink" and not values["yaw_deg"] and "height_mm" not in values
            and not np.any(values.get("offset_mm"))):
        raise ValueError("Specify a nonzero post-lift rotation or translation")
    return dict(mode=args.post_lift, profile="C", **values)


def for_source(settings, seed):
    """Sample one lift and a reproducible ordering of endpoint candidates per input."""
    if not settings or settings["mode"] not in ("random", "above"):
        return settings
    spec = dict(settings)
    low, high = spec.get("rise_mm", RISE_MM)
    spec["sampled_lift_mm"] = float(np.random.default_rng([seed, 7]).uniform(low, high))
    count = spec.get("rotation_candidates", ROTATION_CANDIDATES)
    rng = np.random.default_rng([seed, 4])
    if spec["mode"] == "random":
        direction = rng.uniform(-np.pi, np.pi)
        distance = rng.uniform(50., 200.)
        offset = distance * np.array([np.cos(direction), np.sin(direction), 0.])
        spec["offset_mm"] = offset.tolist()

        # Skip the old yaw draw so the remaining XY candidates stay reproducible.
        rng.random()

    if "yaw_deg" not in spec:
        draw = np.random.default_rng([seed, 5]).random()
        translation_only = TRANSLATION_ONLY_PROB[spec["mode"]]
        if draw < translation_only:
            spec["rotvec_deg"] = [0., 0., 0.]
        else:
            # Haar-uniform SO(3). The principal rotation vector gives the shortest path.
            rotations = Rotation.random(count, random_state=np.random.default_rng([seed, 6]))
            vectors = np.rad2deg(rotations.as_rotvec()).tolist()
            spec["rotvec_deg"] = vectors[0]
            spec["alternative_rotvecs_deg"] = vectors[1:]
            if spec["mode"] == "random" and draw < translation_only + RANDOM_ROTATION_ONLY_PROB:
                spec["offset_mm"] = [0., 0., 0.]
                return spec

    if spec["mode"] == "random":
        angles = rng.uniform(-np.pi, np.pi, RANDOM_CANDIDATES - 1)
        lengths = rng.uniform(50., 200., len(angles))
        offsets = np.c_[np.cos(angles), np.sin(angles), np.zeros_like(angles)] * lengths[:, None]
        spec["alternatives_mm"] = offsets.tolist()
    return spec


def destination(origin, spec):
    if "above_m" in spec:
        return np.array(spec["above_m"]) + [0., 0., .001 * spec["height_mm"]]
    return origin + .001 * np.asarray(spec.get("offset_mm", [0., 0., 0.]))


def footprint(env, state, rotvec=None):
    """World XY centre and bottom Z of the rotated held collision mesh."""
    model = env._model
    data = mj.MjData(model)
    data.qpos[:] = state
    mj.mj_fwdPosition(model, data)
    ids = np.flatnonzero((model.geom_bodyid == env._obj_active_bodyid) & (model.geom_contype != 0))
    points = np.concatenate([vertices(model, data, i) for i in ids])
    if rotvec is not None:
        centre = active_pose(env, state)[:3]
        points = Rotation.from_rotvec(rotvec).apply(points - centre) + centre
    return np.r_[(points[:, :2].min(0) + points[:, :2].max(0)) * .5, points[:, 2].min()]


def targets(env, items, state, rotvec, spec, lift):
    """Yield object goals in the original order, with independent height limits."""

    position = active_pose(env, state)[:3]
    origin = position + [0., 0., lift]
    if spec["mode"] == "random":
        for offset in [spec["offset_mm"], *spec.get("alternatives_mm", [])]:
            yield origin + .001 * np.asarray(offset), lift, np.inf, dict(offset_mm=offset)
        return
    if spec["mode"] != "above":
        extra = {"offset_mm": spec["offset_mm"]} if "offset_mm" in spec else {}
        yield destination(origin, spec), lift, None, extra
        return

    held = footprint(env, state, rotvec)
    candidates = []
    for i, item in enumerate(items):
        if item.get("wall"):
            continue
        low, high = np.asarray(item["bounds_m"])
        centre = np.r_[(low[:2] + high[:2]) * .5, high[2] + .001 * spec["height_mm"]]
        candidates.append((np.linalg.norm(centre - held - [0., 0., lift]), i, centre, high[2]))
    if not candidates:
        raise Failure("post_lift_no_target")
    upper = spec.get("max_height_mm", MAX_HOVER_MM)
    width = .001 * (upper - spec["height_mm"])
    # Leave room for tracking error at both ends of the hover band.
    margin = min(.010, .5 * width)
    for _, index, centre, top in sorted(candidates):
        goal = position + centre - held
        minimum = float(goal[2] - position[2])
        ceiling = minimum + width
        rise = min(max(lift, minimum + margin), ceiling - margin)
        info = dict(target_key=items[index]["key"], hover_m=centre.tolist(),
                    target_top_m=float(top), height_mm=spec["height_mm"], max_height_mm=upper)
        yield goal, rise, ceiling, info


def _ramp(scale):
    """Integrated cubic velocity ramps with a cruise phase for long moves.

    Scale is distance / speed limit in seconds. Profile C uses one-second
    ramps, shortened for small moves. Round up to whole control intervals.
    """
    ramp = int(np.ceil(FPS * min(RAMP_SECONDS, np.sqrt(RAMP_SECONDS * scale))))
    # For a short move, stretch both ramps to fill at least half a second.
    ramp = max(ramp, int(np.ceil(FPS * .25)))
    count = max(int(np.ceil(scale * FPS)) + ramp, 2 * ramp)
    i = np.arange(count + 1)
    t = np.minimum(i, count - i)
    u = np.minimum(t / ramp, 1.)
    distance = ramp * u**3 * (1 - .5 * u) + np.maximum(0, t - ramp)
    progress = distance / (count - ramp)
    return np.where(2 * i <= count, progress, 1 - progress)


def _overlap(vertical, transfer, lift, delta, arc):
    """Use the largest overlap within profile C's timing and palm speed limits."""
    count = int(OVERLAP_FRACTION * min(len(vertical) - 1, len(transfer) - 1,
                                      2 * RAMP_SECONDS * FPS))
    # A tilted axis also moves the palm vertically. Bound the combined
    # translation first, then add the arc length in any direction.
    up = lift * np.diff(vertical)
    step = np.diff(transfer)[:count]
    xy = np.linalg.norm(delta[:2]) * step
    dz = delta[2] * step
    while count:
        distance = np.hypot(xy[:count], up[-count:] + dz[:count]) + arc * step[:count]
        if np.all(distance <= PALM_SPEED / FPS + 1e-12):
            break
        count -= 1
    return count


def _profile(obj, transfer, lift, delta, arc, report, required=None):
    """Blend the upward ramp into transfer, keeping each swept interval clear."""
    vertical = _ramp(lift / PALM_SPEED)
    overlap = _overlap(vertical, transfer, lift, delta, arc)
    if required is not None:
        # The lower endpoint of each interval is always its first frame.
        while overlap and np.any(lift * vertical[-overlap - 1:-1] < required[:overlap]):
            overlap -= 1
    start = len(vertical) - 1 - overlap
    progress = np.pad(transfer, (start, 0))
    up = np.pad(vertical, (0, len(progress) - len(vertical)), mode="edge")
    xyz = obj[:3] + up[:, None] * [0., 0., lift] + progress[:, None] * delta
    if report is not None:
        report.update(profile="C", lift_frames=len(vertical) - 1, overlap_frames=overlap,
                      transfer_offset=start, lift_m=lift, adaptive_adjusted=required is not None)
    return progress, xyz


def reference(palm, obj, goal, rotvec, *, lift, report=None, sweep=None, max_end_rise=None):
    """Build a nondecreasing object-height reference, or return None if blocked.

    Random motion has an infinite ceiling. For an explicit goal, shorten
    the initial lift if necessary so the transfer never has to descend.
    """
    delta = goal - obj[:3]
    if max_end_rise is None:
        max_end_rise = float(delta[2])
        lift = min(lift, max_end_rise)
        delta[2] -= lift
    else:
        delta[2] = 0.
    if lift <= 0. or lift > max_end_rise:
        return None
    offset = palm[:3] - obj[:3]
    # The palm follows a circle around the rotation axis through the object.
    arc = np.linalg.norm(np.cross(rotvec, offset))
    length = np.linalg.norm(delta) + arc
    if not np.isfinite(length + lift) or length + lift > 2.:
        raise Failure("post_lift_reach")
    scale = max(length / PALM_SPEED, np.linalg.norm(rotvec) / np.deg2rad(45))
    transfer = _ramp(scale)
    progress, xyz = _profile(obj, transfer, lift, delta, arc, report)
    if sweep is not None:
        required = sweep(transfer)
        if np.any(xyz[-len(transfer):-1, 2] - obj[2] < required):
            peak = float(required.max())
            if peak > max_end_rise:
                return None
            # Use up to 5 mm of spare height to start moving earlier.
            height = min(max_end_rise, max(lift + delta[2], peak + .005))
            delta[2] = 0.
            if height + np.linalg.norm(delta) + arc > 2.:
                raise Failure("post_lift_reach")
            progress, xyz = _profile(obj, transfer, height, delta, arc, report, required)
    if report is not None:
        report["target_m"] = xyz[-1].tolist()
        if "hover_m" in report:
            report["hover_m"][2] += float(xyz[-1, 2] - goal[2])
            report["reference_gap_mm"] = 1000 * (report["hover_m"][2] - report["target_top_m"])
    turn = Rotation.from_rotvec(progress[:, None] * rotvec)
    palm_rot = turn * Rotation.from_quat(np.roll(palm[3:7], -1))
    poses = np.c_[xyz + turn.apply(offset), np.roll(palm_rot.as_quat(), 1, axis=1)]
    return poses, xyz, turn


def _orientations(spec):
    if "yaw_deg" in spec:
        yield [0., 0., spec["yaw_deg"]]
    else:
        yield spec["rotvec_deg"]
        yield from spec.get("alternative_rotvecs_deg", ())


def _rotation_info(degrees, matrix):
    return dict(rotvec_deg=degrees, rotation_deg=float(np.linalg.norm(degrees)),
                tilt_deg=float(np.rad2deg(np.arccos(np.clip(matrix[2, 2], -1., 1.)))),
                yaw_deg=float(np.rad2deg(np.arctan2(matrix[1, 0], matrix[0, 0]))))


def _palm_task():
    return mink.FrameTask(PALM_BODY, "body", position_cost=1., orientation_cost=.2, gain=1.)


def _arm_step(cfg, task, limits, dt):
    """Advance just the arm, keeping the squeeze command and object fixed."""
    try:
        velocity = mink.solve_ik(cfg, [task], dt, solver="daqp", limits=limits,
                                 damping=1e-5, safety_break=True)
    except (mink.NoSolutionFound, mink.NotWithinConfigurationLimits):
        return None
    if not np.isfinite(velocity).all():
        return None
    velocity[7:] = 0.
    cfg.integrate_inplace(velocity, dt)
    return task.compute_error(cfg)


def _preview_checker(env, rollout, state):
    """Reuse a private configuration, resetting to the grasp for each candidate."""
    model = env._model
    start = np.r_[rollout["traj_ctrl_qpos"][-1], state[29:]]
    cfg = mink.Configuration(model, start)
    task = _palm_task()
    limits = [mink.ConfigurationLimit(model, gain=.8)]

    def check(poses):
        cfg.update(start)
        # Include the endpoint, skip the already known squeeze. Each keyframe
        # starts from the preceding solution. No preview commands are executed.
        frames = np.linspace(0, len(poses) - 1, PREVIEW_FRAMES + 1)[1:]
        for i in np.rint(frames).astype(int):
            pose = poses[i]
            task.set_target(mink.SE3.from_rotation_and_translation(mink.SO3(pose[3:]), pose[:3]))
            for _ in range(PREVIEW_ITERATIONS):
                err = _arm_step(cfg, task, limits, 1.)
                if err is None:
                    return False
                if np.linalg.norm(err[:3]) <= .005 and np.linalg.norm(err[3:]) <= np.deg2rad(3.):
                    break
            else:
                return False
        return True

    return check


def select_reference(env, rollout, state, spec, lift, initial, anchors, report):
    """Screen randomly ordered orientations and positions before one IK rollout."""
    if "sampled_lift_mm" in spec:
        report["sampled_lift_mm"] = spec["sampled_lift_mm"]
        lift = .001 * spec["sampled_lift_mm"]
    # G3 arm joints 1, 4 and 6 are the shoulder, elbow and wrist pivots.
    shoulder, elbow, wrist = anchors[[0, 3, 5]]
    span = np.linalg.norm(elbow - shoulder) + np.linalg.norm(wrist - elbow)
    clearance = .001 * spec.get("clearance_mm", 20.)
    screen = spec["mode"] != "mink"

    items = obstacles(env, state)
    obj = active_pose(env, state)

    @cache
    def geometry():
        return transport_height.geometry(env, items, state)

    best = None
    preview = None
    checked = screened = blocked = probes = skips = 0
    for j, degrees in enumerate(_orientations(spec)):
        rotvec = np.deg2rad(degrees)
        matrix = Rotation.from_rotvec(rotvec).as_matrix()
        rotation = _rotation_info(degrees, matrix)
        if j == 0:
            report.update(rotation)
        offset = matrix @ (wrist - obj[:3])
        candidates = targets(env, items, state, rotvec, spec, lift)
        for i, (goal, rise, ceiling, info) in enumerate(candidates):
            xy = float(np.linalg.norm(goal[:2] - obj[:2]))
            in_place = xy < 1e-9
            if spec["mode"] == "above" and (in_place or xy > .350):
                continue
            checked += 1
            if screen:
                # Reject before computing the 3D sweep only if even the closest
                # possible final wrist height is out of reach. Obstacles may
                # raise a nominal goal towards the shoulder.
                arm = goal + offset - shoulder
                z = obj[2] + offset[2] - shoulder[2]
                arm[2] = np.clip(0., z + rise, z + ceiling)
                if np.linalg.norm(arm) > MAX_REACH * span:
                    screened += 1
                    continue
            info["nominal_lift_m"] = rise
            sweep = transport_height.corridor(geometry, obj, goal, rotvec, clearance, info)
            path = reference(initial, obj, goal, rotvec, lift=rise, report=info,
                             sweep=sweep, max_end_rise=ceiling)
            if path is None:
                blocked += 1
                continue
            if not screen:
                report.update(info)
                return path
            reach = float(np.linalg.norm(path[1][-1] + offset - shoulder) / span)
            if reach > MAX_REACH:
                continue
            # Prefer relaxed reach, then typical distances. Keep the first tie
            # in the seeded order, without favouring small rotation angles.
            rank = (reach > PREFERRED_REACH, spec["mode"] == "above" and not .100 <= xy <= .250)
            if best is None or rank < best[0]:
                if preview is None:
                    preview = _preview_checker(env, rollout, state)
                probes += 1
                if not preview(path[0]):
                    skips += 1
                    continue
                motion = "translation" if not np.any(rotvec) else "rotation" if in_place else "combined"
                info.update(rotation, rotation_index=j, reach_ratio=reach, candidate_index=i,
                            distance_mm=xy * 1000, motion_type=motion)
                best = rank, info, path
                if not any(rank):
                    break
        if best is not None and not any(best[0]):
            break
    report.update(reach_checked=checked, reach_pruned=screened, rotations_checked=j + 1,
                  clearance_pruned=blocked, probes=probes, skips=skips)
    if best is None:
        if skips:
            raise Failure("post_lift_preview")
        if blocked and blocked + screened == checked:
            raise Failure("post_lift_clearance")
        raise Failure("post_lift_arm_reach" if checked else "post_lift_distance")
    report.update(best[1])
    return best[2]


def track(env, rollout, spec, report, *, lift):
    """Use one continuous IK configuration. Only the seven arm commands can change."""
    model = env._model
    command = rollout["traj_ctrl_qpos"][-1]
    state = rollout["traj_state_qpos"][-1]
    palm = model.body(PALM_BODY)
    # The squeeze command can be far from measured finger positions under load.
    # Preserve that preload, and start the arm exactly at its last setpoint.
    cfg = mink.Configuration(model, np.r_[command, state[29:]])
    initial = np.r_[cfg.data.xpos[palm.id], cfg.data.xquat[palm.id]]
    poses, xyz, turn = select_reference(env, rollout, state, spec, lift, initial, cfg.data.xanchor, report)
    task = _palm_task()
    speeds = {model.joint(i).name: 2. for i in range(7)}
    # Taper joint motion earlier near the stops to avoid abrupt changes in
    # joint velocity when the active constraints in the IK solver change.
    limits = [mink.ConfigurationLimit(model, gain=.18),
              mink.VelocityLimit(model, speeds)]
    q = np.tile(command, (len(poses), 1))
    for i, pose in enumerate(poses[1:], 1):
        task.set_target(mink.SE3.from_rotation_and_translation(mink.SO3(pose[3:]), pose[:3]))
        err = _arm_step(cfg, task, limits, 1 / FPS)
        if err is None:
            raise Failure("post_lift_ik")
        q[i, :7] = cfg.q[:7]
        if np.linalg.norm(err[:3]) > .001 or np.linalg.norm(err[3:]) > np.deg2rad(.5):
            raise Failure("post_lift_tracking")
    speed = np.diff(q[:, :7], axis=0) * FPS
    # Include the boundaries with the stationary squeeze and final hold.
    acceleration = np.diff(speed, axis=0, prepend=0., append=0.) * FPS
    if report is not None:
        report.update(max_arm_rad_s=float(abs(speed).max()),
                      max_arm_rad_s2=float(abs(acceleration).max()))
    if abs(speed).max() > 2.00001 or abs(acceleration).max() > 8.:
        raise Failure("post_lift_speed")
    return q, xyz, turn


def extend(env, rollout, spec, report, *, lift):
    """Continue in the same simulator with its velocities, contact state and load."""
    state = rollout["traj_state_qpos"][-1]
    if not np.array_equal(state, env._data.qpos):
        raise Failure("post_lift_state")
    report.update(mode=spec["mode"], start_frame=len(rollout["traj_state_qpos"]), radius_mm=spec["radius_mm"])
    q, xyz, turn = track(env, rollout, spec, report, lift=lift)
    hold = round(.3 * FPS)
    report.update(move_frames=len(q) - 1, hold_frames=hold)
    q = np.vstack([q, np.tile(q[-1], (hold, 1))])
    n = len(q) - 1
    cfg = env._cfg
    states, controls = env.run_trajectory(q, ["joint_angle"] * n, [np.array([0., 0., -1.])] * n,
                                          cfg.ctrl_step, cfg.ctrl_substep)
    if not np.isfinite(states).all() or not np.isfinite(controls).all():
        raise Failure("post_lift_sim")
    # Compare the physical object to its reference including the entire final hold.
    idx = np.minimum(np.arange(1, n + 1), len(xyz) - 1)
    error = active_pose(env, states)[:, :3] - xyz[idx]
    desired = turn[idx] * Rotation.from_quat(np.roll(active_pose(env, state)[3:], -1))
    measured = Rotation.from_quat(np.roll(active_pose(env, states)[:, 3:], -1, axis=1))
    angles = np.rad2deg((desired.inv() * measured).magnitude())
    end_error = error[-1]
    z_ok = abs(end_error[2]) <= .010
    if "hover_m" in report:
        actual = footprint(env, states[-1])
        # Neighbours can move during physics, so verify the final measured gap.
        if states.shape[1] > 36:
            item = next(x for x in obstacles(env, states[-1]) if x["key"] == report["target_key"])
            lo, hi = item["bounds_m"]
            report["hover_m"][:2] = ((lo[:2] + hi[:2]) * .5).tolist()
            report["target_top_m"] = float(hi[2])
        end_error = actual - report["hover_m"]
        gap = float(1000 * (actual[2] - report["target_top_m"]))
        report["actual_gap_mm"] = gap
        z_ok = report["height_mm"] - 1e-7 <= gap <= report["max_height_mm"] + 1e-7
    actual_turn = measured[-1] * Rotation.from_quat(np.roll(active_pose(env, state)[3:], -1)).inv()
    report.update(actual_rotation_deg=float(np.rad2deg(actual_turn.magnitude())),
                  actual_tilt_deg=float(np.rad2deg(np.arccos(np.clip(actual_turn.as_matrix()[2, 2], -1., 1.)))),
                  xy_error_mm=float(1000 * np.linalg.norm(end_error[:2])),
                  z_error_mm=float(1000 * abs(end_error[2])), rotation_error_deg=float(angles[-1]),
                  max_error_mm=float(1000 * np.linalg.norm(error, axis=1).max()),
                  max_rotation_deg=float(angles.max()))
    if active_pose(env, states)[:, 2].max() - active_pose(env, state)[2] < .05:
        raise Failure("post_lift_height")
    slip = np.flatnonzero((np.linalg.norm(error, axis=1) > .020) | (angles > 10))
    if slip.size:
        report["first_slip_s"] = (int(slip[0]) + 1) / FPS
        raise Failure("post_lift_slip")
    # The tracking check above includes the last hold frame for every mode.
    # Only explicit Mink goals also require a precise final orientation.
    if spec["mode"] != "random":
        if report["xy_error_mm"] > spec["radius_mm"] or not z_ok:
            raise Failure("post_lift_goal")
        if spec["mode"] == "mink" and report["rotation_error_deg"] > 5:
            raise Failure("post_lift_goal")
    rollout["traj_state_qpos"] = np.vstack([rollout["traj_state_qpos"], states])
    rollout["traj_ctrl_qpos"] = np.vstack([rollout["traj_ctrl_qpos"], controls])
    rollout["post_lift"] = report
