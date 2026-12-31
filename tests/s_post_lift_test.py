"""Transport geometry, release gating and tabletop layout invariants."""

import argparse
from io import BytesIO
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
from scipy.spatial.transform import Rotation

from cpu_g3 import FPS, Failure
from g3_s import post_lift, transport_height
from g3_s.scheduler import dispatch


def settings(*argv):
    parser = argparse.ArgumentParser()
    post_lift.add_arguments(parser)
    args = parser.parse_args(argv)
    args.closure = "s"
    return args, post_lift.options(args)


class TransportTest(TestCase):
    def test_modes_and_units(self):
        self.assertIsNone(settings()[1])
        mink = settings("--post-lift", "mink")[1]
        self.assertEqual((mink["yaw_deg"], mink["profile"]), (15., "C"))
        args, spec = settings("--post-lift", "above")
        self.assertEqual((spec["height_mm"], spec["max_height_mm"]), (50., 150.))
        self.assertEqual(spec["profile"], "C")
        self.assertNotIn("transition", spec)
        with patch("sys.stderr"), self.assertRaises(SystemExit):
            settings("--post-lift", "above", "--post-lift-transition", "stop")
        _, spec = settings("--post-lift", "mink", "--post-lift-offset-mm", "-50", "0", "0")
        self.assertEqual(spec["yaw_deg"], 0.)
        np.testing.assert_allclose(post_lift.destination(np.ones(3), spec), [.95, 1., 1.])
        _, spec = settings("--post-lift", "mink", "--post-lift-above-m", ".5", ".4", ".7")
        np.testing.assert_allclose(post_lift.destination(np.ones(3), spec), [.5, .4, .8])
        for argv in [
            ("--post-lift", "random", "--post-lift-rise-mm", "49", "150"),
            ("--post-lift", "above", "--post-lift-rise-mm", "200", "130"),
            ("--post-lift", "random", "--post-lift-rotation-candidates", "0"),
            ("--post-lift", "mink", "--post-lift-rise-mm", "100", "150"),
            ("--post-lift", "above", "--post-lift-offset-mm", "1", "2", "3"),
            ("--post-lift", "above", "--post-lift-max-height-mm", "45"),
            ("--post-lift", "above", "--post-lift-max-height-mm", "50"),
            ("--post-lift", "random", "--post-lift-max-height-mm", "150"),
            ("--post-lift", "mink", "--post-lift-max-height-mm", "150"),
            ("--post-lift-yaw-deg", "10"),
            ("--post-lift", "mink", "--post-lift-yaw-deg", "nan"),
            ("--post-lift", "mink", "--post-lift-radius-mm", "-2"),
            ("--post-lift", "mink", "--post-lift-clearance-mm", "-1"),
            ("--post-lift", "random", "--post-lift-offset-mm", "10", "10", "0"),
        ]:
            with self.subTest(argv=argv), self.assertRaises(ValueError):
                settings(*argv)

    def test_seeded_random_motion_is_independent_of_the_attempt(self):
        _, spec = settings("--post-lift", "random")
        a = post_lift.for_source(spec, 123)
        self.assertEqual(a, post_lift.for_source(spec, 123))
        self.assertNotEqual(a, post_lift.for_source(spec, 124))
        self.assertNotIn("offset_mm", spec)
        self.assertTrue(50 <= np.linalg.norm(a["offset_mm"]) <= 200)
        self.assertEqual(a["offset_mm"][2], 0.)
        for offset in a["alternatives_mm"]:
            self.assertTrue(50 <= np.linalg.norm(offset) <= 200)
            self.assertEqual(offset[2], 0.)
        self.assertLessEqual(np.linalg.norm(a["rotvec_deg"]), 180.)
        self.assertEqual(a["clearance_mm"], 20.)
        _, fixed = settings("--post-lift", "random", "--post-lift-yaw-deg", "0")
        self.assertEqual(post_lift.for_source(fixed, 123)["yaw_deg"], 0.)

    def test_lift_and_rotations_use_separate_reproducible_samples(self):
        for mode in ("random", "above"):
            spec = settings("--post-lift", mode)[1]
            default = post_lift.for_source(spec, 123)
            single = post_lift.for_source(dict(spec, rotation_candidates=1), 123)
            heights = [post_lift.for_source(spec, i)["sampled_lift_mm"] for i in range(100)]
            self.assertTrue(100. <= min(heights) < 115. and 235. < max(heights) <= 250.)
            self.assertEqual(single["sampled_lift_mm"], default["sampled_lift_mm"])
            self.assertEqual(single["rotvec_deg"], default["rotvec_deg"])
            self.assertEqual(single.get("alternatives_mm"), default.get("alternatives_mm"))
            self.assertEqual(len(list(post_lift._orientations(default))), 8)
            self.assertEqual(len(list(post_lift._orientations(single))), 1)
            self.assertEqual(list(post_lift._orientations(post_lift.for_source(spec, 7))), [[0., 0., 0.]])
            fixed = settings("--post-lift", mode, "--post-lift-rise-mm", "155", "155",
                             "--post-lift-yaw-deg", "-30")[1]
            fixed = post_lift.for_source(fixed, 123)
            self.assertEqual(fixed["sampled_lift_mm"], 155.)
            self.assertEqual(list(post_lift._orientations(fixed)), [[0., 0., -30.]])

    def test_so3_is_seeded_isotropic_and_includes_large_tilts(self):
        for mode in ("random", "above"):
            spec = settings("--post-lift", mode)[1]
            self.assertNotIn("yaw_deg", spec)
            samples = [post_lift.for_source(spec, i) for i in range(1000)]
            self.assertEqual(samples[123], post_lift.for_source(spec, 123))
            self.assertNotIn("yaw_deg", spec)
            vectors = np.array([a["rotvec_deg"] for a in samples])
            angle = np.linalg.norm(vectors, axis=1)
            self.assertTrue(np.all(angle <= 180.))
            self.assertAlmostEqual((angle == 0.).mean(), .10 if mode == "random" else .30, delta=.04)
            rotations = Rotation.from_rotvec(np.deg2rad(vectors[angle > 0.]))
            # Haar rotations take each basis vector uniformly over the sphere.
            axes = rotations.as_matrix()
            np.testing.assert_allclose(axes.mean(axis=0), 0., atol=.08)
            np.testing.assert_allclose((axes**2).mean(axis=0), 1. / 3., atol=.06)
            self.assertTrue(.76 < (rotations.magnitude() > np.pi / 2).mean() < .88)
            self.assertTrue(.44 < (axes[:, 2, 2] < 0.).mean() < .56)
            if mode == "random":
                turns = [a for a in samples if not any(a["offset_mm"])]
                self.assertAlmostEqual(len(turns) / len(samples), .20, delta=.04)
                self.assertTrue(all(any(a["rotvec_deg"]) and not a.get("alternatives_mm") for a in turns))

    def test_explicit_yaw_overrides_both_pure_motion_draws(self):
        for mode in ("random", "above"):
            for yaw in (0., -3., 25.):
                spec = settings("--post-lift", mode, "--post-lift-yaw-deg", str(yaw))[1]
                for seed in (7, 4, 123):
                    sample = post_lift.for_source(spec, seed)
                    self.assertEqual(sample["yaw_deg"], yaw)
                    self.assertNotIn("rotvec_deg", sample)
                    if mode == "random":
                        self.assertGreaterEqual(np.linalg.norm(sample["offset_mm"]), 50.)

    def test_combined_uses_same_progress_for_translation_and_so3(self):
        start = np.array([.5, .2, .9, 1., 0., 0., 0.])
        palm = start.copy()
        palm[:3] += [.02, .04, .12]
        palm[3:] = np.roll(Rotation.from_euler("x", .6).as_quat(), 1)
        rotvec = np.deg2rad([-100., 95., 80.])
        for sweep in (None, lambda p: np.full(len(p) - 1, .175)):
            poses, xyz, turn = post_lift.reference(
                palm, start, start[:3] + [.18, 0., .1], rotvec, lift=.1,
                max_end_rise=np.inf, sweep=sweep)
            fraction = (xyz[:, 0] - start[0]) / .18
            np.testing.assert_allclose(turn.as_rotvec(), fraction[:, None] * rotvec, atol=1e-12)
            np.testing.assert_allclose(poses[:, :3], xyz + turn.apply(palm[:3] - start[:3]))
            world = Rotation.from_quat(np.roll(poses[:, 3:], -1, axis=1))
            np.testing.assert_allclose((world * world[0].inv()).as_rotvec(), turn.as_rotvec(), atol=1e-12)
            np.testing.assert_allclose(turn[-1].as_rotvec(), rotvec)
            speed = np.linalg.norm(np.diff(poses[:, :3], axis=0), axis=1) * FPS
            self.assertLessEqual(speed.max(), post_lift.PALM_SPEED + 1e-9)
            self.assertLessEqual(np.diff(turn.magnitude()).max() * FPS, np.deg2rad(45) + 1e-9)

    def test_sweep_accounts_for_tilt_between_frames(self):
        # A finger offset from the pivot dips 120 mm halfway through a half-turn.
        boxes = np.array([[.12, 0., 0.]]), np.zeros((1, 3, 3))
        bounds = np.array([[[-.01, -.01, .6], [.01, .01, .72]]])
        p = np.linspace(0., 1., 100)
        need, i = transport_height.required_rise(
            boxes, bounds, np.array([0., 0., .7]), np.zeros(2), [0., np.pi, 0.], p, .02)
        self.assertEqual(i, 0)
        self.assertTrue(.16 <= need.max() < .163)
        self.assertEqual((need[0], need[-1]), (0., 0.))

    def test_sweep_includes_rotation_and_thin_obstacles_between_frames(self):
        boxes = np.array([[.12, 0., 0.]]), np.zeros((1, 3, 3))
        bounds = np.array([[[.084, .084, .7], [.086, .086, .8]],
                           [[.4, .4, .7], [.5, .5, 1.2]]])
        need, i = transport_height.required_rise(
            boxes, bounds, [0., 0., .7], np.zeros(2), [0., 0., np.pi/2], np.linspace(0, 1, 31), .02)
        self.assertEqual(i, 0)
        self.assertAlmostEqual(need.max(), .12)
        self.assertEqual((need[0], need[-1]), (0., 0.))
        boxes = np.zeros((1, 3)), np.zeros((1, 3, 3))
        need, _ = transport_height.required_rise(
            boxes, bounds, [0., 0., .7], np.array([.2, .2]), np.zeros(3), np.array([0., 1.]), .02)
        self.assertAlmostEqual(need[0], .12)

    def test_adaptive_lift_clears_the_entire_crossing_and_keeps_goal(self):
        obj = np.array([.5, -.3, .7, 1., 0., 0., 0.])
        palm = obj.copy()
        palm[0] += .08
        for height, end in ((.095, .10), (.18, .20)):
            goal = obj[:3] + [.2, .0, end]
            report = {}

            def obstacle(p):
                # Starts immediately beside the grasp, ends close to the goal.
                return np.where(p[:-1] < .90, height, 0.)

            poses, xyz, turn = post_lift.reference(
                palm, obj, goal, [0., 0., .3], lift=.1, report=report, sweep=obstacle)
            self.assertTrue(report["adaptive_adjusted"])
            self.assertGreaterEqual(report["lift_m"], height)
            start = report["transfer_offset"]
            rise = xyz[start:, 2] - obj[2]
            required = obstacle((xyz[start:, 0] - obj[0]) / .2)
            self.assertTrue(np.all(np.diff(xyz[:, 2]) >= 0))
            self.assertTrue(np.all(rise[:-1] + 1e-10 >= required))
            self.assertAlmostEqual(turn[-1].as_rotvec()[2], .3)
            np.testing.assert_allclose(xyz[-1], goal)
            self.assertLessEqual(np.linalg.norm(np.diff(poses[:, :3], axis=0), axis=1).max()
                                 * FPS, .125 + 1e-9)

    def test_unobstructed_c_motion_is_unchanged(self):
        obj = np.array([.5, -.3, .7, 1., 0., 0., 0.])
        goal = obj[:3] + [.15, -.1, .1]
        base = post_lift.reference(obj, obj, goal, [0., 0., -.2], lift=.1)
        report = {}
        new = post_lift.reference(obj, obj, goal, [0., 0., -.2], lift=.1, report=report,
                                  sweep=lambda p: np.zeros(len(p) - 1))
        self.assertFalse(report["adaptive_adjusted"])
        np.testing.assert_array_equal(base[0], new[0])

    def test_flexible_end_keeps_crossing_height_until_hover_ceiling(self):
        obj = np.array([.5, -.3, .7, 1., 0., 0., 0.])
        goal = obj[:3] + [.2, .0, .08]
        # A 30 mm tall target gives a 180 mm ceiling relative to the grasp.
        for obstacle, ceiling, end in [(0., .18, .10), (.14, .18, .145),
                                       (.178, .18, .18), (.22, np.inf, .225)]:
            with self.subTest(obstacle=obstacle, ceiling=ceiling):
                report = dict(hover_m=goal.tolist(), target_top_m=.73) if np.isfinite(ceiling) else {}
                poses, xyz, _ = post_lift.reference(
                    obj, obj, goal, [0., 0., .25], lift=.1, max_end_rise=ceiling, report=report,
                    sweep=lambda p: np.where(p[:-1] < .7, obstacle, 0.))
                np.testing.assert_allclose(xyz[-1, :2], goal[:2])
                self.assertAlmostEqual(xyz[-1, 2] - obj[2], end)
                np.testing.assert_allclose(report["target_m"], xyz[-1])
                if np.isfinite(ceiling):
                    self.assertAlmostEqual(report["reference_gap_mm"], 1000 * (end - .03))
                self.assertTrue(np.all(np.diff(xyz[:, 2]) >= 0))
                self.assertLessEqual(np.linalg.norm(np.diff(poses[:, :3], axis=0), axis=1).max()
                                     * FPS, .125 + 1e-9)

    def test_no_fallback_when_explicit_goal_requires_descent(self):
        obj = np.array([.5, -.3, .7, 1., 0., 0., 0.])
        for dz in (-.02, 0.):
            goal = obj[:3] + [.2, 0., dz]
            self.assertIsNone(post_lift.reference(obj, obj, goal, np.zeros(3), lift=.1))

    def test_object_pivot_and_rest_to_rest(self):
        obj = np.array([.6, -.5, .8, 1, 0, 0, 0])
        palm = obj.copy()
        palm[0] += .1
        goal = obj[:3] + [0., .1, .08]
        poses, xyz, turn = post_lift.reference(palm, obj, goal, [0., 0., np.pi / 2], lift=.1)
        self.assertTrue(np.all(np.diff(xyz[:, 2]) >= 0))
        np.testing.assert_allclose(poses[0], palm)
        np.testing.assert_allclose(xyz[-1], goal)
        np.testing.assert_allclose(poses[-1, :3], goal + [0., .1, 0.])
        np.testing.assert_allclose(turn.inv().apply(poses[:, :3] - xyz),
                                   np.tile([.1, 0., 0.], (len(xyz), 1)), atol=1e-12)
        speed = np.linalg.norm(np.diff(poses[:, :3], axis=0), axis=1) * FPS
        self.assertLessEqual(speed.max(), .125)
        self.assertLess(max(speed[0], speed[-1]), .001)
        self.assertLessEqual(np.diff(turn.magnitude()).max() * FPS, np.deg2rad(45))

    def test_c_timing_and_combined_palm_speed(self):
        obj = np.array([0., 0., 0., 1., 0., 0., 0.])
        report = {}
        poses, _, _ = post_lift.reference(obj, obj, np.array([.18, 0., .1]), np.zeros(3),
                                           lift=.1, report=report)
        self.assertEqual(report["profile"], "C")
        self.assertEqual((report["lift_frames"], report["overlap_frames"],
                          report["transfer_offset"]), (54, 31, 23))
        self.assertEqual(len(poses) - 1, 97)

        # A vertical offset adds velocity along the lift axis. Full overlap
        # would exceed the speed limit even though each ramp alone obeys it.
        goal = np.array([0., 0., .375])
        poses, _, _ = post_lift.reference(obj, obj, goal, [0., 0., 0.], lift=.125, report=report)
        np.testing.assert_allclose(poses[-1, :3], goal)
        self.assertEqual(report["overlap_frames"], FPS)
        self.assertLessEqual(np.diff(poses[:, 2]).max() * FPS, .125 + 1e-9)

    def test_blended_lift_turns_without_stopping_or_changing_the_pivot(self):
        obj = np.array([.6, -.5, .8, 1, 0, 0, 0])
        palm = obj.copy()
        palm[0] += .08
        for dy, yaw in [(.18, 0.), (.05, np.pi / 3), (0., -.1), (.002, 0.)]:
            with self.subTest(dy=dy, yaw=yaw):
                report = {}
                goal = obj[:3] + [0., dy, .1]
                poses, xyz, turn = post_lift.reference(palm, obj, goal, [0., 0., yaw], lift=.1, report=report)
                start, end = report["transfer_offset"], report["lift_frames"]
                self.assertGreater(end, start)
                self.assertEqual(end - start, report["overlap_frames"])
                np.testing.assert_allclose(xyz[:start + 1, 1], obj[1])
                np.testing.assert_allclose(xyz[end:, 2], goal[2])
                np.testing.assert_allclose(xyz[-1], goal)
                np.testing.assert_allclose(poses[0], palm)
                np.testing.assert_allclose(turn.inv().apply(poses[:, :3] - xyz),
                                           np.tile([.08, 0., 0.], (len(xyz), 1)), atol=1e-12)
                self.assertAlmostEqual(turn[-1].as_rotvec()[2], yaw)
                speed = np.linalg.norm(np.diff(poses[:, :3], axis=0), axis=1) * FPS
                self.assertLessEqual(speed.max(), .125 + 1e-9)
                self.assertLess(max(speed[0], speed[-1]), .001)
                self.assertGreater(min(speed[start:end]), .05 if dy > .1 else 0.)
                self.assertLessEqual(np.diff(turn.magnitude()).max() * FPS, np.deg2rad(45) + 1e-9)

    def test_short_transfer_has_a_smooth_rest_and_never_overshoots(self):
        for scale in [0., .005, .1, .5, 1., 4.]:
            p = post_lift._ramp(scale)
            self.assertEqual((p[0], p[-1]), (0., 1.))
            np.testing.assert_allclose(p + p[::-1], 1.)
            self.assertTrue(np.all(np.diff(p) > 0.))
            self.assertLessEqual(np.diff(p).max() * FPS * scale, 1. + 1e-9)

    def test_above_compensates_for_held_bottom_and_selects_nearest(self):
        state = np.zeros(36)
        state[29:32] = [.5, -.4, .9]
        items = [dict(bounds_m=[[x, -.5, .7], [x + .1, -.4, .8]]) for x in (.9, .55)]
        rec = [dict(x, key=f"obj{i}") for i, x in enumerate(items)]
        with patch.object(post_lift, "footprint", return_value=np.array([.52, -.4, .86])):
            spec = settings("--post-lift", "above", "--post-lift-yaw-deg", "0")[1]
            goal, _, _, report = next(post_lift.targets(None, rec, state, np.zeros(3), spec, .1))
        self.assertEqual(report["target_key"], "obj1")
        np.testing.assert_allclose(goal, [.58, -.45, .89])

    def select(self, spec, items=(), sweep=None, preview=None):
        if preview is None:
            preview = Mock(return_value=True)
        start = np.r_[np.zeros(29), .5, 0., 1., 1., 0., 0., 0.]
        # Two 250 mm links, 400 mm from shoulder to wrist. Object 100 mm ahead.
        anchors = np.zeros((7, 3))
        anchors[[0, 3, 5]] = [[0., 0., 1.], [.2, .15, 1.], [.4, 0., 1.]]
        rec = [dict(x, key=f"obj{i}") for i, x in enumerate(items)]
        info = {}
        with (patch.object(post_lift, "footprint", return_value=start[29:32]),
              patch.object(post_lift, "obstacles", return_value=rec),
              patch.object(transport_height, "corridor", return_value=sweep),
              patch.object(post_lift, "_preview_checker", return_value=preview)):
            post_lift.select_reference(None, rec, start, spec, .1, start[29:], anchors, info)
        return info

    def test_preview_rejects_a_pose_before_trying_the_next_in_both_modes(self):
        items = [dict(bounds_m=[[.31, -.01, .90], [.33, .01, 1.]])]
        for mode in ("random", "above"):
            with self.subTest(mode=mode):
                spec = dict(mode=mode, height_mm=50., offset_mm=[-100., 0., 0.],
                            rotvec_deg=[0., 0., 0.], alternative_rotvecs_deg=[[90., 0., 0.]])
                preview = Mock(side_effect=[False, True])
                report = self.select(spec, items, preview=preview)
                self.assertEqual((report["probes"], report["skips"]), (2, 1))
                self.assertEqual(report["rotation_index"], 1)
                self.assertEqual(report["rotvec_deg"], [90., 0., 0.])
                with self.assertRaisesRegex(Failure, "post_lift_preview"):
                    self.select(spec, items, preview=Mock(return_value=False))

    def test_preview_keeps_valid_candidate_if_preferred_one_fails(self):
        spec = dict(mode="random", yaw_deg=0., offset_mm=[50., 0., 0.],
                    alternatives_mm=[[-100., 0., 0.]])
        report = self.select(spec, preview=Mock(side_effect=[True, False]))
        self.assertEqual(report["candidate_index"], 0)
        self.assertEqual((report["probes"], report["skips"]), (2, 1))

    def test_preview_skips_explicit_and_unreachable_targets(self):
        preview = Mock(return_value=False)
        spec = dict(mode="mink", yaw_deg=0., offset_mm=[100., 0., 0.])
        self.select(spec, preview=preview)
        with self.assertRaisesRegex(Failure, "post_lift_arm_reach"):
            self.select(dict(spec, mode="random"), preview=preview)
        preview.assert_not_called()

    def test_preview_includes_endpoint_resets_between_candidates_and_limits_iterations(self):
        poses = np.tile([0., 0., 0., 1., 0., 0., 0.], (17, 1))
        poses[:, 0] = np.arange(17)
        command = np.arange(29.)
        state = np.arange(36.) + 1
        with (patch.object(post_lift.mink, "Configuration") as config,
              patch.object(post_lift.mink, "ConfigurationLimit"),
              patch.object(post_lift, "_palm_task") as task,
              patch.object(post_lift, "_arm_step", return_value=np.zeros(6)) as step):
            check = post_lift._preview_checker(Mock(), dict(traj_ctrl_qpos=command[None]), state)
            self.assertTrue(check(poses))
            targets = task.return_value.set_target.call_args_list
            np.testing.assert_array_equal([c.args[0].translation()[0] for c in targets], np.arange(2, 17, 2))
            self.assertEqual(step.call_count, 8)
            for error, iterations in (([.006, 0., 0., 0., 0., 0.], 4),
                                      ([0., 0., 0., 0., 0., np.deg2rad(3.1)], 4), (None, 1)):
                step.reset_mock()
                step.return_value = error
                self.assertFalse(check(poses))
                self.assertEqual(step.call_count, iterations)
            updates = config.return_value.update.call_args_list
            self.assertEqual(len(updates), 4)
            for call in updates:
                np.testing.assert_array_equal(call.args[0], np.r_[command, state[29:]])

    def test_unreachable_rotation_pruned_before_sweep_and_selected_pose_reported(self):
        for mode in ("random", "above"):
            spec = dict(mode=mode, height_mm=50., offset_mm=[30., 0., 0.],
                        rotvec_deg=[0., 0., 180.], alternative_rotvecs_deg=[[90., 0., 0.]])
            items = [dict(bounds_m=[[.46, -.01, .90], [.48, .01, 1.]])]
            with patch.object(post_lift, "reference", wraps=post_lift.reference) as ref:
                report = self.select(spec, items)
                self.assertEqual(ref.call_count, 1)
            self.assertEqual(report["rotations_checked"], 2)
            self.assertEqual(report["reach_pruned"], 1)
            self.assertEqual(report["rotation_index"], 1)
            self.assertEqual(report["rotvec_deg"], [90., 0., 0.])
            self.assertAlmostEqual(report["tilt_deg"], 90.)

    def test_above_skips_blocked_candidates_before_ik(self):
        item = dict(bounds_m=[[.31, -.01, .90], [.33, .01, 1.]])
        spec = dict(mode="above", height_mm=50., max_height_mm=150.,
                    sampled_lift_mm=250., yaw_deg=0.)
        report = self.select(spec, [item])
        self.assertEqual(report["sampled_lift_mm"], 250.)
        self.assertAlmostEqual(report["reference_gap_mm"], 140.)

        def sweep(p):
            return np.full(len(p) - 1, .18)

        preview = Mock(return_value=True)
        with self.assertRaisesRegex(Failure, "post_lift_clearance"):
            self.select(spec, [item], sweep=sweep, preview=preview)
        preview.assert_not_called()
        # A taller, more distant target allows a high enough crossing.
        other = dict(bounds_m=[[.16, -.01, .90], [.18, .01, 1.05]])
        report = self.select(spec, [item, other], sweep=sweep, preview=preview)
        self.assertEqual(report["target_key"], "obj1")
        self.assertEqual(report["clearance_pruned"], 1)
        self.assertAlmostEqual(report["reference_gap_mm"], 140.)
        preview.assert_called_once()

    def test_early_reach_bound_allows_an_obstacle_to_improve_reach(self):
        spec = dict(mode="random", rotvec_deg=[0., -90., 0.],
                    offset_mm=[-26., 0., 0.], sampled_lift_mm=50.)
        with self.assertRaisesRegex(Failure, "post_lift_arm_reach"):
            self.select(spec)
        report = self.select(spec, sweep=lambda p: np.full(len(p) - 1, .095))
        self.assertAlmostEqual(report["nominal_lift_m"], .05)
        self.assertAlmostEqual(report["lift_m"], .1)
        self.assertAlmostEqual(report["reach_ratio"], .948)

    def test_above_always_translates_even_within_hover_tolerance(self):
        def item(x):
            return dict(bounds_m=[[x-.01, -.01, .90], [x+.01, .01, 1.]])

        above = settings("--post-lift", "above")[1]
        # Tilt around the wrist-object line to isolate alignment from reach.
        turn = dict(above, rotvec_deg=[90., 0., 0.])
        for spec, motion in [(turn, "combined"), (post_lift.for_source(above, 4), "translation")]:
            with self.subTest(motion=motion):
                with self.assertRaisesRegex(Failure, "post_lift_distance"):
                    self.select(spec, [item(.50)])
                info = self.select(spec, [item(.50), item(.49)])
                self.assertEqual(info["motion_type"], motion)
                self.assertEqual(info["target_key"], "obj1")
                self.assertAlmostEqual(info["distance_mm"], 10.)

    def test_random_can_still_rotate_in_place(self):
        random = settings("--post-lift", "random")[1]
        turn = post_lift.for_source(random, 4)
        turn["rotvec_deg"] = [90., 0., 0.]
        info = self.select(turn)
        self.assertEqual(info["motion_type"], "rotation")
        self.assertEqual(info["distance_mm"], 0.)

    def test_tilt_updates_hover_goal_and_wrist_reach(self):
        # A point 40 mm to the right of the pivot becomes its new lowest point.
        start = np.r_[np.zeros(29), .5, 0., 1., 1., 0., 0., 0.]
        spec = settings("--post-lift", "above")[1]
        rec = [dict(key="obj0", bounds_m=[[.28, -.02, .92], [.32, .02, 1.]])]
        angle = np.array([0., np.pi / 2, 0.])
        bottom = np.array([.5, 0., .96])
        with patch.object(post_lift, "footprint", return_value=bottom) as footprint:
            goal, rise, ceiling, _ = next(post_lift.targets(None, rec, start, angle, spec, .1))
            footprint.assert_called_once_with(None, start, angle)
        np.testing.assert_allclose(goal, [.3, 0., 1.09])
        self.assertAlmostEqual(rise, .1)
        self.assertAlmostEqual(ceiling, .19)

        # Wrist initially 100 mm behind the object. After a Y turn it is above it.
        motion = dict(mode="random", rotvec_deg=[0., 90., 0.], offset_mm=[-100., 0., 0.])
        info = self.select(motion)
        self.assertAlmostEqual(info["reach_ratio"], np.hypot(.4, .2) / .5)
        self.assertAlmostEqual(info["tilt_deg"], 90.)
        self.assertAlmostEqual(info["rotation_deg"], 90.)
        with self.assertRaisesRegex(Failure, "post_lift_arm_reach"):
            self.select(dict(motion, offset_mm=[0., 0., 0.]))

    def test_random_prefers_relaxed_wrist_and_preserves_yaw(self):
        spec = dict(mode="random", yaw_deg=0., offset_mm=[50., 0., 0.],
                    alternatives_mm=[[-100., 0., 0.]])
        info = self.select(spec)
        self.assertEqual(info["candidate_index"], 1)
        self.assertAlmostEqual(info["reach_ratio"], np.hypot(.3, .1) / .5)
        info = self.select(dict(spec, alternatives_mm=[]))
        self.assertTrue(.90 < info["reach_ratio"] <= .95)
        # Rotating around the object changes the wrist position at the same XY.
        with self.assertRaisesRegex(Failure, "post_lift_arm_reach"):
            self.select(dict(spec, yaw_deg=180.))

    def test_reach_includes_adaptive_height_and_exempts_explicit_targets(self):
        spec = dict(mode="random", yaw_deg=0., offset_mm=[50., 0., 0.])

        def sweep(p):
            return np.full(len(p) - 1, .20)

        with self.assertRaisesRegex(Failure, "post_lift_arm_reach"):
            self.select(spec, sweep=sweep)
        explicit = dict(spec, mode="mink")
        with self.assertRaisesRegex(Failure, "post_lift_clearance"):
            self.select(explicit, sweep=sweep)
        info = self.select(dict(explicit, offset_mm=[50., 0., 120.]), sweep=sweep)
        np.testing.assert_allclose(info["target_m"], [.55, 0., 1.22])

    def test_above_skips_nearest_if_out_of_reach(self):
        spec = settings("--post-lift", "above", "--post-lift-yaw-deg", "0")[1]

        def item(x):
            return dict(bounds_m=[[x-.01, -.01, .90], [x+.01, .01, 1.]])

        info = self.select(spec, [item(.62), item(.32)])
        self.assertEqual(info["target_key"], "obj1")
        self.assertAlmostEqual(info["distance_mm"], 180.)
        self.assertAlmostEqual(info["reference_gap_mm"], 100.)
        with self.assertRaisesRegex(Failure, "post_lift_arm_reach"):
            self.select(spec, [item(.62)])
        with self.assertRaisesRegex(Failure, "post_lift_distance"):
            self.select(spec, [item(.14)])
        # Both are relaxed. Prefer 180 mm over 80 mm, but allow 80 mm alone.
        self.assertEqual(self.select(spec, [item(.42), item(.32)])["target_key"], "obj1")
        self.assertEqual(self.select(spec, [item(.42)])["target_key"], "obj0")

    def test_hover_accepts_measured_bottom_gap_inclusive_of_both_limits(self):
        _, spec = settings("--post-lift", "above", "--post-lift-yaw-deg", "0")
        start = np.r_[np.zeros(29), .5, -.4, .9, 1., 0., 0., 0.]
        env = SimpleNamespace(_model=Mock(), _data=SimpleNamespace(qpos=start.copy()),
                              _cfg=SimpleNamespace(ctrl_step=5, ctrl_substep=2))
        item = dict(bounds_m=[[.55, -.45, .7], [.65, -.35, .8]])
        command = np.zeros(29)
        q = np.tile(command, (2, 1))
        xyz = np.array([start[29:32], [.6, -.4, 1.01]])
        states = np.tile(start, (1 + round(.3 * FPS), 1))
        states[:, 29:32] = xyz[-1]
        env.run_trajectory = Mock(return_value=(states, states[:, :29]))

        def track(env, record, spec, report, *, lift):
            _, rise, ceiling, info = next(post_lift.targets(env, [dict(item, key="obj0")], start, np.zeros(3), spec, lift))
            self.assertAlmostEqual(rise, .11)
            self.assertAlmostEqual(ceiling, .20)
            report.update(info)
            return q, xyz, Rotation.identity(2)

        for gap in (49.9, 50., 75., 150., 150.1):
            report = {}
            record = dict(traj_state_qpos=start[None], traj_ctrl_qpos=command[None])
            feet = [np.array([.5, -.4, .75]), np.array([.6, -.4, .8 + gap * .001])]
            with (self.subTest(gap=gap), patch.object(post_lift, "footprint", side_effect=feet),
                  patch.object(post_lift, "track", side_effect=track)):
                if 50. <= gap <= 150.:
                    post_lift.extend(env, record, spec, report, lift=.1)
                else:
                    with self.assertRaisesRegex(Failure, "post_lift_goal"):
                        post_lift.extend(env, record, spec, report, lift=.1)
                self.assertAlmostEqual(report["actual_gap_mm"], gap)

    def test_terminal_errors_and_hold_tracking_by_mode(self):
        start = np.r_[np.zeros(29), .5, -.4, .9, 1., 0., 0., 0.]
        env = SimpleNamespace(_model=Mock(), _data=SimpleNamespace(qpos=start),
                              _cfg=SimpleNamespace(ctrl_step=5, ctrl_substep=2))
        xyz = np.array([start[29:32], [.6, -.4, 1.]])
        track = np.zeros((2, 29)), xyz, Rotation.identity(2)
        for mode, xy_mm, z_mm, angle, failure in [
            ("random", 16., 11., 8., None),
            ("random", 21., 0., 0., "post_lift_slip"),
            ("random", 0., 0., 11., "post_lift_slip"),
            ("above", 14., 0., 8., None),
            ("above", 16., 0., 0., "post_lift_goal"),
            ("above", 0., 0., 11., "post_lift_slip"),
            ("mink", 0., 0., 8., "post_lift_goal"),
            ("mink", 0., 11., 0., "post_lift_goal"),
            ("mink", 16., 0., 0., "post_lift_goal"),
        ]:
            spec = settings("--post-lift", mode)[1]
            record = dict(traj_state_qpos=start[None], traj_ctrl_qpos=start[None, :29])
            states = np.tile(start, (1 + round(.3 * FPS), 1))
            states[:, 29:32] = xyz[-1]
            states[-1, 29:32] += [.001 * xy_mm, 0., .001 * z_mm]
            states[-1, 32:36] = np.roll(Rotation.from_euler("z", angle, degrees=True).as_quat(), 1)
            env.run_trajectory = Mock(return_value=(states, states[:, :29]))
            report = {}
            if mode == "above":
                report.update(hover_m=[.6, -.4, .9], target_top_m=.8, height_mm=50., max_height_mm=150.)
            bottom = states[-1, 29:32] - [0., 0., .1]
            with (self.subTest(mode=mode, xy=xy_mm, z=z_mm, angle=angle),
                  patch.object(post_lift, "track", return_value=track),
                  patch.object(post_lift, "footprint", return_value=bottom)):
                if failure:
                    with self.assertRaisesRegex(Failure, failure):
                        post_lift.extend(env, record, spec, report, lift=.1)
                else:
                    post_lift.extend(env, record, spec, report, lift=.1)
                    self.assertIn("post_lift", record)
                self.assertAlmostEqual(report["rotation_error_deg"], angle)
                self.assertAlmostEqual(report["xy_error_mm"], xy_mm)

    def test_append_control_alignment_and_reject_slip_during_hold(self):
        start = np.r_[np.zeros(29), .5, -.4, .9, 1., 0., 0., 0.]
        command = np.r_[np.zeros(7), np.ones(22)]
        env = SimpleNamespace(_model=Mock(), _data=SimpleNamespace(qpos=start.copy()),
                              _cfg=SimpleNamespace(ctrl_step=5, ctrl_substep=2))
        q = np.tile(command, (3, 1))
        q[:, 0] = [0., .01, .02]
        xyz = np.array([[.5, -.4, .9], [.51, -.4, .95], [.52, -.4, 1.]])
        spec = dict(mode="mink", offset_mm=[20, 0, 0], yaw_deg=0., radius_mm=15.)
        for drop in [False, True]:
            record = dict(traj_state_qpos=start[None], traj_ctrl_qpos=command[None])
            report = {}

            def run(commands, types, forces, step, substep):
                self.assertEqual((step, substep), (5, 2))
                np.testing.assert_array_equal(commands[0], command)
                np.testing.assert_array_equal(commands[:, 7:], 1.)
                self.assertEqual(types, ["joint_angle"] * 11)
                states = np.tile(start, (len(types), 1))
                states[:, 29:32] = xyz[-1]
                states[0, 29:32] = xyz[1]
                if drop:
                    states[-2, 31] -= .05
                return states, commands[1:]

            env.run_trajectory = run
            with patch.object(post_lift, "track", return_value=(q, xyz, Rotation.identity(3))):
                if drop:
                    with self.assertRaisesRegex(Failure, "post_lift_slip"):
                        post_lift.extend(env, record, spec, report, lift=.1)
                    self.assertEqual(len(record["traj_state_qpos"]), 1)
                else:
                    post_lift.extend(env, record, spec, report, lift=.1)
                    self.assertEqual(report["start_frame"], 1)
                    self.assertEqual(record["traj_state_qpos"].shape, (12, 36))
                    self.assertEqual(record["traj_ctrl_qpos"].shape, (12, 29))

    def test_failed_transport_does_not_restart_planning(self):
        for reason in ("post_lift_tracking", "post_lift_clearance", "post_lift_obstacle", "post_lift_slip",
                       "post_lift_arm_reach", "post_lift_distance", "post_lift_preview"):
            choose = Mock(return_value="trajopt")
            rows = dispatch(4, 3, choose, lambda a: a.update(lift=True, failure=reason))
            self.assertEqual(choose.call_count, 1)
            self.assertEqual(rows[0]["failure"], reason)

    def test_blend_restores_squeeze_only_after_independent_lift_passes(self):
        from g3_s import worker

        class Env:
            def __init__(self):
                self._cfg = SimpleNamespace(ctrl_step=5, ctrl_substep=2)
                self._data = SimpleNamespace(qpos=np.zeros(36), velocity=0)

            def step_sim(self, substep):
                # Replace the arrays on every step to model a copied MjData.
                self._data.qpos = self._data.qpos + substep
                self._data.velocity += substep

            def eval_move(self, *, retarget_from_hold):
                self.step_sim(10)
                retarget_from_hold(np.zeros(3))
                self.step_sim(50)

        def evaluate(path, root):
            env = Env()
            env.eval_move(retarget_from_hold=lambda held: held + [0., 0., .1])
            self.assertEqual(env._data.velocity, 60)
            if not passed:
                return False
            out = root / "succ_traj" / path.name
            out.parent.mkdir()
            np.save(out, dict(traj_state_qpos=np.repeat([[10.], [60.]], 36, axis=1),
                              traj_ctrl_qpos=np.repeat([[10.], [60.]], 29, axis=1)))
            return True

        def extend(env, record, motion, report, *, lift):
            self.assertEqual(lift, .1)
            self.assertEqual(env._data.velocity, 10)
            self.assertEqual(report["start_step"], 11)
            self.assertEqual(len(record["traj_ctrl_qpos"]), 1)
            np.testing.assert_array_equal(record["traj_state_qpos"][-1], env._data.qpos)
            env.step_sim(10)
            for key in ("traj_state_qpos", "traj_ctrl_qpos"):
                record[key] = np.vstack([record[key], record[key] * 2])

        for passed in (False, True):
            with (self.subTest(passed=passed), patch.object(worker, "MuJoCo_EvalEnv", Env),
                  patch.object(worker, "evaluate", evaluate),
                  patch.object(post_lift, "extend", side_effect=extend) as transport):
                tape = []
                meta, states, saved = worker.simulate(
                    {}, dict(mode="mink"), before_step=lambda env: tape.append(env._data.velocity))
                self.assertEqual(tape, list(range(60)))
                self.assertEqual(meta["lift"], passed)
                self.assertEqual(transport.call_count, int(passed))
                if passed:
                    rollout = np.load(BytesIO(saved), allow_pickle=True).item()
                    np.testing.assert_array_equal(states[:, 0], np.arange(21))
                    np.testing.assert_array_equal(states[10::10], rollout["traj_state_qpos"])
                else:
                    self.assertIsNone(saved)
