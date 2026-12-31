"""Natural lift failures can produce a recovery but never a normal success."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Queue
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from g3_s import drop, natural, worker
from g3_s.scheduler import Scheduler
from plan_mogen_mixed import summarize


class NaturalTest(TestCase):
    def setUp(self):
        self.source = Path("succ_grasp/example/grasp.npy")
        self.rec = dict(robot_pose=np.zeros((2, 29)), g3_obj_pose=np.zeros((1, 7)), attempt=1)
        self.capture = natural.NaturalCapture(self.source, self.rec, 3)
        self.env = SimpleNamespace(_data=SimpleNamespace(qpos=np.zeros(36), qvel=np.zeros(35)))

    def test_slip_above_squeeze_window_and_snapshot_at_detection(self):
        b, env = self.capture, self.env
        env._data.qpos[31] = .095
        b.observe(env, 10, True, False)
        env._data.qvel[-4] = -.1
        for i in range(11, 18):
            b.observe(env, i, False, False)
        self.assertIsNone(b.event)
        b.observe(env, 18, False, True)
        self.assertEqual(b.event, dict(kind="slip", release=11, detect=18, landing=18))
        self.assertIsNot(b.checkpoint, env._data)
        b.observe(env, 19, False, True)
        self.assertEqual(b.event["detect"], 18)

    def test_miss_requires_clear_hand_and_supported_object(self):
        b, env = self.capture, self.env
        with patch.object(b, "raised_hand", side_effect=[False, True]):
            for i in range(10, 19):
                b.observe(env, i, False, True)
            self.assertIsNone(b.event)
            for i in range(19, 22):
                b.observe(env, i, False, False)
            self.assertIsNone(b.event)
            for i in range(22, 25):
                b.observe(env, i, False, True)
        self.assertEqual(b.event, dict(kind="miss", detect=24))
        b.observe(env, 25, True, True)
        self.assertIsNone(b.event)

    def test_success_transport_failure_and_ambiguous_failure_do_not_branch(self):
        states = np.zeros((18, 36))
        for meta in [dict(lift=True), dict(lift=True, failure="post_lift_table"), dict(lift=False)]:
            with patch.object(worker, "simulate", return_value=(meta, states, None)):
                verdict, _, _ = self.capture.simulate(None)
            self.assertNotIn("natural_event", verdict)
            self.assertIsNone(self.capture.prefix)

    def test_alternative_is_same_scene_different_pose_in_distance_order(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            def save(name, dx, scene="same", hand="sharpa"):
                pose = np.zeros((1, 29))
                pose[0, 3] = 1.
                pose[0, 0] = dx
                path = root / (name + "_grasp.npy")
                np.save(path, dict(scene_path=scene, hand_name=hand,
                                   **{k: pose for k in natural.PHASES}))
                return path
            src = save("A", 0.)
            save("duplicate", 0.)
            save("wrong_scene", .001, scene="other")
            save("wrong_hand", .001, hand="left")
            far = save("B", .04)
            near = save("C", .01)
            self.assertEqual([p for _, p, _, _ in sorted(natural.alternatives(src))], [near, far])

    def test_retry_after_rejection_and_after_branch_keeps_one_continuation(self):
        scheduler = Scheduler.__new__(Scheduler)
        scheduler.args = SimpleNamespace(
            seed=123, init_mode="fixed", post_lift_settings=None, recovery_probability=0.,
            recovery_max_tries=1, draws=1, min_keep=0, max_keep=0, post_lift="none",
            regrasp_mode="natural", regrasp_max_candidates=3,
        )
        scheduler.pool, scheduler.gpu = [], None
        scheduler.free, scheduler.regrasp_slots = Queue(), Queue()
        failed = dict(lift=False, natural_event="miss"), np.zeros((15, 36)), None
        good = dict(sim_ok=True, table_clear=True, approach_key="checked")
        with (ThreadPoolExecutor(1) as planner, ThreadPoolExecutor(1) as evaluator,
              patch.object(worker, "setup", return_value={}),
              patch.object(worker, "candidate", return_value=({}, self.rec)),
              patch.object(drop, "evaluate", return_value=failed) as capture,
              patch.object(worker, "validate", side_effect=[dict(failure="push"), good, good]),
              patch.object(drop, "finish", return_value=dict(file="recovered.npz")) as finish,
              patch.object(worker, "simulate", return_value=(dict(lift=True), [], b"ok")),
              patch.object(worker, "publish", return_value="normal.npy") as publish):
            scheduler.free.put(planner)
            scheduler.regrasp_slots.put(evaluator)
            row = scheduler.process(self.source, Path("out"), 3)
        self.assertEqual(scheduler.regrasp_slots.qsize(), 1)
        self.assertEqual(capture.call_count, 2)
        capture.assert_called_with(self.source, self.rec, None, 3)
        finish.assert_called_once_with(self.source, None, Path("out"), "checked")
        publish.assert_called_once()
        self.assertEqual(row["attempts"][0]["regrasp_rejected"], "push")
        self.assertEqual(row["attempts"][1]["failure"], "lift")
        self.assertEqual(row["file"], "normal.npy")
        self.assertEqual(row["regrasp"]["file"], "recovered.npz")
        self.assertEqual(summarize([row])["accepted"], 1)

    def test_mode_defaults_and_legacy_flag(self):
        import sys
        import plan_mogen_mixed as mixed

        for flags, expected, limit in [
            ([], None, 4),
            (["--regrasp"], "squeeze", 4),
            (["--regrasp-mode", "squeeze"], "squeeze", 4),
            (["--regrasp-mode", "natural"], "natural", 4),
            (["--regrasp", "--regrasp-mode", "natural"], "natural", 4),
            (["--regrasp-mode", "natural", "--regrasp-max-candidates", "10"], "natural", 10),
        ]:
            argv = ["plan_mogen_mixed", "input", "-o", "output", *flags]
            # Stop after parsing, before any file access or worker setup.
            with (self.subTest(flags=flags), patch.object(sys, "argv", argv),
                  patch("g3_s.scheduler.defaults", side_effect=StopIteration) as defaults,
                  self.assertRaises(StopIteration)):
                mixed.main()
            args = defaults.call_args.args[0]
            self.assertEqual(args.regrasp, expected is not None)
            self.assertEqual(args.regrasp_mode, expected)
            self.assertEqual(args.regrasp_max_candidates, limit)
