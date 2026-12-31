"""Check the handoff from successful S planning to the optional slip branch."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Queue
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from cpu_g3 import Failure
from g3_s import drop, worker
from g3_s.scheduler import Scheduler
from plan_mogen_mixed import summarize


class JointDropTest(TestCase):
    def setUp(self):
        self.addCleanup(drop.discard)
        self.source = Path("succ_grasp/scene/grasp.npy")
        self.rec = dict(robot_pose=np.zeros((2, 29)), approach_target="grasp",
                        alpha=.1, g3_obj_pose=np.zeros((1, 7)))
        self.env = SimpleNamespace(
            _model=SimpleNamespace(nu=29, nq=36, opt=SimpleNamespace(timestep=1 / 300)),
            _data=SimpleNamespace(qpos=np.zeros(36), ctrl=np.zeros(29)),
            _force_categories=lambda: None,
        )

    def simulate(self, data, motion, *, before_step, begin):
        begin(10)
        states = np.zeros((13, 36))
        for i in range(12):
            self.env._data.ctrl.fill(i)
            self.env._data.qpos = states[i]
            before_step(self.env)
            states[i + 1].fill(i + 1)
        return dict(lift=True), states, b"verified"

    def test_checkpoint_is_bound_to_one_source_and_used_once(self):
        with patch.object(worker, "simulate", side_effect=self.simulate) as simulate:
            meta, states, saved = drop.evaluate(self.source, self.rec, None)
            self.assertTrue(meta["lift"])
            self.assertEqual(saved, b"verified")
            self.assertEqual(len(states), 13)
            with self.assertRaisesRegex(RuntimeError, "matching"):
                drop.finish(Path("other"), "out.npy", Path("out"), "key")

            def run(branch):
                self.assertIs(branch.env, self.env)
                self.assertIs(branch.rec, self.rec)
                self.assertEqual(branch.key, "key")
                self.assertEqual(branch.split, 10)
                np.testing.assert_array_equal(branch.checkpoint.qpos, states[10])
                np.testing.assert_array_equal(branch.nominal[:, 0], np.arange(12))
                raise Failure("no_valid_regrasp")

            with patch.object(drop.Drop, "run", run):
                report = drop.finish(self.source, "absent.npy", Path("out"), "key")
            self.assertEqual(report["failure"], "no_valid_regrasp")
            self.assertTrue(report["shared_grasp"])
            self.assertEqual(report["nominal_s"], 0)
            simulate.assert_called_once()
            with self.assertRaisesRegex(RuntimeError, "matching"):
                drop.finish(self.source, "absent.npy", Path("out"), "key")

    def test_only_publishable_attempt_branches_and_failure_keeps_normal(self):
        scheduler = Scheduler.__new__(Scheduler)
        scheduler.args = SimpleNamespace(
            seed=123, init_mode="fixed", post_lift_settings=None, recovery_probability=0.,
            recovery_max_tries=1, draws=1, min_keep=0, max_keep=0, post_lift="none",
        )
        scheduler.pool, scheduler.gpu = [], None
        scheduler.free, scheduler.regrasp_slots = Queue(), Queue()
        events = []

        def publish(source, output, data, saved):
            self.assertEqual(saved, b"verified")
            events.append("published")
            return "normal.npy"

        def recover(path, dest, key, *, capture):
            self.assertEqual((path, dest, key),
                             ("normal.npy", Path("out/regrasp/rollouts/scene/grasp.npz"), "key"))
            self.assertIs(capture.env, self.env)
            events.append("regrasp")
            return dict(failure="no_valid_regrasp")

        verdicts = [dict(failure="push"), dict(sim_ok=True, table_clear=True, approach_key="key")]
        with (ThreadPoolExecutor(1) as planner, ThreadPoolExecutor(1) as evaluator,
              patch.object(worker, "setup", return_value={}),
              patch.object(worker, "candidate", return_value=({}, self.rec)),
              patch.object(worker, "simulate", side_effect=self.simulate) as simulate,
              patch.object(worker, "validate", side_effect=verdicts),
              patch.object(worker, "publish", side_effect=publish),
              patch.object(drop, "generate", side_effect=recover)):
            scheduler.free.put(planner)
            scheduler.regrasp_slots.put(evaluator)
            row = scheduler.process(self.source, Path("out"), 3)
        self.assertEqual(scheduler.regrasp_slots.qsize(), 1)
        self.assertEqual(simulate.call_count, 2)
        self.assertEqual(events, ["published", "regrasp"])
        self.assertEqual(row["file"], "normal.npy")
        self.assertEqual(row["selected"], "vamp_trajopt")
        self.assertEqual(len(row["attempts"]), 2)
        stats = summarize([row])
        self.assertEqual(stats["accepted"], 1)
        self.assertEqual(stats["regrasp"], dict(inputs=1, accepted=0, failures={"no_valid_regrasp": 1}))
