"""Exercise routing and retry ownership without loading CUDA or robot assets."""

import os
import time
from queue import Queue
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import plan_mogen_mixed as mixed


class MixedParallelTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.args = SimpleNamespace(
            evaluate=True,
            gpu_workers=1,
            cpu_workers=3,
            eval_workers=2,
            seed=123,
            target="grasp",
            output=Path(tmp.name),
        )
        self.policy = SimpleNamespace(
            probabilities={"curobo": 0.5, "mink": 0.5},
            order=lambda _: iter(["curobo", "mink"]),
            ompl="ompl_rrt_connect",
        )
        self.source = Path(tmp.name) / "succ_grasp" / "example.npy"
        self.pools = {}
        for kind in ("gpu", "cpu", "eval"):
            executor = ThreadPoolExecutor(1, thread_name_prefix=kind)
            self.addCleanup(executor.shutdown)
            self.pools[kind] = executor
        self.pools["available"] = Queue()
        self.pools["available"].put(self.pools["cpu"])

    def test_gpu_mask_order(self):
        with (
            patch.dict(os.environ, CUDA_VISIBLE_DEVICES="3,5,1,4"),
            patch.object(mixed.torch.cuda, "device_count", return_value=4),
        ):
            self.assertEqual(mixed.gpu_assignments(8), ["3", "5", "1", "4"] * 2)
        with (
            patch.object(mixed.torch.cuda, "device_count", return_value=0),
            self.assertRaisesRegex(RuntimeError, "visible GPU"),
        ):
            mixed.gpu_assignments(1)

    def test_enabled_stages(self):
        self.assertEqual(
            mixed.worker_counts(self.args, self.policy), {"gpu": 1, "cpu": 3, "eval": 2}
        )
        self.args.gpu_workers = 0
        with self.assertRaises(ValueError):
            mixed.worker_counts(self.args, self.policy)
        self.policy.probabilities = {"mink": 1}
        self.args.evaluate = False
        self.args.eval_workers = 0
        self.assertEqual(mixed.worker_counts(self.args, self.policy), {"cpu": 3})

    def test_eval_failure_routes_retry_and_promotes_only_winner(self):
        from threading import current_thread

        def stage(source, seed, attempt, reuse):
            self.assertTrue(current_thread().name.startswith("cpu"))
            self.assertEqual(reuse, attempt["number"] == 2)
            if attempt["number"] == 1:
                return dict(draw=0, plan_start=time.perf_counter()), "scene"
            return plan(source, attempt), None

        def batch(number, items):
            self.assertTrue(current_thread().name.startswith("gpu"))
            self.assertEqual(items, ("scene",))
            return [({}, {"robot_pose": []})]

        def plan(source, attempt, data=None):
            self.assertTrue(current_thread().name.startswith("cpu"))
            path = (
                self.args.output
                / "attempts"
                / str(attempt["number"])
                / "traj_data"
                / source.name
            )
            path.parent.mkdir(parents=True)
            path.write_text(attempt["method"])
            return {"file": str(path), "draw": 0}

        def evaluate(path, work):
            self.assertTrue(current_thread().name.startswith("eval"))
            if work.name == "1":
                return {"lift": False}
            (work / "succ_traj").mkdir()
            (work / "succ_traj" / path.name).write_text("lifted")
            return {"lift": True}

        batches = self.pools["batches"] = mixed.BatchQueue(self.pools["gpu"], batch, 4, 0.02)
        self.addCleanup(batches.close)
        with (
            patch.object(mixed, "cpu_stage", stage),
            patch.object(mixed, "finish_gpu", plan),
            patch.object(mixed, "evaluate_attempt", evaluate),
        ):
            row = mixed.process(self.source, self.args, self.policy, pools=self.pools)
        first, retry = row["attempts"]
        self.assertEqual(first["failure"], "lift")
        self.assertEqual(first["scene_seed"], retry["scene_seed"])
        self.assertEqual(row["selected"], "mink")
        self.assertEqual(Path(row["file"]).read_text(), "mink")
        self.assertEqual(
            (self.args.output / "succ_traj" / self.source.name).read_text(), "lifted"
        )

    def test_batch_order_and_error(self):
        def batch(number, items):
            if number == 1:
                raise RuntimeError("native failure")
            return [(number, x) for x in items]

        batches = mixed.BatchQueue(self.pools["gpu"], batch, 3, 1)
        replies = [batches.submit(i) for i in range(7)]
        batches.close()
        self.assertEqual([r.result() for r in replies[:3]], [(0, 0), (0, 1), (0, 2)])
        for r in replies[3:6]:
            with self.assertRaisesRegex(RuntimeError, "native failure"):
                r.result()
        self.assertEqual(replies[-1].result(), (2, 6))

    def test_setup_failure_changes_seed_and_skips_eval(self):
        def fail(*args):
            return {"failure": "reach"}, None

        with (
            patch.object(mixed, "cpu_stage", fail),
            patch.object(mixed, "evaluate_attempt") as evaluate,
        ):
            row = mixed.process(self.source, self.args, self.policy, pools=self.pools)
        evaluate.assert_not_called()
        first, retry = row["attempts"]
        self.assertEqual(retry["scene_seed"], (first["scene_seed"] + 1) % 2**32)
        self.assertNotIn("selected", row)

    def test_unexpected_error_stops_batch(self):
        with (
            patch.object(
                mixed, "cpu_stage", side_effect=RuntimeError("broken")
            ) as planner,
            self.assertRaisesRegex(RuntimeError, "broken"),
        ):
            mixed.process(self.source, self.args, self.policy, pools=self.pools)
        planner.assert_called_once()


if __name__ == "__main__":
    unittest.main()
