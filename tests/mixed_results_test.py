"""Validate the selected NPYs and retry log of a completed mixed planning run."""

import json
import os
import unittest
from pathlib import Path

import numpy as np
from motion_policy import Policy
from plan_mogen_cpu import arm_setup, relative_name
from plan_mogen_mixed import summarize


@unittest.skipUnless(
    os.getenv("BODEX_MIXED_RESULTS"), "Set BODEX_MIXED_RESULTS to a run"
)
class MixedResultsTest(unittest.TestCase):
    def test_worker_limits_and_timing(self):
        out = Path(os.environ["BODEX_MIXED_RESULTS"]).resolve()
        opts = json.loads((out / "options.json").read_text())
        if "mode" not in opts:
            self.skipTest("Legacy run without worker timings")
        rows = [
            json.loads(line)
            for line in (out / "results.jsonl").read_text().splitlines()
        ]
        timing = json.loads((out / "timing.json").read_text())
        wall = timing["wall_seconds"]
        accepted = sum("selected" in row for row in rows)
        self.assertGreater(wall, 0)
        self.assertAlmostEqual(timing["accepted_per_hour"], accepted * 3600 / wall)
        self.assertAlmostEqual(timing["acceptance_rate"], accepted / len(rows))
        workers = {k: set() for k in ("cpu", "gpu", "eval")}
        for row in rows:
            end = 0
            for a in row["attempts"]:
                pool = "gpu" if a["family"] == "curobo" and "batch_size" not in opts else "cpu"
                if "gpu_pid" in a:
                    workers["gpu"].add(a["gpu_pid"])
                    self.assertGreater(a["batch_fill"], 0)
                    self.assertLessEqual(a["batch_fill"], opts["batch_size"])
                workers[pool].add(a["planner_pid"])
                self.assertGreaterEqual(a["plan_start"], end)
                end = a["plan_start"] + a["plan_seconds"]
                evaluated = "lift" in a if opts.get("closure") == "s" else "file" in a
                self.assertEqual("eval_pid" in a, opts["evaluate"] and evaluated)
                if "eval_pid" in a:
                    workers["eval"].add(a["eval_pid"])
                    self.assertGreaterEqual(a["eval_start"], end)
                    end = a["eval_start"] + a["eval_seconds"]
                self.assertLessEqual(end, wall)
        pids = set().union(*workers.values())
        if opts["mode"] == "serial":
            self.assertEqual(len(pids), 1)
        else:
            self.assertEqual(len(pids), sum(map(len, workers.values())))
            for kind, group in workers.items():
                self.assertLessEqual(len(group), opts[kind + "_workers"])

    def test_mixed(self):
        out = Path(os.environ["BODEX_MIXED_RESULTS"]).resolve()
        opts = json.loads((out / "options.json").read_text())
        policy = Policy(opts["policy"])
        rows = list(map(json.loads, (out / "results.jsonl").read_text().splitlines()))
        joint_s = opts.get("closure") == "s"
        compare = self.assertCountEqual if joint_s else self.assertEqual
        compare([r["source"] for r in rows], (out / "inputs.txt").read_text().splitlines())
        self.assertEqual(
            json.loads((out / "summary.json").read_text()), summarize(rows)
        )
        start, names, _ = arm_setup()
        expected = set()
        for row in rows:
            attempts = row["attempts"]
            if joint_s:
                if "failure" in row:
                    self.assertFalse(attempts)
                    self.assertNotIn("selected", row)
                    continue
                self.assertTrue(1 <= len(attempts) <= opts["max_attempts"] <= 3)
                self.assertTrue(all("failure" in a for a in attempts[:-1]))
                if "failure" in attempts[-1]:
                    self.assertEqual(len(attempts), opts["max_attempts"])
                else:
                    self.assertTrue(attempts[-1]["sim_ok"] and attempts[-1]["table_clear"])
                families = [a["method"] for a in attempts]
                self.assertLessEqual(set(families), {"trajopt", "vamp_trajopt", "curobo"})
            else:
                self.assertEqual(len(attempts), 2 if "failure" in attempts[0] else 1)
                families = policy.order(row["seed"])
            for n, (a, family) in enumerate(zip(attempts, families), 1):
                self.assertEqual(a["family"], family)
                self.assertEqual(a["number"], n)
                if "lengths" in a:
                    self.assertEqual(
                        policy.violations(a["lengths"]), a.get("over_limit", [])
                    )
                if "over_limit" in a:
                    self.assertEqual(a["failure"], "length")
                    self.assertNotIn("file", a)
            last = attempts[-1]
            if "failure" in last:
                self.assertNotIn("selected", row)
                continue
            self.assertEqual(row["selected"], last["method"])
            rel = relative_name(Path(row["source"]))
            expected.add(rel)
            plan = np.load(out / "traj_data" / rel, allow_pickle=True).item()
            self.assertEqual(plan["planner"], last["method"])
            self.assertEqual(plan["attempt"], len(attempts))
            self.assertEqual(plan["approach_target"], opts["target"])
            self.assertEqual(list(plan["joint_names"]), names)
            self.assertEqual(plan["path_lengths"], last["lengths"])
            self.assertFalse(policy.violations(plan["path_lengths"]))
            q = plan["robot_pose"]
            self.assertEqual(q.shape[1], 29)
            self.assertTrue(np.isfinite(q).all())
            np.testing.assert_allclose(q[0], start, atol=1e-4)
            if opts["evaluate"]:
                self.assertTrue(last["lift"])
                state = np.load(out / "succ_traj" / rel, allow_pickle=True).item()[
                    "traj_state_qpos"
                ]
                self.assertEqual(state.shape[1], 36)
                self.assertTrue(np.isfinite(state).all())
        for folder in ("traj_data", "succ_traj"):
            root = out / folder
            files = {p.relative_to(root) for p in root.rglob("*.npy")}
            self.assertEqual(
                files, expected if opts["evaluate"] or folder == "traj_data" else set()
            )


if __name__ == "__main__":
    unittest.main()
