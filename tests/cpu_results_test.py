"""Opt-in integration checks on a completed plan_mogen_cpu.py --evaluate run."""

import json
import os
import unittest
from pathlib import Path

import numpy as np


@unittest.skipUnless(
    os.environ.get("BODEX_CPU_RESULTS"), "Set BODEX_CPU_RESULTS to an evaluated run"
)
class ResultsTest(unittest.TestCase):
    def test_trajectories(self):
        out = Path(os.environ["BODEX_CPU_RESULTS"]).resolve()
        summary = json.loads((out / "summary.json").read_text())
        rows = [json.loads(line) for line in (out / "results.jsonl").read_text().splitlines()]
        self.assertEqual(len(rows), summary["inputs"])
        self.assertEqual(summary["errors"], 0)
        checked = 0
        for row in rows:
            first = None
            for name, result in row["planners"].items():
                if "failure" in result:
                    continue
                with self.subTest(source=row["source"], planner=name):
                    path = Path(result["file"])
                    success = out / "succ_traj" / path.relative_to(out / "traj_data")
                    self.assertEqual(success.is_file(), result["lift"])
                    data = np.load(path, allow_pickle=True).item()
                    self.assertEqual(data["approach_target"], row["target"])
                    q = data["robot_pose"]
                    self.assertEqual(q.shape, (result["frames"], 29))
                    self.assertTrue(np.isfinite(q).all())
                    self.assertLessEqual(np.abs(np.diff(q[:, :7], axis=0)).max() * 30, 2.00001)
                    np.testing.assert_allclose(q[-1, 7:], data[row["target"] + "_qpos"][0, 7:])
                    self.assertLessEqual(result["max_dps"], 45)
                    self.assertLessEqual(result["max_mps"], 0.125)
                    self.assertLessEqual(result["error_mm"], 0.25)
                    if first is not None:
                        np.testing.assert_allclose(first["robot_pose"][[0, -1]], q[[0, -1]])
                        for key in ("g3_base_pose", "g3_posture", "g3_obj_pose", "g3_table_pose"):
                            np.testing.assert_array_equal(first[key], data[key])
                    first = data
                    if result["lift"]:
                        rollout = np.load(success, allow_pickle=True).item()
                        self.assertEqual(rollout["traj_state_qpos"].shape[1], 36)
                        self.assertEqual(rollout["traj_ctrl_qpos"].shape[1], 29)
                    checked += 1
        self.assertGreater(checked, 0)


if __name__ == "__main__":
    unittest.main()
