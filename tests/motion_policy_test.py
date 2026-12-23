"""Checks on family sampling, independent quality limits and retry semantics."""

import unittest
from collections import Counter

import numpy as np
import yaml
from cpu_g3 import Failure
from motion_policy import SPACES, Policy, path_lengths
from plan_mogen_mixed import DEFAULT_CONFIG, dispatch, summarize


class MotionPolicyTest(unittest.TestCase):
    def setUp(self):
        self.cfg = yaml.safe_load(DEFAULT_CONFIG.read_text())

    def test_weighted_without_replacement(self):
        self.cfg["weights"] = {"mink": 3, "ompl": 1, "curobo": 0}
        policy = Policy(self.cfg)
        orders = [tuple(policy.order(seed)) for seed in range(4000)]
        self.assertTrue(all(set(order) == {"mink", "ompl"} for order in orders))
        counts = Counter(order[0] for order in orders)
        self.assertAlmostEqual(counts["mink"] / len(orders), 0.75, delta=0.03)
        self.assertEqual(orders[12], tuple(policy.order(12)))

    def test_invalid_config(self):
        for value in (-1, float("inf"), False, float("nan"), 0):
            self.cfg["weights"] = {"mink": value, "ompl": 0, "curobo": 0}
            with self.assertRaises(ValueError):
                Policy(self.cfg)
        self.cfg["weights"]["mink"] = 1
        self.cfg["max_lengths"]["palm_mm"] = -10
        with self.assertRaises(ValueError):
            Policy(self.cfg)

    def test_lengths(self):
        q = np.zeros((3, 29))
        q[1, :2] = [3, 4]
        q[2, 7:] = 1
        wrist = np.array([[0, 0, 0], [3, 4, 0], [0, 0, 0]])
        # Quaternion sign change does not add any angle.
        quat = np.array([[1, 0, 0, 0], [-1, 0, 0, 0], [1, 0, 0, 1]])
        stats = path_lengths(q, wrist, 2 * wrist, quat)
        np.testing.assert_allclose([stats[k] for k in SPACES], [10, 20, 90, 10])
        policy = Policy(self.cfg)
        self.assertEqual(policy.violations(policy.limits), [])
        for k in SPACES:
            high = {**policy.limits, k: policy.limits[k] + 0.01}
            self.assertEqual(policy.violations(high), [k])
        self.cfg["max_lengths"]["wrist_mm"] = None
        self.assertEqual(Policy(self.cfg).violations(stats), ["arm_rad"])

    def test_retry(self):
        policy = Policy(self.cfg)
        self.assertEqual(len(dispatch(5, policy, lambda _: None)), 1)
        for failure in ["lift", "length", "detour", "search", "grasp_ik"]:

            def try_once(attempt, cause=failure):
                if attempt["number"] == 1:
                    raise Failure(cause)

            attempts = dispatch(5, policy, try_once)
            self.assertEqual(len(attempts), 2)
            self.assertEqual(attempts[0]["failure"], failure)
            self.assertNotEqual(attempts[0]["family"], attempts[1]["family"])
            self.assertNotIn("failure", attempts[1])
            row = {"attempts": attempts, "selected": attempts[-1]["method"]}
            self.assertEqual(summarize([row])["retry"]["accepted"], 1)

    def test_one_enabled_and_no_third_attempt(self):
        self.cfg.update(
            weights={"mink": 0, "curobo": 0, "ompl": 1}, ompl_planner="ompl_prm"
        )
        policy = Policy(self.cfg)

        def fail(attempt):
            raise Failure("lift")

        attempts = dispatch(13, policy, fail)
        self.assertEqual([a["method"] for a in attempts], ["ompl_prm"] * 2)
        self.assertEqual(summarize([{"attempts": attempts}])["accepted"], 0)

        def crash(attempt):
            raise RuntimeError("backend")

        with self.assertRaises(RuntimeError):
            dispatch(13, policy, crash)


if __name__ == "__main__":
    unittest.main()
