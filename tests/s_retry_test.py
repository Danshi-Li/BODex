"""S schedule invariants, without CUDA or a real scene."""
from types import SimpleNamespace
from threading import BoundedSemaphore
from unittest import TestCase
from unittest.mock import Mock
from g3_s.scheduler import Scheduler, dispatch


class RetryTest(TestCase):
    def trial(self, budget, reasons):
        choose = Mock(side_effect=lambda used: ("trajopt", "vamp_trajopt", "curobo")[len(used)])
        def execute(a):
            failure = next(reasons)
            if failure:
                a.update(failure=failure, lift=failure != "lift")
            else:
                a.update(lift=True, sim_ok=True, table_clear=True)
        rows = dispatch(12, budget, choose, execute)
        self.assertEqual(choose.call_count, len(rows))
        return rows

    def test_first_verified_success_stops_immediately(self):
        self.assertEqual(len(self.trial(3, iter([None]))), 1)
        for fail in ("lift", "table", "push", "sim_margin", "cmd_margin"):
            self.assertEqual(len(self.trial(3, iter([fail, None]))), 2)

    def test_paired_budget_and_alpha(self):
        alphas = []
        for n in (1, 2, 3):
            rows = self.trial(n, iter(["path_object"] * n))
            self.assertEqual(len(rows), n)
            new = [r["alpha"] for r in rows]
            self.assertEqual(new[:-1], alphas)
            self.assertEqual(len(set(new)), n)
            self.assertTrue(all(.05 <= a <= .30 for a in new))
            alphas = new
        with self.assertRaises(ValueError):
            self.trial(4, iter([]))

    def test_routes(self):
        s = Scheduler.__new__(Scheduler)
        s.args = SimpleNamespace(schedule="auto")
        s.capacity = BoundedSemaphore(1)
        s.gpu = object()
        self.assertEqual(s.choose([]), "curobo")
        self.assertEqual(s.choose([]), "trajopt")
        self.assertEqual(s.choose(["trajopt"]), "vamp_trajopt")
        s.capacity.release()
        self.assertEqual(s.choose(["trajopt", "vamp_trajopt"]), "curobo")
        s.gpu = None
        self.assertEqual(s.choose(["trajopt", "vamp_trajopt"]), "trajopt")
