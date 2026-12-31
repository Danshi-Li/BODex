"""Offline slip generation, without loading the large tabletop assets."""

from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import mujoco as mj
import numpy as np

from cpu_g3 import Failure
from g3_s import drop, worker
from g3_s.gap_check import approach_key
from g3_s.grid import endpoint_gap
from g3_s.regrasp import retarget


class DropTest(TestCase):
    def test_bisect_until_accepted(self):
        attempts = []
        outcomes = iter([("high", 61.), ("held", 22.), ("low", 14.),
                         ("slip", 30.), ("slip", 53.)])

        def recover(trial):
            if trial["peak_mm"] < 40:
                raise Failure("measured_clearance")
            return "complete"

        result = drop.search(attempts, lambda _: next(outcomes), recover)
        self.assertEqual(result, "complete")
        self.assertEqual([a["ratio"] for a in attempts], [.5, .25, .125, .187, .218])
        self.assertEqual(attempts[-2]["failure"], "measured_clearance")

    def test_attempt_limit(self):
        attempts = []
        with self.assertRaisesRegex(Failure, "no_valid_regrasp"):
            drop.search(attempts, lambda _: ("low", 0.), lambda _: self.fail("not a slip"))
        self.assertEqual(len(attempts), 8)

    def test_restore_cutoff_and_live_handoff(self):
        branch = drop.Drop.__new__(drop.Drop)
        branch.split = 1
        branch.origin = np.zeros(7)
        branch.states = [np.zeros(36)]
        branch.controls = [np.zeros(29)]
        branch.anchor = branch.controls[0][7:]
        branch.nominal = np.ones((32, 29))
        branch.forces = {}
        branch.env = SimpleNamespace()

        # New copies must own separate writable arrays, like MjData.
        class State:
            def __init__(self):
                self.ctrl = np.zeros(29)
                self.qpos = np.zeros(36)
                self.qvel = np.zeros(35)

            def __copy__(self):
                return State()

        branch.checkpoint = State()
        ticks = []

        def step():
            d = branch.env._data
            ticks.append(d)
            branch.states.append(d.qpos.copy())
            branch.controls.append(d.ctrl.copy())
            i = len(branch.states) - 1
            if i == 1:
                d.qpos[31] = .061 if d.ctrl[-1] > .4 else .025
                return True, False
            d.qvel[-4] = -.08
            return False, i >= 4

        branch.step = step
        self.assertEqual(branch.probe({"ratio": .5})[0], "high")
        self.assertEqual(len(ticks), 1)
        trial = {"ratio": .25}
        self.assertEqual(branch.probe(trial), ("slip", 25.))
        self.assertEqual((trial["release"], trial["landing"], trial["detect"]), (2, 4, 9))
        self.assertIs(branch.env._data, ticks[-1])
        self.assertIsNot(ticks[0], ticks[-1])
        self.assertEqual(len(ticks), 10)
        self.assertEqual(len(branch.states), 10)
        self.assertTrue(np.all(np.stack(branch.controls)[1:, :7] == 1.))
        self.assertTrue(np.all(np.stack(branch.controls)[1:, 7:] == .25))

    def test_changed_suffix_checked_even_after_prefix_hit(self):
        branch = drop.Drop.__new__(drop.Drop)
        branch.states = np.arange(36 * 6).reshape(6, 36)
        branch.split = 3
        scene = branch.scene = SimpleNamespace(m=None, d=SimpleNamespace(qpos=np.empty(36)),
                                                start_clear=lambda _: True)
        samples = []

        def visit(s):
            self.assertIs(s, scene)
            samples.append(s.d.qpos.copy())

        with (patch.object(drop.mj, "mj_fwdPosition"),
              patch.object(drop, "check_environment", side_effect=visit)):
            branch.check_suffix()
        np.testing.assert_array_equal(samples, branch.states[3:])
        with (patch.object(drop.mj, "mj_fwdPosition"),
              patch.object(drop, "check_environment", side_effect=Failure("table"))):
            with self.assertRaisesRegex(Failure, "table"):
                branch.check_suffix()

    def test_accepted_branch_keeps_every_sample_once(self):
        branch = drop.Drop.__new__(drop.Drop)
        branch.rec, branch.env, branch.scene = {}, object(), object()
        branch.states = np.zeros((2, 36))
        branch.controls = np.zeros((2, 29))
        branch.states[-1] = 2
        branch.brake = lambda _: None
        branch.check_suffix = lambda: None
        future = (np.broadcast_to(np.array([[2.], [3.], [4.]]), (3, 36)), np.ones((2, 29)))
        with patch("g3_s.regrasp.continue_lift", return_value=future) as recover:
            trial = {}
            result = branch.recover(trial)
        recover.assert_called_once_with(branch.rec, branch.env, trial, branch.scene)
        np.testing.assert_array_equal(result["states"][:, 0], [0., 2., 3., 4.])
        np.testing.assert_array_equal(result["controls"][:, 0], [0., 0., 1., 1.])

    def test_key_covers_model_and_subframes(self):
        xml = '<mujoco><worldbody><geom type="sphere" size=".1"/></worldbody></mujoco>'
        s = SimpleNamespace(m=mj.MjModel.from_xml_string(xml), goal=np.ones(29))
        q = np.zeros((21, 36))
        mid = np.ones(7)
        key = approach_key(s, q, mid)
        self.assertEqual(key, approach_key(s, q.copy(), mid))
        self.assertNotEqual(key, approach_key(s, q, mid + .001))
        q[3, 31] += .0001
        self.assertNotEqual(key, approach_key(s, q, mid))
        q.fill(0.)
        s.m.geom_margin[0] += .001
        self.assertNotEqual(key, approach_key(s, q, mid))

    def test_matching_prefix_skips_checks_and_miss_fails_closed(self):
        scene = SimpleNamespace(m=SimpleNamespace(opt=SimpleNamespace()),
                                set_table_clearance=lambda _: None, goal=None, pre=None)
        with (patch.object(drop, "Scene", return_value=scene),
              patch.object(drop, "filter_support_contacts"),
              patch.object(worker, "hand", create=True), patch.object(drop, "via", return_value=(1, 2)),
              patch.object(drop, "approach_key", return_value="valid"),
              patch.object(worker, "measure", side_effect=Failure("table")) as measure):
            args = ({"alpha": .1}, np.zeros((3, 36)))
            s, matched = drop.prefix_scene(*args, "valid")
            self.assertTrue(matched)
            drop.verify_prefix(s, *args, matched)
            measure.assert_not_called()
            for key in (None, "stale"):
                with self.assertRaisesRegex(Failure, "table"):
                    s, matched = drop.prefix_scene(*args, key)
                    drop.verify_prefix(s, *args, matched)
            self.assertEqual(measure.call_count, 2)

    def test_support_filter_preserves_all_other_pairs(self):
        # All four parts overlap. Include a fixed obstacle on the same body
        # as the table and a hand which only collides in one direction.
        xml = """<mujoco><worldbody>
          <geom name="table" type="box" size="1 1 .05"/>
          <geom name="obstacle" type="sphere" size=".12" pos=".05 0 0"/>
          <body name="object"><freejoint/><geom name="target" type="sphere" size=".1"/></body>
          <body pos=".1 0 0"><freejoint/><geom name="hand" type="sphere" size=".1"
                       contype="1" conaffinity="0"/></body>
        </worldbody></mujoco>"""
        m = mj.MjModel.from_xml_string(xml)
        d = mj.MjData(m)
        s = SimpleNamespace(m=m, table_geoms=[m.geom("table").id], obj={m.body("object").id})

        def pairs():
            mj.mj_fwdPosition(m, d)
            return {tuple(sorted(m.geom(i).name for i in c.geom)) for c in d.contact}

        original = pairs()
        self.assertIn(("table", "target"), original)
        self.assertIn(("hand", "table"), original)
        self.assertIn(("hand", "target"), original)
        self.assertIn(("obstacle", "target"), original)
        drop.filter_support_contacts(s)
        self.assertEqual(pairs(), original - {("table", "target")})

    def test_failed_search_never_builds_the_scene(self):
        branch = drop.Drop.__new__(drop.Drop)
        branch.report = dict(attempts=[])
        branch.probe = lambda trial: ("high", 65.)
        with (patch.object(drop, "prefix_scene") as scene,
              patch.object(drop, "verify_prefix") as verify,
              self.assertRaisesRegex(Failure, "no_valid_regrasp")):
            branch.run()
        scene.assert_not_called()
        verify.assert_not_called()

    def test_failed_deferred_validation_cannot_publish(self):
        branch = drop.Drop.__new__(drop.Drop)
        branch.scene, branch.prefix, branch.rec = object(), object(), {}
        branch.report = dict(attempts=[], prefix_reused=False)
        branch.probe = lambda trial: ("slip", 40.)
        branch.recover = lambda trial: {"states": []}
        with patch.object(drop, "verify_prefix", side_effect=Failure("initial_gap")) as verify:
            with self.assertRaisesRegex(Failure, "initial_gap"):
                branch.run()
        verify.assert_called_once()
        self.assertNotIn("accepted", branch.report["attempts"][0])
        self.assertEqual(branch.report["attempts"][0]["failure"], "initial_gap")

    def test_gap_and_object_relative_regrasp(self):
        gap, slope = endpoint_gap(np.array([.01, .012, .021, .030, .05]))
        np.testing.assert_allclose(gap, [0., 0., .00225, .003, .003])
        np.testing.assert_allclose(slope, [0., 0., 1 / 6, 0., 0.], atol=1e-15)
        pose = np.r_[1., 0., 0., 1., 0., 0., 0., np.ones(22)]
        rec = dict(g3_obj_pose=np.array([[0., 0., 0., 1., 0., 0., 0.]]),
                   pregrasp_qpos=pose[None], grasp_qpos=pose[None], squeeze_qpos=pose[None])
        out = retarget(rec, np.array([4., 2., 0., 0., 0., 0., 1.]))
        np.testing.assert_allclose(out["grasp_qpos"][0, :3], [3., 2., 0.])
        np.testing.assert_array_equal(out["squeeze_qpos"][0, 7:], np.ones(22))
        np.testing.assert_array_equal(rec["grasp_qpos"][0], pose)
