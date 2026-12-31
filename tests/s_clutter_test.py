"""Multi-object state layout and streaming behaviour of S continuations."""

import argparse
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import mujoco as mj
import numpy as np

from g3_s import continuations, drop, natural, objects, post_lift, worker
from g3_s.gap_check import environment_hit


class ContinuationArgsTest(TestCase):
    @staticmethod
    def parse(*argv):
        parser = argparse.ArgumentParser()
        parser.set_defaults(closure="s")
        continuations.add_arguments(parser)
        args = parser.parse_args(argv)
        continuations.configure(parser, args)
        return args

    def test_independent_runs(self):
        plain = self.parse()
        self.assertFalse(plain.regrasp)
        self.assertIsNone(plain.post_lift_settings)
        for argv in [("--regrasp",), ("--regrasp-mode", "squeeze"), ("--regrasp-mode", "natural")]:
            args = self.parse(*argv, "--post-lift", "none")
            self.assertTrue(args.regrasp)
            self.assertIsNone(args.post_lift_settings)
        for mode in ("random", "mink", "above"):
            args = self.parse("--post-lift", mode)
            self.assertFalse(args.regrasp)
            self.assertEqual(args.post_lift_settings["mode"], mode)

    def test_reject_mixed_runs(self):
        for argv in [("--regrasp",), ("--regrasp-mode", "squeeze"), ("--regrasp-mode", "natural")]:
            for mode in ("random", "mink", "above"):
                with self.subTest(argv=argv, mode=mode), patch("sys.stderr", new_callable=StringIO) as err:
                    with self.assertRaises(SystemExit) as exc:
                        self.parse(*argv, "--post-lift", mode)
                    self.assertEqual(exc.exception.code, 2)
                    self.assertIn("separately", err.getvalue())


class ClutterTest(TestCase):
    def setUp(self):
        robot = '<body><joint/><geom size=".01" contype="0" conaffinity="0"/></body>' * 29
        scene = ''.join(f'<body name="obj-o{j}_blockworld" pos="{.2*j} 0 .1">'
                        f'<freejoint name="o{j}_block_freejoint"/><geom type="box" size=".03 .02 .04"/></body>'
                        for j in range(3))
        self.m = m = mj.MjModel.from_xml_string(
            '<mujoco><worldbody><geom name="table-container-0" type="box" size=".4 .01 .2" pos=".2 .3 .2"/>'
            + robot + scene + '</worldbody></mujoco>')
        self.d = d = mj.MjData(m)
        mj.mj_forward(m, d)
        self.target = m.body("obj-o1_blockworld").id
        self.cat = np.r_[0, np.ones(29), 2, 2, 2].astype(np.int8)
        self.env = SimpleNamespace(_model=m, _data=d, _obj_active_bodyid=self.target,
                                   _force_categories=lambda: self.cat)

    def test_middle_target_uses_its_own_pose_velocity_and_contacts(self):
        branch = drop.Recovery()
        branch.bind_target(self.env)
        self.assertEqual((branch.qadr, branch.vadr), (36, 35))
        self.assertEqual(branch.cat[-3:].tolist(), [3, 2, 3])
        self.assertEqual(self.cat[-3:].tolist(), [2, 2, 2])
        self.d.qpos[36] += .01
        pose = objects.active_pose(self.env, self.d.qpos)
        np.testing.assert_allclose(pose, [.21, 0., .1, 1., 0., 0., 0.])
        np.testing.assert_allclose(objects.active_pose(self.env, self.d.qpos[None])[0], pose)
        self.d.qvel[-4] = -.08
        rec = dict(robot_pose=np.zeros((2, 29)), g3_obj_pose=pose.copy())
        capture = natural.NaturalCapture(None, rec, 2)
        capture.bind_target(self.env)
        self.d.qpos[38] += .05
        capture.observe(self.env, 10, True, False)
        for i in range(11, 20):
            capture.observe(self.env, i, False, False)
        self.assertIsNone(capture.event)
        self.d.qvel[37] = -.09
        capture.observe(self.env, 20, False, False)
        self.assertEqual(capture.event["kind"], "slip")

    def test_replay_resets_miss_reference(self):
        rec = dict(robot_pose=np.zeros((2, 29)), g3_obj_pose=self.d.qpos[36:43])
        capture = natural.NaturalCapture(None, rec, 2)
        capture.fk = self.d
        capture.begin(30)
        self.assertIsNone(capture.fk)
        self.assertEqual(capture.split, 30)

    def test_container_remains_an_obstacle_with_one_free_object(self):
        m = mj.MjModel.from_xml_string(
            '<mujoco><worldbody><geom name="table-container-0" type="box" size=".4 .01 .2"/>'
            + '<body><joint/><geom size=".01"/></body>' * 29
            + '<body name="target"><freejoint/><geom size=".02"/></body></worldbody></mujoco>')
        env = SimpleNamespace(_model=m, _obj_active_bodyid=m.body("target").id)
        items = objects.obstacles(env, m.qpos0)
        self.assertEqual(len(items), 1)
        self.assertTrue(items[0]["wall"])

    def test_hover_excludes_held_object_and_container_walls(self):
        items = objects.obstacles(self.env, self.d.qpos)
        self.assertEqual([i["key"] for i in items], ["o0_block", "o2_block", "table-container-0"])
        np.testing.assert_allclose(items[1]["bounds_m"][1], [.43, .02, .14])
        spec = dict(mode="above", height_mm=50., max_height_mm=150.)
        targets = list(post_lift.targets(self.env, items, self.d.qpos, np.zeros(3), spec, .1))
        self.assertEqual({r[3]["target_key"] for r in targets}, {"o0_block", "o2_block"})
        self.assertAlmostEqual(abs(targets[0][0][0] - .2), .2)

    def test_only_robot_contacts_trigger_neighbor_screen(self):
        scene = SimpleNamespace(m=self.m, d=SimpleNamespace(contact=SimpleNamespace()),
                                robot={1}, table_geoms=set(), obstacle_geoms={0, 30, 32})
        scene.d.contact.geom = np.array([[0, 30], [30, 32], [31, 32]])
        self.assertIsNone(environment_hit(scene))
        scene.d.contact.geom = np.array([[1, 30]])
        self.assertEqual(environment_hit(scene), "neighbor_collision")

    def test_natural_candidates_match_instance_even_with_identical_asset_ids(self):
        with TemporaryDirectory() as root:
            def save(name, index, x):
                path = Path(root) / (name + "_grasp.npy")
                pose = np.zeros((1, 29))
                pose[0, 0], pose[0, 3] = x, 1.
                np.save(path, dict(scene_path="same", target_oid="block", target_index=index,
                                   hand_name="sharpa", **{k: pose for k in natural.PHASES}))
                return path

            src = save("first", 1, 0.)
            save("wrong", 2, .001)
            other = save("second", np.array([[1]]), .02)
            self.assertEqual([t[1] for t in natural.alternatives(src)], [other])

    def test_stream_archives_every_repeated_recovery(self):
        with TemporaryDirectory() as root:
            args = SimpleNamespace(output=Path(root)/"run", stream_dest=Path(root)/"dest")
            log = StringIO()
            for seq in range(2):
                report = dict(mode="natural")
                for key in ("file", "first_attempt"):
                    path = args.output / "regrasp" / key / "a.npy"
                    path.parent.mkdir(parents=True, exist_ok=True)
                    np.save(path, seq)
                    report[key] = str(path)
                continuations.record(dict(regrasp=report), log, args=args, tag=f"_s{seq}")
            for i, line in enumerate(log.getvalue().splitlines()):
                for key in ("file", "first_attempt"):
                    self.assertEqual(np.load(json.loads(line)[key]).item(), i)

    def test_closed_loop_retry_uses_only_final_pass(self):
        class Eval:
            def __init__(self):
                self._data = SimpleNamespace(qpos=np.zeros(36))
                self._cfg = SimpleNamespace(ctrl_step=5, ctrl_substep=2)

            def step_sim(self, substep):
                self._data.qpos += substep

            def eval_move(self, ctrl, types, **kwargs):
                self.step_sim(len(types) * 10)

        def run(path, root):
            for n in (2, 3):
                Eval().eval_move(None, ["joint_angle"] * n + ["ee_pose"], retarget_from_hold=None)
            return False

        splits = []
        with patch.object(worker, "MuJoCo_EvalEnv", Eval), patch.object(worker, "evaluate", run):
            meta, states, _ = worker.simulate({}, begin=splits.append, after_step=lambda _: None)
        self.assertEqual(splits, [20, 30])
        self.assertEqual(meta["approach_frames"], 4)
        self.assertEqual(len(states), 41)
