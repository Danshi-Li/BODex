"""Clutter continuations must not sample a new world or replan an approach."""

import argparse
from concurrent.futures import Future
from pathlib import Path
from queue import Queue
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from cpu_g3 import Failure
from g3_s import continuations, saved, worker
from g3_s.scheduler import Scheduler


class SavedTest(TestCase):
    def setUp(self):
        t = TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.root = Path(t.name)
        rel = Path("data/oid/cluster/01_t2/r00_02_s20260101120000_3_grasp.npy")
        self.path = self.root / "traj_data" / rel
        self.success = self.root / "succ_traj" / rel
        self.path.parent.mkdir(parents=True)
        self.success.parent.mkdir(parents=True)
        scene = dict(scene_path="clutter", g3_table_asset="desk", g3_table_pose=np.zeros(7),
                     g3_table_scale=1., g3_base_pose=np.zeros(7), g3_posture=np.zeros(8),
                     g3_obj_pose=np.zeros(7), g3_clutter_keys="a|b|c",
                     g3_clutter_poses=np.zeros((3, 7)), g3_tabletop_z=.8)
        self.robot = np.arange(87).reshape(3, 29).astype(float)
        self.data = dict(scene, robot_pose=self.robot, joint_names=worker.names, alpha=.1,
                         approach_target="grasp", target_index=2)
        self.ref = dict(scene, traj_ctrl_qpos=np.vstack((self.robot[1:], self.robot[-1])),
                        traj_state_qpos=np.zeros((3, 50)))
        np.save(self.path, self.data)
        np.save(self.success, self.ref)

    def test_direct_pair_and_exact_grasp_match(self):
        source = self.root / "succ_grasp" / self.path.relative_to(self.root / "traj_data")
        raw = source.with_name("r00_02_grasp.npy")
        for p in (self.path, self.success, raw):
            self.assertEqual(saved.pair(p), (self.path, self.success))
        with self.assertRaisesRegex(Failure, "missing_saved_pair"):
            saved.pair(raw.with_name("r00_01_grasp.npy"))
        for directory in (self.root, self.root / "succ_traj", self.root / "traj_data",
                          self.path.parent, self.success.parent):
            self.assertEqual(list(saved.sources(directory)), [self.success])
        self.assertEqual(list(saved.sources(self.root, stop=self.success)), [])

    def test_unreadable_success_is_rejected_before_simulation(self):
        self.success.write_bytes(b"truncated")
        with patch.object(worker, "simulate") as simulate:
            result = saved.process(self.path, self.root, 123, None)
        self.assertEqual(result["failure"], "invalid_saved_pair")
        simulate.assert_not_called()

    def test_replay_uses_same_scene_and_command_order(self):
        data, ref = saved.load_pair(self.path, self.success)
        np.testing.assert_array_equal(data["robot_pose"], self.robot)
        saved.verify_replay(ref, self.ref, 2)
        ref["traj_state_qpos"][0, 43] = .01
        with self.assertRaisesRegex(Failure, "saved_replay_mismatch"):
            saved.verify_replay(ref, self.ref, 2)

    def test_seed_is_the_same_for_both_halves(self):
        with patch.object(worker, "simulate", return_value=({"lift": False}, None, None)) as simulate:
            rows = [saved.process(p, self.root, 123, {"mode": "random"})
                    for p in (self.path, self.success)]
        self.assertEqual(rows[0]["seed"], rows[1]["seed"])
        a, b = simulate.call_args_list
        self.assertEqual(a.args[1]["offset_mm"], b.args[1]["offset_mm"])

    def test_bad_pair_never_falls_back_to_sampling(self):
        for key, value, failure in [
            ("g3_table_asset", "other", "saved_scene_mismatch"),
            ("target_index", 0, "saved_target_mismatch"),
            ("traj_ctrl_qpos", np.zeros((3, 29)), "saved_approach_mismatch"),
        ]:
            with self.subTest(key=key), patch.object(worker, "prepare") as prepare:
                np.save(self.success, {**self.ref, key: value})
                result = saved.process(self.path, self.root, 123, None)
                self.assertEqual(result["failure"], failure)
                prepare.assert_not_called()

    def test_saved_dispatch_never_calls_setup(self):
        parser = argparse.ArgumentParser()
        parser.set_defaults(closure="s", scene_mode="clutter")
        continuations.add_arguments(parser)
        for flags, use_saved in (([], False), (["--regrasp"], True),
                                 (["--post-lift", "above"], True), (["--regrasp-mode", "natural"], False)):
            args = parser.parse_args(flags)
            continuations.configure(parser, args)
            self.assertEqual(args.use_saved, use_saved)
            if not use_saved:
                continue
            owner = Mock()
            future = Future()
            future.set_result({"selected": "saved"})
            owner.submit.return_value = future
            args.seed = 123
            scheduler = SimpleNamespace(args=args, free=Queue())
            scheduler.free.put(owner)
            result = Scheduler.process(scheduler, self.path, self.root, 3)
            self.assertEqual(result["selected"], "saved")
            self.assertEqual(owner.submit.call_count, 1)
            self.assertIs(owner.submit.call_args.args[0], saved.process)
            self.assertIs(scheduler.free.get_nowait(), owner)

    def test_stream_keeps_original_input_for_recovery_only(self):
        from io import StringIO
        archive = self.root / "out"
        stream = self.root / "dest"
        dest = archive / "regrasp/rollouts/sample.npz"
        dest.parent.mkdir(parents=True)
        np.savez(dest, states=np.zeros((3, 50)))
        report = dict(input=str(self.path), file=str(dest), mode="squeeze")
        args = SimpleNamespace(output=archive, stream_dest=stream)
        continuations.record(dict(regrasp=report), StringIO(), args=args, tag="_s1")
        self.assertEqual(report["input"], str(self.path))
        self.assertTrue(Path(report["file"]).is_file())
