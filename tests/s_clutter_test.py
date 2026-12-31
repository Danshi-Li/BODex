"""Multi-object state layout and collision checks."""

from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import mujoco as mj
import numpy as np

from g3_s import objects, post_lift, worker
from g3_s.gap_check import environment_hit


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
