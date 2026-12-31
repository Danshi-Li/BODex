"""Small regression cases for S approach checks and table clearance."""

from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import mujoco as mj
import numpy as np

from g3_s import worker


class ValidationTest(TestCase):
    def test_approach_and_lift_share_no_samples(self):
        model = mj.MjModel.from_xml_string("""<mujoco><worldbody>
          <geom type="plane" size="1 1 .1"/>
          <geom pos="0 0 .2" size=".01"/>
          <body pos="0 0 .1"><joint type="slide" axis="0 0 1"/><geom size=".01"/></body>
          <body pos="1 0 .1"><geom size=".01"/></body>
        </worldbody></mujoco>""")
        s = SimpleNamespace(m=model, d=mj.MjData(model), palm=1, hand={1}, robot={1}, obj={2},
                            table_geoms={0}, obj_adr=29, obstacle_geoms={1}, pre=np.r_[0, 0, .105, 1, 0, 0, 0],
                            goal=np.r_[0, 0, .1, 1, 0, 0, 0])
        # Two command frames cover simulation steps 0..10. Step 11 starts the suffix.
        with patch.dict(worker.scenes, {"src": (None, s, None, None)}):
            for alpha in (.1, None):
                states = np.zeros((12, 1))
                with patch.object(mj, "mj_fwdPosition", wraps=mj.mj_fwdPosition) as forward:
                    self.assertTrue(worker.validate("src", alpha, 2, states)["sim_ok"])
                    self.assertEqual(forward.call_count, len(states))
                states[10] = -.1
                self.assertEqual(worker.validate("src", alpha, 2, states)["failure"], "table")
                states[10] = .1
                self.assertEqual(worker.validate("src", alpha, 2, states)["failure"], "neighbor_collision")
                states[10], states[11] = 0, -.1
                result = worker.validate("src", alpha, 2, states, post=dict(start_step=11))
                self.assertEqual(result, dict(failure="post_lift_table", collision_s=1 / 300))

    def test_post_lift_relaxes_only_contacts_between_different_fingers(self):
        names = ["hand-right_hand_C_MC", "hand-right_thumb_elastomer", "hand-right_index_PP",
                 "hand-right_index_DP", "hand-right_arm_link4", "hand-torso_base_link", "obj-held"]
        model = SimpleNamespace(geom_bodyid=np.arange(len(names)),
                                body=lambda i: SimpleNamespace(name=names[i]),
                                geom=lambda i: SimpleNamespace(name=names[i]))
        data = SimpleNamespace(qpos=np.zeros(36), contact=[])
        scene = SimpleNamespace(m=model, d=data, hand={0, 1, 2, 3}, robot=set(range(6)), obj={6},
                                mount=set(), obj_adr=29, obstacle_geoms=set(), table_geoms=set())
        held = SimpleNamespace(geom=[1, 6], dist=-.0001)

        def validate(contacts):
            data.contact = contacts
            return worker.validate("src", None, 1, np.zeros((2, 36)), post=dict(start_step=1))

        with (patch.dict(worker.scenes, {"src": (None, scene, None, None)}),
              patch.object(worker, "margin", return_value=dict(obj_xy_mm=0.)),
              patch.object(worker, "environment_hit", return_value=None),
              patch.object(mj, "mj_fwdPosition")):
            for pair, limit in [([1, 2], .0001), ([3, 1], .0001), ([2, 3], .00001),
                                ([0, 2], .00001), ([1, 4], .00001), ([4, 5], .00001)]:
                with self.subTest(pair=pair):
                    contact = SimpleNamespace(geom=pair, dist=-limit)
                    self.assertTrue(validate([contact, held])["sim_ok"])
                    self.assertEqual(validate([contact])["failure"], "post_lift_lost_contact")
                    contact.dist -= 1e-7
                    self.assertEqual(validate([contact, held])["failure"], "post_lift_self")

    def test_allow_table_support_only_until_liftoff(self):
        model = SimpleNamespace(geom_bodyid=np.arange(3), body=lambda i: SimpleNamespace(name="hand"),
                                geom=lambda i: SimpleNamespace(name=str(i)))
        table = SimpleNamespace(geom=[1, 2], dist=0.)
        held = SimpleNamespace(geom=[1, 0], dist=-.0001)
        data = SimpleNamespace(qpos=np.zeros(36), contact=[])
        scene = SimpleNamespace(m=model, d=data, hand={0}, robot={0}, obj={1}, mount=set(),
                                obj_adr=29, obstacle_geoms=set(), table_geoms={2})
        states = np.zeros((4, 36))
        states[:, 31] = [.70, .701, .71, .70]

        def contacts(model, data):
            data.contact = [held] if data.qpos[31] > .705 else [held, table]

        with (patch.dict(worker.scenes, {"src": (None, scene, None, None)}),
              patch.object(worker, "margin", return_value=dict(obj_xy_mm=0.)),
              patch.object(worker, "environment_hit", return_value=None),
              patch.object(mj, "mj_fwdPosition", side_effect=contacts)):
            post = dict(start_step=1)
            self.assertTrue(worker.validate("src", None, 1, states[:3], post)["sim_ok"])
            result = worker.validate("src", None, 1, states, post)
            self.assertEqual(result["failure"], "post_lift_object_collision")
            self.assertEqual(result["collision_s"], 3 / 300)
