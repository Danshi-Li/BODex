"""G3 posture sampling shared by the CPU and cuRobo approach planners."""

import gc
from contextlib import contextmanager
import math
import os
import warnings
import xml.etree.ElementTree as ET

import numpy as np
import torch

from curobo.util.logger import log_warn

# Fixed joints of the G3 URDF. Head joints are at 0. Leg joints use the ready
# pose, and each trajectory adds a sampled rotation about the joint axis.
_G3_HEAD_JOINTS = ("head_joint1", "head_joint2")
_G3_LEG_JOINTS = ("leg_joint1", "leg_joint2", "leg_joint3")
_G3_LEG_OFFSET = np.array([0.02, 0.07, 0.05])
# Below about -6 the crouched arm starts within INIT_CLEARANCE of the table for
# nearly every scene; above about +4 IK misses most grasps.
_G3_LEG_SCALE_RANGE = (-6.0, 4.0)
_GOLDEN = (math.sqrt(5.0) - 1.0) / 2.0


def _rpy_matrix(rpy):
    """URDF fixed-axis rpy: R = Rz(yaw) Ry(pitch) Rx(roll)."""
    roll, pitch, yaw = rpy
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
    )


class G3PostureSampler:
    """Draws a new G3 head/leg posture for every trajectory.

    The robot models are built once from the nominal URDF. A posture is applied
    by overwriting the fixed transforms of the head and leg joints in every live
    kinematics model of the arm (MotionGen and its solvers, IK, RobotWorld), in
    place, so captured CUDA graphs stay valid. Postures are the joint-axis
    rotations in _G3_HEAD_JOINTS + _G3_LEG_JOINTS order, which evaluation and
    rendering apply to the same fixed joints of the G3 MJCF.

    ``shoulder`` is the origin of ``shoulder_link`` in the robot root frame at
    the current posture, for the reach checks that use G3_SHOULDER_POS.
    """

    def __init__(self, urdf_path, shoulder_link, nominal_shoulder, seed=None):
        if seed is None:
            seed = os.environ.get("BODEX_G3_POSTURE_SEED")
        self._rng = (
            np.random.default_rng(int(seed))
            if seed is not None and seed != ""
            else np.random.default_rng()
        )
        # Leg scales follow a golden-ratio sequence from a random start, so any
        # run of consecutive trajectories covers the range evenly.
        self._leg_u = float(self._rng.uniform())
        root = ET.parse(urdf_path).getroot()
        joint_of = {j.find("child").get("link"): j for j in root.findall("joint")}
        self._origin = {}
        for name in _G3_HEAD_JOINTS + _G3_LEG_JOINTS:
            joint = root.find(f"./joint[@name='{name}']")
            self._origin[joint.find("child").get("link")] = _joint_origin(joint)
        self._shoulder_chain = []
        link = shoulder_link
        while link in joint_of:
            self._shoulder_chain.insert(0, (link, _joint_origin(joint_of[link])))
            link = joint_of[link].find("parent").get("link")
        self._targets = {}
        self._banks = {}
        self.posture = np.zeros(len(self._origin))
        self.scale = 0.0
        self.shoulder = self._shoulder_pos()
        if not np.allclose(self.shoulder, nominal_shoulder, atol=1e-3):
            raise RuntimeError(
                f"{shoulder_link} at {self.shoulder} in {urdf_path}, expected {nominal_shoulder}"
            )

    def register_models(self):
        """Find kinematics models built since the last call and give them the current posture."""
        from curobo.cuda_robot_model.types import KinematicsTensorConfig

        with warnings.catch_warnings():
            # isinstance on deprecated torch.distributed aliases emits FutureWarning.
            warnings.simplefilter("ignore", FutureWarning)
            models = [obj for obj in gc.get_objects() if isinstance(obj, KinematicsTensorConfig)]
        for obj in models:
            idx_map = obj.link_name_to_idx_map or {}
            if not all(link in idx_map for link in self._origin):
                continue
            ft = obj.fixed_transforms
            if ft.data_ptr() in self._targets:
                continue
            rows = [idx_map[link] for link in self._origin]
            nominal = torch.as_tensor(np.stack(list(self._origin.values())), dtype=ft.dtype)
            if not torch.allclose(ft[rows].cpu(), nominal, atol=1e-5):
                raise RuntimeError("G3 kinematics model does not match the nominal URDF joints")
            self._targets[ft.data_ptr()] = (ft, rows)
        log_warn(f"G3 posture applies to {len(self._targets)} kinematics models")
        self._write()

    @contextmanager
    def batch(self, postures):
        """Give each environment its own fixed transforms, stable across graph replays."""
        previous = self.posture
        matrices = []
        for posture in postures:
            self.posture = np.asarray(posture).reshape(len(self._origin))
            matrices.append(np.stack(list(self._posed().values())))
        self.posture = previous
        matrices = np.stack(matrices)
        try:
            for ptr, (ft, rows) in self._targets.items():
                if ptr not in self._banks:
                    self._banks[ptr] = ft.unsqueeze(0).repeat(len(postures), 1, 1, 1)
                bank = self._banks[ptr]
                if bank.shape[0] != len(postures):
                    raise ValueError("Cannot change CUDA graph batch size")
                bank[:, rows] = torch.as_tensor(matrices, dtype=ft.dtype, device=ft.device)
                ft.g3_batch_transforms = bank
            yield
        finally:
            for ft, _ in self._targets.values():
                if hasattr(ft, "g3_batch_transforms"):
                    del ft.g3_batch_transforms

    def next(self):
        """Draw the posture of the next trajectory and write it into every model."""
        self._leg_u = (self._leg_u + _GOLDEN) % 1.0
        lo, hi = _G3_LEG_SCALE_RANGE
        self.scale = lo + (hi - lo) * self._leg_u
        head = np.array([self._rng.uniform(-0.5, 0.5), self._rng.uniform(0.2, 0.49)])
        return self.apply(np.concatenate([head, self.scale * _G3_LEG_OFFSET]))

    def apply(self, posture):
        """Use an existing scene's posture without advancing the sampler."""
        self.posture = np.asarray(posture, dtype=float).reshape(len(self._origin))
        self.shoulder = self._shoulder_pos()
        self._write()
        return self.posture

    def _posed(self):
        """Fixed transforms of the posture joints, keyed by child link."""
        out = {}
        for (link, mat), delta in zip(self._origin.items(), self.posture):
            c, s = np.cos(delta), np.sin(delta)
            rot = np.eye(4)
            rot[:2, :2] = [[c, -s], [s, c]]
            out[link] = mat @ rot
        return out

    def _shoulder_pos(self):
        posed = self._posed()
        mat = np.eye(4)
        for link, origin in self._shoulder_chain:
            mat = mat @ posed.get(link, origin)
        return mat[:3, 3]

    def _write(self):
        mats = np.stack(list(self._posed().values()))
        for ft, rows in self._targets.values():
            ft[rows] = torch.as_tensor(mats, dtype=ft.dtype, device=ft.device)


def _joint_origin(joint):
    origin = joint.find("origin")
    mat = np.eye(4)
    if origin is not None:
        mat[:3, :3] = _rpy_matrix([float(v) for v in origin.get("rpy", "0 0 0").split()])
        mat[:3, 3] = [float(v) for v in origin.get("xyz", "0 0 0").split()]
    return mat


def load_batched_kinematics():
    """Build a separate extension, never overwrite the installed cuRobo binary."""
    from curobo.curobolib import kinematics
    from curobo.util_file import add_cpp_path
    from torch.utils.cpp_extension import load

    kinematics.kinematics_fused_cu = load(
        name="g3_env_kinematics",
        sources=add_cpp_path(["kinematics_fused_cuda.cpp", "kinematics_fused_kernel.cu"]),
    )
