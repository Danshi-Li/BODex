"""Geometry queried at the current iterate, never selected from the initial path."""

import numpy as np
from scipy.spatial.transform import Rotation
from .grid import COS, GAP, TOL, endpoint_gap
from native_geo import query


class Geometry:
    def __init__(self, c):
        self.c = c
        self.endpoint_only = False
        s = c.s
        m = c.model
        m.geom_margin[:] = s.m.geom_margin
        # Enlarge only the world side, never finger-finger manifolds.
        world = ~np.isin(m.geom_bodyid, list(s.robot))
        m.geom_margin[world] = np.maximum(m.geom_margin[world], 0.0048)
        t = self.tag = np.full((m.nbody, m.nbody), -1, np.int32)
        for i in s.robot:
            for j in range(m.nbody):
                if j in s.robot:
                    if {i, j} == s.mount:
                        continue
                    k = 2
                elif i in s.hand:
                    k = 0 if j in s.obj else 1
                else:
                    k = 3 if j in s.obj else 1
                t[i, j] = t[j, i] = k
        self.tol = np.clip(0.24 * np.linalg.norm(c.mid[:3] - s.goal[:3]), 0.001, 0.005)

    def __call__(self, q):
        c = self.c
        a, j, d, g = query(c.model._address, c.d._address, q, c.s.palm, self.tag)
        p = a[:, :3]
        z = p - c.mid[:3]
        hit = (np.sum(z * z, axis=1) <= TOL**2) & (abs(a[:, 3:] @ c.mid[3:]) >= COS)
        self.entered = np.maximum.accumulate(hit)
        pre = np.r_[True, ~self.entered[:-1]]
        goal = np.linalg.norm(p - c.s.goal[:3], axis=1)
        margin = np.zeros_like(d)
        margin[:, 0] = GAP
        margin[:, 1] = c.s.table_clearance
        self.anchor = None
        self.anchor_grad = np.zeros((len(q), 7))
        if self.endpoint_only:
            margin[:, 0], slope = endpoint_gap(goal)
            normal = z / np.maximum(goal[:, None], 1e-10)
            g[:, 0, :7] -= slope[:, None] * np.einsum("ij,ijk->ik", normal, j[:, :3])
            pre.fill(False)
        elif hit.any():
            h = self.anchor = int(hit.argmax())
            width = max(goal[h] - 0.012, 1e-6)
            u = np.clip((goal - 0.012) / width, 0, 1)
            margin[~pre, 0] = GAP * (u * (2 - u))[~pre]
            local = (u > 0) & (u < 1) & ~pre
            gain = 2 * GAP * (1 - u) * local / width
            normal = (p - c.s.goal[:3]) / np.maximum(goal[:, None], 1e-10)
            dr = np.einsum("ij,ijk->ik", normal, j[:, :3])
            g[:, 0, :7] -= gain[:, None] * dr
            if h and width > 1e-6:
                self.anchor_grad = -(gain * u)[:, None] * dr[h]
        off = np.zeros_like(d, dtype=bool)
        off[:, 0] = (~pre) & (goal <= 0.012)
        off[[0, -1]] = True
        self.anchor_grad[off[:, 0]] = 0
        r = margin - d
        r[off] = -0.008
        g[off] = 0
        self.raw = d
        self.a = a
        self.j = j
        self.g = -g
        self.r = r
        self.z = z
        self.ax = z @ c.axis
        self.rad = z - self.ax[:, None] * c.axis
        self.rot = rot = Rotation.from_quat(np.roll(a[:, 3:], -1, axis=1))
        self.dp = np.diff(p, axis=0)
        self.dr = (rot[1:] * rot[:-1].inv()).as_rotvec()
        self.speed = np.stack(
            [np.linalg.norm(self.dp, axis=1), np.linalg.norm(self.dr, axis=1)], 1
        )
        self.unit = np.stack([self.dp, self.dr], 1) / np.maximum(
            1.0e-12, self.speed[:, :, None]
        )
        return self

    def velocity_jac(self):
        j = self.j.reshape(-1, 2, 3, 7)
        return (
            np.einsum("ijk,ijkl->ijl", self.unit, j[1:]),
            -np.einsum("ijk,ijkl->ijl", self.unit, j[:-1]),
        )
