"""One fixed-weight TrajOpt objective for direct and VAMP initialization."""

import numpy as np
from scipy.interpolate import BSpline, PchipInterpolator
from scipy.sparse import csr_matrix, kron, hstack, vstack, eye
import sco_cpu
from cpu_g3 import Failure
from .robot import start
from .joint_sco import N, J, V, SMOOTH, log_jac, qmat, JointCost, setup
from .grid import via
from .features import Geometry

K = 13
knots = np.r_[np.zeros(3), np.linspace(0, 1, K - 2), np.ones(3)]
basis = BSpline(knots, np.eye(K), 3)
B = basis(np.linspace(0, 1, N))
rates = np.r_[0, (knots[4:-1] - knots[1:-4]) / 3] * 4 * 1.97


def velocities(s, q):
    pos, rot = map(np.array, zip(*(s.fk(t) for t in q)))
    return np.linalg.norm(np.diff(pos, axis=0), axis=1), 2 * np.arccos(
        np.clip(abs((rot[1:] * rot[:-1]).sum(axis=1)), 0, 1)
    )


def timing(s, q):
    lin, ang = velocities(s, q)
    return max(
        1.6,
        np.maximum(lin / 0.124, ang / np.deg2rad(44.8)).sum() * 1.18,
        1.45 * np.abs(q[-1] - q[0]).max() / 1.96,
    )


FINE = basis(np.linspace(0, 1, 3 * (N - 1) + 1))
FREE = FINE.copy()
FREE[:, :2] = 0
FREE[:, -2:] = 0
M = SMOOTH @ kron(csr_matrix(B), eye(J), format="csr")
MF = SMOOTH @ kron(csr_matrix(FREE[::3]), eye(J), format="csr")
# Smoothness stays on the 30-knot grid at both resolutions. Time is a
# separate variable and does not change any arm or finger smoothness weight.
SMOOTH_JAC = hstack([MF.sorted_indices(), csr_matrix((MF.shape[0], 1))], format="csr")
GRE = np.array([knots[j + 1 : j + 4].mean() for j in range(K)])
PIVOT = int(np.argmin(np.abs(GRE - V / (N - 1))))


def coordinates(nodes, pivot):
    """Normalized joint arclength per leg, aligned at TrajOpt's via region."""
    t = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(nodes, axis=0), axis=1))]
    if not 0 < t[pivot] < t[-1]:
        raise Failure("vamp_degenerate_seed")
    u = GRE[PIVOT]
    return np.r_[
        u * t[:pivot] / t[pivot],
        u + (1 - u) * (t[pivot:] - t[pivot]) / (t[-1] - t[pivot]),
    ]


def sample_seed(nodes, t, at):
    return np.stack([np.interp(at, t, col) for col in nodes.T], axis=1)


class Motion:
    def __init__(self, s, goal, alpha, *, vertices=None, via_index=None):
        # A recovery starts near the landed object. No pregrasp waypoint,
        # directional penalty or intermediate IK is needed for this segment.
        self.endpoint_only = alpha is None
        if self.endpoint_only and vertices is not None:
            raise ValueError("Regrasp needs an endpoint seed")
        if not self.endpoint_only and not 0.05 <= alpha <= 0.30:
            raise ValueError("Expected alpha in [0.05, 0.30]")
        if vertices is None:
            if via_index is not None:
                raise ValueError("A via index requires a VAMP path")
            if self.endpoint_only:
                self.cost = JointCost(s, s.goal[:7].copy(), np.array([0., 0., 1.]))
                self.cost.midweights.fill(0.)
                self.q = np.linspace(s.start, goal, N)
            else:
                self.cost, self.q = setup(s, goal, alpha)
            cp = PchipInterpolator(np.arange(N), self.q)(GRE * (N - 1))
            n = 3
        else:
            nodes = np.asarray(vertices, dtype=float)
            if via_index is None or not 0 < via_index < len(nodes) - 1:
                raise ValueError("Expected an interior VAMP via index")
            if not np.allclose(nodes[-1], goal, rtol=0, atol=1e-8):
                raise ValueError("VAMP path does not end at the grasp")
            self.cost = JointCost(s, *via(s.pre, s.goal, alpha))
            u = coordinates(nodes, via_index)
            self.q = sample_seed(nodes, u, np.linspace(0, 1, N))
            cp = sample_seed(nodes, u, GRE)
            n = 1
        self.ref = timing(s, self.q)
        limits = qmat(s)
        cp[:2] = s.start if self.endpoint_only else start
        cp[-2:] = goal
        self.init = np.r_[cp.ravel(), self.ref / 4]
        self.bounds = np.stack(
            [
                np.r_[
                    np.vstack([cp[:2], np.tile(b[:J], (K - 4, 1)), cp[-2:]]).ravel(), v
                ]
                for b, v in zip(limits, [0.3, 2.4])
            ]
        )
        self.calls = 0

        self.geometry = Geometry(self.cost)
        if self.endpoint_only:
            self.geometry.endpoint_only = True
            # Recover the usual arm buffer over the first 60% of the spline.
            # The measured start can be inside the buffer, never outside limits.
            u = np.clip(GRE[2:-2] / .60, 0., 1.)
            weight = 1 - u * u * (3 - 2 * u)
            bounds = self.bounds[:, :-1].reshape(2, K, J)
            bounds[0, 2:-2, :7] -= weight[:, None] * np.maximum(s.bounds[0] - s.start[:7], 0)
            bounds[1, 2:-2, :7] += weight[:, None] * np.maximum(s.start[:7] - s.bounds[1], 0)
        self.substeps = n
        self.points, self.free = (B, FREE[::3]) if n == 1 else (FINE, FREE)
        self.grid = np.arange(len(self.points) - 1)
        self.ids = n * np.arange(V - 3, V + 4)
        self.taper = np.clip(((self.grid + 1) / n - V + 3) / 4, 0.0, 1.0)
        # Match the validated residual scaling at 30 and 88 samples.
        self.limit = np.array([0.116, 0.735]) / len(self.grid)
        self.velweight = np.array([1800.0, 295.0]) * np.sqrt(n / 3)
        self.collision = 470.0 * 3 / n

    def eval(self, x, grad):
        self.calls += 1
        c = self.cost
        cp = boundary(self, x[:-1].reshape(K, J))
        T = 4 * x[-1]
        n, free, grid = self.substeps, self.free, self.grid
        taper, limit, velweight = self.taper, self.limit, self.velweight
        a = self.geometry(self.points @ cp)
        X = M @ cp.ravel()
        # Retain a soft via constraint, with a length-scaled inner radius and weaker
        # attraction along the axis after crossing. Never force a return to the centre.
        t = self.ids
        wa = (c.midweights[t // n] * 198.0)[:, None]
        z = a.z[t]
        omega = (a.rot[t] * c.rotation).as_rotvec()
        fac = np.where(a.ax[t] > 0, 0.22, 1.0)[:, None]
        R = np.eye(3)[None, :, :] - (1 - fac)[:, :, None] * np.outer(c.axis, c.axis)
        omega_w = wa * (7.1 / 155)
        r = np.linalg.norm(z, axis=1)
        unit = z / np.maximum(1.0e-9, r[:, None])
        via = np.einsum("ijk,ik->ij", R, z) * wa
        shell = np.maximum(r - self.geometry.tol, 0) * wa[:, 0] * 0.56
        # Temporal taper plus an actual-entry latch and a spatial approach cone.
        spatial = np.clip((a.ax[:-1] + 0.018) / 0.018, 0, 1) * np.clip(
            1 - np.linalg.norm(a.rad[:-1], axis=1) / 0.045, 0, 1
        )
        gate = np.maximum(taper, np.maximum(a.entered[:-1], spatial))
        if self.endpoint_only:
            gate.fill(0.)
        weight = np.sqrt(gate * n * 3.2 / T) * 374.0
        idx = np.flatnonzero(weight > 0)
        delta = a.dp[idx]
        forward = delta @ c.axis
        Q = c.proj[None, :, :] + np.sqrt(5.0) * (forward < 0)[:, None, None] * np.outer(
            c.axis, c.axis
        )
        Q *= weight[idx, None, None]
        approach = np.einsum("ijk,ik->ij", Q, delta)
        # Native time variable. Dense translation and rotation norm limits.
        speed = a.speed - T * limit
        rate = np.maximum(speed, 0) * velweight
        tm = 0.29 * T
        y = np.r_[
            via.ravel(),
            (omega * omega_w).ravel(),
            shell,
            approach.ravel(),
            rate.ravel(),
            tm,
        ]
        i, k = np.nonzero(a.r > -0.0015)
        h = self.collision * a.r[i, k]
        if not grad:
            return float(X @ X + y @ y + np.maximum(h, 0).sum())

        def armjac(t, J, tprev=None, prev=None):
            d = J[:, :, None, :] * free[t, None, :, None]
            if prev is not None:
                d += prev[:, :, None, :] * free[tprev, None, :, None]
            block = np.zeros((d.shape[0] * d.shape[1], K * 29 + 1))
            block[:, :-1].reshape(-1, K, 29)[:, :, :7] = d.reshape(-1, K, 7)
            return block

        jp, jr = a.j[:, :3, :], a.j[:, 3:, :]
        vjac = armjac(t, wa[:, :, None] * (R @ jp[t]))
        wjac = armjac(
            t, omega_w[:, :, None] * (np.array([log_jac(o) for o in omega]) @ jr[t])
        )
        sjac = armjac(
            t,
            (
                (wa[:, 0] * 0.56 * (r > self.geometry.tol))[:, None, None]
                * unit[:, None, :]
            )
            @ jp[t],
        )
        ajac = armjac(idx + 1, Q @ jp[idx + 1], idx, -Q @ jp[idx])
        ajac[:, -1] = -2 / T * approach.ravel()
        # Derivative of the continuous spatial activation wherever it wins.
        rad = a.rad[idx]
        dist = np.linalg.norm(rad, axis=1)
        longitudinal = np.clip((a.ax[idx] + 0.018) / 0.018, 0, 1)
        transverse = np.clip(1 - dist / 0.045, 0, 1)
        dg = (
            (transverse * ((longitudinal > 0) & (longitudinal < 1)))[:, None]
            * c.axis
            / 0.018
        )
        dg -= longitudinal[:, None] * rad / np.maximum(1.0e-12, dist[:, None]) / 0.045
        dg *= ((spatial[idx] > taper[idx]) & (~a.entered[idx]))[:, None]
        adj = approach[:, :, None] * (0.5 * dg[:, None, :] / gate[idx, None, None])
        ajac += armjac(idx, adj @ jp[idx])
        up, dn = a.velocity_jac()
        rjac = armjac(grid + 1, up, grid, dn)
        rjac[:, -1] = np.tile(-4 * limit, len(grid))
        rjac *= ((speed > 0) * velweight).reshape(-1, 1)
        extras = np.vstack([vjac, wjac, sjac, ajac, rjac, np.r_[np.zeros(K * J), 1.16]])
        gjac = np.c_[
            (self.collision * free[i, :, None] * a.g[i, k, None, :]).reshape(len(i), K * 29),
            np.zeros(len(i)),
        ]
        if a.anchor:
            rows = np.flatnonzero(k == 0)
            anchor = free[a.anchor, :, None] * a.anchor_grad[i[rows], None, :7]
            gjac[:, :-1].reshape(len(i), K, 29)[rows, :, :7] += self.collision * anchor
        mat = vstack([SMOOTH_JAC, csr_matrix(extras), csr_matrix(gjac)], format="csr")
        return np.r_[X, y, h], mat.indptr, mat.indices, mat.data, len(X) + len(y)


def boundary(m, cp):
    # The two repeated endpoint handles on each side are constants, also fixed in the native programs.
    return np.vstack([m.q[0], m.q[0], cp[2:-2], m.q[-1], m.q[-1]])


def samples(T):
    return np.minimum(np.arange(int(np.ceil(T * 30)) + 1) / 30, T)


def solve_sco(m, stats):
    x, status, msg, it, val = sco_cpu.solve(m.init, *m.bounds, m.eval, 62, rates)
    stats.update(status=msg, steps=it, score=val, calls=m.calls)
    if status != 0:
        raise Failure("sco_" + msg)
    cp = boundary(m, np.asarray(x[:-1]).reshape(K, -1))
    T = x[-1] * 4
    stats.update(duration=T, cp=cp.tolist())
    return basis(samples(T) / T) @ cp
