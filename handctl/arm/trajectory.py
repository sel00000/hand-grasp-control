"""Wrist trajectories: straight line with a trapezoidal speed profile (acceleration limited), rotation
interpolated over the same time; and a stopping ramp."""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

G_VEC = np.array([0.0, 0.0, -9.81])


def gamma_of(a: np.ndarray) -> float:
    """B.8: |a - g| / |g| for a planned wrist acceleration a."""
    return float(np.linalg.norm(a - G_VEC) / 9.81)


class LineTraj:
    def __init__(self, p0, p1, v_max: float, a_max: float, R0=None, R1=None, w_max: float = 1.0):
        self.p0, self.p1 = np.asarray(p0, float).copy(), np.asarray(p1, float).copy()
        d = self.p1 - self.p0
        self.L = float(np.linalg.norm(d))
        self.dir = d / self.L if self.L > 1e-9 else np.zeros(3)
        self.a = max(a_max, 1e-6)
        v = max(v_max, 1e-6)
        if self.L < v * v / self.a:                     # never reaches v_max: triangular profile
            v = np.sqrt(self.L * self.a)
        self.v = v
        self.t_a = v / self.a
        self.t_c = max(self.L / v - self.t_a, 0.0) if v > 1e-9 else 0.0
        t_lin = 2.0 * self.t_a + self.t_c if self.L > 1e-9 else 0.0
        self.R0 = np.eye(3) if R0 is None else np.asarray(R0, float)
        self.R1 = self.R0 if R1 is None else np.asarray(R1, float)
        self.rotvec = Rotation.from_matrix(self.R0.T @ self.R1).as_rotvec()
        t_rot = float(np.linalg.norm(self.rotvec)) / w_max * 1.5
        self.T = max(t_lin, t_rot)

    def _s(self, t: float):
        """Arc length, speed, acceleration along the line at time t."""
        if self.L <= 1e-9:
            return 0.0, 0.0, 0.0
        t = float(np.clip(t, 0.0, 2.0 * self.t_a + self.t_c))
        if t < self.t_a:
            return 0.5 * self.a * t * t, self.a * t, self.a
        if t < self.t_a + self.t_c:
            return 0.5 * self.a * self.t_a ** 2 + self.v * (t - self.t_a), self.v, 0.0
        td = 2.0 * self.t_a + self.t_c - t
        if td <= 0.0:
            return self.L, 0.0, 0.0
        return self.L - 0.5 * self.a * td * td, self.a * td, -self.a

    def sample(self, t: float):
        s, v, a = self._s(t)
        x = float(np.clip(t / self.T, 0.0, 1.0)) if self.T > 1e-9 else 1.0
        blend = x * x * (3.0 - 2.0 * x)
        R = self.R0 @ Rotation.from_rotvec(blend * self.rotvec).as_matrix()
        return self.p0 + s * self.dir, v * self.dir, a * self.dir, R

    def accel(self, t: float) -> np.ndarray:
        if t < 0.0:
            return np.zeros(3)
        return self._s(t)[2] * self.dir

    def done(self, t: float) -> bool:
        return t >= self.T


class StopTraj:
    """Decelerate from (p, v) at a_stop, then stay."""

    def __init__(self, p, v, R, a_stop: float):
        self.p0 = np.asarray(p, float).copy()
        speed = float(np.linalg.norm(v))
        self.dir = np.asarray(v, float) / speed if speed > 1e-9 else np.zeros(3)
        self.v0, self.a = speed, max(a_stop, 1e-6)
        self.T = speed / self.a
        self.R = np.asarray(R, float)
        self.p1 = self.p0 + self.dir * (speed * speed / (2.0 * self.a))

    def sample(self, t: float):
        if t >= self.T:
            return self.p1.copy(), np.zeros(3), np.zeros(3), self.R
        v = self.v0 - self.a * t
        return self.p0 + self.dir * (self.v0 * t - 0.5 * self.a * t * t), v * self.dir, -self.a * self.dir, self.R

    def accel(self, t: float) -> np.ndarray:
        return -self.a * self.dir if 0.0 <= t < self.T else np.zeros(3)

    def done(self, t: float) -> bool:
        return t >= self.T


class ChainTraj:
    """Segments run one after the other (used to brake before a new move starts)."""

    def __init__(self, segments):
        self.segments = [seg for seg in segments if seg is not None]
        self.T = float(sum(seg.T for seg in self.segments))

    def _at(self, t: float):
        for seg in self.segments[:-1]:
            if t < seg.T:
                return seg, t
            t -= seg.T
        return self.segments[-1], t

    def sample(self, t: float):
        seg, ts = self._at(max(t, 0.0))
        return seg.sample(ts)

    def accel(self, t: float) -> np.ndarray:
        if t < 0.0:
            return np.zeros(3)
        seg, ts = self._at(t)
        return seg.accel(ts)

    def done(self, t: float) -> bool:
        return t >= self.T
