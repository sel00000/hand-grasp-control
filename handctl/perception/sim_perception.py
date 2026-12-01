"""Perception stand-in for the simulation: a partial point cloud of the object as one RGB-D camera would
see it, a primitive fit, the support height, and the two visual checks the sequencer asks for.
It reads the simulator's ground truth, adds noise, and hides what the camera cannot see."""
from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.spatial import ConvexHull

from ..hal.sim_mujoco import SimWorld
from ..types import PrimitiveFit, SceneState


def _surface_points(shape: str, size, n: int = 600, rng=None):
    """Points and outward normals on the solid's surface, in the object frame."""
    rng = rng or np.random.default_rng(0)
    if shape in ("sphere", "ellipsoid"):
        k = np.arange(n) + 0.5
        phi = np.arccos(1 - 2 * k / n)
        th = np.pi * (1 + 5 ** 0.5) * k
        unit = np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], axis=1)
        if shape == "sphere":
            return size[0] * unit, unit
        axes = np.asarray(size[:3], float)
        pts = unit * axes
        nrm = pts / axes ** 2                       # gradient of the ellipsoid's equation
        return pts, nrm / np.linalg.norm(nrm, axis=1, keepdims=True)
    if shape == "capsule":
        r, h = size[0], size[1]
        side, side_n = _surface_points("cylinder", (r, h), n=n // 2, rng=rng)
        keep = np.abs(side_n[:, 2]) < 0.5           # the cylinder's side only
        cap, cap_n = _surface_points("sphere", (r,), n=n // 2)
        cap = cap + np.sign(cap[:, 2:3]) * np.array([[0.0, 0.0, h]])
        return np.vstack([side[keep], cap]), np.vstack([side_n[keep], cap_n])
    if shape == "cylinder":
        r, h = size[0], size[1]
        ns = int(n * 0.7)
        th = rng.uniform(0, 2 * np.pi, ns)
        z = rng.uniform(-h, h, ns)
        side = np.stack([r * np.cos(th), r * np.sin(th), z], axis=1)
        side_n = np.stack([np.cos(th), np.sin(th), np.zeros(ns)], axis=1)
        nc = n - ns
        rr = r * np.sqrt(rng.uniform(0, 1, nc))
        tc = rng.uniform(0, 2 * np.pi, nc)
        sgn = np.where(np.arange(nc) % 2 == 0, 1.0, -1.0)
        cap = np.stack([rr * np.cos(tc), rr * np.sin(tc), sgn * h], axis=1)
        cap_n = np.stack([np.zeros(nc), np.zeros(nc), sgn], axis=1)
        return np.vstack([side, cap]), np.vstack([side_n, cap_n])
    hx, hy, hz = size[0], size[1], size[2]
    pts, nrm = [], []
    per = n // 6
    for axis, half in enumerate((hx, hy, hz)):
        for sgn in (1.0, -1.0):
            uv = rng.uniform(-1, 1, (per, 2))
            p = np.zeros((per, 3))
            others = [a for a in range(3) if a != axis]
            p[:, axis] = sgn * half
            p[:, others[0]] = uv[:, 0] * (hx, hy, hz)[others[0]]
            p[:, others[1]] = uv[:, 1] * (hx, hy, hz)[others[1]]
            nn = np.zeros((per, 3))
            nn[:, axis] = sgn
            pts.append(p)
            nrm.append(nn)
    return np.vstack(pts), np.vstack(nrm)


def _object_points(spec, rng):
    """Surface points and normals of an object in its body frame (all parts of a composite)."""
    if spec.shape != "composite":
        return _surface_points(spec.shape, spec.size, rng=rng)
    pts, nrm = [], []
    for part in spec.parts:
        p, n = _surface_points(part["shape"], part["size"], n=350, rng=rng)
        pts.append(p + np.asarray(part.get("pos", (0.0, 0.0, 0.0)), float))
        nrm.append(n)
    return np.vstack(pts), np.vstack(nrm)


class SimPerception:
    def __init__(self, world: SimWorld, hand_center_local, camera_pos=(-0.25, -0.55, 0.85), noise: float = 0.001,
                 fail_captures: int = 0):
        self.w = world
        self.c_local = np.asarray(hand_center_local, float)
        self.camera_pos = np.asarray(camera_pos, float)
        self.noise = noise
        self.fail_captures = fail_captures          # fault injection: the first n shots are unusable
        self.blind = False                          # fault injection: the visual checks return None
        self._z_seen: Optional[float] = None        # height of the object when it was last captured

    def capture(self, now: float) -> Optional[SceneState]:
        if self.fail_captures > 0:
            self.fail_captures -= 1
            return None
        w, spec = self.w, self.w.obj_spec
        pos, R = w.object_pos(), w.object_R()
        pts, nrm = _object_points(spec, w.rng)
        pw = pos + pts @ R.T
        nw = nrm @ R.T
        visible = np.einsum("ij,ij->i", nw, self.camera_pos - pw) > 0.0
        pw = pw[visible]
        pw = pw + w.rng.normal(0.0, self.noise, pw.shape)
        if len(pw) < 20:
            return None
        hull = ConvexHull(pw)
        # the solid that shape completion reports: the object itself, or its graspable part (a bulb's globe)
        shape, size, offset = spec.shape, spec.size, np.zeros(3)
        if spec.fit is not None:
            shape, size = spec.fit["shape"], spec.fit["size"]
            offset = np.asarray(spec.fit.get("offset", (0.0, 0.0, 0.0)), float)
        fit_pos = pos + R @ offset
        if w.sp.fit_noise > 0:
            fit_pos = fit_pos + w.rng.normal(0.0, w.sp.fit_noise, 3)
        size = np.asarray(size, float)
        if w.sp.fit_size_noise > 0:                              # the fitted solid is a little too big or too small
            size = size * (1.0 + float(w.rng.normal(0.0, w.sp.fit_size_noise)))
        fit = PrimitiveFit(shape=shape, size=size, pos=fit_pos, R=R)
        table = w.sp.table_height
        if w.sp.table_noise > 0:                                 # the plane fit of the table is a little off
            table = table + float(w.rng.normal(0.0, w.sp.table_noise))
        self._z_seen = float(pos[2])
        return SceneState(stamp=now, points=pw, support_z=table + spec.support_offset, centroid=pw.mean(axis=0),
                          primitive=fit, hull_eq=hull.equations.copy(),
                          table_z=table if spec.support_offset else None)

    def _silent(self) -> bool:
        """The camera cannot answer this time (fault injection, or the hand hides the object)."""
        p = self.w.sp.vision_none_prob
        return self.blind or (p > 0 and float(self.w.rng.random()) < p)

    def hand_empty(self) -> Optional[bool]:
        """The object is not near the hand any more. Only what a camera can see: positions, no contact forces."""
        if self._silent():
            return None
        arm = self.w.arm.read()
        centre = arm.p + arm.R @ self.c_local
        return bool(np.linalg.norm(self.w.object_pos() - centre) > 0.12)

    def object_lifted(self, min_rise: float) -> Optional[bool]:
        """The object is at least min_rise above where it was when last captured (the camera follows its height;
        the error of that is fit_noise)."""
        if self._silent() or self._z_seen is None:
            return None
        z = float(self.w.object_pos()[2])
        if self.w.sp.fit_noise > 0:
            z += float(self.w.rng.normal(0.0, self.w.sp.fit_noise))
        return bool(z - self._z_seen >= min_rise)

    def object_in_place(self, xyz: np.ndarray, tol: float) -> Optional[bool]:
        if self.blind:                              # (asked after the retreat: the hand does not hide the object)
            return None
        pos = self.w.object_pos()
        return bool(np.linalg.norm(pos[:2] - np.asarray(xyz)[:2]) < tol and abs(pos[2] - xyz[2]) < tol
                    and self.w.object_speed() < 0.05)
