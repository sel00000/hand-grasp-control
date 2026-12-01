"""Offline synthesis of fingertip grasp templates for the Wuji left hand (kinematics + static check).

Run as a script:
    python -m handctl.planning.grasp_synth [--no-render] [--only tripod,quad]
It writes configs/grasps_left.yaml (pads + templates) and pictures to runs/grasp_synth/.

Frames: everything is in the hand mount frame `l_mount` (= MuJoCo world here, the hand is fixed at the origin).
At q = 0 the fingers point along -z, the palm faces -y, the thumb is on the +x side.

Template family: q(s) = q_wide + s (q_tips - q_wide), s in [0, 1] (types.GraspTemplate).
"""
from __future__ import annotations

import argparse
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import mujoco
import numpy as np
import yaml
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull

from ..params import CODE_ROOT, DEFAULT_HAND_XML
from ..types import FINGER_NAMES, N_JOINTS, GraspTemplate, Pad, Role, fsl

YAML_PATH = CODE_ROOT / "configs" / "grasps_left.yaml"
PIC_DIR = CODE_ROOT / "runs" / "grasp_synth"

# body-name stem of each finger in the vendor model
_STEM = ("thumb", "index_finger", "middle_finger", "ring_finger", "pinky")
JOINT_MARGIN = 0.05            # rad, required distance from every joint limit
PAD_PATCH_DEG = 40.0           # hull facets within this angle of the palmar direction form the pad patch
TIP_DIST = 0.0058              # tip contact point: palmar hull point this far (straight line) from the fingertip site


def pad_body(i: int) -> str:
    return f"l_{_STEM[i]}_tip_sensor_frame"


# ============================================================================= pads from the meshes


def _quat2mat(q) -> np.ndarray:
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.asarray(q, float))
    return R.reshape(3, 3)


def _collision_geom(m: mujoco.MjModel, body_id: int) -> int:
    gs = [g for g in range(m.ngeom) if m.geom_bodyid[g] == body_id and m.geom_contype[g] | m.geom_conaffinity[g]]
    if len(gs) != 1:
        raise RuntimeError(f"expected one collision geom in body {m.body(body_id).name}, found {len(gs)}")
    return gs[0]


def mesh_vertices_in_body(m: mujoco.MjModel, geom: int) -> np.ndarray:
    """Vertices of a mesh geom in its body's frame (MuJoCo re-centres meshes; geom pos/quat undo that)."""
    mid = m.geom_dataid[geom]
    va, vn = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
    V = m.mesh_vert[va:va + vn].astype(float)
    return V @ _quat2mat(m.geom_quat[geom]).T + m.geom_pos[geom]


def find_pad(m: mujoco.MjModel, i: int) -> Pad:
    """Pad centre and outward normal of finger i, in the tip sensor body's frame.

    Method: the collision shape MuJoCo uses is the convex hull of the pad mesh. The palmar direction of the
    distal link is -y of its frame for every finger (all flexion axes are -x, the finger runs along -z, so
    flexion moves the tip towards -y). The pad patch = hull facets whose outward normal is within
    PAD_PATCH_DEG of that direction. Its area-weighted centroid lies inside the (curved) patch; it is pushed
    out along the patch's mean normal onto the hull surface. The normal reported is the area-weighted mean
    normal of the hull facets within 3 mm of that surface point (the local surface normal).
    """
    body = m.body(pad_body(i)).id
    V = mesh_vertices_in_body(m, _collision_geom(m, body))
    hull = ConvexHull(V)
    eq = hull.equations                       # n.x + d <= 0 inside, n outward unit
    T = V[hull.simplices]
    area = 0.5 * np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1)
    cen = T.mean(axis=1)
    palmar = np.array([0.0, -1.0, 0.0])
    sel = eq[:, :3] @ palmar > math.cos(math.radians(PAD_PATCH_DEG))
    c = (cen[sel] * area[sel, None]).sum(0) / area[sel].sum()
    nbar = (eq[sel, :3] * area[sel, None]).sum(0)
    nbar /= np.linalg.norm(nbar)
    # ray c + t nbar to the hull boundary (c is inside: the hull is convex)
    den = eq[:, :3] @ nbar
    num = -(eq[:, :3] @ c + eq[:, 3])
    t = np.min(num[den > 1e-9] / den[den > 1e-9])
    p = c + t * nbar
    near = np.linalg.norm(cen - p, axis=1) < 0.003
    n = (eq[near, :3] * area[near, None]).sum(0)
    n /= np.linalg.norm(n)
    return Pad(body=pad_body(i), pos=p, normal=n)


def find_tip_point(m: mujoco.MjModel, i: int, dist: float = TIP_DIST) -> Pad:
    """Contact point of finger i for fingertip-end pinches, in the tip sensor body's frame.

    The palmar profile of the hull of the pad mesh in the symmetry plane of the finger (x = site x) is walked
    from the very end of the finger (the fingertip site, as for `reach`) towards the base until it is `dist`
    away from the site in a straight line: that is the point on the curve that runs from the pad into the tip
    end, within 6 mm of the tip end. The normal is the area-weighted mean normal of the hull facets within
    1.5 mm of that point (the local surface normal; it leans towards the tip, about 35-45 deg off the pad's).
    """
    body = m.body(pad_body(i)).id
    V = mesh_vertices_in_body(m, _collision_geom(m, body))
    hull = ConvexHull(V)
    eq = hull.equations
    T = V[hull.simplices]
    area = 0.5 * np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1)
    cen = T.mean(axis=1)
    site = m.site_pos[m.site(f"l_{_STEM[i]}_tip").id].copy()
    u = np.array([0.0, 1.0, 0.0])
    best = None
    for z in np.arange(V[:, 2].min() + 0.0002, V[:, 2].min() + 0.016, 0.0001):
        p0 = np.array([site[0], -0.05, z])
        den, num = eq[:, :3] @ u, -(eq[:, :3] @ p0 + eq[:, 3])
        q = p0 + np.max(num[den < -1e-9] / den[den < -1e-9]) * u          # palmar-most hull point at this z
        if np.linalg.norm(q - site) >= dist:
            best = q
            break
    if best is None:
        raise RuntimeError(f"no tip point found on finger {i}")
    near = np.linalg.norm(cen - best, axis=1) < 0.0015
    n = (eq[near, :3] * area[near, None]).sum(0)
    n /= np.linalg.norm(n)
    return Pad(body=pad_body(i), pos=best, normal=n)


# ============================================================================= hand kinematics


class Hand:
    """The vendor left hand, fixed at the origin; kinematics of the pads, self-collision, objects."""

    def __init__(self, xml: str | Path = DEFAULT_HAND_XML, objects: Optional[dict] = None):
        self.xml = str(xml)
        spec = mujoco.MjSpec.from_file(self.xml)
        self.obj_names = []
        if objects:
            for name, (kind, size) in objects.items():
                # a free joint, not a mocap body: mocap bodies are welded to the world like the hand's palm,
                # and MuJoCo never collides two world-welded bodies (palm-object contacts would be missed)
                b = spec.worldbody.add_body(name=name)
                b.add_freejoint(name=name + "_free")
                gtype = {"box": mujoco.mjtGeom.mjGEOM_BOX, "sphere": mujoco.mjtGeom.mjGEOM_SPHERE,
                         "cylinder": mujoco.mjtGeom.mjGEOM_CYLINDER,
                         "ellipsoid": mujoco.mjtGeom.mjGEOM_ELLIPSOID}[kind]
                full = np.zeros(3)
                full[:len(size)] = size
                b.add_geom(name=name, type=gtype, size=full, rgba=[0.95, 0.55, 0.15, 0.55], group=0)
                self.obj_names.append(name)
        self._add_render_assets(spec)
        spec.visual.global_.offwidth = 900
        spec.visual.global_.offheight = 700
        self.m = spec.compile()
        # lighter colours for readable pictures (rendering only; collision geoms are unaffected)
        for mat, rgba in (("matte_black", [0.32, 0.34, 0.38, 1]), ("sensor_pad", [0.10, 0.45, 0.85, 1]),
                          ("metal_silver", [0.78, 0.80, 0.83, 1])):
            mid = self.m.material(mat).id
            self.m.mat_rgba[mid] = rgba
            self.m.geom_rgba[self.m.geom_matid == mid] = rgba     # geom rgba overrides the material's
        self.d = mujoco.MjData(self.m)
        m = self.m
        self.lo = m.jnt_range[:N_JOINTS, 0].copy()
        self.hi = m.jnt_range[:N_JOINTS, 1].copy()
        self.pads = [find_pad(m, i) for i in range(5)]
        self.tip_points = [find_tip_point(m, i) for i in range(5)]
        self.contact = self.pads                       # the contact point set the kinematics report: pads | tip points
        self.pad_bid = [m.body(p.body).id for p in self.pads]
        self.tip_sid = [m.site(f"l_{st}_tip").id for st in _STEM]
        self.hand_geoms = np.array([g for g in range(m.ngeom)
                                    if m.geom_bodyid[g] != 0 and m.body(m.geom_bodyid[g]).name.startswith("l_")
                                    and (m.geom_contype[g] | m.geom_conaffinity[g])])
        self._hand_bodies = set(int(m.geom_bodyid[g]) for g in self.hand_geoms)
        self.obj_geom = {n: m.geom(n).id for n in self.obj_names}
        self.obj_qadr = {n: m.jnt_qposadr[m.joint(n + "_free").id] for n in self.obj_names}
        self.place_object(None)
        self._sample_surfaces()

    def _sample_surfaces(self, spacing: float = 0.002) -> None:
        """Points on the convex hull of every hand collision geom (body frame), for clearance terms."""
        rng = np.random.default_rng(0)
        self.surf_bid, self.surf_pts = [], []
        for g in self.hand_geoms:
            V = mesh_vertices_in_body(self.m, g)
            hull = ConvexHull(V)
            T = V[hull.simplices]
            area = 0.5 * np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1)
            n = int(min(600, max(60, area.sum() / spacing ** 2)))
            k = rng.choice(len(T), n, p=area / area.sum())
            u, v = rng.random(n), rng.random(n)
            flip = u + v > 1
            u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
            pts = T[k, 0] + u[:, None] * (T[k, 1] - T[k, 0]) + v[:, None] * (T[k, 2] - T[k, 0])
            self.surf_bid.append(self.m.geom_bodyid[g])
            self.surf_pts.append(np.vstack([pts, V[hull.vertices]]))

    def surface_points(self) -> list[tuple[int, np.ndarray]]:
        """(body id, (n, 3) hand-frame points) for every hand collision geom at the current kinematics."""
        out = []
        for b, pts in zip(self.surf_bid, self.surf_pts):
            out.append((b, pts @ self.d.xmat[b].reshape(3, 3).T + self.d.xpos[b]))
        return out

    @staticmethod
    def _add_render_assets(spec):
        spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
                         builtin=mujoco.mjtBuiltin.mjBUILTIN_FLAT, rgb1=[1, 1, 1], rgb2=[1, 1, 1],
                         width=64, height=64)
        for name, light_dir in (("key", [-0.5, -0.6, -1.0]), ("fill", [0.6, 0.6, 0.6]), ("side", [-1, 0.3, 0.2])):
            spec.worldbody.add_light(name=name, pos=-0.5 * np.asarray(light_dir, float), dir=light_dir,
                                     diffuse=[0.55, 0.55, 0.55], specular=[0.1, 0.1, 0.1])

    # ------------------------------------------------------------------ kinematics
    def set_q(self, q: np.ndarray) -> None:
        self.d.qpos[:N_JOINTS] = q
        mujoco.mj_kinematics(self.m, self.d)

    def use_points(self, kind: str) -> None:
        """Select the contact points of `pads_at` / `pad_world`: "pads" (pad centres) or "tips" (tip end points)."""
        self.contact = {"pads": self.pads, "tips": self.tip_points}[kind]

    def pad_world(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        b = self.pad_bid[i]
        R = self.d.xmat[b].reshape(3, 3)
        return self.d.xpos[b] + R @ self.contact[i].pos, R @ self.contact[i].normal

    def tip_world(self, i: int) -> np.ndarray:
        """Fingertip site (the very end of the finger) at the current kinematics."""
        return self.d.site_xpos[self.tip_sid[i]].copy()

    def pads_at(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(5, 3) contact points (pad centres or tip points, see use_points) and (5, 3) normals at posture q."""
        self.set_q(q)
        P, N = zip(*(self.pad_world(i) for i in range(5)))
        return np.array(P), np.array(N)

    # ------------------------------------------------------------------ contacts
    def contacts(self, q: np.ndarray) -> list[tuple[str, str, float]]:
        """All contacts at q: (body1, body2, dist)."""
        self.d.qpos[:N_JOINTS] = q
        mujoco.mj_forward(self.m, self.d)
        out = []
        for c in self.d.contact[:self.d.ncon]:
            out.append((self.m.body(self.m.geom_bodyid[c.geom1]).name,
                        self.m.body(self.m.geom_bodyid[c.geom2]).name, float(c.dist)))
        return out

    def self_penetration(self, q: np.ndarray, margin: float = 0.002) -> float:
        """Sum over hand-hand geom pairs of (margin - distance) for pairs closer than margin (0 = clear)."""
        hg = self.hand_geoms
        self.m.geom_margin[hg] = margin
        self.d.qpos[:N_JOINTS] = q
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_collision(self.m, self.d)
        self.m.geom_margin[hg] = 0.0
        tot = 0.0
        for c in self.d.contact[:self.d.ncon]:
            b1, b2 = self.m.geom_bodyid[c.geom1], self.m.geom_bodyid[c.geom2]
            if b1 in self._hand_bodies and b2 in self._hand_bodies:
                tot += max(0.0, margin - float(c.dist))
        return tot

    def self_contacts(self, q: np.ndarray) -> list[tuple[str, str, float]]:
        return [c for c in self.contacts(q) if c[0].startswith("l_") and c[1].startswith("l_")]

    def place_object(self, name: Optional[str], pos=None, R=None) -> None:
        for k, n in enumerate(self.obj_names):          # park every object far away, apart from each other
            a = self.obj_qadr[n]
            self.d.qpos[a:a + 7] = [10.0, 10.0 * (k + 1), 10.0, 1, 0, 0, 0]
        if name is not None:
            a = self.obj_qadr[name]
            quat = np.zeros(4)
            mujoco.mju_mat2Quat(quat, np.asarray(R, float).reshape(9))
            self.d.qpos[a:a + 3] = pos
            self.d.qpos[a + 3:a + 7] = quat

    def object_contacts(self, q: np.ndarray, name: str) -> dict[str, float]:
        """Hand body -> deepest signed distance to the object (only bodies in contact)."""
        res: dict[str, float] = {}
        for b1, b2, dist in self.contacts(q):
            if name in (b1, b2):
                hb = b2 if b1 == name else b1
                res[hb] = min(res.get(hb, np.inf), dist)
        return res


# ============================================================================= pictures


class Painter:
    """Offscreen pictures of the hand: light background, collision shapes hidden, pad markers drawn."""

    W, H = 900, 700

    def __init__(self, hand: Hand):
        self.hand = hand
        self.r = mujoco.Renderer(hand.m, self.H, self.W)
        self.opt = mujoco.MjvOption()
        self.opt.geomgroup[:] = 0
        self.opt.geomgroup[0] = 1               # objects
        self.opt.geomgroup[1] = 1               # visual meshes
        hand.m.vis.headlight.ambient[:] = 0.35
        hand.m.vis.headlight.diffuse[:] = 0.45

    def _marker(self, scn, gtype, size, pos, mat, rgba):
        if scn.ngeom >= scn.maxgeom:
            return
        g = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(g, gtype, np.asarray(size, float), np.asarray(pos, float),
                            np.asarray(mat, float).reshape(9), np.asarray(rgba, np.float32))
        scn.ngeom += 1

    def _arrow(self, scn, p, v, rgba, width=0.0012):
        g_from, g_to = np.asarray(p, float), np.asarray(p, float) + np.asarray(v, float)
        if scn.ngeom >= scn.maxgeom:
            return
        g = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3), np.eye(3).reshape(9),
                            np.asarray(rgba, np.float32))
        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, width, g_from, g_to)
        scn.ngeom += 1

    def shot(self, q, path, view: str, axes: Optional[tuple] = None, obj: Optional[tuple] = None,
             lookat=None, distance: float = 0.30, label: str = "", plane: Optional[tuple] = None):
        """view: 'thumb' (from +x, looking -x), 'below' (from below along the approach axis), 'front'
        (from -y, the palm side), 'iso'. axes = (center, opposition_axis, approach_axis) to draw;
        plane = (point, unit normal) of a support plane to draw as a thin translucent slab (not in 'below')."""
        h = self.hand
        h.place_object(*obj) if obj else h.place_object(None)
        h.d.qpos[:N_JOINTS] = q
        mujoco.mj_forward(h.m, h.d)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = lookat if lookat is not None else (axes[0] if axes else [0.02, -0.03, -0.12])
        cam.distance = distance
        if view == "thumb":
            cam.azimuth, cam.elevation = 180.0, 0.0
        elif view == "front":
            cam.azimuth, cam.elevation = 90.0, 0.0
        elif view == "below":
            a = axes[2] if axes else np.array([0, 0, -1.0])
            # camera looks along -a (from below, upwards); forward = -a
            fwd = -np.asarray(a, float)
            cam.elevation = math.degrees(math.asin(np.clip(fwd[2], -1, 1)))
            cam.azimuth = math.degrees(math.atan2(fwd[1], fwd[0])) if np.linalg.norm(fwd[:2]) > 1e-6 else 90.0
            cam.elevation = min(cam.elevation, 89.0)
        else:
            cam.azimuth, cam.elevation = 135.0, -25.0
        self.r.update_scene(h.d, cam, self.opt)
        scn = self.r.scene
        P, N = h.pads_at(q)
        h.d.qpos[:N_JOINTS] = q
        mujoco.mj_forward(h.m, h.d)
        for i in range(5):
            col = [1, 0.1, 0.1, 1] if i == 0 else [0.1, 0.7, 0.1, 1]
            self._marker(scn, mujoco.mjtGeom.mjGEOM_SPHERE, [0.0022] * 3, P[i], np.eye(3), col)
            self._arrow(scn, P[i], 0.018 * N[i], col)
        if axes:
            c, o, a = (np.asarray(x, float) for x in axes)
            self._marker(scn, mujoco.mjtGeom.mjGEOM_SPHERE, [0.0025] * 3, c, np.eye(3), [0.9, 0.0, 0.9, 1])
            self._arrow(scn, c - 0.05 * o, 0.10 * o, [0.9, 0.0, 0.9, 0.8], 0.0008)
            self._arrow(scn, c, 0.03 * a, [0.0, 0.6, 0.9, 0.8], 0.0008)
        if plane is not None and view != "below":
            pp, nn = np.asarray(plane[0], float), np.asarray(plane[1], float)
            u = np.cross(nn, [1.0, 0.0, 0.0] if abs(nn[0]) < 0.9 else [0.0, 1.0, 0.0])
            u /= np.linalg.norm(u)
            self._marker(scn, mujoco.mjtGeom.mjGEOM_BOX, [0.07, 0.07, 0.0003], pp, np.column_stack([u, np.cross(nn, u), nn]),
                         [0.55, 0.40, 0.25, 0.5])
        img = self.r.render()
        from PIL import Image, ImageDraw
        im = Image.fromarray(img)
        if label:
            ImageDraw.Draw(im).text((12, 10), label, fill=(0, 0, 0))
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        im.save(path)
        h.place_object(None)
        return path


# ============================================================================= objects of the static check


@dataclass
class Solid:
    name: str
    kind: str                  # "box" | "sphere" | "cylinder"
    size: tuple                # MuJoCo geom size: half extents / (radius,) / (radius, half height)
    width: float               # width across the opposing pads [m]
    offset: float              # object centre = template center + offset * approach_axis
    template: str              # the template meant for it
    plane: Optional[float] = None   # support plane this far below the object centre (along the approach axis)
    axis: str = "approach"     # cylinders: long axis along the "approach" or the "lateral" direction


SOLIDS = (
    Solid("cube45", "box", (0.0225, 0.0225, 0.0225), 0.045, 0.0, "tripod"),
    Solid("sphere55", "sphere", (0.0275,), 0.055, 0.0, "quad"),
    # pads 25 mm below the top rim: the centre is 20 mm beyond `center` along the approach axis
    Solid("cyl45", "cylinder", (0.0225, 0.045), 0.045, 0.020, "quad"),
)


# small and low objects for the fingertip-end pinch, each lying on a support plane perpendicular to the approach axis
# (ellipsoid size in the object frame x = opposition, y = lateral, z = approach; the chopstick's axis is lateral)
TIP_SOLIDS = (
    Solid("grape", "sphere", (0.011,), 0.022, 0.0, "tips", plane=0.011),
    Solid("strawberry", "ellipsoid", (0.015, 0.019, 0.015), 0.030, 0.0, "tips", plane=0.015),
    Solid("chop_rests", "cylinder", (0.003, 0.06), 0.006, 0.0, "tips", plane=0.018, axis="lateral"),
    Solid("chop_table", "cylinder", (0.003, 0.06), 0.006, 0.0, "tips", plane=0.003, axis="lateral"),
)


def solids_for(name: str) -> tuple:
    return TIP_SOLIDS if name == "tips" else SOLIDS


def object_frame(center, o, a, axis: str = "approach") -> np.ndarray:
    """Object orientation: x along the opposition axis (cube faces across the pads), z along the approach
    axis (cylinder axis); axis="lateral": z along the lateral direction a x o (x = o, y = -a)."""
    o, a = np.asarray(o, float), np.asarray(a, float)
    if axis == "lateral":
        return np.column_stack([o, -a, np.cross(a, o)])
    return np.column_stack([o, np.cross(a, o), a])


def solid_depth(kind: str, size, v: np.ndarray, inflate: float = 0.0) -> np.ndarray:
    """Penetration depth (> 0 inside) of object-frame points v (n, 3) into the solid inflated by `inflate`."""
    s = np.asarray(size, float) + inflate
    if kind == "box":
        return np.min(s[None, :] - np.abs(v), axis=1)
    if kind == "sphere":
        return s[0] - np.linalg.norm(v, axis=1)
    if kind == "ellipsoid":
        return s.min() * (1.0 - np.linalg.norm(v / s, axis=1))
    r = np.linalg.norm(v[:, :2], axis=1)
    return np.minimum(s[0] - r, s[1] - np.abs(v[:, 2]))


# ============================================================================= template synthesis


# nominal axes (coordinator's revision of the brief): the hand comes palm first, so the approach axis is the
# palm normal (-y); thumb above, fingers below: the opposition axis (thumb pad -> finger pads) is -z;
# the lateral axis l = a x o is then +x (index on the +x side)
A0 = np.array([0.0, -1.0, 0.0])
O0 = np.array([0.0, 0.0, -1.0])
L0 = np.cross(A0, O0)


def _rotvec(v) -> np.ndarray:
    th = float(np.linalg.norm(v))
    if th < 1e-12:
        return np.eye(3)
    k = np.asarray(v, float) / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


def axes_from_angles(b1: float, b2: float, psi: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """approach a = R(b1 l0 + b2 o0) a0 (tilt of the nominal palm normal); opposition o = the rotated o0 turned
    by psi about a; lateral l = a x o."""
    R = _rotvec(b1 * L0 + b2 * O0)
    a, u = R @ A0, R @ O0
    v = np.cross(a, u)
    o = math.cos(psi) * u + math.sin(psi) * v
    return a, o, np.cross(a, o)


def _angle(u, v) -> float:
    return math.acos(float(np.clip(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v)), -1, 1)))


@dataclass
class TemplateSpec:
    name: str
    opposers: tuple            # finger indices that oppose the thumb (index first)
    q_passive: dict            # finger index -> 4 joint angles of the PASSIVE fingers
    w_max: float
    spread: float = 0.019      # lateral distance between neighbouring opposing pads [m]
    tilt_max_deg: float = 27.0  # approach axis vs A0 (requirement 30)
    opp_max_deg: float = 32.0   # opposition axis vs O0 (requirement 35)
    normal_deg: float = 24.0   # pad normal vs opposition axis (requirement 30)
    clearance: float = 0.004   # extra margin around the objects at q_wide [m]
    bounds: Optional[dict] = None   # joint index -> (lo, hi): tighter than the limits, keeps joints moderate
    # radial convention (for round objects, used by quad): the opposing pads lie on the circle (in the plane
    # of the opposition and lateral axes) around `center` whose radius is the thumb pad's distance from
    # `center`; aperture = thumb distance + mean pad radius = the diameter of a sphere / cylinder at `center`
    # that the pads touch. Flat convention (tripod, the brief's): aperture = thumb pad -> mean of the pads.
    radial: bool = False
    # fingertip-end pinch (tips): the family is defined on the tip points of the distal links (Hand.use_points)
    # and the fingertips must be the lowest points of the hand
    points: str = "pads"       # contact point set: "pads" | "tips"
    w_end: float = 0.0035      # tips: the end aperture the family is pushed to (the tip bodies must not touch before)
    reach_target: float = 0.005    # tips: soft limit of (fingertip site - center) . approach (requirement 0.007)
    low_target: float = 0.0068     # tips: soft limit of (lowest hand point - center) . approach


def use_points_for(hand: "Hand", t: GraspTemplate) -> None:
    hand.use_points(SPECS[t.taxonomy_id].points if t.taxonomy_id in SPECS else "pads")


def is_radial(name: str) -> bool:
    return name in SPECS and SPECS[name].radial


def aperture_from_pads(P: np.ndarray, opp, c, o, a, radial: bool) -> float:
    F = P[list(opp)]
    if not radial:
        return float((F.mean(0) - P[0]) @ o)
    l = np.cross(a, o)
    rt = float((np.asarray(c) - P[0]) @ o)
    rj = np.sqrt(((F - c) @ o) ** 2 + ((F - c) @ l) ** 2)
    return rt + float(rj.mean())


# a natural mid-range posture: the regulariser pulls towards it
_Q_NAT = np.array([0.8, 0.0, 0.3, 0.3] + [1.2, 0.0, 0.3, 0.3] * 4)
_PIPDIP = np.array([(j >= 4 and j % 4 >= 2) or j == 3 for j in range(N_JOINTS)])  # finger PIP/DIP, thumb IP
_FLEX = np.array([j % 4 != 1 for j in range(N_JOINTS)])          # all but the abduction joints
_ABD = ~_FLEX
_ABD[1] = False                                                  # thumb cmc_abd is the opposition joint


class Synth:
    """Least-squares synthesis of one template (q_wide, q_tips, center, axes) as described in the brief."""

    S_MID = (0.25, 0.5, 0.7)
    w_end_weight = 60.0

    def __init__(self, hand: Hand, spec: TemplateSpec, side: int = 1):
        self.h, self.sp, self.side = hand, spec, side
        hand.use_points(spec.points)
        self.tips = spec.points == "tips"
        self.s_mid = (0.3, 0.6, 0.85) if self.tips else self.S_MID
        self.active = (0,) + tuple(spec.opposers)
        self.jidx = np.concatenate([np.arange(4 * f, 4 * f + 4) for f in self.active])
        self.q_base = np.zeros(N_JOINTS)
        for f, qq in spec.q_passive.items():
            self.q_base[fsl(f)] = qq
        n = len(spec.opposers)
        self.u_target = np.array([side * spec.spread * ((n - 1) / 2 - j) for j in range(n)])
        lo, hi = hand.lo + JOINT_MARGIN + 0.01, hand.hi - JOINT_MARGIN - 0.01
        for j, (bl, bh) in (spec.bounds or {}).items():
            lo[j], hi[j] = max(lo[j], bl), min(hi[j], bh)
        nj = len(self.jidx)
        self.xlo = np.r_[-0.6, -0.6, -0.7, -0.04, -0.16, -0.22, lo[self.jidx], lo[self.jidx]]
        self.xhi = np.r_[0.6, 0.6, 0.7, 0.09, -0.02, -0.02, hi[self.jidx], hi[self.jidx]]
        self.nj = nj
        self.cos_n = math.cos(math.radians(spec.normal_deg))
        # surface points of bodies that can meet an object at q_wide (everything)
        self.solids = [] if self.tips else [s for s in SOLIDS]

    # ------------------------------------------------------------------ unpack
    def unpack(self, x):
        a, o, l = axes_from_angles(x[0], x[1], x[2])
        c = x[3:6]
        qw, qt = self.q_base.copy(), self.q_base.copy()
        qw[self.jidx] = x[6:6 + self.nj]
        qt[self.jidx] = x[6 + self.nj:6 + 2 * self.nj]
        return a, o, l, c, qw, qt

    def _pads(self, q):
        P, N = self.h.pads_at(q)
        opp = list(self.sp.opposers)
        return P[0], N[0], P[opp], N[opp]

    def residuals(self, x, w_max):
        sp = self.sp
        a, o, l, c, qw, qt = self.unpack(x)
        r = []
        r.append(20 * max(0.0, _angle(a, A0) - math.radians(sp.tilt_max_deg)))
        r.append(20 * max(0.0, _angle(o, O0) - math.radians(sp.opp_max_deg)))
        for s in (0.0, 1.0) + self.s_mid:
            q = qw + s * (qt - qw)
            t, nt, F, NF = self._pads(q)
            f = F.mean(0)
            if sp.radial:
                Pp = np.eye(3) - np.outer(o, o)
                rt = (c - t) @ o
                rj = np.sqrt(((F - c) @ o) ** 2 + ((F - c) @ l) ** 2)
                r += list(200 * (Pp @ (t - c)))                               # thumb on the axis line
                r += list(200 * (rj - rt))                                    # pads on the thumb's circle
                # the outer pads cannot come nearer to `center` than their lateral offset: the family
                # closes down to w_floor = 2 max|u| + 4 mm instead of 0
                w_floor = 2 * float(np.abs(self.u_target).max()) + 0.004
                if s == 0.0:
                    r.append(200 * (2 * rt - w_max))
                elif s == 1.0:
                    r.append(self.w_end_weight * (2 * rt - w_floor))
                else:
                    r.append(30 * (2 * rt - (w_floor + (w_max - w_floor) * (1 - s))))
            elif s == 0.0:
                r += list(200 * (t - (c - 0.5 * w_max * o)))
                r += list(200 * (f - (c + 0.5 * w_max * o)))
            else:
                # straight-line family: both points on the line through c along o, midpoint at c;
                # at s = 1 the aperture is pushed to 0 (the pads meet) - softly, the hand may not reach it;
                # in between the aperture stays close to linear in s (keeps it monotone)
                P = np.eye(3) - np.outer(o, o)
                r += list(200 * (P @ (t - c))) + list(200 * (P @ (f - c)))
                r.append(200 * (0.5 * (t + f) - c) @ o)
                w_e = sp.w_end if self.tips else 0.0
                if s == 1.0:
                    r.append(self.w_end_weight * ((f - t) @ o - w_e))
                else:
                    r.append(30 * ((f - t) @ o - (w_e + (w_max - w_e) * (1 - s))))
            r += list(150 * ((F - c) @ a))                                   # same height
            if not sp.radial:
                r += list(150 * ((F - f) @ o))                # opposing pads side by side (flat face contact)
            r += list(150 * ((F - c) @ l - self.u_target))                    # lateral spread
            if s <= 0.7 or self.tips:                                         # pads face each other
                r.append(15 * max(0.0, self.cos_n - nt @ o))
                r += [15 * max(0.0, self.cos_n + nn @ o) for nn in NF]
        # no self-collision along the family (2 mm margin)
        for s in (0.0, 0.25, 0.5, 0.7, 0.85, 0.95):
            r.append(300 * self.h.self_penetration(qw + s * (qt - qw)))
        # clearance of the three objects at q_wide
        self.h.set_q(qw)
        Rob = object_frame(c, o, a)
        pts = self.h.surface_points()
        for sol in self.solids:
            pc = c + sol.offset * a
            for b, X in pts:
                dep = solid_depth(sol.kind, sol.size, (X - pc) @ Rob, sp.clearance)
                r.append(300 * max(0.0, float(dep.max())))
        # at the contact posture of each solid meant for this template (aperture w - 4 mm) only the
        # pads may be inside the object: other links stay 0.5 mm short of the 1 mm limit of the check
        # (MuJoCo's own hull-vs-solid contacts, the same test as static_check)
        pad_ids = {self.h.pad_bid[i] for i in self.active}
        m, d = self.h.m, self.h.d
        s_grid = np.array([0.0, 0.3, 0.45, 0.6, 0.75, 1.0])
        ap_grid = np.array([aperture_from_pads(self.h.pads_at(qw + sg * (qt - qw))[0], sp.opposers, c, o, a, sp.radial)
                            for sg in s_grid])
        for sol in (so for so in self.solids if so.template == sp.name):     # the solids this template is for
            s_con = float(np.interp(sol.width - 0.004, ap_grid[::-1], s_grid[::-1]))
            self.h.place_object(sol.name, c + sol.offset * a, Rob)
            d.qpos[:N_JOINTS] = qw + s_con * (qt - qw)
            mujoco.mj_kinematics(m, d)
            mujoco.mj_collision(m, d)
            gid = self.h.obj_geom[sol.name]
            worst = 0.0
            for con in d.contact[:d.ncon]:
                if gid in (con.geom1, con.geom2):
                    hb = m.geom_bodyid[con.geom2 if con.geom1 == gid else con.geom1]
                    if hb not in pad_ids:
                        worst = max(worst, -float(con.dist))
            r.append(2000 * max(0.0, worst - 0.0005))
        self.h.place_object(None)
        # reachability: the straight joint path from the flat hand (q = 0) to q_wide stays clear (1.5 mm)
        for k in range(1, 6):
            r.append(300 * self.h.self_penetration(qw * k / 6.0, 0.0015))
        if self.tips:
            r += self._tips_terms(a, o, c, qw, qt, ap_grid, s_grid)
        else:
            # the thumb tip should not reach far beyond the pad plane along the approach axis (table clearance)
            for s in (0.0, 0.5, 1.0):
                self.h.set_q(qw + s * (qt - qw))
                r.append(10 * max(0.0, float((self.h.tip_world(0) - c) @ a)))
        # natural, moderate joints
        for q in (qw, qt):
            r += list(0.03 * (q[self.jidx] - _Q_NAT[self.jidx]))
            r += list(0.3 * np.maximum(0.0, -q[self.jidx][_FLEX[self.jidx]] - 0.15))    # hyperextension
            r += list(0.15 * q[self.jidx][_ABD[self.jidx]])
        # closing mainly with the MCP / thumb CMC-MCP: finger PIP and DIP change little
        r += list(0.4 * (qt - qw)[self.jidx][_PIPDIP[self.jidx]])
        return np.array(r)

    def _tips_terms(self, a, o, c, qw, qt, ap_grid, s_grid):
        """Fingertip-end pinch: the tips are the lowest points of the hand (reach, nothing else lower), and the
        small objects on their support planes (grape, strawberry, chopstick on rests) are met without hand
        contact in the pre-shape and by the tip bodies only (others <= 0.5 mm deep) at the contact posture."""
        sp, h = self.sp, self.h
        r = []
        ca = float(c @ a)
        for s in (0.0, 0.3, 0.6, 0.85, 1.0):
            h.set_q(qw + s * (qt - qw))
            sites = [float(h.tip_world(i) @ a) for i in (0,) + tuple(sp.opposers)]
            r += [300 * max(0.0, v - ca - sp.reach_target) for v in sites]
            L = max(sites)
            for b, X in h.surface_points():
                top = float((X @ a).max())
                r.append(800 * max(0.0, top - L - 0.0012))             # nothing lower than the lowest fingertip
                r.append(300 * max(0.0, top - ca - sp.low_target))     # and not far below the contact height
        m, d = h.m, h.d
        tipb = {h.pad_bid[i] for i in (0,) + tuple(sp.opposers)}
        for sol in TIP_SOLIDS[:3]:                                     # chopstick on the table is expected to fail
            Rob = object_frame(c, o, a, sol.axis)
            h.place_object(sol.name, c + sol.offset * a, Rob)
            gid = h.obj_geom[sol.name]
            s_pre = float(np.interp(sol.width + 0.020, ap_grid[::-1], s_grid[::-1]))
            s_con = float(np.interp(sol.width - 0.003, ap_grid[::-1], s_grid[::-1]))
            m.geom_margin[gid] = 0.002                                 # 2 mm: a contact record = too close
            d.qpos[:N_JOINTS] = qw + s_pre * (qt - qw)
            mujoco.mj_kinematics(m, d)
            mujoco.mj_collision(m, d)
            for con in d.contact[:d.ncon]:
                if gid in (con.geom1, con.geom2):
                    r.append(300 * max(0.0, 0.002 - float(con.dist)))
            m.geom_margin[gid] = 0.0
            d.qpos[:N_JOINTS] = qw + s_con * (qt - qw)
            mujoco.mj_kinematics(m, d)
            mujoco.mj_collision(m, d)
            worst = 0.0
            for con in d.contact[:d.ncon]:
                if gid in (con.geom1, con.geom2):
                    hb = m.geom_bodyid[con.geom2 if con.geom1 == gid else con.geom1]
                    if hb not in tipb:
                        worst = max(worst, -float(con.dist))
            r.append(2000 * max(0.0, worst - 0.0005))
        h.place_object(None)
        return r

    def solve(self, x0, w_max, max_nfev=300):
        x0 = np.clip(x0, self.xlo + 1e-6, self.xhi - 1e-6)
        return least_squares(self.residuals, x0, bounds=(self.xlo, self.xhi), args=(w_max,), max_nfev=max_nfev,
                             ftol=1e-12, xtol=1e-12, gtol=1e-12, diff_step=1e-3)   # contact terms are noisy below ~1e-6


# ============================================================================= verification


def family_table(hand: Hand, t: GraspTemplate, n: int = 21) -> list[dict]:
    """Per s: the numbers of the brief's requirements."""
    use_points_for(hand, t)
    opp = [i for i in range(1, 5) if t.roles[i] == Role.FORCE]
    o, a, c = t.opposition_axis, t.approach_axis, t.center
    l = np.cross(a, o)
    rows = []
    for s in np.linspace(0.0, 1.0, n):
        P, N = hand.pads_at(t.posture(s))
        tp, F = P[0], P[opp]
        f = F.mean(0)
        u = (F - c) @ l
        if is_radial(t.taxonomy_id):
            rt = (c - tp) @ o
            rj = np.sqrt(((F - c) @ o) ** 2 + ((F - c) @ l) ** 2)
            mid = max(float(np.linalg.norm((np.eye(3) - np.outer(o, o)) @ (tp - c))), float(np.abs(rj - rt).max()))
            depth_spread = 0.0
        else:
            mid = float(np.linalg.norm(0.5 * (tp + f) - c))
            depth_spread = float(np.ptp((F - c) @ o))
        rows.append(dict(
            s=float(s), aperture=aperture_from_pads(P, opp, c, o, a, is_radial(t.taxonomy_id)),
            mid_err=mid,
            height_spread=float(np.ptp(np.r_[(tp - c) @ a, (F - c) @ a])),
            ang_thumb=float(np.degrees(np.arccos(np.clip(N[0] @ o, -1, 1)))),
            ang_opp=float(max(np.degrees(np.arccos(np.clip(-N[j] @ o, -1, 1))) for j in opp)),
            lat_gaps=[float(abs(g)) for g in np.diff(u)],
            opp_depth_spread=depth_spread,
            thumb_lat=float((tp - c) @ l - u.mean()),
        ))
    return rows


def path_check(hand: Hand, t: GraspTemplate, margin: float = 0.001, n: int = 40) -> list[str]:
    """Reachability (coordinator): straight joint paths q = 0 -> q_open -> q(0) -> ... -> q(0.95) (and back the
    same way) must stay at least `margin` apart between hand links. Returns the failing steps."""
    bad = []
    for k in range(1, n + 1):
        q = t.q_open * k / n
        if hand.self_penetration(q, margin) > 0:
            bad.append(f"flat->open {k}/{n}")
    for k in range(0, n + 1):
        q = t.q_open + k / n * (t.q_wide - t.q_open)
        if hand.self_penetration(q, margin) > 0:
            bad.append(f"open->wide {k}/{n}")
    for s in np.linspace(0.0, 0.95, n):
        if hand.self_penetration(t.posture(s), margin) > 0:
            bad.append(f"family s={s:.3f}")
    return bad


def palm_depth(hand: Hand, t: GraspTemplate) -> float:
    """Distance along the approach axis from the front-most point of the palm (body l_wrist) to `center`."""
    hand.set_q(t.q_wide)
    wid = hand.m.body("l_wrist").id
    front = max(float((X @ t.approach_axis).max()) for b, X in hand.surface_points() if b == wid)
    return float(t.center @ t.approach_axis) - front


def lowest_margin(hand: Hand, t: GraspTemplate, n: int = 21) -> tuple[float, str, float]:
    """Fingertip-end pinch: max over s of (lowest collision point of the whole hand - lowest participating
    fingertip site) along the approach axis, with the body that is lowest then and that s. <= 0.002 required."""
    a = t.approach_axis
    part = [i for i in range(5) if t.finger_mask[i]]
    worst = (-np.inf, "", 0.0)
    for s in np.linspace(0.0, 1.0, n):
        hand.set_q(t.posture(s))
        L = max(float(hand.tip_world(i) @ a) for i in part)
        for b, X in hand.surface_points():
            v = float((X @ a).max()) - L
            if v > worst[0]:
                worst = (v, hand.m.body(b).name, float(s))
    return worst


def check_template(hand: Hand, t: GraspTemplate, verbose: bool = True) -> dict:
    """All numerical requirements of the brief; returns a summary dict (ok flags + worst values)."""
    use_points_for(hand, t)
    tips = t.taxonomy_id in SPECS and SPECS[t.taxonomy_id].points == "tips"
    rows = family_table(hand, t)
    ap = np.array([r["aperture"] for r in rows])
    face = [r for r in rows if (0.005 <= r["aperture"] <= 0.035 if tips else 0.03 <= r["aperture"] <= 0.07)]
    lo, hi = hand.lo + JOINT_MARGIN - 1e-9, hand.hi - JOINT_MARGIN + 1e-9
    lim_ok = all(np.all((t.posture(s) >= lo) & (t.posture(s) <= hi)) for s in np.linspace(0, 1, 41))
    open_lim_ok = bool(np.all((t.q_open >= lo) & (t.q_open <= hi)))
    self_hits = {}
    for s in np.linspace(0.0, 0.95, 39):
        sc = hand.self_contacts(t.posture(s))
        if sc:
            self_hits[round(float(s), 3)] = sorted({(b1, b2) for b1, b2, _ in sc})
    open_self = hand.self_contacts(t.q_open)
    path_hits = path_check(hand, t)
    reach = []
    for s in np.linspace(0.0, 1.0, 21):
        hand.set_q(t.posture(s))
        reach.append([float((hand.tip_world(i) - t.center) @ t.approach_axis) for i in range(5) if t.finger_mask[i]])
    reach = np.array(reach)
    abd = [4 * i + 1 for i in range(1, 5) if t.finger_mask[i]]
    abd_max = max(float(np.abs(t.posture(s)[abd]).max()) for s in (0.0, 1.0))
    gaps = [g for r in rows if r["aperture"] > 0.005 for g in r["lat_gaps"]]
    tilt = math.degrees(_angle(t.approach_axis, A0))
    opp_tilt = math.degrees(_angle(t.opposition_axis, O0))
    mcp = [4 * i for i in range(1, 5) if t.roles[i] == Role.FORCE]
    mcp_pos = all(t.posture(s)[mcp].min() > 0 for s in (0.0, 1.0)) and t.q_open[mcp].min() > 0
    summary = dict(
        w_max=float(t.w_max), aperture_end=float(ap[-1]),
        monotone=bool(np.all(np.diff(ap) < 0)),
        mid_err_max=max(r["mid_err"] for r in rows),
        height_spread_max=max(r["height_spread"] for r in rows),
        ang_thumb_max=max((r["ang_thumb"] for r in face), default=float("nan")),
        ang_opp_max=max((r["ang_opp"] for r in face), default=float("nan")),
        lat_gap_min=min(gaps), lat_gap_max=max(gaps),
        thumb_lat_max=max(abs(r["thumb_lat"]) for r in rows),
        opp_depth_spread_max=max(r["opp_depth_spread"] for r in rows),
        tilt_deg=tilt, opp_tilt_deg=opp_tilt, palm_to_center=palm_depth(hand, t),
        mcp_positive=bool(mcp_pos), joint_limits_ok=lim_ok and open_lim_ok,
        self_collision=self_hits, open_self_collision=open_self, path_collision=path_hits,
        abd_max=abd_max, reach=float(reach.max()), reach_thumb=float(reach[:, 0].max()),
    )
    if tips:
        lm, lb, ls = lowest_margin(hand, t)
        summary.update(lowest_margin=float(lm), lowest_body=lb, lowest_s=ls)
        summary["ok"] = bool(
            summary["monotone"] and t.w_max >= 0.045 and summary["aperture_end"] <= 0.004
            and summary["mid_err_max"] <= 0.002 and summary["height_spread_max"] <= 0.003
            and summary["reach"] <= 0.007 and lm <= 0.002
            and summary["ang_thumb_max"] <= 40 and summary["ang_opp_max"] <= 40
            and tilt <= 30 and opp_tilt <= 35 and mcp_pos and summary["joint_limits_ok"]
            and not self_hits and not open_self and not path_hits and abd_max <= 0.2 + 1e-6)
    else:
        summary["ok"] = bool(summary["monotone"] and summary["mid_err_max"] <= 0.003
                         and summary["height_spread_max"] <= 0.006 and summary["ang_thumb_max"] <= 30
                         and summary["ang_opp_max"] <= 30 and 0.012 <= summary["lat_gap_min"]
                         and summary["lat_gap_max"] <= 0.025 and summary["thumb_lat_max"] <= 0.005
                         and summary["opp_depth_spread_max"] <= 0.003
                         and tilt <= 30 and opp_tilt <= 35 and mcp_pos
                         and summary["joint_limits_ok"] and not self_hits and not open_self
                         and not path_hits and abd_max <= 0.2 + 1e-6
                         and t.w_max >= 0.085)
    if verbose:
        print(f"--- {t.taxonomy_id}: per-s table")
        print("    s     aperture  mid_err  h_spread  ang_th  ang_opp  lat_gaps        thumb_lat  opp_o_spread")
        for r in rows:
            print(f"  {r['s']:.2f}  {r['aperture']*1e3:7.1f}mm {r['mid_err']*1e3:6.2f}mm {r['height_spread']*1e3:6.2f}mm "
                  f"{r['ang_thumb']:6.1f}  {r['ang_opp']:6.1f}   "
                  f"{' '.join(f'{g*1e3:4.1f}' for g in r['lat_gaps']):14s}  {r['thumb_lat']*1e3:5.2f}mm  {r['opp_depth_spread']*1e3:5.2f}mm")
        for k, v in summary.items():
            print(f"    {k}: {v}")
    return summary


# ============================================================================= assembling a template


ROLES = {
    "tripod": (Role.ANCHOR, Role.FORCE, Role.FORCE, Role.PASSIVE, Role.PASSIVE),
    "quad": (Role.ANCHOR, Role.FORCE, Role.FORCE, Role.FORCE, Role.PASSIVE),
    "pinch2": (Role.ANCHOR, Role.FORCE, Role.PASSIVE, Role.PASSIVE, Role.PASSIVE),
    "tips": (Role.ANCHOR, Role.FORCE, Role.FORCE, Role.PASSIVE, Role.PASSIVE),
}


def aperture_of(hand: Hand, q, opp, o, c=None, a=None, radial: bool = False) -> float:
    P, _ = hand.pads_at(q)
    return aperture_from_pads(P, opp, c, o, a, radial)


def hand_clear_of_solids(hand: Hand, q, center, o, a, margin: float, solids: tuple = SOLIDS) -> bool:
    """True if no hand surface point is within `margin` of any of the solids placed for this template."""
    hand.set_q(q)
    for sol in solids:
        Rob = object_frame(center, o, a, sol.axis)
        pc = np.asarray(center) + sol.offset * np.asarray(a)
        for _, X in hand.surface_points():
            if solid_depth(sol.kind, sol.size, (X - pc) @ Rob, margin).max() > 0:
                return False
    return True


def choose_q_open(hand: Hand, qw, qt, opp, center, o, a, s_min: float = -0.4,
                  radial: bool = False, solids: tuple = SOLIDS) -> tuple[np.ndarray, float]:
    """Fully open posture for releasing: the family extrapolated beyond q_wide (s < 0), as far as every joint
    stays inside its limit margin, the hand stays free of self-contact and of the solids (2 mm), and the
    aperture keeps growing; at most s_min. Returns (q_open, s_open)."""
    lo, hi = hand.lo + JOINT_MARGIN + 0.005, hand.hi - JOINT_MARGIN - 0.005
    best, best_s = np.array(qw, float), 0.0
    w_prev = aperture_of(hand, best, opp, o, center, a, radial)
    for s in np.arange(-0.02, s_min - 1e-9, -0.02):
        q = qw + s * (qt - qw)
        if np.any(q < lo) or np.any(q > hi):
            break
        w = aperture_of(hand, q, opp, o, center, a, radial)
        if (w <= w_prev + 1e-5 or hand.self_penetration(q, 0.001) > 0
                or any(hand.self_penetration(q * k / 20, 0.001) > 0 for k in range(1, 21))
                or not hand_clear_of_solids(hand, q, center, o, a, 0.002, solids)):
            break
        best, best_s, w_prev = q, float(s), w
    return best, best_s


def assemble(hand: Hand, name: str, x: np.ndarray, synth: "Synth") -> GraspTemplate:
    a, o, l, c, qw, qt = synth.unpack(x)
    opp = synth.sp.opposers
    rad = synth.sp.radial
    q_open, _ = choose_q_open(hand, qw, qt, opp, c, o, a, radial=rad, solids=solids_for(name))
    s = np.linspace(0.0, 1.0, 21)
    ap = np.array([aperture_of(hand, qw + si * (qt - qw), opp, o, c, a, rad) for si in s])
    mask = np.array([True] + [i in opp for i in range(1, 5)])
    return GraspTemplate(taxonomy_id=name, q_open=q_open, q_wide=qw, q_tips=qt, w_max=float(ap[0]),
                         finger_mask=mask, roles=ROLES[name], fingertip_grasp=True, palm_involved=False,
                         center=c, opposition_axis=o, approach_axis=a, aperture_table=np.c_[s, ap])


# ============================================================================= static check with objects


def static_check(hand: Hand, t: GraspTemplate, solid: Solid, pre_extra: float = 0.025, squeeze: float = 0.004,
                 max_pen: float = 0.001) -> dict:
    """The brief's static check of one template with one solid (hand must be built with SOLIDS as objects).

    pre-shape q(s_for_aperture(w + pre_extra)): no contact between hand and object.
    contact   q(s_for_aperture(w - squeeze)): the thumb pad body and >= 2 opposing pad bodies (1 for pinch2)
    touch the object, no other hand body penetrates it by more than max_pen."""
    R = object_frame(t.center, t.opposition_axis, t.approach_axis)
    pos = t.center + solid.offset * t.approach_axis
    hand.place_object(solid.name, pos, R)
    s_pre = t.s_for_aperture(solid.width + pre_extra)
    s_con = t.s_for_aperture(solid.width - squeeze)
    pre = hand.object_contacts(t.posture(s_pre), solid.name)
    con = hand.object_contacts(t.posture(s_con), solid.name)
    hand.place_object(None)
    opp_pads = [pad_body(i) for i in range(1, 5) if t.roles[i] == Role.FORCE]
    need = 1 if len(opp_pads) == 1 else 2
    pad_hits = [b for b in opp_pads if b in con]
    others = {b: d for b, d in con.items() if b not in opp_pads and b != pad_body(0)}
    worst_other = min(others.values()) if others else 0.0
    res = dict(template=t.taxonomy_id, solid=solid.name, s_pre=s_pre, s_contact=s_con,
               pre_contacts=sorted(pre), thumb_pad=pad_body(0) in con, opposing_pads=len(pad_hits),
               other_bodies={b: round(d * 1e3, 2) for b, d in others.items()},
               pad_depth_mm={b: round(con[b] * 1e3, 2) for b in [pad_body(0)] + opp_pads if b in con})
    res["ok"] = bool(not pre and res["thumb_pad"] and len(pad_hits) >= need and worst_other >= -max_pen)
    return res


def print_static(rows: list[dict]) -> None:
    print("--- static check (pre-shape: no contact; contact: thumb pad + opposing pads, others <= 1 mm)")
    for r in rows:
        print(f"  {r['template']:7s} {r['solid']:9s} s_pre {r['s_pre']:.3f} s_con {r['s_contact']:.3f} "
              f"pre-contacts {r['pre_contacts'] or 'none'}; thumb pad {r['thumb_pad']}, opposing pads "
              f"{r['opposing_pads']}, pad depth mm {r['pad_depth_mm']}, others mm {r['other_bodies'] or 'none'}"
              f"  -> {'OK' if r['ok'] else 'FAIL'}")


def support_check(hand: Hand, t: GraspTemplate, solid: Solid, lift: float = 0.0, pre_extra: float = 0.020,
                  squeeze: float = 0.003, n_between: int = 9, max_pen: float = 0.001) -> dict:
    """Static check of a fingertip-end pinch of a small object that lies on a support plane (hand built with
    TIP_SOLIDS). The plane is perpendicular to the approach axis, solid.plane below the object centre. `lift`
    = the hand is raised by that much against the object (contact height = lift above the object centre; the
    plane goes with the object). Checks, with the hand lowest point measured over every collision geom:
    (a) q(s_for_aperture(w + pre_extra)): no object contact, hand >= 3 mm above the plane;
    (b) q(s_for_aperture(w - squeeze)): thumb tip body and >= 1 finger tip body touch the object, no other hand
        body penetrates it by more than max_pen, hand >= 2 mm above the plane;
    (c) the same for every s in between (the object is never penetrated by other bodies, clearance >= 2 mm).
    Returns clearances (mm above the plane at the centre-height placement shifted by `lift`)."""
    use_points_for(hand, t)
    a, o, c = t.approach_axis, t.opposition_axis, t.center
    plane = float(c @ a) + lift + solid.plane
    hand.place_object(solid.name, c + (solid.offset + lift) * a, object_frame(c, o, a, solid.axis))
    s_pre, s_con = t.s_for_aperture(solid.width + pre_extra), t.s_for_aperture(solid.width - squeeze)
    tip_th, tip_f = pad_body(0), [pad_body(1), pad_body(2)]
    tip_all = {tip_th, *tip_f}

    def low(q):
        hand.set_q(q)
        return max(float((X @ a).max()) for _, X in hand.surface_points())

    pre = hand.object_contacts(t.posture(s_pre), solid.name)
    clear_pre = plane - low(t.posture(s_pre))
    con = hand.object_contacts(t.posture(s_con), solid.name)
    clear, others = [], []
    for sv in np.linspace(s_pre, s_con, n_between):
        q = t.posture(sv)
        clear.append(plane - low(q))
        oc = hand.object_contacts(q, solid.name)
        others.append(min([d for b, d in oc.items() if b not in tip_all], default=0.0))
    hand.place_object(None)
    thumb_touch = tip_th in con
    fing_touch = [b for b in tip_f if b in con]
    worst_other = min(others)
    clear_min = min(clear)
    res = dict(template=t.taxonomy_id, solid=solid.name, lift_mm=lift * 1e3, s_pre=s_pre, s_contact=s_con,
               pre_contacts=sorted(pre), thumb_tip=thumb_touch, finger_tips=len(fing_touch),
               tip_depth_mm={b: round(con[b] * 1e3, 2) for b in [tip_th] + tip_f if b in con},
               worst_other_mm=round(worst_other * 1e3, 2), clear_pre_mm=clear_pre * 1e3,
               clear_con_mm=clear[-1] * 1e3, clear_min_mm=clear_min * 1e3,
               # the hand must be raised by this much (above the centre-height placement) for 3 / 2 mm clearance
               lift_needed_mm=max(0.0, 0.003 - clear_pre, 0.002 - clear_min) * 1e3)
    res["clear_ok"] = bool(clear_pre >= 0.003 - 1e-9 and clear_min >= 0.002 - 1e-9)
    res["contact_ok"] = bool(not pre and thumb_touch and fing_touch and worst_other >= -max_pen)
    res["ok"] = res["clear_ok"] and res["contact_ok"]
    return res


def print_support(rows: list[dict]) -> None:
    print("--- support check (a: no contact + >= 3 mm above plane at w+20 mm; b/c: thumb tip + finger tip touch, "
          "others <= 1 mm deep, >= 2 mm above plane for w-3 mm and between)")
    for r in rows:
        print(f"  {r['template']:5s} {r['solid']:11s} lift {r['lift_mm']:4.1f} mm  s_pre {r['s_pre']:.3f} s_con {r['s_contact']:.3f} "
              f"pre-contacts {r['pre_contacts'] or 'none'}; thumb tip {r['thumb_tip']}, finger tips {r['finger_tips']}, "
              f"tip depth mm {r['tip_depth_mm']}, others {r['worst_other_mm']} mm; clearance pre {r['clear_pre_mm']:.1f} "
              f"contact {r['clear_con_mm']:.1f} min {r['clear_min_mm']:.1f} mm; lift needed {r['lift_needed_mm']:.1f} mm"
              f"  -> {'OK' if r['ok'] else 'FAIL' + (' (clearance)' if not r['clear_ok'] else '') + (' (contact)' if not r['contact_ok'] else '')}")


def support_rows(hand: Hand, t: GraspTemplate) -> list[dict]:
    """Every tip solid at centre height; where the clearance fails, again with the lift that gives 3 / 2 mm."""
    rows = []
    for sol in TIP_SOLIDS:
        r0 = support_check(hand, t, sol)
        rows.append(r0)
        if not r0["clear_ok"]:
            rows.append(support_check(hand, t, sol, lift=r0["lift_needed_mm"] * 1e-3 + 2e-4))
    return rows


def tip_clear_scan(hand: Hand, t: GraspTemplate, solid: Solid, grid_mm=range(0, 15)) -> dict:
    """The planner puts the contact height at the object's centre height unless the fingertips would then be
    less than `tip_clear` above the support; then it raises the hand until they are exactly tip_clear above it.
    For each tip_clear on the grid: does the static check pass? (the hand's lowest point over the pre-shape and
    the closing is the fingertip height). Returns {tip_clear_mm: ok} and the clearance at centre height."""
    r0 = support_check(hand, t, solid)
    c0 = min(r0["clear_pre_mm"], r0["clear_min_mm"])
    ok = {int(g): support_check(hand, t, solid, lift=max(0.0, (g - c0) * 1e-3))["ok"] for g in grid_mm}
    return dict(clear_centre_mm=c0, ok=ok, passing=[g for g, v in ok.items() if v])


def print_tip_clear(solid: Solid, sc: dict) -> None:
    ps = sc["passing"]
    print(f"  tip_clear {solid.name:11s}: lowest hand point {sc['clear_centre_mm']:5.1f} mm above the plane at centre height; "
          f"static check passes for tip_clear = {ps if ps else 'none'} mm (0..14 scanned)")


# ============================================================================= the generator

_PASSIVE_CURL = [0.0, 0.0, 0.05, 0.05]     # passive fingers: straight (coordinator: flexion -0.2 .. 0.1)
_MODERATE = {4: (0.05, 9), 8: (0.05, 9), 12: (0.05, 9),             # finger MCP flexion stays positive
             6: (-0.3, 9), 10: (-0.3, 9), 14: (-0.3, 9),           # PIP / DIP hardly hyperextended
             7: (-0.3, 9), 11: (-0.3, 9), 15: (-0.3, 9),
             5: (-0.2, 0.2), 9: (-0.2, 0.2), 13: (-0.2, 0.2)}       # small finger abduction (|abd| <= 0.2)

SPECS = {
    "tripod": TemplateSpec("tripod", (1, 2), {3: _PASSIVE_CURL, 4: _PASSIVE_CURL}, 0.09, spread=0.016,
                           bounds=_MODERATE),
    "quad": TemplateSpec("quad", (1, 2, 3), {4: _PASSIVE_CURL}, 0.09, spread=0.014, bounds=_MODERATE,
                         radial=True),
    # fingertip-end pinch of small and low objects: contact points = tip points, tips are the lowest hand points
    "tips": TemplateSpec("tips", (1, 2), {3: _PASSIVE_CURL, 4: _PASSIVE_CURL}, 0.056, spread=0.016,
                         normal_deg=34.0, reach_target=0.0045, bounds=_MODERATE, points="tips"),
}

# starting points of the refinement (b1, b2, psi, center, q_wide of the active fingers, q_tips of the active
# fingers), found by a multi-start search over random postures and axes (see the module docstring);
# the generator only refines them, so a run is deterministic and takes seconds.
SEEDS = {
    # refined from the coordinator's hand-solved family (approach -y, opposition -z)
    "tripod": (1, np.array([
        0.1582, 0.0635, -0.2801, 0.0243, -0.0872, -0.0912,
        0.5743, -1.4239, 0.4996, 0.4324, 0.9664, 0.0768, 0.2018, 0.4659, 1.0718, 0.0383, 0.2722, 0.1809,
        0.7362, -0.9438, 0.8775, -0.2951, 1.355, -0.1882, 0.3548, 0.2348, 1.5098, -0.1174, 0.394, -0.1826])),
    # radial convention; refined from a flat-quad solution (thumb, index, middle, ring)
    "quad": (1, np.array([
        0.22718, 0.00345, -0.28555, 0.0131, -0.08861, -0.0943,
        0.72351, -1.42378, 0.50013, 0.32422, 0.89979, 0.13145, 0.3007, 0.35102, 1.02044, 0.08562, 0.23203, 0.21207,
        0.9561, 0.03142, 0.32857, 0.17522,
        0.84609, -1.07155, 0.74878, -0.24508, 1.29963, -0.11982, 0.41307, 0.12179, 1.49648, -0.06758, -0.08172,
        0.19449, 1.32641, -0.05729, 0.26818, 0.05859])),
    # fingertip-end pinch (tip points as contact points); refined from the tripod solution with the tips
    # terms (reach, lowest points, small objects on a support plane), w_max 55 mm
    "tips": (1, np.array([
        -0.00895, 0.2049, -0.22432, 0.02603, -0.09295, -0.09447,
        0.43922, -1.40884, 1.391, -0.46932, 1.15121, -0.06568, 0.15308, 0.42891, 1.23513, -0.06018, 0.29842, 0.07251,
        0.69007, -0.94955, 1.05438, -0.38986, 1.26038, -0.2, 0.57763, -0.02285, 1.50995, -0.12727, 0.38834, -0.3])),
}


def quad_seed_from_tripod(x: np.ndarray, spread: float = 0.016) -> np.ndarray:
    """A quad starting point from a tripod solution: the ring finger copies the middle finger, the centre moves
    half a finger spacing towards the ring finger (-lateral, about -x) so the thumb faces the middle finger."""
    qw, qt = x[6:18], x[18:30]
    c = x[3:6] + np.array([-0.5 * spread, 0.0, 0.0])
    return np.r_[x[:3], c, qw, qw[8:12], qt, qt[8:12]]


def synthesize(hand: Hand, name: str, x0: Optional[np.ndarray] = None, side: Optional[int] = None,
               end_weights=(60.0, 90.0, 120.0, 150.0), verbose: bool = True):
    """Refine the seed; push the end aperture towards 0 as far as every requirement still holds.
    Returns (template, summary, x, synth)."""
    spec = SPECS[name]
    sd, xs = SEEDS.get(name, (1, None))
    side = side if side is not None else sd
    x0 = x0 if x0 is not None else xs
    best = None
    if not end_weights:                       # no refinement: the stored solution as it is
        sy = Synth(hand, spec, side)
        t = assemble(hand, name, np.asarray(x0, float), sy)
        return t, check_template(hand, t, verbose=False), np.asarray(x0, float), sy
    for wgt in end_weights:
        sy = Synth(hand, spec, side)
        sy.w_end_weight = wgt
        r = sy.solve(x0, spec.w_max, max_nfev=400)
        t = assemble(hand, name, r.x, sy)
        summ = check_template(hand, t, verbose=False)
        if verbose:
            print(f"  [{name}] end weight {wgt:5.0f}: cost {r.cost:.3f}, w_max {t.w_max*1e3:.1f} mm, "
                  f"end aperture {summ['aperture_end']*1e3:.1f} mm, ok {summ['ok']}")
        if best is None or (summ["ok"] and (not best[1]["ok"] or summ["aperture_end"] < best[1]["aperture_end"])):
            best = (t, summ, r.x, sy)
        if not summ["ok"] and best[1]["ok"]:
            break
        x0 = r.x
    return best


def _pad_dict(pads: list[Pad]) -> dict:
    return {FINGER_NAMES[i]: {"body": p.body, "pos": [round(float(v), 6) for v in p.pos],
                              "normal": [round(float(v), 5) for v in p.normal]} for i, p in enumerate(pads)}


def write_yaml(path: Path, pads: list[Pad], templates: list[GraspTemplate], notes: dict,
               tip_points: Optional[list[Pad]] = None) -> None:
    """Writes a temporary file next to `path` and moves it over (other programs read the file while we work)."""
    from .templates import template_to_dict
    data = {
        "hand": str(DEFAULT_HAND_XML.name) + " (Wuji Hand 2.2 left)",
        "frame": "hand mount frame l_mount: at q = 0 fingers along -z, palm faces -y, thumb on +x",
        "pads": _pad_dict(pads),
        **({"tip_points": _pad_dict(tip_points)} if tip_points else {}),
        "templates": [dict(template_to_dict(t), aperture_convention="radial" if is_radial(t.taxonomy_id) else "flat")
                      for t in templates],
        "notes": notes,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write("# Generated by handctl/planning/grasp_synth.py - do not edit by hand.\n")
        yaml.safe_dump(data, fh, sort_keys=False, default_flow_style=None, width=140)
    os.replace(tmp, path)


def pictures(hand: Hand, t: GraspTemplate, out: Path, painter: "Painter") -> list[str]:
    files = []
    use_points_for(hand, t)
    tips = t.taxonomy_id == "tips"
    ax = (t.center, t.opposition_axis, t.approach_axis)
    for lab, q in (("open", t.q_open), ("s0", t.posture(0)), ("s05", t.posture(0.5)), ("s1", t.posture(1))):
        for view in ("thumb", "below"):
            p = out / f"{t.taxonomy_id}_{lab}_{view}.png"
            painter.shot(q, p, view, axes=ax, distance=0.26,
                         label=f"{t.taxonomy_id}  {lab}  view: {'thumb side (+x)' if view == 'thumb' else 'from below along approach axis'}")
            files.append(str(p))
    for sol in solids_for(t.taxonomy_id):
        R = object_frame(t.center, t.opposition_axis, t.approach_axis, sol.axis)
        pos = t.center + sol.offset * t.approach_axis
        plane = (t.center + (sol.offset + sol.plane) * t.approach_axis, t.approach_axis) if sol.plane is not None else None
        for lab, w in (("pre", sol.width + (0.020 if tips else 0.025)), ("contact", sol.width - (0.003 if tips else 0.004))):
            q = t.posture(t.s_for_aperture(w))
            for view in ("thumb", "below"):
                p = out / f"{t.taxonomy_id}_{sol.name}_{lab}_{view}.png"
                painter.shot(q, p, view, axes=ax, obj=(sol.name, pos, R), distance=0.15 if tips else 0.26,
                             lookat=t.center if tips else None, plane=plane,
                             label=f"{t.taxonomy_id}  {sol.name}  {lab}  view: {view}")
                files.append(str(p))
    return files


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--only", default="tripod,quad,tips")
    ap.add_argument("--no-render", action="store_true")
    ap.add_argument("--no-solve", action="store_true", help="use the stored solutions (SEEDS) without refining")
    ap.add_argument("--yaml", default=str(YAML_PATH))
    ap.add_argument("--pics", default=str(PIC_DIR))
    args = ap.parse_args(argv)
    hand = Hand(objects={s.name: (s.kind, s.size) for s in SOLIDS + TIP_SOLIDS})
    np.set_printoptions(suppress=True, precision=4, linewidth=140)
    print("--- pads (tip sensor body frame)")
    for i, p in enumerate(hand.pads):
        print(f"  {FINGER_NAMES[i]:7s} {p.body:34s} pos {p.pos}  normal {p.normal}")
    print("--- tip points (tip sensor body frame; hull point 5.8 mm from the fingertip site)")
    for i, p in enumerate(hand.tip_points):
        print(f"  {FINGER_NAMES[i]:7s} {p.body:34s} pos {p.pos}  normal {p.normal}")
    names = [n for n in args.only.split(",") if n]
    # keep templates already in the yaml that are not regenerated now
    from .templates import load_templates
    kept, notes = {}, {}
    if Path(args.yaml).exists():
        kept = {k: v for k, v in load_templates(args.yaml).items() if k not in names}
        with open(args.yaml, "r", encoding="utf-8") as fh:
            notes = {k: v for k, v in ((yaml.safe_load(fh) or {}).get("notes") or {}).items() if k in kept}
    done, all_ok, xs_done = {}, True, {}
    painter = None if args.no_render else Painter(hand)
    for name in names:
        print(f"=== {name}")
        x0 = None
        if name == "quad" and "quad" not in SEEDS and "tripod" in xs_done:
            x0 = quad_seed_from_tripod(xs_done["tripod"])
        elif name == "quad" and "quad" not in SEEDS:
            x0 = quad_seed_from_tripod(SEEDS["tripod"][1])
        t, summ, x, sy = synthesize(hand, name, x0=x0, end_weights=() if args.no_solve else (60.0, 90.0, 120.0, 150.0))
        xs_done[name] = x
        print("  q_open", t.q_open); print("  q_wide", t.q_wide); print("  q_tips", t.q_tips)
        print("  center", t.center, " opposition", t.opposition_axis, " approach", t.approach_axis)
        print("  solution vector (seed for SEEDS):", repr(np.round(x, 5)))
        summ = check_template(hand, t)
        notes[name] = {"end_aperture_m": round(summ["aperture_end"], 4), "checks_ok": bool(summ["ok"]),
                       "reach_m": round(summ["reach"], 4), "reach_thumb_m": round(summ["reach_thumb"], 4),
                       "palm_to_center_m": round(summ["palm_to_center"], 4)}
        if SPECS[name].points == "tips":
            rows = support_rows(hand, t)
            print_support(rows)
            scans = {sol.name: tip_clear_scan(hand, t, sol) for sol in TIP_SOLIDS}
            for sol in TIP_SOLIDS:
                print_tip_clear(sol, scans[sol.name])
            notes[name]["tip_clear_passing_mm"] = {k: v["passing"] for k, v in scans.items()}
            notes[name]["lowest_margin_m"] = round(summ["lowest_margin"], 4)
            notes[name]["support_ok"] = {r["solid"]: bool(r["ok"]) for r in rows if r["lift_mm"] == 0.0}
            notes[name]["lowest_point_above_plane_at_centre_height_mm"] = {k: round(v["clear_centre_mm"], 1)
                                                                           for k, v in scans.items()}
            all_ok &= summ["ok"]                       # the support cases are reported, not mandatory
        else:
            rows = [static_check(hand, t, sol) for sol in SOLIDS]
            print_static(rows)
            all_ok &= summ["ok"] and all(r["ok"] for r in rows if r["solid"] in
                                         [s.name for s in SOLIDS if s.template == name])
            n0 = notes[name]                           # keep the key order of the stored file
            notes[name] = {k: n0[k] for k in ("end_aperture_m", "checks_ok")}
            notes[name]["static_ok"] = {r["solid"]: bool(r["ok"]) for r in rows}
            notes[name].update({k: v for k, v in n0.items() if k not in notes[name]})
        # deliver as soon as a template is done; a fingertip-end template only when its mandatory checks pass
        if SPECS[name].points == "tips" and not summ["ok"]:
            print(f"  NOT written: the mandatory checks of {name} fail")
            continue
        done[name] = t
        write_yaml(Path(args.yaml), hand.pads, list(kept.values()) + list(done.values()), notes, hand.tip_points)
        print(f"  written {args.yaml}")
        if painter:
            files = pictures(hand, t, Path(args.pics), painter)
            print(f"  {len(files)} pictures in {args.pics}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
