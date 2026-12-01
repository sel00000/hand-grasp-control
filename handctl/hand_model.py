"""Regulator-side model of the hand: kinematics, gravity torques, lever arms, self distance.

Built from the hand's MJCF alone, base fixed at the origin (= the hand mount frame). It never looks at
the simulator's state: on the real hand the same class runs on the calibrated model.
"""
from __future__ import annotations

from typing import Optional

import mujoco
import numpy as np

from .regulation.regulator import HandInfo
from .types import FINGER_NAMES, JOINTS_PER_FINGER, N_FINGERS, N_JOINTS, Pad, fsl

FINGER_PREFIX = ("l_thumb_", "l_index_finger_", "l_middle_finger_", "l_ring_finger_", "l_pinky_")
TIP_SITE = ("l_thumb_tip", "l_index_finger_tip", "l_middle_finger_tip", "l_ring_finger_tip", "l_pinky_tip")
PALM_BODY = "l_wrist"


class HandModel:
    def __init__(self, xml_path: str, pads: Optional[dict] = None):
        self.model = mujoco.MjModel.from_xml_path(str(xml_path))
        self.data = mujoco.MjData(self.model)
        m = self.model
        if m.nq != N_JOINTS:
            raise ValueError(f"expected {N_JOINTS} joints, the model has {m.nq}")
        self.joint_names = [m.joint(j).name for j in range(m.njnt)]
        self.q_min = m.jnt_range[:, 0].copy()
        self.q_max = m.jnt_range[:, 1].copy()
        self.kp = m.actuator_gainprm[:, 0].copy()
        self.kd = -m.actuator_biasprm[:, 2].copy()
        self.tau_cap = m.actuator_forcerange[:, 1].copy()
        self._jacp = np.zeros((3, m.nv))
        self._rne = np.zeros(m.nv)
        # reference contact point per finger (pad centre); default: the fingertip site
        self.pad_body = []
        self.pad_pos = []
        for i in range(N_FINGERS):
            if pads is not None and i in pads:
                pad: Pad = pads[i]
                self.pad_body.append(m.body(pad.body).id)
                self.pad_pos.append(np.asarray(pad.pos, float))
            else:
                site = m.site(TIP_SITE[i])
                self.pad_body.append(int(site.bodyid[0]))
                self.pad_pos.append(m.site_pos[site.id].copy())
        # collision geoms (group 2 in the vendor model) of each finger's distal chain, and of the palm
        def geoms_of(body_name):
            b = m.body(body_name).id
            return [g for g in range(m.ngeom) if m.geom_bodyid[g] == b and m.geom_contype[g] != 0]
        self.chain_geoms = []        # distal chain of each finger (the links that touch things)
        self.finger_geoms = []       # every collision geom of each finger, base links included
        self.chain_bodies = []
        for i in range(N_FINGERS):
            names = [FINGER_PREFIX[i] + s for s in ("middle", "distal", "tip_sensor_frame")]
            self.chain_bodies.append([m.body(n).id for n in names])
            self.chain_geoms.append([g for n in names for g in geoms_of(n)])
            self.finger_geoms.append([g for g in range(m.ngeom) if m.geom_contype[g] != 0
                                      and m.body(m.geom_bodyid[g]).name.startswith(FINGER_PREFIX[i])])
        self.palm_geoms = geoms_of(PALM_BODY)
        self._q_cached = None

    # ------------------------------------------------------------------ static data

    def info(self, friction: float | np.ndarray, kp_scale: float = 1.0) -> HandInfo:
        fr = np.full(N_JOINTS, friction) if np.isscalar(friction) else np.asarray(friction, float)
        return HandInfo(kp=self.kp * kp_scale, kd=self.kd * np.sqrt(kp_scale), tau_cap=self.tau_cap.copy(),
                        friction=fr, q_min=self.q_min.copy(), q_max=self.q_max.copy())

    # ------------------------------------------------------------------ kinematics

    def _set(self, q: np.ndarray) -> None:
        if self._q_cached is not None and np.array_equal(q, self._q_cached):
            return
        self.data.qpos[:] = q
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        self._q_cached = np.array(q, copy=True)

    def pad_point(self, q: np.ndarray, finger: int) -> np.ndarray:
        """Pad centre of the finger in the hand frame."""
        self._set(q)
        b = self.pad_body[finger]
        return self.data.xpos[b] + self.data.xmat[b].reshape(3, 3) @ self.pad_pos[finger]

    def pad_points(self, q: np.ndarray) -> np.ndarray:
        return np.array([self.pad_point(q, i) for i in range(N_FINGERS)])

    def tip_points(self, q: np.ndarray) -> np.ndarray:
        """(5, 3) the very ends of the fingers (the model's tip sites), hand frame."""
        self._set(q)
        return np.array([self.data.site_xpos[self.model.site(n).id] for n in TIP_SITE])

    def pad_jacobian(self, q: np.ndarray, finger: int) -> np.ndarray:
        """(3, 4): velocity of the pad centre per unit joint rate of that finger."""
        p = self.pad_point(q, finger)
        mujoco.mj_jac(self.model, self.data, self._jacp, None, p, self.pad_body[finger])
        return self._jacp[:, fsl(finger)].copy()

    def lever(self, q: np.ndarray, finger: int, u: np.ndarray) -> float:
        """Torque along u produced by 1 N at the pad opposing the closing motion [N m per N]
        (virtual work: F |J u| = tau . u)."""
        return float(np.linalg.norm(self.pad_jacobian(q, finger) @ u))

    def link_points(self, q: np.ndarray, finger: int) -> np.ndarray:
        """Reference points of the finger's distal chain in the hand frame (for the object test)."""
        self._set(q)
        pts = [self.data.xpos[b].copy() for b in self.chain_bodies[finger][:2]]
        pts.append(self.pad_point(q, finger))
        return np.array(pts)

    # ------------------------------------------------------------------ dynamics

    def gravity_torque(self, q: np.ndarray, g_hand: np.ndarray) -> np.ndarray:
        """Joint torques that hold the fingers against gravity; g_hand = gravity in the hand frame."""
        self._set(q)
        self.model.opt.gravity[:] = g_hand
        self.data.qvel[:] = 0.0
        mujoco.mj_comVel(self.model, self.data)
        mujoco.mj_rne(self.model, self.data, 0, self._rne)
        return self._rne.copy()

    # ------------------------------------------------------------------ self distance

    def self_distance(self, q: np.ndarray, finger: int, distmax: float = 0.03) -> float:
        """Smallest distance between this finger's distal chain and the other fingers' or the palm."""
        self._set(q)
        mujoco.mj_collision(self.model, self.data)          # refresh geom poses used by geomDistance
        best = distmax
        others = [g for j in range(N_FINGERS) if j != finger for g in self.finger_geoms[j]] + self.palm_geoms
        for g1 in self.chain_geoms[finger]:
            for g2 in others:
                d = mujoco.mj_geomDistance(self.model, self.data, g1, g2, best, None)
                if d < best:
                    best = d
        return float(best)
