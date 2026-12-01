"""Rig for in-hand tasks: the hand is held still (palm up by default), loose objects lie on it, and joint targets
are sent open loop through the same joint impedance law (stiffness, damping, torque caps) as the rest of the stack.

    rig = InHandRig([ObjectSpec(shape="sphere", size=(0.016,), mass=0.03, name="object", pos=rig_point(...)), ...])
    rig.reset(q0)
    out = rig.rollout(lambda t, rig: q_target(t), T=10.0)

The in-hand tasks are outside the pick-and-place design (docs/01 section 9): there is no sequencer and no force
regulator here, only the hardware abstraction (joint impedance, torque caps, gravity feed-forward).
"""
from __future__ import annotations

from typing import Callable, Optional

import mujoco
import numpy as np

from ..hal.sim_mujoco import ObjectSpec, SimWorld
from ..hand_model import HandModel
from ..params import Params
from ..types import HandCommand, N_JOINTS

# hand frame: fingers along -z, palm normal -y, thumb on +x.  Palm up: -y_hand -> +z_world, fingers -> +x_world.
PALM_UP_R = np.array([[0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
WRIST_POS = np.array([0.0, 0.0, 0.62])
GRAVITY = np.array([0.0, 0.0, -9.81])


def hand_to_world(p_hand, wrist_pos=WRIST_POS, wrist_R=PALM_UP_R) -> np.ndarray:
    """A point given in the hand (mount) frame, in world coordinates."""
    return np.asarray(wrist_pos, float) + np.asarray(wrist_R, float) @ np.asarray(p_hand, float)


class InHandRig:
    def __init__(self, objects: list, params: Optional[Params] = None, wrist_pos=WRIST_POS, wrist_R=PALM_UP_R,
                 fixtures: Optional[list] = None, gravity_ff: bool = True, control_dt: float = 0.01):
        self.P = params or Params()
        self.objects = list(objects)
        self.wrist_pos, self.wrist_R = np.asarray(wrist_pos, float), np.asarray(wrist_R, float)
        self.world = SimWorld(self.P, self.objects[0], self.wrist_pos, self.wrist_R, extra_objects=self.objects[1:],
                              fixtures=fixtures)
        self.model = HandModel(self.P.sim.hand_xml)
        self.gravity_ff = gravity_ff
        self.control_dt = control_dt
        self.n_sub = int(round(control_dt / self.world.dt))
        self.names = [o.name for o in self.objects]
        m = self.world.model
        self._obj_qadr = {n: int(m.joint(f"{n}_free").qposadr[0]) for n in self.names}
        self._q0_objects = {n: self.world.data.qpos[a:a + 7].copy() for n, a in self._obj_qadr.items()}
        self.q_min, self.q_max = self.model.q_min.copy(), self.model.q_max.copy()

    # ------------------------------------------------------------------ state

    def q(self) -> np.ndarray:
        return self.world.data.qpos[self.world.q_adr].copy()

    def to_hand(self, p_world) -> np.ndarray:
        """A world point in the hand frame (as measured, i.e. with the wrist's small servo error)."""
        d, w = self.world.data, self.world
        R = d.xmat[w.wrist_body].reshape(3, 3)
        return R.T @ (np.asarray(p_world, float) - d.xpos[w.wrist_body])

    def obj_pos_hand(self, name: str) -> np.ndarray:
        return self.to_hand(self.world.body_pos(name))

    def obj_R_hand(self, name: str) -> np.ndarray:
        d, w = self.world.data, self.world
        return d.xmat[w.wrist_body].reshape(3, 3).T @ self.world.body_R(name)

    def reset(self, q0: np.ndarray, settle: float = 0.5, object_poses: Optional[dict] = None) -> None:
        """Hand joints to q0, objects back to their initial poses (or the given {name: (pos, quat)}), then hold
        q0 for `settle` seconds."""
        w = self.world
        mujoco.mj_resetData(w.model, w.data)
        w.data.qpos[w.q_adr] = np.clip(q0, self.q_min, self.q_max)
        for n, a in self._obj_qadr.items():
            w.data.qpos[a:a + 7] = self._q0_objects[n]
        if object_poses:
            for n, (pos, quat) in object_poses.items():
                w.set_body_pose(n, pos, quat)
        mujoco.mj_forward(w.model, w.data)
        w.arm.reset_target()
        w.arm.p_cmd, w.arm.R_cmd = self.wrist_pos.copy(), self.wrist_R.copy()
        for _ in range(int(round(settle / self.control_dt))):
            self.step(q0)

    def step(self, q_d: np.ndarray, tau_extra: Optional[np.ndarray] = None, dq_d: Optional[np.ndarray] = None) -> None:
        """One control period: send the joint targets (plus optional extra feed-forward torque) and advance."""
        w = self.world
        q_d = np.clip(q_d, self.q_min, self.q_max)
        tau = np.zeros(N_JOINTS)
        if self.gravity_ff:
            R = w.data.xmat[w.wrist_body].reshape(3, 3)
            tau = self.model.gravity_torque(self.q(), R.T @ GRAVITY)
        if tau_extra is not None:
            tau = tau + tau_extra
        w.hand.write(HandCommand(q_d=q_d, dq_d=np.zeros(N_JOINTS) if dq_d is None else dq_d, tau_ff=tau))
        for _ in range(self.n_sub):
            w.step()

    # ------------------------------------------------------------------ rollout

    def rollout(self, policy: Callable, T: float, recorder=None, record_every: int = 4,
                stop: Optional[Callable] = None) -> dict:
        """policy(t, rig) -> q_d (20,) or (q_d, tau_extra). Returns arrays sampled every control period:
        t, q, and per object pos (hand frame), R (hand frame). stop(rig) -> True ends the rollout early."""
        n = int(round(T / self.control_dt))
        out = {"t": [], "q": [], "pos": {k: [] for k in self.names}, "R": {k: [] for k in self.names}}
        t0 = self.world.time
        for k in range(n):
            t = self.world.time - t0
            cmd = policy(t, self)
            if isinstance(cmd, tuple):
                self.step(cmd[0], cmd[1])
            else:
                self.step(cmd)
            out["t"].append(self.world.time - t0)
            out["q"].append(self.q())
            for name in self.names:
                out["pos"][name].append(self.obj_pos_hand(name))
                out["R"][name].append(self.obj_R_hand(name))
            if recorder is not None and k % record_every == 0:
                recorder.add_frame(f"t={t:5.2f}s")
            if stop is not None and stop(self):
                break
        out["t"], out["q"] = np.array(out["t"]), np.array(out["q"])
        out["pos"] = {k: np.array(v) for k, v in out["pos"].items()}
        out["R"] = {k: np.array(v) for k, v in out["R"].items()}
        return out


def close_up_recorder(rig: InHandRig, path: Optional[str] = None, stills_dir: Optional[str] = None, size=(960, 720),
                      azimuth: float = 150.0, elevation: float = -42.0, distance: float = 0.38, fps: float = 25.0):
    """A video recorder looking at the palm. Needs MUJOCO_GL=egl without a display. Call .add_frame(label) and
    .close(); with stills_dir, .still(name, label) saves one picture."""
    from ..tools.record import Recorder
    rec = Recorder(rig.world, path=path, size=size, fps=fps, azimuth=azimuth, elevation=elevation, distance=distance,
                   follow=False, stills_dir=stills_dir)
    rec.lookat = hand_to_world([0.0, -0.03, -0.10], rig.wrist_pos, rig.wrist_R)
    return rec
