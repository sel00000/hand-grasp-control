"""MuJoCo backend: one left hand on a free-floating wrist, a table and one object.

- `SimHand` is the hand HAL: joint impedance law (the MIT-mode formula) evaluated at 1 kHz like the
  firmware, an effort limit, optional fingertip tactile, temperatures and faults that can be injected.
- `SimArm` stands in for the arm: a Cartesian pose servo on the wrist with a force limit, feed-forward of
  the hand's own weight, and an external-force estimate (the "arm force estimate" of the design).
There is no arm model: the design only needs "the wrist follows a pose target".
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import mujoco
import numpy as np

from ..params import Params
from ..types import (ArmFeedback, Event, EventKind, HandCommand, HandFeedback, N_FINGERS, N_JOINTS, WristTarget)

FINGER_PREFIX = ("l_thumb_", "l_index_finger_", "l_middle_finger_", "l_ring_finger_", "l_pinky_")
G = 9.81


GEOM_TYPE = {"box": mujoco.mjtGeom.mjGEOM_BOX, "cylinder": mujoco.mjtGeom.mjGEOM_CYLINDER,
             "sphere": mujoco.mjtGeom.mjGEOM_SPHERE, "ellipsoid": mujoco.mjtGeom.mjGEOM_ELLIPSOID,
             "capsule": mujoco.mjtGeom.mjGEOM_CAPSULE}


@dataclass
class ObjectSpec:
    """A free body. Sizes as in MuJoCo: box half extents (3); cylinder / capsule (radius, half length, axis = body
    z); sphere (radius,); ellipsoid semi-axes (3). `parts` makes a composite body out of several such geoms."""
    shape: str = "box"                         # "box" | "cylinder" | "sphere" | "ellipsoid" | "capsule" | "composite"
    size: tuple = (0.0225, 0.0225, 0.0225)
    mass: float = 0.08
    xy: tuple = (0.0, 0.0)                     # placed standing on the table at this xy ...
    yaw: float = 0.0
    rgba: tuple = (0.85, 0.33, 0.2, 1.0)
    friction: Optional[tuple] = None           # (sliding, torsional [m], rolling [m]); default: SimParams.object_friction
    # MuJoCo uses the LARGER friction of two touching geoms; the hand's pads have 1.0, so a smaller value here would
    # only act against the table. True: this object's SLIDING friction is the sliding friction of every contact it
    # has (hand, table, fixtures: the pair value "this object against the fingertips"); torsional and rolling
    # friction keep the values the hand contacts had before (the larger of object and pad), which against the table
    # makes the torsional one 0.02 instead of 0.01. False: MuJoCo's rule.
    friction_rules: bool = False
    name: str = "object"
    pos: Optional[tuple] = None                # ... unless an explicit world position of the body origin is given
    quat: Optional[tuple] = None               # explicit orientation (w, x, y, z); default: yaw about z
    parts: Optional[list] = None               # composite: dicts with shape, size, pos, mass (+ quat, rgba)
    rest_height: Optional[float] = None        # height of the body origin above its support when it rests on it
    fit: Optional[dict] = None                 # what perception reports as the graspable solid: shape, size, offset
    damage_force: Optional[float] = None       # N: one hand link pressing harder than this counts as damage
                                               # (evaluation only)
    support_offset: float = 0.0                # height above the table of the surface it rests on (a rest, a stand)

    @property
    def half_height(self) -> float:
        if self.rest_height is not None:
            return self.rest_height
        return {"box": self.size[2] if len(self.size) > 2 else self.size[0],
                "cylinder": self.size[1] if len(self.size) > 1 else self.size[0],
                "capsule": (self.size[1] + self.size[0]) if len(self.size) > 1 else self.size[0],
                "ellipsoid": self.size[2] if len(self.size) > 2 else self.size[0],
                "sphere": self.size[0]}[self.shape]


def _rot_err(R_t: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Rotation vector (world frame) that takes R to R_t."""
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, (R_t @ R.T).flatten())
    if quat[0] < 0:
        quat = -quat
    vel = np.zeros(3)
    mujoco.mju_quat2Vel(vel, quat, 1.0)
    return vel


SETTLE_TIME = 0.3        # s: the object settles on the table; its support force is not counted before


class SimWorld:
    def __init__(self, params: Params, obj: ObjectSpec, wrist_pos=(-0.05, -0.20, 0.72), wrist_R=None,
                 extra_objects: Optional[list] = None, fixtures: Optional[list] = None):
        """obj: the object of the pick-and-place stack (body "object"). extra_objects: further free bodies, named
        by their spec. fixtures: static geoms in the world (dicts with shape, size, pos, optional quat, rgba)."""
        self.params = params
        self.sp = params.sim
        self.track_forces = False            # evaluation: running maxima of the contact forces, every physics step
        self.peak_hand_contact = 0.0         # N, as max_hand_contact() defines it
        self.peak_support = 0.0              # N, object against table / floor / fixtures (after SETTLE_TIME)
        self.support_touch = False           # the object touched table / floor / fixtures since this was cleared
        self.obj_spec = obj
        self.extra_specs = list(extra_objects or [])
        self.fixtures = list(fixtures or [])
        self.rng = np.random.default_rng(self.sp.seed)
        self.model, self.data = self._build(obj, np.asarray(wrist_pos, float),
                                            np.eye(3) if wrist_R is None else wrist_R)
        m, d = self.model, self.data
        self.dt = float(m.opt.timestep)
        self.wrist_body = m.body("wrist").id
        self.obj_body = m.body("object").id
        self.obj_geoms = {g for g in range(m.ngeom) if m.geom_bodyid[g] == self.obj_body}
        self.obj_geom = m.geom("object_geom").id
        self.table_geom = m.geom("table").id
        self.bodies = {spec.name: m.body(spec.name).id for spec in [obj] + self.extra_specs}
        self.hand_bodies = {b for b in range(m.nbody) if m.body(b).name.startswith("l_")}
        jw = m.joint("wrist_free")
        self.w_qadr, self.w_dadr = int(jw.qposadr[0]), int(jw.dofadr[0])
        jo = m.joint("object_free")
        self.o_qadr, self.o_dadr = int(jo.qposadr[0]), int(jo.dofadr[0])
        hand_j = [j for j in range(m.njnt) if m.joint(j).name.startswith("l_")]
        self.q_adr = np.array([m.jnt_qposadr[j] for j in hand_j])
        self.d_adr = np.array([m.jnt_dofadr[j] for j in hand_j])
        self.act = np.array([m.actuator(i).id for i in range(m.nu)])
        self.hand_mass = float(m.body_subtreemass[self.wrist_body])
        # which finger a body belongs to (for contact bookkeeping)
        self.body_finger = {}
        self.pad_bodies = []
        for i, pre in enumerate(FINGER_PREFIX):
            for b in range(m.nbody):
                if m.body(b).name.startswith(pre):
                    self.body_finger[b] = i
            self.pad_bodies.append(m.body(pre + "tip_sensor_frame").id)
        self.hand = SimHand(self)
        self.arm = SimArm(self)
        mujoco.mj_forward(m, d)
        self.arm.reset_target()

    # ------------------------------------------------------------------ model

    def _build(self, obj: ObjectSpec, wrist_pos: np.ndarray, wrist_R: np.ndarray):
        sp = self.sp
        hand = mujoco.MjSpec.from_file(sp.hand_xml)
        self.kp0 = np.array([a.gainprm[0] for a in hand.actuators]) * sp.kp_scale
        self.kd0 = np.array([-a.biasprm[2] for a in hand.actuators]) * np.sqrt(sp.kp_scale)
        self.tau_cap = np.array([a.forcerange[1] for a in hand.actuators])
        for a in hand.actuators:                       # the impedance law is evaluated by SimHand
            a.set_to_motor()
            a.ctrllimited = True
            a.ctrlrange = [-a.forcerange[1], a.forcerange[1]]
        for j in hand.joints:
            j.frictionloss = sp.joint_frictionloss
            j.damping = [sp.joint_damping, 0.0, 0.0]
        for g in hand.geoms:
            if g.contype != 0:                         # collision geoms: friction and torsional contact
                g.condim = 4
                g.friction = list(sp.pad_friction)

        root = mujoco.MjSpec()
        root.modelname = "handctl_world"
        root.option.timestep = sp.timestep
        root.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        root.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
        root.option.impratio = sp.impratio
        root.visual.global_.offwidth = 1280
        root.visual.global_.offheight = 960
        root.visual.headlight.ambient = [0.45, 0.45, 0.45]
        root.visual.headlight.diffuse = [0.6, 0.6, 0.6]
        root.visual.rgba.haze = [0.93, 0.94, 0.96, 1.0]
        root.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                         rgb1=[0.93, 0.95, 0.98], rgb2=[0.72, 0.78, 0.86], width=256, height=256)
        wb = root.worldbody
        wb.add_light(pos=[0.3, -0.5, 1.6], dir=[-0.2, 0.3, -1.0], diffuse=[0.5, 0.5, 0.5])
        wb.add_light(pos=[-0.6, 0.4, 1.4], dir=[0.4, -0.3, -1.0], diffuse=[0.3, 0.3, 0.3])
        wb.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[2, 2, 0.05],
                    rgba=[0.86, 0.87, 0.89, 1], contype=1, conaffinity=1)
        th = sp.table_height
        wb.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.45, 0.40, 0.02],
                    pos=[0.10, 0.0, th - 0.02], rgba=[0.78, 0.70, 0.60, 1], friction=[0.8, 0.005, 0.0001])
        wb.add_site(name="place_mark", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.03, 0.0005, 0],
                    pos=[0, 0, th + 0.0006], rgba=[0.2, 0.6, 0.3, 0.6])
        for k, fx in enumerate(self.fixtures):
            size = list(fx["size"]) + [0.0] * (3 - len(fx["size"]))
            wb.add_geom(name=fx.get("name", f"fixture{k}"), type=GEOM_TYPE[fx["shape"]], size=size,
                        pos=list(fx["pos"]), quat=list(fx.get("quat", (1, 0, 0, 0))),
                        rgba=list(fx.get("rgba", (0.55, 0.55, 0.58, 1))), friction=[0.8, 0.005, 0.0001])
        if obj.name != "object":
            raise ValueError("the first object must be named 'object'")
        for spec in [obj] + self.extra_specs:
            self._add_object(wb, spec, th)
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, wrist_R.flatten())
        wr = wb.add_body(name="wrist", pos=list(wrist_pos), quat=list(quat))
        wr.add_freejoint(name="wrist_free")
        wr.add_geom(name="wrist_geom", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.006, 0, 0], mass=0.05,
                    contype=0, conaffinity=0, rgba=[0.9, 0.8, 0.1, 1])
        frame = wr.add_frame(name="hand_mount")
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            root.attach(hand, prefix="", frame=frame)
            model = root.compile()
        return model, mujoco.MjData(model)

    def _add_object(self, wb, spec: ObjectSpec, th: float) -> None:
        sp = self.sp
        pos = list(spec.pos) if spec.pos is not None else [spec.xy[0], spec.xy[1], th + spec.half_height + 0.0005]
        quat = list(spec.quat) if spec.quat is not None else [np.cos(spec.yaw / 2), 0, 0, np.sin(spec.yaw / 2)]
        body = wb.add_body(name=spec.name, pos=pos, quat=quat)
        body.add_freejoint(name=f"{spec.name}_free")
        friction = list(spec.friction or sp.object_friction)
        if spec.friction_rules:                                  # only the sliding coefficient changes hands
            friction = [friction[0], max(friction[1], sp.pad_friction[1]), max(friction[2], sp.pad_friction[2])]
        parts = spec.parts if spec.shape == "composite" else [dict(shape=spec.shape, size=spec.size, mass=spec.mass)]
        for k, part in enumerate(parts):
            size = list(part["size"]) + [0.0] * (3 - len(part["size"]))
            body.add_geom(name=f"{spec.name}_geom" + (f"_{k}" if k else ""), type=GEOM_TYPE[part["shape"]], size=size,
                          pos=list(part.get("pos", (0, 0, 0))), quat=list(part.get("quat", (1, 0, 0, 0))),
                          mass=part["mass"], rgba=list(part.get("rgba", spec.rgba)), condim=6,
                          friction=friction,                     # condim 6: rolling resistance too
                          priority=1 if spec.friction_rules else 0)

    def set_place_mark(self, xy) -> None:
        self.model.site_pos[self.model.site("place_mark").id][:2] = xy

    # ------------------------------------------------------------------ stepping

    @property
    def time(self) -> float:
        return float(self.data.time)

    def step(self) -> None:
        """One physics step = one firmware period."""
        self.hand.firmware_step()
        self.arm.servo_step()
        mujoco.mj_step(self.model, self.data)
        if self.track_forces:
            self.peak_hand_contact = max(self.peak_hand_contact, self.max_hand_contact())
            support = self.object_support_force()
            if support > 0.0:
                self.support_touch = True
            if self.data.time > SETTLE_TIME:
                self.peak_support = max(self.peak_support, support)

    # ------------------------------------------------------------------ ground truth (evaluation only)

    def object_support_force(self) -> float:
        """Total normal force between the object and the world (table, floor, fixtures) [N]."""
        m, d = self.model, self.data
        total = 0.0
        for k in range(d.ncon):
            c = d.contact[k]
            if c.efc_address < 0:
                continue
            g1, g2 = int(c.geom1), int(c.geom2)
            if (g1 in self.obj_geoms and int(m.geom_bodyid[g2]) == 0) or \
                    (g2 in self.obj_geoms and int(m.geom_bodyid[g1]) == 0):
                total += float(d.efc_force[c.efc_address])
        return total

    def object_pos(self) -> np.ndarray:
        return self.data.xpos[self.obj_body].copy()

    def object_R(self) -> np.ndarray:
        return self.data.xmat[self.obj_body].reshape(3, 3).copy()

    def object_speed(self) -> float:
        return float(np.linalg.norm(self.data.qvel[self.o_dadr:self.o_dadr + 3]))

    def finger_object_forces(self) -> np.ndarray:
        """(5,) normal force between each finger and the object [N] (palm contacts are not counted)."""
        f = np.zeros(N_FINGERS)
        m, d = self.model, self.data
        wrench = np.zeros(6)
        for k in range(d.ncon):
            c = d.contact[k]
            if c.geom1 in self.obj_geoms or c.geom2 in self.obj_geoms:
                other = c.geom2 if c.geom1 in self.obj_geoms else c.geom1
                finger = self.body_finger.get(int(m.geom_bodyid[other]))
                if finger is not None:
                    mujoco.mj_contactForce(m, d, k, wrench)
                    f[finger] += abs(wrench[0])
        return f

    def pad_forces(self) -> np.ndarray:
        """(5,) total normal force on each fingertip pad body, any contact partner [N] (the tactile module)."""
        f = np.zeros(N_FINGERS)
        m, d = self.model, self.data
        wrench = np.zeros(6)
        for k in range(d.ncon):
            c = d.contact[k]
            b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
            for i, pb in enumerate(self.pad_bodies):
                if b1 == pb or b2 == pb:
                    mujoco.mj_contactForce(m, d, k, wrench)
                    f[i] += abs(wrench[0])
        return f

    def object_on_table(self) -> bool:
        d = self.data
        for k in range(d.ncon):
            c = d.contact[k]
            g1, g2 = int(c.geom1), int(c.geom2)
            if (g1 in self.obj_geoms and g2 == self.table_geom) or (g2 in self.obj_geoms and g1 == self.table_geom):
                return True
        return False

    def object_supported(self) -> bool:
        """The object touches the table, the floor or a fixture (anything of the world that is not the hand)."""
        m, d = self.model, self.data
        for k in range(d.ncon):
            c = d.contact[k]
            g1, g2 = int(c.geom1), int(c.geom2)
            if g1 in self.obj_geoms and int(m.geom_bodyid[g2]) == 0:
                return True
            if g2 in self.obj_geoms and int(m.geom_bodyid[g1]) == 0:
                return True
        return False

    def max_hand_contact(self, name: str = "object") -> float:
        """Largest normal force ONE link of the hand (a fingertip, a phalanx, the palm) puts on the named body [N],
        summed over that link's contact points: a fingertip often touches in two points, and what a damage limit
        is compared with is the load of the whole fingertip."""
        m, d = self.model, self.data
        body = self.bodies[name]
        per_link: dict = {}
        for k in range(d.ncon):
            c = d.contact[k]
            if c.efc_address < 0:
                continue
            b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
            if b1 == body and b2 in self.hand_bodies:
                link = b2
            elif b2 == body and b1 in self.hand_bodies:
                link = b1
            else:
                continue
            # first row of a contact = its normal force
            per_link[link] = per_link.get(link, 0.0) + float(d.efc_force[c.efc_address])
        return max(per_link.values(), default=0.0)

    # ---- any named body (the extra objects of in-hand tasks)

    def body_pos(self, name: str) -> np.ndarray:
        return self.data.xpos[self.bodies[name]].copy()

    def body_R(self, name: str) -> np.ndarray:
        return self.data.xmat[self.bodies[name]].reshape(3, 3).copy()

    def body_vel(self, name: str) -> np.ndarray:
        """(6,) linear velocity (world) and angular velocity (body frame) of the body's free joint."""
        adr = int(self.model.joint(f"{name}_free").dofadr[0])
        return self.data.qvel[adr:adr + 6].copy()

    def set_body_pose(self, name: str, pos, quat=None) -> None:
        adr = int(self.model.joint(f"{name}_free").qposadr[0])
        self.data.qpos[adr:adr + 3] = pos
        if quat is not None:
            self.data.qpos[adr + 3:adr + 7] = quat
        dadr = int(self.model.joint(f"{name}_free").dofadr[0])
        self.data.qvel[dadr:dadr + 6] = 0.0

    def teleport_object(self, pos, vel=(0, 0, 0)) -> None:
        """Fault injection: move the object somewhere else (e.g. take it out of the hand)."""
        self.data.qpos[self.o_qadr:self.o_qadr + 3] = pos
        self.data.qvel[self.o_dadr:self.o_dadr + 6] = 0.0
        self.data.qvel[self.o_dadr:self.o_dadr + 3] = vel


class SimHand:
    """Hand HAL on the simulator. Units: rad, N m. The real driver converts to the SDK's units."""

    def __init__(self, world: SimWorld):
        self.w = world
        self.kp = world.kp0.copy()
        self.kd = world.kd0.copy()
        self.limit = world.tau_cap.copy()
        self.q_d = None
        self.dq_d = np.zeros(N_JOINTS)
        self.tau_ff = np.zeros(N_JOINTS)
        self.tau = np.zeros(N_JOINTS)
        self.temp = np.full(N_JOINTS, 35.0)
        self.fault = 0
        self.comm_ok = True
        self.estopped = False

    def read(self) -> HandFeedback:
        w, d = self.w, self.w.data
        q = d.qpos[w.q_adr].copy()
        dq = d.qvel[w.d_adr].copy()
        if w.sp.encoder_noise > 0:
            q += w.rng.normal(0.0, w.sp.encoder_noise, N_JOINTS)
        tactile = w.pad_forces() if w.sp.tactile else None
        return HandFeedback(stamp=w.time, q=q, dq=dq, effort=self.tau.copy(), temp=self.temp.copy(),
                            tactile=tactile, fault=self.fault, comm_ok=self.comm_ok)

    def write(self, cmd: HandCommand) -> None:
        self.q_d, self.dq_d, self.tau_ff = cmd.q_d.copy(), cmd.dq_d.copy(), cmd.tau_ff.copy()

    def set_gains(self, kp: np.ndarray, kd: np.ndarray) -> None:
        self.kp, self.kd = np.asarray(kp, float).copy(), np.asarray(kd, float).copy()

    def set_effort_limits(self, limit: np.ndarray) -> None:
        self.limit = np.minimum(np.asarray(limit, float), self.w.tau_cap)

    def estop(self) -> None:
        self.estopped = True

    def clear_estop(self) -> None:
        self.estopped = False
        self.fault = 0

    def firmware_step(self) -> None:
        w, d = self.w, self.w.data
        if self.estopped or self.fault != 0 or not self.comm_ok or self.q_d is None:
            self.tau = np.zeros(N_JOINTS)              # motors off; the joints are back-drivable
        else:
            q, dq = d.qpos[w.q_adr], d.qvel[w.d_adr]
            tau = self.kp * (self.q_d - q) + self.kd * (self.dq_d - dq) + self.tau_ff
            self.tau = np.clip(tau, -self.limit, self.limit)
        d.ctrl[w.act] = self.tau


class SimArm:
    """Wrist pose servo with a force limit and an external-force estimate."""

    def __init__(self, world: SimWorld):
        self.w = world
        self.ap = world.params.arm
        self.p_cmd = np.zeros(3)
        self.R_cmd = np.eye(3)
        self.v_cmd = np.zeros(3)
        self.a_cmd = np.zeros(3)
        self.t_cmd = 0.0
        self.guarded = False
        self.f_ext = np.zeros(3)
        self.f_pd = np.zeros(3)
        self._guard_ref = 0.0
        self._guard_since = None
        self._guard_fired = False
        self.events: list = []
        self.fault = False
        self.estopped = False

    def reset_target(self) -> None:
        d, w = self.w.data, self.w
        self.p_cmd = d.xpos[w.wrist_body].copy()
        self.R_cmd = d.xmat[w.wrist_body].reshape(3, 3).copy()
        self.v_cmd[:] = 0.0
        self.a_cmd[:] = 0.0
        self.t_cmd = w.time

    def read(self) -> ArmFeedback:
        d, w = self.w.data, self.w
        f = self.f_ext.copy()
        return ArmFeedback(stamp=w.time, p=d.xpos[w.wrist_body].copy(),
                           R=d.xmat[w.wrist_body].reshape(3, 3).copy(),
                           v=d.qvel[w.w_dadr:w.w_dadr + 3].copy(), f_ext=f, fault=self.fault)

    def write(self, target: WristTarget) -> None:
        if self.estopped:
            return
        if target.guarded and not self.guarded:        # a guarded move begins: remember the load now
            self._guard_ref = float(self.f_ext[2])
            self._guard_since = None
            self._guard_fired = False
        self.guarded = target.guarded
        self.p_cmd, self.R_cmd = target.p.copy(), target.R.copy()
        self.v_cmd, self.a_cmd = target.v.copy(), target.a.copy()
        self.t_cmd = self.w.time

    def estop(self) -> None:
        if not self.estopped:
            self.reset_target()                         # brakes: hold where it is
        self.estopped = True
        self.guarded = False

    def clear_estop(self) -> None:
        self.estopped = False
        self.fault = False

    def pop_events(self) -> list:
        ev, self.events = self.events, []
        return ev

    def servo_step(self) -> None:
        w, d, ap = self.w, self.w.data, self.ap
        b = w.wrist_body
        p = d.xpos[b]
        R = d.xmat[b].reshape(3, 3)
        v = d.qvel[w.w_dadr:w.w_dadr + 3]
        omega = R @ d.qvel[w.w_dadr + 3:w.w_dadr + 6]
        # first-order hold of the 25 Hz target between commands (at most 60 ms ahead)
        ahead = min(w.time - self.t_cmd, 0.06)
        p_t = self.p_cmd + self.v_cmd * ahead
        f_pd = ap.kp_lin * (p_t - p) + ap.kd_lin * (self.v_cmd - v)
        n = float(np.linalg.norm(f_pd))
        if n > ap.f_max:
            f_pd *= ap.f_max / n
        weight = np.array([0.0, 0.0, w.hand_mass * G])
        f = f_pd + weight + w.hand_mass * self.a_cmd     # feed-forward: tool weight and planned acceleration
        t_pd = ap.kp_rot * _rot_err(self.R_cmd, R) - ap.kd_rot * omega
        n = float(np.linalg.norm(t_pd))
        if n > ap.t_max:
            t_pd *= ap.t_max / n
        r = d.subtree_com[b] - p                           # r x (0, 0, mg), written out (np.cross is slow)
        tq = t_pd + np.array([r[1] * weight[2], -r[0] * weight[2], 0.0])
        d.xfrc_applied[b, :3] = f
        d.xfrc_applied[b, 3:] = tq
        # external force on the hand = what the feedback part has to cancel
        a = w.dt / (ap.f_ext_lpf + w.dt)
        self.f_pd = f_pd
        raw = -f_pd
        if ap.f_ext_noise > 0:                      # raw noise sized so that the filtered estimate has that std
            raw = raw + w.rng.normal(0.0, ap.f_ext_noise / np.sqrt(a / (2.0 - a)), 3)
        self.f_ext += a * (raw - self.f_ext)
        if self.guarded and not self._guard_fired:
            pushed = self.f_ext[2] - self._guard_ref > ap.support_force
            if pushed:
                if self._guard_since is None:
                    self._guard_since = w.time
                if w.time - self._guard_since >= ap.support_time:
                    self._guard_fired = True
                    self.events.append(Event(EventKind.SUPPORT_CONTACT, w.time))
            else:
                self._guard_since = None
