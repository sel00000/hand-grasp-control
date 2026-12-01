"""Messages exchanged between the layers (docs/architecture.md section 5).

Everything that crosses a layer boundary is defined here and nowhere else.
Joint order (20): thumb 0-3, index 4-7, middle 8-11, ring 12-15, pinky 16-19.
Per finger: [flex of the base joint, abduction, second flexion, third flexion].
All angles in rad, torques in N m, forces in N, lengths in m, times in s, world frame z up.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import numpy as np

N_FINGERS = 5
JOINTS_PER_FINGER = 4
N_JOINTS = N_FINGERS * JOINTS_PER_FINGER
FINGER_NAMES = ("thumb", "index", "middle", "ring", "pinky")
THUMB, INDEX, MIDDLE, RING, PINKY = range(N_FINGERS)


def fsl(i: int) -> slice:
    """Slice of the 20-vector that holds the four joints of finger i."""
    return slice(JOINTS_PER_FINGER * i, JOINTS_PER_FINGER * (i + 1))


# ----------------------------------------------------------------------------- enums


class Phase(Enum):
    P0_READY = "P0_READY"
    P1_PERCEIVE = "P1_PERCEIVE"
    P2_PLAN = "P2_PLAN"
    P3_REACH = "P3_REACH"
    P4_GRASP = "P4_GRASP"
    P5_SECURE = "P5_SECURE"
    P6_LIFT = "P6_LIFT"
    P7_CARRY = "P7_CARRY"
    P8_PLACE = "P8_PLACE"
    P9_RELEASE = "P9_RELEASE"
    P10_RETREAT = "P10_RETREAT"
    RECOVER = "RECOVER"
    SAFE = "SAFE"
    ESTOP = "ESTOP"
    DONE = "DONE"          # one pick-and-place finished and confirmed (the runner stops here)


class ForceClass(Enum):
    GENTLE = "GENTLE"
    FIRM = "FIRM"
    POWER = "POWER"


class FingerMode(Enum):
    LIMIT = "LIMIT"              # the commander keeps driving, only the force cap acts
    HOLD_FORCE = "HOLD_FORCE"    # the regulator holds the force


class Role(Enum):
    FORCE = "FORCE"
    ANCHOR = "ANCHOR"
    PASSIVE = "PASSIVE"


class FsmState(Enum):
    MONITOR = "MONITOR"
    DETECT = "DETECT"
    REGULATE = "REGULATE"
    RETURN = "RETURN"


class ContactKind(Enum):
    NONE = "NONE"
    OBJECT = "OBJECT"
    SELF = "SELF"
    UNKNOWN = "UNKNOWN"


class Authority(Enum):
    POLICY = "POLICY"      # P4 commander slot (learned policy, or its scripted stand-in)
    SCRIPT = "SCRIPT"
    TELEOP = "TELEOP"
    HOLD = "HOLD"          # wrist only: keep the frozen target


class AuthorityPolicy(Enum):
    PER_FINGER = "PER_FINGER"
    WHOLE_HAND = "WHOLE_HAND"


class GainProfile(Enum):
    LOW = "LOW"            # P0-P3 and after P9 (B.10)
    OPERATE = "OPERATE"    # P4-P9, never changed while holding


class EventKind(Enum):
    # finger events (regulator -> sequencer), carry the finger index
    CONTACT_ONSET = "CONTACT_ONSET"
    CONTACT_CONFIRMED = "CONTACT_CONFIRMED"
    LOST = "LOST"
    LOST_CLEARED = "LOST_CLEARED"
    CONTACT_SHIFT = "CONTACT_SHIFT"
    RELEASED = "RELEASED"
    # safety events (supervisor -> sequencer)
    THERMAL_WARN = "THERMAL_WARN"
    THERMAL_URGENT = "THERMAL_URGENT"
    LIMIT = "LIMIT"
    CMD_STALE = "CMD_STALE"
    CMD_DEAD = "CMD_DEAD"
    COMM_DEGRADED = "COMM_DEGRADED"
    FAULT = "FAULT"
    ESTOP = "ESTOP"
    # arm events (arm -> sequencer)
    SUPPORT_CONTACT = "SUPPORT_CONTACT"
    ARM_FAULT = "ARM_FAULT"


class WristMotion(Enum):
    HOLD = "HOLD"          # keep the frozen target (never re-anchored to the measured pose)
    MOVE = "MOVE"          # acceleration-limited straight move to p_goal / R_goal
    GUARDED = "GUARDED"    # like MOVE, constant low speed, the arm reports SUPPORT_CONTACT
    LIFT = "LIFT"          # +z by lift_step per tick, lead over measured <= lift_lead, rotation frozen
    GRASP = "GRASP"        # the P4 commander (policy slot) drives the wrist
    STOP = "STOP"          # decelerate to a stop, then hold


class FingerMotion(Enum):
    PRESHAPE = "PRESHAPE"  # go to plan.q_pre
    GRASP = "GRASP"        # the P4 commander (policy slot) drives the fingers
    LATCH = "LATCH"        # keep the targets that were being sent when this directive began
    OPEN = "OPEN"          # plan.q_open (fully open)


# ----------------------------------------------------------------------------- plan and scene


@dataclass
class PrimitiveFit:
    """Shape completion of the partial point cloud by a basic solid (docs 02, C.2)."""
    shape: str                 # "box" | "cylinder" | "sphere" | "ellipsoid"
    size: np.ndarray           # box: half extents (3); cylinder: (radius, half length, axis = z of R);
                               #  sphere: (radius,); ellipsoid: semi-axes (3)
    pos: np.ndarray            # centre, world (3)
    R: np.ndarray              # orientation, world (3, 3)


@dataclass
class SceneState:
    stamp: float
    points: np.ndarray                 # (N, 3) world, partial cloud of the target, fixed at P1
    support_z: float                   # height of the surface the object stands on
    centroid: np.ndarray               # (3,)
    primitive: Optional[PrimitiveFit] = None
    hull_eq: Optional[np.ndarray] = None   # (M, 4) facets n.x + d <= 0 inside; filled by perception
    table_z: Optional[float] = None        # height of the table the fingertips must stay above, when it differs
                                           #  from support_z (an object lying on a rest); None = support_z


@dataclass
class Support:
    """A place where an object may be set down: wrist xy to go to, and the surface height."""
    xy: np.ndarray             # (2,) wrist xy at which the held object is above this support
    z: float                   # surface height
    name: str = ""


@dataclass
class GraspPlan:
    taxonomy_id: str
    q_open: np.ndarray                 # (20,) fully open posture, the release target
    q_pre: np.ndarray                  # (20,) pre-shape (20-60 % towards q_ref)
    q_ref: np.ndarray                  # (20,) taxonomy reference posture
    q_close: np.ndarray                # (20,) end point of a scripted closing (q_ref plus overshoot)
    finger_mask: np.ndarray            # (5,) bool, fingers that take part
    roles: tuple                       # 5 x Role
    fingertip_grasp: bool
    palm_involved: bool
    require_thumb: bool                # A.3: thumb must be confirmed
    min_confirmed_others: int          # A.3: how many of the other participating fingers must be confirmed
    force_class: Optional[ForceClass]  # None = implicit path (closing speed decides, teleoperation)
    force_target: np.ndarray           # (5,) per-finger force target at scale 1 [N] (0 for PASSIVE)
    m_hat: float                       # expected mass [kg]
    mu_hat: float                      # expected friction
    authority_policy: AuthorityPolicy
    # wrist (world frame; the "wrist" is the hand mount frame)
    p_pregrasp: np.ndarray             # (3,)
    p_grasp: np.ndarray                # (3,)
    R_grasp: np.ndarray                # (3, 3)
    approach_dir: np.ndarray           # (3,) unit, from pre-grasp to grasp
    # place
    p_preplace: np.ndarray             # (3,) wrist position above the place spot
    place_support: Support = None      # where to put it
    pick_support: Support = None       # where it was picked (always a known support)
    object_place_xyz: Optional[np.ndarray] = None   # where the object's centre should end up
    retreat_dist: float = 0.10
    u_close: Optional[np.ndarray] = None            # (5, 4) closing direction per finger; None = (q_ref - q_open)


# ----------------------------------------------------------------------------- 25 Hz messages


@dataclass
class WristTarget:
    p: np.ndarray                      # (3,) world
    R: np.ndarray                      # (3, 3) world
    v: np.ndarray = field(default_factory=lambda: np.zeros(3))   # feed-forward velocity
    a: np.ndarray = field(default_factory=lambda: np.zeros(3))   # feed-forward acceleration
    guarded: bool = False              # the arm watches for support contact while this is set


@dataclass
class CommanderCmd:
    stamp: float
    source: Authority
    q_h: np.ndarray                    # (20,) target of ALL fingers
    wrist: WristTarget


@dataclass
class WristDirective:
    motion: WristMotion
    seq: int = 0                       # incremented whenever a NEW motion starts
    p_goal: Optional[np.ndarray] = None
    R_goal: Optional[np.ndarray] = None
    v_max: float = 0.15
    a_max: float = 2.0


@dataclass
class FingerDirective:
    motion: FingerMotion
    seq: int = 0


@dataclass
class PhaseState:
    stamp: float
    phase: Phase
    sub: str = ""                                  # "P5a".."P5d", "R0".."R3", "S0".."S4"
    wrist_authority: Authority = Authority.SCRIPT
    finger_authority: Authority = Authority.SCRIPT
    force_class: Optional[ForceClass] = None
    scale: float = 1.0                             # force ladder
    gamma_ff: float = 1.0                          # acceleration feed-forward
    mode: tuple = (FingerMode.LIMIT,) * N_FINGERS
    role: tuple = (Role.PASSIVE,) * N_FINGERS
    release: tuple = (False,) * N_FINGERS
    gain_profile: GainProfile = GainProfile.LOW
    authority_policy: AuthorityPolicy = AuthorityPolicy.PER_FINGER
    wrist: WristDirective = field(default_factory=lambda: WristDirective(WristMotion.HOLD))
    fingers: FingerDirective = field(default_factory=lambda: FingerDirective(FingerMotion.OPEN))
    plan: Optional[GraspPlan] = None               # the plan in force (None before P2)


# ----------------------------------------------------------------------------- 500 Hz messages


@dataclass
class HandFeedback:
    stamp: float
    q: np.ndarray                      # (20,)
    dq: np.ndarray                     # (20,)
    effort: np.ndarray                 # (20,) joint torque the drive is applying [N m]
    temp: np.ndarray                   # (20,) joint MCU temperature [deg C]
    tactile: Optional[np.ndarray] = None   # (5,) fingertip total force [N], None without the module
    imu_acc: np.ndarray = field(default_factory=lambda: np.zeros(3))
    imu_gyro: np.ndarray = field(default_factory=lambda: np.zeros(3))
    fault: int = 0
    comm_ok: bool = True


@dataclass
class HandCommand:
    q_d: np.ndarray                    # (20,)
    dq_d: np.ndarray                   # (20,)
    tau_ff: np.ndarray                 # (20,)


@dataclass
class ArmFeedback:
    stamp: float
    p: np.ndarray                      # (3,) measured wrist position, world
    R: np.ndarray                      # (3, 3) measured wrist orientation, world
    v: np.ndarray                      # (3,) linear velocity
    f_ext: np.ndarray                  # (3,) estimated external force on the hand, world [N]
    fault: bool = False

    @property
    def load(self) -> float:
        """Weight hanging on the hand beyond the hand itself [N] (positive = pulling down)."""
        return float(-self.f_ext[2])


@dataclass
class FingerState:
    state: FsmState = FsmState.MONITOR
    mode: FingerMode = FingerMode.LIMIT
    role: Role = Role.PASSIVE
    kind: ContactKind = ContactKind.NONE
    lost: bool = False
    at_setpoint: bool = False
    at_limit: bool = False
    D: float = 0.0                     # closing offset being held [rad along u]
    y: float = 0.0                     # feedback quantity
    target: float = 0.0                # its target
    tau_app: float = 0.0               # closing torque being applied along u [N m]
    blocked: bool = False
    force_class: Optional[ForceClass] = None

    @property
    def in_regulate(self) -> bool:
        return self.state == FsmState.REGULATE


@dataclass
class Event:
    kind: EventKind
    stamp: float
    finger: Optional[int] = None
    data: Optional[dict] = None


# ----------------------------------------------------------------------------- sequencer inputs


@dataclass
class SeqInputs:
    """Everything the sequencer may look at on one 25 Hz tick."""
    now: float
    fingers: list                      # 5 x FingerState, the latest summaries
    events: list                       # Event objects that arrived since the previous sequencer tick
    arm: ArmFeedback
    wrist_done: int = -1               # seq of the last WristDirective whose motion finished
    fingers_done: int = -1             # seq of the last FingerDirective whose target was reached
    gamma_ff_plan: float = 1.0         # from the commander's current trajectory (B.8)
    temp_max: float = 25.0             # highest joint MCU temperature [deg C]
    hand_ready: bool = True            # P0 checks passed (diagnostics, comm, gains read back, baselines)


# ----------------------------------------------------------------------------- grasp templates


@dataclass
class Pad:
    """Reference contact point of a finger: centre of the fingertip pad."""
    body: str                          # body name in the hand model
    pos: np.ndarray                    # (3,) in that body's frame
    normal: np.ndarray                 # (3,) outward normal of the pad, in that body's frame


@dataclass
class GraspTemplate:
    """A one-parameter family of hand postures: q(s) = q_wide + s (q_tips - q_wide), s in [0, 1].

    At s = 0 the opposing pads are w_max apart, at s = 1 they touch. The object's grasp point goes to
    `center` (hand mount frame), the pads close along `opposition_axis`, the hand advances onto the
    object along `approach_axis`.
    """
    taxonomy_id: str
    q_open: np.ndarray                 # (20,) fully open hand
    q_wide: np.ndarray                 # (20,)
    q_tips: np.ndarray                 # (20,)
    w_max: float
    finger_mask: np.ndarray            # (5,) bool
    roles: tuple                       # 5 x Role
    fingertip_grasp: bool
    palm_involved: bool
    center: np.ndarray                 # (3,) hand frame
    opposition_axis: np.ndarray        # (3,) unit, hand frame, from the thumb pad towards the finger pads
    approach_axis: np.ndarray          # (3,) unit, hand frame
    aperture_table: np.ndarray         # (K, 2): s, aperture [m]; s increasing, aperture decreasing

    def posture(self, s: float) -> np.ndarray:
        return self.q_wide + float(s) * (self.q_tips - self.q_wide)

    def s_for_aperture(self, w: float) -> float:
        """Smallest s at which the pads are w apart (clipped to the table; may be < 0 or > 1 by
        linear extrapolation of at most 0.15)."""
        s, a = self.aperture_table[:, 0], self.aperture_table[:, 1]
        if w >= a[0]:
            slope = (a[1] - a[0]) / (s[1] - s[0])
            return float(max(s[0] + (w - a[0]) / slope, s[0] - 0.15))
        if w <= a[-1]:
            slope = (a[-1] - a[-2]) / (s[-1] - s[-2])
            return float(min(s[-1] + (w - a[-1]) / slope, s[-1] + 0.15))
        return float(np.interp(w, a[::-1], s[::-1]))
