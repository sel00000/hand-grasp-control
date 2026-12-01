"""Parameters. Defaults are the initial values of docs/design.md B.13 (design values, not yet
calibrated on hardware). configs/*.yaml overrides them: see load_params()."""
from __future__ import annotations

import os
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import yaml

from .types import ForceClass

CODE_ROOT = Path(__file__).resolve().parents[1]
# the manufacturer's MJCF model of the left Wuji Hand 2.2 (not part of this code); WUJI_HAND_XML overrides the path
DEFAULT_HAND_XML = Path(os.environ.get("WUJI_HAND_XML", str(CODE_ROOT / "assets" / "wuji_hand_2_2" / "left.xml")))


def _by_class(gentle, firm, power):
    return {ForceClass.GENTLE: gentle, ForceClass.FIRM: firm, ForceClass.POWER: power}


@dataclass
class RegulatorParams:
    dt: float = 0.002                       # regulator period (500 Hz)
    finger_rate_limit: float = 5.0          # rad/s, target slew in MONITOR and DETECT (G-code)
    # closing direction (B.2)
    u_min_norm: float = 0.05                # below this |q_ref - q_open| the default flexion direction is used
    u_side_thresh: float = 0.2              # |u_ij| below this = side joint (both directions capped)
    # force cap (B.3, B.4)
    force_target: dict = field(default_factory=lambda: _by_class(0.5, 1.0, 1.0))      # N per finger
    cap_ratio: dict = field(default_factory=lambda: _by_class(2.0, 2.0, 0.0))         # x target; 0 = joint caps
    joint_cap_fraction: float = 0.7         # POWER class and the ANCHOR finger: share of the joint torque cap
    tau_floor: float = 0.03                 # N m, smallest torque cap of any joint (so it can still track)
    effort_margin: float = 1.2              # firmware effort limit = cap torque x this
    d_def: dict = field(default_factory=lambda: _by_class(0.10, 0.25, 0.50))          # rad
    d_cap_gain: float = 1.5                 # D_cap = d_cap_gain * target offset + d_def
    # contact evidence (B.5)
    v_eps: float = 0.05                     # rad/s along u
    tau_on_floor: float = 0.004             # N m, lower bound of the blocked threshold
    t_rise: float = 0.10
    t_min_blocked: float = 0.12
    t_min_tactile: float = 0.04
    t_w: float = 0.35
    joint_limit_margin: float = 0.03        # rad
    kappa_sigma: float = 5.0
    delta_min: float = 0.08                 # N, tactile onset threshold floor
    baseline_tau: float = 1.5               # s, time constant of the tactile baseline
    f_off: float = 0.05                     # N, tactile force below which the fingertip does not touch
    # contact kind
    over_close: float = 0.6                 # rad past the taxonomy reference = closed on nothing
    hull_inflate: float = 0.03              # m
    self_dist: float = 0.005                # m
    # hold (B.6)
    e_db_frac: float = 0.10
    dD_max: float = 0.3                     # rad/s
    loop_gain: float = 3.0                  # the rate saturates until the error is below target / loop_gain
    t_settle: float = 0.2
    t_lost: float = 0.2
    lost_gate_time: float = 1.5             # s after the hand-over from which LOST may fire without at_setpoint
    shift_angle_deg: float = 60.0           # 30 in the design; see the finding on CONTACT_SHIFT (docs 02 E)
    # release (B.9)
    t_unload: float = 0.5
    v_open: float = 0.5                     # rad/s
    open_eps: float = 0.08                  # rad (norm over the finger's joints)
    t_open_stopped: float = 0.3
    # implicit class (teleoperation): closing speed over the last 0.3 s
    speed_boundary: float = 1.0
    speed_window: float = 0.3
    # gains (B.10): LOW profile = scale of the operating stiffness
    low_gain_scale: float = 0.6
    low_delta_max: float = 0.25             # rad, offset cap of every joint before P4 / after P9
    use_tactile: bool = False               # channel 1 (fingertip tactile) if the HAL provides it
    gravity_ff: bool = True                 # tau_ff = model gravity torque (finding F-1)
    gravity_scale: float = 1.0              # error of the gravity model (1 = exact), for robustness runs


@dataclass
class SupervisorParams:
    cmd_stale: float = 0.08
    cmd_dead: float = 0.30
    temp_warn: float = 80.0
    temp_urgent: float = 85.0
    effort_over_time: float = 0.02
    soft_limit_margin: float = 0.0


@dataclass
class SequencerParams:
    tick: float = 0.04
    hand_center_local: tuple = (0.015, -0.060, -0.105)  # hand centre in the mount frame (in front of the palm)
    near_dist: float = 0.06
    near_ticks: int = 5
    grasp_hold: float = 0.2
    # phase time limits (A.2)
    t_p0: float = 40.0
    t_p1: float = 2.0
    p1_tries: int = 3
    t_p2: float = 10.0
    t_p3: float = 12.0
    t_p4: float = 3.6
    t_rung: float = 3.5
    t_p6: float = 3.0
    t_p7: float = 15.0
    t_p8: float = 12.0
    t_p9: float = 6.0
    t_p10: float = 8.0
    # P5 ladder (B.7)
    settle_max: float = 1.5
    test_lift: float = 0.010
    test_lift_speed: float = 0.02
    watch_time: float = 0.3
    w_min_abs: float = 0.3
    w_min_frac: float = 0.3
    ladder_factor: float = 1.5
    safety_factor: float = 1.5              # B.7: force sum >= SF * m * g / (2 mu), m from the test lift
    drop_time: float = 0.2                  # s without the carried weight on the arm = the object is gone
    load_min_weight: float = 0.4            # N: lighter objects cannot be weighed by the arm; vision is asked instead
    vision_period_ticks: int = 5            # how often vision is asked during lift and carry (light objects)
    vision_wait: float = 1.0                # s the test lift waits for vision to answer about such an object
    n_rungs: dict = field(default_factory=lambda: _by_class(2, 2, 3))
    max_scale: dict = field(default_factory=lambda: _by_class(2.0, 2.0, 2.25))
    # P6
    lift_rise: float = 0.10
    lift_grace_ticks: int = 15
    # wrist motions
    v_reach: float = 0.20
    a_reach: float = 2.0
    v_carry: float = 0.25
    a_carry: dict = field(default_factory=lambda: _by_class(1.0, 2.0, 2.0))
    v_place: float = 0.03
    place_overrun: float = 0.005
    support_settle: float = 0.2
    v_retreat: float = 0.15
    place_tol: float = 0.03
    # temperature (B.11)
    hot_temp: float = 80.0
    # recovery / safe (A.4, A.5)
    max_retries: int = 1
    max_replans: int = 2
    t_setdown: float = 20.0
    t_release: float = 6.0
    t_backoff: float = 10.0
    t_hold_max: float = 60.0
    hold_clearance: float = 0.020
    empty_load_tol: float = 0.15            # N: |load - empty-hand load| below this = load says "empty"
    setdown_accel_scale: float = 0.5
    urgent_temp: float = 85.0               # deg C: S3 ends at once at this temperature (= supervisor temp_urgent)
    stop_wait: float = 1.0                  # s: longest wait for a wrist STOP to finish (S0, R0 from a moving phase)


@dataclass
class ScriptParams:
    tick: float = 0.04
    preshape_speed: float = 1.5             # rad/s per joint
    open_speed: float = 1.5
    close_speed: dict = field(default_factory=lambda: _by_class(0.4, 0.8, 1.0))   # rad/s, largest joint
    approach_speed: float = 0.12            # m/s wrist, P4
    approach_accel: float = 1.0
    close_start_dist: float = 0.004         # m: fingers start closing when the wrist is this near the grasp pose
    lift_step: float = 0.004                # m per tick (G-code)
    lift_lead: float = 0.04                 # m
    t_lead: float = 0.14                    # s: 0.1 s of lead (B.8) + the tick it takes to reach the regulator
    stop_accel: float = 2.0
    at_target_pos: float = 0.003            # m (well below the 10 mm test lift)
    at_target_ang: float = 0.087            # rad (5 deg)
    finger_reached: float = 0.06            # rad (max joint error) for PRESHAPE / OPEN "reached"


@dataclass
class ArmParams:
    """Wrist pose servo that stands in for the arm (the hand has no wrist joint)."""
    kp_lin: float = 4000.0                  # N/m
    kd_lin: float = 110.0
    kp_rot: float = 40.0                    # N m/rad
    kd_rot: float = 0.8
    f_max: float = 60.0
    t_max: float = 8.0
    f_ext_lpf: float = 0.03                 # s, low-pass of the external force estimate
    f_ext_noise: float = 0.0                # N, noise of the external-force estimate (std after filtering)
    support_force: float = 0.35             # N of upward push during a guarded move = support contact
    support_time: float = 0.04


@dataclass
class SimParams:
    hand_xml: str = str(DEFAULT_HAND_XML)
    timestep: float = 0.001                 # firmware / physics period (1 kHz)
    joint_frictionloss: float = 0.003       # N m, not in the vendor model (finding: needed for realism)
    joint_damping: float = 0.0005
    kp_scale: float = 1.0                   # scale of the vendor stiffness
    table_height: float = 0.40
    object_friction: tuple = (0.8, 0.01, 0.002)      # sliding, torsional [m], rolling [m]
    pad_friction: tuple = (1.0, 0.02, 0.0005)
    impratio: float = 8.0
    tactile: bool = False                   # simulate the fingertip tactile module
    encoder_noise: float = 0.0              # rad (std)
    calib_k_scale: float = 1.0              # stiffness the regulator believes / true stiffness
    calib_friction_scale: float = 1.0       # joint friction the regulator believes / true friction
    fit_noise: float = 0.0                  # m (std), position error of the perceived object
    fit_size_noise: float = 0.0             # relative (std) error of the perceived object's size
    table_noise: float = 0.0                # m (std), error of the perceived table / support height
    vision_none_prob: float = 0.0           # share of vision questions ("did it rise", "hand empty") left unanswered
    max_release_drop: float = 0.003         # m: evaluation only - released higher than this above where it comes
                                            # to rest = dropped, not put down
    seed: int = 0


@dataclass
class Params:
    regulator: RegulatorParams = field(default_factory=RegulatorParams)
    supervisor: SupervisorParams = field(default_factory=SupervisorParams)
    sequencer: SequencerParams = field(default_factory=SequencerParams)
    script: ScriptParams = field(default_factory=ScriptParams)
    arm: ArmParams = field(default_factory=ArmParams)
    sim: SimParams = field(default_factory=SimParams)


def _apply(obj, data: dict, path: str = "") -> None:
    names = {f.name for f in fields(obj)}
    for key, val in data.items():
        if key not in names:
            raise KeyError(f"unknown parameter {path}{key}")
        cur = getattr(obj, key)
        if is_dataclass(cur):
            _apply(cur, val, f"{path}{key}.")
        elif isinstance(cur, dict) and cur and isinstance(next(iter(cur)), ForceClass):
            for k, v in val.items():
                cur[ForceClass[k]] = v
        elif isinstance(cur, tuple):
            setattr(obj, key, tuple(val))
        else:
            setattr(obj, key, type(cur)(val) if cur is not None and not isinstance(cur, str) else val)


def load_params(path: Optional[str] = None, overrides: Optional[dict] = None) -> Params:
    """Defaults, then the yaml file (if given), then the overrides dict (same nesting)."""
    p = Params()
    if path:
        with open(path, "r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
        _apply(p, data)
    if overrides:
        _apply(p, overrides)
    return p


def class_of(name) -> ForceClass:
    return name if isinstance(name, ForceClass) else ForceClass[str(name).upper()]


__all__ = ["Params", "RegulatorParams", "SupervisorParams", "SequencerParams", "ScriptParams", "ArmParams",
           "SimParams", "load_params", "class_of", "CODE_ROOT", "DEFAULT_HAND_XML", "np"]
