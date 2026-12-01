"""Per-finger force regulator, 500 Hz (docs/design.md B.2-B.10, pseudo-code C.3).

One call of tick() = one regulator period: feedback and the latest PhaseState / CommanderCmd in,
HandCommand, five FingerState summaries and the events of this period out. Pure logic: it talks to no
device; the runtime applies `effort_limit` / `gains` to the HAL when they are set.

Where this code departs from the pseudo-code (findings of the implementation, see docs 02 section E):
  F-1  gravity is sent as tau_ff from the hand model, so that "applied closing torque" K*(q_d - q)
       contains no gravity share (at the vendor stiffness gravity alone is 20-40 % of a GENTLE target).
  F-2  the class cap is defined along the closing direction u: offset cap of joint j =
       cap_ratio * |u_j| * (target offset along u), so that a hold at scale <= cap_ratio never hits it;
       every joint keeps at least the torque `tau_floor` (a side joint would otherwise get a cap of
       zero and could not follow its command at all).
  F-3  the hold state is re-latched from the last sent target at the tick the mode changes
       (exactly bumpless, not one tick late).
  F-4  the force loop skips the tick on which scale * gamma_ff changed: the command-side torque it
       reads still belongs to the old factor, and integrating on it would make the feed-forward
       not return exactly.
  F-5  while a finger is LOST the blocked threshold falls back to twice the friction. With the
       threshold at half the target and the offset frozen, LOST could never clear.
  F-7  while a finger holds, contact presence is "applied closing torque above the threshold", without
       the speed condition of the stall test: the stall test drops out for 0.1 s on every velocity
       spike (wrist acceleration at the start of the carry) and produced false LOST events.
       LOST_CLEARED still needs the full stall test.
  F-8  "at limit" and the anti-windup look only at clipped CLOSING joints. A side joint held at its
       small cap (the object pushing the finger sideways) must not freeze the force loop.
  F-9  the force loop has a gain: rate = dD_max * sat(loop_gain * e / target). Without it the error
       decays with the time constant (target offset) / dD_max, 1.7 s at the vendor stiffness, and the
       1.5 s of P5a end before any finger reports at_setpoint.
  F-6  the closing direction u may come from the plan as J_pad^T n (the joint-space image of the
       direction in which the pad presses on the object) instead of (q_ref - q_open). Then u . dq is
       the pad's speed towards the object and u . K (q_d - q) the generalised force along it. With
       the posture direction a finger whose joints counter-rotate (the thumb) keeps "moving along u"
       while its pad is stopped by the object, and its contact is never detected.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from ..params import RegulatorParams
from ..types import (ArmFeedback, AuthorityPolicy, CommanderCmd, ContactKind, Event, EventKind, FingerMode,
                     FingerState, ForceClass, FsmState, GainProfile, GraspPlan, HandCommand, HandFeedback,
                     JOINTS_PER_FINGER, N_FINGERS, N_JOINTS, PhaseState, Role, SceneState, fsl)

GRAVITY = np.array([0.0, 0.0, -9.81])
U_FLEX = np.array([0.62, 0.0, 0.62, 0.48]) / np.linalg.norm([0.62, 0.0, 0.62, 0.48])


@dataclass
class HandInfo:
    """What calibration provides about the hand (C1, C2, C5). In simulation: the model's own values."""
    kp: np.ndarray          # (20,) operating joint stiffness [N m/rad]
    kd: np.ndarray          # (20,) joint damping gain [N m s/rad]
    tau_cap: np.ndarray     # (20,) joint torque caps [N m]
    friction: np.ndarray    # (20,) joint friction torque [N m]
    q_min: np.ndarray       # (20,)
    q_max: np.ndarray       # (20,)


@dataclass
class RegulatorOutput:
    cmd: HandCommand
    fingers: list
    events: list
    effort_limit: Optional[np.ndarray] = None    # set when the firmware effort limit has to change
    gains: Optional[tuple] = None                # (kp, kd) when the stiffness profile changes


class _Held:
    """`cond` held without interruption for T seconds."""
    __slots__ = ("since",)

    def __init__(self):
        self.since = None

    def update(self, cond: bool, now: float, T: float) -> bool:
        if not cond:
            self.since = None
            return False
        if self.since is None:
            self.since = now
        return now - self.since >= T - 1e-9

    def reset(self):
        self.since = None


@dataclass
class _Finger:
    state: FsmState = FsmState.MONITOR
    kind: ContactKind = ContactKind.NONE
    cls: Optional[ForceClass] = None
    lost: bool = False
    settled: bool = False
    at_setpoint: bool = False
    at_limit: bool = False
    was_holding: bool = False
    loop_on: bool = False
    cap_active: bool = False
    held: bool = False
    D: float = 0.0
    Dn: float = 0.0
    D_ff: float = 0.0
    D_r: float = 0.0
    t_o: float = 0.0
    t_r: float = 0.0
    t_hold: float = 0.0
    s_o: float = 0.0
    s_bar: Optional[float] = None
    y: float = 0.0
    target: float = 0.0
    tau_app: float = 0.0
    blocked: bool = False
    q_c: np.ndarray = field(default_factory=lambda: np.zeros(JOINTS_PER_FINGER))
    q_held: np.ndarray = field(default_factory=lambda: np.zeros(JOINTS_PER_FINGER))
    dir_ref: Optional[np.ndarray] = None
    h_block: _Held = field(default_factory=_Held)
    h_set: _Held = field(default_factory=_Held)
    h_lim: _Held = field(default_factory=_Held)
    h_lost: _Held = field(default_factory=_Held)
    h_stop: _Held = field(default_factory=_Held)
    h_shift: _Held = field(default_factory=_Held)


class Regulator:
    def __init__(self, params: RegulatorParams, info: HandInfo, model):
        self.p = params
        self.info = info
        self.model = model
        self.f = [_Finger() for _ in range(N_FINGERS)]
        self.plan: Optional[GraspPlan] = None
        self.scene: Optional[SceneState] = None
        self.profile: Optional[GainProfile] = None
        self.K = info.kp.copy()
        self.Kd = info.kd.copy()
        self.q_d_prev: Optional[np.ndarray] = None
        self.effort_limit = np.zeros(N_JOINTS)
        self.tick_no = 0
        self._speed_hist = [deque() for _ in range(N_FINGERS)]
        self.tactile_sigma0 = 0.01
        self.g_prev = 1.0
        self.set_plan(None, None)

    # ------------------------------------------------------------------ plan-dependent quantities (B.2)

    def set_scene(self, scene: Optional[SceneState]) -> None:
        self.scene = scene

    def set_plan(self, plan: Optional[GraspPlan], scene: Optional[SceneState] = None) -> None:
        self.plan = plan
        if scene is not None:
            self.scene = scene
        p = self.p
        self.u = np.tile(U_FLEX, (N_FINGERS, 1))
        self.q_ref = np.zeros(N_JOINTS)
        if plan is not None:
            self.q_ref = plan.q_ref.copy()
            for i in range(N_FINGERS):
                if plan.u_close is not None:           # F-6: the planner knows the pressing direction
                    d = np.asarray(plan.u_close[i], float)
                else:                                  # B.2: towards the taxonomy reference posture
                    d = plan.q_ref[fsl(i)] - plan.q_open[fsl(i)]
                n = float(np.linalg.norm(d))
                if n >= p.u_min_norm:
                    self.u[i] = d / n
        self.closing = np.abs(self.u) >= p.u_side_thresh            # (5, 4) closing joints, the rest are side joints
        self.sigma = np.where(self.closing, np.sign(self.u), 1.0)
        self.lever = np.array([self.model.lever(self.q_ref, i, self.u[i]) for i in range(N_FINGERS)])
        self._recompute()

    def _class_force(self, i: int, cls: ForceClass) -> float:
        plan = self.plan
        if plan is not None and plan.force_class == cls and plan.force_target[i] > 0:
            return float(plan.force_target[i])
        return float(self.p.force_target[cls])

    def _recompute(self) -> None:
        """Everything that depends on the stiffness in force."""
        p, K = self.p, self.K
        self.K_u = np.array([float(self.u[i] ** 2 @ K[fsl(i)]) for i in range(N_FINGERS)])
        self.c_u = np.array([float(np.abs(self.u[i]) @ self.info.friction[fsl(i)]) for i in range(N_FINGERS)])
        joint_max = self.info.tau_cap / K                              # offset at the joint torque cap
        floor = p.tau_floor / K                                        # offset at the smallest cap
        self.delta_class = {}
        for cls in ForceClass:
            d = np.zeros(N_JOINTS)
            for i in range(N_FINGERS):
                if p.cap_ratio[cls] > 0:
                    d_star = self._class_force(i, cls) * self.lever[i] / self.K_u[i]
                    d[fsl(i)] = p.cap_ratio[cls] * np.abs(self.u[i]) * d_star
                else:
                    d[fsl(i)] = p.joint_cap_fraction * joint_max[fsl(i)]
            self.delta_class[cls] = np.minimum(np.maximum(d, floor), joint_max)
        self.delta_anchor = np.minimum(np.maximum(p.joint_cap_fraction * joint_max, floor), joint_max)
        self.delta_low = np.minimum(np.full(N_JOINTS, p.low_delta_max), joint_max)

    def tau_ref(self, i: int, cls: Optional[ForceClass]) -> float:
        return self._class_force(i, cls or ForceClass.FIRM) * self.lever[i]

    def d_cap(self, i: int, cls: Optional[ForceClass], g: float, role: Role) -> float:
        if role == Role.ANCHOR:
            cj = self.closing[i]
            return float(np.min(self.delta_anchor[fsl(i)][cj] / np.abs(self.u[i][cj])))
        cls = cls or ForceClass.FIRM
        return self.p.d_cap_gain * g * self.tau_ref(i, cls) / self.K_u[i] + self.p.d_def[cls]

    # ------------------------------------------------------------------ helpers

    def _force_cap(self, i: int, q_cmd: np.ndarray, q: np.ndarray, delta: np.ndarray):
        """B.3: closing joints are capped on the closing side only, side joints on both sides."""
        off = q_cmd - q
        sig, cl = self.sigma[i], self.closing[i]
        capped = np.where(cl, sig * np.minimum(sig * off, delta), np.clip(off, -delta, delta))
        # only a clipped closing joint means "cannot push harder"; a clipped side joint does not
        return q + capped, bool(np.any((np.abs(capped - off) > 1e-12) & cl))

    def _at_joint_limit(self, i: int, q: np.ndarray) -> bool:
        sl, m = fsl(i), self.p.joint_limit_margin
        hi = q >= self.info.q_max[sl] - m
        lo = q <= self.info.q_min[sl] + m
        at = np.where(self.sigma[i] > 0, hi, lo)
        return bool(np.all(at[self.closing[i]]))

    def _classify(self, i: int, q: np.ndarray, arm: Optional[ArmFeedback]) -> ContactKind:
        p, sl = self.p, fsl(i)
        if float(self.u[i] @ (q[sl] - self.q_ref[sl])) > p.over_close:
            return ContactKind.SELF                                   # closed on nothing
        sc = self.scene
        if sc is not None and sc.hull_eq is not None and arm is not None:
            pts = arm.p + self.model.link_points(q, i) @ arm.R.T
            dist = np.max(pts @ sc.hull_eq[:, :3].T + sc.hull_eq[:, 3], axis=1)
            if float(np.min(dist)) <= p.hull_inflate:
                return ContactKind.OBJECT
        if self.model.self_distance(q, i) < p.self_dist:
            return ContactKind.SELF
        return ContactKind.UNKNOWN

    def _closing_speed(self, i: int, now: float, q_h: np.ndarray) -> float:
        h = self._speed_hist[i]
        h.append((now, float(self.u[i] @ q_h)))
        while h and now - h[0][0] > self.p.speed_window:
            h.popleft()
        if len(h) < 2 or h[-1][0] - h[0][0] < 1e-6:
            return 0.0
        return (h[-1][1] - h[0][1]) / (h[-1][0] - h[0][0])

    def _latch_hold(self, f: _Finger, i: int, q: np.ndarray, g: float, cap: float) -> None:
        """B.6: take over exactly what is being sent now."""
        sl = fsl(i)
        f.D = float(np.clip(self.u[i] @ (self.q_d_prev[sl] - q), 0.0, cap))
        f.q_c = self.q_d_prev[sl] - f.D * self.u[i]
        f.Dn = f.D / g

    # ------------------------------------------------------------------ one period (C.3)

    def tick(self, now: float, fb: HandFeedback, ps: PhaseState, cmd: CommanderCmd,
             arm: Optional[ArmFeedback] = None) -> RegulatorOutput:
        p, dt = self.p, self.p.dt
        q_all, dq_all = fb.q, fb.dq
        events: list = []
        out_gains = None
        self.tick_no += 1
        if self.q_d_prev is None:
            self.q_d_prev = q_all.copy()
        # stiffness profile (B.10) and plan-dependent directions: never changed while a finger is holding
        # or releasing (a new closing direction under a held offset would make the target jump)
        busy = any(f.state in (FsmState.REGULATE, FsmState.RETURN) for f in self.f)
        if ps.plan is not self.plan and not busy:
            self.set_plan(ps.plan, self.scene)
        if ps.gain_profile != self.profile and not busy:
            self.profile = ps.gain_profile
            scale = 1.0 if self.profile == GainProfile.OPERATE else p.low_gain_scale
            self.K = self.info.kp * scale
            self.Kd = self.info.kd * np.sqrt(scale)
            self._recompute()
            out_gains = (self.K.copy(), self.Kd.copy())
        operate = self.profile == GainProfile.OPERATE

        g = max(ps.scale * ps.gamma_ff, 1e-6)
        g_changed = abs(g - self.g_prev) > 1e-9      # F-4: the applied torque still belongs to the old factor
        self.g_prev = g
        R = arm.R if arm is not None else np.eye(3)
        tau_ff = (p.gravity_scale * self.model.gravity_torque(q_all, R.T @ GRAVITY) if p.gravity_ff
                  else np.zeros(N_JOINTS))
        tactile = fb.tactile if (p.use_tactile and fb.tactile is not None) else None
        fingertip = bool(self.plan.fingertip_grasp) if self.plan is not None else False
        graded = tactile is not None and fingertip

        # authority policy (B.12): WHOLE_HAND freezes the fingers that are not in contact yet
        any_reg = any(f.state == FsmState.REGULATE for f in self.f)
        for i, f in enumerate(self.f):
            hold_it = (ps.authority_policy == AuthorityPolicy.WHOLE_HAND and any_reg
                       and f.state in (FsmState.MONITOR, FsmState.DETECT))
            if hold_it and not f.held:
                f.q_held = self.q_d_prev[fsl(i)].copy()
            f.held = hold_it

        q_d = np.empty(N_JOINTS)
        dq_d = np.zeros(N_JOINTS)
        applied_force = np.zeros(N_FINGERS)       # of FORCE fingers that hold and are not lost [N]
        anchor_jobs = []
        cap_delta = [None] * N_FINGERS
        q_cmd_all = [None] * N_FINGERS

        for i, f in enumerate(self.f):
            sl = fsl(i)
            q, dq, u = q_all[sl], dq_all[sl], self.u[i]
            role, mode = ps.role[i], ps.mode[i]
            q_goal = f.q_held if f.held else cmd.q_h[sl]
            speed_h = self._closing_speed(i, now, cmd.q_h[sl])
            f.tau_app = float(u @ (self.K[sl] * (self.q_d_prev[sl] - q)))
            v_u = float(u @ dq)
            cls_now = f.cls or ps.force_class or ForceClass.FIRM
            if role == Role.ANCHOR:
                target_torque = f.D_ff * self.K_u[i]
            else:
                target_torque = g * self.tau_ref(i, cls_now)
            tau_on = max(2.0 * self.c_u[i], p.tau_on_floor)
            if f.settled and not f.lost:
                tau_on = max(tau_on, 0.5 * target_torque)
            raw = f.tau_app > tau_on and v_u < p.v_eps and not self._at_joint_limit(i, q)
            f.blocked = f.h_block.update(raw, now, p.t_rise)
            s = float(tactile[i]) if graded else 0.0
            delta_s = max(p.kappa_sigma * self.tactile_sigma0, p.delta_min)

            if f.state == FsmState.MONITOR:
                step = p.finger_rate_limit * dt
                q_cmd = self.q_d_prev[sl] + np.clip(q_goal - self.q_d_prev[sl], -step, step)
                if graded:
                    if f.s_bar is None:
                        f.s_bar = s
                    if not f.blocked:
                        f.s_bar += (dt / p.baseline_tau) * (s - f.s_bar)
                    onset = s - f.s_bar > delta_s
                else:
                    onset = f.blocked
                if onset:
                    f.t_o, f.s_o = now, s
                    events.append(Event(EventKind.CONTACT_ONSET, now, i))
                    f.state = FsmState.DETECT

            elif f.state == FsmState.DETECT:
                step = p.finger_rate_limit * dt
                q_cmd = self.q_d_prev[sl] + np.clip(q_goal - self.q_d_prev[sl], -step, step)
                if graded:
                    noise = s - f.s_bar < delta_s / 2.0
                    confirmed = s - f.s_o > 2.0 * delta_s and now - f.t_o >= p.t_min_tactile
                    late_ok = now - f.t_o >= p.t_w and s - f.s_bar > delta_s
                else:
                    noise = not f.blocked
                    confirmed = f.blocked and now - f.t_o >= p.t_min_blocked
                    late_ok = False
                if noise:
                    f.state = FsmState.MONITOR
                elif confirmed or late_ok:
                    f.cls = ps.force_class or (ForceClass.GENTLE if speed_h < p.speed_boundary
                                               else ForceClass.FIRM)
                    self._latch_hold(f, i, q, g, self.d_cap(i, f.cls, g, role))
                    f.kind = self._classify(i, q_all, arm)
                    f.lost = f.settled = f.at_setpoint = f.at_limit = False
                    f.was_holding = False
                    f.D_ff = 0.0
                    f.dir_ref = None
                    for h in (f.h_set, f.h_lim, f.h_lost, f.h_shift):
                        h.reset()
                    events.append(Event(EventKind.CONTACT_CONFIRMED, now, i, {"kind": f.kind.value}))
                    f.state = FsmState.REGULATE
                elif now - f.t_o >= p.t_w:
                    if graded:
                        f.s_bar = s                    # a lasting model error is not a contact
                    f.state = FsmState.MONITOR

            elif f.state == FsmState.REGULATE:
                if self.tick_no % 25 == 0 and self.model.self_distance(q_all, i) < -1e-3:
                    f.kind = ContactKind.SELF          # the only downgrade while holding
                # F-7: while holding, "present" is "the closing torque is still loaded". The stall test with
                # its speed condition (f.blocked) drops out on every small disturbance of a carried object.
                present = f.tau_app > tau_on or (graded and s > p.f_off)
                holding = mode == FingerMode.HOLD_FORCE and role != Role.PASSIVE
                cap_d = self.d_cap(i, f.cls, g, role)
                if holding and not f.was_holding:
                    self._latch_hold(f, i, q, g, cap_d)             # F-3
                    f.t_hold = now
                    f.loop_on = False
                    f.settled = False
                    f.h_set.reset()
                    f.h_lim.reset()
                f.was_holding = holding
                if not holding:                        # LIMIT, or a PASSIVE finger: the commander drives
                    q_cmd = q_goal.copy()
                    self._latch_hold(f, i, q, g, cap_d)
                    f.settled = f.at_setpoint = f.at_limit = False
                    f.y, f.target = f.tau_app, 0.0
                elif role == Role.FORCE:
                    use_tac = graded and s > p.f_off
                    y_ref = self._class_force(i, f.cls) if use_tac else self.tau_ref(i, f.cls)
                    y = s if use_tac else f.tau_app
                    target = max(g * y_ref, 1e-9)
                    e = target - y
                    e_db = p.e_db_frac * target
                    frozen = (f.settled and f.lost) or ((f.cap_active or f.D >= cap_d - 1e-9) and e > 0)
                    # dead band with hysteresis: once moving, go on until the error is well inside
                    if abs(e) > e_db:
                        f.loop_on = True
                    elif abs(e) <= 0.5 * e_db:
                        f.loop_on = False
                    if f.loop_on and not frozen and not g_changed:
                        f.Dn = max(0.0, f.Dn + (p.dD_max / g) * float(np.clip(p.loop_gain * e / target, -1.0, 1.0)) * dt)
                    f.D = min(f.Dn * g, cap_d)
                    q_cmd = f.q_c + f.D * u
                    f.at_setpoint = f.h_set.update(abs(e) <= e_db and abs(v_u) < p.v_eps, now, p.t_settle)
                    f.at_limit = f.h_lim.update((f.cap_active and e > 0) or f.D >= cap_d - 1e-9, now, p.t_settle)
                    if f.at_setpoint:
                        f.settled = True
                    f.y, f.target = y, target
                    if not f.lost:
                        applied_force[i] = min(target, max(y, 0.0)) / (1.0 if use_tac else self.lever[i])
                    q_cmd_all[i] = q_cmd
                else:                                  # ANCHOR: finished after the loop (needs the sum)
                    anchor_jobs.append((i, cap_d))
                    q_cmd = None
                # A finger that never reaches its set-point (at its limit, or the object keeps yielding) must
                # still be able to report a loss: the gate also opens with at_limit or some time after hand-over.
                gate = f.settled or not holding or f.at_limit or now - f.t_hold > p.lost_gate_time
                if not f.lost and f.h_lost.update(not present, now, p.t_lost) and gate:
                    f.lost = True
                    events.append(Event(EventKind.LOST, now, i))
                elif f.lost and (f.blocked or (graded and s > p.f_off)):   # stalled against something again
                    f.lost = False
                    f.settled = False                  # F-5: it has to reach the set-point again
                    f.h_lost.reset()
                    if (float(u @ (q - self.q_ref[sl])) > p.over_close
                            or self.model.self_distance(q_all, i) < p.self_dist):
                        f.kind = ContactKind.SELF      # it came to rest on the hand itself
                    events.append(Event(EventKind.LOST_CLEARED, now, i))
                if self._contact_moved(f, i, q, graded, s, now):
                    events.append(Event(EventKind.CONTACT_SHIFT, now, i))
                if ps.release[i]:
                    f.t_r, f.D_r = now, f.D
                    f.h_stop.reset()
                    f.state = FsmState.RETURN
                    if q_cmd is None:                  # an anchor released on this tick keeps its offset
                        q_cmd = f.q_c + f.D * u
                        anchor_jobs.pop()

            else:                                      # RETURN (B.9)
                if now - f.t_r < p.t_unload:
                    f.D = f.D_r * (1.0 - (now - f.t_r) / p.t_unload)
                    q_cmd = f.q_c + f.D * u
                else:
                    f.D = 0.0
                    step = p.v_open * dt
                    q_cmd = self.q_d_prev[sl] + np.clip(q_goal - self.q_d_prev[sl], -step, step)
                    opened = float(np.linalg.norm(q_goal - q)) < p.open_eps
                    stopped = f.h_stop.update(-v_u < p.v_eps and f.tau_app <= 0.0, now, p.t_open_stopped)
                    if not f.blocked and (opened or stopped):
                        events.append(Event(EventKind.RELEASED, now, i))
                        f.state = FsmState.MONITOR
                        f.kind, f.cls = ContactKind.NONE, None
                        f.lost = f.settled = f.at_setpoint = f.at_limit = f.was_holding = f.loop_on = False
                        f.D = f.Dn = f.D_ff = 0.0
                        f.s_bar = None
                        f.h_block.reset()

            if q_cmd is not None:
                q_cmd_all[i] = q_cmd

            # which cap is in force for this finger (B.3, B.6)
            if not operate:
                cap_delta[i] = self.delta_low[sl]
            elif role == Role.ANCHOR and f.state == FsmState.REGULATE and mode == FingerMode.HOLD_FORCE:
                cap_delta[i] = self.delta_anchor[sl]                # only while it holds as the anchor
            elif f.state in (FsmState.REGULATE, FsmState.RETURN):
                cap_delta[i] = self.delta_class[f.cls or ForceClass.FIRM][sl]
            else:
                cap_delta[i] = self.delta_class[ps.force_class or ForceClass.FIRM][sl]

        # ANCHOR fingers: pre-load for the force the others really apply (B.6)
        f_sum = float(np.sum(applied_force))
        for i, cap_d in anchor_jobs:
            f, sl, u = self.f[i], fsl(i), self.u[i]
            v_u = float(u @ dq_all[sl])
            f.D_ff = f_sum * self.lever[i] / self.K_u[i]
            goal = min(f.D_ff, cap_d)
            f.D += float(np.clip(goal - f.D, -p.dD_max * dt, p.dD_max * dt))
            f.Dn = f.D / g
            q_cmd_all[i] = f.q_c + f.D * u
            f.at_setpoint = f.h_set.update(abs(v_u) < p.v_eps and abs(goal - f.D) < 1e-6, now, p.t_settle)
            f.at_limit = f.h_lim.update(f.cap_active or f.D_ff > cap_d, now, p.t_settle)
            if f.at_setpoint:
                f.settled = True
            f.y, f.target = f.tau_app, f.D_ff * self.K_u[i]

        # force cap: always on, never limits opening (B.3)
        for i, f in enumerate(self.f):
            sl = fsl(i)
            q_d[sl], f.cap_active = self._force_cap(i, q_cmd_all[i], q_all[sl], cap_delta[i])
        q_d = np.clip(q_d, self.info.q_min, self.info.q_max)

        # firmware effort limit follows the cap (+ margin); while holding it may only rise (B.10)
        limit = np.minimum(p.effort_margin * self.K * np.concatenate(cap_delta), self.info.tau_cap)
        if busy or any(f.state in (FsmState.REGULATE, FsmState.RETURN) for f in self.f):
            limit = np.maximum(limit, self.effort_limit)
        out_limit = None
        if np.any(np.abs(limit - self.effort_limit) > 1e-9):
            self.effort_limit = limit
            out_limit = limit.copy()

        self.q_d_prev = q_d.copy()
        states = [FingerState(state=f.state, mode=ps.mode[i], role=ps.role[i], kind=f.kind, lost=f.lost,
                              at_setpoint=f.at_setpoint, at_limit=f.at_limit, D=f.D, y=f.y, target=f.target,
                              tau_app=f.tau_app, blocked=f.blocked, force_class=f.cls)
                  for i, f in enumerate(self.f)]
        return RegulatorOutput(cmd=HandCommand(q_d=q_d, dq_d=dq_d, tau_ff=tau_ff), fingers=states, events=events,
                               effort_limit=out_limit, gains=out_gains)

    def _contact_moved(self, f: _Finger, i: int, q: np.ndarray, graded: bool, s: float, now: float) -> bool:
        """B.5: the fingertip no longer feels it while the finger is still blocked, or the joint-torque
        pattern turned by more than shift_angle since the hold settled. Reported once per occurrence."""
        p = self.p
        if not f.settled or not f.blocked:
            f.h_shift.reset()
            return False
        sl = fsl(i)
        tv = (self.K[sl] * (self.q_d_prev[sl] - q))[self.closing[i]]
        n = float(np.linalg.norm(tv))
        if n < 1e-6:
            return False
        tv = tv / n
        if f.dir_ref is None:
            f.dir_ref = tv
            return False
        turned = float(np.degrees(np.arccos(np.clip(tv @ f.dir_ref, -1.0, 1.0)))) > p.shift_angle_deg
        off_tip = graded and s < p.f_off
        if f.h_shift.update(turned or off_tip, now, p.t_settle):
            f.dir_ref = tv
            f.h_shift.reset()
            return True
        return False
