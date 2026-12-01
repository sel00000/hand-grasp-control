"""The 25 Hz phase state machine (docs/design.md A.2-A.5, B.7; pseudo-code c4_block_v3).

Pure logic: no MuJoCo, no I/O. `Sequencer.tick(SeqInputs) -> PhaseState` is called once per 40 ms.
The sequencer never moves anything itself; it issues directives (a wrist motion and a finger motion, each
with a `seq` that is incremented whenever a NEW motion starts) and watches `wrist_done` / `fingers_done`.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from ..interfaces import Perception, Planner
from ..params import SequencerParams
from ..types import (
    Authority, AuthorityPolicy, ContactKind, EventKind, FingerDirective, FingerMode, FingerMotion, ForceClass,
    FsmState, GainProfile, GraspPlan, Phase, PhaseState, Role, SceneState, SeqInputs, Support, THUMB,
    WristDirective, WristMotion, N_FINGERS,
)

EK = EventKind
P = Phase
_EPS = 1e-6
_MOVING = (WristMotion.MOVE, WristMotion.GUARDED, WristMotion.LIFT, WristMotion.GRASP)
_GUARDED_PHASES = (P.P0_READY, P.P1_PERCEIVE, P.P2_PLAN, P.P3_REACH, P.P4_GRASP, P.P5_SECURE, P.P6_LIFT,
                   P.P7_CARRY, P.P8_PLACE, P.P9_RELEASE, P.P10_RETREAT)
_RECOVERABLE = (P.P4_GRASP, P.P5_SECURE, P.P6_LIFT, P.P7_CARRY)
_HOLD, _LIMIT = FingerMode.HOLD_FORCE, FingerMode.LIMIT
G_ACC = 9.81


class Sequencer:
    def __init__(self, params: SequencerParams, planner: Planner, perception: Perception):
        self.par = params
        self.planner = planner
        self.perception = perception
        # ---- public, read-only state
        self.phase: Phase = P.P0_READY
        self.sub: str = ""
        self.safe_reason: Optional[str] = None
        self.operator_call: bool = False
        self.log: list = []
        self.plan: Optional[GraspPlan] = None
        self.scene: Optional[SceneState] = None
        self.retries_used = 0
        self.replans_used = 0
        self.candidate = 0
        self.scale = 1.0
        self.rung = 1
        self.lifted = False
        self.scale_start = 1.0                         # ladder scale the next P5 begins with (see _enter_recover)
        self._low_ticks = 0                            # ticks in a row with the carried weight missing
        self._look_tick = 0                            # vision looks during lift and carry (light objects)
        self._empty_looks = 0
        self._weighable = True                         # the arm felt the object's weight at the test lift
        self._weight_seen = 0.0                        # ... and this is what it measured [N]
        self._rise_votes = []                          # vision's answers to "did it rise" at this test lift
        self._t_final = None                           # when the last look before the put-down began
        self.failures = []                             # reasons of the recoveries so far, oldest first
        self._no_margin = False                        # the measured weight is beyond the class: lower, re-plan
        self._replan_next = False                      # RECOVER came from "no force margin": skip the same-plan retry
        # ---- private
        self._now: Optional[float] = None
        self._inp: Optional[SeqInputs] = None
        self._evk: set = set()
        self._t_phase: Optional[float] = None
        self._t_sub: Optional[float] = None
        self._wseq = 0
        self._fseq = 0
        self._wrist = WristDirective(WristMotion.HOLD)
        self._fing = FingerDirective(FingerMotion.OPEN)
        self._issue_wrist(WristMotion.HOLD)
        self._issue_fingers(FingerMotion.OPEN)
        self._wtarget: Optional[np.ndarray] = None     # goal of the last MOVE / GUARDED (None after LIFT, STOP, GRASP)
        self._mode = (_LIMIT,) * N_FINGERS
        self._gain = GainProfile.LOW
        self._place_support: Optional[Support] = None
        self._z_grasp: Optional[float] = None          # wrist z on the tick P5 was entered
        self._load_empty: Optional[float] = None       # arm load on the tick P4 was entered
        self._p1_fail = 0
        self._near_count = 0
        self._ok_since: Optional[float] = None
        # P5
        self._ok_all = True
        self._shift_seen = False
        self._load_before = 0.0
        # P6 / P7 / P8 / P9
        self._z_p6 = 0.0
        self._p6_ticks = 0
        self._step = ""
        self._t_settle = 0.0
        self._p9_pos: Optional[np.ndarray] = None
        # RECOVER / SAFE
        self._started = False
        self._stop_seq: Optional[int] = None
        self._stop_deadline = 0.0
        self._sd_support: Optional[Support] = None

    # ================================================================== public

    def operator_ack(self) -> None:
        """From SAFE S4 or ESTOP back to P0_READY; clears the counters."""
        if not (self.phase == P.ESTOP or (self.phase == P.SAFE and self.sub == "S4")):
            return
        self.retries_used = self.replans_used = self.candidate = 0
        self.failures = []
        if hasattr(self.planner, "new_task"):
            self.planner.new_task()
        self.scale_start = 1.0
        self._replan_next = self._no_margin = False
        self.safe_reason = None
        self.operator_call = False
        self.plan = None
        self.scene = None
        self._z_grasp = None
        self._load_empty = None
        self._place_support = None
        self._reset_attempt()
        self._go(P.P0_READY)
        self._t_phase = self._t_sub = None           # timers start with the next tick
        self._issue_wrist(WristMotion.HOLD)
        self._issue_fingers(FingerMotion.OPEN)
        self._gain = GainProfile.LOW

    def tick(self, inp: SeqInputs) -> PhaseState:
        self._inp = inp
        self._now = inp.now
        if self._t_phase is None:
            self._t_phase = inp.now
        if self._t_sub is None:
            self._t_sub = inp.now
        self._evk = {e.kind for e in inp.events}
        if self.phase != P.ESTOP and (self._evk & {EK.FAULT, EK.ESTOP, EK.ARM_FAULT} or inp.arm.fault):
            self._enter_estop()
        elif self.phase in _GUARDED_PHASES:
            if not self._guards():
                self._dispatch()
        elif self.phase in (P.RECOVER, P.SAFE):
            self._step_rs()
        return self._build()

    # ================================================================== small helpers

    def _label(self) -> str:
        return self.phase.value + (f"/{self.sub}" if self.sub else "")

    def _go(self, phase: Phase, sub: str = "", why: str = "") -> None:
        old = self._label()
        if phase != self.phase:
            self._t_phase = self._now
        self.phase, self.sub = phase, sub
        self._t_sub = self._now
        self._step = ""
        self.log.append((self._now if self._now is not None else 0.0,
                         f"{old} -> {self._label()}" + (f" ({why})" if why else "")))

    def _issue_wrist(self, motion, p=None, v=None, a=None) -> None:
        self._wseq += 1
        R = None
        if p is not None:
            p = np.array(p, float)
            R = np.array(self.plan.R_grasp, float)       # the wrist never rotates after P3
        kw = {}
        if v is not None:
            kw["v_max"] = v
        if a is not None:
            kw["a_max"] = a
        self._wrist = WristDirective(motion, self._wseq, p_goal=p, R_goal=R, **kw)
        if motion in (WristMotion.MOVE, WristMotion.GUARDED):
            self._wtarget = p
        elif motion in (WristMotion.LIFT, WristMotion.GRASP, WristMotion.STOP):
            self._wtarget = None

    def _issue_fingers(self, motion) -> None:
        self._fseq += 1
        self._fing = FingerDirective(motion, self._fseq)

    def _ensure_wrist(self, motion) -> None:
        if self._wrist.motion != motion:
            self._issue_wrist(motion)

    def _ensure_fingers(self, motion) -> None:
        if self._fing.motion != motion:
            self._issue_fingers(motion)

    def _wrist_done(self) -> bool:
        return self._inp.wrist_done == self._wrist.seq

    def _cls(self) -> ForceClass:
        c = self.plan.force_class if self.plan is not None else None
        return c if c is not None else ForceClass.FIRM

    def _roles(self) -> tuple:
        return tuple(self.plan.roles) if self.plan is not None else (Role.PASSIVE,) * N_FINGERS

    def _fs(self):
        return self._inp.fingers

    def _in_regulate(self, i: int) -> bool:
        return self._fs()[i].state == FsmState.REGULATE

    def _any_regulate(self) -> bool:
        return any(f.state == FsmState.REGULATE for f in self._fs())

    def _all_monitor(self) -> bool:
        return all(f.state == FsmState.MONITOR for f in self._fs())

    def _confirmed(self, i: int) -> bool:
        f = self._fs()[i]
        return (f.state == FsmState.REGULATE and not f.lost and f.kind == ContactKind.OBJECT
                and self._roles()[i] != Role.PASSIVE)

    def _grasp_ok(self) -> bool:
        if self.plan is None:
            return False
        conf = [self._confirmed(i) for i in range(N_FINGERS)]
        if self.plan.require_thumb:
            if not conf[THUMB]:
                return False
            others = sum(conf[1:])
        else:
            others = sum(conf)
        return others >= self.plan.min_confirmed_others

    def _w_min(self) -> float:
        return max(self.par.w_min_abs, self.par.w_min_frac * self.plan.m_hat * G_ACC)

    def _seen_empty(self) -> bool:
        """For objects the arm cannot weigh (a grape of 7 g weighs 0.07 N; decided at the test lift from what the
        arm measured, not from the announced weight): vision says the hand is empty on two looks in a row (D-9)."""
        if self._weighable:
            return False
        self._look_tick += 1
        if self._look_tick % self.par.vision_period_ticks:
            return False
        answer = self.perception.hand_empty()
        if answer is True:
            self._empty_looks += 1
        elif answer is False:                          # (no answer is not "it is there": the count stays)
            self._empty_looks = 0
        return self._empty_looks >= 2

    def _rise_verdict(self):
        """Vision's answer to "did the object rise with the hand" at the test lift: the majority of three looks
        (a single look carries the camera's noise), asked on successive ticks for at most vision_wait.
        True / False, None = no answer in that time, "wait" = keep holding and ask again."""
        answer = self.perception.object_lifted(0.5 * self.par.test_lift)
        if answer is not None:
            self._rise_votes.append(bool(answer))
        if len(self._rise_votes) >= 3:
            return sum(self._rise_votes) >= 2
        if self._now - self._t_sub < self.par.watch_time + self.par.vision_wait - _EPS:
            return "wait"
        if self._rise_votes:                           # fewer than three answers: what there is, a tie counts as no
            return 2 * sum(self._rise_votes) > len(self._rise_votes)
        return None

    def _final_look(self) -> None:
        """End of the carry of an object only vision watches: the put-down starts after a look that sees it near
        the hand. (It can fall between two looks of the carry; the hand would then "place" what lies under it.)"""
        if self._t_final is None:
            self._t_final = self._now
        answer = self.perception.hand_empty()
        if answer is False:
            self._enter_p8()
        elif answer is True:
            self._empty_looks += 1
            if self._empty_looks >= 2:
                self._enter_recover("seen empty")
        elif self._now - self._t_final >= self.par.vision_wait - _EPS:
            self._enter_p8()                           # cannot tell: put down what the hand holds

    def _load_lost(self) -> bool:
        """The weight the test lift put on the arm is gone for drop_time. After a slip the pads close on each
        other and stay loaded, so no finger reports LOST; the arm's load estimate is the evidence (A.4, D-9)."""
        if self._load_empty is None or self.plan is None or not self._weighable:
            return False
        # against the weight MEASURED at the test lift where that is less than the announced one
        ref = min(self._w_min(), self._weight_seen) if self._weight_seen > 0.0 else self._w_min()
        low = self._inp.arm.load - self._load_empty < 0.5 * ref
        self._low_ticks = self._low_ticks + 1 if low else 0
        return self._low_ticks * self.par.tick >= self.par.drop_time - _EPS

    def _hot(self) -> bool:
        return self._inp.temp_max >= self.par.hot_temp

    def _maybe_holding(self) -> bool:
        return self.lifted or self._any_regulate()

    def _empty_confirmed(self) -> bool:
        if self._load_empty is None:
            return False
        if abs(self._inp.arm.load - self._load_empty) >= self.par.empty_load_tol:
            return False
        return self.perception.hand_empty() is True

    def _lifted_and_not_empty(self) -> bool:
        return self.lifted and not self._empty_confirmed()

    def _near(self) -> bool:
        arm = self._inp.arm
        c = arm.p + arm.R @ np.asarray(self.par.hand_center_local, float)
        pts = self.scene.points
        return float(np.min(np.linalg.norm(pts - c, axis=1))) < self.par.near_dist

    def _supports(self) -> list:
        if self.plan is None:
            return []
        return [s for s in (self.plan.pick_support, self.plan.place_support) if s is not None]

    def _nearest_support(self) -> Optional[Support]:
        sup = self._supports()
        if not sup:
            return None
        xy = self._inp.arm.p[:2]
        return min(sup, key=lambda s: float(np.linalg.norm(np.asarray(s.xy, float) - xy)))

    def _z_computed(self, s: Support) -> Optional[float]:
        if self._z_grasp is None or self.plan.pick_support is None:
            return None
        return float(s.z + (self._z_grasp - self.plan.pick_support.z))

    def _reset_attempt(self) -> None:
        self.scale = 1.0
        self.rung = 1
        self.lifted = False
        self._near_count = 0
        self._ok_since = None
        self._wtarget = None

    def _phase_limit(self) -> float:
        par = self.par
        return {
            P.P0_READY: par.t_p0, P.P1_PERCEIVE: par.t_p1, P.P2_PLAN: par.t_p2, P.P3_REACH: par.t_p3,
            P.P4_GRASP: par.t_p4, P.P5_SECURE: par.n_rungs[self._cls()] * par.t_rung, P.P6_LIFT: par.t_p6,
            P.P7_CARRY: par.t_p7, P.P8_PLACE: par.t_p8, P.P9_RELEASE: par.t_p9, P.P10_RETREAT: par.t_p10,
        }[self.phase]

    # ================================================================== guards (pseudo-code 13-19)

    def _enter_estop(self) -> None:
        self._go(P.ESTOP)
        self._issue_wrist(WristMotion.STOP)
        self._issue_fingers(FingerMotion.LATCH)
        self.operator_call = True

    def _guards(self) -> bool:
        """True when a guard changed the state this tick (the phase handler is then skipped)."""
        ev = self._evk
        if EK.CMD_DEAD in ev:
            self._enter_safe("command")
            return True
        if EK.THERMAL_URGENT in ev and self._maybe_holding():
            self._enter_safe("thermal")
            return True
        if self._now - self._t_phase >= self._phase_limit() - _EPS:
            if self.phase == P.P1_PERCEIVE:
                self._enter_safe("perception")
            elif self.phase in _RECOVERABLE:
                self._enter_recover("timeout")
            else:
                self._enter_safe("timeout")
            return True
        if EK.THERMAL_WARN in ev and self.phase == P.P7_CARRY:
            self._thermal_redirect()
            return True
        if EK.CONTACT_CONFIRMED in ev and self.phase in (P.P3_REACH, P.P10_RETREAT):
            self._enter_safe("contact")
            return True
        return False

    def _thermal_redirect(self) -> None:
        sup = self._nearest_support()
        if sup is None:
            return
        self._place_support = sup
        z = float(self._inp.arm.p[2])
        self._issue_wrist(WristMotion.MOVE, [sup.xy[0], sup.xy[1], z], self.par.v_carry,
                          self.par.a_carry[self._cls()])

    def _dispatch(self) -> None:
        {
            P.P0_READY: self._p0, P.P1_PERCEIVE: self._p1, P.P2_PLAN: self._p2, P.P3_REACH: self._p3,
            P.P4_GRASP: self._p4, P.P5_SECURE: self._p5, P.P6_LIFT: self._p6, P.P7_CARRY: self._p7,
            P.P8_PLACE: self._p8, P.P9_RELEASE: self._p9, P.P10_RETREAT: self._p10,
        }[self.phase]()

    # ================================================================== phases P0 - P10

    def _p0(self) -> None:
        if self._inp.hand_ready and self._all_monitor() and self._inp.fingers_done == self._fing.seq:
            self._enter_p1()

    def _enter_p1(self) -> None:
        self._go(P.P1_PERCEIVE)
        self._p1_fail = 0
        self._ensure_wrist(WristMotion.HOLD)
        self._ensure_fingers(FingerMotion.OPEN)
        self._gain = GainProfile.LOW

    def _p1(self) -> None:
        scene = self.perception.capture(self._inp.now)
        if scene is None:
            self._p1_fail += 1
            if self._p1_fail >= self.par.p1_tries:
                self._enter_safe("perception")
            return
        self.scene = scene
        self._go(P.P2_PLAN)

    def _p2(self) -> None:
        plan = self.planner.plan(self.scene, self.candidate)
        if plan is None:
            self._enter_safe("no plan", detail="after: " + ", ".join(self.failures) if self.failures else "")
            return
        self.plan = plan
        self._place_support = plan.place_support
        self._go(P.P3_REACH)
        self._issue_wrist(WristMotion.MOVE, plan.p_pregrasp, self.par.v_reach, self.par.a_reach)
        self._issue_fingers(FingerMotion.PRESHAPE)

    def _p3(self) -> None:
        if self._wrist_done() and self._inp.fingers_done == self._fing.seq:
            if self._hot():
                self._enter_safe("thermal")
                return
            self._go(P.P4_GRASP)
            self._issue_wrist(WristMotion.GRASP)
            self._issue_fingers(FingerMotion.GRASP)
            self._gain = GainProfile.OPERATE
            self._near_count = 0
            self._ok_since = None
            self._load_empty = float(self._inp.arm.load)

    def _p4(self) -> None:
        par = self.par
        self._near_count = self._near_count + 1 if self._near() else 0
        if self._grasp_ok():
            if self._ok_since is None:
                self._ok_since = self._now
        else:
            self._ok_since = None
        if (self._near_count >= par.near_ticks and self._ok_since is not None
                and self._now - self._ok_since >= par.grasp_hold - _EPS):
            self._enter_p5()

    def _enter_p5(self) -> None:
        self._go(P.P5_SECURE, "P5a")
        self.rung = 1
        self.scale = self.scale_start
        self._z_grasp = float(self._inp.arm.p[2])
        self._issue_wrist(WristMotion.HOLD)
        self._issue_fingers(FingerMotion.LATCH)

    def _p5(self) -> None:
        par, inp = self.par, self._inp
        sub = self.sub
        if sub == "P5a":
            force = [i for i, r in enumerate(self._roles()) if r == Role.FORCE and self._in_regulate(i)]
            settled = all(self._fs()[i].at_setpoint or self._fs()[i].at_limit for i in force)
            if settled or self._now - self._t_sub >= par.settle_max - _EPS:
                self._go(P.P5_SECURE, "P5b")
                self.lifted = True
                self._ok_all = self._grasp_ok()
                self._shift_seen = False
                self._load_before = float(inp.arm.load)
                base = self._wtarget if self._wtarget is not None else np.asarray(inp.arm.p, float)
                self._issue_wrist(WristMotion.MOVE, base + [0.0, 0.0, par.test_lift], par.test_lift_speed,
                                  par.a_reach)
            return
        if sub in ("P5b", "P5c", "P5e"):
            self._ok_all = self._ok_all and self._grasp_ok()
            self._shift_seen = self._shift_seen or EK.CONTACT_SHIFT in self._evk
        if sub == "P5b":
            if self._wrist_done():
                self._rise_votes = []
                self._go(P.P5_SECURE, "P5c")
                self._issue_wrist(WristMotion.HOLD)
        elif sub == "P5c":
            if self._now - self._t_sub >= par.watch_time - _EPS:
                # the carried weight is the load above the EMPTY hand: the rise since before the lift also contains
                # whatever the closing fingers were pressing on the support with
                rise = inp.arm.load - self._load_before
                weight = inp.arm.load - self._load_empty if self._load_empty is not None else rise
                grip_ok = self._ok_all and not self._shift_seen
                # the arm feels it: the expected share of the announced weight AND enough to be measured at all
                carried = weight >= max(self._w_min(), par.load_min_weight)
                if not carried and grip_ok:
                    # The arm does not feel it. Either it is not there, or it is too light to weigh: vision says
                    # whether it ROSE with the hand (near the hand is not enough: a grape can stay on the table
                    # with a fingertip still on it).
                    verdict = self._rise_verdict()
                    if verdict == "wait":
                        return
                    if verdict is None:
                        if self.plan.m_hat * G_ACC < par.load_min_weight:
                            # an object only vision can vouch for, and vision is silent: not a force problem
                            self._enter_safe("cannot see the object")
                            return
                        verdict = False                        # announced heavy, not felt, not seen: not carried
                    carried = verdict
                # what the arm can weigh is what it measured now, not the announced weight
                self._weight_seen = max(float(weight), 0.0)
                self._weighable = carried and weight >= par.load_min_weight
                usable = self._weighable
                passed = grip_ok and carried
                self._no_margin = False
                if passed and usable and not self._hot():
                    # B.7: the weight is now measured; the force sum must cover SF * m * g / (2 mu)
                    roles = self._roles()
                    f_sum = float(sum(self.plan.force_target[i] for i in range(N_FINGERS) if roles[i] == Role.FORCE))
                    need = par.safety_factor * max(weight, 0.0) / (2.0 * self.plan.mu_hat)
                    if f_sum <= 0.0 or self.scale * f_sum >= need - _EPS:
                        self._enter_p6()
                        return
                    if need / f_sum <= par.max_scale[self._cls()] + _EPS:
                        self.scale = need / f_sum
                        self._go(P.P5_SECURE, "P5e")           # settle at the new force, still lifted
                        return
                    self._no_margin = True                     # this class cannot hold it: lower and re-plan
                elif passed and not self._hot():
                    self._enter_p6()                           # not weighable: the class force as planned
                    return
                self._go(P.P5_SECURE, "P5d")                   # the rung failed: lower again
                self._issue_wrist(WristMotion.MOVE, self._wtarget - [0.0, 0.0, par.test_lift],
                                  par.test_lift_speed, par.a_reach)
        elif sub == "P5e":
            force = [i for i, r in enumerate(self._roles()) if r == Role.FORCE and self._in_regulate(i)]
            settled = all(self._fs()[i].at_setpoint or self._fs()[i].at_limit for i in force)
            if settled or self._now - self._t_sub >= par.settle_max - _EPS:
                if self._ok_all and not self._shift_seen and not self._hot():
                    self._enter_p6()
                else:
                    self._go(P.P5_SECURE, "P5d")
                    self._issue_wrist(WristMotion.MOVE, self._wtarget - [0.0, 0.0, par.test_lift],
                                      par.test_lift_speed, par.a_reach)
        elif sub == "P5d":
            if self._wrist_done():
                self.lifted = False
                cls = self._cls()
                if self._hot():
                    self._enter_safe("thermal")
                elif self._no_margin:
                    self._enter_recover("no margin")
                elif self.rung < par.n_rungs[cls] and not any(f.at_limit for f in self._fs()):
                    self.scale = min(par.ladder_factor * self.scale, par.max_scale[cls])
                    self.rung += 1
                    self._go(P.P5_SECURE, "P5a")
                    self._ensure_wrist(WristMotion.HOLD)
                else:
                    self._enter_recover("no margin")           # A.4: no force margin -> re-plan

    def _enter_p6(self) -> None:
        self._low_ticks = 0
        self._look_tick = self._empty_looks = 0
        self._t_final = None
        self._go(P.P6_LIFT)
        self._z_p6 = float(self._inp.arm.p[2])
        self._p6_ticks = 0
        self._issue_wrist(WristMotion.LIFT, a=self.par.a_carry[self._cls()])

    def _p6(self) -> None:
        self._p6_ticks += 1
        load_lost = self._load_lost()                  # counted from the first tick, acted on after the grace time
        seen_empty = self._seen_empty()
        if self._p6_ticks > self.par.lift_grace_ticks and not self._grasp_ok():
            self._enter_recover("grasp lost")
        elif self._p6_ticks > self.par.lift_grace_ticks and load_lost:
            self._enter_recover("load lost")
        elif self._p6_ticks > self.par.lift_grace_ticks and seen_empty:
            self._enter_recover("seen empty")
        elif EK.CONTACT_SHIFT in self._evk:
            self._enter_recover("contact shift")
        elif self._inp.arm.p[2] - self._z_p6 >= self.par.lift_rise - _EPS:
            # The LIFT ends by switching to HOLD; the carry MOVE (a newer seq) is issued on this same tick, so the
            # commander only ever sees the MOVE, which also freezes the lift target.
            self._issue_wrist(WristMotion.HOLD)
            self._go(P.P7_CARRY)
            self._issue_wrist(WristMotion.MOVE, self.plan.p_preplace, self.par.v_carry,
                              self.par.a_carry[self._cls()])

    def _p7(self) -> None:
        load_lost = self._load_lost()
        if not self._grasp_ok():
            self._enter_recover("grasp lost")
        elif EK.CONTACT_SHIFT in self._evk:
            self._enter_recover("contact shift")
        elif load_lost:
            self._enter_recover("load lost")
        elif self._seen_empty():
            self._enter_recover("seen empty")
        elif self._wrist_done():
            if self._weighable:
                self._enter_p8()
            else:
                self._final_look()

    def _enter_p8(self) -> None:
        sup = self._place_support
        z = self._z_computed(sup) if sup is not None else None
        if z is None:
            self._enter_safe("no support")
            return
        self._go(P.P8_PLACE)
        self._step = "descend"
        self._issue_wrist(WristMotion.GUARDED, [sup.xy[0], sup.xy[1], z - self.par.place_overrun],
                          self.par.v_place, self.par.a_reach)

    def _p8(self) -> None:
        if self._step == "descend":
            if EK.SUPPORT_CONTACT in self._evk:
                self.lifted = False
                self._issue_wrist(WristMotion.HOLD)
                self._step = "settle"
                self._t_settle = self._now
            elif self._wrist_done():
                self._issue_wrist(WristMotion.HOLD)
                self._enter_safe("no support")
        elif self._now - self._t_settle >= self.par.support_settle - _EPS:
            self._enter_p9()

    def _enter_p9(self) -> None:
        self._go(P.P9_RELEASE)
        self._p9_pos = np.array(self._inp.arm.p, float)
        self._ensure_wrist(WristMotion.HOLD)
        self._issue_fingers(FingerMotion.OPEN)

    def _p9(self) -> None:
        if self._all_monitor():
            self.lifted = False
            self._enter_p10()

    def _enter_p10(self) -> None:
        self._go(P.P10_RETREAT)
        goal = self._p9_pos - np.asarray(self.plan.approach_dir, float) * self.plan.retreat_dist
        self._issue_wrist(WristMotion.MOVE, goal, self.par.v_retreat, self.par.a_reach)
        self._gain = GainProfile.LOW

    def _p10(self) -> None:
        if not self._wrist_done():
            return
        xyz = self.plan.object_place_xyz
        ok = None if xyz is None else self.perception.object_in_place(xyz, self.par.place_tol)
        if ok is True:
            self._go(P.DONE)
            self._issue_wrist(WristMotion.HOLD)
            self._ensure_fingers(FingerMotion.OPEN)
        elif ok is False:
            self._enter_safe("not in place")
        else:
            self._enter_safe("unverified")

    # ================================================================== RECOVER and SAFE

    def _enter_safe(self, reason: str, detail: str = "") -> None:
        self.safe_reason = reason
        self._go(P.SAFE, "S0", f"{reason}; {detail}" if detail else reason)
        self._issue_wrist(WristMotion.STOP)
        self._stop_seq = self._wrist.seq
        self._stop_deadline = self._now + self.par.stop_wait
        self._ensure_fingers(FingerMotion.LATCH)

    def _enter_recover(self, why: str = "") -> None:
        self.failures.append(why or "?")
        self._replan_next = why == "no margin"
        if self.phase in (P.P6_LIFT, P.P7_CARRY):
            # M1 finding: the grasp passed the test lift and was still lost. Retrying at the same force repeats
            # the failure, so the next attempt starts one rung higher (never above the class limit).
            self.scale_start = min(self.par.ladder_factor * self.scale, self.par.max_scale[self._cls()])
        self._go(P.RECOVER, "R0", why)
        self._ensure_fingers(FingerMotion.LATCH)
        self._stop_seq = None
        if self._wrist.motion in _MOVING and not self._wrist_done():
            self._issue_wrist(WristMotion.STOP)
            self._stop_seq = self._wrist.seq
            self._stop_deadline = self._now + self.par.stop_wait
        if self._any_regulate():
            nxt = "R1" if self._lifted_and_not_empty() else "R2"
        else:
            nxt = "R1" if self._lifted_and_not_empty() else "R3"
        self._enter_sub(nxt)

    def _enter_sub(self, sub: str) -> None:
        self._go(self.phase, sub)
        self._started = False
        self._try_begin()

    def _stopping(self) -> bool:
        if self._stop_seq is None:
            return False
        if self._inp.wrist_done == self._stop_seq or self._now >= self._stop_deadline:
            self._stop_seq = None
            return False
        return True

    def _try_begin(self) -> None:
        if self._started or self._stopping():
            return
        self._started = True
        sub, par = self.sub, self.par
        if sub in ("R1", "S1"):
            self._begin_setdown()
        elif sub in ("R2", "S2"):
            self._ensure_wrist(WristMotion.HOLD)
            self._ensure_fingers(FingerMotion.OPEN)
        elif sub == "R3":
            self._ensure_fingers(FingerMotion.OPEN)    # fingers still in REGULATE get the release flag (_build)
            self._gain = GainProfile.LOW
            self._step = "wait"
            self._backoff_start()
        elif sub == "S3":
            self.operator_call = True
            self._ensure_wrist(WristMotion.HOLD)
            self._ensure_fingers(FingerMotion.LATCH)
            self._step = "hold"
        elif sub == "S4":
            self.operator_call = True
            self._ensure_wrist(WristMotion.HOLD)
            self._ensure_fingers(FingerMotion.LATCH)

    def _step_rs(self) -> None:
        sub = self.sub
        if sub == "S0":
            if self._wrist_done() or self._now >= self._stop_deadline:
                self._s0_decide()
            return
        self._try_begin()
        if not self._started:
            return
        if sub in ("R1", "S1"):
            self._setdown_tick()
        elif sub in ("R2", "S2"):
            self._release_tick()
        elif sub == "R3":
            self._backoff_tick()
        elif sub == "S3":
            self._hold_tick()

    # ---- decisions
    def _s0_decide(self) -> None:
        if self._any_regulate() or self.lifted:
            if self._lifted_and_not_empty():
                nxt = "S3" if self.safe_reason == "no support" else "S1"
            else:
                nxt = "S2"
        else:
            nxt = "S4"
        self._enter_sub(nxt)

    # ---- R1 / S1: set down on the nearest known support
    def _begin_setdown(self) -> None:
        sup = self._nearest_support()
        z = self._z_computed(sup) if sup is not None else None
        self._sd_support = sup
        if z is None:
            self._step = "fail"
            return
        a = self.par.setdown_accel_scale * self.par.a_carry[self._cls()]
        self._issue_wrist(WristMotion.MOVE, [sup.xy[0], sup.xy[1], float(self._inp.arm.p[2])], self.par.v_carry, a)
        self._step = "move"

    def _setdown_fail(self) -> None:
        if self.phase == P.RECOVER:
            self._enter_safe("no support")
        else:
            self._enter_sub("S3")

    def _setdown_tick(self) -> None:
        par = self.par
        if EK.SUPPORT_CONTACT in self._evk and self._step in ("move", "descend"):
            self.lifted = False
            self._issue_wrist(WristMotion.HOLD)
            self._enter_sub("R2" if self.phase == P.RECOVER else "S2")
        elif self._step == "fail" or self._now - self._t_sub >= par.t_setdown - _EPS:
            self._setdown_fail()
        elif self._step == "move" and self._wrist_done():
            sup = self._sd_support
            z = self._z_computed(sup) - par.place_overrun
            self._issue_wrist(WristMotion.GUARDED, [sup.xy[0], sup.xy[1], z], par.v_place, par.a_reach)
            self._step = "descend"
        elif self._step == "descend" and self._wrist_done():
            self._setdown_fail()

    # ---- R2 / S2: release
    def _release_tick(self) -> None:
        if self._all_monitor():
            self.lifted = False
            self._enter_sub("R3" if self.phase == P.RECOVER else "S4")
        elif self._now - self._t_sub >= self.par.t_release - _EPS:
            if self.phase == P.RECOVER:
                self._enter_safe("release failed")
            else:
                self._enter_sub("S4")

    # ---- R3: back off, then retry / re-plan / give up
    def _backoff_start(self) -> None:
        """Back off only once every finger is in MONITOR: a finger that confirmed late must let go first."""
        if self._step == "wait" and self._all_monitor():
            if self.plan is not None:
                self._issue_wrist(WristMotion.MOVE, self.plan.p_pregrasp, self.par.v_reach, self.par.a_reach)
                self._step = "move"
            else:
                self._step = "done"

    def _backoff_tick(self) -> None:
        self._backoff_start()
        timed_out = self._now - self._t_sub >= self.par.t_backoff - _EPS
        if self._step == "wait":
            if timed_out:
                self._enter_safe("release failed")
            return
        if self._step == "move" and not self._wrist_done() and not timed_out:
            return
        if self.retries_used < self.par.max_retries and not self._replan_next:
            self.retries_used += 1
        elif self.replans_used < self.par.max_replans:
            self.replans_used += 1
            self.candidate += 1
            self.scale_start = 1.0                     # another grasp: start its ladder from the bottom
        else:
            self._enter_safe("exhausted", detail="after: " + ", ".join(self.failures) if self.failures else "")
            return
        self._replan_next = False
        self._reset_attempt()
        self._enter_p1()

    # ---- S3: hold the grip, call the operator, then lower the wrist
    def _hold_tick(self) -> None:
        par, inp = self.par, self._inp
        if self._step == "hold":
            if (self._now - self._t_sub >= par.t_hold_max - _EPS or EK.THERMAL_URGENT in self._evk
                    or inp.temp_max >= par.urgent_temp):
                sup = self._nearest_support()
                z = self._z_computed(sup) if sup is not None else None
                if z is not None and z + par.hold_clearance < inp.arm.p[2] - _EPS:
                    a = par.setdown_accel_scale * par.a_carry[self._cls()]
                    self._issue_wrist(WristMotion.MOVE, [sup.xy[0], sup.xy[1], z + par.hold_clearance],
                                      par.v_place, a)
                    self._step = "lower"
                    self._t_settle = self._now
                else:
                    self._enter_sub("S4")
        elif self._wrist_done() or self._now - self._t_settle >= par.t_setdown - _EPS:
            self._enter_sub("S4")

    # ================================================================== output

    def _mode_now(self) -> tuple:
        ph, sub = self.phase, self.sub
        if ph in (P.P5_SECURE, P.P6_LIFT, P.P7_CARRY, P.P8_PLACE):
            self._mode = (_HOLD,) * N_FINGERS
        elif ph == P.P9_RELEASE or (ph in (P.RECOVER, P.SAFE) and sub in ("R2", "S2")):
            self._mode = tuple(_LIMIT if f.state == FsmState.MONITOR else _HOLD for f in self._fs())
        elif ph in (P.RECOVER, P.SAFE):
            if sub in ("R1", "S1", "S3"):
                self._mode = (_HOLD,) * N_FINGERS
            elif sub == "R3":
                self._mode = (_LIMIT,) * N_FINGERS
            # R0, S0, S4: unchanged
        elif ph != P.ESTOP:
            self._mode = (_LIMIT,) * N_FINGERS
        return self._mode

    def _build(self) -> PhaseState:
        inp, ph, sub = self._inp, self.phase, self.sub
        in_rs = ph in (P.RECOVER, P.SAFE)
        if ph in (P.P0_READY, P.P1_PERCEIVE, P.P2_PLAN, P.P3_REACH, P.P10_RETREAT, P.DONE):
            self._gain = GainProfile.LOW
        elif ph in (P.P4_GRASP, P.P5_SECURE, P.P6_LIFT, P.P7_CARRY, P.P8_PLACE, P.P9_RELEASE):
            self._gain = GainProfile.OPERATE
        mode = self._mode_now()
        wa = fa = Authority.SCRIPT
        if ph == P.P4_GRASP:
            wa = fa = Authority.POLICY
        elif ph == P.P9_RELEASE or (in_rs and sub in ("R2", "S2")):
            wa = Authority.HOLD
        elif in_rs and sub in ("S3", "S4") and self._wrist.motion == WristMotion.HOLD:
            wa = Authority.HOLD
        # A finger leaves REGULATE only through RETURN. Whenever the script's target is "open", a finger that is
        # (still, or newly) regulating is released: P9 / R2 / S2, and also P0-P2, R3, DONE (review finding 5).
        releasing = self._fing.motion == FingerMotion.OPEN
        release = tuple(bool(releasing and f.state == FsmState.REGULATE) for f in self._fs())
        gamma = 1.0
        if ph == P.P7_CARRY or (in_rs and sub in ("R1", "S1") and self._step == "move"):
            gamma = float(inp.gamma_ff_plan)
        plan = self.plan
        return PhaseState(
            stamp=inp.now, phase=ph, sub=sub, wrist_authority=wa, finger_authority=fa,
            force_class=plan.force_class if plan is not None else None, scale=self.scale, gamma_ff=gamma,
            mode=mode, role=self._roles(), release=release, gain_profile=self._gain,
            authority_policy=plan.authority_policy if plan is not None else AuthorityPolicy.PER_FINGER,
            wrist=self._wrist, fingers=self._fing, plan=plan)
