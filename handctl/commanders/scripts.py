"""Script commander: turns the sequencer's directives into finger targets and wrist targets at 25 Hz
(docs/design.md C.2, C.5). It also fills the P4 "policy" slot with a scripted approach-and-close until a
learned policy is plugged in (milestone M1: no learning).

Every tick it sends the targets of ALL fingers and the wrist: there is never a finger without a target.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from ..arm.trajectory import ChainTraj, LineTraj, StopTraj, gamma_of
from ..params import ScriptParams
from ..types import (ArmFeedback, Authority, CommanderCmd, FingerMotion, ForceClass, N_JOINTS, PhaseState,
                     WristMotion, WristTarget)


@dataclass
class CommanderOut:
    cmd: Optional[CommanderCmd]     # None = this commander sent nothing this tick (it died)
    wrist_done: int
    fingers_done: int
    gamma_ff: float


def _ang(R1: np.ndarray, R2: np.ndarray) -> float:
    c = (np.trace(R1.T @ R2) - 1.0) / 2.0
    return float(np.arccos(np.clip(c, -1.0, 1.0)))


class ScriptCommander:
    def __init__(self, params: ScriptParams):
        self.p = params
        self.p_t: Optional[np.ndarray] = None      # wrist target (frozen between motions, never re-anchored
        self.R_t: Optional[np.ndarray] = None      #  to the measured pose, except after a guarded stop)
        self.w_key = None
        self.w_motion = WristMotion.HOLD
        self.traj = None
        self.t0 = 0.0
        self.goal_p = None
        self.goal_R = None
        self.wrist_done = -1
        self.v_lift = 0.0
        self.f_key = None
        self.f_motion = FingerMotion.OPEN
        self.f_goal: Optional[np.ndarray] = None
        self.q_h: Optional[np.ndarray] = None
        self.fingers_done = -1
        self.closing = False
        self.policy_dead_from: Optional[float] = None   # fault injection: the P4 commander stops sending

    # ------------------------------------------------------------------ wrist

    def _start_wrist(self, now: float, ps: PhaseState, arm: ArmFeedback) -> None:
        wd, p = ps.wrist, self.p
        prev = self.w_motion
        if prev == WristMotion.GUARDED and wd.motion in (WristMotion.HOLD, WristMotion.STOP):
            self.p_t = arm.p.copy()                # a guarded move was cut short by contact: drop the lead
            self.traj = None
        v_now = np.zeros(3)
        if self.traj is not None and not self.traj.done(now - self.t0):
            self.p_t, v_now, _, self.R_t = self.traj.sample(now - self.t0)
        elif prev == WristMotion.LIFT:
            v_now = np.array([0.0, 0.0, self.v_lift])
        self.traj = None
        self.goal_p = self.goal_R = None
        self.v_lift = 0.0
        moving = float(np.linalg.norm(v_now)) > 1e-6

        def line(goal_p, goal_R, v_max, a_max):
            # A new move never starts with a jump in speed: brake first, then go (review finding 4).
            brake = StopTraj(self.p_t, v_now, self.R_t, a_max) if moving else None
            start = brake.p1 if brake is not None else self.p_t
            return ChainTraj([brake, LineTraj(start, goal_p, v_max, a_max, self.R_t, goal_R)])

        if wd.motion in (WristMotion.MOVE, WristMotion.GUARDED):
            self.goal_p = np.asarray(wd.p_goal, float)
            self.goal_R = self.R_t if wd.R_goal is None else np.asarray(wd.R_goal, float)
            self.traj = line(self.goal_p, self.goal_R, wd.v_max, wd.a_max)
        elif wd.motion == WristMotion.GRASP:
            plan = ps.plan
            self.goal_p, self.goal_R = plan.p_grasp.copy(), plan.R_grasp.copy()
            self.traj = line(self.goal_p, self.goal_R, p.approach_speed, p.approach_accel)
        elif wd.motion == WristMotion.STOP and moving:
            self.traj = StopTraj(self.p_t, v_now, self.R_t, p.stop_accel)
        self.t0 = now
        self.w_motion = wd.motion

    def _wrist(self, now: float, ps: PhaseState, arm: ArmFeedback):
        wd, p = ps.wrist, self.p
        key = (wd.seq, wd.motion)
        if key != self.w_key:
            self._start_wrist(now, ps, arm)
            self.w_key = key
        v = np.zeros(3)
        a = np.zeros(3)
        gamma = 1.0
        t = now - self.t0
        if self.w_motion == WristMotion.LIFT:
            # C.5: integrate the target, never more than lift_lead ahead of the measured height. The speed
            # ramps up to lift_step per tick within the acceleration limit instead of jumping.
            v_top = p.lift_step / p.tick
            ramping = self.v_lift < v_top - 1e-12
            self.v_lift = min(self.v_lift + wd.a_max * p.tick, v_top)
            self.p_t = self.p_t.copy()
            self.p_t[2] = min(self.p_t[2] + self.v_lift * p.tick, arm.p[2] + p.lift_lead)
            v = np.array([0.0, 0.0, self.v_lift])
            a = np.array([0.0, 0.0, wd.a_max if ramping else 0.0])
            gamma = gamma_of(a)
        elif self.traj is not None:
            self.p_t, v, a, self.R_t = self.traj.sample(t)
            gamma = gamma_of(self.traj.accel(t + p.t_lead))
            if self.traj.done(t):
                v, a = np.zeros(3), np.zeros(3)
                if self.goal_p is None:                       # a stop ramp
                    self.wrist_done = wd.seq
                    self.traj = None
                elif (np.linalg.norm(arm.p - self.goal_p) < p.at_target_pos
                      and _ang(arm.R, self.goal_R) < p.at_target_ang):
                    self.wrist_done = wd.seq
        elif self.w_motion in (WristMotion.HOLD, WristMotion.STOP):
            self.wrist_done = wd.seq
        target = WristTarget(p=self.p_t.copy(), R=self.R_t.copy(), v=v, a=a,
                             guarded=self.w_motion == WristMotion.GUARDED)
        return target, gamma

    # ------------------------------------------------------------------ fingers

    def _fingers(self, now: float, ps: PhaseState, arm: ArmFeedback, q_d_last: np.ndarray, q: np.ndarray) -> None:
        fd, p, plan = ps.fingers, self.p, ps.plan
        key = (fd.seq, fd.motion)
        if key != self.f_key:
            self.f_key, self.f_motion = key, fd.motion
            self.closing = False
            if fd.motion == FingerMotion.LATCH:
                self.q_h = q_d_last.copy()         # B.5: keep exactly what was being sent
            elif fd.motion == FingerMotion.PRESHAPE:
                self.f_goal = plan.q_pre.copy()
            elif fd.motion == FingerMotion.OPEN:
                self.f_goal = plan.q_open.copy() if plan is not None else np.zeros(N_JOINTS)
            elif fd.motion == FingerMotion.GRASP:
                self.f_goal = plan.q_pre.copy()
        if self.f_motion == FingerMotion.LATCH:
            self.fingers_done = fd.seq
            return
        speed = p.open_speed if self.f_motion == FingerMotion.OPEN else p.preshape_speed
        if self.f_motion == FingerMotion.GRASP:
            at_pose = (self.traj is None or self.traj.done(now - self.t0)) and self.goal_p is not None \
                and np.linalg.norm(arm.p - self.goal_p) < p.close_start_dist + p.at_target_pos
            if at_pose and not self.closing:
                self.closing = True
            if self.closing:
                # the joint with the longest way moves at close_speed, the others in proportion
                cls = plan.force_class or ForceClass.FIRM
                span = plan.q_close - plan.q_pre
                biggest = float(np.max(np.abs(span)))
                if biggest > 1e-9:
                    step = span / biggest * p.close_speed[cls] * p.tick
                    remaining = plan.q_close - self.q_h
                    self.q_h = self.q_h + np.sign(remaining) * np.minimum(np.abs(step), np.abs(remaining))
                return
        step = speed * p.tick
        self.q_h = self.q_h + np.clip(self.f_goal - self.q_h, -step, step)
        if np.max(np.abs(self.q_h - self.f_goal)) < 1e-9 and np.max(np.abs(q - self.f_goal)) < p.finger_reached:
            self.fingers_done = fd.seq

    # ------------------------------------------------------------------ one tick

    def tick(self, now: float, ps: PhaseState, arm: ArmFeedback, q_d_last: np.ndarray, q: np.ndarray) -> CommanderOut:
        if self.p_t is None:
            self.p_t, self.R_t = arm.p.copy(), arm.R.copy()
        if self.q_h is None:
            self.q_h = q.copy()
        in_policy_slot = ps.finger_authority == Authority.POLICY
        if in_policy_slot and self.policy_dead_from is not None and now >= self.policy_dead_from:
            return CommanderOut(None, self.wrist_done, self.fingers_done, 1.0)
        wrist, gamma = self._wrist(now, ps, arm)
        self._fingers(now, ps, arm, q_d_last, q)
        source = Authority.POLICY if in_policy_slot else Authority.SCRIPT
        cmd = CommanderCmd(stamp=now, source=source, q_h=self.q_h.copy(), wrist=wrist)
        return CommanderOut(cmd, self.wrist_done, self.fingers_done, gamma)
