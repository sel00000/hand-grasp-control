"""Test rig: a pure-python 20-joint plant (independent joints, joint impedance drive, Coulomb friction,
one-sided walls that stand in for an object) and helpers to drive the regulator on it. No MuJoCo."""
from __future__ import annotations

import numpy as np

from handctl.params import RegulatorParams
from handctl.regulation.regulator import HandInfo, Regulator
from handctl.types import (Authority, AuthorityPolicy, CommanderCmd, FingerMode, ForceClass, GainProfile,
                           GraspPlan, HandFeedback, N_FINGERS, N_JOINTS, Phase, PhaseState, Role, Support,
                           WristTarget, fsl)

KP, KD, CAP, FRIC = 0.3, 0.012, 0.3, 0.003


class FakeModel:
    """Stands in for handctl.hand_model.HandModel."""
    lever_value = 0.1
    self_dist_value = 1.0

    def gravity_torque(self, q, g_hand):
        return np.zeros(N_JOINTS)

    def lever(self, q, finger, u):
        return self.lever_value

    def link_points(self, q, finger):
        return np.zeros((1, 3))

    def self_distance(self, q, finger):
        return self.self_dist_value


class FakeHand:
    """Each joint: inertia, impedance drive with an effort limit, Coulomb friction, optional wall."""

    def __init__(self, inertia=3e-4):
        self.q = np.zeros(N_JOINTS)
        self.dq = np.zeros(N_JOINTS)
        self.kp = np.full(N_JOINTS, KP)
        self.kd = np.full(N_JOINTS, KD)
        self.limit = np.full(N_JOINTS, CAP)
        self.inertia = inertia
        self.fric = np.full(N_JOINTS, FRIC)
        self.wall = np.full(N_JOINTS, np.inf)       # closing-side wall angle per joint
        self.k_wall, self.d_wall = 50.0, 0.05
        self.q_d = np.zeros(N_JOINTS)
        self.dq_d = np.zeros(N_JOINTS)
        self.tau_ff = np.zeros(N_JOINTS)
        self.tau_drive = np.zeros(N_JOINTS)
        self.tau_wall = np.zeros(N_JOINTS)
        self.t = 0.0

    def read(self):
        return HandFeedback(stamp=self.t, q=self.q.copy(), dq=self.dq.copy(), effort=self.tau_drive.copy(),
                            temp=np.full(N_JOINTS, 30.0))

    def write(self, cmd):
        self.q_d, self.dq_d, self.tau_ff = cmd.q_d.copy(), cmd.dq_d.copy(), cmd.tau_ff.copy()

    def step(self, dt=0.001, n=2):
        for _ in range(n):
            drive = np.clip(self.kp * (self.q_d - self.q) + self.kd * (self.dq_d - self.dq) + self.tau_ff,
                            -self.limit, self.limit)
            pen = np.maximum(self.q - self.wall, 0.0)
            wall = np.where(pen > 0, -self.k_wall * pen - self.d_wall * np.maximum(self.dq, 0.0), 0.0)
            net = drive + wall
            moving = np.abs(self.dq) > 1e-4
            fr = np.where(moving, -self.fric * np.sign(self.dq), -np.clip(net, -self.fric, self.fric))
            acc = (net + fr) / self.inertia
            new_dq = self.dq + acc * dt
            # friction cannot reverse the motion within a step
            flipped = moving & (np.sign(new_dq) != np.sign(self.dq)) & (np.abs(net) <= self.fric)
            new_dq[flipped] = 0.0
            self.dq = new_dq
            self.q = self.q + self.dq * dt
            self.tau_drive, self.tau_wall = drive, wall
            self.t += dt


def make_plan(q_ref, roles=None, force_class=ForceClass.FIRM, force_target=None, mask=None, fingertip=True,
              palm=False):
    q_ref = np.asarray(q_ref, float)
    mask = np.array([np.linalg.norm(q_ref[fsl(i)]) > 0.05 for i in range(N_FINGERS)]) if mask is None else mask
    if roles is None:
        roles = tuple(Role.FORCE if m else Role.PASSIVE for m in mask)
    if force_target is None:
        ft = {ForceClass.GENTLE: 0.5, ForceClass.FIRM: 1.0, ForceClass.POWER: 1.0}[force_class or ForceClass.FIRM]
        force_target = np.array([ft if r != Role.PASSIVE else 0.0 for r in roles])
    z = np.zeros(3)
    sup = Support(xy=np.zeros(2), z=0.0)
    return GraspPlan(taxonomy_id="test", q_open=np.zeros(N_JOINTS), q_pre=0.3 * q_ref, q_ref=q_ref,
                     q_close=1.3 * q_ref, finger_mask=mask, roles=tuple(roles), fingertip_grasp=fingertip,
                     palm_involved=palm, require_thumb=False, min_confirmed_others=1, force_class=force_class,
                     force_target=np.asarray(force_target, float), m_hat=0.1, mu_hat=0.5,
                     authority_policy=AuthorityPolicy.PER_FINGER, p_pregrasp=z, p_grasp=z, R_grasp=np.eye(3),
                     approach_dir=np.array([0, 0, -1.0]), p_preplace=z, place_support=sup, pick_support=sup)


class Rig:
    def __init__(self, plan=None, params=None, hand=None):
        self.p = params or RegulatorParams()
        self.hand = hand or FakeHand()
        self.model = FakeModel()
        info = HandInfo(kp=self.hand.kp.copy(), kd=self.hand.kd.copy(), tau_cap=np.full(N_JOINTS, CAP),
                        friction=self.hand.fric.copy(), q_min=np.full(N_JOINTS, -1.0), q_max=np.full(N_JOINTS, 2.0))
        self.reg = Regulator(self.p, info, self.model)
        self.plan = plan
        self.reg.set_plan(plan, None)
        self.t = 0.0
        self.q_h = np.zeros(N_JOINTS)
        self.mode = [FingerMode.LIMIT] * N_FINGERS
        self.release = [False] * N_FINGERS
        self.scale = 1.0
        self.gamma = 1.0
        self.gain_profile = GainProfile.OPERATE
        self.events = []
        self.arm = None
        self.out = None
        self.hist = []          # (t, q_d, q, [FingerState...]) per tick

    def phase_state(self):
        plan = self.plan
        return PhaseState(stamp=self.t, phase=Phase.P4_GRASP, wrist_authority=Authority.POLICY,
                          finger_authority=Authority.POLICY, force_class=plan.force_class if plan else None,
                          scale=self.scale, gamma_ff=self.gamma, mode=tuple(self.mode),
                          role=plan.roles if plan else (Role.PASSIVE,) * N_FINGERS, release=tuple(self.release),
                          gain_profile=self.gain_profile, plan=plan)

    def tick(self):
        fb = self.hand.read()
        cmd = CommanderCmd(stamp=self.t, source=Authority.POLICY, q_h=self.q_h.copy(),
                           wrist=WristTarget(p=np.zeros(3), R=np.eye(3)))
        out = self.reg.tick(self.t, fb, self.phase_state(), cmd, self.arm)
        if out.effort_limit is not None:
            self.hand.limit = out.effort_limit.copy()
        if out.gains is not None:
            self.hand.kp, self.hand.kd = out.gains[0].copy(), out.gains[1].copy()
        self.hand.write(out.cmd)
        self.hand.step()
        self.events.extend(out.events)
        self.hist.append((self.t, out.cmd.q_d.copy(), fb.q.copy(), out.fingers))
        self.out = out
        self.t += self.p.dt
        return out

    def run(self, seconds, q_goal=None, rate=0.8):
        """Run, optionally ramping the commander target towards q_goal at `rate` rad/s per joint."""
        n = int(round(seconds / self.p.dt))
        for _ in range(n):
            if q_goal is not None:
                self.q_h = self.q_h + np.clip(np.asarray(q_goal) - self.q_h, -rate * self.p.dt, rate * self.p.dt)
            self.tick()
        return self.out

    def kinds(self, finger=None):
        return [e.kind for e in self.events if finger is None or e.finger == finger]
