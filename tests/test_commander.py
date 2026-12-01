"""Wrist trajectories and the script commander (docs/design.md C.2, C.5, B.8)."""
import numpy as np
import pytest

from handctl.arm.trajectory import LineTraj, StopTraj, gamma_of
from handctl.commanders.scripts import ScriptCommander
from handctl.params import ScriptParams
from handctl.types import (ArmFeedback, Authority, FingerDirective, FingerMotion, ForceClass, Phase, PhaseState,
                           WristDirective, WristMotion)
from rig import make_plan

TICK = 0.04


# ----------------------------------------------------------------------------- trajectories

def test_line_reaches_the_goal_within_speed_and_acceleration_limits():
    tr = LineTraj([0, 0, 0], [0.3, 0, 0.1], v_max=0.25, a_max=1.0)
    ts = np.linspace(0, tr.T, 400)
    samples = [tr.sample(t) for t in ts]
    assert np.allclose(samples[-1][0], [0.3, 0, 0.1], atol=1e-9)
    assert max(np.linalg.norm(s[1]) for s in samples) <= 0.25 + 1e-9
    assert max(np.linalg.norm(s[2]) for s in samples) <= 1.0 + 1e-9
    assert np.allclose(samples[0][1], 0) and np.allclose(samples[-1][1], 0)


def test_short_line_uses_a_triangular_profile():
    tr = LineTraj([0, 0, 0], [0, 0, 0.01], v_max=0.25, a_max=1.0)
    assert max(np.linalg.norm(tr.sample(t)[1]) for t in np.linspace(0, tr.T, 200)) < 0.25
    assert np.allclose(tr.sample(tr.T)[0], [0, 0, 0.01], atol=1e-9)


def test_gamma_is_one_at_rest_and_grows_with_acceleration():
    assert gamma_of(np.zeros(3)) == pytest.approx(1.0)
    assert gamma_of(np.array([2.0, 0, 0])) == pytest.approx(np.hypot(2.0, 9.81) / 9.81)
    assert gamma_of(np.array([0, 0, 2.0])) == pytest.approx((9.81 + 2.0) / 9.81)


def test_stop_ramp_ends_within_the_braking_distance():
    st = StopTraj([0, 0, 0], [0.2, 0, 0], np.eye(3), a_stop=2.0)
    p, v, _, _ = st.sample(st.T)
    assert np.allclose(v, 0) and p[0] == pytest.approx(0.2 ** 2 / (2 * 2.0))


# ----------------------------------------------------------------------------- commander

Q_REF = np.zeros(20)
Q_REF[4:8] = [0.8, 0, 0.8, 0.5]


class Harness:
    """Commander with an arm that follows its target with a first-order lag."""

    def __init__(self, lag=0.5):
        self.c = ScriptCommander(ScriptParams())
        self.t = 0.0
        self.arm_p = np.array([0.0, 0.0, 0.5])
        self.lag = lag
        self.plan = make_plan(Q_REF)
        self.plan.p_grasp = np.array([0.0, 0.0, 0.40])
        self.q = np.zeros(20)
        self.q_d_last = np.zeros(20)
        self.wrist = WristDirective(WristMotion.HOLD, 1)
        self.fing = FingerDirective(FingerMotion.OPEN, 1)
        self.authority = Authority.SCRIPT
        self.out = None

    def arm(self):
        return ArmFeedback(stamp=self.t, p=self.arm_p.copy(), R=np.eye(3), v=np.zeros(3), f_ext=np.zeros(3))

    def tick(self, n=1, follow=True):
        for _ in range(n):
            ps = PhaseState(stamp=self.t, phase=Phase.P3_REACH, wrist=self.wrist, fingers=self.fing, plan=self.plan,
                            finger_authority=self.authority, wrist_authority=self.authority,
                            force_class=self.plan.force_class)
            self.out = self.c.tick(self.t, ps, self.arm(), self.q_d_last, self.q)
            if self.out.cmd is not None and follow:
                self.arm_p += self.lag * (self.out.cmd.wrist.p - self.arm_p)
                self.q = self.out.cmd.q_h.copy()
            self.t += TICK
        return self.out


def test_move_is_done_only_when_the_arm_has_arrived():
    h = Harness()
    h.tick()
    h.wrist = WristDirective(WristMotion.MOVE, 2, p_goal=np.array([0.2, 0.0, 0.5]), v_max=0.2, a_max=2.0)
    h.tick(10, follow=False)                       # the arm does not move
    assert h.out.wrist_done != 2
    h.tick(60)
    assert h.out.wrist_done == 2
    assert np.allclose(h.arm_p, [0.2, 0.0, 0.5], atol=0.01)


def test_hold_freezes_the_target_instead_of_following_the_arm():
    h = Harness()
    h.tick()
    h.wrist = WristDirective(WristMotion.MOVE, 2, p_goal=np.array([0.0, 0.0, 0.6]), v_max=0.2, a_max=2.0)
    h.tick(60)
    h.wrist = WristDirective(WristMotion.HOLD, 3)
    h.arm_p[2] -= 0.004                            # the arm sags under load
    h.tick(5, follow=False)
    assert h.out.cmd.wrist.p[2] == pytest.approx(0.6)   # C.5: not re-anchored to the measured pose


def test_hold_after_a_guarded_move_drops_the_lead():
    h = Harness()
    h.tick()
    h.wrist = WristDirective(WristMotion.GUARDED, 2, p_goal=np.array([0.0, 0.0, 0.3]), v_max=0.03, a_max=1.0)
    h.tick(20)
    assert h.out.cmd.wrist.guarded
    stuck = h.arm_p.copy()                         # contact: the arm stops here while the target runs on
    h.tick(10, follow=False)
    assert h.out.cmd.wrist.p[2] < stuck[2] - 0.005
    h.wrist = WristDirective(WristMotion.HOLD, 3)
    h.tick(1, follow=False)
    assert np.allclose(h.out.cmd.wrist.p, stuck)
    assert not h.out.cmd.wrist.guarded


def test_lift_reaches_four_mm_per_tick_with_a_bounded_lead():
    h = Harness()
    h.tick()
    h.wrist = WristDirective(WristMotion.LIFT, 2, a_max=2.0)
    zs = [h.out.cmd.wrist.p[2]]
    for _ in range(6):
        h.tick()
        zs.append(h.out.cmd.wrist.p[2])
    steps = np.diff(zs)
    assert steps[0] < 0.004 and np.all(np.diff(steps) >= -1e-12)      # the speed ramps up, it does not jump
    assert steps[-1] == pytest.approx(0.004)
    assert np.max(np.diff(steps)) / TICK ** 2 <= 2.0 + 1e-6            # within the acceleration limit
    h.tick(40, follow=False)                       # the arm is held back
    assert h.out.cmd.wrist.p[2] <= h.arm_p[2] + 0.04 + 1e-9


def test_a_move_issued_while_the_wrist_is_moving_does_not_jump_in_speed():
    h = Harness(lag=1.0)
    h.tick()
    h.wrist = WristDirective(WristMotion.LIFT, 2, a_max=2.0)
    h.tick(10)                                     # rising at 0.1 m/s
    h.wrist = WristDirective(WristMotion.MOVE, 3, p_goal=np.array([0.3, 0.0, 0.5]), v_max=0.25, a_max=2.0)
    ps, vs = [h.out.cmd.wrist.p.copy()], []
    for _ in range(40):
        h.tick()
        ps.append(h.out.cmd.wrist.p.copy())
    v = np.diff(np.array(ps), axis=0) / TICK
    acc = np.linalg.norm(np.diff(v, axis=0), axis=1) / TICK
    assert acc.max() <= 2.0 * 1.05                 # never above the 2 m/s2 limit (it brakes first)
    h.tick(80)
    assert h.out.wrist_done == 3 and np.allclose(h.arm_p, [0.3, 0.0, 0.5], atol=0.005)


def test_latch_keeps_what_the_regulator_was_sending():
    h = Harness()
    h.tick()
    h.q_d_last = np.linspace(0.0, 0.5, 20)
    h.fing = FingerDirective(FingerMotion.LATCH, 2)
    h.tick(3)
    assert np.allclose(h.out.cmd.q_h, np.linspace(0.0, 0.5, 20))
    assert h.out.fingers_done == 2


def test_grasp_script_closes_only_after_the_wrist_has_arrived():
    h = Harness()
    h.tick()
    h.fing = FingerDirective(FingerMotion.PRESHAPE, 2)
    h.tick(20)
    assert h.out.fingers_done == 2 and np.allclose(h.q, h.plan.q_pre, atol=1e-6)
    h.authority = Authority.POLICY
    h.wrist = WristDirective(WristMotion.GRASP, 2)
    h.fing = FingerDirective(FingerMotion.GRASP, 3)
    h.tick(5)
    assert np.allclose(h.out.cmd.q_h, h.plan.q_pre)          # still approaching
    assert h.out.cmd.source == Authority.POLICY
    h.tick(80)
    assert np.allclose(h.arm_p, h.plan.p_grasp, atol=0.01)
    assert np.allclose(h.out.cmd.q_h, h.plan.q_close, atol=1e-6)


def test_closing_speed_follows_the_force_class():
    rates = {}
    for cls in (ForceClass.GENTLE, ForceClass.FIRM):
        h = Harness()
        h.plan.force_class = cls
        h.arm_p = h.plan.p_grasp.copy()
        h.tick()
        h.fing = FingerDirective(FingerMotion.PRESHAPE, 2)
        h.tick(20)
        h.authority = Authority.POLICY
        h.wrist = WristDirective(WristMotion.GRASP, 2)
        h.fing = FingerDirective(FingerMotion.GRASP, 3)
        h.tick(3)
        q0 = h.out.cmd.q_h.copy()
        h.tick(5)
        rates[cls] = float(np.max(np.abs(h.out.cmd.q_h - q0))) / (5 * TICK)
    assert rates[ForceClass.GENTLE] == pytest.approx(0.4, rel=0.05)
    assert rates[ForceClass.FIRM] == pytest.approx(0.8, rel=0.05)


def test_a_dead_policy_commander_sends_nothing():
    h = Harness()
    h.tick()
    h.authority = Authority.POLICY
    h.wrist = WristDirective(WristMotion.GRASP, 2)
    h.fing = FingerDirective(FingerMotion.GRASP, 2)
    h.tick(3)
    h.c.policy_dead_from = h.t
    h.tick(2)
    assert h.out.cmd is None
