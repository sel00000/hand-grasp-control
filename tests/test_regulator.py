"""Regulator behaviour on the pure-python plant (tests/rig.py). Spec: docs/design.md B.3-B.9, C.3."""
import numpy as np
import pytest

from handctl.types import EventKind, FingerMode, ForceClass, FsmState, ContactKind, Role, fsl, INDEX, THUMB, MIDDLE
from rig import FakeHand, Rig, make_plan, KP

IDX = fsl(INDEX)
Q_REF_INDEX = np.zeros(20)
Q_REF_INDEX[IDX] = [0.8, 0.0, 0.8, 0.5]
U = Q_REF_INDEX[IDX] / np.linalg.norm(Q_REF_INDEX[IDX])
K_U = KP * float(U @ U)                    # effective stiffness along u (= KP)
TAU_REF = 1.0 * 0.1                        # FIRM 1 N x lever 0.1 m
D_STAR = TAU_REF / K_U                     # offset along u that gives the target torque


def tau_app(rig, finger=INDEX):
    return rig.out.fingers[finger].tau_app


def index_rig(force_class=ForceClass.FIRM, wall=0.5, **kw):
    rig = Rig(make_plan(Q_REF_INDEX, force_class=force_class, **kw))
    if wall is not None:
        rig.hand.wall[IDX] = np.where(U > 0, wall * Q_REF_INDEX[IDX], np.inf)
    return rig


def close_until_regulate(rig, t=2.5):
    rig.run(t, q_goal=1.3 * Q_REF_INDEX)
    assert rig.out.fingers[INDEX].state == FsmState.REGULATE
    return rig


# ----------------------------------------------------------------------------- force cap (B.3)

def test_free_closing_raises_no_contact():
    rig = index_rig(wall=None)
    rig.run(2.0, q_goal=Q_REF_INDEX)
    assert rig.kinds() == []
    assert all(f.state == FsmState.MONITOR for f in rig.out.fingers)
    assert np.allclose(rig.hand.q[IDX], Q_REF_INDEX[IDX], atol=0.03)


def test_cap_bounds_static_torque_against_a_wall():
    rig = index_rig()
    rig.run(3.0, q_goal=1.3 * Q_REF_INDEX)
    # in LIMIT mode the commander keeps pushing; the applied closing torque stops at cap_ratio x target
    assert tau_app(rig) == pytest.approx(2.0 * TAU_REF, rel=0.08)
    assert np.all(np.abs(rig.hand.tau_drive[IDX]) <= 2.0 * TAU_REF + 1e-6)


def test_gentle_cap_is_lower_than_firm():
    firm = index_rig(ForceClass.FIRM)
    gentle = index_rig(ForceClass.GENTLE)
    firm.run(3.0, q_goal=1.3 * Q_REF_INDEX)
    gentle.run(3.0, q_goal=1.3 * Q_REF_INDEX)
    assert tau_app(gentle) < 0.6 * tau_app(firm)


def test_cap_never_limits_opening():
    rig = index_rig()
    rig.run(3.0, q_goal=1.3 * Q_REF_INDEX)
    rig.run(0.004, q_goal=np.zeros(20), rate=1e3)          # commander jumps to fully open
    q_d = rig.out.cmd.q_d[IDX]
    assert np.allclose(q_d[U > 0], 0.0, atol=1e-9)          # sent as is on the opening side


# ----------------------------------------------------------------------------- detection (B.5)

def test_contact_is_confirmed_shortly_after_the_finger_stalls():
    rig = index_rig()
    rig.run(3.0, q_goal=1.3 * Q_REF_INDEX)
    kinds = rig.kinds(INDEX)
    assert kinds[:2] == [EventKind.CONTACT_ONSET, EventKind.CONTACT_CONFIRMED]
    t_hit = next(t for t, _, q, _ in rig.hist if q[IDX][0] >= rig.hand.wall[IDX][0] - 1e-3)
    t_conf = next(e.stamp for e in rig.events if e.kind == EventKind.CONTACT_CONFIRMED)
    assert 0.2 <= t_conf - t_hit <= 0.45
    assert rig.out.fingers[INDEX].state == FsmState.REGULATE
    assert rig.out.fingers[INDEX].mode == FingerMode.LIMIT
    assert all(rig.out.fingers[i].state == FsmState.MONITOR for i in range(5) if i != INDEX)


def test_closing_far_past_the_reference_is_self_contact():
    rig = index_rig(wall=None)
    far = Q_REF_INDEX.copy()
    far[IDX] = Q_REF_INDEX[IDX] + 0.9 * U
    rig.hand.wall[IDX] = np.where(U > 0, far[IDX], np.inf)
    rig.run(4.0, q_goal=far + 0.5 * np.concatenate([np.zeros(4), U, np.zeros(12)]))
    assert rig.out.fingers[INDEX].state == FsmState.REGULATE
    assert rig.out.fingers[INDEX].kind == ContactKind.SELF


# ----------------------------------------------------------------------------- hand-over and hold (B.6)

def test_handover_to_hold_is_bumpless():
    rig = close_until_regulate(index_rig())
    q_d_before, tau_before = rig.out.cmd.q_d.copy(), tau_app(rig)
    rig.mode[INDEX] = FingerMode.HOLD_FORCE
    rig.q_h = rig.out.cmd.q_d.copy()                         # script latches what was being sent
    rig.tick()
    assert np.max(np.abs(rig.out.cmd.q_d - q_d_before)) < 2e-3
    assert tau_app(rig) > 0.95 * tau_before


def test_hold_force_settles_on_the_target_torque():
    rig = close_until_regulate(index_rig())
    rig.mode[INDEX] = FingerMode.HOLD_FORCE
    rig.q_h = rig.out.cmd.q_d.copy()
    rig.run(3.0)
    f = rig.out.fingers[INDEX]
    assert f.target == pytest.approx(TAU_REF, rel=1e-6)
    assert abs(f.y - TAU_REF) <= 0.11 * TAU_REF
    assert f.at_setpoint and not f.at_limit and not f.lost
    assert f.D == pytest.approx(D_STAR, rel=0.2)


def test_hold_raises_a_force_that_starts_below_target():
    rig = index_rig()
    rig.run(1.3, q_goal=1.3 * Q_REF_INDEX)                   # stop the script soon after contact
    rig.run(1.0)
    assert rig.out.fingers[INDEX].state == FsmState.REGULATE
    rig.mode[INDEX] = FingerMode.HOLD_FORCE
    rig.q_h = rig.out.cmd.q_d.copy()
    start = tau_app(rig)
    rig.run(3.0)
    assert start < 0.8 * TAU_REF or abs(tau_app(rig) - TAU_REF) <= 0.11 * TAU_REF
    assert abs(tau_app(rig) - TAU_REF) <= 0.11 * TAU_REF


def test_scale_is_a_feedforward_that_returns_exactly():
    rig = close_until_regulate(index_rig())
    rig.mode[INDEX] = FingerMode.HOLD_FORCE
    rig.q_h = rig.out.cmd.q_d.copy()
    rig.run(3.0)
    d1 = rig.out.fingers[INDEX].D
    rig.scale = 1.5
    rig.tick()
    assert rig.out.fingers[INDEX].D == pytest.approx(1.5 * d1, rel=1e-3)
    rig.run(1.5)
    assert abs(tau_app(rig) - 1.5 * TAU_REF) <= 0.11 * 1.5 * TAU_REF
    d15 = rig.out.fingers[INDEX].D
    rig.scale = 1.0
    rig.tick()
    assert rig.out.fingers[INDEX].D == pytest.approx(d15 / 1.5, rel=1e-3)


def test_passive_finger_is_never_put_on_a_force_target():
    roles = [Role.PASSIVE, Role.PASSIVE, Role.PASSIVE, Role.PASSIVE, Role.PASSIVE]
    rig = close_until_regulate(index_rig(roles=roles))
    rig.mode[INDEX] = FingerMode.HOLD_FORCE
    rig.q_h = rig.out.cmd.q_d.copy()
    q_d0 = rig.out.cmd.q_d.copy()
    rig.run(1.0)
    assert np.max(np.abs(rig.out.cmd.q_d - q_d0)) < 5e-3    # keeps the posture it was handed


def test_at_limit_when_the_class_cap_is_reached():
    rig = close_until_regulate(index_rig())
    rig.mode[INDEX] = FingerMode.HOLD_FORCE
    rig.q_h = rig.out.cmd.q_d.copy()
    rig.scale = 3.0                                          # asks for more than cap_ratio (2) allows
    rig.run(4.0)
    f = rig.out.fingers[INDEX]
    assert f.at_limit and not f.at_setpoint
    assert tau_app(rig) <= 2.0 * TAU_REF * 1.08


# ----------------------------------------------------------------------------- loss and release (B.5, B.9)

def test_lost_is_reported_once_and_the_finger_stops_at_its_offset():
    rig = close_until_regulate(index_rig())
    rig.mode[INDEX] = FingerMode.HOLD_FORCE
    rig.q_h = rig.out.cmd.q_d.copy()
    rig.run(3.0)
    q_hold = rig.hand.q[IDX].copy()
    d_hold = rig.out.fingers[INDEX].D
    rig.hand.wall[:] = np.inf                                # the object is gone
    rig.run(2.0)
    assert rig.kinds(INDEX).count(EventKind.LOST) == 1
    f = rig.out.fingers[INDEX]
    assert f.state == FsmState.REGULATE and f.lost
    travelled = float(U @ (rig.hand.q[IDX] - q_hold))
    assert travelled == pytest.approx(f.D, abs=0.03)         # spring: it closes by the held offset and stops
    # the loop may chase at dD_max only until the loss is declared (T_lost + T_rise), then D is frozen
    assert d_hold - 1e-9 <= f.D <= d_hold + 0.3 * 0.35
    d_after = [fs[INDEX].D for t, _, _, fs in rig.hist if t > rig.t - 1.0]
    assert max(d_after) - min(d_after) < 1e-9


def test_lost_clears_when_contact_returns():
    rig = close_until_regulate(index_rig())
    rig.mode[INDEX] = FingerMode.HOLD_FORCE
    rig.q_h = rig.out.cmd.q_d.copy()
    rig.run(3.0)
    wall = rig.hand.wall.copy()
    rig.hand.wall[:] = np.inf
    rig.run(1.0)
    assert rig.out.fingers[INDEX].lost
    rig.hand.wall[IDX] = np.where(U > 0, rig.hand.q[IDX] - 0.06, np.inf)   # something stops it again
    rig.run(3.0)
    assert EventKind.LOST_CLEARED in rig.kinds(INDEX)
    f = rig.out.fingers[INDEX]
    assert not f.lost and f.kind != ContactKind.SELF
    assert abs(f.y - TAU_REF) <= 0.11 * TAU_REF               # and the force is rebuilt
    assert wall is not None


def test_release_unloads_opens_and_rearms():
    rig = close_until_regulate(index_rig())
    rig.mode[INDEX] = FingerMode.HOLD_FORCE
    rig.q_h = rig.out.cmd.q_d.copy()
    rig.run(2.0)
    rig.q_h = np.zeros(20)                                   # script: fully open
    rig.release[INDEX] = True
    rig.tick()
    assert rig.out.fingers[INDEX].state == FsmState.RETURN
    rig.release[INDEX] = False
    t0 = rig.t
    while rig.out.fingers[INDEX].state != FsmState.MONITOR and rig.t - t0 < 6.0:
        rig.tick()
    assert rig.out.fingers[INDEX].state == FsmState.MONITOR
    assert EventKind.RELEASED in rig.kinds(INDEX)
    assert rig.t - t0 > 0.5                                  # not before the unloading time
    rig.run(1.0)
    assert np.allclose(rig.hand.q[IDX], 0.0, atol=0.05)
    n_before = rig.kinds(INDEX).count(EventKind.CONTACT_CONFIRMED)
    rig.run(3.0, q_goal=1.3 * Q_REF_INDEX)                   # the detector is armed again
    assert rig.kinds(INDEX).count(EventKind.CONTACT_CONFIRMED) == n_before + 1


def test_release_finishes_when_opening_is_blocked():
    rig = close_until_regulate(index_rig())
    rig.mode[INDEX] = FingerMode.HOLD_FORCE
    rig.q_h = rig.out.cmd.q_d.copy()
    rig.run(2.0)
    rig.q_h = np.full(20, -0.8)                              # an "open" target the finger cannot reach
    rig.q_h[IDX][1] = 0.0
    rig.release[INDEX] = True
    lo = rig.hand.q[IDX] - 0.15                              # opening-side stop 0.15 rad below
    for _ in range(int(6.0 / 0.002)):
        rig.tick()
        rig.release[INDEX] = False
        below = rig.hand.q[IDX] < lo
        rig.hand.q[IDX] = np.where(below, lo, rig.hand.q[IDX])
        rig.hand.dq[IDX] = np.where(below, 0.0, rig.hand.dq[IDX])
        if rig.out.fingers[INDEX].state == FsmState.MONITOR:
            break
    assert rig.out.fingers[INDEX].state == FsmState.MONITOR
    assert EventKind.RELEASED in rig.kinds(INDEX)


# ----------------------------------------------------------------------------- anchor (B.6)

def anchor_rig():
    q_ref = Q_REF_INDEX.copy()
    q_ref[fsl(THUMB)] = [0.8, 0.0, 0.8, 0.5]
    q_ref[fsl(MIDDLE)] = [0.8, 0.0, 0.8, 0.5]
    roles = [Role.ANCHOR, Role.FORCE, Role.FORCE, Role.PASSIVE, Role.PASSIVE]
    rig = Rig(make_plan(q_ref, roles=roles))
    for i in (THUMB, INDEX, MIDDLE):
        rig.hand.wall[fsl(i)] = np.where(U > 0, 0.5 * q_ref[fsl(i)], np.inf)
    return rig, q_ref


def test_anchor_offset_follows_the_sum_of_the_force_fingers():
    rig, q_ref = anchor_rig()
    rig.run(2.5, q_goal=1.3 * q_ref)
    assert all(rig.out.fingers[i].state == FsmState.REGULATE for i in (THUMB, INDEX, MIDDLE))
    for i in (THUMB, INDEX, MIDDLE):
        rig.mode[i] = FingerMode.HOLD_FORCE
    rig.q_h = rig.out.cmd.q_d.copy()
    rig.run(4.0)
    thumb = rig.out.fingers[THUMB]
    # two fingers at 1 N each -> the thumb pre-loads 2 N x lever / K
    assert thumb.D == pytest.approx(2.0 * D_STAR, rel=0.15)
    assert thumb.at_setpoint


def test_anchor_does_not_count_a_lost_finger():
    rig, q_ref = anchor_rig()
    rig.run(2.5, q_goal=1.3 * q_ref)
    for i in (THUMB, INDEX, MIDDLE):
        rig.mode[i] = FingerMode.HOLD_FORCE
    rig.q_h = rig.out.cmd.q_d.copy()
    rig.run(4.0)
    rig.hand.wall[fsl(MIDDLE)] = np.inf                      # the middle finger slips off
    rig.run(3.0)
    assert rig.out.fingers[MIDDLE].lost
    assert rig.out.fingers[THUMB].D == pytest.approx(1.0 * D_STAR, rel=0.2)


def test_anchor_cap_is_the_class_cap_until_it_holds():
    rig, q_ref = anchor_rig()
    rig.run(3.0, q_goal=1.3 * q_ref)                         # LIMIT mode: approach
    assert tau_app(rig, THUMB) <= 2.0 * TAU_REF * 1.08       # class cap, not 70 % of the joint caps


# ----------------------------------------------------------------------------- gains and limits (B.10)

def test_effort_limit_follows_the_cap_and_only_rises_while_holding():
    rig = index_rig()
    rig.run(0.1)
    lim_before = rig.hand.limit[IDX].copy()
    close_until_regulate(rig)
    rig.gain_profile = rig.gain_profile.__class__.LOW        # must be ignored while a finger is in REGULATE
    rig.run(0.5)
    assert np.all(rig.hand.limit[IDX] >= lim_before - 1e-9)
    assert np.allclose(rig.hand.kp, KP)


# ----------------------------------------------------------------------------- findings of the code review (M1)

def test_a_finger_held_at_its_limit_still_reports_the_loss():
    rig = close_until_regulate(index_rig())
    rig.mode[INDEX] = FingerMode.HOLD_FORCE
    rig.q_h = rig.out.cmd.q_d.copy()
    rig.scale = 3.0                                          # at_limit, never at_setpoint
    rig.run(4.0)
    assert rig.out.fingers[INDEX].at_limit and not rig.out.fingers[INDEX].at_setpoint
    rig.hand.wall[:] = np.inf
    rig.run(2.0)
    assert rig.kinds(INDEX).count(EventKind.LOST) == 1


def test_the_closing_direction_can_come_from_the_plan():
    plan = make_plan(Q_REF_INDEX)
    plan.u_close = np.zeros((5, 4))
    plan.u_close[INDEX] = [0.0, 0.0, 2.0, 0.0]               # press with the PIP only (not normalised on purpose)
    rig = Rig(plan)
    assert np.allclose(rig.reg.u[INDEX], [0.0, 0.0, 1.0, 0.0])
    rig.hand.wall[IDX] = [np.inf, np.inf, 0.4, np.inf]
    rig.run(3.0, q_goal=1.3 * Q_REF_INDEX)
    assert rig.out.fingers[INDEX].state == FsmState.REGULATE  # stalled along u although the MCP ran on freely


def test_contact_inside_the_object_region_counts_as_object_and_elsewhere_as_unknown():
    from scipy.spatial import ConvexHull
    from handctl.types import ArmFeedback, SceneState
    pts = np.random.default_rng(0).uniform(-0.02, 0.02, (60, 3))
    scene = SceneState(stamp=0.0, points=pts, support_z=0.0, centroid=np.zeros(3), hull_eq=ConvexHull(pts).equations)
    for wrist, expected in (((0.0, 0.0, 0.04), ContactKind.OBJECT), ((0.0, 0.0, 0.30), ContactKind.UNKNOWN)):
        rig = index_rig()
        rig.reg.set_scene(scene)
        arm = ArmFeedback(stamp=0.0, p=np.array(wrist), R=np.eye(3), v=np.zeros(3), f_ext=np.zeros(3))
        rig.arm = arm
        rig.run(3.0, q_goal=1.3 * Q_REF_INDEX)
        assert rig.out.fingers[INDEX].state == FsmState.REGULATE
        assert rig.out.fingers[INDEX].kind == expected


def test_the_effort_limit_does_not_fall_while_a_finger_holds():
    rig = close_until_regulate(index_rig())
    before = rig.hand.limit.copy()
    rig.plan.force_class = ForceClass.GENTLE                 # would lower the cap of the free fingers
    rig.run(0.3)
    assert np.all(rig.hand.limit >= before - 1e-9)
    rig.q_h = np.zeros(20)                                   # release, everything back to MONITOR
    rig.release[INDEX] = True
    rig.run(0.01)
    rig.release[INDEX] = False
    rig.run(4.0)
    assert rig.out.fingers[INDEX].state == FsmState.MONITOR
    assert np.any(rig.hand.limit < before - 1e-6)            # now it may follow the lower cap
