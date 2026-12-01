"""Unit tests of the 25 Hz sequencer (handctl.sequencer.sequencer). Pure logic, no MuJoCo.

A small rig plays the commander, the regulator and the arm: it echoes the seq of every directive that
finishes, moves the wrist to MOVE goals, lifts 4 mm per tick in LIFT, delivers SUPPORT_CONTACT during a
GUARDED motion, closes the fingers on a GRASP directive and opens them on OPEN.
"""
from __future__ import annotations

import copy

import numpy as np
import pytest

from handctl.params import SequencerParams
from handctl.sequencer.sequencer import Sequencer
from handctl.types import (
    ArmFeedback, Authority, AuthorityPolicy, ContactKind, Event, EventKind, FingerMode, FingerMotion,
    FingerState, ForceClass, FsmState, GainProfile, GraspPlan, Phase, Role, SceneState, SeqInputs, Support,
    WristMotion,
)

EK = EventKind
CENTROID = np.array([0.30, 0.0, 0.40])
HCL = np.array(SequencerParams().hand_center_local)
P_NEAR = CENTROID - HCL + np.array([0.0, 0.0, 0.05])      # wrist pose with the hand centre 5 cm above the object
Z_GRASP = float(P_NEAR[2])
ROLES = (Role.FORCE, Role.FORCE, Role.FORCE, Role.ANCHOR, Role.PASSIVE)
WEIGHT = 0.2 * 9.81


def make_plan(cls=ForceClass.FIRM, **kw) -> GraspPlan:
    q = np.zeros(20)
    d = dict(
        taxonomy_id="t", q_open=q, q_pre=q, q_ref=q, q_close=q, finger_mask=np.ones(5, bool), roles=ROLES,
        fingertip_grasp=False, palm_involved=False, require_thumb=True, min_confirmed_others=2,
        force_class=cls, force_target=np.ones(5), m_hat=0.2, mu_hat=0.5,
        authority_policy=AuthorityPolicy.PER_FINGER,
        p_pregrasp=np.array([0.20, 0.0, 0.55]), p_grasp=np.array([0.29, 0.035, 0.565]), R_grasp=np.eye(3),
        approach_dir=np.array([1.0, 0.0, 0.0]),
        p_preplace=np.array([0.0, 0.30, 0.65]),
        place_support=Support(xy=np.array([0.0, 0.30]), z=0.40, name="place"),
        pick_support=Support(xy=np.array([0.30, 0.0]), z=0.40, name="pick"),
        object_place_xyz=np.array([0.0, 0.30, 0.45]), retreat_dist=0.10,
    )
    d.update(kw)
    return GraspPlan(**d)


def make_scene() -> SceneState:
    rng = np.random.default_rng(0)
    v = rng.normal(size=(200, 3))
    v = 0.03 * v / np.linalg.norm(v, axis=1, keepdims=True)
    return SceneState(stamp=0.0, points=CENTROID + v, support_z=0.40, centroid=CENTROID.copy())


class FakePlanner:
    def __init__(self, plans):
        self.plans = plans
        self.calls = []

    def plan(self, scene, candidate):
        self.calls.append(candidate)
        return self.plans.get(candidate)


class FakePerception:
    def __init__(self, scene):
        self.scenes = [scene]          # successive capture results; the last one repeats
        self.captures = 0
        self.empty = False
        self.lifted = None             # answer to "did the object rise with the hand": True / False / None
        self.lift_asks = []
        self.in_place = True

    def object_lifted(self, min_rise):
        self.lift_asks.append(min_rise)
        if isinstance(self.lifted, list):                  # successive answers; the last one repeats
            return self.lifted.pop(0) if len(self.lifted) > 1 else self.lifted[0]
        return self.lifted

    def capture(self, now):
        self.captures += 1
        i = min(self.captures - 1, len(self.scenes) - 1)
        return self.scenes[i]

    def hand_empty(self):
        return self.empty

    def object_in_place(self, xyz, tol):
        return self.in_place


def ev(kind, finger=None):
    return Event(kind, 0.0, finger)


class Rig:
    def __init__(self, cls=ForceClass.FIRM, plans=None, **pkw):
        self.params = SequencerParams(**pkw)
        self.plan = make_plan(cls)
        self.perc = FakePerception(make_scene())
        self.planner = FakePlanner({0: self.plan, 1: self.plan, 2: self.plan} if plans is None else plans)
        self.seq = Sequencer(self.params, self.planner, self.perc)
        self.n = 0
        self.p = np.array([0.0, 0.0, 0.7])
        self.fingers = [FingerState() for _ in range(5)]
        self.base_load = 0.4
        self.weight = WEIGHT             # what the object really weighs [N]
        self.temp = 25.0
        self.ready = True
        self.fault = False
        self.w_done = -1
        self.f_done = -1
        self.pending = []
        self.ps = None
        self.z0 = None
        self.guard_seq_done = -1
        # behaviour switches
        self.auto_grasp = True
        self.grasp_kind = ContactKind.OBJECT
        self.at_limit = False
        self.auto_release = True
        self.contact_on_guarded = True
        self.guarded_done_no_contact = False
        self.carry_scale = 1.0           # the object hangs on the hand only from this force scale on
        self.force_carry = None          # None = automatic, True / False = override

    # ---- plant
    def carrying(self):
        if self.force_carry is not None:
            return self.force_carry
        return (self.ps is not None and self.ps.scale >= self.carry_scale - 1e-9
                and any(f.state == FsmState.REGULATE for f in self.fingers)
                and self.z0 is not None and self.p[2] > self.z0 + 0.005)

    def load(self):
        return self.base_load + (self.weight if self.carrying() else 0.0)

    def skip(self, seconds):
        self.n += int(round(seconds / 0.04))

    def step(self, events=(), **over):
        for k, v in over.items():
            setattr(self, k, v)
        now = self.n * 0.04
        self.n += 1
        evs = [e if isinstance(e, Event) else ev(e) for e in events] + self.pending
        self.pending = []
        inp = SeqInputs(
            now=now, fingers=[copy.copy(f) for f in self.fingers], events=evs,
            arm=ArmFeedback(stamp=now, p=self.p.copy(), R=np.eye(3), v=np.zeros(3),
                            f_ext=np.array([0.0, 0.0, -self.load()]), fault=self.fault),
            wrist_done=self.w_done, fingers_done=self.f_done, gamma_ff_plan=1.3, temp_max=self.temp,
            hand_ready=self.ready)
        ps = self.seq.tick(inp)
        self.ps = ps
        self._react(ps)
        return ps

    def _react(self, ps):
        if ps.phase == Phase.P5_SECURE and self.z0 is None:
            self.z0 = float(self.p[2])
        w, f = ps.wrist, ps.fingers
        if w.motion == WristMotion.MOVE:
            self.p = np.array(w.p_goal, float)
            self.w_done = w.seq
        elif w.motion in (WristMotion.HOLD, WristMotion.STOP):
            self.w_done = w.seq
        elif w.motion == WristMotion.LIFT:
            self.p = self.p + np.array([0.0, 0.0, 0.004])
        elif w.motion == WristMotion.GRASP:
            self.p = P_NEAR.copy()
        elif w.motion == WristMotion.GUARDED:
            if self.contact_on_guarded and w.seq != self.guard_seq_done:
                self.guard_seq_done = w.seq
                self.p = np.array(w.p_goal, float) + np.array([0.0, 0.0, self.params.place_overrun])
                self.pending.append(ev(EK.SUPPORT_CONTACT))
            elif self.guarded_done_no_contact:
                self.w_done = w.seq
        if f.motion in (FingerMotion.PRESHAPE, FingerMotion.OPEN, FingerMotion.LATCH):
            self.f_done = f.seq
        if f.motion == FingerMotion.GRASP and self.auto_grasp:
            for i, fs in enumerate(self.fingers):
                if ROLES[i] != Role.PASSIVE:
                    fs.state, fs.kind, fs.at_setpoint, fs.at_limit = (
                        FsmState.REGULATE, self.grasp_kind, True, self.at_limit)
        if f.motion == FingerMotion.OPEN and self.auto_release:
            self.release_all()

    def release_all(self):
        for fs in self.fingers:
            fs.state, fs.kind, fs.lost = FsmState.MONITOR, ContactKind.NONE, False
            fs.at_setpoint = fs.at_limit = False

    # ---- driving
    def run(self, until, max_ticks=900, **kw):
        ps = None
        for _ in range(max_ticks):
            ps = self.step(**kw)
            if until(ps):
                return ps
        raise AssertionError(f"not reached; last {ps.phase} {ps.sub}; log tail {self.seq.log[-6:]}")

    def goto(self, phase, sub="", **kw):
        return self.run(lambda ps: ps.phase == phase and (not sub or ps.sub == sub), **kw)


def finger_motions(ps):
    return ps.wrist.motion, ps.fingers.motion


# ============================================================================ 1. nominal run


def test_nominal_run_directives_and_modes():
    rig = Rig()
    seen = {}
    order = []
    ps = None
    for _ in range(800):
        ps = rig.step()
        key = (ps.phase, ps.sub)
        if key not in seen:
            seen[key] = ps
            order.append(key)
        if ps.phase == Phase.DONE:
            break
    assert ps.phase == Phase.DONE
    P = Phase
    assert order == [
        (P.P0_READY, ""), (P.P1_PERCEIVE, ""), (P.P2_PLAN, ""), (P.P3_REACH, ""), (P.P4_GRASP, ""),
        (P.P5_SECURE, "P5a"), (P.P5_SECURE, "P5b"), (P.P5_SECURE, "P5c"), (P.P6_LIFT, ""), (P.P7_CARRY, ""),
        (P.P8_PLACE, ""), (P.P9_RELEASE, ""), (P.P10_RETREAT, ""), (P.DONE, "")]
    W, F, M, G, A = WristMotion, FingerMotion, FingerMode, GainProfile, Authority
    table = {
        (P.P0_READY, ""): (W.HOLD, F.OPEN, M.LIMIT, G.LOW, A.SCRIPT, A.SCRIPT),
        (P.P1_PERCEIVE, ""): (W.HOLD, F.OPEN, M.LIMIT, G.LOW, A.SCRIPT, A.SCRIPT),
        (P.P2_PLAN, ""): (W.HOLD, F.OPEN, M.LIMIT, G.LOW, A.SCRIPT, A.SCRIPT),
        (P.P3_REACH, ""): (W.MOVE, F.PRESHAPE, M.LIMIT, G.LOW, A.SCRIPT, A.SCRIPT),
        (P.P4_GRASP, ""): (W.GRASP, F.GRASP, M.LIMIT, G.OPERATE, A.POLICY, A.POLICY),
        (P.P5_SECURE, "P5a"): (W.HOLD, F.LATCH, M.HOLD_FORCE, G.OPERATE, A.SCRIPT, A.SCRIPT),
        (P.P5_SECURE, "P5b"): (W.MOVE, F.LATCH, M.HOLD_FORCE, G.OPERATE, A.SCRIPT, A.SCRIPT),
        (P.P5_SECURE, "P5c"): (W.HOLD, F.LATCH, M.HOLD_FORCE, G.OPERATE, A.SCRIPT, A.SCRIPT),
        (P.P6_LIFT, ""): (W.LIFT, F.LATCH, M.HOLD_FORCE, G.OPERATE, A.SCRIPT, A.SCRIPT),
        (P.P7_CARRY, ""): (W.MOVE, F.LATCH, M.HOLD_FORCE, G.OPERATE, A.SCRIPT, A.SCRIPT),
        (P.P8_PLACE, ""): (W.GUARDED, F.LATCH, M.HOLD_FORCE, G.OPERATE, A.SCRIPT, A.SCRIPT),
        (P.P9_RELEASE, ""): (W.HOLD, F.OPEN, M.HOLD_FORCE, G.OPERATE, A.HOLD, A.SCRIPT),
        (P.P10_RETREAT, ""): (W.MOVE, F.OPEN, M.LIMIT, G.LOW, A.SCRIPT, A.SCRIPT),
        (P.DONE, ""): (W.HOLD, F.OPEN, M.LIMIT, G.LOW, A.SCRIPT, A.SCRIPT),
    }
    for key, (w, f, m, g, aw, af) in table.items():
        s = seen[key]
        assert s.wrist.motion == w and s.fingers.motion == f, key
        # P9 mode is per finger (HOLD_FORCE only for fingers not yet in MONITOR): checked in its own test
        if key[0] != P.P9_RELEASE:
            assert s.mode == (m,) * 5, key
        assert s.gain_profile == g, key
        assert (s.wrist_authority, s.finger_authority) == (aw, af), key
    plan = rig.plan
    assert seen[(P.P1_PERCEIVE, "")].plan is None and seen[(P.P3_REACH, "")].plan is plan
    assert seen[(P.P1_PERCEIVE, "")].role == (Role.PASSIVE,) * 5
    assert seen[(P.P4_GRASP, "")].role == ROLES
    assert seen[(P.P4_GRASP, "")].force_class == ForceClass.FIRM
    # P3 goal
    w3 = seen[(P.P3_REACH, "")].wrist
    assert np.allclose(w3.p_goal, plan.p_pregrasp) and np.allclose(w3.R_goal, plan.R_grasp)
    assert (w3.v_max, w3.a_max) == (rig.params.v_reach, rig.params.a_reach)
    # P5b: test lift from the pose at P5 entry
    w5 = seen[(P.P5_SECURE, "P5b")].wrist
    assert np.allclose(w5.p_goal, P_NEAR + [0, 0, rig.params.test_lift])
    assert w5.v_max == rig.params.test_lift_speed
    # P7 / P8
    w7 = seen[(P.P7_CARRY, "")]
    assert np.allclose(w7.wrist.p_goal, plan.p_preplace)
    assert w7.wrist.v_max == rig.params.v_carry and w7.wrist.a_max == rig.params.a_carry[ForceClass.FIRM]
    assert w7.gamma_ff == 1.3
    assert seen[(P.P8_PLACE, "")].gamma_ff == 1.0
    z_comp = plan.place_support.z + (Z_GRASP - plan.pick_support.z)
    w8 = seen[(P.P8_PLACE, "")].wrist
    assert np.allclose(w8.p_goal, [0.0, 0.30, z_comp - rig.params.place_overrun])
    assert w8.v_max == rig.params.v_place
    # P10: retreat from the wrist position at P9
    w10 = seen[(P.P10_RETREAT, "")].wrist
    p9 = np.array([0.0, 0.30, z_comp - rig.params.place_overrun + rig.params.place_overrun])
    assert np.allclose(w10.p_goal, p9 - plan.approach_dir * plan.retreat_dist)
    assert w10.v_max == rig.params.v_retreat
    # the log has one entry per transition
    assert (rig.seq.log[0][1]).startswith("P0_READY -> P1_PERCEIVE")
    assert any(t == "P4_GRASP -> P5_SECURE/P5a" for _, t in rig.seq.log)
    assert rig.seq.lifted is False
    # DONE is terminal
    for _ in range(5):
        ps = rig.step()
        assert ps.phase == Phase.DONE and ps.wrist.motion == WristMotion.HOLD and ps.fingers.motion == FingerMotion.OPEN


def test_directive_seq_increments_only_on_new_motion():
    rig = Rig()
    last_w = last_f = None
    for _ in range(300):
        ps = rig.step()
        if last_w is not None:
            if ps.wrist.seq == last_w.seq:
                assert ps.wrist.motion == last_w.motion
                assert np.array_equal(np.asarray(ps.wrist.p_goal), np.asarray(last_w.p_goal)) or last_w.p_goal is None
            else:
                assert ps.wrist.seq > last_w.seq
            if ps.fingers.seq == last_f.seq:
                assert ps.fingers.motion == last_f.motion
            else:
                assert ps.fingers.seq > last_f.seq
        last_w, last_f = ps.wrist, ps.fingers
        if ps.phase == Phase.P7_CARRY:
            break
    assert last_w.seq >= 3


# ============================================================================ 2. P4 timeout, retries


def test_p4_timeout_recover_retry_replan_exhausted():
    rig = Rig(t_p4=1.0)
    rig.auto_grasp = False
    p4_entries = 0
    cands = []
    ps = rig.goto(Phase.P4_GRASP)
    assert rig.seq.retries_used == 0 and rig.seq.candidate == 0
    for attempt in range(4):
        # P4 times out -> RECOVER; nothing is gripping and nothing is lifted -> R0 decides R3 at once
        ps = rig.goto(Phase.RECOVER, "R3")
        # the wrist was driven by the P4 commander: it is stopped first, then the back-off starts
        assert ps.wrist.motion == WristMotion.STOP
        ps = rig.run(lambda p: p.wrist.motion == WristMotion.MOVE)
        assert ps.sub == "R3" and ps.fingers.motion == FingerMotion.OPEN
        assert np.allclose(ps.wrist.p_goal, rig.plan.p_pregrasp)
        if attempt < 3:
            rig.run(lambda p: p.phase == Phase.P1_PERCEIVE)
            cands.append((rig.seq.retries_used, rig.seq.replans_used, rig.seq.candidate))
            rig.goto(Phase.P4_GRASP)
        else:
            ps = rig.run(lambda p: p.phase == Phase.SAFE)
    assert cands == [(1, 0, 0), (1, 1, 1), (1, 2, 2)]
    assert ps.phase == Phase.SAFE and rig.seq.safe_reason == "exhausted"
    assert rig.planner.calls == [0, 0, 1, 2]
    assert any("RECOVER/R0" in t for _, t in rig.seq.log)
    rig.run(lambda p: p.sub == "S4")
    assert rig.seq.operator_call


# ============================================================================ 3. self contact


def test_self_contact_never_satisfies_grasp_ok():
    rig = Rig()
    rig.grasp_kind = ContactKind.SELF
    rig.goto(Phase.P4_GRASP)
    for _ in range(60):
        ps = rig.step()
        assert ps.phase == Phase.P4_GRASP
    # a lost or PASSIVE finger does not count either; object contact does
    rig.grasp_kind = ContactKind.OBJECT
    for fs in rig.fingers:
        fs.kind = ContactKind.OBJECT
    rig.fingers[0].lost = True
    for _ in range(20):
        assert rig.step().phase == Phase.P4_GRASP
    rig.fingers[0].lost = False
    rig.fingers[4].state, rig.fingers[4].kind = FsmState.REGULATE, ContactKind.OBJECT   # PASSIVE finger
    ps = rig.run(lambda p: p.phase != Phase.P4_GRASP, max_ticks=20)
    assert ps.phase == Phase.P5_SECURE


def test_thumb_not_required_counts_as_other():
    rig = Rig()
    rig.plan.require_thumb = False
    rig.plan.min_confirmed_others = 2
    rig.auto_grasp = False
    rig.goto(Phase.P4_GRASP)
    for i in (0, 1):
        rig.fingers[i].state, rig.fingers[i].kind = FsmState.REGULATE, ContactKind.OBJECT
    ps = rig.run(lambda p: p.phase != Phase.P4_GRASP, max_ticks=25)
    assert ps.phase == Phase.P5_SECURE


# ============================================================================ 4./5. P5 ladder


def test_ladder_first_rung_fails_second_passes():
    rig = Rig()
    rig.carry_scale = 1.5
    rig.goto(Phase.P5_SECURE, "P5a")
    assert rig.seq.scale == 1.0 and rig.seq.rung == 1
    ps = rig.goto(Phase.P5_SECURE, "P5d")
    assert ps.wrist.motion == WristMotion.MOVE and ps.wrist.p_goal[2] == pytest.approx(Z_GRASP)
    assert rig.seq.lifted is True
    ps = rig.run(lambda p: p.sub == "P5a" and rig.seq.rung == 2)
    assert ps.scale == pytest.approx(1.5) and rig.seq.lifted is False
    ps = rig.goto(Phase.P6_LIFT)
    assert ps.scale == pytest.approx(1.5) and rig.seq.rung == 2 and rig.seq.lifted is True
    # the P5 timer was not restarted: one timer for both rungs
    texts = [t for _, t in rig.seq.log]
    assert "P5_SECURE/P5d -> P5_SECURE/P5a" in texts and "P5_SECURE/P5c -> P6_LIFT" in texts


def test_ladder_scale_is_capped_for_class():
    rig = Rig(cls=ForceClass.POWER)
    rig.carry_scale = 99
    rig.goto(Phase.P5_SECURE, "P5a")
    scales = []
    rig.run(lambda p: scales.append(p.scale) or p.phase == Phase.RECOVER)
    assert max(scales) == pytest.approx(min(1.5 * 1.5, rig.params.max_scale[ForceClass.POWER]))
    assert rig.seq.rung == 3                      # POWER has three rungs


def test_p5_at_limit_on_failed_rung_recovers_and_releases_in_place():
    rig = Rig()
    rig.carry_scale = 99          # the load never rises
    rig.at_limit = True
    rig.goto(Phase.P5_SECURE, "P5d")
    ps = rig.goto(Phase.RECOVER)
    # fingers still in REGULATE and not lifted -> R2 (release in place)
    assert ps.sub == "R2" and rig.seq.lifted is False
    assert ps.wrist.motion == WristMotion.HOLD and ps.fingers.motion == FingerMotion.OPEN
    assert ps.release == (True, True, True, True, False)
    assert rig.seq.scale == 1.0                   # no second rung was tried
    ps = rig.goto(Phase.RECOVER, "R3")
    assert np.allclose(ps.wrist.p_goal, rig.plan.p_pregrasp)


def test_p5_contact_shift_fails_the_rung():
    rig = Rig()
    rig.carry_scale = 1.0
    rig.goto(Phase.P5_SECURE, "P5b")
    rig.step(events=[ev(EK.CONTACT_SHIFT, 1)])
    ps = rig.goto(Phase.P5_SECURE, "P5d")
    assert rig.seq.lifted is True
    ps = rig.run(lambda p: p.sub == "P5a")
    assert ps.scale == pytest.approx(1.5)


def test_p5a_waits_for_force_fingers_but_not_anchor():
    rig = Rig()
    rig.auto_grasp = False
    rig.goto(Phase.P4_GRASP)
    for i in range(4):
        rig.fingers[i].state, rig.fingers[i].kind = FsmState.REGULATE, ContactKind.OBJECT
        rig.fingers[i].at_setpoint = False
    rig.fingers[3].at_setpoint = False                        # the ANCHOR never gets there
    rig.run(lambda p: p.phase == Phase.P5_SECURE)
    for _ in range(10):
        assert rig.step().sub == "P5a"
    for i in (0, 1, 2):
        rig.fingers[i].at_setpoint = True
    ps = rig.run(lambda p: p.sub != "P5a", max_ticks=5)
    assert ps.sub == "P5b"


def test_p5a_gives_up_after_settle_max():
    rig = Rig()
    rig.auto_grasp = False
    rig.goto(Phase.P4_GRASP)
    for i in range(4):
        rig.fingers[i].state, rig.fingers[i].kind = FsmState.REGULATE, ContactKind.OBJECT
        rig.fingers[i].at_setpoint = False
    t0 = rig.n
    rig.run(lambda p: p.phase == Phase.P5_SECURE)
    t_enter = rig.n
    rig.run(lambda p: p.sub == "P5b")
    assert (rig.n - t_enter) * 0.04 == pytest.approx(rig.params.settle_max, abs=0.1)


# ============================================================================ 6. lost during carry


def _to_p7(rig):
    rig.goto(Phase.P7_CARRY)
    return rig.ps


def test_lost_in_carry_sets_down_then_releases_then_backs_off():
    rig = Rig()
    _to_p7(rig)
    rig.fingers[0].lost = True                      # thumb lost: grasp_ok false
    ps = rig.step()
    assert ps.phase == Phase.RECOVER and ps.sub == "R1" and rig.seq.lifted is True
    seen = {}
    r1_ticks = []
    while not (ps.phase == Phase.RECOVER and ps.sub == "R3"):
        if ps.sub == "R1":
            r1_ticks.append(ps)
            assert ps.fingers.motion == FingerMotion.LATCH and ps.mode == (FingerMode.HOLD_FORCE,) * 5
        seen.setdefault(ps.sub, ps)
        ps = rig.step()
    # R1: first the move (reduced acceleration, above the nearest support, current height), then guarded
    moves = [p for p in r1_ticks if p.wrist.motion == WristMotion.MOVE]
    guarded = [p for p in r1_ticks if p.wrist.motion == WristMotion.GUARDED]
    assert moves and guarded
    assert moves[0].wrist.a_max == pytest.approx(rig.params.setdown_accel_scale * rig.params.a_carry[ForceClass.FIRM])
    assert np.allclose(moves[0].wrist.p_goal[:2], rig.plan.place_support.xy)
    z_comp = 0.40 + (Z_GRASP - 0.40)
    assert guarded[0].wrist.p_goal[2] == pytest.approx(z_comp - rig.params.place_overrun)
    assert guarded[0].wrist.v_max == rig.params.v_place
    assert moves[0].gamma_ff == 1.3                  # travelling part of R1 carries gamma_ff
    assert guarded[0].gamma_ff == 1.0
    assert "R2" in seen and seen["R2"].fingers.motion == FingerMotion.OPEN
    assert seen["R2"].wrist.motion == WristMotion.HOLD
    assert rig.seq.lifted is False
    assert ps.fingers.motion == FingerMotion.OPEN and np.allclose(ps.wrist.p_goal, rig.plan.p_pregrasp)
    rig.goto(Phase.P1_PERCEIVE)
    assert rig.seq.retries_used == 1 and rig.seq.scale == 1.0 and rig.seq.rung == 1


def test_all_fingers_lost_while_lifted_never_opens_in_the_air():
    for state in (FsmState.REGULATE, FsmState.MONITOR):
        rig = Rig()
        _to_p7(rig)
        rig.auto_release = False
        for fs in rig.fingers:
            fs.lost = True
            fs.state = state
        ps = rig.step()
        assert ps.phase == Phase.RECOVER and ps.sub == "R1"
        while ps.sub in ("R0", "R1"):
            assert ps.fingers.motion != FingerMotion.OPEN
            ps = rig.step()
        assert rig.seq.lifted is False                 # only after SUPPORT_CONTACT
        assert ps.sub == "R2"


def test_r1_without_support_contact_goes_safe_no_support():
    rig = Rig()
    _to_p7(rig)
    rig.contact_on_guarded = False
    rig.fingers[0].lost = True
    rig.step()
    ps = rig.run(lambda p: p.phase == Phase.SAFE)
    assert rig.seq.safe_reason == "no support"
    rig.guarded_done_no_contact = False
    ps = rig.run(lambda p: p.sub == "S3")
    assert rig.seq.operator_call is True


def test_r1_timer_goes_safe_no_support():
    rig = Rig(t_setdown=1.0)
    _to_p7(rig)
    rig.contact_on_guarded = False
    rig.fingers[0].lost = True
    rig.step()
    rig.run(lambda p: p.phase == Phase.SAFE, max_ticks=100)
    assert rig.seq.safe_reason == "no support"


# ============================================================================ 7. P8 without support


def test_p8_without_support_contact_safe_no_support_then_hold_then_stopped():
    rig = Rig()
    rig.contact_on_guarded = False
    rig.guarded_done_no_contact = True              # the arm stops at the end without touching anything
    rig.goto(Phase.P8_PLACE)
    ps = rig.step()
    assert ps.phase == Phase.SAFE and rig.seq.safe_reason == "no support"
    assert ps.sub == "S0" and ps.wrist.motion == WristMotion.STOP
    assert rig.seq.operator_call is False
    ps = rig.step()
    assert ps.sub == "S3" and rig.seq.operator_call is True       # set-down already failed once
    assert ps.fingers.motion == FingerMotion.LATCH and ps.mode == (FingerMode.HOLD_FORCE,) * 5
    assert ps.wrist.motion == WristMotion.HOLD
    for _ in range(20):
        ps = rig.step()
        assert ps.sub == "S3"
    rig.skip(rig.params.t_hold_max)
    ps = rig.step()
    # lower the wrist (grip kept) to 20 mm above the computed support height
    z_comp = 0.40 + (Z_GRASP - 0.40)
    assert ps.sub == "S3" and ps.wrist.motion == WristMotion.MOVE
    assert ps.wrist.p_goal[2] == pytest.approx(z_comp + rig.params.hold_clearance)
    assert ps.fingers.motion == FingerMotion.LATCH
    ps = rig.run(lambda p: p.sub == "S4")
    assert ps.wrist.motion == WristMotion.HOLD and ps.fingers.motion == FingerMotion.LATCH
    assert ps.mode == (FingerMode.HOLD_FORCE,) * 5 and rig.seq.operator_call
    for _ in range(30):
        ps = rig.step()
        assert ps.phase == Phase.SAFE and ps.sub == "S4"


def test_s3_leaves_at_once_on_thermal_urgent_or_hot_joint():
    for how in ("event", "temp"):
        rig = Rig()
        rig.contact_on_guarded = False
        rig.guarded_done_no_contact = True
        rig.goto(Phase.SAFE, "S3")
        for _ in range(5):
            assert rig.step().sub == "S3"
        if how == "event":
            rig.step(events=[ev(EK.THERMAL_URGENT)])
        else:
            rig.step(temp=85.0)
        ps = rig.run(lambda p: p.sub == "S4", max_ticks=10)
        assert ps.sub == "S4"


def test_s3_without_lowering_when_support_not_below():
    rig = Rig()
    rig.contact_on_guarded = False
    rig.guarded_done_no_contact = True
    rig.goto(Phase.SAFE, "S3")
    rig.p = np.array([0.0, 0.30, 0.50])               # already below z_computed + clearance
    rig.skip(rig.params.t_hold_max)
    ps = rig.step()
    assert ps.sub == "S4"


# ============================================================================ 8. CMD_DEAD


def test_cmd_dead_in_carry_safe_command_set_down_release_stopped():
    rig = Rig()
    _to_p7(rig)
    ps = rig.step(events=[ev(EK.CMD_DEAD)])
    assert ps.phase == Phase.SAFE and ps.sub == "S0" and rig.seq.safe_reason == "command"
    assert ps.wrist.motion == WristMotion.STOP
    ps = rig.step()
    assert ps.sub == "S1"
    while ps.sub == "S1":
        assert ps.fingers.motion == FingerMotion.LATCH
        ps = rig.step(events=[ev(EK.CMD_DEAD)])                 # a second CMD_DEAD changes nothing
        assert rig.seq.safe_reason == "command"
    assert ps.sub == "S2" and ps.fingers.motion == FingerMotion.OPEN and ps.wrist.motion == WristMotion.HOLD
    assert rig.seq.lifted is False and ps.release[0] is True
    ps = rig.run(lambda p: p.sub == "S4")
    assert rig.seq.operator_call is True
    assert sum("-> SAFE/S0" in t for _, t in rig.seq.log) == 1
    for _ in range(10):
        assert rig.step().sub == "S4"


def test_cmd_dead_before_holding_goes_straight_to_stopped():
    rig = Rig()
    rig.goto(Phase.P3_REACH)
    ps = rig.step(events=[ev(EK.CMD_DEAD)])
    assert ps.phase == Phase.SAFE
    ps = rig.run(lambda p: p.sub == "S4", max_ticks=5)
    assert rig.seq.safe_reason == "command" and rig.seq.operator_call


def test_s2_timer_ends_in_stopped():
    rig = Rig()
    _to_p7(rig)
    rig.auto_release = False                      # the fingers never let go
    rig.step(events=[ev(EK.CMD_DEAD)])
    rig.goto(Phase.SAFE, "S2")
    rig.skip(rig.params.t_release + 0.1)
    ps = rig.step()
    assert ps.sub == "S4"


# ============================================================================ 9. FAULT


def _reach(rig, where):
    if where == "P0":
        rig.step()
    elif where == "P4":
        rig.goto(Phase.P4_GRASP)
    elif where == "P7":
        _to_p7(rig)
    elif where == "R1":
        _to_p7(rig)
        rig.fingers[0].lost = True
        rig.goto(Phase.RECOVER, "R1")
    elif where == "S1":
        _to_p7(rig)
        rig.step(events=[ev(EK.CMD_DEAD)])
        rig.goto(Phase.SAFE, "S1")
    elif where == "S4":
        rig.goto(Phase.P3_REACH)
        rig.step(events=[ev(EK.CMD_DEAD)])
        rig.goto(Phase.SAFE, "S4")


@pytest.mark.parametrize("where", ["P0", "P4", "P7", "R1", "S1", "S4"])
@pytest.mark.parametrize("how", ["FAULT", "ESTOP", "ARM_FAULT", "arm.fault"])
def test_fault_goes_to_estop_from_anywhere(where, how):
    rig = Rig()
    _reach(rig, where)
    if how == "arm.fault":
        ps = rig.step(fault=True)
    else:
        ps = rig.step(events=[ev(EK[how])])
    assert ps.phase == Phase.ESTOP and rig.seq.operator_call is True
    assert ps.wrist.motion == WristMotion.STOP and ps.fingers.motion == FingerMotion.LATCH
    rig.fault = False
    for _ in range(10):
        ps = rig.step(events=[ev(EK.SUPPORT_CONTACT)])
        assert ps.phase == Phase.ESTOP
    rig.seq.operator_ack()
    assert rig.seq.phase == Phase.P0_READY and rig.seq.operator_call is False
    assert (rig.seq.retries_used, rig.seq.replans_used, rig.seq.candidate) == (0, 0, 0)
    assert rig.seq.lifted is False and rig.seq.safe_reason is None
    ps = rig.step()
    assert ps.phase == Phase.P0_READY and ps.fingers.motion == FingerMotion.OPEN


def test_operator_ack_from_s4_only():
    rig = Rig()
    rig.goto(Phase.P3_REACH)
    rig.seq.operator_ack()                           # ignored: not in S4 / ESTOP
    assert rig.seq.phase == Phase.P3_REACH
    rig.step(events=[ev(EK.CMD_DEAD)])
    rig.goto(Phase.SAFE, "S4")
    rig.seq.operator_ack()
    assert rig.seq.phase == Phase.P0_READY and rig.seq.sub == ""
    ps = rig.run(lambda p: p.phase == Phase.P1_PERCEIVE, max_ticks=10)


# ============================================================================ 10. thermal


def test_hot_at_end_of_p3_goes_safe_without_grasping():
    rig = Rig()
    rig.temp = 82.0
    ps = rig.run(lambda p: p.phase in (Phase.P4_GRASP, Phase.SAFE))
    assert ps.phase == Phase.SAFE and rig.seq.safe_reason == "thermal"
    rig.run(lambda p: p.sub == "S4", max_ticks=10)
    assert not any("P4_GRASP" in t for _, t in rig.seq.log)


def test_hot_in_p5c_lowers_then_safe_thermal_and_releases():
    rig = Rig()
    rig.goto(Phase.P5_SECURE, "P5c")
    rig.temp = 82.0
    ps = rig.step()
    seen_p5d = False
    while ps.phase == Phase.P5_SECURE:
        seen_p5d |= ps.sub == "P5d"
        ps = rig.step()
    assert seen_p5d and ps.phase == Phase.SAFE and rig.seq.safe_reason == "thermal"
    assert not any("P6_LIFT" in t for _, t in rig.seq.log)
    assert rig.seq.lifted is False
    ps = rig.run(lambda p: p.sub in ("S2", "S4"))
    assert ps.sub == "S2" and ps.fingers.motion == FingerMotion.OPEN       # on its support: release in place


def test_thermal_urgent_only_matters_when_maybe_holding():
    rig = Rig()
    rig.goto(Phase.P3_REACH)
    ps = rig.step(events=[ev(EK.THERMAL_URGENT)])
    assert ps.phase in (Phase.P3_REACH, Phase.P4_GRASP)         # nothing held: no SAFE
    rig2 = Rig()
    _to_p7(rig2)
    ps = rig2.step(events=[ev(EK.THERMAL_URGENT)])
    assert ps.phase == Phase.SAFE and rig2.seq.safe_reason == "thermal"
    ps = rig2.step()
    assert ps.sub == "S1"                           # lifted: set down on the nearest known support


def test_thermal_warn_in_p7_redirects_to_nearest_support():
    rig = Rig()
    _to_p7(rig)
    seq_before = rig.ps.wrist.seq
    rig.p = np.array([0.28, 0.02, 0.665])           # near the pick support
    ps = rig.step(events=[ev(EK.THERMAL_WARN)])
    assert ps.phase == Phase.P7_CARRY and ps.wrist.seq > seq_before
    assert np.allclose(ps.wrist.p_goal[:2], rig.plan.pick_support.xy)
    assert ps.wrist.p_goal[2] == pytest.approx(0.665)
    ps = rig.goto(Phase.P8_PLACE)
    z_comp = 0.40 + (Z_GRASP - 0.40)
    assert np.allclose(ps.wrist.p_goal, [0.30, 0.0, z_comp - rig.params.place_overrun])
    assert rig.plan.place_support.name == "place"       # the plan itself is not modified


# ============================================================================ 11. contact in P3 / P10


def test_contact_confirmed_in_p3_goes_safe_contact():
    rig = Rig()
    rig.goto(Phase.P3_REACH)
    ps = rig.step(events=[ev(EK.CONTACT_CONFIRMED, 2)])
    assert ps.phase == Phase.SAFE and rig.seq.safe_reason == "contact" and ps.wrist.motion == WristMotion.STOP


def test_contact_confirmed_in_p10_goes_safe_contact():
    rig = Rig()
    rig.goto(Phase.P10_RETREAT)
    ps = rig.step(events=[ev(EK.CONTACT_CONFIRMED, 2)])
    assert ps.phase == Phase.SAFE and rig.seq.safe_reason == "contact"


def test_contact_confirmed_elsewhere_is_ignored():
    rig = Rig()
    rig.goto(Phase.P4_GRASP)
    ps = rig.step(events=[ev(EK.CONTACT_CONFIRMED, 2)])
    assert ps.phase == Phase.P4_GRASP


# ============================================================================ 12. release flags


def test_release_flags_only_for_regulating_fingers_and_p9_ends_when_all_monitor():
    rig = Rig()
    rig.auto_release = False
    ps = rig.goto(Phase.P9_RELEASE)
    assert ps.release == (True, True, True, True, False)           # finger 4 is PASSIVE and in MONITOR
    assert ps.mode == (FingerMode.HOLD_FORCE,) * 4 + (FingerMode.LIMIT,)
    assert ps.wrist_authority == Authority.HOLD
    for i in (0, 2):
        rig.fingers[i].state = FsmState.RETURN
    ps = rig.step()
    assert ps.release == (False, True, False, True, False)
    assert ps.mode[0] == FingerMode.HOLD_FORCE and ps.mode[1] == FingerMode.HOLD_FORCE   # RETURN: not yet MONITOR
    rig.fingers[0].state = FsmState.MONITOR
    ps = rig.step()
    assert ps.phase == Phase.P9_RELEASE and ps.mode[0] == FingerMode.LIMIT and ps.release[0] is False
    for i in (1, 2):
        rig.fingers[i].state = FsmState.MONITOR
        ps = rig.step()
        assert ps.phase == Phase.P9_RELEASE               # finger 3 is still in REGULATE
    assert ps.release == (False, False, False, True, False)
    rig.fingers[3].state = FsmState.MONITOR
    ps = rig.step()
    assert ps.phase == Phase.P10_RETREAT and rig.seq.lifted is False
    assert ps.release == (False,) * 5 and ps.gain_profile == GainProfile.LOW


def test_p9_timer_expiry_goes_safe_timeout():
    rig = Rig()
    rig.auto_release = False
    rig.goto(Phase.P9_RELEASE)
    rig.skip(rig.params.t_p9 + 0.1)
    ps = rig.step()
    assert ps.phase == Phase.SAFE and rig.seq.safe_reason == "timeout"


# ============================================================================ 13. R0 decisions


def test_r0_empty_confirmed_but_finger_in_regulate_goes_to_release_not_backoff():
    rig = Rig()
    _to_p7(rig)
    rig.force_carry = False                         # the load estimate says empty ...
    rig.perc.empty = True                           # ... and vision too
    rig.fingers[0].lost = True                      # grasp_ok false; fingers still in REGULATE
    rig.auto_release = False
    ps = rig.step()
    assert ps.phase == Phase.RECOVER and ps.sub == "R2"
    assert ps.fingers.motion == FingerMotion.OPEN and ps.release[1] is True


def test_r0_lifted_without_regulating_finger_and_not_empty_sets_down():
    rig = Rig()
    _to_p7(rig)
    rig.release_all()
    rig.fingers[0].lost = True
    ps = rig.step()
    assert ps.phase == Phase.RECOVER and ps.sub == "R1"


def test_r0_lifted_and_proven_empty_goes_to_backoff():
    rig = Rig()
    _to_p7(rig)
    rig.release_all()
    rig.force_carry = False
    rig.perc.empty = True
    rig.fingers[0].lost = True
    # all fingers are in MONITOR (so grasp_ok is false) and the hand is proven empty
    ps = rig.step()
    assert ps.phase == Phase.RECOVER and ps.sub == "R3"


def test_r0_vision_unknown_is_not_empty():
    rig = Rig()
    _to_p7(rig)
    rig.release_all()
    rig.force_carry = False
    rig.perc.empty = None
    ps = rig.step()
    assert ps.phase == Phase.RECOVER and ps.sub == "R1"


# ============================================================================ further guards and exits


def test_p0_waits_for_ready_and_fingers_done():
    rig = Rig()
    rig.ready = False
    rig.auto_release = False
    for _ in range(10):
        assert rig.step().phase == Phase.P0_READY
    rig.ready = True
    rig.fingers[2].state = FsmState.REGULATE
    for _ in range(5):
        assert rig.step().phase == Phase.P0_READY
    rig.fingers[2].state = FsmState.MONITOR
    ps = rig.step()
    assert ps.phase == Phase.P1_PERCEIVE


def test_p0_timeout_safe_timeout():
    rig = Rig()
    rig.ready = False
    rig.step()
    rig.skip(rig.params.t_p0 + 0.1)
    ps = rig.step()
    assert ps.phase == Phase.SAFE and rig.seq.safe_reason == "timeout"


def test_p1_retries_then_perception_failure():
    rig = Rig()
    rig.perc.scenes = [None]
    ps = rig.run(lambda p: p.phase == Phase.SAFE)
    assert rig.seq.safe_reason == "perception" and rig.perc.captures == rig.params.p1_tries


def test_p1_succeeds_on_a_later_try():
    rig = Rig()
    rig.perc.scenes = [None, None, make_scene()]
    rig.goto(Phase.P2_PLAN)
    assert rig.perc.captures == 3 and rig.seq.scene is not None


def test_p1_time_limit():
    rig = Rig(p1_tries=1000)
    rig.perc.scenes = [None]
    rig.run(lambda p: p.phase == Phase.SAFE, max_ticks=100)
    assert rig.seq.safe_reason == "perception"


def test_p2_no_plan_safe():
    rig = Rig(plans={})
    rig.run(lambda p: p.phase == Phase.SAFE)
    assert rig.seq.safe_reason == "no plan" and rig.seq.plan is None


def test_p3_timeout():
    rig = Rig()
    rig.goto(Phase.P3_REACH)
    rig.w_done = -1
    rig.skip(rig.params.t_p3 + 0.1)
    # the arm never arrives: stop echoing
    ps = rig.step()
    assert ps.phase == Phase.SAFE and rig.seq.safe_reason == "timeout"


def test_p6_grace_and_loss_recovers():
    rig = Rig()
    rig.goto(Phase.P6_LIFT)
    rig.fingers[0].lost = True                       # grasp_ok false from the start of the lift
    n = 0
    ps = rig.ps
    while ps.phase == Phase.P6_LIFT:
        ps = rig.step()
        n += 1
        assert n < 30
    assert ps.phase == Phase.RECOVER
    assert n == rig.params.lift_grace_ticks + 1       # not before 15 ticks have elapsed


def test_p6_contact_shift_recovers_and_rise_ends_lift():
    rig = Rig()
    rig.goto(Phase.P6_LIFT)
    ps = rig.step(events=[ev(EK.CONTACT_SHIFT, 1)])
    assert ps.phase == Phase.RECOVER
    rig2 = Rig()
    rig2.goto(Phase.P6_LIFT)
    n = 0
    while rig2.ps.phase == Phase.P6_LIFT:
        rig2.step()
        n += 1
    ps = rig2.ps
    assert ps.phase == Phase.P7_CARRY and ps.wrist.motion == WristMotion.MOVE
    assert n == 25                  # the lift ended on the measured rise: 25 ticks of 4 mm = 0.10 m
    texts = [t for _, t in rig2.seq.log]
    assert "P6_LIFT -> P7_CARRY" in texts


def test_p6_hold_issued_when_lift_ends():
    rig = Rig()
    rig.goto(Phase.P6_LIFT)
    lift_seq = rig.ps.wrist.seq
    seqs = set()
    while rig.ps.phase == Phase.P6_LIFT:
        seqs.add((rig.ps.wrist.motion, rig.ps.wrist.seq))
        rig.step()
    # P7 started on the tick the lift ended: its MOVE has a newer seq than the LIFT
    assert rig.ps.wrist.seq > lift_seq


def test_p7_contact_shift_recovers():
    rig = Rig()
    _to_p7(rig)
    ps = rig.step(events=[ev(EK.CONTACT_SHIFT, 1)])
    assert ps.phase == Phase.RECOVER and ps.sub == "R1"


def test_p7_timer_expiry_recovers_and_p8_timer_goes_safe():
    rig = Rig()
    _to_p7(rig)
    rig.skip(rig.params.t_p7 + 0.1)
    ps = rig.step()
    assert ps.phase == Phase.RECOVER
    rig2 = Rig()
    rig2.goto(Phase.P8_PLACE)
    rig2.contact_on_guarded = False
    rig2.skip(rig2.params.t_p8 + 0.1)
    ps = rig2.step()
    assert ps.phase == Phase.SAFE and rig2.seq.safe_reason == "timeout"


def test_p8_waits_support_settle_before_release():
    rig = Rig()
    ps = rig.goto(Phase.P8_PLACE)
    ps = rig.step()                                  # SUPPORT_CONTACT delivered on this tick
    assert ps.phase == Phase.P8_PLACE and ps.wrist.motion == WristMotion.HOLD and rig.seq.lifted is False
    n = 0
    while ps.phase == Phase.P8_PLACE:
        ps = rig.step()
        n += 1
    assert n * 0.04 == pytest.approx(rig.params.support_settle, abs=0.05)
    assert ps.phase == Phase.P9_RELEASE


def test_p10_object_not_in_place_or_unverified():
    for value, reason in ((False, "not in place"), (None, "unverified")):
        rig = Rig()
        rig.perc.in_place = value
        ps = rig.run(lambda p: p.phase in (Phase.DONE, Phase.SAFE))
        assert ps.phase == Phase.SAFE and rig.seq.safe_reason == reason


def test_p4_load_baseline_is_taken_on_entry():
    rig = Rig()
    rig.base_load = 0.9
    rig.goto(Phase.P7_CARRY)                          # the load at P4 entry was 0.9 N (empty hand)
    rig.force_carry = False                           # now the load is back to that value
    rig.perc.empty = True
    rig.fingers[0].lost = True
    ps = rig.step()
    assert ps.sub == "R2"                            # proven empty (load == load at P4) but fingers still gripping


# ----------------------------------------------------------------------------- retry after a drop (finding of M1)

def test_retry_after_a_drop_in_the_carry_starts_one_rung_higher():
    """A grasp that passed the test lift and was still lost in the lift or the carry is not retried at the same
    force: the next attempt starts the ladder one rung up (capped by the class)."""
    rig = Rig()
    _to_p7(rig)
    rig.fingers[0].lost = True
    rig.step()
    rig.goto(Phase.P1_PERCEIVE)
    assert rig.seq.retries_used == 1
    rig.goto(Phase.P5_SECURE, "P5a")
    assert rig.seq.scale == pytest.approx(rig.params.ladder_factor)
    assert rig.step().scale == pytest.approx(rig.params.ladder_factor)



# ----------------------------------------------------------------------------- findings of the code review (M1)

def test_weight_gone_during_the_carry_is_a_lost_object_even_if_no_finger_reports_it():
    """After a slip the pads close on each other and stay loaded: no LOST comes. The arm load tells."""
    rig = Rig()
    _to_p7(rig)
    rig.force_carry = False                         # the object is gone, the fingers still report REGULATE

    def carry_tick():                               # the rig finishes a MOVE at once; keep this one in progress
        rig.w_done = -1
        return rig.step()
    for _ in range(4):
        assert carry_tick().phase == Phase.P7_CARRY # shorter than drop_time: nothing yet
    ps = carry_tick()
    assert ps.phase == Phase.RECOVER
    assert "load lost" in rig.seq.log[-2][1] or "load lost" in rig.seq.log[-1][1]
    assert ps.sub == "R1"                           # lifted and vision does not say "empty": set down first


def test_a_short_dip_of_the_load_does_not_abort_the_carry():
    rig = Rig()
    _to_p7(rig)
    rig.force_carry = False
    for _ in range(3):
        rig.w_done = -1
        assert rig.step().phase == Phase.P7_CARRY
    rig.force_carry = None
    for _ in range(8):
        rig.w_done = -1
        assert rig.step().phase == Phase.P7_CARRY


def test_weight_gone_during_the_lift_is_a_lost_object():
    rig = Rig()
    rig.goto(Phase.P6_LIFT)
    rig.force_carry = False
    rig.run(lambda p: p.phase == Phase.RECOVER, max_ticks=rig.params.lift_grace_ticks + 12)
    assert any("load lost" in s for _, s in rig.seq.log)


def test_measured_weight_raises_the_force_before_the_lift():
    """B.7: the test lift reads the weight; if the planned force sum is below SF m g / (2 mu), scale goes up."""
    rig = Rig()
    rig.plan.mu_hat = 0.3                           # needs 1.5 * 1.962 / 0.6 = 4.9 N, planned 3 x 1 N
    ps = rig.goto(Phase.P6_LIFT)
    need = rig.params.safety_factor * WEIGHT / (2 * 0.3) / 3.0
    assert ps.scale == pytest.approx(need, rel=1e-6)
    assert any("P5_SECURE/P5e" in s for _, s in rig.seq.log)   # settled again at the new force before lifting


def test_weight_beyond_the_class_limit_fails_the_rung_and_goes_straight_to_a_new_plan():
    rig = Rig()
    rig.plan.mu_hat = 0.2                           # needs 7.4 N: scale 2.45 > FIRM limit 2.0
    rig.goto(Phase.RECOVER)
    assert any("no margin" in s for _, s in rig.seq.log)
    rig.goto(Phase.P1_PERCEIVE)
    assert rig.seq.replans_used == 1 and rig.seq.retries_used == 0 and rig.seq.candidate == 1


def test_back_off_waits_until_every_finger_has_let_go():
    rig = Rig()
    rig.auto_grasp = False
    rig.auto_release = False
    rig.goto(Phase.P4_GRASP)
    rig.fingers[1].state = FsmState.DETECT          # stalled on the object when P4 runs out
    ps = rig.run(lambda p: p.phase == Phase.RECOVER and p.sub == "R3")
    rig.fingers[1].state = FsmState.REGULATE        # ... and it confirms during the back-off
    rig.fingers[1].kind = ContactKind.OBJECT
    for _ in range(5):
        ps = rig.step()
        assert ps.phase == Phase.RECOVER and ps.sub == "R3"
        assert ps.release[1] is True                # the script wants the hand open: the finger is released
        assert ps.wrist.motion != WristMotion.MOVE  # no backing off with a finger on the object
    rig.fingers[1].state = FsmState.MONITOR
    rig.goto(Phase.P1_PERCEIVE, max_ticks=10)


# ----------------------------------------------------------------------------- objects too light for the arm's load estimate

def light_rig():
    """An object of 7 g (a grape): its weight is below what the arm's force estimate resolves."""
    rig = Rig()
    rig.plan.m_hat = 0.007
    rig.force_carry = False                         # the load never changes measurably
    rig.perc.lifted = True                          # ... but vision sees the object rise with the hand
    rig.perc.empty = False
    return rig


def test_a_light_object_passes_the_test_lift_when_vision_sees_it_rise():
    rig = light_rig()
    rig.goto(Phase.P7_CARRY)
    assert rig.perc.lift_asks and rig.perc.lift_asks[0] == pytest.approx(0.5 * rig.params.test_lift)
    for _ in range(12):                             # no "load lost" although the load shows nothing
        rig.w_done = -1
        assert rig.step().phase == Phase.P7_CARRY


def test_a_light_object_that_stays_on_the_table_fails_the_test_lift():
    """Review C1: a finger still touches it and it is right under the hand, but it did not rise. Near the hand
    is not carried."""
    rig = light_rig()
    rig.perc.lifted = False
    rig.perc.empty = False
    rig.goto(Phase.P5_SECURE, "P5d")
    assert not any("-> P6_LIFT" in s for _, s in rig.seq.log)


def test_the_arm_decides_what_it_can_weigh_not_the_announced_weight():
    """Review C2: announced as 7 g, but the arm feels a full weight. Then the load is used: the test lift passes
    on it with vision silent, and losing the object in the carry is seen by the load."""
    rig = Rig()
    rig.plan.m_hat = 0.007
    rig.perc.lifted = None
    rig.perc.empty = None
    rig.goto(Phase.P7_CARRY)
    rig.force_carry = False                         # dropped
    for _ in range(20):
        rig.w_done = -1
        ps = rig.step()
        if ps.phase == Phase.RECOVER:
            break
    assert ps.phase == Phase.RECOVER and any("load lost" in s for _, s in rig.seq.log)


def test_an_object_lighter_than_announced_is_carried_on_vision_without_more_force():
    """The other direction: announced 200 g, the arm feels nothing, vision sees it rise. It is carried as a light
    object at the planned force (no rung of the ladder), and vision watches it in the carry."""
    rig = Rig()
    rig.force_carry = False
    rig.perc.lifted = True
    rig.goto(Phase.P7_CARRY)
    assert rig.seq.scale == pytest.approx(1.0) and not any("P5d" in s for _, s in rig.seq.log)
    rig.perc.empty = True
    for _ in range(14):
        rig.w_done = -1
        ps = rig.step()
        if ps.phase == Phase.RECOVER:
            break
    assert ps.phase == Phase.RECOVER and any("seen empty" in s for _, s in rig.seq.log)


def test_an_announced_weight_that_is_not_felt_and_not_seen_fails_the_test_lift_as_before():
    """Vision silent, the load shows nothing for an object that should weigh 2 N: the grasp did not hold."""
    rig = Rig()
    rig.force_carry = False
    rig.perc.lifted = None
    rig.goto(Phase.P5_SECURE, "P5d")
    assert not any("-> P6_LIFT" in s for _, s in rig.seq.log)


def test_no_answer_from_vision_at_the_test_lift_of_a_light_object_is_not_a_force_problem():
    """Review I3: the camera cannot tell (the hand hides a grape). That is not "no margin": no rung is climbed,
    no re-plan is spent. The hand waits vision_wait, then stops with a reason of its own."""
    rig = light_rig()
    rig.perc.lifted = None
    rig.goto(Phase.P5_SECURE, "P5c")
    for _ in range(12):                             # 0.48 s: watch time over, still waiting for an answer
        rig.step()
    assert (rig.ps.phase, rig.ps.sub) == (Phase.P5_SECURE, "P5c")
    ps = rig.run(lambda ps: ps.phase != Phase.P5_SECURE)
    assert ps.phase == Phase.SAFE and rig.seq.safe_reason == "cannot see the object"
    assert rig.seq.scale == pytest.approx(1.0) and not any("P5d" in s for _, s in rig.seq.log)
    assert not any("no margin" in s for _, s in rig.seq.log)


def test_a_late_answer_from_vision_at_the_test_lift_is_used():
    rig = light_rig()
    rig.perc.lifted = None
    rig.goto(Phase.P5_SECURE, "P5c")
    for _ in range(12):
        ps = rig.step()
        assert (ps.phase, ps.sub) == (Phase.P5_SECURE, "P5c")
    rig.perc.lifted = True
    rig.goto(Phase.P6_LIFT)


def test_running_out_of_grasps_says_what_went_wrong_before():
    """Review I2: "no plan" alone hides why the attempts failed."""
    rig = light_rig()
    rig.perc.lifted = False                         # never rises: the ladder runs out, then the candidates
    ps = rig.run(lambda ps: ps.phase == Phase.SAFE, max_ticks=3000)
    assert rig.seq.safe_reason in ("no plan", "exhausted")          # the reason keeps its short name ...
    last = [s for _, s in rig.seq.log if "SAFE/S0" in s][-1]
    assert "after" in last and "no margin" in last                  # ... and the log line says what came before
    assert rig.seq.failures and all(f == "no margin" for f in rig.seq.failures)


def test_a_light_object_seen_missing_in_the_carry_is_a_lost_object():
    rig = light_rig()
    rig.goto(Phase.P7_CARRY)
    rig.perc.empty = True
    for _ in range(12):
        rig.w_done = -1
        ps = rig.step()
        if ps.phase == Phase.RECOVER:
            break
    assert ps.phase == Phase.RECOVER
    assert any("seen empty" in s for _, s in rig.seq.log)


def test_an_unknown_vision_answer_does_not_abort_a_light_carry():
    rig = light_rig()
    rig.goto(Phase.P7_CARRY)
    rig.perc.empty = None                           # the camera cannot tell
    for _ in range(12):
        rig.w_done = -1
        assert rig.step().phase == Phase.P7_CARRY


def test_the_lift_keeps_to_the_acceleration_limit_of_the_force_class():
    """B.8: the class limits how hard the held object is accelerated. The lift is the first motion with the object
    in the hand, so the limit starts there, not only in the carry."""
    for cls in (ForceClass.GENTLE, ForceClass.FIRM):
        rig = Rig(cls=cls)
        ps = rig.goto(Phase.P6_LIFT)
        assert ps.wrist.motion == WristMotion.LIFT
        assert ps.wrist.a_max == rig.params.a_carry[cls]


# ----------------------------------------------------------------------------- second review of the light-object path

def carry_steps(rig, n):
    ps = None
    for _ in range(n):
        rig.w_done = -1                              # the carry is still under way
        ps = rig.step()
        if ps.phase != Phase.P7_CARRY:
            break
    return ps


def test_a_silent_look_in_the_carry_does_not_wipe_out_an_empty_one():
    """Second review: with a third of the looks unanswered, "two empty looks in a row" took 0.7 s on average and
    a late drop was missed. No answer is not "it is there"."""
    rig = light_rig()
    rig.goto(Phase.P7_CARRY)
    ps = None
    for answer in (True, None, True):                # one look every 5 ticks
        rig.perc.empty = answer
        ps = carry_steps(rig, 5)
    assert ps.phase == Phase.RECOVER and any("seen empty" in s for _, s in rig.seq.log)


def test_a_light_object_is_looked_for_once_more_before_it_is_put_down():
    """Second review: dropped in the last moments of the carry, between two looks: the hand went on to "place"
    a grape that was lying under it. The put-down starts only after a look that sees the object."""
    rig = light_rig()
    rig.goto(Phase.P7_CARRY)
    rig.perc.empty = True                            # it is gone ...
    ps = rig.step()                                  # ... and the carry ends on this very tick (the rig finishes MOVEs)
    for _ in range(12):
        if ps.phase != Phase.P7_CARRY:
            break
        ps = rig.step()
    assert ps.phase == Phase.RECOVER and not any("-> P8_PLACE" in s for _, s in rig.seq.log)


def test_an_unanswered_last_look_does_not_hold_the_carry_forever():
    rig = light_rig()
    rig.goto(Phase.P7_CARRY)
    rig.perc.empty = None
    ps = rig.run(lambda ps: ps.phase != Phase.P7_CARRY, max_ticks=80)
    assert ps.phase == Phase.P8_PLACE                # cannot tell: it goes on and puts down what it holds


def test_the_test_lift_waits_for_vision_also_when_the_object_was_announced_heavy():
    """Second review: announced 200 g, the arm feels nothing, the camera is silent for a moment: that is not yet
    "the grasp did not hold"."""
    rig = Rig()
    rig.force_carry = False
    rig.perc.lifted = None
    rig.goto(Phase.P5_SECURE, "P5c")
    for _ in range(12):
        ps = rig.step()
        assert (ps.phase, ps.sub) == (Phase.P5_SECURE, "P5c")
    rig.perc.lifted = True
    rig.goto(Phase.P6_LIFT)


def test_did_it_rise_is_decided_by_the_majority_of_three_looks():
    """Second review: one look with 3 mm of noise against a 5 mm threshold is wrong one time in twenty."""
    rig = light_rig()
    rig.perc.lifted = [True, False, False]           # one wrong look
    rig.goto(Phase.P5_SECURE, "P5d")
    assert not any("-> P6_LIFT" in s for _, s in rig.seq.log)
    rig = light_rig()
    rig.perc.lifted = [False, True, True]
    rig.goto(Phase.P6_LIFT)
    assert not any("P5d" in s for _, s in rig.seq.log)


def test_the_load_watch_uses_the_weight_that_was_measured():
    """Second review: announced 300 g, really 0.42 N. The carried weight is "missing" against the announced one on
    every tick, although the object is in the hand."""
    rig = Rig()
    rig.plan.m_hat = 0.3
    rig.weight = 0.42
    rig.perc.lifted = True
    rig.perc.empty = False
    rig.goto(Phase.P7_CARRY)
    assert carry_steps(rig, 20).phase == Phase.P7_CARRY
    assert not any("load lost" in s for _, s in rig.seq.log)


def test_a_weight_the_arm_can_barely_feel_is_confirmed_by_vision():
    """Second review: between 0.3 and 0.4 N the test lift passed on the load alone and the carry was then watched
    by nothing that had seen the object rise."""
    rig = Rig()
    rig.plan.m_hat = 0.02
    rig.weight = 0.35
    rig.perc.lifted = False
    rig.goto(Phase.P5_SECURE, "P5d")
    assert not any("-> P6_LIFT" in s for _, s in rig.seq.log)
