"""The whole stack on the MuJoCo backend: one nominal grasp-carry-place, and free motion without false
contacts. These run the simulator (about 20 s of wall time together)."""
import numpy as np
import pytest

from handctl.params import DEFAULT_HAND_XML
from handctl.tools.run_episode import GRASPS, build
from handctl.types import FsmState, Phase

pytestmark = pytest.mark.skipif(not DEFAULT_HAND_XML.exists() or not GRASPS.exists(),
                                reason="needs the hand model and configs/grasps_left.yaml")


def test_box_is_picked_carried_and_placed():
    runner, world = build("box", "FIRM")
    res = runner.run(40.0)
    names = [s for _, s in res.transitions]
    assert res.success, (res.phase, res.sub, res.safe_reason, names)
    for phase in ("P4_GRASP", "P5_SECURE/P5a", "P6_LIFT", "P7_CARRY", "P8_PLACE", "P9_RELEASE", "P10_RETREAT", "DONE"):
        assert any(s.endswith("-> " + phase) for s in names), phase
    assert not any("RECOVER" in s or "SAFE" in s for s in names)
    plan = runner.seq.plan
    assert np.linalg.norm(world.object_pos()[:2] - plan.object_place_xyz[:2]) < 0.03
    assert all(f.state == FsmState.MONITOR for f in runner.fingers)          # released and re-armed
    a = runner.arrays()
    carry = np.array([p.startswith("P7") for p in a["phase"]])
    assert a["obj"][carry, 2].min() > world.sp.table_height + 0.08           # carried in the air
    assert a["f_true"].max() < 4.0                                           # no squeezing beyond the caps


def test_no_contact_is_reported_while_the_hand_moves_in_free_space():
    runner, world = build("box", "FIRM")
    while world.time < 4.0 and runner.seq.phase != Phase.P4_GRASP:           # open, pre-shape, reach: no touching
        runner.tick()
    assert runner.seq.phase == Phase.P4_GRASP                                # reached and pre-shaped
    kinds = {e.kind.value for e in runner.events}
    assert not kinds & {"CONTACT_ONSET", "CONTACT_CONFIRMED"}


def test_vision_does_not_take_an_untouched_object_under_the_hand_for_a_held_one():
    """An object too light for the arm's load estimate is judged by vision (D-9). A stick that slipped out of the
    pinch lies on its rests right under the hand: near the hand is not in the hand."""
    runner, world = build("chopstick", "GENTLE")

    def gap():                                                               # stick to the middle of the hand
        arm = world.arm.read()
        return float(np.linalg.norm(world.object_pos() - (arm.p + arm.R @ np.array(runner.P.sequencer.hand_center_local))))

    rise = 0.5 * runner.P.sequencer.test_lift
    while world.time < 6.0 and not (runner.seq.phase == Phase.P4_GRASP and gap() < 0.06):
        runner.tick()
    assert runner.seq.phase == Phase.P4_GRASP and gap() < 0.06               # the open hand has come down around it
    assert runner.perception.object_lifted(rise) is False                    # near the hand, but it has not risen
    while world.time < 10.0 and not (runner.seq.phase == Phase.P5_SECURE and runner.seq.sub == "P5a"):
        runner.tick()
    assert float(world.finger_object_forces().sum()) > 0.1                   # pinched, still lying on its rests
    assert runner.perception.object_lifted(rise) is False                    # (review C1: touched is not lifted)
    while world.time < 10.0 and not (runner.seq.phase == Phase.P5_SECURE and runner.seq.sub == "P5c"):
        runner.tick()
    assert runner.seq.sub == "P5c"                                           # the test lift took it off its rests
    assert runner.perception.object_lifted(rise) is True
    assert runner.perception.hand_empty() is False                           # and it is with the hand


def test_a_grape_that_slips_out_at_the_test_lift_is_not_taken_into_the_lift():
    """At a friction of 0.5 the fingertip pinch cannot lift a grape from the table (the round tip ends touch it
    above its widest part). It must fail the test lift, not go on to lift an empty hand."""
    runner, world = build("grape", "GENTLE", mu=0.5)
    rest = world.object_pos()[2]
    while world.time < 30.0 and not runner.terminal():
        before = runner.seq.phase
        runner.tick()
        if runner.seq.phase == Phase.P6_LIFT and before != Phase.P6_LIFT:
            assert world.object_pos()[2] > rest + 0.003                      # a lift starts only with the grape in the air


def test_a_thin_round_stick_is_picked_from_its_rests_and_put_on_other_rests():
    """The fingertip pinch, seated below the stick's widest part, with the checks for objects the arm cannot weigh."""
    runner, world = build("chopstick", "GENTLE")
    res = runner.run(40.0)
    names = [s for _, s in res.transitions]
    assert res.success, (res.phase, res.sub, res.safe_reason, names)
    assert runner.seq.plan.taxonomy_id == "tips"
    assert not any("RECOVER" in s or "SAFE" in s for s in names)
    assert res.metrics["peak_contact"] < 2.0                                 # a gentle pinch throughout


def test_the_peak_contact_metric_counts_all_contact_points_of_one_fingertip():
    """What is compared with a damage limit is the force ONE fingertip puts on the object. A fingertip often touches
    in two points; the larger of the two is only about half of it."""
    runner, world = build("chopstick", "GENTLE")
    while world.time < 10.0 and not (runner.seq.phase == Phase.P5_SECURE and runner.seq.sub == "P5c"):
        runner.tick()
    assert runner.seq.sub == "P5c"
    for _ in range(200):                      # sample ticks until one link touches the object in two or more points
        if _points_per_link(world) and max(_points_per_link(world).values()) >= 2:
            break
        runner.tick()
    points = _points_per_link(world)
    assert points and max(points.values()) >= 2, points                      # else the old code would pass as well
    per_finger = world.finger_object_forces()
    assert per_finger.max() > 0.3                                            # the stick is being held
    # the fingertip with several points: its summed force is what is reported, more than its largest point alone
    assert world.max_hand_contact() >= 0.95 * per_finger.max()
    link = max(points, key=points.get)
    singles = [float(world.data.efc_force[c.efc_address]) for c in world.data.contact[:world.data.ncon]
               if c.efc_address >= 0 and link in (int(world.model.geom_bodyid[c.geom1]),
                                                  int(world.model.geom_bodyid[c.geom2]))
               and (c.geom1 in world.obj_geoms or c.geom2 in world.obj_geoms)]
    assert len(singles) >= 2 and world.max_hand_contact() >= 0.95 * sum(singles) > max(singles)


def _points_per_link(world) -> dict:
    """{hand link: number of its contact points with the object} in the current state."""
    m, d = world.model, world.data
    out: dict = {}
    for k in range(d.ncon):
        c = d.contact[k]
        if c.efc_address < 0 or not (c.geom1 in world.obj_geoms or c.geom2 in world.obj_geoms):
            continue
        other = int(m.geom_bodyid[c.geom2 if c.geom1 in world.obj_geoms else c.geom1])
        if other in world.hand_bodies:
            out[other] = out.get(other, 0) + 1
    return out


def test_the_friction_given_for_an_object_is_the_friction_of_its_contacts_with_the_fingers():
    """MuJoCo takes the LARGER friction of two touching geoms. The pads have 1.0, so an object's 0.6 (and every
    friction drawn in an evaluation) silently had no effect on the grasp. An object built for a grasp episode
    overrides the pair: its own value is the friction of all its contacts."""
    runner, world = build("chopstick", "GENTLE", mu=0.55)
    while world.time < 10.0 and not (runner.seq.phase == Phase.P5_SECURE and runner.seq.sub == "P5a"):
        runner.tick()
    assert runner.seq.sub == "P5a"
    m, d = world.model, world.data
    seen = []
    for k in range(d.ncon):
        c = d.contact[k]
        if c.geom1 in world.obj_geoms or c.geom2 in world.obj_geoms:
            other = c.geom2 if c.geom1 in world.obj_geoms else c.geom1
            if int(m.geom_bodyid[other]) in world.hand_bodies:
                seen.append(float(c.friction[0]))
    assert seen and np.allclose(seen, 0.55)


def test_a_box_episode_reports_peak_forces_sampled_at_every_physics_step():
    runner, world = build("box", "FIRM")
    assert world.track_forces
    res = runner.run(40.0)
    m = res.metrics
    assert m["peak_contact"] > 0.0
    assert 0.08 * 9.81 <= m["peak_support"] < 20.0                           # the box stands on the table at the start
    assert m["peak_support"] == pytest.approx(world.peak_support, abs=1e-3)
    assert m["release_drop"] is not None and m["release_drop"] <= world.sp.max_release_drop


def test_an_object_that_falls_during_the_carry_is_recorded_as_dropped():
    """Second review: a grape that fell out late in the carry was "placed" where it lay and scored as a success.
    The evaluation records any touch of table or fixtures during lift and carry."""
    runner, world = build("grape", "GENTLE", mu=1.0)
    while world.time < 20.0 and runner.seq.phase != Phase.P7_CARRY:
        runner.tick()
    assert runner.seq.phase == Phase.P7_CARRY and not runner.dropped_in_carry
    p = world.object_pos()
    world.teleport_object([p[0], p[1], world.sp.table_height + 0.011])      # it is suddenly lying on the table
    for _ in range(3):
        runner.tick()
    assert runner.dropped_in_carry and runner.carry_drops == 1
    assert runner.metrics(None)["dropped_in_carry"] is True


def test_the_object_friction_also_applies_against_table_and_rests():
    runner, world = build("chopstick", "GENTLE", mu=0.55)
    for _ in range(5):
        runner.tick()
    m, d = world.model, world.data
    seen = [float(c.friction[0]) for c in (d.contact[k] for k in range(d.ncon))
            if (c.geom1 in world.obj_geoms) != (c.geom2 in world.obj_geoms)
            and int(m.geom_bodyid[c.geom2 if c.geom1 in world.obj_geoms else c.geom1]) == 0]
    assert seen and np.allclose(seen, 0.55)                                  # the stick on its rests
