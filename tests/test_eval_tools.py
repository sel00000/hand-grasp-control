"""The evaluation tools must measure what they claim: announced weight, put-down surface, release height,
the friction sweep. Most of these need no simulation (or only the construction of one)."""
import numpy as np
import pytest

from handctl.params import DEFAULT_HAND_XML
from handctl.runtime.loop import episode_success
from handctl.tools import eval_objects
from handctl.tools.run_episode import GRASPS, OBJECTS, build

needs_sim = pytest.mark.skipif(not DEFAULT_HAND_XML.exists() or not GRASPS.exists(),
                               reason="needs the hand model and configs/grasps_left.yaml")


# ---- 1: the announced weight is the nominal one

@needs_sim
def test_the_planner_is_told_the_nominal_mass_not_the_drawn_one():
    runner, world = build("box", "FIRM", mass=0.12)
    assert world.obj_spec.mass == pytest.approx(0.12)
    assert runner.seq.planner.task.m_hat == pytest.approx(OBJECTS["box"]["mass"])


@needs_sim
def test_an_announced_mass_can_be_given_explicitly():
    runner, world = build("box", "POWER", mass=0.19, m_hat=0.2)
    assert runner.seq.planner.task.m_hat == pytest.approx(0.2)
    assert world.obj_spec.mass == pytest.approx(0.19)


# ---- 2: a stick picked from rests is put down on rests

@needs_sim
def test_a_stick_picked_from_rests_is_put_down_on_rests():
    place = (0.20, 0.10)
    runner, world = build("chopstick", "GENTLE", place=place)
    task = runner.seq.planner.task
    table = world.sp.table_height
    assert task.place_z == pytest.approx(table + OBJECTS["chopstick"]["support_offset"])
    assert task.place_table_z == pytest.approx(table)
    m = world.model
    near = [g for g in range(m.ngeom) if m.geom_bodyid[g] == 0 and m.geom_type[g] == 6
            and np.linalg.norm(m.geom_pos[g][:2] - np.array(place)) < 0.12]
    near = [g for g in near if m.geom_pos[g][2] > table]                   # boxes standing on the table
    assert len(near) == 2
    assert len(world.fixtures) == 4                                        # two at the pick, two at the place


@needs_sim
def test_an_object_that_lies_on_the_table_gets_no_rests_at_the_place():
    runner, world = build("box", "FIRM")
    assert len(world.fixtures) == 0
    assert runner.seq.planner.task.place_z is None


# ---- 4: put down, not dropped

def test_success_needs_a_put_down_not_a_drop():
    ok = dict(done=True, placed=True, damaged=False, release_drop=0.001, max_drop=0.003, touching=False)
    assert episode_success(**ok)
    assert not episode_success(**dict(ok, release_drop=0.020))             # let go in the air
    # a heavy box hangs tilted in the hand: one edge is on the table when the hand opens, then the box tips flat
    # and its centre comes down 4 mm. That is put down, not dropped.
    assert episode_success(**dict(ok, release_drop=0.004, touching=True))
    assert not episode_success(**dict(ok, release_drop=0.004, touching=False))
    # ... but touching is not a licence: one end of a stick on one rest while the other end is 20 mm up is a drop
    assert not episode_success(**dict(ok, release_drop=0.010, touching=True))
    # and an object that fell out during the carry and was "placed" where it lay was not carried there
    assert not episode_success(**dict(ok, dropped_in_carry=True))
    assert not episode_success(**dict(ok, done=False))
    assert not episode_success(**dict(ok, placed=False))
    assert not episode_success(**dict(ok, damaged=True))
    assert episode_success(**dict(ok, release_drop=-0.001))                # settled up a little: still fine
    assert not episode_success(**dict(ok, release_drop=None))              # done without a release is not a success


# ---- 5: first failure

def test_first_failure_is_the_reason_of_the_first_recover_or_safe_transition():
    tr = [(1.0, "P3_REACH -> P4_GRASP"), (5.0, "P5_SECURE/P5c -> RECOVER/R0 (slip on finger 2)"),
          (9.0, "RECOVER/R0 -> SAFE/S0 (timeout)")]
    assert eval_objects.first_failure(tr) == "slip on finger 2"
    assert eval_objects.first_failure([(1.0, "P3_REACH -> P4_GRASP")]) is None
    assert eval_objects.first_failure([(2.0, "P7_CARRY -> SAFE/S0")]) == ""


# ---- 6: the friction sweep

def test_a_sweep_has_one_job_per_object_friction_class_and_trial():
    jobs = eval_objects.sweep_jobs(["egg", "bulb"], [0.5, 0.7, 1.0], ["GENTLE", "FIRM"], 4, rough=False)
    assert len(jobs) == 2 * 3 * 2 * 4
    assert {j["mu_set"] for j in jobs} == {0.5, 0.7, 1.0}
    assert {j["cls"] for j in jobs} == {"GENTLE", "FIRM"}
    assert {j["object"] for j in jobs} == {"egg", "bulb"}
    combos = {(j["object"], j["cls"], j["mu_set"]) for j in jobs}
    assert len(combos) == 12
    assert all(j["seed"] is not None and j["rough"] is False for j in jobs)


def test_without_a_sweep_the_jobs_carry_no_set_friction():
    jobs = eval_objects.sweep_jobs(["egg"], None, ["GENTLE"], 3, rough=False)
    assert len(jobs) == 3 and all(j.get("mu_set") is None for j in jobs)


def test_sweep_tables_have_a_cell_for_every_object_and_friction():
    rows = [{"object": "egg", "cls": "GENTLE", "mu_set": mu, "success": k % 2 == 0, "peak_contact": 1.0 + k}
            for mu in (0.5, 1.0) for k in range(4)]
    tables = eval_objects.sweep_tables(rows, ["egg"], [0.5, 1.0], ["GENTLE"])
    cell = tables["GENTLE"]["egg"]["0.5"]
    assert cell["completed"] == [2, 4]
    assert cell["peak_mean"] == pytest.approx(2.5)
