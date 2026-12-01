"""Rule planner on shapes beyond the three basic solids: egg (ellipsoid), bulb (a globe on a base), small fruit,
a lying stick. Needs the hand model and the grasp templates."""
import numpy as np
import pytest

from handctl.hand_model import HandModel
from handctl.params import DEFAULT_HAND_XML, CODE_ROOT
from handctl.perception.sim_perception import _surface_points
from handctl.planning.planner import RulePlanner, TaskSpec
from handctl.planning.templates import load_pads, load_templates
from handctl.types import ForceClass, PrimitiveFit, SceneState

GRASPS = CODE_ROOT / "configs" / "grasps_left.yaml"
pytestmark = pytest.mark.skipif(not DEFAULT_HAND_XML.exists() or not GRASPS.exists(),
                                reason="needs the hand model and configs/grasps_left.yaml")
TABLE = 0.40


@pytest.fixture(scope="module")
def kit():
    templates = load_templates(GRASPS)
    model = HandModel(str(DEFAULT_HAND_XML), load_pads(GRASPS))
    return templates, model


def scene_of(shape, size, z_centre, R=None, support=TABLE, table=None):
    fit = PrimitiveFit(shape=shape, size=np.asarray(size, float), pos=np.array([0.0, 0.0, z_centre]),
                       R=np.eye(3) if R is None else R)
    pts = np.random.default_rng(0).normal(size=(30, 3)) * 0.01 + fit.pos
    return SceneState(stamp=0.0, points=pts, support_z=support, centroid=fit.pos.copy(), primitive=fit, table_z=table)


def planner_of(kit, only=None, **task):
    templates, model = kit
    if only is not None:
        templates = {k: v for k, v in templates.items() if k in only}
    return RulePlanner(templates, TaskSpec(force_class=ForceClass.GENTLE, **task), model=model), templates


def grasp_point(plan, tmpl):
    return plan.p_grasp + plan.R_grasp @ tmpl.center


def aperture_of(tmpl, q):
    """Aperture of the family at posture q (q lies on the family line)."""
    d = tmpl.q_tips - tmpl.q_wide
    s = float((q - tmpl.q_wide) @ d / (d @ d))
    return float(np.interp(s, tmpl.aperture_table[:, 0], tmpl.aperture_table[:, 1]))


# ----------------------------------------------------------------------------- shapes

def test_surface_points_of_an_ellipsoid_lie_on_it():
    size = (0.0285, 0.0215, 0.0215)
    pts, nrm = _surface_points("ellipsoid", size, n=300)
    assert np.allclose(((pts / np.array(size)) ** 2).sum(axis=1), 1.0, atol=1e-9)
    assert np.all(np.einsum("ij,ij->i", pts, nrm) > 0)          # normals point outwards


def test_an_egg_on_its_side_is_grasped_across_its_short_axis(kit):
    planner, templates = planner_of(kit)
    egg = (0.0285, 0.0215, 0.0215)                               # long axis along world x, lying on the table
    plan = planner.plan(scene_of("ellipsoid", egg, TABLE + 0.0215), 0)
    assert plan is not None and plan.taxonomy_id == "quad"       # a round object
    tmpl = templates["quad"]
    o_w = plan.R_grasp @ (tmpl.opposition_axis / np.linalg.norm(tmpl.opposition_axis))
    assert abs(o_w[0]) < 0.25                                    # the pads close across y, not along the long axis
    gp = grasp_point(plan, tmpl)
    dz = gp[2] - (TABLE + 0.0215)
    chord = 2 * 0.0215 * np.sqrt(1 - (dz / 0.0215) ** 2)         # width of the egg at the height of the pads
    assert aperture_of(tmpl, plan.q_ref) == pytest.approx(chord, abs=0.002)
    assert gp[2] <= TABLE + 2 * 0.0215 - 0.007                   # and the pads are on the egg, below its top


def test_a_bulb_is_grasped_by_its_globe(kit):
    planner, templates = planner_of(kit)
    centre = TABLE + 0.067                                       # globe of radius 30 mm on a 37 mm base
    plan = planner.plan(scene_of("sphere", (0.030,), centre), 0)
    assert plan is not None and plan.taxonomy_id == "quad"
    gp = grasp_point(plan, templates["quad"])
    assert centre - 0.001 <= gp[2] <= centre + 0.030 - 0.010
    chord = 2 * np.sqrt(0.030 ** 2 - (gp[2] - centre) ** 2)
    assert aperture_of(templates["quad"], plan.q_ref) == pytest.approx(chord, abs=0.002)


def test_templates_that_cannot_reach_the_object_are_skipped_not_counted(kit):
    planner, templates = planner_of(kit, only=("tripod", "quad"))
    ball = scene_of("sphere", (0.0275,), TABLE + 0.0275)
    assert planner.plan(ball, 0).taxonomy_id == "quad"
    assert planner.plan(ball, 1).taxonomy_id == "tripod"
    assert planner.plan(ball, 2) is None
    grape = scene_of("sphere", (0.011,), TABLE + 0.011)          # pad templates cannot get that low
    assert planner.plan(grape, 0) is None


def test_the_quad_family_is_not_used_below_its_smallest_aperture(kit):
    planner, templates = planner_of(kit, only=("tripod", "quad"))
    # a 24 mm ball on a stand 48 mm high: high enough for the pads, but smaller than the quad family can close
    small = scene_of("sphere", (0.012,), TABLE + 0.060, support=TABLE + 0.048, table=TABLE)
    plan = planner.plan(small, 0)
    assert plan is not None and plan.taxonomy_id == "tripod"     # quad cannot close to 24 mm


def test_a_lying_stick_is_pinched_across_its_thickness(kit):
    templates, _ = kit
    if "tips" not in templates:
        pytest.skip("needs the fingertip pinch template")
    planner, templates = planner_of(kit)
    lying = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])      # body z (the stick's axis) along world y
    stick = scene_of("cylinder", (0.003, 0.115), TABLE + 0.018, R=lying, support=TABLE + 0.015, table=TABLE)
    plan = planner.plan(stick, 0)
    assert plan is not None and plan.taxonomy_id == "tips"
    tmpl = templates["tips"]
    o_w = plan.R_grasp @ (tmpl.opposition_axis / np.linalg.norm(tmpl.opposition_axis))
    assert abs(o_w[1]) < 0.25                                    # closes across the stick, not along it
    assert aperture_of(tmpl, plan.q_ref) <= 0.0065


def test_small_fruit_uses_the_fingertip_pinch(kit):
    templates, _ = kit
    if "tips" not in templates:
        pytest.skip("needs the fingertip pinch template")
    planner, templates = planner_of(kit)
    plan = planner.plan(scene_of("sphere", (0.011,), TABLE + 0.011), 0)
    assert plan is not None and plan.taxonomy_id == "tips"
    assert grasp_point(plan, templates["tips"])[2] >= TABLE + 0.008


def test_a_thin_object_is_squeezed_by_a_minimum_amount(kit):
    """The scripted closing must aim well past the surface, or no force builds and no contact is confirmed. For an
    object thinner than the family's end aperture the closing target goes past the end of the family."""
    templates, _ = kit
    if "tips" not in templates:
        pytest.skip("needs the fingertip pinch template")
    planner, templates = planner_of(kit)
    lying = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
    stick = scene_of("cylinder", (0.003, 0.115), TABLE + 0.018, R=lying, support=TABLE + 0.015, table=TABLE)
    plan = planner.plan(stick, 0)
    tmpl = templates["tips"]
    d = tmpl.q_tips - tmpl.q_wide
    s_ref = float((plan.q_ref - tmpl.q_wide) @ d / (d @ d))
    s_close = float((plan.q_close - tmpl.q_wide) @ d / (d @ d))
    slope = (tmpl.aperture_table[-1, 1] - tmpl.aperture_table[-2, 1]) / (tmpl.aperture_table[-1, 0] - tmpl.aperture_table[-2, 0])
    squeeze = -(s_close - s_ref) * slope                         # how far past the surface the closing aims [m]
    assert squeeze >= 0.010
    assert s_close <= 1.5


def test_a_thin_round_stick_is_seated_in_the_fingertip_ends(kit):
    """The fingertip ends are round. With the contact points at the height of the stick's centre they touch a thin
    round stick above its widest part and squeeze it out downwards (simulation: lost in 10 lifts of 10, contact
    normals 22-35 deg off). So the hand goes lower, as far as the table allows: the tips close under the stick."""
    templates, model = kit
    if "tips" not in templates:
        pytest.skip("needs the fingertip pinch template")
    planner, templates = planner_of(kit)
    lying = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
    centre = TABLE + 0.018                                       # a 6 mm stick on rests 15 mm high
    plan = planner.plan(scene_of("cylinder", (0.003, 0.115), centre, R=lying, support=TABLE + 0.015, table=TABLE), 0)
    tmpl = templates["tips"]
    assert plan is not None and plan.taxonomy_id == "tips"
    assert grasp_point(plan, tmpl)[2] <= centre - 0.002          # contact points below the widest part
    assert aperture_of(tmpl, plan.q_ref) == pytest.approx(0.006, abs=0.0007)     # sized for the whole stick
    for q in (plan.q_pre, plan.q_ref, plan.q_close):             # and the fingertip ends stay clear of the table
        tips = plan.p_grasp + (plan.R_grasp @ model.tip_points(q).T).T
        assert tips[np.flatnonzero(tmpl.finger_mask), 2].min() >= TABLE + 0.005 - 1e-6


def test_a_grape_on_the_table_is_pinched_as_low_as_the_table_allows(kit):
    """The table cuts the seat short: the fingertip ends stay 5 mm above it, the contact points end up about level
    with the grape's centre. (Whether that holds is a matter of friction: the test lift decides.)"""
    templates, model = kit
    if "tips" not in templates:
        pytest.skip("needs the fingertip pinch template")
    planner, templates = planner_of(kit)
    tmpl = templates["tips"]
    grape = planner.plan(scene_of("sphere", (0.011,), TABLE + 0.011), 0)
    assert TABLE + 0.011 - 0.0015 <= grasp_point(grape, tmpl)[2] <= TABLE + 0.011
    lows = [(grape.p_grasp + (grape.R_grasp @ model.tip_points(q).T).T)[np.flatnonzero(tmpl.finger_mask), 2].min()
            for q in (grape.q_pre, grape.q_ref, grape.q_close)]
    assert min(lows) == pytest.approx(TABLE + 0.005, abs=0.0012)


def test_a_thin_round_stick_on_the_table_itself_is_refused(kit):
    templates, _ = kit
    if "tips" not in templates:
        pytest.skip("needs the fingertip pinch template")
    planner, _ = planner_of(kit)
    lying = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
    assert planner.plan(scene_of("cylinder", (0.003, 0.115), TABLE + 0.003, R=lying), 0) is None


# ----------------------------------------------------------------------------- after the second code review

LYING = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])       # body z (a stick's axis) along world y


def stick_on_rests(rest=0.015, r=0.003):
    return scene_of("cylinder", (r, 0.115), TABLE + rest + r, R=LYING, support=TABLE + rest, table=TABLE)


def lowest_tip(plan, tmpl, model, q):
    tips = plan.p_grasp + (plan.R_grasp @ model.tip_points(q).T).T
    return float(tips[np.flatnonzero(tmpl.finger_mask), 2].min())


def test_the_fingertip_pinch_seats_every_low_object_as_deep_as_the_table_allows(kit):
    """Not only round sticks: the tip ends hold a square stick or a strawberry by an edge or above the widest part
    unless the object sits well up between the fingertips (0 of 10 at a friction of 0.6 without this)."""
    templates, model = kit
    if "tips" not in templates:
        pytest.skip("needs the fingertip pinch template")
    planner, templates = planner_of(kit)
    tmpl = templates["tips"]
    square = planner.plan(scene_of("box", (0.0035, 0.115, 0.0035), TABLE + 0.0185, support=TABLE + 0.015, table=TABLE), 0)
    assert square.taxonomy_id == "tips" and grasp_point(square, tmpl)[2] <= TABLE + 0.0185 - 0.004
    berry = planner.plan(scene_of("ellipsoid", (0.019, 0.015, 0.015), TABLE + 0.015), 0)
    assert berry.taxonomy_id == "tips" and grasp_point(berry, tmpl)[2] <= TABLE + 0.015 - 0.003
    for plan in (square, berry):
        for q in (plan.q_pre, plan.q_ref, plan.q_close):
            assert lowest_tip(plan, tmpl, model, q) >= TABLE + 0.005 - 1e-6


def test_a_thin_stick_that_cannot_be_seated_is_refused_not_pinched_by_the_tip_ends(kit):
    """Review I6: with rests only 8 mm high the table cuts the seat short; the plan must not quietly fall back to
    the grasp the seat exists to avoid."""
    templates, _ = kit
    if "tips" not in templates:
        pytest.skip("needs the fingertip pinch template")
    planner, _ = planner_of(kit)
    assert planner.plan(stick_on_rests(rest=0.008), 0) is None
    assert planner.plan(stick_on_rests(rest=0.011), 0) is not None


def test_a_family_that_ends_where_fingers_meet_is_not_closed_past_its_end(kit):
    """Review: `quad` ends at 29.6 mm because neighbouring fingers touch. Its closing target stays on the family."""
    planner, templates = planner_of(kit, only=("quad",))
    plan = planner.plan(scene_of("sphere", (0.018,), TABLE + 0.060, support=TABLE + 0.042, table=TABLE), 0)
    assert plan is not None
    tmpl = templates["quad"]
    d = tmpl.q_tips - tmpl.q_wide
    assert float((plan.q_close - tmpl.q_wide) @ d / (d @ d)) <= 1.0 + 1e-9


def test_a_tall_round_object_is_held_at_its_widest_part_not_near_its_top(kit):
    """Review: the rule "pads near the top rim of a tall object" is for straight walls. On an egg standing on its
    end it would put the pads above the widest part."""
    planner, templates = planner_of(kit)
    centre = TABLE + 0.045
    plan = planner.plan(scene_of("ellipsoid", (0.025, 0.025, 0.045), centre), 0)
    assert plan is not None
    assert grasp_point(plan, templates[plan.taxonomy_id])[2] == pytest.approx(centre, abs=0.002)


def test_a_plan_keeps_the_fingertips_above_the_table_at_the_place_spot_too(kit):
    """Review I1: picked from rests 15 mm high and put on the bare table, the fingertips would have to be 10 mm
    under the table; the stick was dropped 5 mm and counted as placed."""
    templates, model = kit
    if "tips" not in templates:
        pytest.skip("needs the fingertip pinch template")
    on_table, _ = planner_of(kit, place_z=TABLE)
    assert on_table.plan(stick_on_rests(), 0) is None
    on_rests, templates = planner_of(kit, place_z=TABLE + 0.015, place_table_z=TABLE)
    plan = on_rests.plan(stick_on_rests(), 0)
    assert plan is not None and plan.place_support.z == pytest.approx(TABLE + 0.015)
    same_as_pick, _ = planner_of(kit)
    assert same_as_pick.plan(stick_on_rests(), 0) is not None


def test_a_re_plan_gets_a_template_that_was_not_tried_yet(kit):
    """Review I2: the candidates are not positions in a list that is rebuilt from every new look at the object."""
    planner, templates = planner_of(kit)
    ball = scene_of("sphere", (0.0275,), TABLE + 0.0275)
    assert planner.plan(ball, 0).taxonomy_id == "quad"
    assert planner.plan(ball, 0).taxonomy_id == "quad"            # a retry keeps its template
    # seen again, now smaller and on a stand: quad no longer fits, tripod and (if present) tips do
    smaller = scene_of("sphere", (0.014,), TABLE + 0.060, support=TABLE + 0.046, table=TABLE)
    assert planner.plan(smaller, 1).taxonomy_id == "tripod"       # not skipped in favour of the next one
    planner.new_task()
    assert planner.plan(smaller, 0).taxonomy_id == "tripod"


def test_a_low_round_object_is_held_at_its_widest_part(kit):
    """With the fingertip ends allowed down to 5 mm above the table the pads reach the widest part of an egg lying
    on its side. Held 7 mm above it (the old 12 mm clearance) the pads wedge it out downwards: 0 of 6 at a friction
    of 0.6, against 6 of 6 at the widest part."""
    planner, templates = planner_of(kit)
    centre = TABLE + 0.0215
    plan = planner.plan(scene_of("ellipsoid", (0.0285, 0.0215, 0.0215), centre), 0)
    assert plan is not None and plan.taxonomy_id == "quad"
    assert grasp_point(plan, templates["quad"])[2] == pytest.approx(centre, abs=0.002)


def test_a_template_that_failed_is_not_handed_out_again_after_a_retry_changed_template(kit):
    """Second review: a retry whose template no longer fitted moved on to another one and overwrote the record,
    so the next re-plan got the first template again."""
    planner, templates = planner_of(kit)
    ball = scene_of("sphere", (0.0275,), TABLE + 0.0275)
    smaller = scene_of("sphere", (0.014,), TABLE + 0.060, support=TABLE + 0.046, table=TABLE)
    assert planner.plan(ball, 0).taxonomy_id == "quad"
    assert planner.plan(smaller, 0).taxonomy_id == "tripod"       # the retry sees it smaller: quad no longer fits
    assert planner.plan(ball, 0).taxonomy_id == "tripod"          # the retry keeps what it has now
    again = planner.plan(ball, 1)                                 # a re-plan: never quad or tripod again
    assert again is None or again.taxonomy_id not in ("quad", "tripod")


def test_a_template_is_not_reused_on_a_shape_it_is_not_meant_for(kit):
    """Second review: quad is for round objects. If the next look reports a box, the candidate does not keep it."""
    planner, templates = planner_of(kit)
    assert planner.plan(scene_of("sphere", (0.0275,), TABLE + 0.0275), 0).taxonomy_id == "quad"
    box = planner.plan(scene_of("box", (0.0225, 0.0225, 0.0225), TABLE + 0.0225), 0)
    assert box is not None and box.taxonomy_id != "quad"
