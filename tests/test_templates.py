"""configs/grasps_left.yaml: shapes, joint limits, aperture table, s_for_aperture round trip, pads."""
from pathlib import Path

import numpy as np
import pytest

from handctl.params import CODE_ROOT, DEFAULT_HAND_XML
from handctl.planning.templates import load_pads, load_templates
from handctl.types import N_FINGERS, N_JOINTS, Role

YAML = CODE_ROOT / "configs" / "grasps_left.yaml"
MARGIN = 0.05 - 1e-6
END_APERTURE_MAX = {"flat": 0.015,     # "(near) 0": the pads come within this of each other at s = 1
                    "radial": 0.030}   # 3 pads on a circle: cannot shrink below the lateral pad spacing
W_MAX_MIN = {"tripod": 0.085, "quad": 0.080,   # coordinator: quad may be narrower
             "tips": 0.045}                    # fingertip-end pinch of small objects
END_APERTURE_NAME = {"tips": 0.004 + 1e-4}     # contact points of the tip ends at s = 1 (brief: <= 4 mm)


def _ranges():
    import mujoco
    m = mujoco.MjModel.from_xml_path(str(DEFAULT_HAND_XML))
    return m.jnt_range[:N_JOINTS, 0].copy(), m.jnt_range[:N_JOINTS, 1].copy(), m


def _conventions():
    import yaml
    with open(YAML, encoding="utf-8") as fh:
        return {e["taxonomy_id"]: e.get("aperture_convention", "flat") for e in yaml.safe_load(fh)["templates"]}


@pytest.fixture(scope="module")
def templates():
    assert YAML.exists(), f"{YAML} missing: run python -m handctl.planning.grasp_synth"
    t = load_templates(YAML)
    assert "tripod" in t
    return t


def test_shapes_and_roles(templates):
    for name, t in templates.items():
        for a in (t.q_open, t.q_wide, t.q_tips):
            assert a.shape == (N_JOINTS,) and np.all(np.isfinite(a))
        assert t.finger_mask.shape == (N_FINGERS,) and t.finger_mask.dtype == bool
        assert len(t.roles) == N_FINGERS and all(isinstance(r, Role) for r in t.roles)
        assert t.roles[0] == Role.ANCHOR
        for v in (t.opposition_axis, t.approach_axis):
            assert v.shape == (3,) and abs(np.linalg.norm(v) - 1) < 1e-4
        assert abs(t.opposition_axis @ t.approach_axis) < 0.02
        # palm first: approach = palm normal (-y), thumb above the fingers: opposition along -z
        assert -t.approach_axis[1] >= np.cos(np.radians(30))
        assert -t.opposition_axis[2] >= np.cos(np.radians(35))
        assert t.aperture_table.shape[1] == 2 and t.aperture_table.shape[0] >= 11
        assert t.w_max >= W_MAX_MIN.get(name, 0.085) - 1e-9


def test_joint_limits(templates):
    lo, hi, _ = _ranges()
    for name, t in templates.items():
        for s in np.linspace(0, 1, 21):
            q = t.posture(s)
            assert np.all(q >= lo + MARGIN) and np.all(q <= hi - MARGIN), (name, s)
        assert np.all(t.q_open >= lo + MARGIN) and np.all(t.q_open <= hi - MARGIN), name
        mcp = [4 * i for i in range(1, 5) if t.roles[i] == Role.FORCE]
        for q in (t.q_wide, t.q_tips, t.q_open):
            assert np.all(q[mcp] > 0), name                    # MCP flexion stays positive


def test_aperture_table_monotone(templates):
    for name, t in templates.items():
        s, a = t.aperture_table[:, 0], t.aperture_table[:, 1]
        assert s[0] == 0.0 and s[-1] == 1.0
        assert np.all(np.diff(s) > 0), name
        assert np.all(np.diff(a) < 0), name
        assert abs(a[0] - t.w_max) < 1e-4 and a[-1] < END_APERTURE_NAME.get(name, END_APERTURE_MAX[_conventions().get(name, "flat")]), name


def test_s_for_aperture_round_trip(templates):
    for name, t in templates.items():
        a_end = t.aperture_table[-1, 1]
        for w in np.linspace(a_end + 0.001, t.w_max - 0.001, 15):
            s = t.s_for_aperture(w)
            assert 0.0 <= s <= 1.0
            a = np.interp(s, t.aperture_table[:, 0], t.aperture_table[:, 1])
            assert abs(a - w) < 1e-6, (name, w)
        assert t.s_for_aperture(t.w_max + 0.01) < 0.0          # extrapolated, wider than q_wide


def test_pads():
    pads = load_pads(YAML)
    _, _, m = _ranges()
    assert sorted(pads) == list(range(N_FINGERS))
    for i, p in pads.items():
        assert m.body(p.body).id > 0
        assert p.pos.shape == (3,) and abs(np.linalg.norm(p.normal) - 1) < 1e-6
        assert np.linalg.norm(p.pos) < 0.04                    # on the fingertip
        assert p.normal[1] < -0.8                              # palmar side of the distal link (-y)


def _tip_sites(m):
    return {i: m.site_pos[m.site(f"l_{st}_tip").id] for i, st in enumerate(("thumb", "index_finger", "middle_finger",
                                                                         "ring_finger", "pinky"))}


def test_tip_points():
    import yaml
    with open(YAML, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    assert sorted(raw["tip_points"]) == sorted(raw["pads"])          # same format as pads
    pads = load_pads(YAML)
    tips = {i: type(p)(body=raw["tip_points"][n]["body"], pos=np.asarray(raw["tip_points"][n]["pos"], float),
                       normal=np.asarray(raw["tip_points"][n]["normal"], float))
            for (i, p), n in zip(pads.items(), raw["pads"])}
    _, _, m = _ranges()
    sites = _tip_sites(m)
    for i, p in tips.items():
        assert p.body == pads[i].body and m.body(p.body).id > 0
        assert abs(np.linalg.norm(p.normal) - 1) < 1e-4              # stored with 5 decimals
        assert p.normal[1] < -0.5                                    # still on the palmar side
        assert np.linalg.norm(p.pos - sites[i]) <= 0.006             # within 6 mm of the fingertip end
        assert np.linalg.norm(p.pos - pads[i].pos) > 0.004           # and not the pad centre


@pytest.fixture(scope="module")
def tips_env():
    from handctl.planning import grasp_synth as G
    t = load_templates(YAML)
    assert "tips" in t, "template tips missing: run python -m handctl.planning.grasp_synth --only tips"
    hand = G.Hand(objects={s.name: (s.kind, s.size) for s in G.SOLIDS + G.TIP_SOLIDS})
    return G, hand, t["tips"]


def test_tips_template(tips_env):
    G, hand, t = tips_env
    assert t.w_max >= 0.045 and t.aperture_table[-1, 1] <= 0.004 + 1e-4
    assert t.roles == (Role.ANCHOR, Role.FORCE, Role.FORCE, Role.PASSIVE, Role.PASSIVE)
    assert t.fingertip_grasp and not t.palm_involved
    summ = G.check_template(hand, t, verbose=False)
    assert summ["reach"] <= 0.007                       # tip ends at most 7 mm below the contact height
    assert summ["lowest_margin"] <= 0.002               # nothing else of the hand is lower than the tips (+ 2 mm)
    assert summ["mid_err_max"] <= 0.002 and summ["height_spread_max"] <= 0.003
    assert summ["ang_thumb_max"] <= 40 and summ["ang_opp_max"] <= 40
    assert not summ["self_collision"] and not summ["path_collision"] and summ["abd_max"] <= 0.2 + 1e-6
    assert summ["ok"]


def test_tips_small_objects_on_support(tips_env):
    G, hand, t = tips_env
    by = {s.name: G.support_check(hand, t, s) for s in G.TIP_SOLIDS}
    for name in ("grape", "strawberry", "chop_rests"):
        assert by[name]["ok"], by[name]
    assert by["chop_table"]["clear_pre_mm"] < 0           # the tips cannot get 3 mm below the chopstick's centre
