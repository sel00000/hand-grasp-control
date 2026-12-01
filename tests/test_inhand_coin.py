"""Measuring functions of the coin flick (honest turnover count, flight bookkeeping), on synthetic sequences."""
import numpy as np

from handctl.inhand.coin_flick import count_turnovers, flight_window, landing_summary

UP = np.array([0.0, 0.0, 1.0])


def tumble(turns, n=400, phase=0.3):
    """Coin normal rotating about the horizontal x axis: starts near vertical, `turns` full turns."""
    a = phase + np.linspace(0.0, 2 * np.pi * turns, n)
    return np.stack([np.zeros(n), np.sin(a), np.cos(a)], axis=1)


def precess(cone_deg, revs, n=800):
    """Coin normal on a cone of half angle cone_deg about the vertical."""
    a = np.linspace(0.0, 2 * np.pi * revs, n)
    c = np.deg2rad(cone_deg)
    return np.stack([np.sin(c) * np.cos(a), np.sin(c) * np.sin(a), np.full(n, np.cos(c))], axis=1)


def test_tumble_two_and_a_half_turns_is_two_turnovers():
    r = count_turnovers(tumble(2.5), UP)
    assert r["sign_changes"] == 5
    assert r["turnovers"] == 2
    assert r["max_tilt_deg"] > 179.0


def test_precession_at_40_deg_is_zero_turnovers():
    r = count_turnovers(precess(40.0, 5), UP)
    assert r["sign_changes"] == 0
    assert r["turnovers"] == 0
    assert abs(r["max_tilt_deg"] - 40.0) < 0.5


def test_chatter_around_edge_on_is_not_a_turnover():
    # normal wobbles +-3 deg around the horizontal: many zero crossings, no turning over
    a = np.pi / 2 + 0.05 * np.sin(np.linspace(0, 40 * np.pi, 2000))
    n = np.stack([np.zeros_like(a), np.sin(a), np.cos(a)], axis=1)
    assert count_turnovers(n, UP)["turnovers"] == 0


def test_large_wobble_about_edge_on_is_not_a_turnover():
    # a search found this: the normal swings +-17 deg across the horizontal plane 6 times (raw sign changes), but the
    # coin never gets near face-down.  That is rattling, not turning over.
    a = np.pi / 2 + 0.3 * np.sin(np.linspace(0, 6 * np.pi, 2000))
    n = np.stack([np.zeros_like(a), np.sin(a), np.cos(a)], axis=1)
    r = count_turnovers(n, UP)
    assert r["turnovers"] == 0 and r["sign_changes"] == 0
    assert r["sign_changes_raw"] >= 5
    assert r["max_tilt_deg"] < 110.0


def test_turn_direction_does_not_matter_and_exact_zero_is_handled():
    r = count_turnovers(tumble(-1.0, phase=0.0), UP)       # starts exactly vertical, turns the other way
    assert r["turnovers"] == 1
    n = np.array([[0, 0, 1.0], [0, 1.0, 0.0], [0, 0, -1.0], [0, 1.0, 0.0], [0, 0, 1.0]])
    assert count_turnovers(n, UP)["sign_changes"] == 2


def test_flight_window_starts_after_last_contact_and_ends_at_first_new_contact():
    # contact flags per sample: touching, touching, free x4, touching ...
    hand = np.array([1, 1, 0, 0, 0, 0, 0, 1, 1], bool)
    other = np.array([0, 0, 0, 0, 0, 0, 1, 0, 0], bool)
    h = np.array([0, 0, 0.001, 0.02, 0.05, 0.04, 0.0, 0, 0.0])
    i0, i1 = flight_window(hand, other, i_start=0, height=h)
    assert (i0, i1) == (2, 6)
    # never lifts off
    assert flight_window(np.ones(5, bool), np.zeros(5, bool), 0, np.zeros(5)) == (None, None)


def test_landing_summary_classifies_what_is_touched_and_caught():
    n = 100
    hand_c = np.zeros(n, bool)
    hand_c[:10] = True
    hand_c[80:] = True
    other_c = np.zeros(n, bool)
    pos = np.zeros((n, 3))
    pos[:, 0] = np.linspace(0.0, 0.01, n)
    speed = np.zeros(n)
    s = landing_summary(hand_c, other_c, pos, speed, i_end=80, start_xz=(0.0, 0.0))
    assert s["landing_on"] == "hand" and s["caught"] is True
    assert s["landing_dist_m"] > 0.0
    # lands on the table, never on the hand
    other_c[80:] = True
    hand_c[80:] = False
    s = landing_summary(hand_c, other_c, pos, speed, i_end=80, start_xz=(0.0, 0.0))
    assert s["landing_on"] == "table" and s["caught"] is False
    # nothing within the simulated time
    s = landing_summary(np.zeros(n, bool), np.zeros(n, bool), pos, speed, i_end=None, start_xz=(0.0, 0.0))
    assert s["landing_on"] == "nothing" and s["caught"] is False
