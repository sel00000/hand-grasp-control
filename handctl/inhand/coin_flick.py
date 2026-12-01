"""COINFLICK: a coin rests on the extended thumb (palm up); the thumb snaps upward and the coin flies up turning over.

Hand orientation: the rig's default, palm up (hand -y = world +z).  Heights are measured up = -y in the hand frame.
Parameter vector (see PNAMES): rest thumb posture (4), flick target (4), extra torque on the thumb joints (4),
flick time, torque duration, coin position on the hand (x, z), hold time at the pre-load posture.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from ..hal.sim_mujoco import ObjectSpec
from .rig import InHandRig, close_up_recorder, hand_to_world

ROOT = Path(__file__).resolve().parents[2]
CFG = ROOT / "configs" / "inhand_coin_flick.json"
RUNS = ROOT / "runs" / "inhand" / "coin_flick"

PNAMES = ["r0", "r1", "r2", "r3", "f0", "f1", "f2", "f3", "tau0", "tau1", "tau2", "tau3", "t_dur", "cx", "cz"]
T_FLICK = 0.8                       # the flick starts here; the coin has rested for 0.8 s (incl. 0.5 s reset settle)
COIN = dict(radius=0.012, half_t=0.001, mass=0.006, friction=0.5)
FINGERS = [(0.55, 0.0, 0.5, 0.3)] * 3 + [(0.6, 0.0, 0.55, 0.3)]
TAU_CAP = np.array([0.6, 0.2, 0.3, 0.3])

_RIG = {}


def x0() -> np.ndarray:
    return np.array([0, 0, 0, 0, 0.8, 0, 0.8, 0.8, 0.6, 0.2, 0.3, 0.3, 0.15, 0.10, -0.09], float)


def make_rig(coin=None, dxz=(0.0, 0.0), friction=None, cx=0.10, cz=-0.09):
    """One rig per process (cached); the coin's start position and friction are set by reset / model edit, so
    nothing is rebuilt per candidate."""
    c = dict(COIN, **(coin or {}))
    key = (c["radius"], c["half_t"], c["mass"])
    if key not in _RIG:
        _RIG.clear()
        spec = ObjectSpec(shape="cylinder", size=(c["radius"], c["half_t"]), mass=c["mass"], name="object",
                          pos=tuple(hand_to_world([0.10, -0.0295, -0.09])), friction=(c["friction"], 0.01, 0.002),
                          rgba=(0.9, 0.5, 0.1, 1.0))
        _RIG[key] = InHandRig([spec])
    rig = _RIG[key]
    m = rig.world.model
    mu = c["friction"] if friction is None else friction
    bid = m.body("object").id
    for g in range(m.ngeom):
        if m.geom_bodyid[g] == bid:
            m.geom_friction[g, 0] = mu
    rig._coin_pos = hand_to_world([cx + dxz[0], -0.0295, cz + dxz[1]])
    return rig


def q_rest(x) -> np.ndarray:
    q = np.zeros(20)
    q[:4] = x[0:4]
    for f in range(4):
        q[4 + 4 * f:8 + 4 * f] = FINGERS[f]
    return q


def make_policy(x):
    x = np.asarray(x, float)
    qr = q_rest(x)
    qf = qr.copy()
    qf[:4] = x[4:8]
    tau = np.zeros(20)
    tau[:4] = np.clip(x[8:12], -TAU_CAP, TAU_CAP)
    t_dur = float(x[12])

    def pol(t, rig):
        if t < T_FLICK:
            return qr
        if t < T_FLICK + t_dur:
            return qf, tau
        return qf
    return pol


def analyse(out, rest_y) -> dict:
    """Numbers from a rollout: rest check, peak height above rest (mm), flips before returning to rest height."""
    t, p, R = out["t"], out["pos"]["object"], out["R"]["object"]
    i0 = int(round(T_FLICK / 0.01))
    pre = p[i0 - 30:i0]
    rest_move = float(np.linalg.norm(pre.max(0) - pre.min(0)))
    on_hand = bool(abs(p[i0 - 1, 1] - rest_y) < 0.004) and rest_move < 0.0015
    h = rest_y - p[:, 1]                                         # up is -y
    post = np.arange(len(t)) >= i0
    pk = i0 + int(np.argmax(np.where(post, h, -1)[i0:]))
    # end of the flight: first sample after the peak with height <= 2 mm above rest
    after = np.where(h[pk:] <= 0.002)[0]
    iend = pk + int(after[0]) if len(after) else len(t) - 1
    n = R[:, :, 2]                                               # coin axis (body z) in the hand frame
    c = np.clip(np.sum(n[1:] * n[:-1], axis=1), -1, 1)
    step = np.arccos(c)
    # launch = first time after i0 the height exceeds 3 mm
    up = np.where(h[i0:] > 0.003)[0]
    il = i0 + int(up[0]) if len(up) else i0
    flips = float(step[il:iend].sum() / (2 * np.pi))
    v = (p[il + 2] - p[il]) / 0.02 if il + 2 < len(t) else np.zeros(3)
    tau_fl = 0.0
    return dict(on_hand=on_hand, rest_move_mm=rest_move * 1e3, peak_mm=float(h[pk:iend + 1].max() * 1e3 if iend >= pk else 0),
                peak_all_mm=float(h[i0:].max() * 1e3), flips=flips, launch_speed=float(np.linalg.norm(v)),
                t_flight=float(t[iend] - t[il]), landing_hand_xz=[float(p[iend, 0]), float(p[iend, 2])],
                landing_y=float(p[iend, 1]), returned=bool(len(after) > 0))


# --------------------------------------------------------------------------------------------------------------------
# Honest measures (FLIP mode).  They work on plain arrays so that they can be tested on synthetic sequences.

def count_turnovers(normals, up, hysteresis: float = 0.5) -> dict:
    """Turnovers of a coin from the sequence of its normals (rows, unit vectors).  The normal passing through the
    horizontal plane (sign change of normal . up) is a half turn; two sign changes make one full turn.  A sign
    change only counts when the normal goes from within acos(hysteresis) of `up` to within the same angle of -up
    (0.5 = 60 deg): a coin rattling +-30 deg around edge-on crosses the plane many times without ever turning over
    (a search found exactly that with a small band), `sign_changes_raw` is the plain count without any band.
    Also the largest angle between the normal and `up` (180 deg = completely upside down)."""
    n = np.asarray(normals, float).reshape(-1, 3)
    d = n @ (np.asarray(up, float) / np.linalg.norm(up))
    s0 = np.sign(d[d != 0.0])
    raw = int(np.count_nonzero(np.diff(s0))) if len(s0) > 1 else 0
    state, changes = 0, 0
    for v in d:
        if v > hysteresis:
            s = 1
        elif v < -hysteresis:
            s = -1
        else:
            continue
        if state != 0 and s != state:
            changes += 1
        state = s
    tilt = float(np.degrees(np.arccos(np.clip(d.min(), -1.0, 1.0)))) if len(d) else 0.0
    return dict(sign_changes=int(changes), turnovers=int(changes // 2), max_tilt_deg=tilt, sign_changes_raw=raw)


def flight_window(hand_contact, other_contact, i_start: int, height, lift: float = 0.0005):
    """(i0, i1) of the flight: i0 = first sample at or after i_start where the coin touches neither a hand body nor
    anything else and is more than `lift` above its resting height; i1 = first sample after i0 where it touches
    anything again (None if it never does within the run).  (None, None) when it never leaves the hand."""
    free = ~(np.asarray(hand_contact, bool) | np.asarray(other_contact, bool))
    h = np.asarray(height, float)
    cand = np.where(free[i_start:] & (h[i_start:] > lift))[0]
    if len(cand) == 0:
        return None, None
    i0 = i_start + int(cand[0])
    nxt = np.where(~free[i0:])[0]
    return i0, (i0 + int(nxt[0]) if len(nxt) else None)


def landing_summary(hand_contact, other_contact, pos, speed, i_end, start_xz, horiz=(0, 2), v_rest: float = 0.05) -> dict:
    """Where and on what the coin first touches down (sample i_end; None = nothing within the run), horizontal
    distance from its start, and `caught` = at the end of the run it is in contact with a hand body and slower than
    v_rest [m/s]."""
    hand_c, other_c = np.asarray(hand_contact, bool), np.asarray(other_contact, bool)
    p = np.asarray(pos, float)
    sx = np.asarray(start_xz, float)
    if i_end is None:
        on, i = "nothing", len(p) - 1
    else:
        i = int(i_end)
        on = "hand" if hand_c[i] else "table"
    dist = float(np.hypot(p[i, horiz[0]] - sx[0], p[i, horiz[1]] - sx[1]))
    caught = bool(hand_c[-1] and np.asarray(speed, float)[-1] < v_rest)
    return dict(landing_on=on, landing_dist_m=dist, caught=caught,
                landing_t_index=None if i_end is None else int(i_end))


STILL_T = [0.5, 0.78, 0.84, 0.88, 0.92, 1.0, 1.1, 1.2, 1.3, 1.45]


class _Grab:
    """Recorder wrapper: every frame goes to the video, and stills are taken at the times in STILL_T."""

    def __init__(self, rec, stills):
        self.rec, self.stills, self.n = rec, stills, 0

    def add_frame(self, label=""):
        self.n += 1
        t = self.n * 0.01
        if self.rec.proc is not None and self.n % 2 == 0:
            self.rec.proc.stdin.write(self.rec.frame(label).tobytes())
        if self.stills and any(abs(t - s) < 0.005 for s in STILL_T):
            self.rec.still(f"flick_t{t:4.2f}.png", f"t={t:4.2f}s")


def evaluate(params, T=3.0, seed=0, video=None, dxz=(0.0, 0.0), friction=None, stills=None, coin=None) -> dict:
    x = np.asarray(params, float)
    rig = make_rig(coin, dxz, friction, cx=float(x[13]), cz=float(x[14]))
    qr = q_rest(x)
    rig.reset(qr, settle=0.5, object_poses={"object": (rig._coin_pos, (1.0, 0.0, 0.0, 0.0))})
    rest_y = float(rig.obj_pos_hand("object")[1])
    rec = None
    if video or stills:
        rec = close_up_recorder(rig, path=video, stills_dir=stills, distance=0.62, azimuth=150.0, elevation=-30.0)
        rec.lookat = rec.lookat + np.array([0.0, 0.0, 0.08])
    out = rig.rollout(make_policy(x), T, recorder=_Grab(rec, stills) if rec else None, record_every=2 if not stills else 1)
    res = analyse(out, rest_y)
    q = out["q"]
    dq = np.abs(np.diff(q[:, :4], axis=0)) / 0.01
    res["peak_thumb_speed"] = float(dq.max())
    res["peak_thumb_speed_joint"] = dq.max(0).tolist()
    res["rest_y"] = rest_y
    res["rest_xz"] = [float(out["pos"]["object"][int(T_FLICK / 0.01) - 1, 0]), float(out["pos"]["object"][int(T_FLICK / 0.01) - 1, 2])]
    if rec is not None:
        res["_rec"] = rec
    res["_out"] = out
    return res


def score(res) -> float:
    if not res["on_hand"]:
        return 0.0
    return min(res["peak_mm"], 80.0) / 80.0 + min(res["flips"], 3.0) / 3.0


def lateral(res) -> float:
    return float(np.hypot(res["landing_hand_xz"][0] - res["rest_xz"][0], res["landing_hand_xz"][1] - res["rest_xz"][1]))


def score2(res, vmax=None) -> float:
    """The brief's fitness, minus a penalty for flying far sideways (a toss should come back near the hand) and,
    with vmax, for thumb joint speeds above vmax (rad/s)."""
    s = score(res)
    if s <= 0.0:
        return 0.0
    s = max(s - 0.7 * min(lateral(res) / 0.5, 1.0), 0.02)
    if vmax is not None:
        s *= 0.5 ** (max(res["peak_thumb_speed"] - vmax, 0.0) / 1.5)
    return s


def fitness(x, T=2.0) -> float:
    try:
        return score2(evaluate(x, T))
    except Exception:
        return 0.0


def fitness_lim(x, T=2.0) -> float:
    try:
        return score2(evaluate(x, T), vmax=15.0)
    except Exception:
        return 0.0


LO = np.array([-0.6, -1.0, -0.5, -0.5, -1.0, -1.48, -1.0, -1.0, -0.6, -0.2, -0.3, -0.3, 0.03, 0.05, -0.12])
HI = np.array([1.0, 0.5, 1.0, 1.0, 1.29, 0.7, 1.57, 1.57, 0.6, 0.2, 0.3, 0.3, 0.4, 0.125, -0.06])


def save(x, f, extra=None, path=CFG, key="x"):
    d = json.load(open(path)) if path.exists() else {}
    d.update({key: [float(v) for v in x], key + "_fitness": float(f), "names": PNAMES, "coin": COIN, "T_flick": T_FLICK})
    if extra:
        d.update(extra)
    path.parent.mkdir(parents=True, exist_ok=True)
    json.dump(d, open(path, "w"), indent=1)


def search(iters=12, pop=16, seed=0, path=CFG, start=None, limited=False, sigma=0.12):
    from .search import cem
    key = "x_limited" if limited else "x"
    d = json.load(open(path)) if path.exists() else {}
    xs = np.array(start if start is not None else d.get(key, d.get("x", x0())))
    sig = (HI - LO) * sigma
    bx, bf, _ = cem(fitness_lim if limited else fitness, xs, sig, iters=iters, pop=pop, elite=max(pop // 4, 3), workers=2, seed=seed, lo=LO, hi=HI)
    if bf > d.get(key + "_fitness", -1e9):
        save(bx, bf, path=path, key=key)
    return bx, bf


def robust(x, n=20, amp=0.0015, seed=0, T=3.0) -> dict:
    """n runs: coin start position +-amp (x, z, uniform) and coin friction uniform in 0.3-0.8."""
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        dxz = rng.uniform(-amp, amp, 2)
        mu = float(rng.uniform(0.3, 0.8))
        r = evaluate(x, T, dxz=tuple(dxz), friction=mu)
        ok = bool(r["on_hand"] and r["peak_mm"] >= 50.0 and r["flips"] >= 1.0)
        rows.append(dict(dxz_mm=[float(v * 1e3) for v in dxz], friction=mu, on_hand=r["on_hand"], peak_mm=r["peak_mm"],
                         flips=r["flips"], success=ok, lateral_m=lateral(r), peak_thumb_speed=r["peak_thumb_speed"]))
    return dict(n=n, successes=int(sum(r["success"] for r in rows)),
                peak_mm_mean=float(np.mean([r["peak_mm"] for r in rows])),
                peak_mm_min=float(np.min([r["peak_mm"] for r in rows])),
                flips_mean=float(np.mean([r["flips"] for r in rows])), flips_min=float(np.min([r["flips"] for r in rows])),
                rows=rows)


# --------------------------------------------------------------------------------------------------------------------
# FLIP mode: the coin lies across the side of the curled index finger (and middle finger), overhanging towards the
# thumb; the thumb tip sits under the overhanging edge and snaps upward.  Success = rest 0.5 s, then rise >= 50 mm
# and >= 1 full turnover (normal through the horizontal plane twice) before touching anything again.

FPNAMES = ["r0", "r1", "r2", "r3", "f0", "f1", "f2", "f3", "tau0", "tau1", "tau2", "tau3", "t_dur", "cx", "cz",
           "i_mcp", "i_pip", "i_dip", "m_mcp", "m_pip", "m_dip", "i_abd"]
F_T_FLICK = 0.7                      # flick starts here (rollout time); reset settled 0.7 s before, so the coin has
                                     # been resting >= 0.5 s before the flick when the rest window passes
F_REST_WIN = 0.5
FCOIN = dict(radius=0.012, half_t=0.001, mass=0.006, friction=0.5)
F_RING_PINKY = [(0.55, 0.0, 0.5, 0.3), (0.6, 0.0, 0.55, 0.3)]
F_WRIST_R = None                      # None = palm up (rig default); otherwise a 3x3 wrist rotation (pass wrist_R)
F_COIN_Y = -0.040                     # drop height of the coin in the hand frame (it falls and settles)

_FRIG = {}


class ContactTap:
    """Wraps world.step: after every physics step, note whether the coin touches a hand body / anything else."""

    def __init__(self, rig):
        self.rig, self.hand, self.other = rig, [], []
        w = rig.world
        self._orig = w.step
        w.step = self._step
        self.geoms = w.obj_geoms
        self.hand_bodies = w.hand_bodies

    def _step(self):
        self._orig()
        m, d = self.rig.world.model, self.rig.world.data
        h = o = False
        for k in range(d.ncon):
            c = d.contact[k]
            g1, g2 = int(c.geom1), int(c.geom2)
            if g1 in self.geoms:
                b = int(m.geom_bodyid[g2])
            elif g2 in self.geoms:
                b = int(m.geom_bodyid[g1])
            else:
                continue
            if b in self.hand_bodies:
                h = True
            else:
                o = True
        self.hand.append(h)
        self.other.append(o)

    def per_control_step(self):
        n = self.rig.n_sub
        k = len(self.hand) // n
        h = np.array(self.hand[:k * n], bool).reshape(k, n).any(1)
        o = np.array(self.other[:k * n], bool).reshape(k, n).any(1)
        return h, o

    def reset(self):
        self.hand, self.other = [], []

    def close(self):
        self.rig.world.step = self._orig


def make_flip_rig(coin=None, wrist_R=None):
    c = dict(FCOIN, **(coin or {}))
    key = (c["radius"], c["half_t"], c["mass"], None if wrist_R is None else tuple(np.ravel(wrist_R)))
    if key not in _FRIG:
        _FRIG.clear()
        kw = {} if wrist_R is None else dict(wrist_R=np.asarray(wrist_R, float))
        from .rig import PALM_UP_R
        R = PALM_UP_R if wrist_R is None else np.asarray(wrist_R, float)
        spec = ObjectSpec(shape="cylinder", size=(c["radius"], c["half_t"]), mass=c["mass"], name="object",
                          pos=tuple(hand_to_world([0.05, F_COIN_Y, -0.09], wrist_R=R)), friction=(c["friction"], 0.01, 0.002),
                          friction_rules=True, rgba=(0.9, 0.5, 0.1, 1.0))
        rig = InHandRig([spec], **kw)
        rig._tap = ContactTap(rig)
        _FRIG[key] = rig
    return _FRIG[key]


def q_rest_flip(x) -> np.ndarray:
    q = np.zeros(20)
    q[:4] = x[0:4]
    q[4:8] = [x[15], x[21], x[16], x[17]]
    q[8:12] = [x[18], 0.0, x[19], x[20]]
    q[12:16] = F_RING_PINKY[0]
    q[16:20] = F_RING_PINKY[1]
    return q


def make_policy_flip(x):
    x = np.asarray(x, float)
    qr = q_rest_flip(x)
    qf = qr.copy()
    qf[:4] = x[4:8]
    tau = np.zeros(20)
    tau[:4] = np.clip(x[8:12], -TAU_CAP, TAU_CAP)
    t_dur = float(x[12])

    def pol(t, rig):
        if t < F_T_FLICK:
            return qr
        if t < F_T_FLICK + t_dur:
            return qf, tau
        return qf
    return pol


def analyse_flip(out, hand_c, other_c, up, t_flick=F_T_FLICK, name="object") -> dict:
    """The honest numbers of one flick.  up = the vertical in the hand frame."""
    up = np.asarray(up, float) / np.linalg.norm(up)
    t, p, R = out["t"], out["pos"][name], out["R"][name]
    n = len(t)
    nrm = R[:, :, 2]
    i0 = int(round(t_flick / 0.01))
    w = int(round(F_REST_WIN / 0.01))
    k = min(len(hand_c), n)
    hand_c, other_c = hand_c[:k], other_c[:k]
    pre = p[i0 - w:i0]
    rest_move = float(np.linalg.norm(pre.max(0) - pre.min(0)))
    spin_pre = float(np.degrees(np.arccos(np.clip(np.min(nrm[i0 - w:i0] @ nrm[i0 - 1]), -1, 1))))
    touching_pre = bool(hand_c[i0 - w:i0].all())
    at_rest = bool(rest_move < 0.0015 and spin_pre < 2.0 and touching_pre and not other_c[:i0].any())
    rest_p = p[i0 - 1].copy()
    h = (p - rest_p) @ up                                               # height above the resting height
    e1 = np.cross(up, [1.0, 0.0, 0.0] if abs(up[0]) < 0.9 else [0.0, 1.0, 0.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(up, e1)
    ph = np.stack([p @ e1, p @ e2, np.zeros(n)], axis=1)
    j0, j1 = flight_window(hand_c, other_c, i0, h[:k])
    speed = np.r_[0.0, np.linalg.norm(np.diff(p, axis=0), axis=1) / 0.01]
    res = dict(at_rest=at_rest, rest_move_mm=rest_move * 1e3, rest_tilt_deg=spin_pre)
    post = slice(i0, n)
    res["rise_mm"] = float(max(h[post].max(), 0.0) * 1e3)
    if j0 is None:
        res.update(flew=False, turnovers=0, sign_changes=0, sign_changes_raw=0, max_tilt_deg=0.0, flight_s=0.0,
                   rise_flight_mm=0.0)
        end = None
    else:
        end = j1
        jj = j1 if j1 is not None else n
        tr = count_turnovers(nrm[j0:jj], up)
        res.update(flew=True, flight_s=float((jj - j0) * 0.01), rise_flight_mm=float(h[j0:jj].max() * 1e3), **tr)
        res["t_launch"] = float(t[j0])
        res["t_apex"] = float(t[j0 + int(np.argmax(h[j0:jj]))])
        res["t_land"] = float(t[min(jj, n - 1)])
    ls = landing_summary(hand_c, other_c, ph[:k], speed[:k], end if end is None or end < k else None,
                         (ph[i0 - 1, 0], ph[i0 - 1, 1]), horiz=(0, 1))
    res.update(ls)
    res["rest_pos_hand"] = [float(v) for v in rest_p]
    return res


def success_flip(r) -> bool:
    return bool(r["at_rest"] and r["flew"] and r["rise_flight_mm"] >= 50.0 and r["turnovers"] >= 1)


def evaluate_flip(params, T=3.0, seed=0, video=None, dxz=(0.0, 0.0), friction=None, stills=None, coin=None,
                  wrist_R=None, keep_out=False, still_times=None) -> dict:
    x = np.asarray(params, float)
    rig = make_flip_rig(coin, wrist_R)
    m = rig.world.model
    mu = (coin or {}).get("friction", FCOIN["friction"]) if friction is None else friction
    bid = m.body("object").id
    for g in range(m.ngeom):
        if m.geom_bodyid[g] == bid:
            m.geom_friction[g, 0] = mu
    pos = hand_to_world([x[13] + dxz[0], F_COIN_Y, x[14] + dxz[1]], rig.wrist_pos, rig.wrist_R)
    rig._tap.reset()
    rig.reset(q_rest_flip(x), settle=0.7, object_poses={"object": (pos, (1.0, 0.0, 0.0, 0.0))})
    rig._tap.reset()
    rec = None
    if video or stills:
        rec = close_up_recorder(rig, path=video, stills_dir=stills, distance=0.40, azimuth=150.0, elevation=-30.0)
        rec.lookat = rig.world.data.xpos[rig.world.wrist_body] * 0 + hand_to_world([0.07, -0.03, -0.09], rig.wrist_pos, rig.wrist_R)
    grab = _GrabF(rec, stills) if rec else None
    if grab is not None and still_times:
        grab.still_times = dict(still_times)
    out = rig.rollout(make_policy_flip(x), T, recorder=grab, record_every=1)
    hand_c, other_c = rig._tap.per_control_step()
    up = rig.wrist_R.T @ np.array([0.0, 0.0, 1.0])
    res = analyse_flip(out, hand_c, other_c, up)
    dq = np.abs(np.diff(out["q"][:, :4], axis=0)) / 0.01
    res["peak_thumb_speed"] = float(dq.max())
    res["peak_thumb_speed_joint"] = dq.max(0).tolist()
    res["success"] = success_flip(res)
    if rec is not None:
        res["_rec"] = rec
    if keep_out:
        res["_out"] = out
        res["_contacts"] = (hand_c, other_c)
    return res


class _GrabF:
    """Recorder wrapper: every control step (10 ms) goes to the video (slow motion at 25 fps) from t0 on, and stills
    are taken at chosen times."""

    def __init__(self, rec, stills, t0=0.55, t1=1.9):
        self.rec, self.stills, self.n, self.t0, self.t1 = rec, stills, 0, t0, t1
        self.still_times = {}

    def add_frame(self, label=""):
        self.n += 1
        t = self.n * 0.01
        if self.rec.proc is not None and self.t0 <= t <= self.t1:
            self.rec.proc.stdin.write(self.rec.frame(f"t={t:4.2f}s (x{0.01 * 25:.2f} real time)").tobytes())
        for s, nm in self.still_times.items():
            if abs(t - s) < 0.005:
                self.rec.still(nm, f"t={t:4.2f}s")


def flip_score(r, vmax=None) -> float:
    if not r["at_rest"]:
        return 0.0
    turn = min(r["sign_changes"] / 2.0, 2.0) / 2.0
    if r["sign_changes"] == 0:
        turn += 0.3 * min(r["max_tilt_deg"] / 120.0, 1.0)     # search shaping only; success uses whole turnovers
    s = min(r["rise_flight_mm"] if r["flew"] else r["rise_mm"], 80.0) / 80.0 + turn
    s -= 0.3 * min(r["landing_dist_m"] / 0.5, 1.0)
    s = max(s, 0.01)
    if vmax is not None:
        s *= 0.5 ** (max(r["peak_thumb_speed"] - vmax, 0.0) / 1.5)
    return float(s)


def fitness_flip(x, T=2.4) -> float:
    try:
        return flip_score(evaluate_flip(x, T))
    except Exception:
        return 0.0


def fitness_flip_lim(x, T=2.4) -> float:
    try:
        return flip_score(evaluate_flip(x, T), vmax=15.0)
    except Exception:
        return 0.0


def flip_x0() -> np.ndarray:
    return np.array([0.85, 0.25, -0.05, 0.1, 0.8, -0.5, 0.8, 0.8, 0.6, 0.2, 0.3, 0.3, 0.15, 0.047, -0.12,
                     0.55, 0.5, 0.3, 0.55, 0.5, 0.3, 0.0], float)


FLO = np.array([-0.8, -1.48, -0.5, -0.5, -1.0, -1.48, -1.0, -1.0, -0.6, -0.2, -0.3, -0.3, 0.03, 0.02, -0.14,
                -0.3, -0.5, -0.5, -0.3, -0.5, -0.5, -0.5])
FHI = np.array([1.2, 0.7, 1.2, 1.2, 1.29, 0.7, 1.57, 1.57, 0.6, 0.2, 0.3, 0.3, 0.4, 0.09, -0.04,
                1.5, 2.0, 1.5, 1.5, 2.0, 1.5, 0.5])


def save_flip(x, f, key, extra=None, path=CFG):
    d = json.load(open(path)) if path.exists() else {}
    d.update({key: [float(v) for v in x], key + "_fitness": float(f), "flip_names": FPNAMES, "flip_coin": FCOIN,
              "flip_T_flick": F_T_FLICK, "flip_wrist": "palm up (rig default, no wrist_R)" if F_WRIST_R is None else "custom"})
    if extra:
        d.update(extra)
    json.dump(d, open(path, "w"), indent=1)


def search_flip(iters=10, pop=16, seed=0, path=CFG, start=None, limited=False, sigma=0.1, T=2.4):
    from .search import cem
    key = "flip_limited" if limited else "flip"
    d = json.load(open(path)) if path.exists() else {}
    xs = np.array(start if start is not None else d.get(key, d.get("flip", flip_x0())))
    best = d.get(key + "_fitness", -1e9)
    bx, bf, _ = cem(fitness_flip_lim if limited else fitness_flip, xs, (FHI - FLO) * sigma, iters=iters, pop=pop,
                    elite=max(pop // 4, 3), workers=2, seed=seed, lo=FLO, hi=FHI)
    if bf > best:
        save_flip(bx, bf, key, path=path)
    return bx, bf


def robust_flip(x, per_friction=7, amp=0.0015, seed=0, T=3.0, frictions=(0.3, 0.5, 0.8)) -> dict:
    """per_friction runs for each real friction value, coin start +-amp (x, z, uniform)."""
    rng = np.random.default_rng(seed)
    rows, summary = [], {}
    for mu in frictions:
        rs = []
        for _ in range(per_friction):
            dxz = rng.uniform(-amp, amp, 2)
            r = evaluate_flip(x, T, dxz=tuple(dxz), friction=mu)
            rs.append(r)
            rows.append(dict(friction=mu, dxz_mm=[float(v * 1e3) for v in dxz], at_rest=r["at_rest"], rise_mm=r["rise_flight_mm"],
                             turnovers=r["turnovers"], sign_changes=r["sign_changes"], max_tilt_deg=r["max_tilt_deg"],
                             landing_on=r["landing_on"], landing_dist_m=r["landing_dist_m"], caught=r["caught"],
                             success=r["success"]))
        summary[str(mu)] = dict(successes=int(sum(r["success"] for r in rs)), n=len(rs),
                                rise_mm_range=[float(min(r["rise_flight_mm"] for r in rs)), float(max(r["rise_flight_mm"] for r in rs))],
                                turnover_range=[int(min(r["turnovers"] for r in rs)), int(max(r["turnovers"] for r in rs))])
    return dict(n=len(rows), successes=int(sum(r["success"] for r in rows)), per_friction=summary, rows=rows)


def _clean(r):
    return {k: v for k, v in r.items() if not k.startswith("_")}


def _eval_cli(a, x):
    RUNS.mkdir(parents=True, exist_ok=True)
    tag = "limited_" if a.limited else ""
    r = evaluate(x, 3.0, video=a.video, stills=str(RUNS / (tag + "stills")) if a.stills else None)
    r.pop("_out")
    rec = r.pop("_rec", None)
    if rec:
        rec.close()
    r["coin"] = COIN
    r["lateral_m"] = lateral(r)
    json.dump(r, open(RUNS / ("limited_result.json" if a.limited else "result.json"), "w"), indent=1)
    return r


def remeasure_old(x, T=3.0) -> dict:
    """The first (non-flip-mode) flick, run exactly as before (old rig, friction 0.5 without friction_rules), but
    judged with the honest measures."""
    x = np.asarray(x, float)
    rig = make_rig(None, (0.0, 0.0), None, cx=float(x[13]), cz=float(x[14]))
    tap = ContactTap(rig)
    try:
        rig.reset(q_rest(x), settle=0.5, object_poses={"object": (rig._coin_pos, (1.0, 0.0, 0.0, 0.0))})
        tap.reset()
        out = rig.rollout(make_policy(x), T, record_every=100)
        hand_c, other_c = tap.per_control_step()
    finally:
        tap.close()
    res = analyse_flip(out, hand_c, other_c, rig.wrist_R.T @ np.array([0.0, 0.0, 1.0]), t_flick=T_FLICK)
    dq = np.abs(np.diff(out["q"][:, :4], axis=0)) / 0.01
    res["peak_thumb_speed"] = float(dq.max())
    res["success"] = success_flip(res)
    return res


def _main_flip(a):
    d = json.load(open(CFG)) if CFG.exists() else {}
    key = "flip_limited" if a.limited else "flip"
    x = np.array(d.get(key, d.get("flip", flip_x0())))
    if a.search:
        print(search_flip(a.iters, pop=a.pop, seed=a.seed, limited=a.limited, sigma=a.sigma))
        return
    RUNS.mkdir(parents=True, exist_ok=True)
    if a.robust:
        r = robust_flip(x)
        json.dump(r, open(RUNS / ("flip_limited_robust.json" if a.limited else "flip_robust.json"), "w"), indent=1)
        print({k: v for k, v in r.items() if k != "rows"})
        return
    if a.eval or a.video:
        base = evaluate_flip(x, 3.0)
        rec = None
        if a.video:
            times = {}
            if base["flew"]:
                tl, ta, tn = base["t_launch"], base["t_apex"], base["t_land"]
                tt = [F_T_FLICK - 0.05, F_T_FLICK + 0.05, tl, 0.5 * (tl + ta), ta, tn]
                times = {round(t_, 2): f"flip_{k}_t{t_:4.2f}.png" for k, t_ in enumerate(tt)}
            r = evaluate_flip(x, 3.0, video=a.video, stills=str(RUNS), still_times=times)
            rec = r.pop("_rec", None)
            if rec:
                rec.close()
        else:
            r = base
        r = _clean(r)
        r["coin"] = FCOIN
        r["params"] = [float(v) for v in x]
        r["old_flick_remeasured"] = remeasure_old(np.array(d["x"]))
        r["old_flick_limited_remeasured"] = remeasure_old(np.array(d["x_limited"]))
        r["wrist"] = "palm up, rig default (no wrist_R)"
        json.dump(r, open(RUNS / ("flip_limited_result.json" if a.limited else "flip_result.json"), "w"), indent=1)
        print(json.dumps(r, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="old", choices=["old", "flip"])
    ap.add_argument("--pop", type=int, default=16)
    ap.add_argument("--sigma", type=float, default=0.1)
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--video")
    ap.add_argument("--search", action="store_true")
    ap.add_argument("--robust", action="store_true")
    ap.add_argument("--stills", action="store_true")
    ap.add_argument("--iters", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limited", action="store_true", help="search / eval the thumb-speed-limited (15 rad/s) motion")
    a = ap.parse_args()
    if a.mode == "flip":
        return _main_flip(a)
    if a.search:
        print(search(a.iters, seed=a.seed, limited=a.limited))
        return
    d = json.load(open(CFG)) if CFG.exists() else {}
    x = np.array(d.get("x_limited" if a.limited else "x", x0()))
    if a.robust:
        r = robust(x)
        json.dump(r, open(RUNS / ("limited_robust.json" if a.limited else "robust.json"), "w"), indent=1)
        print({k: v for k, v in r.items() if k != "rows"})
        return
    if a.eval or a.video or a.stills:
        print(json.dumps(_eval_cli(a, x), indent=1))


if __name__ == "__main__":
    main()
