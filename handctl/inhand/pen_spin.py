"""In-hand task PENSPIN: keep a pencil turning on the palm-up hand about the palm normal (compass-needle yaw).

The pencil (a capsule) lies across the fingers. The motion is an open-loop periodic finger gait: every finger has a
flexion wave (mcp_flex and pip together) and an abduction wave, the thumb has cmc flexion / abduction waves, all at
one frequency with per-finger phases. The parameter vector is searched with the cross-entropy method (search.cem).

    python -m handctl.inhand.pen_spin --eval            # numbers of the saved best parameters
    python -m handctl.inhand.pen_spin --video out.mp4   # video + stills of the saved best
    python -m handctl.inhand.pen_spin --search          # CEM search, saves the best to configs/inhand_pen_spin.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Optional

import numpy as np

from ..hal.sim_mujoco import ObjectSpec
from .rig import PALM_UP_R, WRIST_POS, InHandRig, close_up_recorder, hand_to_world
from .search import cem

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs" / "inhand_pen_spin.json"
RUN_DIR = ROOT / "runs" / "inhand" / "pen_spin"

# ---------------------------------------------------------------- choices (within the brief's allowed ranges)
PEN = dict(radius=0.004, length=0.150, mass=0.006, friction=0.8)       # capsule: total length incl. caps
FRICTION_RANGE = (0.5, 1.0)

# cup posture from the brief (rest posture before the gait starts)
Q_CUP = np.array([0.3, -0.9, 0.3, 0.3,
                  0.55, 0.0, 0.5, 0.3,
                  0.55, 0.0, 0.5, 0.3,
                  0.55, 0.0, 0.5, 0.3,
                  0.6, 0.0, 0.55, 0.3])

FINGERS = {"index": 4, "middle": 8, "ring": 12, "pinky": 16}   # first joint index of each finger

# ---------------------------------------------------------------- parameter vector
# x[0]                       frequency (Hz)
# per finger f (4 x 6):      flex offset, flex amp, flex phase, abd offset, abd amp, abd phase
# thumb (8):                 cmc_flex off, amp, phase, cmc_abd off, amp, phase, mcp+ip off, amp (phase = cmc_flex)
# start (3):                 pencil centre hand x, z, start yaw (rad)
N_X = 1 + 4 * 6 + 8 + 3
_PER_F_LO = [-0.6, 0.0, -np.pi, -0.4, 0.0, -np.pi]
_PER_F_HI = [0.8, 0.6, np.pi, 0.4, 0.5, np.pi]
LO = np.array([0.3] + _PER_F_LO * 4 + [-0.8, 0.0, -np.pi, -0.6, 0.0, -np.pi, -0.6, 0.0] + [-0.03, -0.16, -0.5])
HI = np.array([2.5] + _PER_F_HI * 4 + [0.8, 0.6, np.pi, 0.6, 0.5, np.pi, 0.8, 0.6] + [0.07, -0.07, 0.5])


def default_x() -> np.ndarray:
    """The hand-written start of the search: index and ring/pinky flex in antiphase, abduction 90 deg behind
    (elliptical fingertip orbits), pencil across the curled fingers."""
    x = np.zeros(N_X)
    x[0] = 1.0
    for k, (fa, fp, aa, ap) in enumerate([(0.35, 0.0, 0.25, np.pi / 2), (0.0, 0.0, 0.0, 0.0),
                                          (0.35, np.pi, 0.25, 1.5 * np.pi - 2 * np.pi),
                                          (0.3, np.pi, 0.2, 1.5 * np.pi - 2 * np.pi)]):
        x[1 + 6 * k: 7 + 6 * k] = [0.0, fa, fp, 0.0, aa, ap]
    x[-3:] = [0.0, -0.14, 0.0]
    return x


def gait(x: np.ndarray, ramp: float = 0.5):
    """q_d(t) of the parameter vector (periodic, smooth start)."""
    x = np.asarray(x, float)
    f = x[0]
    w = 2 * np.pi * f

    def q_d(t, rig=None):
        fade = min(t / ramp, 1.0)
        q = Q_CUP.copy()
        s = w * t
        for k, j0 in enumerate(FINGERS.values()):
            fo, fa, fp, ao, aa, ap = x[1 + 6 * k: 7 + 6 * k]
            fl = fo + fade * fa * np.sin(s + fp)
            q[j0] += fl                     # mcp_flex
            q[j0 + 2] += fl                 # pip
            q[j0 + 3] += 0.5 * fl           # dip
            q[j0 + 1] += ao + fade * aa * np.sin(s + ap)
        t0 = 1 + 24
        cfo, cfa, cfp, cao, caa, cap, mo, ma = x[t0:t0 + 8]
        q[0] += cfo + fade * cfa * np.sin(s + cfp)
        q[1] += cao + fade * caa * np.sin(s + cap)
        m = mo + fade * ma * np.sin(s + cfp)
        q[2] += m
        q[3] += m
        return q
    return q_d


def gait_start(x: np.ndarray) -> np.ndarray:
    return gait(x)(0.0)


# ---------------------------------------------------------------- rig
def pen_quat_hand_yaw(yaw: float) -> np.ndarray:
    """World quaternion of a pencil lying in the palm plane at hand yaw `yaw` (axis = (sin yaw, 0, cos yaw) in the
    hand frame; yaw = pi/2 means across the fingers, along hand x)."""
    a_hand = np.array([np.sin(yaw), 0.0, np.cos(yaw)])
    z = PALM_UP_R @ a_hand
    # rotation taking body z to z: pick any orthonormal frame
    xb = np.cross([0.0, 0.0, 1.0], z)
    if np.linalg.norm(xb) < 1e-6:
        xb = np.array([1.0, 0.0, 0.0])
    xb /= np.linalg.norm(xb)
    yb = np.cross(z, xb)
    R = np.column_stack([xb, yb, z])
    import mujoco
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, R.flatten())
    return q


def make_rig(x: np.ndarray, friction: Optional[float] = None, dpos=(0.0, 0.0), pen=None) -> InHandRig:
    pen = dict(PEN if pen is None else pen)
    if friction is not None:
        pen["friction"] = friction
    cx, cz, yaw0 = x[-3:]
    half = pen["length"] / 2 - pen["radius"]
    pos = hand_to_world([cx + dpos[0], -0.045, cz + dpos[1]])
    spec = ObjectSpec(shape="capsule", size=(pen["radius"], half), mass=pen["mass"], name="object",
                      pos=tuple(pos), quat=tuple(pen_quat_hand_yaw(np.pi / 2 + yaw0)),
                      friction=(pen["friction"], 0.01, 0.002), rgba=(0.95, 0.75, 0.1, 1.0))
    return InHandRig([spec])


def yaw_of(R_hand: np.ndarray) -> np.ndarray:
    """Direction of the pencil axis projected on the hand x-z plane (rad), wrapped to the line period pi."""
    a = R_hand[..., :, 2]
    return np.arctan2(a[..., 0], a[..., 2])


def unwrap_line(y: np.ndarray) -> np.ndarray:
    return np.unwrap(2 * y) / 2


def in_hand(p: np.ndarray) -> bool:
    return (-0.12 <= p[1] <= 0.01) and abs(p[0]) < 0.10 and (-0.22 <= p[2] <= 0.0)


def run(x, T, friction=None, dpos=(0.0, 0.0), recorder=None, stills=None, early_stop=True, rig=None,
        still_rec=None):
    """Settle on the start posture, then run the gait for T s. Returns the rollout dict plus 'dropped', 'yaw'."""
    x = np.asarray(x, float)
    rig = rig or make_rig(x, friction, dpos)
    q_start = gait_start(x)
    rig.reset(q_start, settle=1.0)
    pol = gait(x)
    stop = (lambda r: not in_hand(r.obj_pos_hand("object"))) if early_stop else None
    if stills is not None:
        rec_still_times = sorted(stills)
        state = {"i": 0}

        def pol2(t, r):
            if state["i"] < len(rec_still_times) and t >= rec_still_times[state["i"]] - 1e-9:
                still_rec.still(f"pen_{state['i']:02d}_t{t:05.2f}.png", f"t={t:5.2f}s")
                state["i"] += 1
            return pol(t, r)
        out = rig.rollout(pol2, T, recorder=recorder, stop=stop)
    else:
        out = rig.rollout(pol, T, recorder=recorder, stop=stop)
    p = out["pos"]["object"]
    out["yaw"] = unwrap_line(yaw_of(out["R"]["object"]))
    out["dropped"] = bool(any(not in_hand(pi) for pi in p))
    return out


# ---------------------------------------------------------------- fitness (module level, one rig per process)
_RIG = {}
FIT_T = 10.0


def fitness(x) -> float:
    x = np.asarray(x, float)
    key = tuple(np.round(x[-3:], 6))
    rig = make_rig(x)          # start pose is part of x: build a rig per call (cheap compared to the rollout)
    out = run(x, FIT_T, rig=rig)
    yaw = out["yaw"]
    p = out["pos"]["object"]
    n_full = int(round(FIT_T / rig.control_dt))
    alive = len(yaw) / n_full
    prog = yaw[-1] - yaw[0]
    f = abs(prog)
    # sustained rotation: reward progress (same direction) in the second half, so a turn that stalls loses
    half = len(yaw) // 2
    if len(yaw) == n_full:
        f += 1.5 * max(0.0, np.sign(prog) * (yaw[-1] - yaw[half]))
    # monotonic progress bonus: penalise going back and forth
    d = np.diff(yaw)
    back = np.sum(np.abs(d[np.sign(d) != np.sign(prog)])) if prog != 0 else 0.0
    f -= 0.3 * back
    drift = np.linalg.norm(p[-1, [0, 2]] - np.array([0.0, -0.12]))
    f -= 2.0 * drift
    if out["dropped"]:
        f = f * alive - 2.0
    return float(f)


def evaluate(params, T: float = 20.0, seed: int = 0, video: Optional[str] = None, friction=None, dpos=(0.0, 0.0),
             stills_dir: Optional[str] = None) -> dict:
    x = np.asarray(params, float)
    rig = make_rig(x, friction, dpos)
    rec = None
    stills = None
    if video or stills_dir:
        rec = close_up_recorder(rig, path=video, stills_dir=stills_dir)
        if stills_dir:
            Path(stills_dir).mkdir(parents=True, exist_ok=True)
            stills = list(np.linspace(0.0, T - 0.1, 6))
    if rec is not None and not video:
        rec.proc = None                 # stills only: no video stream
    out = run(x, T, friction, dpos, recorder=rec if video else None, stills=stills, early_stop=False, rig=rig,
              still_rec=rec)
    if rec is not None:
        rec.close()
    yaw = out["yaw"]
    p = out["pos"]["object"]
    ok = np.array([in_hand(pi) for pi in p])
    t = out["t"]
    first_out = int(np.argmin(ok)) if not ok.all() else len(ok)
    yaw_alive = yaw[:first_out] - yaw[0]
    max_rot = float(np.max(np.abs(yaw_alive))) if len(yaw_alive) else 0.0
    q = out["q"]
    dq = np.diff(q, axis=0) / rig.control_dt
    return {
        "T": T, "friction": float(rig.objects[0].friction[0]), "dpos_mm": [1000 * dpos[0], 1000 * dpos[1]],
        "rotation_deg": float(np.degrees(abs(yaw[first_out - 1] - yaw[0]))) if first_out > 0 else 0.0,
        "max_abs_rotation_deg_in_hand": float(np.degrees(max_rot)),
        "dropped": bool(not ok.all()),
        "t_drop": float(t[first_out]) if first_out < len(t) else None,
        "rate_deg_per_s": float(np.degrees(yaw_alive[-1]) / t[first_out - 1]) if first_out > 1 else 0.0,
        "yaw_deg_every_1s": [float(np.degrees(v)) for v in (yaw - yaw[0])[::100]],
        "centre_hand_final": [float(v) for v in p[-1]],
        "peak_joint_speed_rad_s": float(np.max(np.abs(dq))) if len(dq) else 0.0,
        "success_360_no_drop": bool(ok.all() and abs(yaw[-1] - yaw[0]) >= 2 * np.pi),
    }


def robustness(params, T: float = 20.0, n: int = 10, seed: int = 0) -> dict:
    """n runs with the pencil start moved by +-3 mm (hand x and z) and friction drawn from the allowed range."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        dpos = tuple(rng.uniform(-0.003, 0.003, 2))
        mu = float(rng.uniform(*FRICTION_RANGE))
        r = evaluate(params, T, friction=mu, dpos=dpos)
        rows.append({k: r[k] for k in ("friction", "dpos_mm", "rotation_deg", "max_abs_rotation_deg_in_hand",
                                       "dropped", "t_drop", "rate_deg_per_s")})
    rot = np.array([r["rotation_deg"] for r in rows])
    return {"runs": rows, "n_dropped": int(sum(r["dropped"] for r in rows)),
            "rotation_deg_mean": float(rot.mean()), "rotation_deg_min": float(rot.min()),
            "rotation_deg_max": float(rot.max()), "n_ge_360": int(sum(rot >= 360))}


# ================================================================ mode "roll": the pencil about its OWN axis
# The pencil is pinched between the thumb pad and the index / middle pads (the `tripod` pad-opposition family of
# configs/grasps_left.yaml, palm up). One stroke: the thumb and the two fingers move in opposite directions across
# the pencil, which rolls between the pads. Open loop (no object feedback in the controller).
ROLL_PEN = dict(radius=0.004, length=0.120, mass=0.006, friction=1.0)
ROLL_FRICTION_RANGE = (0.5, 1.0)
_GRASPS = ROOT / "configs" / "grasps_left.yaml"


def _tripod():
    import yaml
    t = next(g for g in yaml.safe_load(_GRASPS.read_text())["templates"] if g["taxonomy_id"] == "tripod")
    return np.array(t["q_wide"], float), np.array(t["q_tips"], float)


Q_TRI_WIDE, Q_TRI_TIPS = _tripod()
S_PLACE = 1.0           # pads about 8 mm apart = pencil diameter: placed in contact, then the grip squeezes to s_grip

# x: s_grip, stroke time, thumb dq (4), index (flex, abd), middle (flex, abd)
ROLL_N_X = 2 + 4 + 2 + 2
ROLL_LO = np.array([1.0, 0.8, -0.8, -0.6, -0.8, -0.8, -0.8, -0.4, -0.8, -0.4])
ROLL_HI = np.array([1.25, 4.0, 0.8, 0.6, 0.8, 0.8, 0.8, 0.4, 0.8, 0.4])


def roll_default_x() -> np.ndarray:
    # hand-written stroke: thumb extends (cmc_flex down, mcp/ip open) while index / middle flex
    return np.array([1.1, 2.0, -0.3, 0.0, -0.3, -0.3, 0.4, 0.0, 0.4, 0.0])


def q_tripod(s: float) -> np.ndarray:
    return Q_TRI_WIDE + s * (Q_TRI_TIPS - Q_TRI_WIDE)


def _smooth(u):
    u = np.clip(u, 0.0, 1.0)
    return u * u * (3 - 2 * u)


T_CLOSE = 0.1
T_HOLD0 = 0.4


def roll_policy(x):
    x = np.asarray(x, float)
    s_grip, Ts = x[0], x[1]
    dq = np.zeros(20)
    dq[0:4] = x[2:6]
    fi, ai, fm, am = x[6:10]
    dq[4:8] = [fi, ai, fi, 0.5 * fi]
    dq[8:12] = [fm, am, fm, 0.5 * fm]
    q_place, q_grip = q_tripod(S_PLACE), q_tripod(s_grip)

    def pol(t, rig=None):
        if t < T_CLOSE:
            return q_place + _smooth(t / T_CLOSE) * (q_grip - q_place)
        return q_grip + _smooth((t - T_CLOSE - T_HOLD0) / Ts) * dq
    return pol


def roll_start_pose(s_grip: float):
    """Pencil centre and axis (hand frame) for the tripod grip: centre between the thumb pad and the index /
    middle pad mean, axis along index pad -> middle pad, made perpendicular to the opposition direction."""
    from ..hand_model import HandModel
    from ..params import Params
    hm = HandModel(Params().sim.hand_xml)
    pads = hm.pad_points(q_tripod(S_PLACE))
    th, ix, md = pads[0], pads[1], pads[2]
    fm = 0.5 * (ix + md)
    c = 0.5 * (th + fm)
    opp = (fm - th) / np.linalg.norm(fm - th)
    a = md - ix
    a = a - opp * (a @ opp)
    a /= np.linalg.norm(a)
    return c, a


def _quat_axis_world(a_hand, wrist_R=PALM_UP_R):
    import mujoco
    z = wrist_R @ a_hand
    xb = np.cross([0.0, 0.0, 1.0], z)
    if np.linalg.norm(xb) < 1e-6:
        xb = np.array([1.0, 0.0, 0.0])
    xb /= np.linalg.norm(xb)
    R = np.column_stack([xb, np.cross(z, xb), z])
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, R.flatten())
    return q


def make_roll_rig(x, friction=None, dpos=(0.0, 0.0)) -> InHandRig:
    pen = dict(ROLL_PEN)
    if friction is not None:
        pen["friction"] = friction
    c, a = roll_start_pose(x[0])
    # dpos: shift along the pencil axis and along the opposition-free direction (hand y)
    c = c + dpos[0] * a + np.array([0.0, dpos[1], 0.0])
    spec = ObjectSpec(shape="capsule", size=(pen["radius"], pen["length"] / 2 - pen["radius"]), mass=pen["mass"],
                      name="object", pos=tuple(hand_to_world(c)), quat=tuple(_quat_axis_world(a)),
                      friction=(pen["friction"], 0.01, 0.002), rgba=(0.95, 0.75, 0.1, 1.0))
    return InHandRig([spec])


def own_axis_roll(R_seq: np.ndarray) -> np.ndarray:
    """Accumulated rotation about the pencil's own axis: sum of the body-z components of the relative rotations
    R_k^T R_{k+1} (all in the hand frame). Equals the unwrapped angle of a body x direction about body z."""
    ang = [0.0]
    for R0, R1 in zip(R_seq[:-1], R_seq[1:]):
        d = R0.T @ R1
        ang.append(ang[-1] + np.arctan2(d[1, 0] - d[0, 1], d[0, 0] + d[1, 1]))
    return np.array(ang)


def held_state(p) -> str:
    """'held' (up in the pinch), 'on_hand' (inside the hand box but down), 'dropped'."""
    if not in_hand(p):
        return "dropped"
    return "held" if p[1] < -0.04 else "on_hand"


def roll_run(x, T, friction=None, dpos=(0.0, 0.0), recorder=None, still_rec=None, stills=(), rig=None):
    x = np.asarray(x, float)
    rig = rig or make_roll_rig(x, friction, dpos)
    rig.reset(q_tripod(S_PLACE), settle=0.0)
    pol = roll_policy(x)
    st = sorted(stills)
    state = {"i": 0}

    def pol2(t, r):
        if still_rec is not None and state["i"] < len(st) and t >= st[state["i"]] - 1e-9:
            still_rec.still(f"roll_{state['i']:02d}_t{t:05.2f}.png", f"roll t={t:5.2f}s")
            state["i"] += 1
        return pol(t, r)
    out = rig.rollout(pol2, T, recorder=recorder)
    out["roll"] = own_axis_roll(out["R"]["object"])
    return out, rig


ROLL_FIT_T = 5.0


def roll_fitness(x) -> float:
    x = np.asarray(x, float)
    out, rig = roll_run(x, ROLL_FIT_T)
    p = out["pos"]["object"]
    roll = out["roll"]
    k0 = int((T_CLOSE + T_HOLD0) / rig.control_dt)
    # count the roll only while the pencil is still in the pinch: a first search found that flicking the pencil out
    # and letting it spin in free flight scored best when the roll was counted to the end
    states = [held_state(pi) for pi in p]
    k1 = next((i for i, s in enumerate(states) if s != "held"), len(states))
    if k1 <= k0:
        return -10.0
    r = roll[k1 - 1] - roll[k0]
    f = abs(r)
    if k1 < len(states):
        f -= 3.0 + 6.0 * (states[-1] == "dropped")
    return float(f)


def roll_evaluate(params, T: float = 10.0, video=None, stills_dir=None, friction=None, dpos=(0.0, 0.0)) -> dict:
    x = np.asarray(params, float)
    rig = make_roll_rig(x, friction, dpos)
    rec = None
    if video or stills_dir:
        if stills_dir:
            Path(stills_dir).mkdir(parents=True, exist_ok=True)
        rec = close_up_recorder(rig, path=video, stills_dir=stills_dir, distance=0.30)
    stroke_end = T_CLOSE + T_HOLD0 + x[1]
    stills = [0.3, T_CLOSE + T_HOLD0 + 0.5 * x[1], stroke_end, T - 0.2] if stills_dir else ()
    out, rig = roll_run(x, T, recorder=rec if video else None, still_rec=rec if stills_dir else None, stills=stills,
                        rig=rig)
    if rec is not None:
        rec.close()
    p, t, roll = out["pos"]["object"], out["t"], np.degrees(out["roll"])
    k0 = int((T_CLOSE + T_HOLD0) / rig.control_dt)
    ks = min(int(stroke_end / rig.control_dt), len(t) - 1)
    rel = roll - roll[k0]
    sgn = np.sign(rel[ks]) or 1.0
    states = [held_state(pi) for pi in p]
    first_bad = next((i for i, s in enumerate(states) if s != "held"), None)
    dq = np.diff(out["q"], axis=0) / rig.control_dt
    return {"T": T, "friction": float(rig.objects[0].friction[0]), "dpos_mm": [1000 * float(v) for v in dpos],
            "roll_at_stroke_end_deg": float(rel[ks]),
            "roll_max_one_direction_deg": float(np.max(sgn * rel)),
            "roll_final_deg": float(rel[-1]),
            "state_final": states[-1], "t_left_pinch": float(t[first_bad]) if first_bad is not None else None,
            "stroke": "one stroke", "stroke_time_s": float(x[1]),
            "roll_deg_every_0.5s": [float(v) for v in rel[::50]],
            "centre_hand_final": [float(v) for v in p[-1]],
            "peak_joint_speed_rad_s": float(np.max(np.abs(dq))),
            "success_360": bool(np.max(sgn * rel) >= 360.0 and states[-1] != "dropped")}


def roll_robustness(params, T: float = 10.0, n: int = 10, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        dpos = tuple(rng.uniform(-0.003, 0.003, 2))
        r = roll_evaluate(params, T, friction=float(rng.uniform(*ROLL_FRICTION_RANGE)), dpos=dpos)
        rows.append({k: r[k] for k in ("friction", "dpos_mm", "roll_max_one_direction_deg", "roll_final_deg",
                                       "state_final", "success_360")})
    m = np.array([r["roll_max_one_direction_deg"] for r in rows])
    return {"runs": rows, "n_success": int(sum(r["success_360"] for r in rows)),
            "n_dropped": int(sum(r["state_final"] == "dropped" for r in rows)),
            "roll_max_deg_mean": float(m.mean()), "roll_max_deg_min": float(m.min())}


# ---------------------------------------------------------------- config i/o
def load_best() -> np.ndarray:
    if CONFIG.exists():
        return np.array(json.loads(CONFIG.read_text())["x"], float)
    return default_x()


def save_best(x, f, note: str = "") -> None:
    data = {"x": [float(v) for v in x], "fitness": float(f), "fit_T": FIT_T, "pencil": PEN,
            "friction_range": FRICTION_RANGE, "wrist": "palm up, not tilted", "note": note,
            "layout": "x[0] freq; 4 fingers x (flex off, amp, phase, abd off, amp, phase); thumb (cmc_flex off, amp,"
                      " phase, cmc_abd off, amp, phase, mcp+ip off, amp); start (cx, cz, yaw0)",
            "saved": time.strftime("%Y-%m-%d %H:%M:%S")}
    if CONFIG.exists():                       # keep the other mode's entry
        old = json.loads(CONFIG.read_text())
        if "roll" in old:
            data["roll"] = old["roll"]
    CONFIG.write_text(json.dumps(data, indent=1))


def load_roll() -> np.ndarray:
    if CONFIG.exists():
        d = json.loads(CONFIG.read_text())
        if "roll" in d:
            return np.array(d["roll"]["x"], float)
    return roll_default_x()


def save_roll(x, f, note: str = "") -> None:
    data = json.loads(CONFIG.read_text()) if CONFIG.exists() else {}
    data["roll"] = {"x": [float(v) for v in x], "fitness": float(f), "fit_T": ROLL_FIT_T, "pencil": ROLL_PEN,
                    "friction_range": ROLL_FRICTION_RANGE, "wrist": "palm up, not tilted",
                    "grip": f"tripod family of grasps_left.yaml, placed at s={S_PLACE}, closed to s=x[0]",
                    "layout": "s_grip, stroke time, thumb dq (4), index (flex, abd), middle (flex, abd)",
                    "controller_feedback": "none (open loop)", "note": note,
                    "saved": time.strftime("%Y-%m-%d %H:%M:%S")}
    CONFIG.write_text(json.dumps(data, indent=1))


def main_roll(a):
    if a.search:
        x0 = roll_default_x() if a.fresh else load_roll()
        f0 = roll_fitness(x0) if not a.fresh else -np.inf
        print("start fitness", f0)
        bx, bf, _ = cem(roll_fitness, x0, a.sigma * (ROLL_HI - ROLL_LO) / 2, iters=a.iters, pop=a.pop,
                        elite=max(a.pop // 4, 2), workers=2, seed=a.seed, lo=ROLL_LO, hi=ROLL_HI)
        if bf > f0:
            save_roll(bx, bf, "cem")
            print("saved", bf, list(np.round(bx, 3)))
        else:
            print("not better than saved", bf, f0)
    T = a.T if a.T_set else 10.0
    if a.eval:
        print(json.dumps(roll_evaluate(load_roll(), T), indent=1))
    if a.robust:
        print(json.dumps(roll_robustness(load_roll(), T), indent=1))
    if a.video:
        print(json.dumps(roll_evaluate(load_roll(), T, video=a.video, stills_dir=str(RUN_DIR)), indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--video", type=str, default=None)
    ap.add_argument("--search", action="store_true")
    ap.add_argument("--robust", action="store_true")
    ap.add_argument("--mode", choices=["yaw", "roll"], default="yaw")
    ap.add_argument("--fresh", action="store_true", help="roll search: start from the hand-written stroke")
    ap.add_argument("--T", type=float, default=None)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--pop", type=int, default=16)
    ap.add_argument("--sigma", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    a.T_set = a.T is not None
    if a.mode == "roll":
        return main_roll(a)
    a.T = a.T if a.T_set else 20.0
    if a.search:
        x0 = load_best()
        f0 = fitness(x0)            # re-scored with the current fitness (it changed between runs)
        print("start fitness", f0)
        sig = a.sigma * (HI - LO) / 2
        bx, bf, _ = cem(fitness, x0, sig, iters=a.iters, pop=a.pop, elite=max(a.pop // 4, 2), workers=2, seed=a.seed,
                        lo=LO, hi=HI)
        if bf > f0:
            save_best(bx, bf, "cem")
            print("saved", bf)
        else:
            print("not better than saved", bf, f0)
    if a.eval:
        print(json.dumps(evaluate(load_best(), a.T), indent=1))
    if a.robust:
        print(json.dumps(robustness(load_best(), a.T), indent=1))
    if a.video:
        print(json.dumps(evaluate(load_best(), a.T, video=a.video, stills_dir=str(RUN_DIR)), indent=1))


if __name__ == "__main__":
    main()
