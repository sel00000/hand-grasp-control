"""In-hand task BAODING: two balls rolled around each other in the upward palm.

The hand is held palm up (InHandRig). Two equal balls ("object" and "ball2") rest over the finger bases. An open-loop
gait moves the fingers (per-finger flexion synergy MCP/PIP/DIP, a wave that travels across the fingers, abduction in
the same wave) and the thumb; the line joining the two ball centres should turn about the palm normal.

    python -m handctl.inhand.baoding --eval            # numbers of the saved best motion (configs/inhand_baoding.json)
    python -m handctl.inhand.baoding --video PATH      # video + stills of the saved best motion
    python -m handctl.inhand.baoding --search          # CEM search, saves the best to the json after the run
    python -m handctl.inhand.baoding --robust          # 10 perturbed runs (positions +-3 mm, friction in range)
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Optional

import numpy as np

from ..hal.sim_mujoco import ObjectSpec
from .rig import InHandRig, close_up_recorder, hand_to_world
from .search import cem

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs" / "inhand_baoding.json"
RUN_DIR = ROOT / "runs" / "inhand" / "baoding"

NAMES = ("object", "ball2")
# allowed by the brief: radius 13-20 mm, mass 15-60 g, sliding friction 0.5-1.0
DEFAULT_CHOICES = {"radius": 0.016, "mass": 0.03, "friction": 0.8,
                   "start_hand": [[0.032, -0.024, -0.093], [-0.010, -0.024, -0.095]]}

# cup posture from INHAND_COMMON.md (both balls rest over the finger bases)
Q_CUP = np.array([0.3, -0.9, 0.3, 0.3,
                  0.55, 0.0, 0.5, 0.3,
                  0.55, 0.0, 0.5, 0.3,
                  0.55, 0.0, 0.5, 0.3,
                  0.6, 0.0, 0.55, 0.3])
# start / base posture used here: the cup posture with the thumb adducted (cmc_abd -0.9 -> +0.3). With the original
# cup thumb the thumb-side ball escapes through the thumb-index web as soon as the fingers move.
Q_BASE = Q_CUP.copy()
Q_BASE[1] = 0.3

# ---------------------------------------------------------------- the motion
# parameter vector (all open loop, a function of time only)
PARAM_NAMES = [
    "freq",        # Hz, one cycle of the wave
    "flex_amp",    # rad, finger flexion synergy amplitude (applied to MCP; PIP, DIP scaled)
    "flex_off",    # rad, offset added to the cup flexion (all fingers)
    "flex_grad",   # amplitude gradient index -> pinky (amp_i = flex_amp * (1 + flex_grad * (i - 1.5) / 1.5))
    "wave_dphi",   # rad, phase step from finger to finger (index -> pinky)
    "pip_ratio",   # PIP amplitude / MCP amplitude (DIP = 0.6 * PIP)
    "abd_amp",     # rad, abduction amplitude (all fingers, same wave)
    "abd_phase",   # rad, abduction phase relative to flexion
    "abd_off",     # rad, abduction offset (spread)
    "th_flex_amp", # rad, thumb cmc_flex amplitude
    "th_abd_amp",  # rad, thumb cmc_abd amplitude
    "th_phase",    # rad, thumb phase relative to the index finger
    "th_mcp_amp",  # rad, thumb mcp + ip amplitude
    "th_flex_off", # rad, thumb cmc_flex offset
    "th_abd_off",  # rad, thumb cmc_abd offset
]
X0 = np.array([0.8, 0.6, 0.0, 0.0, -1.2, 0.8, 0.15, 1.57, 0.0, 0.3, 0.3, 0.0, 0.3, 0.0, 0.0])
SIGMA0 = np.array([0.3, 0.15, 0.1, 0.4, 0.8, 0.3, 0.1, 1.5, 0.1, 0.15, 0.15, 1.5, 0.15, 0.15, 0.15])
LO = np.array([0.2, 0.0, -0.4, -1.0, -3.2, 0.0, 0.0, -6.3, -0.3, 0.0, 0.0, -6.3, 0.0, -0.6, -0.6])
HI = np.array([2.5, 1.0, 0.5, 1.0, 3.2, 1.6, 0.5, 6.3, 0.3, 0.8, 0.8, 6.3, 0.8, 0.8, 0.4])


class BaodingGait:
    """q(t) = cup posture + a travelling flexion / abduction wave over the four fingers + a thumb oscillation."""

    def __init__(self, x, q_base: np.ndarray = Q_BASE, ramp: float = 0.8):
        self.p = dict(zip(PARAM_NAMES, np.asarray(x, float)))
        self.q_base, self.ramp = np.asarray(q_base, float), float(ramp)

    def __call__(self, t: float, rig=None) -> np.ndarray:
        p = self.p
        fade = min(t / self.ramp, 1.0) if self.ramp > 0 else 1.0
        w = 2.0 * np.pi * p["freq"] * t
        q = self.q_base.copy()
        for i in range(4):                       # index, middle, ring, pinky
            j = 4 + 4 * i
            amp = p["flex_amp"] * (1.0 + p["flex_grad"] * (i - 1.5) / 1.5)
            ph = w - i * p["wave_dphi"]
            s = fade * amp * np.sin(ph)
            q[j] += fade * p["flex_off"] + s
            q[j + 2] += fade * p["flex_off"] + p["pip_ratio"] * s
            q[j + 3] += 0.6 * p["pip_ratio"] * s
            # abduction (sign as in the vendor model); the offset fans the fingers symmetrically
            q[j + 1] += fade * p["abd_off"] * (1.5 - i) / 1.5 + fade * p["abd_amp"] * np.sin(ph + p["abd_phase"])
        th = w + p["th_phase"]
        q[0] += fade * p["th_flex_off"] + fade * p["th_flex_amp"] * np.sin(th)
        q[1] += fade * p["th_abd_off"] + fade * p["th_abd_amp"] * np.cos(th)
        q[2] += fade * p["th_mcp_amp"] * np.sin(th)
        q[3] += fade * p["th_mcp_amp"] * np.sin(th)
        return q


# ---------------------------------------------------------------- objects and rig

def ball_specs(ch: dict, offsets: Optional[np.ndarray] = None) -> list:
    r, m, mu = ch["radius"], ch["mass"], ch["friction"]
    specs = []
    for k, (name, p) in enumerate(zip(NAMES, ch["start_hand"])):
        p = np.array(p, float)
        if offsets is not None:
            p = p + offsets[k]
        rgba = (0.85, 0.33, 0.2, 1.0) if k == 0 else (0.2, 0.45, 0.85, 1.0)
        specs.append(ObjectSpec(shape="sphere", size=(r,), mass=m, name=name, pos=tuple(hand_to_world(p)),
                                quat=(1.0, 0.0, 0.0, 0.0), friction=(mu, 0.01, 0.002), rgba=rgba))
    return specs


def make_rig(ch: Optional[dict] = None, offsets=None) -> InHandRig:
    return InHandRig(ball_specs(ch or load_config()["choices"], offsets))


def in_hand(p: np.ndarray) -> bool:
    return bool(-0.09 < p[1] < 0.01 and abs(p[0]) < 0.09 and -0.21 < p[2] < -0.02)


def pair_angle(pa: np.ndarray, pb: np.ndarray) -> np.ndarray:
    """Angle of (ball2 - object) in the palm plane (hand x-z), unwrapped."""
    d = pb - pa
    return np.unwrap(np.arctan2(d[..., 2], d[..., 0]))


# ---------------------------------------------------------------- evaluation

def run(rig: InHandRig, x, T: float, recorder=None, early_stop: bool = True) -> dict:
    rig.reset(Q_BASE, settle=0.6)
    gait = BaodingGait(x)
    stop = (lambda r: not (in_hand(r.obj_pos_hand(NAMES[0])) and in_hand(r.obj_pos_hand(NAMES[1])))) \
        if early_stop else None
    return rig.rollout(gait, T, recorder=recorder, stop=stop)


def metrics(out: dict, T: float) -> dict:
    pa, pb = out["pos"][NAMES[0]], out["pos"][NAMES[1]]
    t = out["t"]
    ok = np.array([in_hand(a) and in_hand(b) for a, b in zip(pa, pb)])
    n_ok = int(np.argmin(ok)) if not ok.all() else len(ok)
    ang = pair_angle(pa, pb)
    a_ok = ang[:max(n_ok, 1)]
    rot = float(np.degrees(a_ok[-1] - a_ok[0]))
    # time at which |rotation| first reaches 360 deg (while both are in the hand)
    reach = np.nonzero(np.abs(np.degrees(a_ok - a_ok[0])) >= 360.0)[0]
    dist = np.linalg.norm(pb - pa, axis=1)
    return {
        "T_requested": T, "T_simulated": float(t[-1]) if len(t) else 0.0,
        "both_in_hand_until": float(t[n_ok - 1]) if n_ok > 0 else 0.0,
        "both_in_hand_whole_run": bool(ok.all() and t[-1] >= T - 0.02),
        "rotation_deg": abs(rot), "rotation_signed_deg": rot,
        "max_abs_rotation_deg": float(np.degrees(np.max(np.abs(a_ok - a_ok[0])))),
        "rate_deg_per_s": abs(rot) / max(float(t[n_ok - 1]) if n_ok else 1e-9, 1e-9),
        "t_reach_360": float(t[reach[0]]) if len(reach) else None,
        "ball_distance_mm_min_max": [float(1e3 * dist[:n_ok].min()), float(1e3 * dist[:n_ok].max())] if n_ok else None,
        "max_height_above_palm_mm": float(1e3 * (-0.006 - min(pa[:n_ok, 1].min(), pb[:n_ok, 1].min()))) if n_ok else None,
    }


def evaluate(params, T: float = 20.0, seed: int = 0, video: Optional[str] = None, ch: Optional[dict] = None,
             stills_dir: Optional[str] = None, perturb: bool = False) -> dict:
    """Run the motion for T seconds and return the task numbers. seed > 0 with perturb=True: start positions
    +-3 mm and friction drawn from [0.5, 1.0]."""
    ch = dict(ch or load_config()["choices"])
    offsets = None
    if perturb:
        rng = np.random.default_rng(seed)
        offsets = rng.uniform(-0.003, 0.003, (2, 3))
        offsets[:, 1] = -np.abs(offsets[:, 1])        # height only upwards (never start inside the hand)
        ch["friction"] = float(rng.uniform(0.5, 1.0))
    rig = make_rig(ch, offsets)
    rec = None
    if video or stills_dir:
        rec = close_up_recorder(rig, path=video, stills_dir=stills_dir)
    if rec is not None and stills_dir:
        times = list(np.linspace(0.0, T - 0.1, 8)) if T > 1 else [0.0]
        base = BaodingGait(params)

        def policy(t, r, _times=times):
            if _times and t >= _times[0]:
                _times.pop(0)
                rec.still(f"still_t{t:05.2f}.png", f"t={t:5.2f}s")
            return base(t, r)
        rig.reset(Q_BASE, settle=0.6)
        out = rig.rollout(policy, T, recorder=rec)
    else:
        out = run(rig, params, T, recorder=rec, early_stop=False)
    m = metrics(out, T)
    m["friction"] = ch["friction"]
    q = out["q"]
    dq = np.diff(q, axis=0) / rig.control_dt
    m["peak_joint_speed_rad_s"] = float(np.abs(dq).max())
    qd = np.array([BaodingGait(params)(tt) for tt in np.arange(0, T, 0.01)])
    m["peak_target_speed_rad_s"] = float(np.abs(np.diff(qd, axis=0) / 0.01).max())
    m["success"] = bool(m["both_in_hand_whole_run"] and m["t_reach_360"] is not None and m["t_reach_360"] <= 20.0)
    if rec is not None:
        rec.close()
    m["_out"] = out
    return m


# ---------------------------------------------------------------- search

_RIG = None
_SEARCH_T = 6.0


def fitness(x) -> float:
    """Net rotation of the ball pair (deg, either direction) with shaping; early stop when a ball leaves."""
    global _RIG
    if _RIG is None:
        _RIG = make_rig()
    return _fitness_on(_RIG, x)


_RIGS = None
N_ROBUST = 3


def _perturbed(seed: int):
    rng = np.random.default_rng(1000 + seed)
    off = rng.uniform(-0.003, 0.003, (2, 3))
    off[:, 1] = -np.abs(off[:, 1])
    ch = dict(load_config()["choices"])
    ch["friction"] = float(rng.uniform(0.5, 1.0))
    return ch, off


def fitness_robust(x) -> float:
    """Mean minus half the spread of the fitness over N_ROBUST perturbed starts (positions +-3 mm, friction 0.5-1.0);
    the seeds differ from the ones used by --robust."""
    global _RIGS
    if _RIGS is None:
        _RIGS = [make_rig(*_perturbed(s)) for s in range(N_ROBUST)]
    f = np.array([_fitness_on(r, x) for r in _RIGS])
    return float(f.mean() - 0.5 * f.std())


def _fitness_on(rig, x) -> float:
    out = run(rig, x, _SEARCH_T, early_stop=True)
    pa, pb = out["pos"][NAMES[0]], out["pos"][NAMES[1]]
    t = out["t"]
    ang = pair_angle(pa, pb)
    rot = np.degrees(ang - ang[0])
    net = abs(rot[-1])
    # shaping: best one-sided excursion (rewards a half swap even if it comes back), mild
    excursion = max(rot.max(), -rot.min())
    frac = t[-1] / _SEARCH_T
    left = frac < 0.999
    # rolling, not flinging: a ball centre more than ~8 mm above its resting height (y = -0.022) is penalised
    # (otherwise the search finds motions that throw one ball over the other, which also turns the projected line)
    exc = np.maximum(0.0, -np.minimum(pa[:, 1], pb[:, 1]) - 0.030)
    lift = 1e3 * exc.mean() * 20.0 + (100.0 if exc.max() > 0.012 else 0.0)
    return float(net + 0.25 * excursion - (200.0 * (1.0 - frac) + 100.0 if left else 0.0) - lift)


# ---------------------------------------------------------------- config

def load_config() -> dict:
    if CONFIG.exists():
        return json.loads(CONFIG.read_text())
    return {"choices": DEFAULT_CHOICES, "params": dict(zip(PARAM_NAMES, X0.tolist()))}


def save_config(cfg: dict) -> None:
    CONFIG.parent.mkdir(parents=True, exist_ok=True)
    CONFIG.write_text(json.dumps(cfg, indent=2))


def params_vec(cfg: dict) -> np.ndarray:
    return np.array([cfg["params"][k] for k in PARAM_NAMES], float)


def _clean(m: dict) -> dict:
    return {k: v for k, v in m.items() if not k.startswith("_")}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--video", type=str, default=None)
    ap.add_argument("--search", action="store_true")
    ap.add_argument("--robust", action="store_true")
    ap.add_argument("--robust_search", action="store_true", help="with --search: fitness over 3 perturbed starts")
    ap.add_argument("--T", type=float, default=20.0)
    ap.add_argument("--iters", type=int, default=8)
    ap.add_argument("--pop", type=int, default=16)
    ap.add_argument("--search_T", type=float, default=6.0)
    ap.add_argument("--sigma_scale", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    cfg = load_config()
    x = params_vec(cfg)
    if a.search:
        global _SEARCH_T
        _SEARCH_T = a.search_T
        fit = fitness_robust if a.robust_search else fitness
        f0 = fit(x)
        print(f"start fitness {f0:.2f}")
        bx, bf, hist = cem(fit, x, SIGMA0 * a.sigma_scale, iters=a.iters, pop=a.pop, elite=max(a.pop // 4, 2),
                           workers=2, seed=a.seed, lo=LO, hi=HI)
        if bf > f0:
            cfg["params"] = dict(zip(PARAM_NAMES, [float(v) for v in bx]))
            cfg["search_fitness"] = bf
            cfg["search_T"] = _SEARCH_T
            save_config(cfg)
            print("saved", cfg["params"])
        else:
            print("no improvement over the start")
        x = params_vec(cfg)
    if a.eval or a.video:
        stills = str(RUN_DIR / "stills") if a.video else None
        m = evaluate(x, a.T, video=a.video, stills_dir=stills)
        print(json.dumps(_clean(m), indent=1))
        if a.video:
            RUN_DIR.mkdir(parents=True, exist_ok=True)
            (RUN_DIR / "result.json").write_text(json.dumps(_clean(m), indent=1))
    if a.robust:
        rows = []
        for s in range(1, 11):
            m = evaluate(x, a.T, seed=s, perturb=True)
            rows.append(_clean(m))
            print(f"seed {s}: mu {m['friction']:.2f} rot {m['rotation_deg']:7.1f} in-hand-until "
                  f"{m['both_in_hand_until']:5.2f} success {m['success']}")
        RUN_DIR.mkdir(parents=True, exist_ok=True)
        (RUN_DIR / "robustness.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
