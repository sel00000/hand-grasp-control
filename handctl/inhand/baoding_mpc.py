"""In-hand task BAODING with feedback: sampling MPC (handctl.inhand.mpc) rolls two balls around each other on the
upturned palm. Every plan step the controller reads the full simulator state of the plant (ball positions and
velocities, joint states) - on a real hand that is a camera / tactile estimate - and plans a short horizon ahead by
rolling out a planning copy of the rig that always has the NOMINAL ball model (radius 16 mm, 30 g, friction 0.8).

    python -m handctl.inhand.baoding_mpc --eval [--T 20] [--seed k] [--video PATH]   # one episode, nominal plant
    python -m handctl.inhand.baoding_mpc --robust [--T 20] [--seeds 1-10]           # start +-3 mm, model mismatch
    (--variant NAME picks an override set from configs/inhand_baoding_mpc.json; results append to
     runs/inhand/baoding_mpc/episodes.jsonl after every episode)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Optional

import mujoco
import numpy as np

from .baoding import NAMES, Q_BASE, BaodingGait, ball_specs, in_hand, load_config as load_baoding_config, \
    pair_angle, params_vec
from .mpc import MPCConfig, SamplingMPC
from .rig import InHandRig, close_up_recorder, hand_to_world

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs" / "inhand_baoding_mpc.json"
RUN_DIR = ROOT / "runs" / "inhand" / "baoding_mpc"

REST_Y = -0.022            # hand-frame y of a resting ball centre (palm surface -0.006 + radius 0.016)
STRICT_HEIGHT = 0.010      # m above rest, strict success limit
NOMINAL = {"radius": 0.016, "mass": 0.03, "friction": 0.8}


# ---------------------------------------------------------------- the action space and the reward

def action_matrix(kind: str) -> np.ndarray:
    """(20, m) joint offsets per action component."""
    cols = []
    if kind == "syn8":
        for i in range(4):                       # per-finger flexion synergy: mcp 1, pip 0.6, dip 0.36
            c = np.zeros(20)
            c[4 + 4 * i], c[6 + 4 * i], c[7 + 4 * i] = 1.0, 0.6, 0.36
            cols.append(c)
        c = np.zeros(20)                         # common abduction of the four fingers
        c[[5, 9, 13, 17]] = 1.0
        cols.append(c)
        for j in ([0], [1], [2, 3]):             # thumb cmc_flex, cmc_abd, mcp + ip
            c = np.zeros(20)
            c[j] = 1.0
            cols.append(c)
    else:
        raise ValueError(kind)
    return np.array(cols).T


class BaodingProblem:
    """Actions: offsets in the synergy space added to the base posture (or to a scaled copy of the open-loop
    gait of baoding.py, the periodic prior). Observations: both ball centres in the hand frame."""

    def __init__(self, pc: dict, gait_params: Optional[np.ndarray] = None):
        self.pc = pc
        self.A = action_matrix(pc["action"])
        self.n_action = self.A.shape[1]
        self.direction = float(pc["direction"])
        self.prior_scale = float(pc.get("prior_scale", 0.0))
        self.gait = BaodingGait(gait_params) if (self.prior_scale > 0 and gait_params is not None) else None
        self.w = pc["weights"]
        self.dt = 0.01

    def base(self, t: float) -> np.ndarray:
        if self.gait is None:
            return Q_BASE
        return Q_BASE + self.prior_scale * (self.gait(t) - Q_BASE)

    def action_to_q(self, u, t: float) -> np.ndarray:
        return self.base(t) + self.A @ u

    def observe(self, rig) -> np.ndarray:
        return np.concatenate([rig.obj_pos_hand(NAMES[0]), rig.obj_pos_hand(NAMES[1])])

    def inside(self, o) -> bool:
        m = self.pc["margin"]
        return all(-0.09 + m < p[1] < 0.01 and abs(p[0]) < 0.09 - m and -0.21 + m < p[2] < -0.02 - m
                   for p in (o[:3], o[3:]))

    def terminate(self, o) -> bool:
        return not self.inside(o)

    def reward(self, obs: np.ndarray, n_total: int, q_seq: np.ndarray) -> float:
        w, dt = self.w, self.dt
        pa, pb = obs[:, :3], obs[:, 3:]
        ang = pair_angle(pa, pb)
        prog = self.direction * np.degrees(ang[-1] - ang[0])
        if w.get("progress_cap_deg_s"):          # no extra reward for spinning faster than the cap
            prog = min(prog, w["progress_cap_deg_s"] * (len(obs) - 1) * dt)
        r = w["progress"] * prog
        h = np.maximum(0.0, -np.stack([pa[:, 1], pb[:, 1]], 1) + REST_Y - w["height_free"]) * 1e3   # mm
        r -= w["height"] * np.sum(h ** 2) * dt
        dp = 1e3 * np.hypot(pb[:, 0] - pa[:, 0], pb[:, 2] - pa[:, 2])
        r -= w["overlap"] * np.sum(np.maximum(0.0, w["d_min_mm"] - dp) ** 2) * dt
        r -= w["apart"] * np.sum(np.maximum(0.0, dp - w["d_max_mm"]) ** 2) * dt
        if w.get("center"):                      # keep the pair's midpoint near the palm centre
            mid = 0.5 * (pa + pb)
            c = np.array(self.pc["center_hand"])
            e = 1e3 * np.hypot(mid[:, 0] - c[0], mid[:, 2] - c[2]) - w["center_free_mm"]
            r -= w["center"] * np.sum(np.maximum(0.0, e) ** 2) * dt
        if w.get("track"):
            # moving "carrot": each ball should sit on a circle about the palm centre, at the pair angle measured at
            # the start of the rollout plus a lead, advancing at track_rate in the fixed direction
            c = np.array(self.pc["center_hand"])
            tau = np.arange(len(obs)) * dt
            th = ang[0] + self.direction * np.radians(w["track_lead_deg"] + w["track_rate_deg_s"] * tau)
            rr = 0.5e-3 * w["track_diam_mm"]
            u = np.stack([np.cos(th), np.sin(th)], 1)           # direction object -> ball2 in (x, z)
            ea = pa[:, [0, 2]] - (c[[0, 2]] - rr * u)
            eb = pb[:, [0, 2]] - (c[[0, 2]] + rr * u)
            r -= w["track"] * 1e6 * np.sum(np.sum(ea ** 2, 1) + np.sum(eb ** 2, 1)) * dt
        if len(obs) - 1 < n_total or not self.inside(obs[-1]):
            r -= w["leave"] * (1.0 + (n_total - (len(obs) - 1)) / n_total)
        if len(q_seq) > 1:
            r -= w["speed"] * float(np.sum(np.diff(q_seq, axis=0) ** 2))
        return float(r)


# ---------------------------------------------------------------- config

def load_config(variant: Optional[str] = None) -> dict:
    cfg = json.loads(CONFIG.read_text())
    if variant:
        ov = cfg["variants"][variant]
        cfg["mpc"] = {**cfg["mpc"], **ov.get("mpc", {})}
        pc = {**cfg["problem"], **{k: v for k, v in ov.get("problem", {}).items() if k != "weights"}}
        pc["weights"] = {**cfg["problem"]["weights"], **ov.get("problem", {}).get("weights", {})}
        cfg["problem"] = pc
    return cfg


def mpc_config(cfg: dict, seed: int) -> MPCConfig:
    return MPCConfig(**{**cfg["mpc"], "seed": seed})


# ---------------------------------------------------------------- rigs (built once per process, reused)

def make_nominal_rig() -> InHandRig:
    """The planner's model: nominal balls at the nominal start."""
    return InHandRig(ball_specs({**load_baoding_config()["choices"], **NOMINAL}))


def set_balls(rig: InHandRig, mass: float, friction: float, friction_rules: bool = False) -> None:
    """Change the plant's ball mass (inertia scaled with it) and sliding friction in place, then recompute the
    model constants that depend on them (mj_setConst), instead of building a new rig per episode.
    friction_rules=False (as ObjectSpec's default): MuJoCo takes the larger friction of two touching geoms, so the
    ball-hand contacts keep the pads' 1.0 and only ball-ball contact sees `friction`. friction_rules=True (as
    ObjectSpec(friction_rules=True)): the balls' geoms get priority 1, so `friction` is the friction of every
    contact a ball has, ball-hand included."""
    m = rig.world.model
    for n in NAMES:
        b = m.body(n).id
        g = m.geom(f"{n}_geom").id
        k = mass / float(m.body_mass[b])
        m.body_mass[b] = mass
        m.body_inertia[b] *= k
        m.geom_friction[g, 0] = friction
        m.geom_priority[g] = 1 if friction_rules else 0
    mujoco.mj_setConst(m, rig.world.data)


def start_poses(offsets: Optional[np.ndarray]) -> dict:
    ch = load_baoding_config()["choices"]
    poses = {}
    for k, (n, p) in enumerate(zip(NAMES, ch["start_hand"])):
        p = np.array(p, float) + (offsets[k] if offsets is not None else 0.0)
        poses[n] = (hand_to_world(p), np.array([1.0, 0.0, 0.0, 0.0]))
    return poses


def perturbation(seed: int) -> tuple:
    """Same start offsets and friction draw as `baoding.py --robust` for this seed, then the mass (+-20 %)."""
    rng = np.random.default_rng(seed)
    off = rng.uniform(-0.003, 0.003, (2, 3))
    off[:, 1] = -np.abs(off[:, 1])
    mu = float(rng.uniform(0.5, 1.0))
    mass = float(NOMINAL["mass"] * rng.uniform(0.8, 1.2))
    return off, mu, mass


# ---------------------------------------------------------------- one episode

def episode(plant: InHandRig, mpc: SamplingMPC, problem: BaodingProblem, T: float, offsets=None,
            recorder=None, stills: Optional[list] = None, log=print, stop_on_leave: bool = True) -> dict:
    plant.reset(Q_BASE, settle=0.6, object_poses=start_poses(offsets))
    mpc.reset()
    n_plan = int(round(T / mpc.cfg.plan_dt))
    rows = {"t": [], "q": [], "qd": [], "pa": [], "pb": []}
    t0 = plant.world.time
    tick = {"k": 0, "next_log": 1.0, "stills": list(stills or [])}
    wall0 = time.perf_counter()
    rest = [plant.obj_pos_hand(n).copy() for n in NAMES]

    def on_control(rig, q):
        t = rig.world.time - t0
        rows["t"].append(t)
        rows["q"].append(rig.q())
        rows["qd"].append(np.array(q))
        rows["pa"].append(rig.obj_pos_hand(NAMES[0]))
        rows["pb"].append(rig.obj_pos_hand(NAMES[1]))
        if recorder is not None:
            if tick["stills"] and t >= tick["stills"][0] - 1e-9:
                tick["stills"].pop(0)
                recorder.still(f"still_t{t:05.2f}.png", f"t={t:5.2f}s")
            if tick["k"] % 4 == 0:
                recorder.add_frame(f"t={t:5.2f}s  MPC")
        tick["k"] += 1

    left = False
    for k in range(n_plan):
        t = plant.world.time - t0
        mpc.step(plant, t, on_control)
        t = plant.world.time - t0
        if t >= tick["next_log"] - 1e-9:
            tick["next_log"] += 1.0
            pa, pb = np.array(rows["pa"]), np.array(rows["pb"])
            ang = np.degrees(pair_angle(pa, pb))
            hmax = 1e3 * (-min(pa[:, 1].min(), pb[:, 1].min()) - (-REST_Y))
            if log:
                log(f"  t {t:5.1f}s rot {ang[-1] - ang[0]:8.1f} deg  max h {hmax:5.1f} mm  "
                    f"R_max {mpc.stats['R_max']:8.1f} n_eff {mpc.stats['n_eff']:4.1f}  "
                    f"wall {time.perf_counter() - wall0:6.1f}s")
                sys.stdout.flush()
        if stop_on_leave and not (in_hand(rows["pa"][-1]) and in_hand(rows["pb"][-1])):
            left = True
            break
    out = {k: np.array(v) for k, v in rows.items()}
    m = metrics(out, T, plant.control_dt)
    m["stopped_early_ball_left"] = left
    m["rest_height_measured_mm"] = [float(1e3 * (-p[1] + REST_Y)) for p in rest]
    m["wall_s"] = time.perf_counter() - wall0
    m["_out"] = out
    return m


def metrics(out: dict, T: float, dt: float) -> dict:
    pa, pb, t = out["pa"], out["pb"], out["t"]
    ok = np.array([in_hand(a) and in_hand(b) for a, b in zip(pa, pb)])
    n_ok = len(ok) if ok.all() else int(np.argmin(ok))
    whole = bool(ok.all() and len(t) and t[-1] >= T - 0.02)
    ang = np.degrees(pair_angle(pa, pb))
    rel = ang - ang[0]
    a_ok = rel[:max(n_ok, 1)]
    h = -np.minimum(pa[:, 1], pb[:, 1]) + REST_Y                  # m above rest, the higher ball
    h_ok = h[:max(n_ok, 1)]
    # rotation "in one direction": the net signed rotation over the run (both balls in the hand)
    net = float(a_ok[-1])
    max_one_dir = float(max(a_ok.max(), -a_ok.min()))
    qd, q = out["qd"], out["q"]
    at = {}
    for s in (5.0, 10.0, 15.0, 20.0, 30.0, 40.0, 50.0, 60.0):
        if s <= T + 1e-9:
            i = int(np.searchsorted(t, s - 1e-9))
            at[f"{s:g}"] = float(rel[i]) if i < len(rel) and i < n_ok else None
    m = {
        "T_requested": T, "T_simulated": float(t[-1]) if len(t) else 0.0,
        "both_in_hand_until": float(t[n_ok - 1]) if n_ok else 0.0,
        "both_in_hand_whole_run": whole,
        "rotation_signed_deg": net, "rotation_deg": abs(net), "max_one_direction_deg": max_one_dir,
        "revolutions": abs(net) / 360.0,
        "angle_at_s_deg": at,
        "max_height_above_rest_mm": float(1e3 * h_ok.max()),
        "time_above_strict_height_s": float(np.sum(h_ok > STRICT_HEIGHT) * dt),
        "ball_planar_distance_mm_min_max": [float(1e3 * np.hypot(*(pb - pa)[:n_ok][:, [0, 2]].T).min()),
                                            float(1e3 * np.hypot(*(pb - pa)[:n_ok][:, [0, 2]].T).max())]
        if n_ok else None,
        "peak_commanded_speed_rad_s": float(np.abs(np.diff(qd, axis=0) / dt).max()) if len(qd) > 1 else 0.0,
        "peak_measured_speed_rad_s": float(np.abs(np.diff(q, axis=0) / dt).max()) if len(q) > 1 else 0.0,
    }
    m["success_lenient"] = bool(whole and abs(net) >= 360.0)
    m["success_strict"] = bool(m["success_lenient"] and m["max_height_above_rest_mm"] <= 1e3 * STRICT_HEIGHT)
    return m


def _clean(m: dict) -> dict:
    return {k: v for k, v in m.items() if not k.startswith("_")}


def _append(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(row) + "\n")


def _parse_seeds(s: str) -> list:
    if "-" in s:
        a, b = s.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(v) for v in s.split(",")]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--robust", action="store_true")
    ap.add_argument("--T", type=float, default=20.0)
    ap.add_argument("--seed", type=int, default=0, help="seed of the MPC's sampling noise")
    ap.add_argument("--seeds", type=str, default="1-10", help="--robust: perturbation seeds")
    ap.add_argument("--video", type=str, default=None)
    ap.add_argument("--variant", type=str, default=None)
    ap.add_argument("--jsonl", type=str, default=str(RUN_DIR / "episodes.jsonl"))
    ap.add_argument("--result", type=str, default=None, help="--eval: also write the numbers to this json")
    ap.add_argument("--robust_out", type=str, default=None, help="--robust: write all rows to this json")
    ap.add_argument("--mode", choices=("start", "mismatch"), default="mismatch",
                    help="--robust: start = start +-3 mm only; mismatch = start +-3 mm and plant balls with "
                         "friction 0.5-1.0 on every contact (friction_rules) and mass 30 g +-20 %%")
    a = ap.parse_args(argv)
    cfg = load_config(a.variant)
    gp = params_vec(load_baoding_config())
    problem = BaodingProblem(cfg["problem"], gp)
    mpc = SamplingMPC(mpc_config(cfg, a.seed), problem, make_nominal_rig)
    plant = make_nominal_rig()
    jsonl = Path(a.jsonl)
    head = {"variant": a.variant, "mpc": cfg["mpc"], "problem": cfg["problem"], "mpc_seed": a.seed}
    try:
        if a.eval:
            rec = None
            stills = None
            if a.video:
                RUN_DIR.mkdir(parents=True, exist_ok=True)
                rec = close_up_recorder(plant, path=a.video, stills_dir=str(Path(a.video).parent / "stills"))
                stills = list(np.linspace(0.05, a.T - 0.1, 8))
            print(f"eval T={a.T} variant={a.variant} seed={a.seed}", flush=True)
            m = episode(plant, mpc, problem, a.T, recorder=rec, stills=stills, stop_on_leave=rec is None)
            if rec is not None:
                rec.close()
            row = {**head, "kind": "eval", "plant": dict(NOMINAL), **_clean(m)}
            _append(jsonl, row)
            print(json.dumps(_clean(m), indent=1), flush=True)
            if a.result:
                Path(a.result).parent.mkdir(parents=True, exist_ok=True)
                Path(a.result).write_text(json.dumps(row, indent=1))
        if a.robust:
            rows = []
            nominal_mass = NOMINAL["mass"]
            for s in _parse_seeds(a.seeds):
                off, mu, mass = perturbation(s)
                if a.mode == "mismatch":       # plant: ball friction applies to EVERY contact (ball-hand too)
                    set_balls(plant, mass, mu, friction_rules=True)
                    plant_desc = {"friction_all_ball_contacts": mu, "mass": mass, "friction_rules": True}
                else:                          # start perturbed only, plant model nominal
                    set_balls(plant, NOMINAL["mass"], NOMINAL["friction"], friction_rules=False)
                    plant_desc = {"ball_hand_friction": 1.0, "ball_ball_friction": NOMINAL["friction"],
                                  "mass": NOMINAL["mass"], "friction_rules": False}
                print(f"robust[{a.mode}] seed {s}: {plant_desc}", flush=True)
                m = episode(plant, mpc, problem, a.T, offsets=off)
                row = {**head, "kind": "robust_" + a.mode, "perturb_seed": s, "plant": plant_desc,
                       "offsets_mm": (1e3 * off).tolist(), **_clean(m)}
                _append(jsonl, row)
                rows.append(row)
                print(f"seed {s} [{a.mode}]: rot {m['rotation_signed_deg']:7.1f} "
                      f"in-hand-until {m['both_in_hand_until']:5.2f} max h {m['max_height_above_rest_mm']:5.1f} mm "
                      f"lenient {m['success_lenient']} strict {m['success_strict']}", flush=True)
            set_balls(plant, nominal_mass, NOMINAL["friction"], friction_rules=False)
            if a.robust_out:
                Path(a.robust_out).write_text(json.dumps(rows, indent=1))
            print(f"robust: strict {sum(r['success_strict'] for r in rows)}/{len(rows)}, "
                  f"lenient {sum(r['success_lenient'] for r in rows)}/{len(rows)}", flush=True)
    finally:
        mpc.close()


if __name__ == "__main__":
    main()
