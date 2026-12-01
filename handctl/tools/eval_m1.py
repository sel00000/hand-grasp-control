"""Milestone M1 evaluation (docs/pipeline.md section 7): three basic solids x N trials of
grasp-carry-place with scripted closing, and the contact force per force class.

    python -m handctl.tools.eval_m1 --trials 20 --workers 3

Every trial randomises the object's position, yaw, mass and friction. Writes runs/eval_m1/summary.json and
prints two tables: success per object, and the measured holding force per force class.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ..params import CODE_ROOT
from .run_episode import OBJECTS, build

FORCE_FINGERS = {"tripod": (1, 2), "quad": (1, 2, 3)}
POWER_MASS_SCALE = 2.5        # the POWER trials carry objects 2.5 times heavier (0.15 - 0.25 kg)
# --rough: calibration errors and sensor noise instead of the exact model (review finding 7)
ROUGH = {"sim": {"calib_k_scale": 1.25, "calib_friction_scale": 0.7, "encoder_noise": 0.0005, "fit_noise": 0.003,
                  "table_noise": 0.002, "fit_size_noise": 0.05, "vision_none_prob": 0.3},
         "regulator": {"gravity_scale": 0.85}, "arm": {"f_ext_noise": 0.08}}


def _first_failure(transitions):
    """Reason of the first RECOVER or SAFE transition of an episode (None if there was none)."""
    from .eval_objects import first_failure            # (imported here: eval_objects imports this module)
    return first_failure(transitions)


def one_trial(job: dict) -> dict:
    rng = np.random.default_rng(job["seed"])
    name = job["object"]
    xy = rng.uniform(-0.015, 0.015, 2)
    yaw = float(rng.uniform(-0.4, 0.4)) if name == "box" else 0.0
    m_hat = OBJECTS[name]["mass"] * job.get("mass_scale", 1.0)       # what is announced: the heavy object, not the draw
    mass = m_hat * float(rng.uniform(0.8, 1.2))
    mu = float(rng.uniform(0.6, 1.0))
    overrides = {"sim": {"tactile": True}, "regulator": {"use_tactile": True}} if job.get("tactile") else None
    if job.get("rough"):
        overrides = ROUGH
    runner, world = build(name, job["cls"], mass=mass, xy=xy, yaw=yaw, mu=mu, seed=job["seed"], overrides=overrides,
                          m_hat=m_hat)
    res = runner.run(60.0)
    m = res.metrics
    plan = runner.seq.plan
    ff = FORCE_FINGERS.get(plan.taxonomy_id, (1, 2)) if plan is not None else (1, 2)
    hold = m.get("P7_CARRY_f_mean")
    return {"object": name, "cls": job["cls"], "seed": job["seed"], "success": bool(res.success),
            "end": res.phase + ("/" + res.sub if res.sub else ""), "reason": res.safe_reason,
            "first_failure": _first_failure(res.transitions),
            "t_end": round(res.t_end, 2), "mass": round(mass, 4), "m_hat": round(m_hat, 4), "mu": round(mu, 2),
            "release_drop": m.get("release_drop"), "touching_at_release": m.get("touching_at_release"),
            "dropped_in_carry": m.get("dropped_in_carry"), "carry_drops": m.get("carry_drops"),
            "peak_support": m.get("peak_support"),
            "retries": runner.seq.retries_used, "replans": runner.seq.replans_used, "scale": runner.seq.scale,
            "hold_force_finger": float(np.mean([hold[i] for i in ff])) if hold else None,
            "hold_force_thumb": float(hold[0]) if hold else None,
            "grasp_peak": float(np.max(m["P4_GRASP_f_max"])) if "P4_GRASP_f_max" in m else None,
            "carry_slip_mm": m.get("carry_slip_mm")}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--class-trials", type=int, default=6, help="trials per object for the GENTLE / POWER comparison")
    ap.add_argument("--tactile", action="store_true")
    ap.add_argument("--rough", action="store_true",
                    help="regulator stiffness +25 %%, friction -30 %%, gravity model 85 %%, encoder / force / pose noise")
    ap.add_argument("--out", default=str(CODE_ROOT / "runs" / "eval_m1"))
    a = ap.parse_args(argv)
    jobs = []
    for name in ("box", "cylinder", "sphere"):
        for k in range(a.trials):
            jobs.append({"object": name, "cls": "FIRM", "seed": 1000 + k, "tactile": a.tactile, "rough": a.rough})
        for cls, mass_scale in (("GENTLE", 1.0), ("POWER", POWER_MASS_SCALE)):
            for k in range(a.class_trials):
                jobs.append({"object": name, "cls": cls, "seed": 2000 + k, "tactile": a.tactile,
                             "mass_scale": mass_scale, "rough": a.rough})
    rows = []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for row in ex.map(one_trial, jobs):
            rows.append(row)
            print(f"{row['object']:9s} {row['cls']:6s} seed {row['seed']}  {'ok  ' if row['success'] else 'FAIL'}"
                  f"  end={row['end']:10s} reason={row['reason']}  t={row['t_end']}", flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    summary = {"success": {}, "force": {}, "rows": rows}
    print("\nsuccess (FIRM, randomised position / yaw / mass / friction)")
    total_ok = total = 0
    for name in ("box", "cylinder", "sphere"):
        sel = [r for r in rows if r["object"] == name and r["cls"] == "FIRM"]
        ok = sum(r["success"] for r in sel)
        total_ok, total = total_ok + ok, total + len(sel)
        summary["success"][name] = [ok, len(sel)]
        print(f"  {name:9s} {ok:2d} / {len(sel)}")
    summary["success"]["all"] = [total_ok, total]
    print(f"  {'all':9s} {total_ok:2d} / {total}  = {100.0 * total_ok / max(total, 1):.1f} %")
    print("\nmeasured contact force during the carry, by force class [N]: mean (min - max) over trials")
    print(f"  (POWER trials carry objects {POWER_MASS_SCALE} times heavier)")
    for cls in ("GENTLE", "FIRM", "POWER"):
        sel = [r for r in rows if r["cls"] == cls]
        v = [r["hold_force_finger"] for r in sel if r["hold_force_finger"] is not None]
        t = [r["hold_force_thumb"] for r in sel if r["hold_force_thumb"] is not None]
        pk = [r["grasp_peak"] for r in sel if r["grasp_peak"] is not None]
        ok, n = sum(r["success"] for r in sel), len(sel)
        if v:
            summary["force"][cls] = {"finger_mean": float(np.mean(v)), "finger_min": float(np.min(v)),
                                     "finger_max": float(np.max(v)), "thumb_mean": float(np.mean(t)),
                                     "grasp_peak_mean": float(np.mean(pk)), "grasp_peak_max": float(np.max(pk)),
                                     "n": len(v), "success": [ok, n]}
            print(f"  {cls:6s} per finger {np.mean(v):4.2f} ({np.min(v):.2f} - {np.max(v):.2f})   thumb {np.mean(t):4.2f}"
                  f"   peak while closing {np.mean(pk):4.2f} (max {np.max(pk):.2f})   completed {ok} of {n}")
        else:
            print(f"  {cls:6s} never carried ({n} trials)")
    with open(out / "summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=1, ensure_ascii=False)
    print("record:", out / "summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
