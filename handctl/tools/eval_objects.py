"""Grasp-carry-place of fragile and small objects (light bulb, egg, grape, strawberry, chopstick) with the gentle
force class, and how far the contact forces stay below a damage limit.

    python -m handctl.tools.eval_objects --trials 10 --workers 3
    python -m handctl.tools.eval_objects --objects egg bulb --force-class FIRM
    python -m handctl.tools.eval_objects --rough        # calibration errors and sensor noise as in eval_m1 --rough
    python -m handctl.tools.eval_objects --mu 0.5 0.7 1.0 --classes GENTLE FIRM   # friction sweep -> sweep.json

Every trial perturbs the object's position (+-10 mm), yaw (where it matters), mass (+-15 %) and friction (+-20 %
around the object's own value; this is the friction of the object against the fingertips).
Writes runs/objects/summary[_<class>][_rough].json and prints a table.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Optional

import numpy as np

from ..params import CODE_ROOT
from .eval_m1 import ROUGH
from .run_episode import OBJECTS, build

DEFAULT = ("bulb", "egg", "grape", "strawberry", "chopstick_square", "chopstick", "chopstick_flat")
YAW = {"egg": 0.5, "strawberry": 0.5, "chopstick_flat": 0.25}       # objects on rests keep their direction


def first_failure(transitions) -> Optional[str]:
    """The reason (text in brackets) of the first RECOVER or SAFE transition of an episode; None if there was none
    (an empty string if that transition carries no reason)."""
    for _, text in transitions:
        if "-> RECOVER" in text or "-> SAFE" in text:
            return text[text.rindex("(") + 1:text.rindex(")")] if text.endswith(")") and "(" in text else ""
    return None


def sweep_jobs(objects, mus, classes, trials: int, rough: bool) -> list:
    """All trials of an evaluation: objects x frictions x classes x trials. mus None = no sweep (every object keeps
    its own friction, +-20 %); otherwise each job carries the friction it sets (+-10 %)."""
    return [{"object": o, "cls": c, "mu_set": None if mu is None else float(mu), "seed": 3000 + k, "rough": rough}
            for o in objects for c in classes for mu in (mus if mus else [None]) for k in range(trials)]


def sweep_tables(rows, objects, mus, classes) -> dict:
    """{class: {object: {friction: {"completed": [ok, n], "peak_mean": mean fingertip force or None}}}}"""
    tables = {}
    for c in classes:
        tables[c] = {}
        for o in objects:
            tables[c][o] = {}
            for mu in mus:
                sel = [r for r in rows if r["object"] == o and r["cls"] == c and r["mu_set"] == float(mu)]
                peaks = [r["peak_contact"] for r in sel if r["peak_contact"] is not None]
                tables[c][o][str(float(mu))] = {"completed": [sum(bool(r["success"]) for r in sel), len(sel)],
                                                "peak_mean": float(np.mean(peaks)) if peaks else None}
    return tables


def one_trial(job: dict) -> dict:
    rng = np.random.default_rng(job["seed"])
    name = job["object"]
    spec = OBJECTS[name]
    xy = rng.uniform(-0.010, 0.010, 2)
    yaw = float(rng.uniform(-1, 1) * YAW.get(name, 0.0))
    mass = spec["mass"] * float(rng.uniform(0.85, 1.15))
    mu_set = job.get("mu_set")
    if mu_set is None:
        mu = spec.get("friction", (0.8,))[0] * float(rng.uniform(0.8, 1.2))
    else:
        mu = mu_set * float(rng.uniform(0.9, 1.1))
    runner, world = build(name, job["cls"], mass=mass, xy=xy, yaw=yaw, mu=mu, seed=job["seed"],
                          overrides=ROUGH if job.get("rough") else None)
    res = runner.run(60.0)
    m = res.metrics
    plan = runner.seq.plan
    hold = m.get("P7_CARRY_f_mean")
    mask = plan.finger_mask if plan is not None else np.zeros(5, bool)
    fingers = [hold[i] for i in range(1, 5) if mask[i]] if hold else []
    return {"object": name, "cls": job["cls"], "seed": job["seed"], "success": bool(res.success),
            "end": res.phase + ("/" + res.sub if res.sub else ""), "reason": res.safe_reason,
            "mass": round(mass, 4), "m_hat": round(float(runner.seq.planner.task.m_hat), 4),
            "mu": round(mu, 3), "mu_set": mu_set,
            "template": plan.taxonomy_id if plan is not None else None, "t_end": round(res.t_end, 2),
            "retries": runner.seq.retries_used, "replans": runner.seq.replans_used,
            "first_failure": first_failure(res.transitions), "scale": round(float(runner.seq.scale), 3),
            "release_drop": m.get("release_drop"), "touching_at_release": m.get("touching_at_release"),
            "dropped_in_carry": m.get("dropped_in_carry"), "carry_drops": m.get("carry_drops"),
            "peak_support": m.get("peak_support"),
            "peak_contact": m.get("peak_contact"), "damage_force": m.get("damage_force"),
            "damaged": m.get("damaged", False), "placed": m.get("placed"),
            "hold_thumb": float(hold[0]) if hold else None,
            "hold_finger": float(np.mean(fingers)) if fingers else None}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--objects", nargs="+", default=list(DEFAULT))
    ap.add_argument("--trials", type=int, default=10)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--force-class", default="GENTLE", choices=["GENTLE", "FIRM", "POWER"])
    ap.add_argument("--rough", action="store_true", help="calibration errors and sensor noise (see eval_m1.ROUGH)")
    ap.add_argument("--mu", type=float, nargs="+", default=None,
                    help="friction sweep: set the object's friction to each of these values (+-10 %%)")
    ap.add_argument("--classes", nargs="+", default=None, choices=["GENTLE", "FIRM", "POWER"],
                    help="classes of a sweep (default: --force-class)")
    ap.add_argument("--out", default=str(CODE_ROOT / "runs" / "objects"))
    a = ap.parse_args(argv)
    classes = (a.classes or [a.force_class]) if a.mu else [a.force_class]
    jobs = sweep_jobs(a.objects, a.mu, classes, a.trials, a.rough)
    rows = run_jobs(jobs, a.workers)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.mu:
        tables = sweep_tables(rows, a.objects, a.mu, classes)
        print_sweep(tables, a.mu, a.trials, a.rough)
        with open(out / "sweep.json", "w", encoding="utf-8") as fh:
            json.dump({"mu": a.mu, "classes": classes, "trials": a.trials, "rough": a.rough, "tables": tables,
                       "rows": rows}, fh, indent=1, ensure_ascii=False)
        print("record:", out / "sweep.json")
        return 0
    table = class_table(rows, a.objects, a.force_class, a.rough)
    name = "summary" + ("" if a.force_class == "GENTLE" else f"_{a.force_class.lower()}") \
        + ("_rough" if a.rough else "") + ".json"
    with open(out / name, "w", encoding="utf-8") as fh:
        json.dump({"force_class": a.force_class, "rough": a.rough, "table": table, "rows": rows}, fh, indent=1,
                  ensure_ascii=False)
    print("record:", out / name)
    return 0


def run_jobs(jobs: list, workers: int) -> list:
    """All trials through ONE process pool; one progress line per finished trial; rows in job order."""
    rows = [None] * len(jobs)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futures = {ex.submit(one_trial, j): i for i, j in enumerate(jobs)}
        for n, fut in enumerate(as_completed(futures), 1):
            row = rows[futures[fut]] = fut.result()
            mu = f" mu {row['mu_set']}" if row.get("mu_set") is not None else ""
            print(f"[{n}/{len(jobs)}] {row['object']:15s} {row['cls']:6s}{mu} seed {row['seed']}  "
                  f"{'ok  ' if row['success'] else 'FAIL'}  end={row['end']:10s} reason={row['reason']}  "
                  f"first={row['first_failure']}  template={row['template']}  peak={row['peak_contact']}", flush=True)
    return rows


def class_table(rows: list, objects, cls: str, rough: bool) -> dict:
    def mean(v):
        return float(np.mean(v)) if v else None

    table = {}
    print(f"\n{cls}{' (rough conditions)' if rough else ''}: object, completed, template, largest force of one "
          f"fingertip on the object [N] mean (max), damage limit, holding force thumb / per finger [N], "
          f"recoveries (mean), release height mean / max [mm], peak support force [N]")
    for o in objects:
        sel = [r for r in rows if r["object"] == o]
        ok = sum(r["success"] for r in sel)
        peaks = [r["peak_contact"] for r in sel if r["peak_contact"] is not None]
        th = [r["hold_thumb"] for r in sel if r["hold_thumb"] is not None]
        fi = [r["hold_finger"] for r in sel if r["hold_finger"] is not None]
        drops = [1e3 * r["release_drop"] for r in sel if r["release_drop"] is not None]
        supp = [r["peak_support"] for r in sel if r["peak_support"] is not None]
        tmpl = sorted({r["template"] for r in sel if r["template"]})
        ends = sorted({f"{r['end']}({r['reason']}; {r['first_failure']})" for r in sel if not r["success"]})
        table[o] = {"completed": [ok, len(sel)], "templates": tmpl,
                    "peak_mean": mean(peaks), "peak_max": float(np.max(peaks)) if peaks else None,
                    "damage_force": OBJECTS[o].get("damage_force"), "damaged": sum(bool(r["damaged"]) for r in sel),
                    "hold_thumb": mean(th), "hold_finger": mean(fi),
                    "recoveries_mean": mean([r["retries"] + r["replans"] for r in sel]),
                    "retries_mean": mean([r["retries"] for r in sel]), "replans_mean": mean([r["replans"] for r in sel]),
                    "release_drop_mm_mean": mean(drops), "release_drop_mm_max": float(np.max(drops)) if drops else None,
                    "peak_support_mean": mean(supp), "peak_support_max": float(np.max(supp)) if supp else None,
                    "failures": ends}
        t = table[o]
        pk = f"{t['peak_mean']:.2f} ({t['peak_max']:.2f})" if peaks else "-"
        hd = f"{t['hold_thumb']:.2f} / {t['hold_finger']:.2f}" if th and fi else "-"
        rd = f"{t['release_drop_mm_mean']:.1f} / {t['release_drop_mm_max']:.1f}" if drops else "-"
        ps = f"{t['peak_support_mean']:.2f} ({t['peak_support_max']:.2f})" if supp else "-"
        print(f"  {o:15s} {ok:2d} / {len(sel):2d}  {','.join(tmpl) or '-':8s}  {pk:14s}  limit {t['damage_force']}"
              f"  {hd}  rec {t['recoveries_mean']:.2f}  rel {rd} mm  supp {ps} N  {'; '.join(ends)}")
    return table


def print_sweep(tables: dict, mus, trials: int, rough: bool) -> None:
    for cls, per_obj in tables.items():
        print(f"\n{cls}{' (rough conditions)' if rough else ''}: completed / {trials} and mean peak fingertip force [N]"
              f" by friction")
        print(f"  {'':15s}" + "".join(f"{'mu ' + str(float(mu)):>18s}" for mu in mus))
        for o, cells in per_obj.items():
            line = ""
            for mu in mus:
                c = cells[str(float(mu))]
                pk = f"{c['peak_mean']:.2f}" if c["peak_mean"] is not None else "-"
                line += f"{str(c['completed'][0]) + ' / ' + str(c['completed'][1]) + '  ' + pk:>18s}"
            print(f"  {o:15s}{line}")


if __name__ == "__main__":
    raise SystemExit(main())
