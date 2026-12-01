"""Fault-injection scenarios: what the sequencer and the regulator do when things go wrong
(docs/design.md A.4, A.5). Each scenario runs one episode in MuJoCo with a hook that injects the fault,
and checks the outcome the design asks for.

    python -m handctl.tools.scenarios            # all scenarios, prints a table
    python -m handctl.tools.scenarios heavy      # one scenario
    python -m handctl.tools.scenarios lost_in_carry --video    # with a video (needs MUJOCO_GL=egl without a display)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from ..params import CODE_ROOT
from ..types import EventKind, FsmState, Phase
from .run_episode import build, save


def _phase(runner) -> str:
    s = runner.seq
    return s.phase.value + ("/" + s.sub if s.sub else "")


def _visited(result, text: str) -> bool:
    return any(text in s for _, s in result.transitions)


def _hand_open(runner) -> bool:
    return all(f.state == FsmState.MONITOR for f in runner.fingers)


def _object_resting_on_table(world) -> bool:
    return bool(world.object_on_table() and world.object_speed() < 0.05)


def _max_drop_height(runner) -> float:
    """Largest height from which the object fell freely (object above the table and not held)."""
    a = runner.arrays()
    if len(a["t"]) == 0:
        return 0.0
    th = runner.world.sp.table_height + runner.world.obj_spec.half_height
    held = a["f_true"].sum(axis=1) > 0.05
    z = a["obj"][:, 2] - th
    free = (~held) & (z > 0.004)
    return float(z[free].max()) if free.any() else 0.0


# ----------------------------------------------------------------------------- scenarios

def nominal(**kw):
    runner, world = build("box", "FIRM", **kw)
    res = runner.run(60.0)
    return runner, res, {"done": res.success}


def empty_grasp(**kw):
    """The object is taken away (out of reach) just before the grasp: the hand closes on nothing."""
    runner, world = build("box", "FIRM", **kw)

    def hook(r):
        if r.seq.phase == Phase.P3_REACH and world.object_pos()[0] < 1.0:
            world.teleport_object([2.0, 0.0, 0.03])
    runner.hooks.append(hook)
    res = runner.run(80.0)
    return runner, res, {
        "never claims a grasp": not _visited(res, "-> P5_SECURE"),
        "recovers once": _visited(res, "-> RECOVER"),
        "then stops: nothing in reach": res.phase == "SAFE" and res.safe_reason == "no plan",
        "hand open at the end": _hand_open(runner),
    }


def moved_before_grasp(**kw):
    """The object is moved to another spot on the table just before the grasp: perceive again and pick it there."""
    runner, world = build("box", "FIRM", **kw)
    state = {"done": False}

    def hook(r):
        if r.seq.phase == Phase.P3_REACH and not state["done"]:
            world.teleport_object([0.05, -0.20, world.sp.table_height + 0.03])
            state["done"] = True
    runner.hooks.append(hook)
    res = runner.run(80.0)
    return runner, res, {
        "first grasp finds nothing": _visited(res, "P4_GRASP -> RECOVER"),
        "second attempt succeeds": res.success,
    }


def heavy(**kw):
    """An object far beyond what the opposition grasp can carry (0.8 kg)."""
    runner, world = build("box", "FIRM", mass=0.8, **kw)
    res = runner.run(120.0)
    scale_max = float(runner.arrays()["scale"].max())
    return runner, res, {
        "force raised or judged beyond the class": scale_max > 1.0 or _visited(res, "(no margin)"),
        "never carried": not _visited(res, "-> P7_CARRY"),
        "object stays on the table": _object_resting_on_table(world),
        "no drop above 15 mm": _max_drop_height(runner) < 0.015,
        "ends stopped": res.phase == "SAFE",
    }


def lost_in_carry(**kw):
    """The object is pulled out of the hand in the middle of the carry."""
    runner, world = build("box", "FIRM", **kw)
    state = {"done": False, "t": None}

    def hook(r):
        if r.seq.phase == Phase.P7_CARRY and not state["done"]:
            state["t"] = state["t"] or world.time
            if world.time - state["t"] > 0.4:
                world.teleport_object([0.05, 0.22, world.sp.table_height + 0.03])
                state["done"] = True
    runner.hooks.append(hook)
    res = runner.run(120.0)
    return runner, res, {
        "loss noticed in the carry": _visited(res, "P7_CARRY -> RECOVER/R0 (load lost)")
        or _visited(res, "P7_CARRY -> RECOVER/R0 (grasp lost)"),
        "fingers released before backing off": _visited(res, "RECOVER/R2") or _visited(res, "RECOVER/R1"),
        "picks it up again and finishes": res.success,
    }


def thermal_in_carry(**kw):
    """A joint reaches 86 C while carrying: set the object down on the nearest support and stop."""
    runner, world = build("box", "FIRM", **kw)

    def hook(r):
        if r.seq.phase == Phase.P7_CARRY:
            world.hand.temp[2] = 86.0
    runner.hooks.append(hook)
    res = runner.run(90.0)
    return runner, res, {
        "SAFE for thermal": res.phase == "SAFE" and res.safe_reason == "thermal",
        "set down, not dropped": _visited(res, "SAFE/S1") and _max_drop_height(runner) < 0.015,
        "object on the table": _object_resting_on_table(world),
        "hand open": _hand_open(runner),
    }


def hot_before_grasp(**kw):
    """81 C before the grasp starts: do not grasp."""
    runner, world = build("box", "FIRM", **kw)

    def hook(r):
        if r.seq.phase == Phase.P3_REACH:
            world.hand.temp[5] = 81.0
    runner.hooks.append(hook)
    res = runner.run(60.0)
    return runner, res, {
        "no grasp started": not _visited(res, "-> P4_GRASP"),
        "SAFE for thermal": res.phase == "SAFE" and res.safe_reason == "thermal",
        "object untouched": float(np.linalg.norm(world.object_pos()[:2])) < 0.005,
    }


def policy_dies(**kw):
    """The P4 commander stops sending in the middle of the approach."""
    runner, world = build("box", "FIRM", **kw)
    state = {"t": None}

    def hook(r):
        if r.seq.phase == Phase.P4_GRASP and r.cmdr.policy_dead_from is None:
            state["t"] = state["t"] or world.time
            if world.time - state["t"] > 0.5:
                r.cmdr.policy_dead_from = world.time
    runner.hooks.append(hook)
    res = runner.run(60.0)
    kinds = [e[1] for e in res.events]
    return runner, res, {
        "stale then dead": "CMD_STALE" in kinds and "CMD_DEAD" in kinds,
        "SAFE for command": res.phase == "SAFE" and res.safe_reason == "command",
        "hand ends open or holding nothing": _hand_open(runner) or _object_resting_on_table(world),
    }


def no_support(**kw):
    """The place spot is beyond the table edge: nothing to put the object on."""
    over = {"sequencer": {"t_hold_max": 3.0}}
    runner, world = build("box", "FIRM", place=(0.63, 0.10), overrides=over, **kw)
    res = runner.run(120.0)
    a = runner.arrays()
    held_at_end = bool(a["f_true"][-1].sum() > 0.3) if len(a["t"]) else False
    return runner, res, {
        "SAFE for no support": res.phase == "SAFE" and res.safe_reason == "no support",
        "never released in the air": _max_drop_height(runner) < 0.015,
        "held, operator called": _visited(res, "SAFE/S3") and runner.seq.operator_call and held_at_end,
    }


def device_fault(**kw):
    """A drive fault during the carry: emergency stop (the motors go limp - the design accepts the drop)."""
    runner, world = build("box", "FIRM", **kw)
    state = {"t": None}

    def hook(r):
        if r.seq.phase == Phase.P7_CARRY:
            state["t"] = state["t"] or world.time
            if world.time - state["t"] > 0.3:
                world.hand.fault = 7
    runner.hooks.append(hook)
    res = runner.run(60.0)
    arm_v = float(np.linalg.norm(world.arm.read().v))
    return runner, res, {
        "ESTOP": res.phase == "ESTOP",
        "arm stopped": arm_v < 0.01,
        "operator called": runner.seq.operator_call,
    }


def bad_perception(**kw):
    """Three unusable camera shots in a row."""
    runner, world = build("box", "FIRM", **kw)
    runner.perception.fail_captures = 5
    res = runner.run(30.0)
    return runner, res, {
        "SAFE for perception": res.phase == "SAFE" and res.safe_reason == "perception",
        "nothing moved": float(np.linalg.norm(world.object_pos()[:2])) < 0.005,
    }


SCENARIOS = {f.__name__: f for f in (nominal, empty_grasp, moved_before_grasp, heavy, lost_in_carry, thermal_in_carry, hot_before_grasp,
                                    policy_dies, no_support, device_fault, bad_perception)}


def run_one(name: str, out_root: Path, video: bool = False, **kw) -> dict:
    out = out_root / name
    if video:
        kw["recorder_args"] = dict(path=str(out / "episode.mp4"), stills_dir=str(out / "stills"))
    runner, res, checks = SCENARIOS[name](**kw)
    if runner.recorder is not None:
        runner.recorder.close()
    save(runner, res, out, name)
    row = {"scenario": name, "passed": bool(all(checks.values())), "end": res.phase + ("/" + res.sub if res.sub else ""),
           "reason": res.safe_reason, "t_end": round(res.t_end, 2), "checks": {k: bool(v) for k, v in checks.items()},
           "transitions": [f"{t:.2f} {s}" for t, s in res.transitions]}
    with open(out / "scenario.json", "w", encoding="utf-8") as fh:
        json.dump(row, fh, indent=1, ensure_ascii=False)
    return row


def main(argv=None) -> int:
    args = list(argv if argv is not None else sys.argv[1:])
    video = "--video" in args
    names = [a for a in args if not a.startswith("--")] or list(SCENARIOS)
    out_root = CODE_ROOT / "runs" / "scenarios"
    rows = []
    for n in names:
        row = run_one(n, out_root, video=video)
        rows.append(row)
        mark = "PASS" if row["passed"] else "FAIL"
        print(f"{mark}  {n:18s} end={row['end']:10s} reason={row['reason']}  t={row['t_end']}s", flush=True)
        for k, v in row["checks"].items():
            print(f"        [{'x' if v else ' '}] {k}", flush=True)
    # summary.json keeps one row per scenario: a partial run replaces only the rows it ran
    path = out_root / "summary.json"
    merged = {}
    if path.exists():
        with open(path, "r", encoding="utf-8") as fh:
            merged = {r["scenario"]: r for r in json.load(fh)}
    merged.update({r["scenario"]: r for r in rows})
    ordered = [merged[n] for n in SCENARIOS if n in merged]
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(ordered, fh, indent=1, ensure_ascii=False)
    return 0 if all(r["passed"] for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
