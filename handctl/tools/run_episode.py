"""Run one grasp-carry-place episode in MuJoCo and write its record.

    python -m handctl.tools.run_episode --object box --force-class FIRM --out runs/box_firm --video

Outputs in --out: result.json (verdict, transitions, events, metrics), log.npz (signals at 100 Hz),
timeline.png, and with --video episode.mp4 plus one still per phase.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from ..hal.sim_mujoco import ObjectSpec, SimWorld
from ..hand_model import HandModel
from ..params import CODE_ROOT, load_params
from ..perception.sim_perception import SimPerception
from ..planning.planner import RulePlanner, TaskSpec
from ..planning.templates import load_pads, load_templates
from ..runtime.loop import Runner
from ..types import ForceClass

TABLE = 0.40
LYING_ALONG_Y = (0.70710678, 0.70710678, 0.0, 0.0)          # turns the body z axis onto world -y
OBJECTS = {
    "box": dict(shape="box", size=(0.0225, 0.0225, 0.0225), mass=0.08, rgba=(0.85, 0.33, 0.20, 1)),
    "cylinder": dict(shape="cylinder", size=(0.0225, 0.045), mass=0.10, rgba=(0.20, 0.50, 0.80, 1)),
    "sphere": dict(shape="sphere", size=(0.0275,), mass=0.06, rgba=(0.25, 0.65, 0.35, 1)),
    # fragile things. damage_force: one fingertip (hand link) pressing harder than this, or the table pushing back
    # harder than this, counts as damage. The limits are deliberately low stand-ins, not strengths of these very
    # objects (docs/extra-tasks.md, section 6): egg 20 N = half of the lowest mean rupture force measured
    # between plates (38-57 N); strawberry 5 N = half of the "below 10 N" quoted for gripping without bruising;
    # grape 5 N and bulb 10 N have no source at all.
    "egg": dict(shape="ellipsoid", size=(0.0285, 0.0215, 0.0215), mass=0.058, rgba=(0.96, 0.92, 0.84, 1),
                friction=(0.6, 0.01, 0.002), damage_force=20.0),
    "bulb": dict(shape="composite", size=(0.030,), mass=0.045, rgba=(0.95, 0.95, 0.90, 0.75),
                 parts=[dict(shape="sphere", size=(0.030,), pos=(0, 0, 0), mass=0.018),
                        dict(shape="cylinder", size=(0.0135, 0.020), pos=(0, 0, -0.047), mass=0.027,
                             rgba=(0.70, 0.70, 0.72, 1))],
                 rest_height=0.067, fit=dict(shape="sphere", size=(0.030,), offset=(0, 0, 0)),
                 friction=(0.5, 0.01, 0.002), damage_force=10.0),
    "grape": dict(shape="sphere", size=(0.011,), mass=0.007, rgba=(0.45, 0.20, 0.50, 1),
                  friction=(0.5, 0.01, 0.002), damage_force=5.0),
    "strawberry": dict(shape="ellipsoid", size=(0.019, 0.015, 0.015), mass=0.018, rgba=(0.85, 0.12, 0.15, 1),
                       friction=(0.6, 0.01, 0.002), damage_force=5.0),
    # a chopstick lying on two rests 15 mm high (put down on a second pair of rests), and one lying flat on the table
    "chopstick": dict(shape="cylinder", size=(0.003, 0.115), mass=0.008, rgba=(0.55, 0.38, 0.22, 1),
                      quat=LYING_ALONG_Y, rest_height=0.018, support_offset=0.015, friction=(0.6, 0.01, 0.002),
                      fixtures=[dict(shape="box", size=(0.030, 0.006, 0.0075), pos=(0.0, 0.085, TABLE + 0.0075)),
                                dict(shape="box", size=(0.030, 0.006, 0.0075), pos=(0.0, -0.085, TABLE + 0.0075))]),
    # the square handle end of a wooden chopstick (7 mm), on the same rests
    "chopstick_square": dict(shape="box", size=(0.0035, 0.115, 0.0035), mass=0.010, rgba=(0.60, 0.42, 0.25, 1),
                             rest_height=0.0185, support_offset=0.015, friction=(0.6, 0.01, 0.002),
                             fixtures=[dict(shape="box", size=(0.030, 0.006, 0.0075), pos=(0.0, 0.085, TABLE + 0.0075)),
                                       dict(shape="box", size=(0.030, 0.006, 0.0075), pos=(0.0, -0.085, TABLE + 0.0075))]),
    "chopstick_flat": dict(shape="cylinder", size=(0.003, 0.115), mass=0.008, rgba=(0.55, 0.38, 0.22, 1),
                           quat=LYING_ALONG_Y, rest_height=0.003, friction=(0.6, 0.01, 0.002)),
}
GRASPS = Path(os.environ.get("HANDCTL_GRASPS", CODE_ROOT / "configs" / "grasps_left.yaml"))
# Rest pose of the wrist (the hand mount frame): palm facing down, fingers pointing along world +x.
# Hand axes: fingers along -z, palm normal -y, thumb on +x.
HOME_R = np.array([[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
HOME_POS = (-0.22, -0.02, 0.66)


def build(object_name="box", force_class="FIRM", mass=None, xy=(0.0, 0.0), yaw=0.0, place=(0.20, 0.10),
          config=None, overrides=None, template=None, mu=None, seed=0, grasps=GRASPS, recorder_args=None,
          m_hat=None):
    """Everything needed for one episode. Returns (runner, world).

    mass is the TRUE mass of the object (a trial draws it); m_hat is the weight announced to the planner. None =
    the nominal mass of the object, never the drawn one."""
    P = load_params(config, overrides)
    P.sim.seed = seed
    spec = dict(OBJECTS[object_name])
    rests = spec.pop("fixtures", [])
    fixtures = [dict(f, pos=(f["pos"][0] + xy[0], f["pos"][1] + xy[1], f["pos"][2])) for f in rests]
    if spec.get("support_offset"):                  # picked from rests: put down on the same kind of rests
        fixtures += [dict(f, pos=(f["pos"][0] + place[0], f["pos"][1] + place[1], f["pos"][2])) for f in rests]
    m_nominal = OBJECTS[object_name]["mass"]
    if mass is not None:
        if spec["shape"] == "composite":                         # scale the parts with the total
            spec["parts"] = [dict(part, mass=part["mass"] * mass / spec["mass"]) for part in spec["parts"]]
        spec["mass"] = mass
    # the object's friction is the friction of the pair "object against fingertip" (and against the table)
    obj = ObjectSpec(xy=tuple(xy), yaw=yaw, friction_rules=True, **spec)
    if mu is not None:
        base = obj.friction or P.sim.object_friction
        obj.friction = (mu, base[1], base[2])
    world = SimWorld(P, obj, wrist_pos=HOME_POS, wrist_R=HOME_R, fixtures=fixtures)
    world.set_place_mark(place)
    pads = load_pads(grasps)
    model = HandModel(P.sim.hand_xml, pads)
    cls = ForceClass[force_class] if force_class else None
    # an object picked from a rest is put down on rests of the same height (the table is below them)
    on_rests = bool(obj.support_offset)
    table = P.sim.table_height
    extra = {"place_table_z": table} if on_rests else {}
    task = TaskSpec(place_xy=tuple(place), force_class=cls, m_hat=m_nominal if m_hat is None else m_hat, mu_hat=0.8,
                    template=template, place_z=table + obj.support_offset if on_rests else None, **extra)
    planner = RulePlanner(load_templates(grasps), task, R_home=HOME_R, model=model)
    perception = SimPerception(world, P.sequencer.hand_center_local)
    recorder = None
    if recorder_args:
        from .record import Recorder
        recorder = Recorder(world, **recorder_args)
    return Runner(P, world, model, planner, perception, recorder=recorder), world


def save(runner, result, out: Path, title: str = "") -> None:
    from .plots import timeline
    out.mkdir(parents=True, exist_ok=True)
    arrays = runner.arrays()
    np.savez_compressed(out / "log.npz", **{k: v for k, v in arrays.items() if k != "phase"},
                        phase=np.array([str(p) for p in arrays["phase"]]))
    with open(out / "result.json", "w", encoding="utf-8") as fh:
        json.dump({"success": result.success, "phase": result.phase, "sub": result.sub,
                   "safe_reason": result.safe_reason, "t_end": result.t_end,
                   "transitions": [[round(t, 3), s] for t, s in result.transitions], "events": result.events,
                   "metrics": result.metrics}, fh, indent=1, ensure_ascii=False)
    timeline(arrays, str(out / "timeline.png"), title)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--object", default="box", choices=sorted(OBJECTS))
    ap.add_argument("--force-class", default="FIRM", choices=["GENTLE", "FIRM", "POWER"])
    ap.add_argument("--mass", type=float, default=None)
    ap.add_argument("--mu", type=float, default=None, help="sliding friction of the object against the fingertips")
    ap.add_argument("--xy", type=float, nargs=2, default=(0.0, 0.0))
    ap.add_argument("--yaw", type=float, default=0.0)
    ap.add_argument("--place", type=float, nargs=2, default=(0.20, 0.10))
    ap.add_argument("--template", default=None)
    ap.add_argument("--config", default=None)
    ap.add_argument("--tactile", action="store_true", help="simulate and use the fingertip tactile module")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--t-max", type=float, default=60.0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--stills", action="store_true", help="one picture per phase (no video)")
    ap.add_argument("--viewer", action="store_true", help="show the run in the MuJoCo viewer, in real time")
    a = ap.parse_args(argv)

    out = Path(a.out) if a.out else CODE_ROOT / "runs" / f"{a.object}_{a.force_class.lower()}"
    overrides = {"sim": {"tactile": True}, "regulator": {"use_tactile": True}} if a.tactile else None
    rec = None
    if a.video or a.stills:
        rec = dict(path=str(out / "episode.mp4") if a.video else None, stills_dir=str(out / "stills"))
    runner, world = build(a.object, a.force_class, a.mass, a.xy, a.yaw, a.place, a.config, overrides, a.template,
                          mu=a.mu, seed=a.seed, recorder_args=rec)
    if a.viewer:
        import time

        import mujoco.viewer
        with mujoco.viewer.launch_passive(world.model, world.data) as viewer:
            viewer.opt.geomgroup[2] = 0                       # hide the collision shapes
            t_wall = time.perf_counter()
            while viewer.is_running() and world.time < a.t_max and not runner.terminal():
                runner.tick()
                viewer.sync()
                t_wall += runner.P.sequencer.tick
                time.sleep(max(0.0, t_wall - time.perf_counter()))
            t_end = world.time
            for _ in range(10):
                runner.tick()
                viewer.sync()
        result = runner.result(t_end)
    else:
        result = runner.run(a.t_max)
    if runner.recorder is not None:
        runner.recorder.close()
    save(runner, result, out, f"{a.object}  {a.force_class}  mass {world.obj_spec.mass} kg")
    print(f"success={result.success}  end={result.phase}{'/' + result.sub if result.sub else ''}"
          f"  reason={result.safe_reason}  t={result.t_end:.2f}s")
    for t, s in result.transitions:
        print(f"  {t:7.2f}  {s}")
    print("metrics:", json.dumps(result.metrics, ensure_ascii=False))
    print("record:", out)
    return 0 if result.success else 1


if __name__ == "__main__":
    raise SystemExit(main())
