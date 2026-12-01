"""The three loops of docs/design.md C.1 wired together on the simulator, single threaded and
deterministic:

    25 Hz   sequencer tick -> commander tick -> CommanderCmd, wrist target
    500 Hz  regulator tick: feedback -> finger state machines -> force cap -> HandCommand; supervisor
    1 kHz   firmware / physics step (inside SimWorld.step)

Messages carry time stamps, so the watchdog sees a commander that stops sending.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

from ..commanders.scripts import ScriptCommander
from ..hal.sim_mujoco import SimWorld
from ..hand_model import HandModel
from ..params import Params
from ..regulation.regulator import Regulator
from ..sequencer.sequencer import Sequencer
from ..supervisor.supervisor import Supervisor
from ..types import (Authority, CommanderCmd, EventKind, FingerState, FsmState, N_FINGERS, Phase, SeqInputs,
                     WristTarget)

STATE_ID = {FsmState.MONITOR: 0, FsmState.DETECT: 1, FsmState.REGULATE: 2, FsmState.RETURN: 3}


@dataclass
class EpisodeResult:
    success: bool
    phase: str
    sub: str
    safe_reason: Optional[str]
    t_end: float
    transitions: list
    events: list
    metrics: dict = field(default_factory=dict)


def episode_success(done: bool, placed, damaged: bool, release_drop, max_drop: float, touching: bool = False,
                    dropped_in_carry: bool = False) -> bool:
    """The verdict: the sequence ended in DONE, the object rests on the place spot, nothing was damaged, it did not
    touch anything of the world during the last lift and carry (it was carried there, not dropped and "placed" where
    it lay), and it was PUT DOWN: its origin came down at most max_drop after the hand started to open - or twice
    that if it was touching its support then (a heavy box hangs tilted and stands on one edge first)."""
    put_down = release_drop is not None and (
        release_drop <= max_drop or (bool(touching) and release_drop <= 2.0 * max_drop))
    return bool(done and placed and not damaged and put_down and not dropped_in_carry)


class Runner:
    def __init__(self, params: Params, world: SimWorld, model: HandModel, planner, perception,
                 log_every: int = 5, recorder=None):
        self.P = params
        self.world = world
        self.model = model
        self.perception = perception
        self.seq = Sequencer(params.sequencer, planner, perception)
        self.cmdr = ScriptCommander(params.script)
        # what calibration would hand to the regulator; the calib_* factors model its error (1 = exact)
        info = model.info(params.sim.joint_frictionloss * params.sim.calib_friction_scale,
                          params.sim.kp_scale * params.sim.calib_k_scale)
        self.reg = Regulator(params.regulator, info, model)
        self.sup = Supervisor(params.supervisor)
        self.recorder = recorder
        self.hooks: list = []                       # callables(runner), run at every 25 Hz tick
        self.n_reg = int(round(params.sequencer.tick / params.regulator.dt))
        self.n_phys = int(round(params.regulator.dt / world.dt))
        self.fingers = [FingerState() for _ in range(N_FINGERS)]
        self.pending: list = []
        self.events: list = []
        self.cmd: Optional[CommanderCmd] = None
        self.ps = None
        self.q_d_last: Optional[np.ndarray] = None
        self.wrist_done = self.fingers_done = -1
        self.gamma_plan = 1.0
        self.estop_request = False
        self.log_every = log_every
        world.track_forces = True                   # peaks are sampled at every physics step inside the world
        self.z_release: Optional[float] = None      # height of the object's origin when the put-down opening began
        self.touching_at_release: Optional[bool] = None    # ... and whether it was touching its support then
        self.dropped_in_carry = False               # the object touched the world during the latest lift / carry
        self.carry_drops = 0                        # number of attempts in which that happened
        self.log: dict = {k: [] for k in ("t", "phase", "q", "q_h", "q_d", "state", "D", "y", "target", "tau_app",
                                          "lost", "wrist", "load", "obj", "f_true", "scale", "gamma", "temp")}
        self._scene = None
        self._k = 0

    # ------------------------------------------------------------------ one 25 Hz tick

    def tick(self) -> None:
        w = self.world
        now = w.time
        for hook in self.hooks:
            hook(self)
        fb = w.hand.read()
        arm = w.arm.read()
        self.pending.extend(w.arm.pop_events())
        inp = SeqInputs(now=now, fingers=self.fingers, events=self.pending, arm=arm, wrist_done=self.wrist_done,
                        fingers_done=self.fingers_done, gamma_ff_plan=self.gamma_plan,
                        temp_max=float(np.max(fb.temp)), hand_ready=True)
        ps = self.seq.tick(inp)
        self.events.extend(self.pending)
        self.pending = []
        self.ps = ps
        if self.z_release is None and ps.phase == Phase.P9_RELEASE:
            self.z_release = float(w.object_pos()[2])
            self.touching_at_release = bool(w.object_supported())
        # the object must not touch table, floor or fixtures while it is lifted and carried (ground truth, evaluation)
        if ps.phase in (Phase.P6_LIFT, Phase.P7_CARRY):
            if w.support_touch and not self.dropped_in_carry:
                self.dropped_in_carry = True
                self.carry_drops += 1
        elif ps.phase == Phase.P4_GRASP:
            self.dropped_in_carry = False            # a new attempt
        w.support_touch = False
        if self.seq.scene is not self._scene:
            self._scene = self.seq.scene
            self.reg.set_scene(self._scene)
        if ps.phase == Phase.ESTOP:
            w.hand.estop()
            w.arm.estop()
        if self.q_d_last is None:
            self.q_d_last = fb.q.copy()
        out = self.cmdr.tick(now, ps, arm, self.q_d_last, fb.q)
        self.wrist_done, self.fingers_done, self.gamma_plan = out.wrist_done, out.fingers_done, out.gamma_ff
        if out.cmd is not None:
            self.cmd = out.cmd
            w.arm.write(out.cmd.wrist)
        elif self.cmd is None:
            self.cmd = CommanderCmd(stamp=now, source=Authority.SCRIPT, q_h=fb.q.copy(),
                                    wrist=WristTarget(p=arm.p.copy(), R=arm.R.copy()))
        if self.recorder is not None:
            self.recorder.capture(self)

        for _ in range(self.n_reg):
            t = w.time
            fb = w.hand.read()
            arm = w.arm.read()
            ro = self.reg.tick(t, fb, ps, self.cmd, arm)
            if ro.gains is not None:
                w.hand.set_gains(*ro.gains)
            if ro.effort_limit is not None:
                w.hand.set_effort_limits(ro.effort_limit)
            w.hand.write(ro.cmd)
            self.q_d_last = ro.cmd.q_d
            self.fingers = ro.fingers
            self.pending.extend(ro.events)
            self.pending.extend(self.sup.check(t, fb, self.cmd.stamp, ps.stamp, self.estop_request))
            self.estop_request = False
            self._k += 1
            if self.log_every and self._k % self.log_every == 0:
                self._record(t, fb, arm, ro)
            for _ in range(self.n_phys):
                w.step()

    def _record(self, t, fb, arm, ro) -> None:
        L, ps = self.log, self.ps
        L["t"].append(t)
        L["phase"].append(ps.phase.value + ("/" + ps.sub if ps.sub else ""))
        L["q"].append(fb.q)
        L["q_h"].append(self.cmd.q_h)
        L["q_d"].append(ro.cmd.q_d)
        L["state"].append([STATE_ID[f.state] for f in ro.fingers])
        L["D"].append([f.D for f in ro.fingers])
        L["y"].append([f.y for f in ro.fingers])
        L["target"].append([f.target for f in ro.fingers])
        L["tau_app"].append([f.tau_app for f in ro.fingers])
        L["lost"].append([f.lost for f in ro.fingers])
        L["wrist"].append(arm.p)
        L["load"].append(arm.load)
        L["obj"].append(self.world.object_pos())
        L["f_true"].append(self.world.finger_object_forces())
        L["scale"].append(ps.scale)
        L["gamma"].append(ps.gamma_ff)
        L["temp"].append(float(np.max(fb.temp)))

    # ------------------------------------------------------------------ an episode

    def terminal(self) -> bool:
        s = self.seq
        return s.phase in (Phase.DONE, Phase.ESTOP) or (s.phase == Phase.SAFE and s.sub == "S4")

    def run(self, t_max: float = 60.0, settle_after: float = 0.4) -> EpisodeResult:
        w = self.world
        while w.time < t_max and not self.terminal():
            self.tick()
        t_end = w.time
        for _ in range(int(settle_after / self.P.sequencer.tick)):   # let the scene come to rest for the verdict
            self.tick()
        return self.result(t_end)

    def result(self, t_end: float) -> EpisodeResult:
        s, w = self.seq, self.world
        plan = s.plan
        placed = None
        if plan is not None and plan.object_place_xyz is not None:
            pos = w.object_pos()
            placed = bool(np.linalg.norm(pos[:2] - plan.object_place_xyz[:2]) < self.P.sequencer.place_tol
                          and abs(pos[2] - plan.object_place_xyz[2]) < 0.01 and w.object_speed() < 0.05)
        ev = [(round(e.stamp, 3), e.kind.value, e.finger) for e in self.events + self.pending]
        metrics = self.metrics(placed)
        ok = episode_success(s.phase == Phase.DONE, placed, metrics.get("damaged", False),
                             metrics.get("release_drop"), self.P.sim.max_release_drop,
                             bool(self.touching_at_release), self.dropped_in_carry)
        return EpisodeResult(success=ok, phase=s.phase.value, sub=s.sub, safe_reason=s.safe_reason, t_end=t_end,
                             transitions=list(s.log), events=ev, metrics=metrics)

    @property
    def peak_contact(self) -> float:
        """Largest force one hand link has put on the object so far [N] (sampled at every physics step)."""
        return float(self.world.peak_hand_contact)

    def arrays(self) -> dict:
        out = {}
        for k, v in self.log.items():
            out[k] = np.array(v) if k != "phase" else np.array(v, dtype=object)
        return out

    def metrics(self, placed) -> dict:
        a = self.arrays()
        m = {"placed": placed, "object_final": np.round(self.world.object_pos(), 4).tolist(),
             "peak_contact": round(self.peak_contact, 3), "peak_support": round(self.world.peak_support, 3),
             "touching_at_release": self.touching_at_release,
             "dropped_in_carry": self.dropped_in_carry, "carry_drops": self.carry_drops,
             "release_drop": None if self.z_release is None
             else round(self.z_release - float(self.world.object_pos()[2]), 4)}
        limit = self.world.obj_spec.damage_force
        if limit is not None:
            m["damage_force"] = limit
            m["damaged"] = bool(max(self.peak_contact, self.world.peak_support) > limit)
        if len(a["t"]) == 0:
            return m
        ph = np.array([p.split("/")[0] for p in a["phase"]])
        f = a["f_true"]
        for name in ("P4_GRASP", "P5_SECURE", "P6_LIFT", "P7_CARRY", "P8_PLACE"):
            sel = ph == name
            if sel.any():
                m[f"{name}_s"] = round(float(sel.sum() * (a["t"][1] - a["t"][0])), 3)
                m[f"{name}_f_mean"] = np.round(f[sel].mean(axis=0), 3).tolist()
                m[f"{name}_f_max"] = np.round(f[sel].max(axis=0), 3).tolist()
        carry = ph == "P7_CARRY"
        if carry.any():
            rel = a["obj"][carry] - a["wrist"][carry]
            m["carry_slip_mm"] = round(float(1e3 * np.linalg.norm(rel[-1] - rel[0])), 2)
        m["peak_force_any"] = round(float(f.max()), 3)
        return m
