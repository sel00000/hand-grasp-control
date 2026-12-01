"""Supervisor (docs/design.md C.6): watchdog on the commander in authority and on the sequencer, joint
temperature, device faults. It only reports; the regulator's force cap is the force limit, and the
sequencer decides what to do. Thermal and stale-command events fire once, on the rising edge."""
from __future__ import annotations

import numpy as np

from ..params import SupervisorParams
from ..types import Event, EventKind, HandFeedback


class Supervisor:
    def __init__(self, params: SupervisorParams):
        self.p = params
        self._warn = self._urgent = self._stale = self._dead = self._fault = self._comm = False

    def check(self, now: float, fb: HandFeedback, cmd_stamp: float, ps_stamp: float, estop: bool = False) -> list:
        p, ev = self.p, []
        t_max = float(np.max(fb.temp))
        warn, urgent = t_max >= p.temp_warn, t_max >= p.temp_urgent
        if warn and not self._warn:
            ev.append(Event(EventKind.THERMAL_WARN, now, data={"temp": t_max}))
        if urgent and not self._urgent:
            ev.append(Event(EventKind.THERMAL_URGENT, now, data={"temp": t_max}))
        self._warn, self._urgent = warn, urgent
        age = max(now - cmd_stamp, now - ps_stamp)
        stale, dead = age > p.cmd_stale, age > p.cmd_dead
        if stale and not self._stale:
            ev.append(Event(EventKind.CMD_STALE, now, data={"age": age}))
        if dead and not self._dead:
            ev.append(Event(EventKind.CMD_DEAD, now, data={"age": age}))
        self._stale, self._dead = stale, dead
        fault = fb.fault != 0 or not fb.comm_ok
        if fault and not self._fault:
            ev.append(Event(EventKind.FAULT, now, data={"code": fb.fault, "comm_ok": fb.comm_ok}))
        self._fault = fault
        if estop:
            ev.append(Event(EventKind.ESTOP, now))
        return ev
