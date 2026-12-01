"""Protocols of the parts the sequencer and the runtime talk to. Implementations: handctl.planning,
handctl.perception, handctl.hal."""
from __future__ import annotations

from typing import Optional, Protocol

import numpy as np

from .types import ArmFeedback, GraspPlan, HandCommand, HandFeedback, SceneState, WristTarget


class Perception(Protocol):
    def capture(self, now: float) -> Optional[SceneState]:
        """One RGB-D shot: partial cloud of the target and the support height. None = bad quality."""

    def hand_empty(self) -> Optional[bool]:
        """Vision: True = the hand is seen empty, False = something is in it, None = cannot tell."""

    def object_lifted(self, min_rise: float) -> Optional[bool]:
        """Vision: has the object risen by at least min_rise [m] since it was last captured (it came up with the
        hand)? False = it is still where it was; None = cannot tell. Asked at the test lift for objects the arm
        cannot weigh."""

    def object_in_place(self, xyz: np.ndarray, tol: float) -> Optional[bool]:
        """Vision: is the object resting within tol of xyz? None = cannot tell."""


class Planner(Protocol):
    def plan(self, scene: SceneState, candidate: int) -> Optional[GraspPlan]:
        """candidate 0 = first choice, 1, 2 = fallbacks. None = no (more) feasible plan."""


class HandHAL(Protocol):
    def read(self) -> HandFeedback: ...
    def write(self, cmd: HandCommand) -> None: ...
    def set_gains(self, kp: np.ndarray, kd: np.ndarray) -> None: ...
    def set_effort_limits(self, limit: np.ndarray) -> None: ...
    def estop(self) -> None: ...


class ArmHAL(Protocol):
    def read(self) -> ArmFeedback: ...
    def write(self, target: WristTarget) -> None: ...
    def estop(self) -> None: ...
