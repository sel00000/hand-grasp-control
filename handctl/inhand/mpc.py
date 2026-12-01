"""Sampling-based model-predictive control for the in-hand rig, with the simulator itself as the model.

    snap = snapshot(plant_rig)          # picklable: physics integration state + what the drives remember
    restore(planning_rig, snap)         # an exact copy: the same targets give the same trajectory (to 1e-9)

    mpc = SamplingMPC(MPCConfig(...), problem, make_planning_rig)
    q_plan = mpc.plan(plant_rig, t)     # sample K action sequences, roll them out, reward-weighted average
    for q in mpc.targets_for_step(mpc.q_applied(plant_rig), q_plan, plant_rig): plant_rig.step(q)

`problem` is supplied by the application:
    n_action                            size of the action vector
    action_to_q(u, t) -> (20,)          joint targets for action u at time t (a periodic prior motion, if any,
                                        lives here: the samples then vary around it)
    observe(rig) -> (n_obs,)            what the reward needs, recorded every control period of a rollout
    reward(obs, n_total, q_seq) -> R    obs (1 + n, n_obs): the start state, then one row per control period,
                                        n <= n_total (a rollout may stop early); q_seq (h, 20) the rate-limited
                                        plan-step targets
    terminate(obs_row) -> bool          optional: end a rollout early (e.g. an object has left the hand)

The joint targets move linearly from one plan step to the next (first-order hold, a new target every 10 ms
control period) and their speed is limited (rate_limit, rad/s) for every sample and for what reaches the plant.
"""
from __future__ import annotations

import multiprocessing as mp
from dataclasses import dataclass, field
from typing import Callable, Optional

import mujoco
import numpy as np

_STATE_SIG = mujoco.mjtState.mjSTATE_INTEGRATION
# derived quantities that the drives read BEFORE the next mj_step recomputes them (the wrist servo reads the wrist
# pose and subtree centre of mass, the gravity feed-forward reads the wrist orientation, observations read poses).
# After mj_step they hold the values of the previous sub-step, so they are copied, not recomputed with mj_forward.
_DERIVED = ("xpos", "xmat", "xquat", "subtree_com")
_HAND_ATTRS = ("q_d", "dq_d", "tau_ff", "tau", "kp", "kd", "limit", "temp", "fault", "comm_ok", "estopped")
_ARM_ATTRS = ("p_cmd", "R_cmd", "v_cmd", "a_cmd", "t_cmd", "guarded", "f_ext", "f_pd", "_guard_ref",
              "_guard_since", "_guard_fired", "fault", "estopped", "events")


def _copy(v):
    if isinstance(v, np.ndarray):
        return v.copy()
    if isinstance(v, list):
        return list(v)
    return v


@dataclass
class RigSnapshot:
    mj: np.ndarray                      # mj_getState(..., mjSTATE_INTEGRATION)
    derived: dict
    hand: dict
    arm: dict
    rng: dict                           # the world's noise generator (encoder / force-estimate noise)


def snapshot(rig) -> RigSnapshot:
    w = rig.world
    m, d = w.model, w.data
    st = np.empty(mujoco.mj_stateSize(m, _STATE_SIG))
    mujoco.mj_getState(m, d, st, _STATE_SIG)
    return RigSnapshot(mj=st, derived={k: getattr(d, k).copy() for k in _DERIVED},
                       hand={k: _copy(getattr(w.hand, k)) for k in _HAND_ATTRS},
                       arm={k: _copy(getattr(w.arm, k)) for k in _ARM_ATTRS},
                       rng=w.rng.bit_generator.state)


def restore(rig, snap: RigSnapshot) -> None:
    """Put `rig` into the snapshot's state. `rig` may be another rig built the same way (the objects' mass and
    friction may differ: they are model values, not state)."""
    w = rig.world
    m, d = w.model, w.data
    if snap.mj.size != mujoco.mj_stateSize(m, _STATE_SIG):
        raise ValueError("snapshot of a differently built rig")
    mujoco.mj_setState(m, d, snap.mj, _STATE_SIG)
    for k, v in snap.derived.items():
        getattr(d, k)[...] = v
    for k, v in snap.hand.items():
        setattr(w.hand, k, _copy(v))
    for k, v in snap.arm.items():
        setattr(w.arm, k, _copy(v))
    w.rng.bit_generator.state = snap.rng


# ---------------------------------------------------------------- sampling MPC

@dataclass
class MPCConfig:
    horizon: int = 4                    # H plan steps
    plan_dt: float = 0.1                # s, one plan step (whole number of 10 ms control periods); re-plan period
    samples: int = 16                   # K sampled sequences (the current nominal is always one of them)
    sigma: list = field(default_factory=lambda: [0.1])   # noise std per action component
    beta: float = 0.6                   # time correlation of the noise (AR(1) coefficient between plan steps)
    gamma: float = 3.0                  # weights exp(gamma * (R - R_max) / scale)
    gamma_normalized: bool = True       # scale = std of the K rewards (True) or 1 (False)
    rate_limit: float = 6.0             # rad/s, joint target speed limit (every sample and the plant)
    shift_fill: str = "last"            # after a step the last plan step is "last" (repeated) or "zero"
    workers: int = 2                    # processes doing rollouts, the main one included (at most 2 here)
    seed: int = 0


def limit_step(q_prev: np.ndarray, q_new: np.ndarray, max_step: float, q_min: np.ndarray,
               q_max: np.ndarray) -> np.ndarray:
    q_prev = np.clip(q_prev, q_min, q_max)
    return np.clip(q_prev + np.clip(q_new - q_prev, -max_step, max_step), q_min, q_max)


def rollout_batch(rig, problem, cfg: MPCConfig, snap: RigSnapshot, q0: np.ndarray, U: np.ndarray,
                  t0: float) -> np.ndarray:
    """Rewards of the action sequences U (k, H, n_action), each rolled out from `snap` on `rig`."""
    n = int(round(cfg.plan_dt / rig.control_dt))
    H = U.shape[1]
    term = getattr(problem, "terminate", None)
    out = np.empty(len(U))
    for i, useq in enumerate(U):
        restore(rig, snap)
        q_prev = q0
        obs, qs = [problem.observe(rig)], []
        stop = False
        for k in range(H):
            q_k = limit_step(q_prev, problem.action_to_q(useq[k], t0 + (k + 1) * cfg.plan_dt),
                             cfg.rate_limit * cfg.plan_dt, rig.q_min, rig.q_max)
            for j in range(1, n + 1):
                rig.step(q_prev + (q_k - q_prev) * (j / n))
                o = problem.observe(rig)
                obs.append(o)
                if term is not None and term(o):
                    stop = True
                    break
            qs.append(q_k)
            q_prev = q_k
            if stop:
                break
        out[i] = problem.reward(np.array(obs), H * n, np.array(qs))
    return out


_W: dict = {}


def _worker_init(make_rig, problem, cfg):
    _W["rig"], _W["problem"], _W["cfg"] = make_rig(), problem, cfg


def _worker_run(args):
    snap, q0, U, t0 = args
    return rollout_batch(_W["rig"], _W["problem"], _W["cfg"], snap, q0, U, t0)


class SamplingMPC:
    def __init__(self, cfg: MPCConfig, problem, make_rig: Callable, nominal: Optional[np.ndarray] = None):
        if not 1 <= cfg.workers <= 2:
            raise ValueError("1 or 2 rollout processes (the main one included)")
        self.cfg, self.problem = cfg, problem
        self.m = int(problem.n_action)
        self.sigma = np.broadcast_to(np.asarray(cfg.sigma, float), (self.m,)).copy()
        self.rng = np.random.default_rng(cfg.seed)
        self.nominal = np.zeros((cfg.horizon, self.m)) if nominal is None else np.array(nominal, float)
        self.q_last: Optional[np.ndarray] = None
        self.stats: dict = {}
        # the worker is forked before the main planning rig exists (it builds its own)
        self._pool = None
        if cfg.workers == 2:
            self._pool = mp.get_context("fork").Pool(1, initializer=_worker_init, initargs=(make_rig, problem, cfg))
        self.rig = make_rig()
        n = cfg.plan_dt / self.rig.control_dt
        if abs(n - round(n)) > 1e-9 or round(n) < 1:
            raise ValueError("plan_dt must be a whole number of control periods")

    def close(self) -> None:
        if self._pool is not None:
            self._pool.close()
            self._pool.join()
            self._pool = None

    def reset(self, nominal: Optional[np.ndarray] = None) -> None:
        self.nominal = np.zeros((self.cfg.horizon, self.m)) if nominal is None else np.array(nominal, float)
        self.q_last = None

    def q_applied(self, plant) -> np.ndarray:
        """The joint target the plant holds now (where the next plan step starts from)."""
        if self.q_last is not None:
            return self.q_last
        q_d = plant.world.hand.q_d
        return np.array(q_d if q_d is not None else plant.q(), float)

    def _noise(self, K: int) -> np.ndarray:
        H, b = self.cfg.horizon, self.cfg.beta
        e = self.rng.standard_normal((K, H, self.m))
        for k in range(1, H):
            e[:, k] = b * e[:, k - 1] + np.sqrt(1.0 - b * b) * e[:, k]
        return e * self.sigma

    def plan(self, plant, t: float) -> np.ndarray:
        """One MPPI update from the plant's current state; returns the target at the end of the first plan step
        (rate-limited, inside the joint limits) and shifts the nominal sequence."""
        cfg = self.cfg
        snap = snapshot(plant)
        q0 = self.q_applied(plant).copy()
        K = cfg.samples
        U = self.nominal[None] + self._noise(K)
        U[0] = self.nominal
        if self._pool is not None:
            half = K // 2
            job = self._pool.apply_async(_worker_run, ((snap, q0, U[half:], t),))
            R0 = rollout_batch(self.rig, self.problem, cfg, snap, q0, U[:half], t)
            R = np.concatenate([R0, job.get()])
        else:
            R = rollout_batch(self.rig, self.problem, cfg, snap, q0, U, t)
        scale = (R.std() + 1e-9) if cfg.gamma_normalized else 1.0
        w = np.exp(cfg.gamma * (R - R.max()) / scale)
        w /= w.sum()
        self.nominal = np.einsum("k,khm->hm", w, U)
        self.stats = {"R_max": float(R.max()), "R_mean": float(R.mean()), "R_nominal": float(R[0]),
                      "n_eff": float(1.0 / np.sum(w * w))}
        q_plan = limit_step(q0, self.problem.action_to_q(self.nominal[0], t + cfg.plan_dt),
                            cfg.rate_limit * cfg.plan_dt, plant.q_min, plant.q_max)
        self.nominal[:-1] = self.nominal[1:].copy()
        if cfg.shift_fill == "zero":
            self.nominal[-1] = 0.0
        return q_plan

    def targets_for_step(self, q_prev: np.ndarray, q_plan: np.ndarray, plant) -> list:
        n = int(round(self.cfg.plan_dt / plant.control_dt))
        return [q_prev + (q_plan - q_prev) * (j / n) for j in range(1, n + 1)]

    def step(self, plant, t: float, on_control: Optional[Callable] = None) -> np.ndarray:
        """Plan, then apply the first plan step to the plant (n control periods). on_control(plant, q_target) is
        called after each control period (logging, video)."""
        q_prev = self.q_applied(plant).copy()
        q_plan = self.plan(plant, t)
        for q in self.targets_for_step(q_prev, q_plan, plant):
            plant.step(q)
            if on_control is not None:
                on_control(plant, q)
        self.q_last = q_plan
        return q_plan
