"""State transfer between in-hand rigs (snapshot / restore) and one sampling-MPC step."""
from __future__ import annotations

import pickle

import numpy as np
import pytest

from handctl.inhand.baoding import NAMES, Q_BASE, make_rig
from handctl.inhand.mpc import MPCConfig, SamplingMPC, restore, snapshot


def _targets(n: int) -> np.ndarray:
    """A fixed sequence of joint targets (10 ms each): the base posture plus a slow finger wave."""
    t = np.arange(n) * 0.01
    q = np.tile(Q_BASE, (n, 1))
    for i in range(4):
        q[:, 4 + 4 * i] += 0.3 * np.sin(2 * np.pi * 1.5 * t - 0.8 * i)
    q[:, 0] += 0.2 * np.sin(2 * np.pi * 1.5 * t)
    return q


def _roll(rig, qs) -> np.ndarray:
    rows = []
    for q in qs:
        rig.step(q)
        rows.append(np.concatenate([rig.q(), rig.world.data.qvel.copy(),
                                    rig.obj_pos_hand(NAMES[0]), rig.obj_pos_hand(NAMES[1])]))
    return np.array(rows)


@pytest.fixture(scope="module")
def rigs():
    plant = make_rig()
    plant.reset(Q_BASE, settle=0.3)
    for q in _targets(20):                 # leave the plant mid-motion (non-zero velocities, filter states)
        plant.step(q)
    return plant, make_rig()


def test_restore_repeats_rollout_exactly(rigs):
    plant, _ = rigs
    snap = snapshot(plant)
    qs = _targets(50)
    a = _roll(plant, qs)
    restore(plant, snap)
    b = _roll(plant, qs)
    assert np.abs(a - b).max() <= 1e-9
    assert np.ptp(a[:, -6:], axis=0).max() > 1e-4         # the balls really moved


def test_restore_into_second_rig(rigs):
    plant, planner = rigs
    snap = pickle.loads(pickle.dumps(snapshot(plant)))   # it must survive the trip to a worker process
    qs = _targets(50)
    restore(planner, snap)
    b = _roll(planner, qs)
    restore(plant, snap)
    a = _roll(plant, qs)
    assert np.abs(a - b).max() <= 1e-9


class _Toy:
    """Action = flexion offset of the four fingers; reward = keep both balls low."""
    n_action = 4

    def action_to_q(self, u, t):
        q = Q_BASE.copy()
        q[[4, 8, 12, 16]] += u
        return q

    def observe(self, rig):
        return np.concatenate([rig.obj_pos_hand(NAMES[0]), rig.obj_pos_hand(NAMES[1])])

    def reward(self, obs, n_total, q_seq):
        return float(np.sum(obs[:, [1, 4]]))


def test_mpc_step_respects_limits_and_rate():
    plant = make_rig()
    plant.reset(Q_BASE, settle=0.2)
    cfg = MPCConfig(horizon=2, plan_dt=0.02, samples=4, sigma=[2.0] * 4, rate_limit=6.0, workers=1, seed=0)
    mpc = SamplingMPC(cfg, _Toy(), make_rig)
    q_prev = mpc.q_applied(plant).copy()
    q_plan = mpc.plan(plant, t=0.0)
    assert q_plan.shape == (20,)
    assert np.all(q_plan >= plant.q_min - 1e-12) and np.all(q_plan <= plant.q_max + 1e-12)
    assert np.abs(q_plan - q_prev).max() <= 6.0 * cfg.plan_dt + 1e-12
    qs = mpc.targets_for_step(q_prev, q_plan, plant)
    assert len(qs) == 2
    assert np.abs(np.diff(np.vstack([q_prev, qs]), axis=0)).max() <= 6.0 * plant.control_dt + 1e-12
    mpc.close()
