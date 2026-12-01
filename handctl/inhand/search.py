"""Derivative-free search for open-loop motions (cross-entropy method), and a sinusoidal gait.

The fitness function must be a module-level function (it is sent to worker processes) taking a parameter vector
and returning a number to MAXIMISE.
"""
from __future__ import annotations

import multiprocessing as mp
import time
from typing import Callable, Optional

import numpy as np


def cem(fitness: Callable, x0: np.ndarray, sigma0, iters: int = 30, pop: int = 24, elite: int = 6, workers: int = 2,
        seed: int = 0, lo: Optional[np.ndarray] = None, hi: Optional[np.ndarray] = None, sigma_min: float = 1e-3,
        log: Optional[Callable] = print, keep_best: bool = True):
    """Returns (best_x, best_f, history). history = list of (iteration, best so far, mean of elites, seconds)."""
    rng = np.random.default_rng(seed)
    mean = np.array(x0, float)
    sigma = np.broadcast_to(np.asarray(sigma0, float), mean.shape).copy()
    best_x, best_f = mean.copy(), -np.inf
    history = []
    ctx = mp.get_context("fork")
    with ctx.Pool(workers) as pool:
        for it in range(iters):
            t0 = time.perf_counter()
            xs = mean + sigma * rng.standard_normal((pop, mean.size))
            if keep_best and np.isfinite(best_f):
                xs[0] = best_x
            if lo is not None or hi is not None:
                xs = np.clip(xs, lo, hi)
            fs = np.array(pool.map(fitness, list(xs)))
            order = np.argsort(-fs)
            el = xs[order[:elite]]
            mean = el.mean(axis=0)
            sigma = np.maximum(el.std(axis=0), sigma_min)
            if fs[order[0]] > best_f:
                best_f, best_x = float(fs[order[0]]), xs[order[0]].copy()
            history.append((it, best_f, float(fs[order[:elite]].mean()), time.perf_counter() - t0))
            if log is not None:
                log(f"cem it {it:3d}  best {best_f:9.3f}  elite mean {history[-1][2]:9.3f}  pop mean {fs.mean():9.3f}"
                    f"  {history[-1][3]:5.1f} s")
    return best_x, best_f, history


class SineGait:
    """q(t) = q0 + amp * sin(2 pi f t + phase), per joint; clipped to the joint limits by the rig."""

    def __init__(self, q0: np.ndarray, amp: np.ndarray, phase: np.ndarray, freq: float, ramp: float = 0.5):
        self.q0, self.amp, self.phase = np.asarray(q0, float), np.asarray(amp, float), np.asarray(phase, float)
        self.freq, self.ramp = float(freq), float(ramp)

    def __call__(self, t: float, rig=None) -> np.ndarray:
        fade = min(t / self.ramp, 1.0) if self.ramp > 0 else 1.0        # start the motion smoothly
        return self.q0 + fade * self.amp * np.sin(2.0 * np.pi * self.freq * t + self.phase)
