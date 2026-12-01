"""Timeline figure of one episode from Runner.arrays()."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ..types import FINGER_NAMES

COLORS = ["#d1495b", "#2e86ab", "#3caea3", "#edae49", "#7768ae"]


def _phase_spans(t, phase):
    spans, start = [], 0
    for k in range(1, len(t) + 1):
        if k == len(t) or phase[k] != phase[start]:
            spans.append((t[start], t[k - 1], phase[start]))
            start = k
    return spans


def timeline(a: dict, path: str, title: str = "") -> None:
    t = a["t"]
    if len(t) == 0:
        return
    fig, axes = plt.subplots(5, 1, figsize=(13, 13), sharex=True)
    spans = _phase_spans(t, a["phase"])
    for ax in axes:
        for k, (t0, t1, name) in enumerate(spans):
            ax.axvspan(t0, t1, color="#f0f0f0" if k % 2 else "#ffffff", zorder=0)
        ax.grid(alpha=0.25)
    ax = axes[0]
    ax.plot(t, a["wrist"][:, 2], "k", label="wrist z")
    ax.plot(t, a["obj"][:, 2], color="#d1495b", label="object z")
    ax.set_ylabel("height [m]")
    ax.legend(loc="upper right", ncol=2, fontsize=8)
    top = ax.get_ylim()[1]
    for t0, t1, name in spans:
        ax.text(t0, top, name.replace("_", " "), rotation=60, fontsize=7, va="bottom", ha="left")
    ax = axes[1]
    for i in range(5):
        ax.step(t, a["state"][:, i] + 0.12 * (i - 2), where="post", color=COLORS[i], label=FINGER_NAMES[i])
    ax.set_yticks([0, 1, 2, 3], ["MONITOR", "DETECT", "REGULATE", "RETURN"])
    ax.set_ylabel("finger state")
    ax.legend(loc="upper right", ncol=5, fontsize=8)
    ax = axes[2]
    for i in range(5):
        ax.plot(t, a["tau_app"][:, i], color=COLORS[i], lw=1.2)
        ax.plot(t, a["target"][:, i], color=COLORS[i], lw=0.9, ls="--")
    ax.set_ylabel("closing torque along u [N m]\n(solid: applied, dashed: target)")
    ax = axes[3]
    for i in range(5):
        ax.plot(t, a["f_true"][:, i], color=COLORS[i], lw=1.0)
    ax.plot(t, a["f_true"].sum(axis=1), color="0.4", lw=0.8, ls=":", label="sum")
    ax.set_ylabel("true contact force\non the object [N]")
    ax.legend(loc="upper right", fontsize=8)
    ax = axes[4]
    ax.plot(t, a["load"], "k", label="arm load estimate [N]")
    ax.plot(t, a["scale"], color="#2e86ab", label="scale")
    ax.plot(t, a["gamma"], color="#edae49", label="gamma_ff")
    ax.set_ylabel("load / factors")
    ax.set_xlabel("time [s]")
    ax.legend(loc="upper right", ncol=3, fontsize=8)
    if title:
        fig.suptitle(title, y=0.995, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
