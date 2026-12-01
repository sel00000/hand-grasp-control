"""Loader of the grasp templates and fingertip pads written by handctl.planning.grasp_synth
(configs/grasps_left.yaml)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from ..types import FINGER_NAMES, N_FINGERS, N_JOINTS, GraspTemplate, Pad, Role

_ARRAYS = ("q_open", "q_wide", "q_tips", "center", "opposition_axis", "approach_axis")


def _read(path) -> dict:
    with open(Path(path), "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def template_from_dict(e: dict) -> GraspTemplate:
    kw = {k: np.asarray(e[k], dtype=float) for k in _ARRAYS}
    for k in ("q_open", "q_wide", "q_tips"):
        if kw[k].shape != (N_JOINTS,):
            raise ValueError(f"template {e.get('taxonomy_id')}: {k} has shape {kw[k].shape}")
    table = np.asarray(e["aperture_table"], dtype=float)
    if table.ndim != 2 or table.shape[1] != 2 or table.shape[0] < 2:
        raise ValueError(f"template {e.get('taxonomy_id')}: aperture_table has shape {table.shape}")
    roles = tuple(Role[r] for r in e["roles"])
    mask = np.asarray(e["finger_mask"], dtype=bool)
    if len(roles) != N_FINGERS or mask.shape != (N_FINGERS,):
        raise ValueError(f"template {e.get('taxonomy_id')}: roles / finger_mask need {N_FINGERS} entries")
    return GraspTemplate(taxonomy_id=str(e["taxonomy_id"]), w_max=float(e["w_max"]), finger_mask=mask, roles=roles,
                         fingertip_grasp=bool(e["fingertip_grasp"]), palm_involved=bool(e["palm_involved"]),
                         aperture_table=table, **kw)


def template_to_dict(t: GraspTemplate) -> dict:
    """Inverse of template_from_dict (plain lists and names, for yaml)."""
    r = lambda a, n=6: [round(float(v), n) for v in np.asarray(a).ravel()]
    return {
        "taxonomy_id": t.taxonomy_id,
        "q_open": r(t.q_open, 5), "q_wide": r(t.q_wide, 5), "q_tips": r(t.q_tips, 5),
        "w_max": round(float(t.w_max), 5),
        "finger_mask": [bool(b) for b in t.finger_mask],
        "roles": [ro.name for ro in t.roles],
        "fingertip_grasp": bool(t.fingertip_grasp), "palm_involved": bool(t.palm_involved),
        "center": r(t.center), "opposition_axis": r(t.opposition_axis, 5), "approach_axis": r(t.approach_axis, 5),
        "aperture_table": [[round(float(s), 4), round(float(a), 6)] for s, a in t.aperture_table],
    }


def load_templates(path) -> dict[str, GraspTemplate]:
    """taxonomy_id -> GraspTemplate."""
    out = {}
    for e in _read(path).get("templates", []) or []:
        t = template_from_dict(e)
        out[t.taxonomy_id] = t
    return out


def load_pads(path) -> dict[int, Pad]:
    """Finger index (types.THUMB ... PINKY) -> Pad (position and outward normal in the pad body's frame)."""
    pads = _read(path)["pads"]
    out = {}
    for i, name in enumerate(FINGER_NAMES):
        e = pads[name]
        n = np.asarray(e["normal"], dtype=float)
        out[i] = Pad(body=str(e["body"]), pos=np.asarray(e["pos"], dtype=float), normal=n / np.linalg.norm(n))
    return out
