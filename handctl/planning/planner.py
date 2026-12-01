"""Rule planner (no VLM): picks a grasp template for a simple solid seen from above, sizes it to the object,
and fills the GraspPlan (docs/architecture.md 3.1, docs/design.md B.4, B.7).

Top-down grasps only: the hand comes down onto the object along the template's approach axis
(for this hand: palm first, the fingers hanging down around the object).

Shapes: box, upright or lying cylinder, sphere, ellipsoid. Anything else has to be reported by perception as
one of these (a light bulb as its globe, an egg as an ellipsoid).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

from ..types import (AuthorityPolicy, ForceClass, GraspPlan, GraspTemplate, N_FINGERS, PrimitiveFit, Role,
                     SceneState, Support, THUMB)

DOWN = np.array([0.0, 0.0, -1.0])
# tripod: thumb against two fingers on flat or round sides. quad: thumb against three fingers on a circle, round
# objects only. tips: a pinch by the fingertip ends, for what is too small or too low for the pads.
FLAT = ("tripod", "tips")
ROUND = ("quad", "tripod", "tips")


@dataclass
class TaskSpec:
    place_xy: tuple = (0.20, 0.10)             # where the object's centre should end up (on the same table)
    force_class: Optional[ForceClass] = ForceClass.FIRM
    m_hat: float = 0.10
    mu_hat: float = 0.8
    template: Optional[str] = None             # force a template (overrides the shape rule)
    place_z: Optional[float] = None            # surface height of the place spot (None = same as the pick)
    place_table_z: Optional[float] = None      # height of the plane AROUND the place spot, if the object is put on
                                               # something narrow (rests); None = the place surface is that plane
    workspace: tuple = ((-0.30, 0.50), (-0.35, 0.35))   # x and y range in which an object can be picked


@dataclass
class PlannerParams:
    pregrasp_dist: float = 0.12                # m above the grasp pose (a scripted approach needs less than
                                               # the 0.20-0.35 m a GRIT policy starts from)
    pre_clear: float = 0.030                   # m of extra aperture at the pre-shape
    close_over: float = 0.035                  # m the scripted closing aims past the surface (if the family allows)
    min_squeeze: float = 0.012                 # m it aims past the surface at least, even beyond the family's end
    max_over_s: float = 0.5                    # how far past s = 1 the closing target may go for that
    release_clear: float = 0.040               # m of extra aperture when releasing
    rim_depth: float = 0.025                   # m below a tall object's top rim where the pads go
    tip_clear: float = 0.005                   # m between the lowest fingertip end and the table (12 mm kept the
                                               # pads above the widest part of low round objects: an egg was lost)
    tip_clear_by_template: dict = field(default_factory=dict)   # exceptions per template
    seat_templates: tuple = ("tips",)          # templates that hold with the fingertip ENDS: these seat the object
    seat_depth: float = 0.008                  # m the contact points go below its centre, if the table allows
    thin_width: float = 0.012                  # m: "thin" = not wider than the rounding of a fingertip end ...
    min_seat: float = 0.002                    # ... such an object is refused if it cannot be seated this deep
    full_close_end: float = 0.006              # m: a family whose end aperture is below this ends because the
                                               # fingertips meet the thumb; only such a family is closed past its end
    min_overlap: float = 0.010                 # m the contact points must be below the object's top ...
    min_overlap_frac: float = 0.35             # ... or this share of its height, whichever is smaller
    carry_height: float = 0.11                 # m the wrist is above the grasp height while carrying
    safety_factor: float = 1.5                 # B.7
    force_target: dict = field(default_factory=lambda: {ForceClass.GENTLE: 0.5, ForceClass.FIRM: 1.0})


@dataclass
class _Solid:
    """What the planner needs to know about the object."""
    round: bool
    centre_z: float
    top: float
    bottom: float
    directions: list                           # candidate (unit horizontal direction, width_at(dz)) pairs
    curved: bool = False                       # round in the plane the pads close in (its sides lean over)


def _horizontal(v: np.ndarray) -> np.ndarray:
    h = np.array([v[0], v[1], 0.0])
    n = np.linalg.norm(h)
    return h / n if n > 1e-9 else np.array([1.0, 0.0, 0.0])


def describe(fit: PrimitiveFit) -> Optional[_Solid]:
    """Width of the solid along horizontal directions, as a function of the height dz above its centre."""
    z, R, size = float(fit.pos[2]), fit.R, fit.size
    x_w = np.array([1.0, 0.0, 0.0])
    if fit.shape == "box":
        vert = int(np.argmax(np.abs(R[2])))
        hz = float(size[vert])
        dirs = [(_horizontal(R[:, k]), (lambda dz, w=2.0 * float(size[k]): w)) for k in range(3) if k != vert]
        return _Solid(False, z, z + hz, z - hz, dirs)
    if fit.shape == "sphere":
        r = float(size[0])
        return _Solid(True, z, z + r, z - r, [(x_w, lambda dz: 2.0 * np.sqrt(max(r * r - dz * dz, 0.0)))],
                      curved=True)
    if fit.shape == "cylinder":
        r, hh = float(size[0]), float(size[1])
        if abs(R[2, 2]) > 0.7:                                   # standing
            return _Solid(True, z, z + hh, z - hh, [(x_w, lambda dz: 2.0 * r)])
        across = np.cross(_horizontal(R[:, 2]), DOWN)            # lying: pinch across the stick
        return _Solid(False, z, z + r, z - r, [(across, lambda dz: 2.0 * np.sqrt(max(r * r - dz * dz, 0.0)))],
                      curved=True)
    if fit.shape == "ellipsoid":
        vert = int(np.argmax(np.abs(R[2])))
        sv = float(size[vert])
        dirs = [(_horizontal(R[:, k]),
                 (lambda dz, s=float(size[k]): 2.0 * s * np.sqrt(max(1.0 - (dz / sv) ** 2, 0.0))))
                for k in range(3) if k != vert]
        return _Solid(True, z, z + sv, z - sv, dirs, curved=True)
    return None


class RulePlanner:
    def __init__(self, templates: dict, task: TaskSpec, params: Optional[PlannerParams] = None,
                 R_home: Optional[np.ndarray] = None, model=None):
        self.templates = templates
        self.task = task
        self.p = params or PlannerParams()
        self.model = model                           # HandModel: fingertip clearance and closing directions
        self.R_home = np.eye(3) if R_home is None else np.asarray(R_home, float)   # wrist orientation at rest
        self._given: dict = {}                       # candidate number -> template it has now
        self._tried: set = set()                     # every template handed out so far

    def new_task(self) -> None:
        """A new object: forget which templates were handed out."""
        self._given = {}
        self._tried = set()

    def plan(self, scene: SceneState, candidate: int) -> Optional[GraspPlan]:
        """candidate 0 = first choice. A candidate keeps its template (a retry repeats the same grasp); a new
        candidate gets the first template that fits what is seen NOW and was not handed out before. Templates that
        cannot reach or fit the object are skipped, so a re-plan is never spent on a grasp that was infeasible from
        the start."""
        fit, task = scene.primitive, self.task
        if fit is None:
            return None
        (x0, x1), (y0, y1) = task.workspace
        if not (x0 <= fit.pos[0] <= x1 and y0 <= fit.pos[1] <= y1):
            return None                                          # the object is out of reach
        solid = describe(fit)
        if solid is None:
            return None
        names = (task.template,) if task.template else (ROUND if solid.round else FLAT)
        name = self._given.get(candidate)
        if name in self.templates and name in names:             # (a template is kept only on a shape it is meant for)
            plan = self._plan_with(self.templates[name], scene, solid)
            if plan is not None:
                return plan                                      # (else: it no longer fits; this candidate moves on)
        for name in names:
            if name in self.templates and name not in self._tried:
                plan = self._plan_with(self.templates[name], scene, solid)
                if plan is not None:
                    self._given[candidate] = name
                    self._tried.add(name)
                    return plan
        return None

    def _s_close(self, tmpl: GraspTemplate, width: float) -> float:
        """Family parameter of the scripted closing target. The target lies past the object's surface, otherwise
        no force builds up and no contact is ever confirmed. For an object about as thin as the family's end
        aperture (a chopstick) that means going past s = 1, continuing the last piece of the aperture table."""
        p = self.p
        s, a = tmpl.aperture_table[:, 0], tmpl.aperture_table[:, 1]
        w_min = float(a[-1])
        target = width - float(np.clip(width - w_min, p.min_squeeze, p.close_over))
        if target >= w_min or w_min > p.full_close_end:
            # (a family that ends because neighbouring fingers meet, like quad at 29.6 mm, stays on its line)
            return float(min(tmpl.s_for_aperture(max(target, w_min)), 1.0))
        slope = (a[-1] - a[-2]) / (s[-1] - s[-2])                # negative: aperture per unit of s
        return float(min(s[-1] + (target - w_min) / slope, s[-1] + p.max_over_s))

    # ------------------------------------------------------------------ one template

    def _plan_with(self, tmpl: GraspTemplate, scene: SceneState, solid: _Solid) -> Optional[GraspPlan]:
        fit, task, p = scene.primitive, self.task, self.p
        # hand axes: approach (onto the object), opposition (thumb pad -> finger pads), lateral
        a_h = tmpl.approach_axis / np.linalg.norm(tmpl.approach_axis)
        o_h = tmpl.opposition_axis - (tmpl.opposition_axis @ a_h) * a_h
        o_h /= np.linalg.norm(o_h)
        H = np.column_stack([o_h, np.cross(a_h, o_h), a_h])
        w_min = float(tmpl.aperture_table[-1, 1])                # the family cannot close further than this

        # the horizontal direction the pads close along: the narrowest one this template can open for
        choices = [(d, wf) for d, wf in solid.directions if wf(0.0) <= tmpl.w_max - p.pre_clear] or solid.directions
        direction, width_at = min(choices, key=lambda dw: dw[1](0.0))

        # height of the contact points: the object's centre, or near the top rim of a tall one; never so low that
        # a fingertip of a participating finger would touch the table while closing
        height = solid.top - solid.bottom
        want = solid.centre_z
        full = float(width_at(0.0))
        seated = False
        if not solid.curved and solid.top - solid.centre_z > p.rim_depth + 0.005:
            want = max(solid.top - p.rim_depth, solid.centre_z)  # straight walls: near the top rim
        elif tmpl.taxonomy_id in p.seat_templates:
            # The fingertip pinch seats the object. The tip ends are round: with the contact points at the height
            # of the object's centre they touch it ABOVE its widest part (or on an upper edge), the squeeze then
            # pushes it out downwards and only friction holds it (measured: contact normals 22-35 deg off, lost at a
            # friction of 0.6). About 13 mm up from the tip ends the fingertips face each other: the contact points
            # go seat_depth below the centre, as far as the table allows.
            want = solid.centre_z - p.seat_depth
            width_at = lambda dz, w=full: w                      # sized for the whole object, wherever the tips are
            seated = True
        table_z = scene.support_z if scene.table_z is None else scene.table_z
        tip_clear = p.tip_clear_by_template.get(tmpl.taxonomy_id, p.tip_clear)
        grasp_z, q_ref = want, None
        for _ in range(3):                                       # the reach depends on the posture, hence on the width
            width = float(width_at(grasp_z - solid.centre_z))
            if width > tmpl.w_max - 0.5 * p.pre_clear or width < w_min + 0.001:
                return None                                      # does not fit this template
            q_ref = tmpl.posture(tmpl.s_for_aperture(width))
            q_pre = tmpl.posture(tmpl.s_for_aperture(width + p.pre_clear))
            q_close = tmpl.posture(self._s_close(tmpl, width))
            low = table_z
            reach = None
            if self.model is not None:
                reach = 0.0                                      # how far the fingertips reach below the contacts
                for q in (q_pre, q_ref, q_close):
                    tips = self.model.tip_points(q)
                    for i in np.flatnonzero(tmpl.finger_mask):
                        reach = max(reach, float((tips[i] - tmpl.center) @ a_h))
                low = table_z + reach + tip_clear
            new_z = max(want, low)
            if abs(new_z - grasp_z) < 1e-5:
                break
            grasp_z = new_z
        if grasp_z > solid.top - min(p.min_overlap, p.min_overlap_frac * height):
            return None                                          # the contact points would not reach the object
        if seated and full <= p.thin_width and grasp_z > solid.centre_z - p.min_seat:
            return None                                          # a thin thing that cannot be seated: the tip ends
                                                                 # alone do not hold it
        # the same fingertip clearance at the place spot: an object taken from rests and put on a bare table would
        # need the fingertips under that table (it was dropped 5 mm instead)
        place_z = scene.support_z if task.place_z is None else task.place_z
        place_table = task.place_table_z if task.place_table_z is not None else (
            table_z if task.place_z is None else place_z)
        # (1 mm of slack: the height iteration above stops within that)
        if reach is not None and grasp_z - reach + (place_z - scene.support_z) < place_table + tip_clear - 0.001:
            return None
        width = float(width_at(grasp_z - solid.centre_z))
        if width > tmpl.w_max - 0.5 * p.pre_clear or width < w_min + 0.001:
            return None
        q_ref = tmpl.posture(tmpl.s_for_aperture(width))
        q_pre = tmpl.posture(tmpl.s_for_aperture(width + p.pre_clear))
        q_close = tmpl.posture(self._s_close(tmpl, width))
        # The release posture stays on the template line (pads `release_clear` wider than the object).
        # A flat hand would drive the fingertips into the support under a low object, and with q_open on
        # the line the regulator's closing direction u = (q_ref - q_open) is the direction the pads close in.
        q_open = tmpl.posture(tmpl.s_for_aperture(width + p.release_clear))

        # of the two ways to align the opposition axis, take the one that turns the wrist least
        direction = _horizontal(direction)
        best = None
        for sgn in (1.0, -1.0):
            o_w = sgn * direction
            W = np.column_stack([o_w, np.cross(DOWN, o_w), DOWN])
            R = W @ H.T
            if best is None or np.trace(self.R_home.T @ R) > np.trace(self.R_home.T @ best):
                best = R
        R_grasp = best
        grasp_pt = np.array([fit.pos[0], fit.pos[1], grasp_z])
        p_grasp = grasp_pt - R_grasp @ tmpl.center
        p_pregrasp = p_grasp - DOWN * p.pregrasp_dist

        u_close = None
        if self.model is not None:
            u_close = np.zeros((N_FINGERS, 4))
            for i in np.flatnonzero(tmpl.finger_mask):           # joint-space image of the pressing direction
                press = o_h if i == THUMB else -o_h
                g = self.model.pad_jacobian(q_ref, int(i)).T @ press
                u_close[i] = g / np.linalg.norm(g)

        # force targets per finger (B.4, B.7)
        cls = task.force_class
        n_force = sum(1 for r in tmpl.roles if r == Role.FORCE)
        if cls == ForceClass.POWER:
            f_sum = p.safety_factor * task.m_hat * 9.81 / (2.0 * task.mu_hat)
            # for a light object the friction formula gives a force near the joint friction, which cannot
            # be regulated without tactile sensing (B.1, B.4): POWER never asks for less than FIRM
            each = max(f_sum / max(n_force, 1), p.force_target[ForceClass.FIRM])
        else:
            each = p.force_target[cls or ForceClass.FIRM]
        force_target = np.array([each if r == Role.FORCE else 0.0 for r in tmpl.roles])

        delta = np.array([task.place_xy[0] - fit.pos[0], task.place_xy[1] - fit.pos[1]])
        p_preplace = p_grasp + np.array([delta[0], delta[1], p.carry_height])
        return GraspPlan(
            taxonomy_id=tmpl.taxonomy_id, q_open=q_open, q_pre=q_pre, q_ref=q_ref, q_close=q_close,
            finger_mask=tmpl.finger_mask.copy(), roles=tuple(tmpl.roles), fingertip_grasp=tmpl.fingertip_grasp,
            palm_involved=tmpl.palm_involved, require_thumb=bool(tmpl.finger_mask[THUMB]), min_confirmed_others=1,
            force_class=cls, force_target=force_target, m_hat=task.m_hat, mu_hat=task.mu_hat,
            authority_policy=AuthorityPolicy.PER_FINGER, p_pregrasp=p_pregrasp, p_grasp=p_grasp, R_grasp=R_grasp,
            approach_dir=DOWN.copy(), p_preplace=p_preplace,
            place_support=Support(xy=p_grasp[:2] + delta, z=place_z, name="place"),
            pick_support=Support(xy=p_grasp[:2].copy(), z=scene.support_z, name="pick"),
            object_place_xyz=np.array([task.place_xy[0], task.place_xy[1], fit.pos[2] + (place_z - scene.support_z)]),
            u_close=u_close,
        )
