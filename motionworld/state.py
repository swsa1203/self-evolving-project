"""``state(spec, t)`` -- the single closed-form source of truth.

Rendering, ground truth, and validation all read from here. Nothing in this package
may recover state by inspecting rendered frames; that inversion is what the doc
forbids, and it is also what would let ground truth drift away from pixels.

The PoC locks motion to a single constant-velocity segment with no rotation and no
growth, but the integration below is written for the general N-segment case with
angular velocity and radius rate. That is four extra lines and it means M2/M3
unlock by *relaxing validator rules* rather than by writing new maths -- so the
locked fields can never fall out of sync with the renderer.
"""

from __future__ import annotations

from dataclasses import dataclass

from .geometry import bounding_radius
from .spec import SAMPLE_FRAME_INDICES, Segment, Spec


@dataclass(frozen=True)
class ObjectState:
    id: str
    center_world: tuple[float, float]
    center_screen: tuple[float, float]
    size_px: float
    bounding_radius: float
    angle_deg: float
    visible: bool = True                       # occluder seam; always True in PoC
    occluded_by: tuple[str, ...] = ()


@dataclass(frozen=True)
class WorldState:
    t: float
    camera_center_world: tuple[float, float]
    viewport_wh: tuple[int, int]
    objects: tuple[ObjectState, ...]

    def by_id(self, object_id: str) -> ObjectState:
        for o in self.objects:
            if o.id == object_id:
                return o
        raise KeyError(f"no object {object_id!r} in state at t={self.t}")


def _integrate_scalar(segments: list[Segment], t: float, rate: float) -> float:
    """Integral of a constant rate over the elapsed portion of the segment list."""
    total = 0.0
    for s in segments:
        if t <= s.t0:
            break
        total += rate * (min(t, s.t1) - s.t0)
    return total


def _integrate_velocity(segments: list[Segment], t: float) -> tuple[float, float]:
    x = y = 0.0
    for s in segments:
        if t <= s.t0:
            break
        dt = min(t, s.t1) - s.t0
        x += s.velocity_xy[0] * dt
        y += s.velocity_xy[1] * dt
    return x, y


def state(spec: Spec, t: float) -> WorldState:
    """Full world state at time ``t`` (seconds), computed in closed form.

    ``t`` is used directly rather than accumulated frame by frame, so frame 37 does
    not inherit 37 roundings. All arithmetic is float64.
    """
    duration = spec.render.duration_s
    if not (-1e-9 <= t <= duration + 1e-9):
        raise ValueError(f"t={t} outside [0, {duration}]")
    t = min(max(float(t), 0.0), duration)

    if spec.camera.start_center_xy is None:
        raise ValueError(
            "spec is unresolved (camera.start_center_xy is None); call resolve_spec first"
        )
    cam0 = spec.camera.start_center_xy
    cam_dx, cam_dy = _integrate_velocity(spec.camera.segments, t)
    cam = (cam0[0] + cam_dx, cam0[1] + cam_dy)

    out_w, out_h = spec.render.out_w, spec.render.out_h
    # Screen coords place the camera centre at the middle of the viewport.
    origin_x = cam[0] - out_w / 2.0
    origin_y = cam[1] - out_h / 2.0

    objs: list[ObjectState] = []
    for o in spec.objects:
        dx, dy = _integrate_velocity(o.segments, t)
        wx = o.start_xy[0] + dx
        wy = o.start_xy[1] + dy
        size = o.appearance.size_px + _integrate_scalar(o.segments, t, o.radius_rate)
        size = max(size, 1.0)
        angle = _integrate_scalar(o.segments, t, o.angular_velocity)
        objs.append(
            ObjectState(
                id=o.id,
                center_world=(wx, wy),
                center_screen=(wx - origin_x, wy - origin_y),
                size_px=size,
                bounding_radius=bounding_radius(o.appearance.shape, size),
                angle_deg=angle,
            )
        )

    return WorldState(
        t=t,
        camera_center_world=cam,
        viewport_wh=(out_w, out_h),
        objects=tuple(objs),
    )


def state_at_frame(spec: Spec, frame_idx: int) -> WorldState:
    return state(spec, frame_idx / spec.render.fps)


def states_at_samples(spec: Spec) -> tuple[WorldState, ...]:
    """States at the eight frames the model actually sees."""
    return tuple(state_at_frame(spec, i) for i in SAMPLE_FRAME_INDICES)


def frame_times(spec: Spec) -> tuple[float, ...]:
    return tuple(i / spec.render.fps for i in range(spec.render.n_frames))


# ------------------------------------------------------------------ GT readouts
# Thin accessors so qa.py (M2) never re-derives trajectory maths of its own.


def net_displacement(spec: Spec, object_id: str = "obj1") -> tuple[float, float]:
    """World-frame displacement over the whole clip, t=0 to t=duration.

    **Not for question answers** -- use :func:`net_displacement_sampled`. This spans
    [0, 4.0s] while the model only ever sees [0.2s, 3.7s], so motion hidden in the
    unobserved head and tail counts here but never appears on screen. With a single
    constant-velocity segment the two agree in sign; once multi-segment motion is
    unlocked they can disagree outright. Kept for diagnostics and for the boundary
    reasoning that genuinely concerns the whole clip.
    """
    a = state(spec, 0.0).by_id(object_id).center_world
    b = state(spec, spec.render.duration_s).by_id(object_id).center_world
    return (b[0] - a[0], b[1] - a[1])


def net_displacement_sampled(spec: Spec, object_id: str = "obj1") -> tuple[float, float]:
    """World-frame displacement across the window the model actually sees.

    First sampled frame to last -- indices 2 and 37, i.e. t=0.2s to t=3.7s. Every
    question answer is computed from this, so ground truth can never describe motion
    that never appeared on screen.
    """
    states = states_at_samples(spec)
    a = states[0].by_id(object_id).center_world
    b = states[-1].by_id(object_id).center_world
    return (b[0] - a[0], b[1] - a[1])


def sample_screen_positions(
    spec: Spec, object_id: str = "obj1"
) -> tuple[tuple[float, float], ...]:
    return tuple(s.by_id(object_id).center_screen for s in states_at_samples(spec))


def sample_gap_displacements_pct(
    spec: Spec, object_id: str = "obj1"
) -> tuple[float, float]:
    """Per-gap displacement as % of viewport width, over the 7 inter-sample gaps.

    This is the quantity the speed convention is defined in, so the validator and
    any calibration report must read it from here rather than recomputing.
    """
    pts = sample_screen_positions(spec, object_id)
    out = []
    for a, b in zip(pts, pts[1:]):
        d = ((b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2) ** 0.5
        out.append(d / spec.render.out_w * 100.0)
    return tuple(out)
