"""Arm E of the transfer study: the response surface over the star design and its calibration.

Design: ``docs/NN_dyssol_sprgran_transfer.md``, section 6 ("Arm E in detail"). Everything here
works on arrays that are already on the model grid; nothing starts Dyssol and nothing is trained.

* **Surface.** Per plan, output and time point a quadratic polynomial without interaction terms
  in the three constants of the unit, ``y(x) = c + sum_j (b_j x_j + q_j x_j^2)``. ``x`` are the
  constants in the coordinates of the box of the star design (-1 at the lower bound, 0 at the
  centre, +1 at the upper bound). The 7 runs of the star design determine the 7 coefficients
  exactly: ``c`` is the run at the centre, ``b_j`` half the difference and ``q_j`` the mean of
  the two runs at the bounds of constant ``j`` minus the centre.
* **Calibration** of a cell at ``n`` plant runs: least squares of the surface against the
  observations of those runs (the size samples, the measured exhaust temperature and exhaust
  humidity, the solids flow of the product), each divided by its error, over the three constants
  within the box. The objective is a polynomial of degree four in ``x``; it is minimised from a
  fixed set of starts (:data:`STARTS`) and the lowest minimum is taken.
* **Prediction.** The surface at the calibrated constants gives a whole run from its start. For
  the sizes the prediction of the reading is **anchored** like that of the other arms: the last
  sample plus the change the surface gives over the horizon; the prediction that is not anchored
  is the surface itself.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import least_squares

from twinlink_ml.dyssol_dynamic.spray_transfer import STAR_BOX, UnitConstants, star_points
from twinlink_ml.dyssol_dynamic.transfer_plant import (
    EXHAUST_SENSORS,
    INLINE_FIRST_ORIGIN,
    INLINE_HORIZON_STEPS,
    INLINE_TARGETS,
    PlantView,
    SizeSamples,
    inline_origins,
)

__all__ = [
    "PARAMETERS",
    "STARTS",
    "Calibration",
    "Observations",
    "PlanSurface",
    "Surface",
    "calibrate",
    "from_unit",
    "inline_predictions",
    "observations",
    "plan_surface",
    "size_predictions",
    "to_unit",
]

PARAMETERS: Final[tuple[str, ...]] = tuple(STAR_BOX)
"""The three constants of the unit, in the order of the box."""
_LOW: Final = np.array([STAR_BOX[name][0] for name in PARAMETERS])
_HIGH: Final = np.array([STAR_BOX[name][1] for name in PARAMETERS])
_CENTRE: Final = 0.5 * (_LOW + _HIGH)
_HALF: Final = 0.5 * (_HIGH - _LOW)
STARTS: Final[tuple[tuple[float, float, float], ...]] = (
    (0.0, 0.0, 0.0),
    *((a, b, c) for a in (-0.5, 0.5) for b in (-0.5, 0.5) for c in (-0.5, 0.5)),
)
"""Starts of the calibration in the coordinates of the box: the centre and the 8 points half way
to the corners."""
BOUND_TOLERANCE: Final = 1e-9


def to_unit(constants: UnitConstants) -> NDArray[np.float64]:
    """The constants in the coordinates of the box (-1 to 1)."""
    values = np.array([getattr(constants, name) for name in PARAMETERS], dtype=np.float64)
    return (values - _CENTRE) / _HALF


def from_unit(x: ArrayLike) -> UnitConstants:
    """The constants that belong to a point of the box in its coordinates."""
    values = _CENTRE + _HALF * np.asarray(x, dtype=np.float64)
    return UnitConstants(**{name: float(v) for name, v in zip(PARAMETERS, values, strict=True)})


@dataclass(frozen=True)
class Surface:
    """``y(x) = centre + sum_j (linear[j] x_j + quadratic[j] x_j^2)`` for arrays of any shape."""

    centre: NDArray[np.float64]
    linear: NDArray[np.float64]
    """Shape (3, *shape of ``centre``)."""
    quadratic: NDArray[np.float64]

    @classmethod
    def from_star(cls, values: Mapping[str, ArrayLike]) -> Surface:
        """The surface through the 7 runs of the star design (keys of ``star_points()``)."""
        if set(values) != set(star_points()):
            raise ValueError("the values of exactly the 7 points of the star design are needed")
        centre = np.asarray(values["centre"], dtype=np.float64)
        linear, quadratic = [], []
        for name in PARAMETERS:
            low = np.asarray(values[f"{name}_low"], dtype=np.float64)
            high = np.asarray(values[f"{name}_high"], dtype=np.float64)
            if low.shape != centre.shape or high.shape != centre.shape:
                raise ValueError("the runs of the star design differ in shape")
            linear.append(0.5 * (high - low))
            quadratic.append(0.5 * (high + low) - centre)
        surface = cls(centre, np.stack(linear), np.stack(quadratic))
        if not all(np.all(np.isfinite(a)) for a in (centre, surface.linear, surface.quadratic)):
            raise ValueError("a run of the star design holds a value that is not finite")
        return surface

    def at(self, x: ArrayLike) -> NDArray[np.float64]:
        """The surface at a point of the box (its coordinates), shape of ``centre``."""
        point = np.asarray(x, dtype=np.float64)
        if point.shape != (len(PARAMETERS),):
            raise ValueError("a point has three coordinates")
        out = self.centre.copy()
        for j, value in enumerate(point):
            out += self.linear[j] * value + self.quadratic[j] * value**2
        return out


@dataclass(frozen=True)
class PlanSurface:
    """The surfaces of one plan on the model grid: the sizes and the inline targets."""

    time_s: NDArray[np.float64]
    sizes: Surface
    """Shape (grid steps, quantiles), columns as ``SIZE_TARGETS``."""
    inline: Surface
    """Shape (grid steps, targets), columns as ``INLINE_TARGETS``."""


def plan_surface(views: Mapping[str, PlantView]) -> PlanSurface:
    """The surfaces of a plan from the exact views of its 7 runs (keys of ``star_points()``)."""
    if set(views) != set(star_points()):
        raise ValueError("the views of exactly the 7 points of the star design are needed")
    time = views["centre"].time_s
    for name, view in views.items():
        if view.time_s.shape != time.shape or not np.allclose(view.time_s, time):
            raise ValueError(f"{name}: the model grid differs from that of the centre")
    return PlanSurface(
        time_s=time,
        sizes=Surface.from_star({name: view.sizes for name, view in views.items()}),
        inline=Surface.from_star(
            {
                name: np.column_stack([view.inline[target].true for target in INLINE_TARGETS])
                for name, view in views.items()
            }
        ),
    )


# ------------------------------------------------------------------------------------ calibration


@dataclass(frozen=True)
class Observations:
    """What arm E sees of one plant run, each value with the error it is divided by."""

    sample_steps: NDArray[np.int64]
    """Model-grid steps of the size samples after the one at the start of the run."""
    sizes: NDArray[np.float64]
    """The samples as the laboratory reports them, shape (samples, quantiles)."""
    size_scale: NDArray[np.float64]
    """Sampling error times the sample (the standard deviation of a relative error)."""
    inline_steps: NDArray[np.int64]
    """Model-grid steps from the first evaluated one on (the first 900 s are left out)."""
    inline: NDArray[np.float64]
    """Measured exhaust temperature and humidity and the weighed product flow."""
    inline_scale: NDArray[np.float64]


def observations(
    view: PlantView, samples: SizeSamples, error: float, product_scale: float
) -> Observations:
    """The observations of a plant run in one cell.

    The sample at the start of the run is left out (the start bed is the same at every point of
    the box). Scales: a size sample by ``error`` times its value, the exhaust signals by the
    standard deviation of the noise of their sensors, the product flow (weighed without an error
    in the plant path) by ``product_scale``.
    """
    if error <= 0.0 or product_scale <= 0.0:
        raise ValueError("the sampling error and the scale of the product flow must be positive")
    step = float(view.time_s[1] - view.time_s[0])
    steps = np.rint(samples.time_s[1:] / step).astype(np.int64)
    if not np.allclose(view.time_s[steps], samples.time_s[1:]):
        raise ValueError("a sample does not lie on the model grid")
    inline_steps = np.arange(INLINE_FIRST_ORIGIN, view.time_s.size, dtype=np.int64)
    scale = np.array(
        [
            EXHAUST_SENSORS[name].noise_sd if name in EXHAUST_SENSORS else product_scale
            for name in INLINE_TARGETS
        ]
    )
    return Observations(
        sample_steps=steps,
        sizes=samples.sampled[1:],
        size_scale=error * np.abs(samples.sampled[1:]),
        inline_steps=inline_steps,
        inline=np.column_stack(
            [view.inline[name].measured[inline_steps] for name in INLINE_TARGETS]
        ),
        inline_scale=scale,
    )


@dataclass(frozen=True)
class Calibration:
    """Outcome of a calibration of arm E."""

    constants: UnitConstants
    unit: tuple[float, float, float]
    """The constants in the coordinates of the box."""
    cost: float
    """Half the sum of the squared scaled residuals at the minimum."""
    residuals: int
    at_bound: tuple[bool, bool, bool]
    best_start: int
    start_costs: tuple[float, ...]
    """Cost reached from every start of :data:`STARTS`."""


def _stack(
    surfaces: Sequence[PlanSurface], observed: Sequence[Observations]
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Scaled rows of the least-squares problem: ``c - y``, ``b`` and ``q`` over the scale."""
    if len(surfaces) != len(observed) or not surfaces:
        raise ValueError("one surface per observed run is needed")
    constant, linear, quadratic = [], [], []
    for surface, obs in zip(surfaces, observed, strict=True):
        for part, steps, values, scale in (
            (surface.sizes, obs.sample_steps, obs.sizes, obs.size_scale),
            (surface.inline, obs.inline_steps, obs.inline, obs.inline_scale),
        ):
            constant.append(((part.centre[steps] - values) / scale).ravel())
            linear.append((part.linear[:, steps] / scale).reshape(len(PARAMETERS), -1))
            quadratic.append((part.quadratic[:, steps] / scale).reshape(len(PARAMETERS), -1))
    return (
        np.concatenate(constant),
        np.concatenate(linear, axis=1),
        np.concatenate(quadratic, axis=1),
    )


def calibrate(surfaces: Sequence[PlanSurface], observed: Sequence[Observations]) -> Calibration:
    """Least squares of the surfaces against the observations of the plant runs, within the box."""
    constant, linear, quadratic = _stack(surfaces, observed)
    if not np.all(np.isfinite(constant)):
        raise ValueError("an observation or its scale is not finite")

    def residuals(x: NDArray[np.float64]) -> NDArray[np.float64]:
        return constant + x @ linear + (x * x) @ quadratic

    def jacobian(x: NDArray[np.float64]) -> NDArray[np.float64]:
        return (linear + 2.0 * x[:, None] * quadratic).T

    fits = [
        least_squares(residuals, np.array(start), jac=jacobian, bounds=(-1.0, 1.0), method="trf")
        for start in STARTS
    ]
    costs = tuple(float(fit.cost) for fit in fits)
    best = int(np.argmin(costs))
    x = np.clip(fits[best].x, -1.0, 1.0)
    return Calibration(
        constants=from_unit(x),
        unit=(float(x[0]), float(x[1]), float(x[2])),
        cost=costs[best],
        residuals=int(constant.size),
        at_bound=tuple(bool(abs(abs(v) - 1.0) <= BOUND_TOLERANCE) for v in x),  # type: ignore[arg-type]
        best_start=best,
        start_costs=costs,
    )


# ------------------------------------------------------------------------------------ predictions


def size_predictions(
    surface: PlanSurface, x: ArrayLike, samples: SizeSamples, *, anchored: bool
) -> NDArray[np.float64]:
    """Arm E at the samples of the horizon of every anchor, shape (anchors, samples, quantiles).

    Anchored: the sample at the anchor plus the change the surface gives from the anchor to the
    later sample. Not anchored: the surface at the later sample.
    """
    step = float(surface.time_s[1] - surface.time_s[0])
    steps = np.rint(samples.time_s / step).astype(np.int64)
    at_samples = surface.sizes.at(x)[steps]
    anchors = samples.anchors()
    later = anchors[:, None] + np.arange(1, samples.horizon_samples + 1)[None, :]
    if not anchored:
        return at_samples[later]
    return samples.sampled[anchors, None, :] + at_samples[later] - at_samples[anchors, None, :]


def inline_predictions(surface: PlanSurface, x: ArrayLike) -> NDArray[np.float64]:
    """Arm E over the rollout steps 1 to 36 from every origin, shape (origins, 36, targets)."""
    values = surface.inline.at(x)
    origins = inline_origins(values.shape[0])
    steps = np.arange(1, INLINE_HORIZON_STEPS + 1)
    return values[origins[:, None] + steps[None, :]]
