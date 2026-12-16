"""Arm E of the transfer study: the response surface over the star design and its calibration.

Design: ``docs/59_dyssol_sprgran_transfer.md``, section 6 ("Arm E in detail"). Everything here
works on arrays that are already on the model grid; nothing starts Dyssol and nothing is trained.

* **Surface.** Per plan, output and time point a quadratic polynomial without interaction terms
  in the three constants of the unit, ``y(x) = c + sum_j (b_j x_j + q_j x_j^2)``. ``x`` are the
  constants in the coordinates of the box of the star design (-1 at the lower bound, 0 at the
  centre, +1 at the upper bound). The 7 runs of the star design determine the 7 coefficients
  exactly: ``c`` is the run at the centre, ``b_j`` half the difference and ``q_j`` the mean of
  the two runs at the bounds of constant ``j`` minus the centre. Where a run of the star design
  failed twice, its run is computed at a point moved by a small step
  (:func:`replacement_candidates`) and the 7 coefficients are solved from the 7 points as they
  are (:meth:`Surface.from_points`).
* **Calibration** of a cell at ``n`` plant runs: least squares of the surface against the
  observations of those runs (the size samples, the measured exhaust temperature and exhaust
  humidity, the solids flow of the product), each divided by its error, over the three constants
  within the box. The objective is a polynomial of degree four in ``x``; it is minimised from a
  fixed set of starts (:data:`STARTS`) and the lowest minimum is taken. The calibration can be
  restricted to a part of the observed quantities (``quantities``): arm E_g of the addendum
  Phase C (section 30 of the design document) observes the three sizes alone.
* **Prediction.** The surface at the calibrated constants gives a whole run from its start. For
  the sizes the prediction of the reading is **anchored** like that of the other arms: the last
  sample plus the change the surface gives over the horizon; the prediction that is not anchored
  is the surface itself.
* **Check of the surface.** :func:`surface_difference` compares the surface with a direct run
  at the same constants; :func:`coverage_sets` chooses the calibrations at whose constants
  the surface of arm E_g is checked (section 33 of the design document).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any, Final

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import least_squares

from twinlink_ml.dyssol_dynamic.spray_transfer import STAR_BOX, UnitConstants, star_points
from twinlink_ml.dyssol_dynamic.transfer_plant import (
    EXHAUST_SENSORS,
    INLINE_FIRST_ORIGIN,
    INLINE_HORIZON_STEPS,
    INLINE_TARGETS,
    SIZE_TARGETS,
    PlantView,
    SizeSamples,
    inline_origins,
    rms,
)

__all__ = [
    "COVERAGE_SETS",
    "OBSERVED",
    "PARAMETERS",
    "REPLACEMENT_STEP",
    "STARTS",
    "Calibration",
    "Observations",
    "PlanSurface",
    "Surface",
    "calibrate",
    "calibrate_views",
    "coverage_sets",
    "from_unit",
    "inline_predictions",
    "moved_candidates",
    "observations",
    "plan_surface",
    "replacement_candidates",
    "size_predictions",
    "star_plan_runs",
    "surface_difference",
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
_CONDITION_LIMIT: Final = 1e4
"""Condition number of the 7 equations above which 7 points are refused (the star design has
about 6; a point moved by a few steps changes it little)."""


def to_unit(constants: UnitConstants) -> NDArray[np.float64]:
    """The constants in the coordinates of the box (-1 to 1)."""
    values = np.array([getattr(constants, name) for name in PARAMETERS], dtype=np.float64)
    return (values - _CENTRE) / _HALF


def from_unit(x: ArrayLike) -> UnitConstants:
    """The constants that belong to a point of the box in its coordinates."""
    values = _CENTRE + _HALF * np.asarray(x, dtype=np.float64)
    return UnitConstants(**{name: float(v) for name, v in zip(PARAMETERS, values, strict=True)})


REPLACEMENT_STEP: Final = 0.02
"""Step, in the coordinates of the box, by which the point of a run of the star design that
failed twice is moved (setting 50 of the design document)."""


def nominal_unit(point: str) -> NDArray[np.float64]:
    """A point of the star design in the coordinates of the box (entries -1, 0 or 1)."""
    return np.rint(to_unit(star_points()[point]))


def replacement_candidates(point: str) -> tuple[tuple[float, float, float], ...]:
    """Where the run of a point of the star design is computed instead, in the order tried.

    The centre: one step along each constant in turn, upwards before downwards. A bound of a
    constant: one, two and three steps inwards along that constant.
    """
    nominal = nominal_unit(point)
    moved: list[NDArray[np.float64]] = []
    if not nominal.any():
        for j in range(len(PARAMETERS)):
            for sign in (1.0, -1.0):
                x = np.zeros(len(PARAMETERS))
                x[j] = sign * REPLACEMENT_STEP
                moved.append(x)
    else:
        moved.extend(nominal * (1.0 - k * REPLACEMENT_STEP) for k in (1, 2, 3))
    return tuple((float(x[0]), float(x[1]), float(x[2])) for x in moved)


def moved_candidates(x: ArrayLike) -> tuple[tuple[float, float, float], ...]:
    """Points one step beside a point of the box, in the order tried; none outside the box.

    For a direct run of the check of the surface that failed twice: one step along each
    constant in turn, upwards before downwards.
    """
    point = np.asarray(x, dtype=np.float64)
    if point.shape != (len(PARAMETERS),):
        raise ValueError("a point has three coordinates")
    moved = []
    for j in range(len(PARAMETERS)):
        for sign in (1.0, -1.0):
            y = point.copy()
            y[j] += sign * REPLACEMENT_STEP
            if abs(y[j]) <= 1.0:
                moved.append((float(y[0]), float(y[1]), float(y[2])))
    return tuple(moved)


def star_plan_runs(
    plan: str, replaced: Mapping[str, Mapping[str, Any]] | None = None
) -> tuple[dict[str, str], dict[str, tuple[float, ...]]]:
    """Point of the star design -> the run of ``plan`` that stands for it, and the moved points.

    ``plan``: the name of the runs of a plan without the point (``star_<role>_<seed>``).
    ``replaced``: name of a run that failed twice -> ``run`` (the name of its replacement) and
    ``unit`` (the coordinates in the box the replacement was computed at), as the file
    ``design_replacements.json`` of the folder of a star design holds them.
    """
    names: dict[str, str] = {}
    at: dict[str, tuple[float, ...]] = {}
    for point in star_points():
        name = f"{plan}_{point}"
        entry = (replaced or {}).get(name)
        names[point] = name if entry is None else str(entry["run"])
        if entry is not None:
            at[point] = tuple(float(v) for v in entry["unit"])
    return names, at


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
        return cls(centre, np.stack(linear), np.stack(quadratic))._checked()

    @classmethod
    def from_points(cls, points: Sequence[tuple[ArrayLike, ArrayLike]]) -> Surface:
        """The surface through 7 runs at given points of the box: (coordinates, values) each.

        For a plan in which a run was computed at a moved point. The 7 coefficients are the
        solution of the 7 equations ``y(x_i) = values_i``; with the 7 points of the star design
        this is :meth:`from_star` up to rounding.
        """
        count = 1 + 2 * len(PARAMETERS)
        x = np.array([np.asarray(point, dtype=np.float64) for point, _ in points])
        if x.shape != (count, len(PARAMETERS)):
            raise ValueError("7 points with three coordinates each are needed")
        values = [np.asarray(value, dtype=np.float64) for _, value in points]
        shape = values[0].shape
        if any(value.shape != shape for value in values):
            raise ValueError("the runs of the star design differ in shape")
        matrix = np.concatenate([np.ones((count, 1)), x, x**2], axis=1)
        if np.linalg.cond(matrix) > _CONDITION_LIMIT:
            raise ValueError("the 7 points do not determine the surface")
        solved = np.linalg.solve(matrix, np.stack([value.ravel() for value in values]))
        return cls(
            solved[0].reshape(shape),
            solved[1 : 1 + len(PARAMETERS)].reshape(len(PARAMETERS), *shape),
            solved[1 + len(PARAMETERS) :].reshape(len(PARAMETERS), *shape),
        )._checked()

    def _checked(self) -> Surface:
        if not all(np.all(np.isfinite(a)) for a in (self.centre, self.linear, self.quadratic)):
            raise ValueError("a run of the star design holds a value that is not finite")
        return self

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


def plan_surface(
    views: Mapping[str, PlantView], at: Mapping[str, ArrayLike] | None = None
) -> PlanSurface:
    """The surfaces of a plan from the exact views of its 7 runs (keys of ``star_points()``).

    ``at``: points whose run was computed at a moved point -> the coordinates of that point in
    the box (:func:`star_plan_runs`); the surface then goes through the 7 points as they are.
    """
    if set(views) != set(star_points()):
        raise ValueError("the views of exactly the 7 points of the star design are needed")
    time = views["centre"].time_s
    for name, view in views.items():
        if view.time_s.shape != time.shape or not np.allclose(view.time_s, time):
            raise ValueError(f"{name}: the model grid differs from that of the centre")
    sizes = {name: view.sizes for name, view in views.items()}
    inline = {
        name: np.column_stack([view.inline[target].true for target in INLINE_TARGETS])
        for name, view in views.items()
    }
    if not at:
        return PlanSurface(time, Surface.from_star(sizes), Surface.from_star(inline))
    if not set(at) <= set(views):
        raise ValueError("a moved point is not a point of the star design")
    where = {name: np.asarray(at[name]) if name in at else nominal_unit(name) for name in views}
    return PlanSurface(
        time,
        Surface.from_points([(where[name], sizes[name]) for name in views]),
        Surface.from_points([(where[name], inline[name]) for name in views]),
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
    cost_by_target: dict[str, float]
    """The cost at the minimum by the observed quantity (they sum to ``cost``)."""

    def record(self) -> dict[str, Any]:
        """The calibration as it is written into records and artifacts."""
        return {
            "constants": asdict(self.constants),
            "unit": list(self.unit),
            "cost": self.cost,
            "residuals": self.residuals,
            "at_bound": list(self.at_bound),
            "best_start": self.best_start,
            "start_costs": list(self.start_costs),
            "cost_by_target": dict(self.cost_by_target),
        }


OBSERVED: Final[tuple[str, ...]] = (*SIZE_TARGETS, *INLINE_TARGETS)
"""The observed quantities of the calibration, in the order of the columns of a residual."""


def _stack(
    surfaces: Sequence[PlanSurface], observed: Sequence[Observations]
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.int64]]:
    """Scaled rows of the least-squares problem: ``c - y``, ``b`` and ``q`` over the scale.

    The last array names the observed quantity of every residual (index into :data:`OBSERVED`).
    """
    if len(surfaces) != len(observed) or not surfaces:
        raise ValueError("one surface per observed run is needed")
    constant, linear, quadratic, kind = [], [], [], []
    for surface, obs in zip(surfaces, observed, strict=True):
        for first, part, steps, values, scale in (
            (0, surface.sizes, obs.sample_steps, obs.sizes, obs.size_scale),
            (len(SIZE_TARGETS), surface.inline, obs.inline_steps, obs.inline, obs.inline_scale),
        ):
            constant.append(((part.centre[steps] - values) / scale).ravel())
            linear.append((part.linear[:, steps] / scale).reshape(len(PARAMETERS), -1))
            quadratic.append((part.quadratic[:, steps] / scale).reshape(len(PARAMETERS), -1))
            kind.append(np.tile(first + np.arange(values.shape[1]), values.shape[0]))
    return (
        np.concatenate(constant),
        np.concatenate(linear, axis=1),
        np.concatenate(quadratic, axis=1),
        np.concatenate(kind),
    )


def calibrate(
    surfaces: Sequence[PlanSurface],
    observed: Sequence[Observations],
    quantities: Sequence[str] = OBSERVED,
) -> Calibration:
    """Least squares of the surfaces against the observations of the plant runs, within the box.

    ``quantities``: the observed quantities that enter the sum of squares (names of
    :data:`OBSERVED`); all of them for arm E, the three sizes alone for arm E_g. The residuals
    of the other quantities are left out; scales, starts and box are the same.
    """
    names = tuple(quantities)
    if not names or len(set(names)) != len(names) or not set(names) <= set(OBSERVED):
        raise ValueError(f"the observed quantities are a part of {OBSERVED}, each named once")
    constant, linear, quadratic, kind = _stack(surfaces, observed)
    if set(names) != set(OBSERVED):
        used = np.isin(kind, [OBSERVED.index(name) for name in names])
        constant, linear, quadratic, kind = (
            constant[used],
            linear[:, used],
            quadratic[:, used],
            kind[used],
        )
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
    squares = residuals(x) ** 2
    return Calibration(
        constants=from_unit(x),
        unit=(float(x[0]), float(x[1]), float(x[2])),
        cost=costs[best],
        residuals=int(constant.size),
        at_bound=tuple(bool(abs(abs(v) - 1.0) <= BOUND_TOLERANCE) for v in x),  # type: ignore[arg-type]
        best_start=best,
        start_costs=costs,
        cost_by_target={
            name: 0.5 * float(squares[kind == column].sum())
            for column, name in enumerate(OBSERVED)
            if name in names
        },
    )


def calibrate_views(
    views: Sequence[PlantView],
    surfaces: Sequence[PlanSurface],
    interval_s: float,
    error: float,
    product_scale: float,
    quantities: Sequence[str] = OBSERVED,
) -> Calibration:
    """Arm E calibrated on plant runs given as views, in the sampling of one cell.

    ``quantities``: the observed quantities that enter (:func:`calibrate`).
    """
    observed = [
        observations(view, view.samples(interval_s, error), error, product_scale) for view in views
    ]
    return calibrate(surfaces, observed, quantities)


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


# ------------------------------------------------------------------------- check of the surface


def surface_difference(
    surface: PlanSurface, x: ArrayLike, direct: PlantView, interval_s: float
) -> dict[str, dict[str, float]]:
    """Surface at ``x`` minus the direct run at the same constants on the same plan, per target.

    ``direct``: the exact view of the direct run. Sizes, at the samples of ``interval_s``:
    ``anchored_2h`` is the root mean square over the anchors of the difference of the two
    changes over 2 h (the difference of the anchored predictions of the reading, whatever the
    sample at the anchor), ``free`` that of the two runs at the samples after the first. Inline
    targets: ``free``, over the model grid from the first evaluated step on.
    """
    if direct.time_s.shape != surface.time_s.shape or not np.allclose(
        direct.time_s, surface.time_s
    ):
        raise ValueError("the direct run is not on the model grid of the surface")
    samples = direct.samples(interval_s, 0.0)
    step = float(surface.time_s[1] - surface.time_s[0])
    steps = np.rint(samples.time_s / step).astype(np.int64)
    difference = surface.sizes.at(x)[steps] - samples.true
    anchors, horizon = samples.anchors(), samples.horizon_samples
    anchored = rms(difference[anchors + horizon] - difference[anchors])
    free = rms(difference[1:])
    out = {
        name: {"anchored_2h": float(anchored[column]), "free": float(free[column])}
        for column, name in enumerate(SIZE_TARGETS)
    }
    inline = surface.inline.at(x)[INLINE_FIRST_ORIGIN:]
    for column, name in enumerate(INLINE_TARGETS):
        true = direct.inline[name].true[INLINE_FIRST_ORIGIN:]
        out[name] = {"free": float(rms(inline[:, column] - true, axis=None))}
    return out


COVERAGE_SETS: Final[tuple[str, ...]] = ("lowest", "middle", "highest", "inner")
"""The sets of the check of the surface at the constants of arm E_g (settings 60 and 61)."""
_ELUTRIATION: Final = PARAMETERS.index("elutriation_share_per_s")


def coverage_sets(calibrations: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """Calibrations that stand for the range of the calibrated overspray of one plant.

    ``calibrations``: entries with ``cell``, ``seed``, ``n`` and ``fit``, the stored record of a
    calibration (``constants``, ``unit``, ``at_bound``). They are put in ascending order of the
    calibrated overspray, ties by cell, seed and n. ``lowest`` is the first, ``highest`` the
    last, ``middle`` the one in the middle (of an even number the lower of the two); ``inner``
    is the middle one among the calibrations whose elutriation share is at no bound of the box.
    Each set names its calibration, its rank in the order it was taken from and the size of
    that order.
    """
    if not calibrations:
        raise ValueError("no calibration to choose from")

    def key(entry: Mapping[str, Any]) -> tuple[float, str, int, int]:
        overspray = float(entry["fit"]["constants"]["overspray"])
        return (overspray, str(entry["cell"]), int(entry["seed"]), int(entry["n"]))

    ordered = sorted(calibrations, key=key)
    inner = [entry for entry in ordered if not entry["fit"]["at_bound"][_ELUTRIATION]]
    if not inner:
        raise ValueError("every calibration has the elutriation share at a bound")
    picks = {
        "lowest": (ordered, 0),
        "middle": (ordered, (len(ordered) - 1) // 2),
        "highest": (ordered, len(ordered) - 1),
        "inner": (inner, (len(inner) - 1) // 2),
    }
    out = {}
    for name in COVERAGE_SETS:
        pool, index = picks[name]
        entry = pool[index]
        out[name] = {
            "cell": entry["cell"],
            "seed": int(entry["seed"]),
            "n": int(entry["n"]),
            "rank": index + 1,
            "of": len(pool),
            "constants": dict(entry["fit"]["constants"]),
            "unit": [float(value) for value in entry["fit"]["unit"]],
            "at_bound": [bool(value) for value in entry["fit"]["at_bound"]],
        }
    return out
