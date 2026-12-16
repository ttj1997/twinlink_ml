"""Plant path and yardsticks of the transfer study on the stock spray granulator.

Design: ``docs/NN_dyssol_sprgran_transfer.md``, sections 3.2 (c), (d), 8, 9 and 10. Everything
here works on arrays that are already on a time grid; nothing starts Dyssol.

* **Sensor model** (deviation (c)): a first-order lag, then Gaussian noise, on the exhaust
  temperature and the exhaust humidity, applied on the 1 s grid before the model grid is taken
  (order and arithmetic of the sensor path of ``simulation/plant_variants.py``).
* **Sparse size samples** (deviation (d)): the size quantiles of the bed at a fixed interval,
  each with a relative Gaussian sampling error. The standard normal draws belong to the 15 min
  grid of a run, so the two error levels and the three intervals of the study see the same
  draws (a sample at 30 min has the draw it has at 15 min, scaled with the error level).
* **Floor, persistence, threshold** (section 9.2): the error of the oracle anchor (the last
  sample or last measured value plus the true change over the horizon), the error of the last
  sample or value held, and the threshold that closes the gap between them to a tenth, in
  squares.
* **Gate** (section 10, point 1): whether the ARX of arm A or arm D reaches the threshold at
  ``n <= 2`` in every cell, and the reading of each cell if it does.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

SAMPLE_BASE_S = 900.0
"""The shortest sampling interval; the draws of the sampling error live on this grid."""
SAMPLE_INTERVALS_S = (900.0, 1800.0, 3600.0)
SIZE_HORIZON_S = 7200.0
"""Horizon of the size prediction that is read (2 h from the last sample)."""
INLINE_HORIZON_STEPS = 36
"""Rollout of the inline targets on the model grid (900 s, the horizon of Befund 94)."""
INLINE_FIRST_ORIGIN = 36
"""First origin of an inline rollout on the model grid: the first 900 s are not evaluated."""
GAP_SHARE = 0.1
"""Share of the gap between persistence and floor that an arm may leave open."""
GATE_N = 2
GATE_ARMS = ("arx", "arx2", "D")
"""The ARX of arm A, the ARX of arm A2 (with the measured channels) and arm D."""
SIMPLE_ARMS = ("arx", "arx2")
"""Arms of the gate whose meeting gives the simple reading."""
ARX2_HISTORY_STEPS = 32
"""Model-grid steps before an anchor over which arm A2 averages a measured signal (the history
of a window of the networks)."""
READING_SIMPLE = (
    "calibration is cheap, a simple model suffices; E is not needed, because no ML arm has to "
    "be defended"
)
READING_FINE_TUNED = (
    "at n <= 2 a fine-tuned model suffices; whether a physical calibration would be as good is "
    "not tested"
)
E_NOT_RUN = "E not run"


@dataclass(frozen=True)
class SensorModel:
    """First-order lag [s] and standard deviation of the Gaussian noise of one sensor."""

    lag_s: float
    noise_sd: float

    def __post_init__(self) -> None:
        if self.lag_s < 0.0 or self.noise_sd < 0.0:
            raise ValueError("lag and noise must not be negative")


EXHAUST_SENSORS: dict[str, SensorModel] = {
    "exhaust_temperature_kelvin": SensorModel(lag_s=30.0, noise_sd=0.2),
    "exhaust_humidity_kg_per_kg": SensorModel(lag_s=60.0, noise_sd=2.0e-4),
}
"""Deviation (c) (PLACEHOLDERS). The product flow is taken as weighed, without a sensor model."""


def first_order_lag(values: ArrayLike, step_s: float, lag_s: float) -> NDArray[np.float64]:
    """``y[k] = a y[k-1] + (1 - a) x[k]`` with ``a = exp(-step / lag)`` and ``y[0] = x[0]``."""
    x = np.asarray(values, dtype=np.float64)
    if lag_s <= 0.0:
        return x.copy()
    alpha = math.exp(-step_s / lag_s)
    out = np.empty_like(x)
    out[0] = x[0]
    for k in range(1, x.size):
        out[k] = alpha * out[k - 1] + (1.0 - alpha) * x[k]
    return out


@dataclass(frozen=True)
class Measured:
    """A true series and what the sensor makes of it."""

    true: NDArray[np.float64]
    measured: NDArray[np.float64]
    """Lag, then noise: what a model sees."""
    noise_only: NDArray[np.float64]
    """The true value with the same realised noise and no lag (for the second floor)."""


def measure(
    true_1s: ArrayLike, sensor: SensorModel, rng: np.random.Generator, every: int = 25
) -> Measured:
    """Sensor model on the 1 s grid, then every ``every``-th point (the model grid)."""
    true = np.asarray(true_1s, dtype=np.float64)
    noise = sensor.noise_sd * rng.standard_normal(true.size)
    lagged = first_order_lag(true, 1.0, sensor.lag_s)
    return Measured(true[::every], (lagged + noise)[::every], (true + noise)[::every])


# -------------------------------------------------------------------------------- size samples


@dataclass(frozen=True)
class SizeSamples:
    """Size quantiles of the bed at the sample times of one run and one sampling interval."""

    interval_s: float
    time_s: NDArray[np.float64]
    true: NDArray[np.float64]
    """Shape (samples, quantiles)."""
    sampled: NDArray[np.float64]
    """``true * (1 + error * z)``: what the laboratory would report."""

    @property
    def horizon_samples(self) -> int:
        """Number of samples that make the horizon of 2 h."""
        return round(SIZE_HORIZON_S / self.interval_s)

    def anchors(self) -> NDArray[np.int64]:
        """Indices of the samples a prediction starts from: all that have a sample 2 h later.

        The sample at the start of the run is no anchor: a model has no history of the inputs
        there, and all arms and the yardsticks are compared on the same anchors.
        """
        return np.arange(1, max(self.time_s.size - self.horizon_samples, 1), dtype=np.int64)


def sampling_draws(
    rng: np.random.Generator, duration_s: float, quantiles: int = 3
) -> NDArray[np.float64]:
    """Standard normal draws of the sampling error on the 15 min grid of a run."""
    return rng.standard_normal((int(duration_s // SAMPLE_BASE_S) + 1, quantiles))


def size_samples(
    time_s: ArrayLike,
    sizes: ArrayLike,
    interval_s: float,
    error: float,
    draws: NDArray[np.float64],
) -> SizeSamples:
    """Samples of the size quantiles at a fixed interval, the first at the start of the run.

    ``time_s`` and ``sizes`` (time points x quantiles): the true quantiles on any grid that
    holds the sample times. ``draws``: :func:`sampling_draws` of the run.
    """
    if interval_s not in SAMPLE_INTERVALS_S:
        raise ValueError(f"interval_s must be one of {SAMPLE_INTERVALS_S}")
    time = np.asarray(time_s, dtype=np.float64)
    values = np.asarray(sizes, dtype=np.float64)
    stride = round(interval_s / SAMPLE_BASE_S)
    base = np.arange(draws.shape[0]) * SAMPLE_BASE_S
    at = base[::stride]
    at = at[at <= time[-1] + 1e-9]
    index = np.searchsorted(time, at)
    if not np.allclose(time[index], at, rtol=0.0, atol=1e-6):
        raise ValueError("the grid does not hold the sample times")
    true = values[index]
    z = draws[::stride][: at.size]
    return SizeSamples(interval_s, at, true, true * (1.0 + error * z))


def held_samples(
    samples: SizeSamples, grid_s: ArrayLike
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """The last sample held on a grid, and its age [s] (the two things a model sees of it)."""
    grid = np.asarray(grid_s, dtype=np.float64)
    last = np.searchsorted(samples.time_s, grid + 1e-9, side="right") - 1
    if last.min() < 0:
        raise ValueError("the grid starts before the first sample")
    return samples.sampled[last], grid - samples.time_s[last]


# ------------------------------------------------------------- floor, persistence, threshold


def rms(values: ArrayLike, axis: int | None = 0) -> NDArray[np.float64]:
    """Root mean square along an axis (default: over the rows)."""
    return np.sqrt(np.mean(np.square(np.asarray(values, dtype=np.float64)), axis=axis))


def size_error(samples: SizeSamples, predicted: ArrayLike) -> NDArray[np.float64]:
    """Error of a run: rms over the anchors of prediction for 2 h ahead minus the true size then.

    ``predicted``: shape (anchors, quantiles), the prediction made at each anchor.
    """
    anchors = samples.anchors()
    target = samples.true[anchors + samples.horizon_samples]
    prediction = np.asarray(predicted, dtype=np.float64)
    if prediction.shape != target.shape:
        raise ValueError(f"prediction {prediction.shape} does not match the anchors {target.shape}")
    return rms(prediction - target)


def size_yardsticks(samples: SizeSamples) -> dict[str, NDArray[np.float64]]:
    """Floor and persistence of the size quantiles of one run (section 9.2).

    Floor: the sample plus the true change over 2 h. Persistence: the sample held.
    """
    anchors = samples.anchors()
    later = anchors + samples.horizon_samples
    change = samples.true[later] - samples.true[anchors]
    return {
        "floor": size_error(samples, samples.sampled[anchors] + change),
        "persistence": size_error(samples, samples.sampled[anchors]),
        "change_rms": rms(change),
    }


def inline_origins(steps: int) -> NDArray[np.int64]:
    """Origins of the inline rollouts on a model grid of ``steps`` points."""
    return np.arange(INLINE_FIRST_ORIGIN, steps - INLINE_HORIZON_STEPS, dtype=np.int64)


def inline_error(true: ArrayLike, predicted: ArrayLike) -> float:
    """Error of a run: rms over origins and the rollout steps 1 to 36 against the true value.

    An absolute error in the unit of the target, never taken relative to the value of the
    target (decision of the project lead of 2026-12-04 for the solids flow of the product, which
    can be zero: its errors are read in g/s).

    ``predicted``: shape (origins, 36), the rollout from each origin of :func:`inline_origins`.
    """
    truth = np.asarray(true, dtype=np.float64)
    origins = inline_origins(truth.size)
    steps = np.arange(1, INLINE_HORIZON_STEPS + 1)
    target = truth[origins[:, None] + steps[None, :]]
    prediction = np.asarray(predicted, dtype=np.float64)
    if prediction.shape != target.shape:
        raise ValueError(f"prediction {prediction.shape} does not match {target.shape}")
    return float(rms(prediction - target, axis=None))


def inline_yardsticks(series: Measured) -> dict[str, float]:
    """Floor, floor with the noise alone, and persistence of an inline target of one run.

    Floor: the measured value at the origin plus the true change, so its error is the
    measurement error of the origin (lag and noise). The lag can be learned, so the floor with
    the noise alone is given next to it and is the lower of the two. Persistence: the measured
    value held over the rollout.
    """
    origins = inline_origins(series.true.size)
    steps = np.arange(1, INLINE_HORIZON_STEPS + 1)
    change = series.true[origins[:, None] + steps[None, :]] - series.true[origins, None]
    hold = np.ones((1, INLINE_HORIZON_STEPS))
    return {
        "floor": inline_error(series.true, series.measured[origins, None] + change),
        "floor_noise_only": inline_error(series.true, series.noise_only[origins, None] + change),
        "persistence": inline_error(series.true, series.measured[origins, None] * hold),
        "change_rms": float(rms(change, axis=None)),
    }


def closed_gap_threshold(floor: float, persistence: float, share: float = GAP_SHARE) -> float:
    """``sqrt(floor^2 + share^2 (persistence^2 - floor^2))``: the gap closed in squares.

    The error of the starting point and the error an arm makes in the change over the horizon
    are independent, so their squares add; the rule admits an error in the change of ``share``
    of the change that persistence misses, whatever the size of the floor.
    """
    gap = max(persistence**2 - floor**2, 0.0)
    return math.sqrt(floor**2 + share**2 * gap)


def is_read(floor: float, persistence: float) -> bool:
    """A target is read in a cell only if the change over the horizon exceeds the floor."""
    return persistence**2 - floor**2 >= floor**2


def cell_yardsticks(per_seed_run: ArrayLike) -> float:
    """One number of a cell from values per seed and run: median over the runs, then the seeds."""
    values = np.asarray(per_seed_run, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError("values per seed (rows) and run (columns) are needed")
    return float(np.median(np.median(values, axis=1)))


# ------------------------------------------------------------------- a plant run as a seed sees it

SIZE_TARGETS = ("bed_d10_m", "bed_d50_m", "bed_d90_m")
INLINE_TARGETS = (
    "exhaust_temperature_kelvin",
    "exhaust_humidity_kg_per_kg",
    "product_solids_kg_per_s",
)
SAMPLING_ERRORS = (0.01, 0.02)
STUDY_SEEDS = (1, 2, 3, 4, 5)
NOISE_STREAMS = {
    "sampling": 201,
    "exhaust_temperature_kelvin": 202,
    "exhaust_humidity_kg_per_kg": 203,
}
"""Sub-streams of (seed of the study, seed of the run) for the draws of the plant path."""


def noise_rng(seed: int, run_seed: int, stream: str) -> np.random.Generator:
    """Generator of one kind of noise of one run under one seed of the study."""
    return np.random.default_rng([seed, run_seed, NOISE_STREAMS[stream]])


@dataclass(frozen=True)
class PlantView:
    """One plant run as one seed of the study sees it: the model grid, sensors, sampling draws."""

    time_s: NDArray[np.float64]
    sizes: NDArray[np.float64]
    """True size quantiles on the model grid, columns as :data:`SIZE_TARGETS`."""
    inline: Mapping[str, Measured]
    draws: NDArray[np.float64]

    def samples(self, interval_s: float, error: float) -> SizeSamples:
        return size_samples(self.time_s, self.sizes, interval_s, error, self.draws)


def plant_view(
    grid_1s: Mapping[str, NDArray[np.float64]], seed: int, run_seed: int, every: int = 25
) -> PlantView:
    """The plant path on the 1 s grid of a run (``time_s`` and the signals of the driver).

    The exhaust sensors lag and add noise; the product flow is taken as weighed. The sampling
    draws and the sensor noise depend on the seed of the study and on the seed of the run.
    """
    time = np.asarray(grid_1s["time_s"], dtype=np.float64)
    inline: dict[str, Measured] = {}
    for name in INLINE_TARGETS:
        true = np.asarray(grid_1s[name], dtype=np.float64)
        if name in EXHAUST_SENSORS:
            inline[name] = measure(
                true, EXHAUST_SENSORS[name], noise_rng(seed, run_seed, name), every
            )
        else:
            inline[name] = Measured(true[::every], true[::every].copy(), true[::every].copy())
    return PlantView(
        time_s=time[::every],
        sizes=np.column_stack(
            [np.asarray(grid_1s[n], dtype=np.float64)[::every] for n in SIZE_TARGETS]
        ),
        inline=inline,
        draws=sampling_draws(noise_rng(seed, run_seed, "sampling"), float(time[-1])),
    )


def exact_view(grid_1s: Mapping[str, NDArray[np.float64]], every: int = 25) -> PlantView:
    """A run of the simulation on the same path: no sensor model, no sampling error.

    The draws are zero, so :meth:`PlantView.samples` returns the true sizes at any error level.
    """
    time = np.asarray(grid_1s["time_s"], dtype=np.float64)
    inline = {}
    for name in INLINE_TARGETS:
        true = np.asarray(grid_1s[name], dtype=np.float64)[::every]
        inline[name] = Measured(true, true.copy(), true.copy())
    draws = np.zeros((int(float(time[-1]) // SAMPLE_BASE_S) + 1, len(SIZE_TARGETS)))
    return PlantView(
        time_s=time[::every],
        sizes=np.column_stack(
            [np.asarray(grid_1s[n], dtype=np.float64)[::every] for n in SIZE_TARGETS]
        ),
        inline=inline,
        draws=draws,
    )


def run_yardsticks(view: PlantView, interval_s: float, error: float) -> dict[str, dict[str, float]]:
    """Floor, persistence and change of every target of one run in one cell."""
    sizes = size_yardsticks(view.samples(interval_s, error))
    out = {
        name: {key: float(values[column]) for key, values in sizes.items()}
        for column, name in enumerate(SIZE_TARGETS)
    }
    for name in INLINE_TARGETS:
        out[name] = inline_yardsticks(view.inline[name])
    return out


def cell_thresholds(
    per_seed_run: Sequence[Sequence[Mapping[str, Mapping[str, float]]]],
    dropped: Mapping[str, Collection[int]] | None = None,
) -> dict[str, dict[str, float | bool]]:
    """Floor, persistence and threshold of every target of a cell (section 9.2).

    ``per_seed_run[seed][run]``: :func:`run_yardsticks`. Floor and persistence of the cell are
    the medians over the seeds of the medians over the runs. ``dropped``: target -> positions of
    the runs in which this target is not evaluated.
    """
    dropped = dropped or {}
    out: dict[str, dict[str, float | bool]] = {}
    for name in (*SIZE_TARGETS, *INLINE_TARGETS):
        skip = set(dropped.get(name, ()))
        entry: dict[str, float | bool] = {
            key: cell_yardsticks(
                [
                    [run[name][key] for position, run in enumerate(runs) if position not in skip]
                    for runs in per_seed_run
                ]
            )
            for key in per_seed_run[0][0][name]
        }
        floor, persistence = float(entry["floor"]), float(entry["persistence"])
        entry["threshold"] = closed_gap_threshold(floor, persistence)
        entry["read"] = is_read(floor, persistence)
        out[name] = entry
    return out


# --------------------------------------------------------- arm A: ARX with the cumulated spray mass


def planned_spray_mass(
    time_s: ArrayLike,
    planned_rate: ArrayLike,
    start_s: ArrayLike,
    horizon_s: float = SIZE_HORIZON_S,
) -> NDArray[np.float64]:
    """Suspension mass [kg] planned over the horizon from each start time (trapezoid rule)."""
    time = np.asarray(time_s, dtype=np.float64)
    rate = np.asarray(planned_rate, dtype=np.float64)
    cumulated = np.concatenate([[0.0], np.cumsum(0.5 * (rate[1:] + rate[:-1]) * np.diff(time))])
    start = np.asarray(start_s, dtype=np.float64)
    return np.interp(start + horizon_s, time, cumulated) - np.interp(start, time, cumulated)


@dataclass(frozen=True)
class SizeArx:
    """Change of a size quantile over 2 h as ``intercept + slope * planned spray mass``."""

    intercept: NDArray[np.float64]
    slope: NDArray[np.float64]

    @classmethod
    def fit(cls, change: ArrayLike, spray_mass: ArrayLike) -> SizeArx:
        """Least squares per quantile on the changes between samples 2 h apart of plant runs.

        ``change``: (anchors, quantiles), sample 2 h later minus sample (both as sampled).
        Without a spread of the spray mass the slope is 0 and the intercept the mean change.
        """
        y = np.asarray(change, dtype=np.float64)
        mass = np.asarray(spray_mass, dtype=np.float64)
        if y.ndim != 2 or y.shape[0] != mass.size or mass.size == 0:
            raise ValueError("one spray mass per anchor is needed")
        spread = float(np.ptp(mass))
        if mass.size < 2 or spread <= 1e-12 * max(float(np.abs(mass).max()), 1.0):
            return cls(y.mean(axis=0), np.zeros(y.shape[1]))
        design = np.column_stack([np.ones(mass.size), mass])
        coefficients, *_ = np.linalg.lstsq(design, y, rcond=None)
        return cls(coefficients[0], coefficients[1])

    def predict(self, sampled: ArrayLike, spray_mass: ArrayLike) -> NDArray[np.float64]:
        """The sample plus the predicted change over the horizon, shape (anchors, quantiles)."""
        mass = np.asarray(spray_mass, dtype=np.float64)
        return np.asarray(sampled, dtype=np.float64) + self.intercept + mass[:, None] * self.slope


def arx_training_set(
    samples: SizeSamples, time_s: ArrayLike, planned_rate: ArrayLike
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Changes between samples 2 h apart and the spray mass planned in between, of one run."""
    anchors = samples.anchors()
    change = samples.sampled[anchors + samples.horizon_samples] - samples.sampled[anchors]
    return change, planned_spray_mass(time_s, planned_rate, samples.time_s[anchors])


# ------------------------------------------ arm A2: the same ARX with the measured inline signals


def history_means(
    time_s: ArrayLike, measured: ArrayLike, at_s: ArrayLike, steps: int = ARX2_HISTORY_STEPS
) -> NDArray[np.float64]:
    """Mean of every measured signal over the ``steps`` grid steps that end at each time.

    ``measured``: (grid steps, signals); the step at the time itself is the last of the mean, as
    the history of a window ends at its origin. Nothing after the time enters.
    """
    time = np.asarray(time_s, dtype=np.float64)
    values = np.asarray(measured, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] != time.size:
        raise ValueError("one row of measured signals per grid step is needed")
    last = np.searchsorted(time, np.asarray(at_s, dtype=np.float64))
    if np.any(last >= time.size) or not np.allclose(time[last], at_s):
        raise ValueError("a time does not lie on the grid")
    if np.any(last + 1 < steps):
        raise ValueError(f"fewer than {steps} grid steps before a time")
    return np.stack([values[index + 1 - steps : index + 1].mean(axis=0) for index in last])


def arx2_regressors(
    samples: SizeSamples, time_s: ArrayLike, planned_rate: ArrayLike, measured: ArrayLike
) -> NDArray[np.float64]:
    """Regressors of arm A2 at the anchors of a run: planned spray mass, then the history means."""
    at = samples.time_s[samples.anchors()]
    return np.column_stack(
        [planned_spray_mass(time_s, planned_rate, at), history_means(time_s, measured, at)]
    )


@dataclass(frozen=True)
class SizeArx2:
    """Change of a size quantile over 2 h, linear in the regressors of :func:`arx2_regressors`.

    The regressors are standardised on the training anchors (a constant one drops out); least
    squares per quantile, the minimum-norm solution where the anchors do not determine the
    coefficients (``rank`` below ``coefficients + 1``).
    """

    intercept: NDArray[np.float64]
    coefficients: NDArray[np.float64]
    """(regressors, quantiles), for the standardised regressors."""
    mean: NDArray[np.float64]
    scale: NDArray[np.float64]
    rank: int
    anchors: int

    @classmethod
    def fit(cls, change: ArrayLike, regressors: ArrayLike) -> SizeArx2:
        y = np.asarray(change, dtype=np.float64)
        x = np.asarray(regressors, dtype=np.float64)
        if y.ndim != 2 or x.ndim != 2 or y.shape[0] != x.shape[0] or x.shape[0] == 0:
            raise ValueError("one row of regressors per anchor is needed")
        mean, spread = x.mean(axis=0), x.std(axis=0)
        constant = spread <= 1e-12 * np.maximum(np.abs(mean), 1.0)
        scale = np.where(constant, 1.0, spread)
        design = np.column_stack([np.ones(x.shape[0]), np.where(constant, 0.0, (x - mean) / scale)])
        solution, _, rank, _ = np.linalg.lstsq(design, y, rcond=None)
        return cls(solution[0], solution[1:], mean, scale, int(rank), int(x.shape[0]))

    @property
    def determined(self) -> bool:
        """Whether the anchors determine every coefficient."""
        return self.rank == self.coefficients.shape[0] + 1

    def predict(self, sampled: ArrayLike, regressors: ArrayLike) -> NDArray[np.float64]:
        """The sample plus the predicted change over the horizon, shape (anchors, quantiles)."""
        z = (np.asarray(regressors, dtype=np.float64) - self.mean) / self.scale
        return np.asarray(sampled, dtype=np.float64) + self.intercept + z @ self.coefficients


# ------------------------------------------------------------------------------------------ gate


def gate(n_star_upper: Mapping[str, Mapping[str, int | None]]) -> dict[str, object]:
    """Section 10, point 1: the gate after the arms A to D.

    ``n_star_upper``: cell -> arm (``"arx"``, ``"arx2"``, ``"D"``) -> n* (for a range its upper
    end; ``None`` if the arm has none). The gate closes if in every cell at least one of the arms
    has an n* of at most 2; then arms E and F do not run, and every cell gets its reading: the
    simple one where an ARX (arm A or A2) meets it, the fine-tuned one, marked "E not run", where
    only D does.
    """
    cells: dict[str, dict[str, object]] = {}
    for cell, arms in n_star_upper.items():
        missing = set(GATE_ARMS) - set(arms)
        if missing:
            raise ValueError(f"cell {cell}: n* of {sorted(missing)} is missing")
        met = [arm for arm in GATE_ARMS if arms[arm] is not None and arms[arm] <= GATE_N]
        cells[cell] = {"met_by": met}
    closed = bool(cells) and all(entry["met_by"] for entry in cells.values())
    for entry in cells.values():
        if not closed:
            entry["reading"] = None
            entry["mark"] = None
        elif set(SIMPLE_ARMS) & set(entry["met_by"]):  # type: ignore[call-overload]
            entry["reading"] = READING_SIMPLE
            entry["mark"] = None
        else:
            entry["reading"] = READING_FINE_TUNED
            entry["mark"] = E_NOT_RUN
    return {"closed": closed, "arms_e_and_f_run": not closed, "cells": cells}
