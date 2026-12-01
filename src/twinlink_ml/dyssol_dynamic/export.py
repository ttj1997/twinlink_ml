"""Text export of ``DyssolC`` (``EXPORT_FILE``): parsing, fixed time grid, grid error.

One line of the export holds one quantity: the key, the quoted names (stream, or unit and holdup,
or state variable) and then, per saved time point, the time followed by the values of that point.
Dyssol saves on the time points of its solvers, so the grid is neither uniform nor shared between
runs; a sequence model needs a fixed grid (:func:`resample`), and :func:`grid_error` says what the
fixed grid loses.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

_TOKEN = re.compile(r'"[^"]*"|\S+')
_SCALAR_SUFFIXES = ("_MASS", "_TEMPERATURE", "_PRESSURE")


@dataclass(frozen=True)
class Series:
    """One exported quantity: ``values[i]`` belongs to ``time[i]`` [s]."""

    key: str
    names: tuple[str, ...]
    time: NDArray[np.float64]
    values: NDArray[np.float64]

    @property
    def label(self) -> str:
        return f"{self.key}:{'/'.join(self.names)}"


def _width(key: str, phases: int, compounds: int, classes: int) -> int:
    if key == "UNIT_STATE_VAR" or key.endswith(_SCALAR_SUFFIXES):
        return 1
    if key.endswith("_OVERALLS"):
        return 3
    if key.endswith("_PHASES"):
        return phases
    if key.endswith("_COMPOUNDS"):
        return compounds
    if key.endswith("_PSD"):
        return classes
    raise ValueError(f"export key {key!r} is not known to the parser")


def parse_export(text: str, *, phases: int, compounds: int, classes: int) -> dict[str, Series]:
    """All quantities of an export, by label ``KEY:name[/name]``.

    ``phases``, ``compounds`` and ``classes`` are the numbers of phases, compounds and size classes
    of the flowsheet; they fix how many values a time point of the respective key has.
    """
    out: dict[str, Series] = {}
    for line in text.splitlines():
        tokens = _TOKEN.findall(line)
        if not tokens:
            continue
        key = tokens[0]
        names = tuple(t.strip('"') for t in tokens[1:] if t.startswith('"'))
        numbers = np.array([float(t) for t in tokens[1 + len(names) :]], dtype=np.float64)
        width = _width(key, phases, compounds, classes)
        if numbers.size == 0 or numbers.size % (width + 1) != 0:
            raise ValueError(
                f"{key} {names}: {numbers.size} numbers do not fit {width} values per time point"
            )
        table = numbers.reshape(-1, width + 1)
        series = Series(key, names, table[:, 0].copy(), table[:, 1:].copy())
        if series.label in out:
            raise ValueError(f"{series.label} is exported twice")
        out[series.label] = series
    return out


def uniform_grid(end_s: float, step_s: float) -> NDArray[np.float64]:
    """Time points ``0, step, ...`` up to and including ``end_s`` (which must be a multiple)."""
    count = round(end_s / step_s)
    if abs(count * step_s - end_s) > 1e-9 * max(1.0, end_s):
        raise ValueError(f"end time {end_s} is not a multiple of the step {step_s}")
    return np.arange(count + 1, dtype=np.float64) * step_s


def resample(
    time: NDArray[np.float64], values: NDArray[np.float64], grid: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Linear interpolation of every column of ``values`` (n, k) onto ``grid``."""
    if np.any(np.diff(time) < 0.0):
        raise ValueError("time points of the export are not sorted")
    columns = values.reshape(time.size, -1)
    return np.column_stack([np.interp(grid, time, columns[:, j]) for j in range(columns.shape[1])])


def integrate(time: NDArray[np.float64], values: NDArray[np.float64]) -> float:
    """Trapezoidal integral of a scalar series over its time points."""
    return float(np.trapezoid(values, time))


@dataclass(frozen=True)
class GridError:
    """What a fixed grid loses of a scalar series saved on Dyssol's own time points."""

    step_s: float
    max_abs: float
    rms: float
    value_range: float

    @property
    def max_relative_to_range(self) -> float:
        return self.max_abs / self.value_range if self.value_range > 0.0 else 0.0


def grid_error(
    time: NDArray[np.float64],
    values: NDArray[np.float64],
    step_s: float,
    keep: NDArray[np.bool_] | None = None,
) -> GridError:
    """Error of the fixed grid with step ``step_s`` against the saved trajectory.

    The series is sampled on the fixed grid (linear interpolation), the samples are interpolated
    back to Dyssol's time points, and the difference to the saved values is reported: its largest
    absolute value and its time-weighted root mean square. ``keep`` restricts the report (error
    and range) to a part of the time points, e.g. to those away from the steps of the inputs.
    """
    grid = uniform_grid(float(time[-1]), step_s)
    difference = np.interp(time, grid, np.interp(grid, time, values)) - values
    weights = np.gradient(time)
    if keep is not None:
        difference, weights, values = difference[keep], weights[keep], values[keep]
    total = float(weights.sum())
    return GridError(
        step_s=step_s,
        max_abs=float(np.max(np.abs(difference))),
        rms=float(np.sqrt((weights * difference**2).sum() / total)) if total > 0.0 else 0.0,
        value_range=float(np.max(values) - np.min(values)),
    )
