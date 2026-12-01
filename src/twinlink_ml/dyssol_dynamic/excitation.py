"""Excitation plan: independent piecewise-constant levels per input channel.

Every channel draws its own hold times (whole seconds between ``hold_min_s`` and ``hold_max_s``)
and its own levels (uniform between the bounds of the channel) from a generator seeded with the
plan's seed and the channel's position. Dyssol interpolates linearly between the time points it
is given, so a step is written as two time points ``edge_s`` apart: the level is held until
``edge_s`` before the next step time and reaches the next level at the step time. A larger
``edge_s`` turns the steps into ramps.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class Channel:
    """One excited input with the bounds of its levels (SI units)."""

    name: str
    low: float
    high: float


@dataclass(frozen=True)
class ExcitationPlan:
    """Piecewise-constant excitation of several channels over ``duration_s``."""

    seed: int
    duration_s: float
    hold_min_s: int
    hold_max_s: int
    channels: tuple[Channel, ...]
    edge_s: float = 1e-3

    def __post_init__(self) -> None:
        if not 0 < self.hold_min_s <= self.hold_max_s:
            raise ValueError("hold times must satisfy 0 < hold_min_s <= hold_max_s")
        if not 0.0 < self.edge_s < self.hold_min_s:
            raise ValueError("edge_s must lie between 0 and the shortest hold")
        if len({c.name for c in self.channels}) != len(self.channels):
            raise ValueError("channel names must be unique")

    def _index(self, name: str) -> int:
        for index, channel in enumerate(self.channels):
            if channel.name == name:
                return index
        raise KeyError(name)

    def schedule(self, name: str) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Start times [s] and levels of the holds of one channel (first start is 0)."""
        index = self._index(name)
        channel = self.channels[index]
        rng = np.random.default_rng([self.seed, index])
        starts = [0.0]
        while True:
            nxt = starts[-1] + float(rng.integers(self.hold_min_s, self.hold_max_s + 1))
            if nxt >= self.duration_s:
                break
            starts.append(nxt)
        levels = rng.uniform(channel.low, channel.high, len(starts))
        return np.array(starts), levels

    def points(self, name: str) -> list[tuple[float, float]]:
        """Time points for Dyssol: every hold as (start, level) and (end - edge, level)."""
        starts, levels = self.schedule(name)
        ends = np.append(starts[1:], self.duration_s + self.edge_s)
        out: list[tuple[float, float]] = []
        for start, end, level in zip(starts, ends, levels, strict=True):
            out.append((float(start), float(level)))
            out.append((float(end - self.edge_s), float(level)))
        return out

    def applied(self, name: str, times: NDArray[np.float64]) -> NDArray[np.float64]:
        """Value of the channel at the given times as Dyssol interpolates :meth:`points`."""
        at, levels = zip(*self.points(name), strict=True)
        return np.interp(times, at, levels)

    def on_grid(self, name: str, grid: NDArray[np.float64]) -> NDArray[np.float64]:
        """Level of the channel at every grid time (the hold that contains the time)."""
        starts, levels = self.schedule(name)
        return levels[np.searchsorted(starts, grid, side="right") - 1]

    def step_times(self) -> NDArray[np.float64]:
        """Sorted times of all steps of all channels (without 0)."""
        times = [self.schedule(c.name)[0][1:] for c in self.channels]
        return np.unique(np.concatenate(times)) if times else np.array([])
