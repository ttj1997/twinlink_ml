"""Nine inputs: the eight of Befund 121 and the size ratio of the two lines.

The size ratio ``q`` is the dry-air flow of line 2 over that of line 1, sampled uniformly in its
logarithm (the ninth column of a design holds ``log2 q``). The total dry-air flow stays that of
the workbook; the model is homogeneous in the flows. Each circuit carries the flow per kg of dry
air of its own line that the workbook has, times an optional factor, so the circuits grow with
their lines and the workbook point lies in the design at the size ratio of the workbook.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
from scipy.stats import qmc

from twinlink_ml.case_ranking.space import INPUT_NAMES as RANKING_INPUT_NAMES
from twinlink_ml.case_ranking.space import Box, Interval
from twinlink_ml.case_ranking.workbook import WORKBOOK, WorkbookConstants

__all__ = [
    "INPUT_NAMES",
    "WORKBOOK_SIZE_RATIO",
    "constants_for",
    "size_ratio",
    "sobol_points",
]

INPUT_NAMES: tuple[str, ...] = (*RANKING_INPUT_NAMES, "log2_size_ratio")
"""Order of the columns of every design (9 dimensions)."""
WORKBOOK_SIZE_RATIO = WORKBOOK.air_kg_per_h[1] / WORKBOOK.air_kg_per_h[0]
"""Size ratio of the workbook (docs/11 section 13.1)."""


def sobol_points(box: Box, ratio: Interval, count: int, seed: int) -> np.ndarray:
    """First ``count`` points of a scrambled Sobol stream, shape ``(count, 9)``.

    Columns 0 to 7 lie in ``box``, column 8 is ``log2`` of the size ratio in ``ratio``.
    """
    sampler = qmc.Sobol(len(INPUT_NAMES), scramble=True, seed=seed)
    low = np.append(box.low, math.log2(ratio.low))
    high = np.append(box.high, math.log2(ratio.high))
    return np.asarray(qmc.scale(sampler.random(count), low, high))


def size_ratio(points: np.ndarray) -> np.ndarray:
    """Size ratio ``q`` of the points of a design."""
    return np.exp2(np.asarray(points, dtype=np.float64)[..., len(RANKING_INPUT_NAMES)])


def constants_for(
    ratio: float,
    circuit_factor: float = 1.0,
    total_air_kg_per_h: float | None = None,
    base: WorkbookConstants = WORKBOOK,
) -> WorkbookConstants:
    """The constants of the workbook with the dry-air and circuit flows of a size ratio."""
    if ratio <= 0.0 or circuit_factor <= 0.0:
        raise ValueError("size ratio and circuit factor must be positive")
    total = sum(base.air_kg_per_h) if total_air_kg_per_h is None else total_air_kg_per_h
    air = (total / (1.0 + ratio), total * ratio / (1.0 + ratio))
    circuits = (
        air[0] * base.htm_flow_kg_per_h[0] / base.air_kg_per_h[0] * circuit_factor,
        air[1] * base.htm_flow_kg_per_h[1] / base.air_kg_per_h[1] * circuit_factor,
    )
    return replace(base, air_kg_per_h=air, htm_flow_kg_per_h=circuits)
