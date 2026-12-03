"""Pre-registered reading of the transfer study: n* per cell, gate, growth.

Design: ``docs/NN_dyssol_sprgran_transfer.md``, sections 9.3 and 10. Everything here works on
medians over the seeds; nothing is fitted. A cell is named ``<plant>/<minutes>min/<percent>%``
(e.g. ``P-large/30min/2%``).

Point 1, the gate, is :func:`twinlink_ml.dyssol_dynamic.transfer_plant.gate`; this module gives it
the n* of arm D (two networks: the smaller n*, the table says which network) and reads point 2:

* ``G0``  n* <= 2 in all cells (n* of a cell: the smallest over the arms that used plant runs);
* ``G1``  an n* exists in all cells, and it is larger at P-large than at P-small, at 60 min than
          at 15 min, or at 2 % than at 1 % in at least one comparison of two cells that differ in
          that factor alone;
* ``G2``  in at least one cell no arm reaches the threshold up to n = 8;
* ``flat`` an n* exists in all cells, above 2 in at least one, and no comparison shows growth
          (not named in the design; added so that every outcome has a name);
* ``undecided`` the lower and the upper ends of the n* (reproduction noise) give different codes.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Final

from twinlink_ml.dyssol_dynamic.transfer_plant import GATE_N

__all__ = [
    "FACTORS",
    "cell_factors",
    "cell_n_star",
    "comparisons",
    "growth",
    "growth_code",
    "smallest",
]

Range = tuple[int | None, int | None]

FACTORS: Final[dict[str, tuple[str, str]]] = {
    "plant": ("P-small", "P-large"),
    "interval": ("15min", "60min"),
    "error": ("1%", "2%"),
}
"""Factor -> its weak and its strong level in the comparisons of ``G1``."""


def cell_factors(cell: str) -> dict[str, str]:
    """``P-large/30min/2%`` -> plant, interval and error of the cell."""
    parts = cell.split("/")
    if len(parts) != 3:
        raise ValueError(f"not a cell: {cell!r}")
    return dict(zip(("plant", "interval", "error"), parts, strict=True))


def smallest(values: Sequence[int | None]) -> int | None:
    """The smallest n* of several arms; ``None`` if no arm has one."""
    known = [value for value in values if value is not None]
    return min(known) if known else None


def cell_n_star(by_arm: Mapping[str, Range]) -> Range:
    """n* of a cell as (lower, upper): per end the smallest over the arms."""
    return (
        smallest([lower for lower, _ in by_arm.values()]),
        smallest([upper for _, upper in by_arm.values()]),
    )


def comparisons(cells: Sequence[str]) -> list[tuple[str, str, str]]:
    """(factor, weak cell, strong cell) for every pair that differs in that factor alone."""
    known = {cell: cell_factors(cell) for cell in cells}
    out = []
    for factor, (weak, strong) in FACTORS.items():
        for cell, factors in known.items():
            if factors[factor] != weak:
                continue
            partner = "/".join(
                strong if name == factor else factors[name]
                for name in ("plant", "interval", "error")
            )
            if partner in known:
                out.append((factor, cell, partner))
    return out


def growth_code(n_star: Mapping[str, int | None]) -> dict[str, object]:
    """Point 2 of the reading for one n* per cell."""
    if not n_star:
        raise ValueError("no cells")
    missing = sorted(cell for cell, value in n_star.items() if value is None)
    grown = [
        {"factor": factor, "weak": weak, "strong": strong, "n_star": [n_star[weak], n_star[strong]]}
        for factor, weak, strong in comparisons(list(n_star))
        if n_star[weak] is not None and n_star[strong] is not None and n_star[strong] > n_star[weak]  # type: ignore[operator]
    ]
    if missing:
        code = "G2"
    elif all(value <= GATE_N for value in n_star.values()):  # type: ignore[operator]
        code = "G0"
    elif grown:
        code = "G1"
    else:
        code = "flat"
    return {"code": code, "cells_without_n_star": missing, "grown": grown}


def growth(ranges: Mapping[str, Range]) -> dict[str, object]:
    """Point 2 of the reading from the n* ranges of the cells.

    The code is read once with the lower ends and once with the upper ends; if the two differ
    the outcome hangs on medians within the reproduction noise and is ``undecided``.
    """
    lower = growth_code({cell: value[0] for cell, value in ranges.items()})
    upper = growth_code({cell: value[1] for cell, value in ranges.items()})
    code = lower["code"] if lower["code"] == upper["code"] else "undecided"
    return {"reading": code, "with_lower_ends": lower, "with_upper_ends": upper}
