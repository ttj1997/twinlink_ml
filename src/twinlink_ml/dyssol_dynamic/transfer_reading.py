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

Point 3, per cell, once arms E and F ran (:func:`which_arm`). The arms of a cell are named by
their labels (``arx``, ``arx2``, ``C_gru``, ``C_lstm``, ``D_gru``, ``D_lstm``, ``E``, ``F_gru``,
``F_lstm``); "resolved better" is the verdict of the family of the two arms at that n.

* ``M-phys`` E has the smallest n* of the cell (no arm has a smaller one) and no ML arm (C, D,
             F, either network) is resolved better than E at E's n*;
* ``M-ml``   a network of D or C has an n* and is resolved better than E there, or has one where
             E has none;
* ``M-hyb``  a network of F has an n* and is resolved better than both E and D (the same
             network) at its n*;
* ``M-none`` no arm has an n*;
* ``M-open`` several arms have one and none of ``M-phys``, ``M-ml``, ``M-hyb`` holds.

The codes of the design do not exclude each other and do not cover every case: all that hold are
listed, and a cell in which exactly one arm has an n* and no code holds has an empty list (the
table then names that arm). As for the growth, the codes are read with the lower and with the
upper ends of the n*; if the two lists differ the cell is ``undecided``.

Point 3' of the addendum Phase C (section 30 of the design document) is the same reading with
the calibration on the sizes alone in the place of E and the hybrid built on it in the place of
F: :func:`which_arm` with ``physical="E_g"`` and ``hybrid="F_g"`` (labels ``E_g``,
``F_g_gru``, ``F_g_lstm``; the arms E and F are then not among the arms of the cell).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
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
    "which_arm",
    "which_arm_codes",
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


# ------------------------------------------------------------------------- point 3: which arm

PHYSICAL: Final = "E"
ML_ARMS: Final[tuple[str, ...]] = ("C", "D", "F")
Better = Callable[[str, str, int], bool]
"""``better(candidate, reference, n)``: the candidate is resolved better than the reference at
n (uncorrected test resolved and Holm-adjusted p value below the level, in its family)."""


HYBRID: Final = "F"


def which_arm_codes(
    n_star: Mapping[str, int | None],
    better: Better,
    *,
    physical: str = PHYSICAL,
    hybrid: str = HYBRID,
) -> dict[str, object]:
    """Point 3 of the reading for one n* per arm of a cell.

    ``physical``: label of the calibrated simulation; ``hybrid``: label of the hybrid arm without
    its network (``<hybrid>_<core>``). The defaults are arms E and F of the design.
    """
    if physical not in n_star:
        raise ValueError("point 3 is read only where arm E ran")

    def arm(label: str) -> str:
        """``C``, ``D`` or ``F`` (the hybrid) for a network arm, else the label itself."""
        if label.startswith(hybrid + "_"):
            return "F"
        prefix = label.split("_", 1)[0]
        return prefix if prefix in ("C", "D") else label

    known = {label: value for label, value in n_star.items() if value is not None}
    at_physical = n_star[physical]
    codes: list[str] = []
    detail: dict[str, object] = {}
    if not known:
        return {"codes": ["M-none"], "arms_with_n_star": [], "detail": detail}
    if at_physical is not None and at_physical == min(known.values()):
        beaten_by = [
            label
            for label in n_star
            if arm(label) in ML_ARMS and better(label, physical, at_physical)
        ]
        detail["ml_arms_resolved_better_than_E_at_its_n_star"] = beaten_by
        if not beaten_by:
            codes.append("M-phys")
    ml = {
        label: "has an n* where E has none"
        if at_physical is None
        else "resolved better than E at its n*"
        for label, value in known.items()
        if arm(label) in ("C", "D") and (at_physical is None or better(label, physical, value))
    }
    if ml:
        codes.append("M-ml")
        detail["M-ml"] = ml
    hybrids = [
        label
        for label, value in known.items()
        if arm(label) == "F"
        and better(label, physical, value)
        and better(label, "D_" + label.rsplit("_", 1)[1], value)
    ]
    if hybrids:
        codes.append("M-hyb")
        detail["M-hyb"] = hybrids
    if not codes and len(known) > 1:
        codes.append("M-open")
    return {"codes": codes, "arms_with_n_star": sorted(known), "detail": detail}


def which_arm(
    ranges: Mapping[str, Range],
    better: Better,
    *,
    physical: str = PHYSICAL,
    hybrid: str = HYBRID,
) -> dict[str, object]:
    """Point 3 of the reading for a cell from the n* ranges of its arms.

    The reading is the list of codes, or ``undecided`` if the lower and the upper ends of the n*
    give different lists. ``physical`` and ``hybrid`` as in :func:`which_arm_codes`.
    """
    lower, upper = (
        which_arm_codes(
            {label: value[end] for label, value in ranges.items()},
            better,
            physical=physical,
            hybrid=hybrid,
        )
        for end in (0, 1)
    )
    reading = lower["codes"] if lower["codes"] == upper["codes"] else "undecided"
    return {"reading": reading, "with_lower_ends": lower, "with_upper_ends": upper}
