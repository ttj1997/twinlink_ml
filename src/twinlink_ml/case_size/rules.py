"""Rules for the choice between cases 1 and 2, their hit rates and their cost (array functions).

``fuel`` is always an array of shape ``(n, 7)``: column ``k`` = case ``k`` (column 0 = no
recovery), kg/h. Exhaust temperatures and capacity rates have shape ``(n, 2)``: column ``i`` =
line ``i + 1``. A choice is an integer array of 1 and 2.

Three rules:

* the **generalised rule** (post-hoc hypothesis of Befund 133): case 1 if the warmer exhaust
  belongs to the line with the larger sink, else case 2;
* the **worded rule of Befund 121**: case 1 where exhaust 1 minus exhaust 2 lies above a
  threshold (the first split of its tree);
* the **closed-form estimate**: the recovered heat of both circuits of each case from capacity
  rates and inlet temperatures alone (sensible heat only), the larger sum wins.
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np

from twinlink_ml.case_ranking.ranking import clopper_pearson

__all__ = [
    "better_of_pair",
    "cascade_in_front",
    "clear",
    "conductance_counter_current",
    "conductance_equal_outlet",
    "decided",
    "estimate_choice",
    "estimated_recovery",
    "generalised_choice",
    "hit_rate",
    "reading",
    "rule_cost",
    "usable_k",
    "worded_choice",
]

Exchanger = Literal["counter_current", "equal_outlet"]


def _pair_gap(fuel: np.ndarray) -> np.ndarray:
    fuel = np.asarray(fuel, dtype=np.float64)
    if fuel.ndim != 2 or fuel.shape[1] != 7:
        raise ValueError("fuel must have shape (n, 7): case 0..6")
    return np.asarray(fuel[:, 2] - fuel[:, 1])


def better_of_pair(fuel: np.ndarray) -> np.ndarray:
    """1 where case 1 needs less fuel than case 2, else 2."""
    return np.where(_pair_gap(fuel) > 0.0, 1, 2)


def decided(fuel: np.ndarray, exact: float) -> np.ndarray:
    """Points at which the fuels of cases 1 and 2 differ by at least ``exact``."""
    return np.abs(_pair_gap(fuel)) >= exact


def clear(fuel: np.ndarray, exact: float, fraction: float) -> np.ndarray:
    """Points outside the practical tie: the gap is at least ``fraction`` of the better saving."""
    fuel = np.asarray(fuel, dtype=np.float64)
    saving = fuel[:, 0] - np.minimum(fuel[:, 1], fuel[:, 2])
    return np.abs(_pair_gap(fuel)) >= np.maximum(fraction * saving, exact)


def generalised_choice(exhaust_celsius: np.ndarray, sink_capacity: np.ndarray) -> np.ndarray:
    """Case 1 if the warmer exhaust belongs to the line with the larger sink, else case 2."""
    t = np.asarray(exhaust_celsius, dtype=np.float64)
    c = np.asarray(sink_capacity, dtype=np.float64)
    return np.where((t[:, 0] > t[:, 1]) == (c[:, 0] > c[:, 1]), 1, 2)


def worded_choice(exhaust_celsius: np.ndarray, threshold_k: float) -> np.ndarray:
    """Case 1 where exhaust 1 minus exhaust 2 lies above ``threshold_k``, else case 2."""
    t = np.asarray(exhaust_celsius, dtype=np.float64)
    return np.where(t[:, 0] - t[:, 1] > threshold_k, 1, 2)


def conductance_equal_outlet(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """``Q / (T_hot - T_cold)`` of equations 4.1 / 4.2: ``1 / (1/a + 1/b + 1/c)``."""
    with np.errstate(divide="ignore"):
        return np.asarray(1.0 / (1.0 / a + 1.0 / b + 1.0 / c))


def conductance_counter_current(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """``Q / X`` of two ideal counter-current exchangers coupled by a circuit.

    ``a``, ``b``, ``c``: capacity rates of the hot gas, the medium and the cold gas; ``X``: the
    inlet temperature difference minus the approach of both exchangers. With unlimited area both
    approaches bind: ``1 / (1/a + 1/c - 1/b)`` if the medium has the largest capacity rate, the
    medium's if it has the smallest, else the smaller one of the two gases.
    """
    a, b, c = (np.asarray(v, dtype=np.float64) for v in (a, b, c))
    smaller_gas = np.minimum(a, c)
    with np.errstate(divide="ignore", invalid="ignore"):
        largest = 1.0 / (1.0 / a + 1.0 / c - 1.0 / b)
    return np.where(b >= np.maximum(a, c), largest, np.where(b <= smaller_gas, b, smaller_gas))


def usable_k(
    exhaust_celsius: np.ndarray, ambient_celsius: np.ndarray, approach_k: float
) -> np.ndarray:
    """Usable temperature difference of each exhaust: exhaust minus fresh gas minus approach."""
    t = np.asarray(exhaust_celsius, dtype=np.float64)
    return np.asarray(t - np.asarray(ambient_celsius, dtype=np.float64)[:, None] - approach_k)


def estimated_recovery(
    exchanger: Exchanger,
    exhaust_celsius: np.ndarray,
    ambient_celsius: np.ndarray,
    exhaust_capacity: np.ndarray,
    medium_capacity: np.ndarray,
    sink_capacity: np.ndarray,
    approach_k: float,
    sink_cap_celsius: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Recovered heat of case 1 and of case 2 from capacity rates and inlet temperatures.

    Circuit ``i`` cools exhaust ``i``. ``counter_current``: usable difference ``X`` (never below
    zero) times :func:`conductance_counter_current`; ``equal_outlet``: the inlet difference times
    :func:`conductance_equal_outlet` (``approach_k`` is ignored; a colder exhaust gives a negative
    heat, as the equations do). With ``sink_cap_celsius`` (n, 2) a stage cannot heat the fresh gas
    of a sink above that temperature. Units: capacity rates in kW/K give kW.
    """
    a = np.asarray(exhaust_capacity, dtype=np.float64)
    b = np.asarray(medium_capacity, dtype=np.float64)
    c = np.asarray(sink_capacity, dtype=np.float64)
    ambient = np.asarray(ambient_celsius, dtype=np.float64)
    if exchanger == "counter_current":
        x = np.maximum(usable_k(exhaust_celsius, ambient, approach_k), 0.0)
        conductance = conductance_counter_current
    elif exchanger == "equal_outlet":
        x = usable_k(exhaust_celsius, ambient, 0.0)
        conductance = conductance_equal_outlet
    else:
        raise ValueError(f"unknown exchanger {exchanger!r}")

    def stage(source: int, sink: int) -> np.ndarray:
        q = conductance(a[:, source], b[:, source], c[:, sink]) * x[:, source]
        if sink_cap_celsius is not None:
            room = np.maximum(np.asarray(sink_cap_celsius)[:, sink] - ambient, 0.0)
            q = np.minimum(q, c[:, sink] * room)
        return np.asarray(q)

    return stage(0, 0) + stage(1, 1), stage(0, 1) + stage(1, 0)


def estimate_choice(recovered_case_1: np.ndarray, recovered_case_2: np.ndarray) -> np.ndarray:
    """The case with the larger estimated recovery (case 1 on equality)."""
    return np.where(np.asarray(recovered_case_1) >= np.asarray(recovered_case_2), 1, 2)


def hit_rate(choice: np.ndarray, actual: np.ndarray, mask: np.ndarray) -> dict[str, Any]:
    """Share of the points of ``mask`` where ``choice`` equals ``actual``, exact 95 % interval."""
    mask = np.asarray(mask, dtype=bool)
    n = int(mask.sum())
    hits = int((np.asarray(choice)[mask] == np.asarray(actual)[mask]).sum())
    low, high = clopper_pearson(hits, n)
    return {"n": n, "hits": hits, "rate": hits / n if n else None, "ci95": [low, high]}


def reading(rate: dict[str, Any], threshold: float, good: str, bad: str) -> dict[str, Any]:
    """``good`` if the hit rate is at least ``threshold``, else ``bad``; flag at the threshold."""
    if not rate["n"]:
        raise ValueError("a reading needs at least one point")
    low, high = rate["ci95"]
    return {
        **rate,
        "threshold": threshold,
        "code": good if rate["rate"] >= threshold else bad,
        "at_threshold": bool(low <= threshold <= high),
    }


def rule_cost(choice: np.ndarray, fuel: np.ndarray, mask: np.ndarray) -> dict[str, Any]:
    """Extra fuel of the chosen case over the better of cases 1 and 2, in % of its saving.

    Over the points of ``mask`` at which the better case saves fuel against case 0.
    """
    fuel = np.asarray(fuel, dtype=np.float64)
    chosen = np.where(np.asarray(choice) == 1, fuel[:, 1], fuel[:, 2])
    better = np.minimum(fuel[:, 1], fuel[:, 2])
    saving = fuel[:, 0] - better
    use = np.asarray(mask, dtype=bool) & (saving > 0.0)
    cost = 100.0 * (chosen[use] - better[use]) / saving[use]
    if not cost.size:
        return {"n": 0, "median": None, "p95": None, "max": None, "mean": None}
    return {
        "n": int(cost.size),
        "median": float(np.median(cost)),
        "p95": float(np.percentile(cost, 95)),
        "max": float(cost.max()),
        "mean": float(cost.mean()),
    }


def cascade_in_front(fuel: np.ndarray, exact: float) -> np.ndarray:
    """Points at which a cascade (cases 3 to 6) needs less fuel than both cases 1 and 2."""
    fuel = np.asarray(fuel, dtype=np.float64)
    return np.asarray(fuel[:, 3:].min(axis=1) <= np.minimum(fuel[:, 1], fuel[:, 2]) - exact)
