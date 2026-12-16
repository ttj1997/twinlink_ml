"""Independent recomputation of the evaluation of the transfer study.

Reads the training artifact and the pre-check artifact, recomputes from the values per test run
(not from the stored medians) the curves, the feasibility, the n* ranges, the gate, the growth
reading and the paired tests, with numpy and scipy only (no function of the package and none of
the analysis script), and compares them with the analysis artifact. With the artifact of arms E
and F and that of the check of the surface, the same over all arms, with point 3 per cell and
the calibrated constants.

With the artifact of arms E_g and F_g (addendum Phase C, section 30 of the design document) and
the analysis artifact that preceded it: the same for these arms (curves, feasibility, n*, the
five families of the addendum), point 3' per cell (the codes of point 3 with E_g in the place
of E and F_g in the place of F), the numbers of cells with an n*, the verdicts of every family
counted on d50, a calibration on one plant run against the uncalibrated simulation, the
constants of E_g and their distance from those of E and from the points at which the surface
was checked; and a comparison of the new analysis artifact with the earlier one, value by value
(every value of the earlier artifact must be in the new one, unchanged).

No artifact is written; the comparison is printed.

    tools/run_here.sh scripts/verify/recompute_dyssol_sprgran_transfer.py <training .json.gz> \
        <precheck .json> <analysis .json> [<training-ef .json.gz> <surface check .json> \
        [<training-efg .json.gz> <earlier analysis .json>]]
"""

from __future__ import annotations

import gzip
import json
import math
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

SIZES = ("bed_d10_m", "bed_d50_m", "bed_d90_m")
INLINE = ("exhaust_temperature_kelvin", "exhaust_humidity_kg_per_kg", "product_solids_kg_per_s")
TASKS = {
    "sizes": (SIZES, ("2h_true", "2h_sampled", "next_true", "next_sampled"), ("arx", "arx2")),
    "inline": (INLINE, ("true", "measured"), ("arx",)),
}
GRID = (1, 2, 4, 8)
NETS = ("gru", "lstm")
CONSTANTS = ("overspray", "elutriation_share_per_s", "heat_loss_gas_w_per_m2_k")
D50 = "bed_d50_m"

Js = dict[str, Any]
Star = Mapping[str, int | None]


def load(path: str) -> Js:
    if path.endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            return json.load(handle)
    with Path(path).open(encoding="utf-8") as handle:
        return json.load(handle)


def run_median(
    entry: Js, test_runs: Sequence[str], target: str, dropped: Mapping[str, Sequence[str]]
) -> float | None:
    """Median over the test runs from the values per run, without the runs the target is dropped in."""
    keep = [
        v
        for v, run in zip(entry["runs"], test_runs, strict=True)
        if target not in dropped.get(run, [])
    ]
    if any(v is None for v in keep):
        return None
    return float(np.median(np.asarray(keep, dtype=float)))


def seed_median(values: Sequence[float | None]) -> float:
    if any(v is None or not math.isfinite(v) for v in values):
        return math.inf
    return float(np.median(values))


def first_n(met: Mapping[int, bool]) -> int | None:
    """Smallest n from which on every larger n is met."""
    found = None
    for n in sorted(met, reverse=True):
        if not met[n]:
            break
        found = n
    return found


def growth_code(star: Star) -> str:
    if any(v is None for v in star.values()):
        return "G2"
    if all(v <= 2 for v in star.values()):
        return "G0"
    levels = {0: ("P-small", "P-large"), 1: ("15min", "60min"), 2: ("1%", "2%")}
    for cell, value in star.items():
        parts = cell.split("/")
        for position, (weak, strong) in levels.items():
            if parts[position] != weak:
                continue
            other = "/".join(strong if i == position else p for i, p in enumerate(parts))
            if other in star and star[other] > value:
                return "G1"
    return "flat"


def holm(p: np.ndarray) -> np.ndarray:
    order = np.argsort(p)
    adjusted = np.empty(len(p))
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(p) - rank) * p[index])
        adjusted[index] = min(1.0, running)
    return adjusted


def join(training: Js, extra: Js, calibration: str = "calibration") -> Js:
    """The units of arms A to D with the results of arms E and F of the same cell and seed.

    ``calibration``: the key under which the calibrations of ``extra`` are kept.
    """
    assert not extra["failed"] and sorted(extra["units"]) == sorted(training["units"])
    units = {}
    for key, unit in training["units"].items():
        other = extra["units"][key]
        assert (unit["cell"], unit["seed"], unit["test_runs"], unit["plant_runs"]) == (
            other["cell"],
            other["seed"],
            other["test_runs"],
            other["plant_runs"],
        ), key
        assert not set(unit["results"]) & set(other["results"])
        units[key] = dict(
            unit,
            results={**unit["results"], **other["results"]},
            **{calibration: other["calibration"]},
        )
    return dict(training, units=units)


def codes_of(
    star: Star,
    verdicts: Mapping[tuple[str, str], Mapping[int, bool]],
    simulation: str = "E",
    hybrid: str = "F",
) -> list[str]:
    """Point 3 for one n* per arm: the list of the codes that hold.

    ``verdicts[candidate, reference][n]`` is True where the candidate is resolved better.
    ``simulation`` and ``hybrid``: the calibrated simulation and the hybrid arm (``E_g`` and
    ``F_g`` for point 3' of the addendum).
    """
    known = {arm: n for arm, n in star.items() if n is not None}
    if not known:
        return ["M-none"]

    def wins(a: str, b: str, n: int) -> bool:
        return bool(verdicts.get((a, b), {}).get(n, False))

    def fine_tuned(arm: str) -> str:
        return "D_" + arm[len(hybrid) + 1 :]

    e = star[simulation]
    pure = [arm for arm in star if arm[:2] in ("C_", "D_")]
    hybrids = [arm for arm in star if arm.startswith(hybrid + "_")]
    assert len(pure) + len(hybrids) + 3 == len(star), sorted(star)  # arx, arx2, the simulation
    found = []
    if (
        e is not None
        and all(e <= n for n in known.values())
        and not any(wins(arm, simulation, e) for arm in (*pure, *hybrids))
    ):
        found.append("M-phys")
    if any(arm in pure and (e is None or wins(arm, simulation, n)) for arm, n in known.items()):
        found.append("M-ml")
    if any(
        arm in hybrids and wins(arm, simulation, n) and wins(arm, fine_tuned(arm), n)
        for arm, n in known.items()
    ):
        found.append("M-hyb")
    if not found and len(known) > 1:
        found.append("M-open")
    return found


def recompute(
    training: Js,
    thresholds: Js,
    dropped: Mapping[str, Sequence[str]],
    with_ef: bool = False,
    failed_intervals: Sequence[str] = (),
    with_g: bool = False,
) -> Js:
    assert with_ef or not with_g
    units = list(training["units"].values())
    seeds = sorted(training["seeds"])
    cells = sorted({u["cell"] for u in units})
    assert len(units) == len(cells) * len(seeds)
    by = {(u["cell"], u["seed"]): u for u in units}
    out = {"curves": {}, "n_star": {}, "feasible": {}, "noise": {}, "families": {}}

    def per_seed(
        cell: str, task: str, label: str, n: int, target: str, number: str
    ) -> list[float | None]:
        return [
            run_median(
                by[cell, s]["results"][f"{task}/{label}/n{n}"][target][number],
                by[cell, s]["test_runs"],
                target,
                dropped,
            )
            for s in seeds
        ]

    for cell in cells:
        for task, (targets, numbers, linear) in TASKS.items():
            arms = [*linear, *(f"{a}_{c}" for a in "CD" for c in NETS)]
            at_zero = [f"B_{c}" for c in NETS]
            extra_grid = []
            if with_ef:
                arms += ["E", *(f"F_{c}" for c in NETS)]
                at_zero += ["E0"]
                if task == "sizes":
                    extra_grid = ["E_free"]
                    at_zero += ["E0_free"]
            if with_g:
                arms += ["E_g", *(f"F_g_{c}" for c in NETS)]
                if task == "sizes":
                    extra_grid += ["E_g_free"]
            for target in targets:
                threshold = thresholds[cell][target]["threshold"]
                read = thresholds[cell][target]["read"]
                for number in numbers:
                    for label in [*arms, *extra_grid, *(f"R_{c}" for c in NETS)]:
                        for n in GRID:
                            out["curves"][cell, target, number, label, n] = per_seed(
                                cell, task, label, n, target, number
                            )
                    for label in at_zero:
                        out["curves"][cell, target, number, label, 0] = per_seed(
                            cell, task, label, 0, target, number
                        )
                number = numbers[0]
                for label in [*arms, *extra_grid, *at_zero]:
                    grid = (0,) if label in at_zero else GRID
                    low, high = {}, {}
                    for n in grid:
                        values = out["curves"][cell, target, number, label, n]
                        median = seed_median(values)
                        noise = 0.0
                        if label.startswith("D_") and math.isfinite(median):
                            noise = abs(
                                seed_median(
                                    out["curves"][cell, target, number, "R_" + label[2:], n]
                                )
                                - median
                            )
                        if label.startswith("D_"):
                            out["noise"][cell, target, label, n] = noise
                        near = abs(median - threshold) <= noise
                        low[n] = near or median <= threshold
                        high[n] = (not near) and median <= threshold
                        out["feasible"][cell, target, label, n] = sum(
                            v is not None and v <= threshold for v in values
                        )
                    out["n_star"][cell, target, label] = (
                        (first_n(low), first_n(high)) if read else (None, None)
                    )
                pairs = [
                    pair
                    for c in NETS
                    for pair in (
                        (f"D_{c}", f"C_{c}"),
                        *((f"{a}_{c}", x) for x in linear for a in "DC"),
                    )
                ]
                if with_ef:
                    pairs += [
                        pair
                        for c in NETS
                        for pair in (
                            (f"D_{c}", "E"),
                            (f"C_{c}", "E"),
                            (f"F_{c}", "E"),
                            (f"F_{c}", f"D_{c}"),
                        )
                    ]
                if with_g:
                    pairs += [
                        pair
                        for c in NETS
                        for pair in (
                            (f"D_{c}", "E_g"),
                            (f"C_{c}", "E_g"),
                            (f"F_g_{c}", "E_g"),
                            (f"F_g_{c}", f"D_{c}"),
                            (f"F_g_{c}", f"F_{c}"),
                        )
                    ]
                for candidate, reference in pairs:
                    rows = {}
                    for n in GRID:
                        a = out["curves"][cell, target, number, candidate, n]
                        b = out["curves"][cell, target, number, reference, n]
                        ok = all(v is not None and math.isfinite(v) for v in (*a, *b))
                        if not ok:
                            rows[n] = None
                            continue
                        d = np.asarray(b) - np.asarray(
                            a
                        )  # reference minus candidate: positive, candidate better
                        p = float(stats.ttest_1samp(d, 0.0).pvalue) if np.ptp(d) > 0 else math.nan
                        half = float(
                            stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / math.sqrt(len(d))
                        )
                        rows[n] = {
                            "mean_difference": float(d.mean()),
                            "p": p,
                            "lower": int(np.sum(d > 0)),
                            "resolved": abs(float(d.mean())) > half,
                        }
                    out["families"][f"{candidate}_vs_{reference}", cell, target] = rows

    read_cells = [c for c in cells if thresholds[c][D50]["read"]]
    gate, ranges, stars = {}, {}, {}
    stars_g, ranges_g = {}, {}
    without_e = [c for c in cells if with_ef and c.split("/")[1] in failed_intervals]
    for cell in read_cells:
        labels = ["arx", "arx2", "C_gru", "C_lstm", "D_gru", "D_lstm"]
        if with_g and cell not in without_e:
            # point 3': the arms of the plant with E_g and F_g, without E and F
            stars_g[cell] = {
                label: out["n_star"][cell, D50, label]
                for label in (*labels, "E_g", "F_g_gru", "F_g_lstm")
            }
        if with_ef and cell not in without_e:
            labels += ["E", "F_gru", "F_lstm"]
        star = {label: out["n_star"][cell, D50, label] for label in labels}
        stars[cell] = star
        if with_g:
            every = dict(star, **stars_g.get(cell, {}))
            ranges_g[cell] = []
            for end in (0, 1):
                known = [v[end] for v in every.values() if v[end] is not None]
                ranges_g[cell].append(min(known) if known else None)
        d = [star[f"D_{c}"][1] for c in NETS if star[f"D_{c}"][1] is not None]
        gate[cell] = {"arx": star["arx"][1], "arx2": star["arx2"][1], "D": min(d) if d else None}
        ends = []
        for end in (0, 1):
            known = [v[end] for v in star.values() if v[end] is not None]
            ends.append(min(known) if known else None)
        ranges[cell] = ends
    met = {
        cell: [arm for arm, v in entry.items() if v is not None and v <= 2]
        for cell, entry in gate.items()
    }
    out["gate_input"], out["gate_met"] = gate, met
    out["gate_closed"] = bool(met) and all(met.values())
    out["ranges"] = ranges
    codes = [growth_code({c: r[end] for c, r in ranges.items()}) for end in (0, 1)]
    out["growth"] = codes[0] if codes[0] == codes[1] else "undecided"
    out["growth_ends"] = codes
    out["read_cells"] = read_cells
    out["without_e"] = without_e
    out["stars"] = stars
    out["stars_g"], out["ranges_g"] = stars_g, ranges_g
    out["thresholds_d50"] = {cell: thresholds[cell][D50]["threshold"] for cell in cells}
    return out


def verdicts_of(mine: Js, cell: str) -> dict[tuple[str, str], dict[int, bool]]:
    """(candidate, reference) -> n -> resolved better, on d50, with Holm over the grid of n."""
    out = {}
    for (family, family_cell, target), rows in mine["families"].items():
        if family_cell != cell or target != D50:
            continue
        candidate, reference = family.split("_vs_")
        entry = dict.fromkeys(GRID, False)
        if all(rows[n] is not None and math.isfinite(rows[n]["p"]) for n in GRID):
            adjusted = holm(np.asarray([rows[n]["p"] for n in GRID]))
            for n, q in zip(GRID, adjusted, strict=True):
                entry[n] = bool(rows[n]["resolved"] and q < 0.05 and rows[n]["mean_difference"] > 0)
        out[candidate, reference] = entry
    return out


def which_arm(
    mine: Js, stars: str = "stars", simulation: str = "E", hybrid: str = "F"
) -> dict[str, list[str] | str]:
    out = {}
    for cell in mine["read_cells"]:
        if cell in mine["without_e"]:
            out[cell] = "E not evaluated"
            continue
        verdicts = verdicts_of(mine, cell)
        ends = [
            codes_of(
                {arm: v[end] for arm, v in mine[stars][cell].items()}, verdicts, simulation, hybrid
            )
            for end in (0, 1)
        ]
        out[cell] = ends[0] if ends[0] == ends[1] else "undecided"
    return out


def constants(
    training: Js, key: str = "calibration"
) -> dict[tuple[str, int, str], tuple[float, float, float, int]]:
    """(cell, n, constant) -> (median, min, max over the seeds, seeds at a bound)."""
    out = {}
    cells = sorted({u["cell"] for u in training["units"].values()})
    for cell in cells:
        fits = [u[key] for u in training["units"].values() if u["cell"] == cell]
        for n in GRID:
            for position, name in enumerate(CONSTANTS):
                values = np.asarray([fit[str(n)]["constants"][name] for fit in fits])
                bound = sum(bool(fit[str(n)]["at_bound"][position]) for fit in fits)
                out[cell, n, name] = (
                    float(np.median(values)),
                    float(values.min()),
                    float(values.max()),
                    bound,
                )
    return out


def compare(mine: Js, analysis: Js) -> Js:
    """Largest deviations between the recomputation and the analysis artifact."""
    report: Js = {
        "curves": 0.0,
        "curve_values": 0,
        "noise": 0.0,
        "n_star": 0,
        "n_star_differ": [],
        "feasible_differ": 0,
    }
    for (cell, target, number, label, n), values in mine["curves"].items():
        stored = analysis["curves"][cell][target][number][label][str(n)]["by_seed"]
        for value, other in zip(values, [stored[k] for k in sorted(stored, key=int)], strict=True):
            report["curve_values"] += 1
            if value is None or other is None:
                assert value is None and other is None, (cell, target, number, label, n)
                continue
            report["curves"] = max(report["curves"], abs(value - other) / max(abs(other), 1e-300))
    for (cell, target, label, n), value in mine["noise"].items():
        other = analysis["reproduction_noise_of_median"][cell][target][label][str(n)]
        report["noise"] = max(report["noise"], abs(value - (other or 0.0)))
    for (cell, target, label), (low, high) in mine["n_star"].items():
        other = analysis["n_star"][cell][target][label]
        report["n_star"] += 1
        if (low, high) != (other["lower"], other["upper"]):
            report["n_star_differ"].append(
                (cell, target, label, (low, high), (other["lower"], other["upper"]))
            )
    for (cell, target, label, n), count in mine["feasible"].items():
        other = analysis["feasibility_seeds_at_or_below_threshold"][cell][target][label][str(n)]
        report["feasible_differ"] += count != other
    stored_gate = analysis["gate"]
    report["gate_closed"] = (mine["gate_closed"], stored_gate["closed"])
    report["gate_cells_equal"] = all(
        stored_gate["cells"][cell]["n_star_upper"] == mine["gate_input"][cell]
        and sorted(stored_gate["cells"][cell]["met_by"]) == sorted(mine["gate_met"][cell])
        for cell in mine["gate_input"]
    ) and sorted(stored_gate["cells"]) == sorted(mine["gate_input"])
    report["ranges_equal"] = {c: list(v) for c, v in mine["ranges"].items()} == {
        c: list(v) for c, v in analysis["n_star_of_cell"].items()
    }
    report["growth"] = (mine["growth"], analysis["growth"]["reading"])
    report["growth_ends"] = (
        mine["growth_ends"],
        [
            analysis["growth"]["with_lower_ends"]["code"],
            analysis["growth"]["with_upper_ends"]["code"],
        ],
    )
    worst_mean, worst_p, tests, lower_differ, holm_differ, verdict_differ = 0.0, 0.0, 0, 0, 0.0, 0
    resolved_differ = 0
    for (family, cell, target), rows in mine["families"].items():
        stored = analysis["families"][family][cell][target]
        tested = [n for n in GRID if rows[n] is not None and stored[str(n)]["tested"]]
        assert all((rows[n] is None) == (not stored[str(n)]["tested"]) for n in GRID), (
            family,
            cell,
            target,
        )
        for n in tested:
            tests += 1
            other = stored[str(n)]
            scale = max(abs(other["mean_difference"]), 1e-300)
            worst_mean = max(
                worst_mean, abs(rows[n]["mean_difference"] - other["mean_difference"]) / scale
            )
            if other["p_value"] is not None and math.isfinite(rows[n]["p"]):
                worst_p = max(worst_p, abs(rows[n]["p"] - other["p_value"]))
            lower_differ += rows[n]["lower"] != other["seeds_candidate_lower"]
        usable = [n for n in tested if stored[str(n)]["p_value"] is not None]
        if usable and len(usable) == len(GRID):
            adjusted = holm(np.asarray([stored[str(n)]["p_value"] for n in usable]))
            for n, q in zip(usable, adjusted, strict=True):
                other = stored[str(n)]
                if other["p_holm"] is not None:
                    holm_differ = max(holm_differ, abs(q - other["p_holm"]))
                verdict = "unresolved"
                if rows[n]["resolved"] and q < 0.05:
                    verdict = "better" if rows[n]["mean_difference"] > 0 else "worse"
                verdict_differ += verdict != other["verdict"]
                resolved_differ += rows[n]["resolved"] != other["resolved_uncorrected"]
    report["families"] = {
        "families": len({family for family, _, _ in mine["families"]}),
        "tests": tests,
        "mean_difference_rel": worst_mean,
        "p_value_abs": worst_p,
        "seeds_lower_differ": lower_differ,
        "holm_abs": holm_differ,
        "verdict_differ": verdict_differ,
        "resolved_differ": resolved_differ,
    }
    return report


def compare_ef(mine: Js, training: Js, analysis: Js) -> tuple[Js, dict[str, list[str] | str]]:
    """Point 3 per cell and the calibrated constants against the analysis artifact."""
    report: Js = {}
    readings = which_arm(mine)
    stored = {cell: entry["reading"] for cell, entry in analysis["which_arm"].items()}
    report["which_arm_cells"] = len(readings)
    report["which_arm_differ"] = [
        (cell, readings[cell], stored.get(cell))
        for cell in readings
        if readings[cell] != stored.get(cell)
    ]
    report["which_arm_cells_equal"] = sorted(readings) == sorted(stored)
    report["cells_without_e_equal"] = (
        mine["without_e"] == analysis["cells_in_which_e_is_not_evaluated"]
    )
    worst, bounds, count = 0.0, 0, 0
    for (cell, n, name), (median, low, high, bound) in constants(training).items():
        other = analysis["calibrated_constants"][cell][str(n)][name]
        count += 1
        for value, key in ((median, "median"), (low, "min"), (high, "max")):
            worst = max(worst, abs(value - other[key]) / max(abs(other[key]), 1e-300))
        bounds += bound != other["seeds_at_a_bound"]
    report["constants"] = {
        "entries": count,
        "largest_relative_deviation": worst,
        "bounds_differ": bounds,
    }
    return report, readings


def contained(old: Any, new: Any, path: str, differing: list[str]) -> int:
    """Number of values of ``old`` compared; a value that ``new`` lacks or holds changed is named."""
    if isinstance(old, dict):
        if not isinstance(new, dict):
            differing.append(path)
            return 1
        count = 0
        for key, value in old.items():
            if key not in new:
                differing.append(f"{path}/{key} (missing)")
                count += 1
            else:
                count += contained(value, new[key], f"{path}/{key}", differing)
        return count
    if isinstance(old, list):
        if not isinstance(new, list) or len(new) != len(old):
            differing.append(path)
            return 1
        return sum(
            contained(a, b, f"{path}[{i}]", differing)
            for i, (a, b) in enumerate(zip(old, new, strict=True))
        )
    if old != new or type(old) is not type(new):
        differing.append(path)
    return 1


def leaves(node: Any) -> int:
    if isinstance(node, dict):
        return sum(leaves(value) for value in node.values())
    if isinstance(node, list):
        return sum(leaves(value) for value in node)
    return 1


def compare_g(mine: Js, training: Js, analysis: Js, surface: Js) -> tuple[Js, Js]:
    """The parts of the analysis artifact that the addendum Phase C adds, recomputed."""
    report: Js = {}
    readings = which_arm(mine, "stars_g", "E_g", "F_g")
    stored = {cell: entry["reading"] for cell, entry in analysis["which_arm_with_e_g"].items()}
    report["point_3_prime_cells"] = len(readings)
    report["point_3_prime_cells_equal"] = sorted(readings) == sorted(stored)
    report["point_3_prime_differ"] = [
        (cell, readings[cell], stored.get(cell))
        for cell in readings
        if readings[cell] != stored.get(cell)
    ]

    # cells with an n*, and with one of at most 2, per arm (upper and lower ends)
    differ: list[Any] = []
    for label, other in analysis["cells_with_n_star"].items():
        on_surface = label[0] in "EF"
        cells = [c for c in mine["read_cells"] if not (on_surface and c in mine["without_e"])]
        ends = [[mine["n_star"][c, D50, label][end] for c in cells] for end in (0, 1)]
        counted = {
            "cells": len(cells),
            "with_n_star": sum(v is not None for v in ends[1]),
            "with_n_star_at_most_2": sum(v is not None and v <= 2 for v in ends[1]),
            "with_n_star_lower_end": sum(v is not None for v in ends[0]),
            "with_n_star_at_most_2_lower_end": sum(v is not None and v <= 2 for v in ends[0]),
        }
        if counted != other:
            differ.append((label, counted, other))
    report["cells_with_n_star"] = {"arms": len(analysis["cells_with_n_star"]), "differ": differ}

    # the verdicts of every family on d50, counted over the cells and the grid of n
    differ, counts = [], {}
    for family, other in analysis["families_on_the_read_target"].items():
        counted = {"better": 0, "worse": 0, "unresolved": 0}
        for cell in mine["read_cells"]:
            rows = mine["families"][family, cell, D50]
            # as in the analysis: an n without a test, or a degenerate one, enters Holm with p = 1
            p = np.asarray(
                [
                    rows[n]["p"] if rows[n] is not None and math.isfinite(rows[n]["p"]) else 1.0
                    for n in GRID
                ]
            )
            adjusted = holm(p)
            for position, n in enumerate(GRID):
                verdict = "unresolved"
                if rows[n] is not None and rows[n]["resolved"] and adjusted[position] < 0.05:
                    verdict = "better" if rows[n]["mean_difference"] > 0 else "worse"
                counted[verdict] += 1
        counts[family] = counted
        if any(counted[key] != other[key] for key in counted):
            differ.append((family, counted, {key: other[key] for key in counted}))
    report["families_on_d50"] = {"families": len(counts), "differ": differ}

    # a calibration on one plant run against the uncalibrated simulation
    worst, seeds_differ = 0.0, 0
    for cell, other in analysis["one_plant_run_against_e0"].items():
        threshold = mine["thresholds_d50"][cell]
        e0 = mine["curves"][cell, D50, "2h_true", "E0", 0]
        ratio = seed_median(e0) / threshold
        worst = max(worst, abs(ratio - other["E0_median_over_threshold"]))
        for label in ("E", "E_g"):
            first = mine["curves"][cell, D50, "2h_true", label, 1]
            ratio = seed_median(first) / threshold
            worst = max(worst, abs(ratio - other[label]["median_over_threshold_at_n1"]))
            above = sum(a > b for a, b in zip(first, e0, strict=True))
            seeds_differ += above != other[label]["seeds_above_E0"]
    report["one_plant_run_against_e0"] = {
        "cells": len(analysis["one_plant_run_against_e0"]),
        "largest_deviation_of_a_ratio": worst,
        "seed_counts_differ": seeds_differ,
    }

    worst, bounds, count = 0.0, 0, 0
    for (cell, n, name), (median, low, high, bound) in constants(training, "calibration_g").items():
        other = analysis["calibrated_constants_e_g"][cell][str(n)][name]
        count += 1
        for value, key in ((median, "median"), (low, "min"), (high, "max")):
            worst = max(worst, abs(value - other[key]) / max(abs(other[key]), 1e-300))
        bounds += bound != other["seeds_at_a_bound"]
    report["constants_e_g"] = {
        "entries": count,
        "largest_relative_deviation": worst,
        "bounds_differ": bounds,
    }

    worst, count = 0.0, 0
    units = list(training["units"].values())
    for cell, per_n in analysis["distance_of_e_g_from_e"].items():
        for n, other in per_n.items():
            found = [
                float(
                    np.linalg.norm(
                        np.asarray(u["calibration_g"][n]["unit"])
                        - np.asarray(u["calibration"][n]["unit"])
                    )
                )
                for u in units
                if u["cell"] == cell
            ]
            count += 1
            for value, key in (
                (float(np.median(found)), "median"),
                (min(found), "min"),
                (max(found), "max"),
            ):
                worst = max(worst, abs(value - other[key]))
    report["distance_of_e_g_from_e"] = {"entries": count, "largest_deviation": worst}

    worst = 0.0
    for label, other in analysis["check_of_the_surface_and_e_g"].items():
        (unit,) = [u for u in units if u["cell"] == f"P-large/{label}/2%" and u["seed"] == 1]
        difference = np.asarray(unit["calibration_g"]["8"]["unit"]) - np.asarray(
            surface["calibrations"][label]["unit"]
        )
        worst = max(
            worst,
            abs(float(np.linalg.norm(difference)) - other["distance"]),
            abs(float(np.abs(difference).max()) - other["largest_difference_in_one_constant"]),
        )
    report["check_unit_of_e_g"] = {
        "intervals": len(analysis["check_of_the_surface_and_e_g"]),
        "largest_deviation": worst,
    }

    report["n_star_of_cell_with_e_g_and_f_g_equal"] = {
        c: list(v) for c, v in mine["ranges_g"].items()
    } == analysis["without_a_reading_n_star_of_cell_with_e_g_and_f_g"]
    codes = [growth_code({c: r[end] for c, r in mine["ranges_g"].items()}) for end in (0, 1)]
    stored_growth = analysis["without_a_reading_growth_with_e_g_and_f_g"]
    report["growth_with_e_g_and_f_g"] = (
        codes[0] if codes[0] == codes[1] else "undecided",
        stored_growth["reading"],
        codes,
        [stored_growth["with_lower_ends"]["code"], stored_growth["with_upper_ends"]["code"]],
    )
    return report, {"point_3_prime": readings, "families_on_d50": counts}


def main() -> None:
    training, precheck, analysis = (load(p) for p in sys.argv[1:4])
    with_ef = len(sys.argv) > 4
    with_g = len(sys.argv) > 6
    failed: tuple[str, ...] = ()
    if with_ef:
        extra, surface = load(sys.argv[4]), load(sys.argv[5])
        training = join(training, extra)
        # which intervals fail, recomputed from the differences per test run of the check
        failed = tuple(
            label
            for label, entry in surface["intervals"].items()
            if float(np.median([run[D50]["anchored_2h"] for run in entry["runs"].values()]))
            > precheck["thresholds"][entry["cell"]][D50]["threshold"] / 3.0
        )
        print(
            "intervals that fail the check of the surface:",
            list(failed),
            "stored:",
            surface["intervals_not_evaluated"],
        )
    if with_g:
        training = join(training, load(sys.argv[6]), "calibration_g")
    mine = recompute(
        training,
        precheck["thresholds"],
        precheck.get("dropped_targets", {}),
        with_ef,
        failed,
        with_g,
    )
    print(json.dumps(compare(mine, analysis), indent=1, default=str))
    print("gate closed", mine["gate_closed"], "growth", mine["growth"], mine["growth_ends"])
    for cell in mine["read_cells"]:
        print(cell, mine["gate_input"][cell], mine["gate_met"][cell], mine["ranges"][cell])
    if with_ef:
        report, readings = compare_ef(mine, training, analysis)
        print(json.dumps(report, indent=1, default=str))
        for cell, value in readings.items():
            print(cell, value)
    if with_g:
        report, shown = compare_g(mine, training, analysis, surface)
        print(json.dumps(report, indent=1, default=str))
        for cell, value in shown["point_3_prime"].items():
            print("point 3'", cell, value)
        for family, counted in shown["families_on_d50"].items():
            print("d50", family, counted)
        earlier = load(sys.argv[7])
        differing: list[str] = []
        compared = sum(
            contained(value, analysis.get(key), key, differing)
            for key, value in earlier.items()
            if key != "_provenance"
        )
        print(
            json.dumps(
                {
                    "earlier_analysis_values_compared": compared,
                    "values_missing_or_changed_in_the_new_analysis": len(differing),
                    "first_of_them": differing[:20],
                    "values_of_the_new_analysis": leaves(
                        {k: v for k, v in analysis.items() if k != "_provenance"}
                    ),
                },
                indent=1,
            )
        )


if __name__ == "__main__":
    main()
