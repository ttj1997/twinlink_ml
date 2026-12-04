"""Independent recomputation of the evaluation of the transfer study.

Reads the training artifact and the pre-check artifact, recomputes from the values per test run
(not from the stored medians) the curves, the feasibility, the n* ranges, the gate, the growth
reading and the paired tests, with numpy and scipy only (no function of the package and none of
the analysis script), and compares them with the analysis artifact. With the artifact of arms E
and F and that of the check of the surface, the same over all arms, with point 3 per cell and
the calibrated constants.

No artifact is written; the comparison is printed.

    tools/run_here.sh scripts/verify/recompute_dyssol_sprgran_transfer.py <training .json.gz> \
        <precheck .json> <analysis .json> [<training-ef .json.gz> <surface check .json>]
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


def join(training: Js, extra: Js) -> Js:
    """The units of arms A to D with the results of arms E and F of the same cell and seed."""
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
            unit, results={**unit["results"], **other["results"]}, calibration=other["calibration"]
        )
    return dict(training, units=units)


def codes_of(star: Star, verdicts: Mapping[tuple[str, str], Mapping[int, bool]]) -> list[str]:
    """Point 3 for one n* per arm: the list of the codes that hold.

    ``verdicts[candidate, reference][n]`` is True where the candidate is resolved better.
    """
    known = {arm: n for arm, n in star.items() if n is not None}
    if not known:
        return ["M-none"]

    def wins(a: str, b: str, n: int) -> bool:
        return bool(verdicts.get((a, b), {}).get(n, False))

    e = star["E"]
    networks = [arm for arm in star if arm[0] in "CDF" and "_" in arm]
    found = []
    if (
        e is not None
        and all(e <= n for n in known.values())
        and not any(wins(arm, "E", e) for arm in networks)
    ):
        found.append("M-phys")
    if any(
        arm[0] in "CD" and "_" in arm and (e is None or wins(arm, "E", n))
        for arm, n in known.items()
    ):
        found.append("M-ml")
    if any(
        arm.startswith("F_") and wins(arm, "E", n) and wins(arm, "D_" + arm[2:], n)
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
) -> Js:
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
    without_e = [c for c in cells if with_ef and c.split("/")[1] in failed_intervals]
    for cell in read_cells:
        labels = ["arx", "arx2", "C_gru", "C_lstm", "D_gru", "D_lstm"]
        if with_ef and cell not in without_e:
            labels += ["E", "F_gru", "F_lstm"]
        star = {label: out["n_star"][cell, D50, label] for label in labels}
        stars[cell] = star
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


def which_arm(mine: Js) -> dict[str, list[str] | str]:
    out = {}
    for cell in mine["read_cells"]:
        if cell in mine["without_e"]:
            out[cell] = "E not evaluated"
            continue
        verdicts = verdicts_of(mine, cell)
        ends = [
            codes_of({arm: v[end] for arm, v in mine["stars"][cell].items()}, verdicts)
            for end in (0, 1)
        ]
        out[cell] = ends[0] if ends[0] == ends[1] else "undecided"
    return out


def constants(training: Js) -> dict[tuple[str, int, str], tuple[float, float, float, int]]:
    """(cell, n, constant) -> (median, min, max over the seeds, seeds at a bound)."""
    out = {}
    cells = sorted({u["cell"] for u in training["units"].values()})
    for cell in cells:
        fits = [u["calibration"] for u in training["units"].values() if u["cell"] == cell]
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


def main() -> None:
    training, precheck, analysis = (load(p) for p in sys.argv[1:4])
    with_ef = len(sys.argv) > 4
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
    mine = recompute(
        training, precheck["thresholds"], precheck.get("dropped_targets", {}), with_ef, failed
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


if __name__ == "__main__":
    main()
