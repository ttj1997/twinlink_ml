r"""Evaluation of the transfer study on the stock spray granulator: gate and reading.

Design: ``docs/NN_dyssol_sprgran_transfer.md``, sections 8 to 10. Reads the training artifact of
``scripts/run_dyssol_sprgran_transfer_training.py`` and the artifact of the pre-check and writes
``artifacts/runs/<name>.json``. No training, no Dyssol run.

Fixed before the first fit on the main plants (pre-registered; the thresholds come from the
pre-check and are committed in the YAML before the tuning stage):

* **Number of the reading.** The median of the bed (d50) predicted 2 h ahead from a sample, on
  the test pool of the plant (runs with the other form of excitation), against the **true** size:
  per run the root mean square over the anchors, median over the 8 runs; per (arm, cell, n) the
  median and the range over the five seeds. A cell is one plant (P-small, P-large), one sampling
  interval (15, 30, 60 min) and one sampling error (1 %, 2 %).
* **Threshold** of a target in a cell: ``precheck.thresholds`` of the YAML (the gap between the
  floor and persistence closed to a tenth, in squares). A target that is not read in a cell
  (change over the horizon below the floor) gets no n\* there; gate and growth are read over
  the cells in which the median of the bed is read, and the reading names the number of the
  cells that drop out. If the median is read in no cell the study stops.
* **Feasibility first:** per arm, cell and n the number of seeds at or below the threshold.
* **n\*** of an arm in a cell: the smallest n of the grid (1, 2, 4, 8) from which on the median
  over the seeds is at or below the threshold at every larger n; for arm B (no plant run) 0 if
  it meets the threshold. A median with a seed without a finite value is not at the threshold.
  **Reproduction noise** of a median of arm D: the absolute difference
  to the median of arm R (the same fits with targets times ``1 + 1e-12 u``); a median within it
  of the threshold counts as met for the lower end of n\* and as not met for the upper end.
* **Gate (point 1).** If in every cell the ARX of arm A, the ARX of arm A2 (with the measured
  inline signals; decision of 2026-12-03) or arm D (GRU or LSTM; the smaller n\*, the table
  says which) has an n\* of at most 2 (upper end), arms E and F do not run and the
  reading is: "calibration is cheap, a simple model suffices; E is not needed, because no ML arm
  has to be defended". In a cell in which only D meets it, no rank of D against E is claimed:
  "at n <= 2 a fine-tuned model suffices; whether a physical calibration would be as good is not
  tested", marked "E not run".
* **Growth (point 2).** n\* of a cell: the smallest over the arms that used plant runs (ARX,
  A2, C, D). ``G0``: at most 2 in all cells. ``G1``: exists in all cells and is larger at P-large than
  at P-small, at 60 min than at 15 min or at 2 % than at 1 % in at least one comparison. ``G2``:
  in at least one cell no arm reaches the threshold up to n = 8. ``undecided``: lower and upper
  ends of the n\* give different codes. ``flat`` (added so that every outcome has a name): an
  n\* exists everywhere, above 2 somewhere, no comparison shows growth.
* **Which arm (point 3).** Paired over the seeds (``evaluation/paired_resolution``; a seed
  shares the permutation of the pool), Holm per family; a family is one pair of arms, one target
  and one cell over the grid of n. A rank is claimed only where the uncorrected test is resolved
  and the Holm-adjusted p value is below 0.05. Families while E and F have not run: D against C,
  D against the ARX, C against the ARX and, on the sizes, D against A2 and C against A2, per
  network.
* **Wording (point 4).** Whatever the outcome, the number of plant runs is a **lower bound for
  the laboratory**: the plant is the simulation's own unit with changed constants, sand,
  synthetic disturbance and noise, and the start bed is known. What is carried to the experiment
  plan is how the number grows with the strength, the sampling interval and the sampling error.

* **A target that is not evaluated in a run** (YAML, ``data.dropped_targets``; rule of the
  project lead of 2026-12-04: the solids flow of the product falls away for a run in which
  ratios over the product stream are not finite, its sizes stay): the median over the runs of
  this target is taken over the other runs of the test pool, from the stored values per run;
  its thresholds are those the pre-check computed the same way. The numbers with all runs
  (stored medians, thresholds with all runs) are written next to them. The target is none of the
  reading: gate and growth rest on the median of the bed.

Reported without a reading: d10 and d90, the prediction of the next sample, the inline targets
(thresholds and n\* by the same rules), the errors against the sampled and the measured values,
arm B, the floors of the test runs, training times.

**With arms E and F** (``--training-ef`` and ``--surface-check``; the gate stayed open). Fixed
before the first fit of arm F on the main plants:

* The units of the two training artifacts are joined cell by cell and seed by seed (same plant
  runs, same test runs). The gate is not read again: it rests on arms A to D.
* **n\*** of E and F by the rule above (no reproduction noise: only arm D is repeated). The
  number of E is its **anchored** prediction; E not anchored (``E_free``) and the uncalibrated
  simulation (``E0``, ``E0_free``, at n = 0, approximate) are reported without a reading.
* **Growth** with n\* of a cell over ARX, A2, C, D, E and F.
* **Families** in addition, per network: D against E, F against E, F against D, and C against E
  (not named in the design; ``M-ml`` needs it).
* **Point 3 per cell** (``transfer_reading.which_arm``): ``M-phys``, ``M-ml``, ``M-hyb``,
  ``M-none``, ``M-open``. The codes do not exclude each other: all that hold are listed; they
  are read with the lower and with the upper ends of the n\*, ``undecided`` if the lists
  differ. F against D is read per network.
* **Check of the surface.** For a sampling interval for which the check on P-large failed (the
  artifact of ``surface-pack``), E is reported as **not evaluated**: in the cells of that
  interval (both plants, both sampling errors) E and F, which is built on E, take no part in
  the n\* of the cell, and point 3 reads "E not evaluated"; their curves stay in the artifact.
  The calibration of the check (P-large, seed 1, 2 %, n = 8) must be the one of the training
  artifact.
* Reported without a reading: the calibrated constants of E against those of the plant, per
  cell and n (median and range over the seeds, how often a constant ends at a bound of the box,
  the share of each observed quantity in the cost).

    tools/run_here.sh scripts/analyze_dyssol_sprgran_transfer.py --training <t> --precheck <p> \
        [--training-ef <e> --surface-check <s>] --name <n>
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "verify"))

from _common import (  # noqa: E402
    NO_HEAT_NETWORK,
    RUNS_DIR,
    provenance,
    require_clean_tree,
    write_artifact,
)

from twinlink_ml.dyssol_dynamic import learning_curve as lc  # noqa: E402
from twinlink_ml.dyssol_dynamic.spray_transfer import PLANTS, STAR_BOX  # noqa: E402
from twinlink_ml.dyssol_dynamic.transfer_arms import N_GRID, NETWORKS  # noqa: E402
from twinlink_ml.dyssol_dynamic.transfer_plant import (  # noqa: E402
    INLINE_TARGETS,
    SIZE_TARGETS,
    gate,
)
from twinlink_ml.dyssol_dynamic.transfer_reading import (  # noqa: E402
    cell_factors,
    cell_n_star,
    growth,
    smallest,
    which_arm,
)

CONFIG = ROOT / "conf" / "dyssol_dynamic" / "dyssol_sprgran_transfer.yaml"
READ_TARGET = "bed_d50_m"
ALPHA = 0.05
NUMBERS = {
    "sizes": ("2h_true", "2h_sampled", "next_true", "next_sampled"),
    "inline": ("true", "measured"),
}
"""Task -> the numbers of a record; the first is the one n\\* and the tests are read on."""
TARGETS = {"sizes": SIZE_TARGETS, "inline": INLINE_TARGETS}
NETWORK_ARMS = tuple(f"{arm}_{core}" for arm in "CD" for core in NETWORKS)
ARX = {"sizes": ("arx", "arx2"), "inline": ("arx",)}
"""Task -> its linear arms: the ARX of arm A and, on the sizes, that of arm A2."""


EF_ARMS = ("E", *(f"F_{core}" for core in NETWORKS))
"""Labels of arms E and F (they run only if the gate stays open)."""
E_NOT_EVALUATED = "E not evaluated"
CHECK_UNIT = ("P-large", "2%", 1, 8)
"""Plant, sampling error, seed and n of the calibrations of the check of the surface."""
UNIT_TOLERANCE = 1e-9


def plant_arms(task: str, with_ef: bool = False) -> tuple[str, ...]:
    """Labels of the arms of a task that use plant runs (n = 1, 2, 4, 8)."""
    return (*ARX[task], *NETWORK_ARMS, *(EF_ARMS if with_ef else ()))


def pairs(task: str, with_ef: bool = False) -> tuple[tuple[str, str], ...]:
    """(candidate, reference) of the families of a task."""
    return tuple(
        pair
        for core in NETWORKS
        for pair in (
            (f"D_{core}", f"C_{core}"),
            *((f"{arm}_{core}", arx) for arx in ARX[task] for arm in "DC"),
            *(
                (
                    (f"D_{core}", "E"),
                    (f"C_{core}", "E"),
                    (f"F_{core}", "E"),
                    (f"F_{core}", f"D_{core}"),
                )
                if with_ef
                else ()
            ),
        )
    )


def joined(training: dict[str, Any], training_ef: dict[str, Any]) -> dict[str, Any]:
    """The training artifact with the results of arms E and F joined into its units."""
    if training_ef["failed"]:
        raise SystemExit(f"the artifact of arms E and F has failed units: {training_ef['failed']}")
    if sorted(training_ef["units"]) != sorted(training["units"]):
        raise SystemExit("the units of arms E and F are not those of arms A to D")
    if training_ef["seeds"] != training["seeds"]:
        raise SystemExit("the seeds of arms E and F are not those of arms A to D")
    units = {}
    for key, unit in training["units"].items():
        other = training_ef["units"][key]
        for field in ("cell", "seed", "plant_runs", "test_runs"):
            if unit.get(field) != other.get(field):
                raise SystemExit(f"{key}: {field} differs between the two training artifacts")
        if set(unit["results"]) & set(other["results"]):
            raise SystemExit(f"{key}: the two training artifacts share results")
        units[key] = {
            **unit,
            "results": {**unit["results"], **other["results"]},
            "calibration": other["calibration"],
        }
    return {**training, "units": units}


def cells_not_evaluated(cells: list[str], intervals: list[str]) -> list[str]:
    """The cells of the sampling intervals for which the check of the surface failed."""
    return [cell for cell in cells if cell_factors(cell)["interval"] in intervals]


def check_calibrations(training: dict[str, Any], surface: dict[str, Any]) -> None:
    """The calibrations of the check of the surface must be those of the training artifact."""
    plant, error, seed, n = CHECK_UNIT
    if (surface["plant"], f"{round(100 * surface['error'])}%", surface["seed"], surface["n"]) != (
        plant,
        error,
        seed,
        n,
    ):
        raise SystemExit("the check of the surface is not the one of the design")
    for label, entry in surface["calibrations"].items():
        found = [
            unit["calibration"][str(n)]["unit"]
            for unit in training["units"].values()
            if unit["cell"] == f"{plant}/{label}/{error}" and unit["seed"] == seed
        ]
        if len(found) != 1 or any(
            abs(a - b) > UNIT_TOLERANCE for a, b in zip(found[0], entry["unit"], strict=True)
        ):
            raise SystemExit(f"{label}: the calibration of the check is not that of the training")


def calibrated_constants(units: list[dict[str, Any]], cells: list[str]) -> dict[str, Any]:
    """Per cell and n: the calibrated constants of E over the seeds, against those of the plant."""
    out: dict[str, Any] = {}
    for cell in cells:
        true = PLANTS[cell_factors(cell)["plant"]]
        per_n: dict[str, Any] = {}
        for n in N_GRID:
            fits = [unit["calibration"][str(n)] for unit in units if unit["cell"] == cell]
            entry: dict[str, Any] = {}
            for position, name in enumerate(STAR_BOX):
                found = [fit["constants"][name] for fit in fits]
                entry[name] = {
                    "true": getattr(true, name),
                    "median": statistics.median(found),
                    "min": min(found),
                    "max": max(found),
                    "seeds_at_a_bound": sum(bool(fit["at_bound"][position]) for fit in fits),
                }
            entry["share_of_cost"] = {
                name: statistics.median(fit["cost_by_target"][name] / fit["cost"] for fit in fits)
                for name in fits[0]["cost_by_target"]
            }
            per_n[str(n)] = entry
        out[cell] = per_n
    return out


def read(name: str) -> dict[str, Any]:
    for suffix in (".json.gz", ".json"):
        path = RUNS_DIR / f"{name}{suffix}"
        if path.exists():
            if suffix == ".json.gz":
                with gzip.open(path, "rt", encoding="utf-8") as handle:
                    return json.load(handle)
            return json.loads(path.read_text(encoding="utf-8"))
    raise SystemExit(f"no artifact {name}")


def median_of(by_seed: dict[int, float | None]) -> float:
    """Median over the seeds; infinite (never at the threshold) if a seed has no finite value."""
    if any(value is None or not math.isfinite(value) for value in by_seed.values()):
        return math.inf
    return statistics.median(by_seed.values())  # type: ignore[type-var]


def over_runs(
    entry: dict[str, Any], test_runs: list[str], target: str, dropped: dict[str, list[str]]
) -> float | None:
    """Median over the test runs of a number of a target, without the runs it is dropped in."""
    skip = {position for position, run in enumerate(test_runs) if target in dropped.get(run, ())}
    if not skip:
        return entry["median"]
    if len(entry["runs"]) != len(test_runs):
        raise SystemExit("the values per run are not those of the test runs of the unit")
    kept = [value for position, value in enumerate(entry["runs"]) if position not in skip]
    if any(value is None for value in kept):
        return None
    return float(statistics.median(kept))


def analyse(
    training: dict[str, Any],
    thresholds: dict[str, Any],
    dropped: dict[str, list[str]] | None = None,
    *,
    with_ef: bool = False,
    not_evaluated: list[str] | None = None,
) -> dict[str, Any]:
    """Curves, feasibility, n*, gate, growth and families from the records of the units.

    ``dropped``: run -> targets that are not evaluated in this run. ``with_ef``: the units hold
    arms E and F (:func:`joined`). ``not_evaluated``: sampling intervals (``60min``) for which
    the check of the surface failed.
    """
    if training["failed"]:
        raise SystemExit(f"the training artifact has failed units: {training['failed']}")
    seeds = training["seeds"]
    units = list(training["units"].values())
    dropped = dropped or {}
    if dropped:
        tested = {run for unit in units for run in unit["test_runs"]}
        if set(dropped) - tested:
            raise SystemExit(f"dropped targets of runs of no test pool: {set(dropped) - tested}")
    cells = sorted({unit["cell"] for unit in units})
    if sorted(thresholds) != cells:
        raise SystemExit("the cells of the thresholds are not those of the training artifact")

    def values(
        cell: str, task: str, label: str, target: str, number: str, sizes: tuple[int, ...]
    ) -> dict[int, dict[int, float | None]]:
        """``n -> seed -> value``; a missing value (an arm that does not give it) is ``None``."""
        out: dict[int, dict[int, float | None]] = {n: {} for n in sizes}
        for unit in units:
            if unit["cell"] != cell:
                continue
            for n in sizes:
                entry = unit["results"][f"{task}/{label}/n{n}"][target][number]
                out[n][unit["seed"]] = (
                    over_runs(entry, unit["test_runs"], target, dropped)
                    if dropped
                    else entry["median"]
                )
        for n in sizes:
            if sorted(out[n]) != sorted(seeds):
                raise SystemExit(f"{cell}, {label}, n = {n}: seeds {sorted(out[n])}")
        return out

    def summary(per_n: dict[int, dict[int, float | None]]) -> dict[str, Any]:
        out = {}
        for n, by_seed in per_n.items():
            known = [v for v in by_seed.values() if v is not None]
            complete = len(known) == len(by_seed)
            out[str(n)] = {
                "median": statistics.median(known) if complete else None,
                "min": min(known) if complete else None,
                "max": max(known) if complete else None,
                "by_seed": {str(s): by_seed[s] for s in sorted(by_seed)},
            }
        return out

    def labels_of(task: str) -> dict[str, tuple[int, ...]]:
        labels = {
            **dict.fromkeys(plant_arms(task, with_ef), N_GRID),
            **{f"R_{core}": N_GRID for core in NETWORKS},
            **{f"B_{core}": (0,) for core in NETWORKS},
        }
        if with_ef:
            labels["E0"] = (0,)
            if task == "sizes":
                labels.update({"E_free": N_GRID, "E0_free": (0,)})
        return labels

    curves: dict[str, Any] = {}
    feasibility: dict[str, Any] = {}
    noise: dict[str, Any] = {}
    n_stars: dict[str, Any] = {}
    families: dict[str, Any] = {}
    for cell in cells:
        for task, targets in TARGETS.items():
            read_number = NUMBERS[task][0]
            labels = labels_of(task)
            for target in targets:
                node = curves.setdefault(cell, {}).setdefault(target, {})
                for number in NUMBERS[task]:
                    node[number] = {
                        label: summary(values(cell, task, label, target, number, sizes))
                        for label, sizes in labels.items()
                    }
                entry = thresholds[cell][target]
                threshold, is_read = float(entry["threshold"]), bool(entry["read"])
                for label, sizes in labels.items():
                    if label.startswith("R_"):
                        continue
                    per_n = values(cell, task, label, target, read_number, sizes)
                    median = {n: median_of(per_n[n]) for n in sizes}
                    cell_noise = dict.fromkeys(sizes, 0.0)
                    if label.startswith("D_"):
                        repeated = values(cell, task, "R_" + label[2:], target, read_number, sizes)
                        # a median without a finite value is not at the threshold, whatever R says
                        cell_noise = {
                            n: abs(median_of(repeated[n]) - median[n])
                            if math.isfinite(median[n])
                            else 0.0
                            for n in sizes
                        }
                        noise.setdefault(cell, {}).setdefault(target, {})[label] = {
                            str(n): cell_noise[n] if math.isfinite(cell_noise[n]) else None
                            for n in sizes
                        }
                    lower, upper = lc.n_star_range(median, threshold, cell_noise)
                    n_stars.setdefault(cell, {}).setdefault(target, {})[label] = {
                        "read": is_read,
                        "lower": lower if is_read else None,
                        "upper": upper if is_read else None,
                        "median_over_threshold": {
                            str(n): median[n] / threshold if math.isfinite(median[n]) else None
                            for n in sizes
                        },
                    }
                    feasibility.setdefault(cell, {}).setdefault(target, {})[label] = {
                        str(n): sum(v is not None and v <= threshold for v in per_n[n].values())
                        for n in sizes
                    }
                for candidate, reference in pairs(task, with_ef):
                    tests = lc.family_tests(
                        values(cell, task, candidate, target, read_number, N_GRID),  # type: ignore[arg-type]
                        values(cell, task, reference, target, read_number, N_GRID),  # type: ignore[arg-type]
                        candidate_label=candidate,
                        reference_label=reference,
                        alpha=ALPHA,
                    )
                    families.setdefault(f"{candidate}_vs_{reference}", {}).setdefault(cell, {})[
                        target
                    ] = {str(n): tests[n] for n in N_GRID}

    # gate and growth on the median of the bed, over the cells in which it is read
    gate_input: dict[str, dict[str, int | None]] = {}
    gate_network: dict[str, str | None] = {}
    cell_ranges: dict[str, tuple[int | None, int | None]] = {}
    which: dict[str, Any] = {}
    without_e = cells_not_evaluated(cells, not_evaluated or []) if with_ef else []
    read_cells = [cell for cell in cells if thresholds[cell][READ_TARGET]["read"]]
    if not read_cells:
        raise SystemExit("the median of the bed is not read in any cell (the study stops there)")
    for cell in read_cells:
        stars = n_stars[cell][READ_TARGET]
        d_upper = {core: stars[f"D_{core}"]["upper"] for core in NETWORKS}
        best = smallest(list(d_upper.values()))
        gate_input[cell] = {
            "arx": stars["arx"]["upper"],
            "arx2": stars["arx2"]["upper"],
            "D": best,
        }
        gate_network[cell] = (
            None if best is None else next(c for c in NETWORKS if d_upper[c] == best)
        )
        ranges = {
            label: (stars[label]["lower"], stars[label]["upper"])
            for label in plant_arms("sizes", with_ef and cell not in without_e)
        }
        cell_ranges[cell] = cell_n_star(ranges)
        if with_ef and cell in without_e:
            which[cell] = {"reading": E_NOT_EVALUATED}
        elif with_ef:

            def better(candidate: str, reference: str, n: int, cell: str = cell) -> bool:
                test = families[f"{candidate}_vs_{reference}"][cell][READ_TARGET][str(n)]
                return test["verdict"] == "better"

            which[cell] = which_arm(ranges, better)
    not_read = [cell for cell in cells if cell not in read_cells]
    gate_result = gate(gate_input)
    for cell, entry in gate_result["cells"].items():  # type: ignore[union-attr]
        entry["n_star_upper"] = gate_input[cell]
        entry["network_of_D"] = gate_network[cell]

    elapsed: dict[str, Any] = {}
    f_arms = tuple(label for label in EF_ARMS if label != "E") if with_ef else ()
    for label in (*NETWORK_ARMS, *(f"R_{core}" for core in NETWORKS), *f_arms):
        for task in TARGETS:
            for n in N_GRID:
                key = f"{task}/{label}/n{n}"
                found = [unit["results"][key]["training"]["elapsed_s"] for unit in units]
                elapsed.setdefault(f"{task}/{label}", {})[str(n)] = statistics.median(found)

    return {
        "read_target": READ_TARGET,
        "read_number": NUMBERS["sizes"][0],
        "alpha": ALPHA,
        "sizes": list(N_GRID),
        "seeds": seeds,
        "cells": cells,
        "cells_in_which_the_median_is_read": read_cells,
        "cells_not_read": not_read,
        "cells_not_read_statement": (
            f"d50 is not read in {len(not_read)} of {len(cells)} cells; these take no part in "
            "the gate and the growth reading"
        ),
        "thresholds": thresholds,
        "dropped_targets": dropped,
        "curves": curves,
        "feasibility_seeds_at_or_below_threshold": feasibility,
        "reproduction_noise_of_median": noise,
        "n_star": n_stars,
        "gate": gate_result,
        "n_star_of_cell": {cell: list(value) for cell, value in cell_ranges.items()},
        "growth": growth(cell_ranges),
        "families": families,
        "training_elapsed_s_median": elapsed,
        "units": len(units),
        **(
            {
                "arms_e_and_f": True,
                "cells_in_which_e_is_not_evaluated": without_e,
                "which_arm": which,
                "calibrated_constants": calibrated_constants(units, cells),
            }
            if with_ef
            else {}
        ),
    }


WITH_ALL_RUNS = (
    "curves",
    "feasibility_seeds_at_or_below_threshold",
    "reproduction_noise_of_median",
    "n_star",
)


def with_all_runs(
    training: dict[str, Any],
    thresholds: dict[str, Any],
    every: dict[str, Any],
    **options: Any,
) -> dict[str, Any]:
    """The numbers of the dropped targets with all runs of the test pool, next to the others.

    ``every``: cell -> target -> thresholds with all runs (pre-check artifact,
    ``thresholds_with_all_runs_of_dropped_targets``).
    """
    full = analyse(
        training,
        {cell: {**thresholds[cell], **every.get(cell, {})} for cell in thresholds},
        **options,
    )
    return {
        cell: {
            target: {
                "thresholds": every[cell][target],
                **{key: full[key].get(cell, {}).get(target) for key in WITH_ALL_RUNS},
            }
            for target in every[cell]
        }
        for cell in every
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--training", required=True)
    parser.add_argument("--precheck", required=True)
    parser.add_argument("--training-ef", help="artifact of --stage training-ef (arms E and F)")
    parser.add_argument("--surface-check", help="artifact of --stage surface-pack")
    parser.add_argument("--name", required=True)
    args = parser.parse_args()
    if bool(args.training_ef) != bool(args.surface_check):
        raise SystemExit("--training-ef and --surface-check are given together")
    require_clean_tree()
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    training, precheck = read(args.training), read(args.precheck)
    if training["dry_run"] or training["probe"] or training["stage"] != "training":
        raise SystemExit("the training artifact is not that of a full training stage")
    thresholds = config["precheck"]["thresholds"]
    if thresholds is None or thresholds != precheck["thresholds"]:
        raise SystemExit("the thresholds of the YAML are not those of the pre-check")
    if training["tuning"]["selected"] != config["tuning"]["selected"]:
        raise SystemExit("the tuning settings of the training artifact are not those of the YAML")
    dropped = (config.get("data") or {}).get("dropped_targets") or {}
    if dropped != precheck.get("dropped_targets", {}):
        raise SystemExit("the dropped targets of the YAML are not those of the pre-check")
    every = precheck.get("thresholds_with_all_runs_of_dropped_targets", {})
    options: dict[str, Any] = {}
    extra: dict[str, Any] = {}
    if args.training_ef:
        training_ef, surface = read(args.training_ef), read(args.surface_check)
        if training_ef["dry_run"] or training_ef["probe"] or training_ef["stage"] != "training-ef":
            raise SystemExit("the artifact of arms E and F is not that of a full training-ef stage")
        if training_ef["tuning_f"]["selected"] != config["tuning_f"]["selected"]:
            raise SystemExit("the epochs of arm F of the artifact are not those of the YAML")
        if training_ef["data_folder"] != training["data_folder"]:
            raise SystemExit("the two training artifacts do not share the data folder")
        if Path(surface["design_folder"]) != Path(training_ef["design_folder"]):
            raise SystemExit("the check of the surface belongs to another design folder")
        training = joined(training, training_ef)
        check_calibrations(training, surface)
        options = {"with_ef": True, "not_evaluated": surface["intervals_not_evaluated"]}
        extra = {
            "training_ef_artifact": args.training_ef,
            "training_ef_commit": training_ef["provenance"]["git/commit"],
            "surface_check_artifact": args.surface_check,
            "tuning_f": training_ef["tuning_f"],
            "surface_check": {
                label: {
                    key: entry[key]
                    for key in (
                        "cell",
                        "limit_m",
                        "difference_m",
                        "difference_over_limit",
                        "evaluated",
                    )
                }
                for label, entry in surface["intervals"].items()
            },
        }
    payload = {
        "_provenance": provenance(NO_HEAT_NETWORK, ignore_paths=[RUNS_DIR / f"{args.name}.json"]),
        "training_artifact": args.training,
        "training_commit": training["provenance"]["git/commit"],
        "precheck_artifact": args.precheck,
        "tuning": training["tuning"],
        **extra,
        **analyse(training, thresholds, dropped, **options),
        "with_all_runs_of_dropped_targets": with_all_runs(training, thresholds, every, **options),
    }
    write_artifact(args.name, payload)
    shown = {"gate": payload["gate"], "growth": payload["growth"]}
    if args.training_ef:
        shown["which_arm"] = {
            cell: entry["reading"] for cell, entry in payload["which_arm"].items()
        }
    print(json.dumps(shown, indent=1))


if __name__ == "__main__":
    main()
