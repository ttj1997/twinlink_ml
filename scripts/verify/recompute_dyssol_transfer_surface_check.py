"""Independent recomputation of the check of the surface at the constants of arm E_g.

Section 33 of ``docs/NN_dyssol_sprgran_transfer.md`` (settings 60 to 66). Reads the artifact of
``--stage surface-pack-efg``, the training artifact of arms E_g and F_g, the pre-check artifact
and the 1 s grids of the star design (test plans) and of the direct runs, and recomputes with
numpy only (no function of the package and none of the driver):

* the sets, from the calibrations of the training artifact: per plant the lowest, the middle and
  the highest calibrated overspray and the middle one among the calibrations whose elutriation
  share is at no bound of the box (within 1e-9 in its coordinates);
* per set, sampling interval and test plan the root mean square, over the anchors, of surface
  minus direct run in the change of d50 over 2 h, and its median and largest value over the
  test plans;
* the limit of every cell (a third of the threshold of d50 of the pre-check artifact), the
  ratio of the number to it, the sets that fail and the cells concerned.

The surface of a plan is solved here on the 1 s grid from the seven points of its star design as
they are (one linear system for all time points), also where the driver uses the closed form on
the model grid. No artifact is written; the comparison is printed, and the exit code is 1 if a
value differs.

    tools/run_here.sh scripts/verify/recompute_dyssol_transfer_surface_check.py \
        <check artifact .json> <training-efg .json.gz> <precheck .json> <design folder> \
        <check folder>
"""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

Js = dict[str, Any]
BOX = {
    "overspray": (0.0, 0.25),
    "elutriation_share_per_s": (5.0e-6, 4.0e-5),
    "heat_loss_gas_w_per_m2_k": (0.0, 12.0),
}
NAMES = tuple(BOX)
D50 = "bed_d50_m"
INTERVALS = {"15min": 900.0, "30min": 1800.0, "60min": 3600.0}
ERRORS = ("1%", "2%")
HORIZON_S = 7200.0
SHARE = 1.0 / 3.0
PREFIX = {"P-small": "small", "P-large": "large"}
TOLERANCE = 1e-9
"""Relative tolerance of the comparison (the driver works on the model grid in closed form)."""


def load(path: str) -> Js:
    if path.endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            return json.load(handle)
    return json.loads(Path(path).read_text(encoding="utf-8"))


def to_box(constants: Js) -> list[float]:
    return [
        (constants[name] - 0.5 * (low + high)) / (0.5 * (high - low))
        for name, (low, high) in BOX.items()
    ]


def choose(training: Js) -> Js:
    """Label of a set -> cell, seed, n and the constants in the coordinates of the box."""
    sets: Js = {}
    for plant, prefix in PREFIX.items():
        rows = sorted(
            (
                fit["constants"]["overspray"],
                unit["cell"],
                unit["seed"],
                int(n),
                to_box(fit["constants"]),
            )
            for unit in training["units"].values()
            if unit["plant"] == plant
            for n, fit in unit["calibration"].items()
        )
        inner = [row for row in rows if abs(abs(row[4][1]) - 1.0) > 1e-9]
        picks = {
            "lowest": (rows, 0),
            "middle": (rows, (len(rows) - 1) // 2),
            "highest": (rows, len(rows) - 1),
            "inner": (inner, (len(inner) - 1) // 2),
        }
        for name, (pool, index) in picks.items():
            _overspray, cell, seed, n, unit = pool[index]
            sets[f"{prefix}-{name}"] = {
                "plant": plant,
                "cell": cell,
                "seed": seed,
                "n": n,
                "rank": index + 1,
                "of": len(pool),
                "unit": unit,
            }
    return sets


def d50_of(folder: Path, run: str) -> tuple[np.ndarray, np.ndarray]:
    with np.load(folder / run / "grid_1s.npz") as file:
        return file["time_s"].astype(np.float64), file[D50].astype(np.float64)


def star_units() -> dict[str, list[float]]:
    points = {"centre": [0.0, 0.0, 0.0]}
    for j, name in enumerate(NAMES):
        for end, value in (("low", -1.0), ("high", 1.0)):
            unit = [0.0, 0.0, 0.0]
            unit[j] = value
            points[f"{name}_{end}"] = unit
    return points


def basis(unit: list[float]) -> list[float]:
    return [1.0, *unit, *(value * value for value in unit)]


def coefficients(design: Path, seed: int, replaced: Js) -> tuple[np.ndarray, np.ndarray]:
    """Time and the 7 coefficients of d50 per time point of the surface of a test plan."""
    rows, values = [], []
    time = None
    for point, unit in star_units().items():
        name = f"star_test_{seed}_{point}"
        if name in replaced:
            unit, name = list(replaced[name]["unit"]), replaced[name]["run"]
        time_of_run, value = d50_of(design, name)
        if time is not None and not np.array_equal(time, time_of_run):
            raise SystemExit(f"{name}: another time grid than the other runs of the plan")
        time = time_of_run
        rows.append(basis(unit))
        values.append(value)
    return time, np.linalg.solve(np.array(rows), np.stack(values))


def number(difference: np.ndarray, time: np.ndarray, interval: float) -> float:
    """Root mean square over the anchors of the change of ``difference`` over 2 h."""
    at = np.arange(0.0, time[-1] + 1e-9, interval)
    index = np.searchsorted(time, at)
    if not np.allclose(time[index], at, rtol=0.0, atol=1e-6):
        raise SystemExit("the grid does not hold the sample times")
    sampled = difference[index]
    horizon = round(HORIZON_S / interval)
    anchors = np.arange(1, at.size - horizon)
    return float(np.sqrt(np.mean((sampled[anchors + horizon] - sampled[anchors]) ** 2)))


def relative(mine: float, other: float) -> float:
    return abs(mine - other) / max(abs(other), 1e-300)


def main() -> None:
    if len(sys.argv) != 6:
        raise SystemExit(__doc__)
    artifact, training, precheck = (load(path) for path in sys.argv[1:4])
    design, check = Path(sys.argv[4]), Path(sys.argv[5])
    worst = {"unit": 0.0, "run": 0.0, "median": 0.0, "largest": 0.0, "limit": 0.0, "ratio": 0.0}
    wrong: list[str] = []

    mine = choose(training)
    if list(mine) != list(artifact["sets"]):
        wrong.append(f"sets: {list(mine)} against {list(artifact['sets'])}")
    for label, chosen in mine.items():
        other = artifact["sets"][label]
        for key in ("plant", "cell", "seed", "n", "rank", "of"):
            if chosen[key] != other[key]:
                wrong.append(f"{label}/{key}: {chosen[key]} against {other[key]}")
        worst["unit"] = max(
            worst["unit"],
            max(abs(a - b) for a, b in zip(chosen["unit"], other["unit"], strict=True)),
        )

    replaced_star = artifact["design_replacements"]
    replaced_check = artifact["check_replacements"]
    surfaces = {seed: coefficients(design, seed, replaced_star) for seed in artifact["test_seeds"]}
    cells: Js = {}
    fail: list[str] = []
    numbers = 0
    for label, chosen in mine.items():
        direct = {}
        for seed in artifact["test_seeds"]:
            name = f"check_{label}_{seed}"
            unit, run = chosen["unit"], name
            if name in replaced_check:
                unit, run = list(replaced_check[name]["unit"]), replaced_check[name]["run"]
            time, coefficient = surfaces[seed]
            time_of_run, value = d50_of(check, run)
            if not np.array_equal(time, time_of_run):
                raise SystemExit(f"{run}: another time grid than the star design of its plan")
            direct[name] = np.array(basis(unit)) @ coefficient - value
        for interval_label, interval in INTERVALS.items():
            other = artifact["sets"][label]["intervals"][interval_label]
            per_run = {
                name: number(difference, time, interval) for name, difference in direct.items()
            }
            for name, value in per_run.items():
                worst["run"] = max(
                    worst["run"], relative(value, other["runs"][name][D50]["anchored_2h"])
                )
                numbers += 1
            median, largest = float(np.median(list(per_run.values()))), max(per_run.values())
            worst["median"] = max(worst["median"], relative(median, other["difference_m"]))
            worst["largest"] = max(
                worst["largest"], relative(largest, other["largest_over_the_test_plans_m"])
            )
            for error in ERRORS:
                cell = f"{chosen['plant']}/{interval_label}/{error}"
                limit = SHARE * precheck["thresholds"][cell][D50]["threshold"]
                stored = other["cells"][cell]
                worst["limit"] = max(worst["limit"], relative(limit, stored["limit_m"]))
                worst["ratio"] = max(
                    worst["ratio"], relative(median / limit, stored["difference_over_limit"])
                )
                within = median <= limit
                if within != stored["within_limit"]:
                    wrong.append(f"{label}/{cell}: within the limit {within} here")
                entry = cells.setdefault(cell, {"fail": [], "largest": 0.0})
                entry["largest"] = max(entry["largest"], median / limit)
                if not within:
                    entry["fail"].append(label)
                    fail.append(label)

    concerned = sorted(cell for cell, entry in cells.items() if entry["fail"])
    if concerned != sorted(artifact["cells_concerned"]):
        wrong.append(f"cells concerned: {concerned} against {artifact['cells_concerned']}")
    if sorted(set(fail)) != sorted(artifact["sets_that_fail"]):
        wrong.append(f"sets that fail: {sorted(set(fail))} against {artifact['sets_that_fail']}")
    for cell, entry in cells.items():
        stored = artifact["cells"][cell]
        if entry["fail"] != stored["sets_that_fail"] or bool(entry["fail"]) != stored["concerned"]:
            wrong.append(f"{cell}: sets that fail {entry['fail']} here")
        worst["ratio"] = max(
            worst["ratio"], relative(entry["largest"], stored["largest_difference_over_limit"])
        )
    if len(cells) != len(artifact["cells"]):
        wrong.append(f"{len(cells)} cells here, {len(artifact['cells'])} in the artifact")

    print(f"sets: {len(mine)}; direct runs: {len(mine) * len(artifact['test_seeds'])}")
    print(f"numbers per run compared: {numbers}; cells: {len(cells)}")
    print("largest deviation (constants of the sets in the box, absolute):", worst["unit"])
    for key in ("run", "median", "largest", "limit", "ratio"):
        print(f"largest relative deviation, {key}: {worst[key]:.3g}")
    print("sets that fail:", sorted(set(fail)))
    print("cells concerned:", concerned)
    print("largest number over its limit:", max(entry["largest"] for entry in cells.values()))
    beyond = [key for key, value in worst.items() if value > TOLERANCE]
    if wrong or beyond:
        print("DIFFERENCES:", wrong, "beyond the tolerance:", beyond)
        raise SystemExit(1)
    print("agrees with the artifact")


if __name__ == "__main__":
    main()
