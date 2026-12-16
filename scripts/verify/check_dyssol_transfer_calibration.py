r"""Transfer study: the calibrations of arm E checked by a search over a grid of the box.

Design: ``docs/NN_dyssol_sprgran_transfer.md``, section 6 and settings 39 and 40 of section 17.
Arm E is calibrated by a bounded least-squares solver from nine starts. This script recomputes
the objective of every calibration of the training artifact of arms E and F in another way and
searches it on a regular grid of the box:

* The observations of the plant runs and the response surfaces come from the package (the runs
  of the data stage and of the star design, a run that failed twice from its replacement);
  the residuals are stacked here, not by ``transfer_surface.calibrate``.
* With the residual ``r(x) = c + sum_j (b_j x_j + q_j x_j^2)`` the cost ``0.5 |r(x)|^2`` is the
  quadratic form ``0.5 v' G v`` of ``v = (1, x_1, x_2, x_3, x_1^2, x_2^2, x_3^2)`` with the 7 x 7
  matrix ``G`` of the inner products of ``c``, ``b_j`` and ``q_j``. It is evaluated on
  ``--points`` values per constant (default 101: steps of 0.02 in the coordinates of the box).

Per calibration: the cost of the stored constants by this route against the stored cost, the
lowest cost on the grid against the stored cost (a solver that found the minimum within the box
is not above any grid point), and the distance between the grid point of the lowest cost and
the stored constants. Writes ``artifacts/runs/<name>.json``. No Dyssol run, no fit of a network.

The artifact of the stage ``training-efg`` (addendum Phase C, section 30 of the design document)
is checked the same way: arm E_g is calibrated on the size samples alone, so the residuals of
the measured signals and of the product flow are left out of the inner products (the units of
the artifact name what was observed, ``calibrated_on``). Per calibration the check also reports
how far the cost rises along each constant when the two others are held at the stored values
(largest rise over the grid of the box, relative to the stored cost): a constant along which
the cost hardly rises is not determined by the observations.

    tools/run_here.sh scripts/verify/check_dyssol_transfer_calibration.py --training-ef <e> \
        --name <n>
"""

from __future__ import annotations

import argparse
import gzip
import itertools
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _common import (
    NO_HEAT_NETWORK,
    RUNS_DIR,
    provenance,
    require_clean_tree,
    write_artifact,
)

from twinlink_ml.dyssol_dynamic.transfer_plant import (
    INLINE_TARGETS,
    SIZE_TARGETS,
    exact_view,
    plant_view,
)
from twinlink_ml.dyssol_dynamic.transfer_surface import (
    PlanSurface,
    observations,
    plan_surface,
    star_plan_runs,
)

BASIS = 7


def read(name: str) -> dict[str, Any]:
    for suffix in (".json.gz", ".json"):
        path = RUNS_DIR / f"{name}{suffix}"
        if path.exists():
            if suffix == ".json.gz":
                with gzip.open(path, "rt", encoding="utf-8") as handle:
                    return json.load(handle)
            return json.loads(path.read_text(encoding="utf-8"))
    raise SystemExit(f"no artifact {name}")


def grid_1s(folder: Path, run: str) -> dict[str, np.ndarray]:
    with np.load(folder / run / "grid_1s.npz") as file:
        return {name: file[name] for name in file.files}


def sampling_of(cell: str) -> tuple[float, float]:
    """Sampling interval in s and sampling error of a cell key ``<plant>/<m>min/<p>%``."""
    _plant, interval, error = cell.split("/")
    if not interval.endswith("min") or not error.endswith("%"):
        raise ValueError(f"{cell!r} is not the key of a cell")
    return 60.0 * float(interval[:-3]), float(error[:-1]) / 100.0


def gram(surfaces: list[PlanSurface], observed: list[Any], with_inline: bool = True) -> np.ndarray:
    """Inner products of ``c - y``, ``b_j`` and ``q_j`` over the scaled residuals of the runs.

    ``with_inline``: whether the measured signals and the product flow are observed (arm E);
    without them the size samples alone (arm E_g).
    """
    total = np.zeros((BASIS, BASIS))
    for surface, obs in zip(surfaces, observed, strict=True):
        parts = [(surface.sizes, obs.sample_steps, obs.sizes, obs.size_scale)]
        if with_inline:
            parts.append((surface.inline, obs.inline_steps, obs.inline, obs.inline_scale))
        for part, steps, values, scale in parts:
            rows = np.stack(
                [
                    ((part.centre[steps] - values) / scale).ravel(),
                    *((part.linear[j][steps] / scale).ravel() for j in range(3)),
                    *((part.quadratic[j][steps] / scale).ravel() for j in range(3)),
                ]
            )
            total += rows @ rows.T
    return total


def basis(points: np.ndarray) -> np.ndarray:
    """``(1, x, x^2)`` for points of shape (N, 3)."""
    return np.concatenate([np.ones((points.shape[0], 1)), points, points**2], axis=1)


def cost(matrix: np.ndarray, points: np.ndarray) -> np.ndarray:
    v = basis(points)
    return 0.5 * np.einsum("ni,ij,nj->n", v, matrix, v)


def rise_along_each_constant(
    matrix: np.ndarray, stored: list[float], axis: np.ndarray
) -> list[float]:
    """Largest rise of the cost over the grid of one constant, the two others at the stored values.

    Relative to the cost at the stored constants, per constant.
    """
    at_stored = float(cost(matrix, np.asarray([stored]))[0])
    out = []
    for position in range(3):
        line = np.tile(np.asarray(stored, dtype=float), (axis.size, 1))
        line[:, position] = axis
        out.append(float((cost(matrix, line).max() - at_stored) / at_stored))
    return out


def observed_quantities(training_ef: dict[str, Any]) -> tuple[str, ...]:
    """What the calibrations of the artifact observe: everything (arm E) or the sizes (E_g)."""
    found = {
        tuple(unit.get("calibrated_on") or (*SIZE_TARGETS, *INLINE_TARGETS))
        for unit in training_ef["units"].values()
    }
    if len(found) != 1:
        raise SystemExit(f"the units of the artifact observe different quantities: {found}")
    (names,) = found
    if set(names) not in ({*SIZE_TARGETS, *INLINE_TARGETS}, set(SIZE_TARGETS)):
        raise SystemExit(f"the check knows all quantities or the sizes alone, not {names}")
    return names


def check(training_ef: dict[str, Any], points: int) -> dict[str, Any]:
    data = Path(training_ef["data_folder"])
    design = Path(training_ef["design_folder"])
    replaced = training_ef.get("design_replacements") or {}
    quantities = observed_quantities(training_ef)
    with_inline = set(quantities) != set(SIZE_TARGETS)
    axis = np.linspace(-1.0, 1.0, points)
    box = np.array(list(itertools.product(axis, repeat=3)))
    surfaces: dict[str, PlanSurface] = {}
    views: dict[tuple[str, int], Any] = {}
    records: dict[str, Any] = {}
    for key, unit in sorted(training_ef["units"].items()):
        seed = int(unit["seed"])
        interval_s, error = sampling_of(unit["cell"])
        runs = list(unit["plant_runs"])
        for run in runs:
            run_seed = int(run.rsplit("_", 1)[1])
            plan = f"star_calibration_{run_seed}"
            if plan not in surfaces:
                names, at = star_plan_runs(plan, replaced)
                surfaces[plan] = plan_surface(
                    {point: exact_view(grid_1s(design, name)) for point, name in names.items()},
                    at,
                )
            if (run, seed) not in views:
                views[run, seed] = plant_view(grid_1s(data, run), seed, run_seed)
        for n, stored in unit["calibration"].items():
            chosen = runs[: int(n)]
            observed = [
                observations(
                    views[run, seed],
                    views[run, seed].samples(interval_s, error),
                    error,
                    unit["product_scale"],
                )
                for run in chosen
            ]
            planes = [surfaces[f"star_calibration_{run.rsplit('_', 1)[1]}"] for run in chosen]
            matrix = gram(planes, observed, with_inline)
            at_stored = float(cost(matrix, np.asarray([stored["unit"]]))[0])
            on_grid = cost(matrix, box)
            best = int(np.argmin(on_grid))
            records[f"{key}/n{n}"] = {
                "cost_stored": stored["cost"],
                "cost_of_stored_constants_recomputed": at_stored,
                "lowest_cost_on_grid": float(on_grid[best]),
                "grid_point": box[best].tolist(),
                "stored_point": stored["unit"],
                "largest_distance": float(np.abs(box[best] - np.asarray(stored["unit"])).max()),
                "rise_of_cost_along_each_constant": rise_along_each_constant(
                    matrix, stored["unit"], axis
                ),
            }
    relative = [
        abs(r["cost_of_stored_constants_recomputed"] - r["cost_stored"]) / r["cost_stored"]
        for r in records.values()
    ]
    below = [
        (r["cost_stored"] - r["lowest_cost_on_grid"]) / r["cost_stored"] for r in records.values()
    ]
    distance = [r["largest_distance"] for r in records.values()]
    rise = np.asarray([r["rise_of_cost_along_each_constant"] for r in records.values()])
    return {
        "points_per_constant": points,
        "grid_step": float(axis[1] - axis[0]),
        "calibrations": len(records),
        "inline_targets": list(INLINE_TARGETS),
        "observed_quantities": list(quantities),
        "rise_of_cost_along_each_constant": {
            "median": np.median(rise, axis=0).tolist(),
            "min": rise.min(axis=0).tolist(),
            "max": rise.max(axis=0).tolist(),
        },
        "largest_relative_deviation_of_the_stored_cost": max(relative),
        "largest_share_by_which_a_grid_point_lies_below_the_stored_cost": max(below),
        "calibrations_with_a_grid_point_below_the_stored_cost": sum(b > 1e-9 for b in below),
        "largest_distance_grid_minimum_to_stored_constants": max(distance),
        "calibrations_further_than_one_grid_step": sum(
            d > float(axis[1] - axis[0]) * (1.0 + 1e-9) for d in distance
        ),
        "records": records,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--training-ef", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--points", type=int, default=101)
    args = parser.parse_args()
    require_clean_tree()
    training_ef = read(args.training_ef)
    stages = ("training-ef", "training-efg")
    if training_ef["dry_run"] or training_ef["probe"] or training_ef["stage"] not in stages:
        raise SystemExit("the artifact is not that of a full training-ef or training-efg stage")
    payload = {
        "_provenance": provenance(NO_HEAT_NETWORK, ignore_paths=[RUNS_DIR / f"{args.name}.json"]),
        "training_ef_artifact": args.training_ef,
        **check(training_ef, args.points),
    }
    write_artifact(args.name, payload)
    shown = {k: v for k, v in payload.items() if k not in ("records", "_provenance")}
    print(json.dumps(shown, indent=1))


if __name__ == "__main__":
    main()
