"""Transfer study: the check of the calibrations of arm E by a search over a grid of the box."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS / "verify"))

import check_dyssol_transfer_calibration as script  # noqa: E402

from test_dyssol_transfer_surface import PRODUCT_SCALE, TRUE, star_grid, star_surface  # noqa: E402
from twinlink_ml.dyssol_dynamic.spray_transfer import star_points  # noqa: E402
from twinlink_ml.dyssol_dynamic.transfer_plant import plant_view  # noqa: E402
from twinlink_ml.dyssol_dynamic.transfer_surface import (  # noqa: E402
    calibrate_views,
    to_unit,
)

SEEDS = (5000, 5001, 5002)
SEED = 1
INTERVAL_S = 1800.0
ERROR = 0.02


def artifact(tmp_path: Path) -> dict:
    """Folders of a data stage and of a star design on synthetic runs, and their record."""
    data, design = tmp_path / "data", tmp_path / "design"
    runs = [f"p_large_calibration_{s}" for s in SEEDS]
    for run, s in zip(runs, SEEDS, strict=True):
        (data / run).mkdir(parents=True)
        np.savez(data / run / "grid_1s.npz", **star_grid(s, "training", TRUE))
        for name, point in star_points().items():
            folder = design / f"star_calibration_{s}_{name}"
            folder.mkdir(parents=True)
            np.savez(folder / "grid_1s.npz", **star_grid(s, "training", to_unit(point)))
    calibration = {}
    for n in (1, 3):
        fit = calibrate_views(
            [plant_view(star_grid(s, "training", TRUE), SEED, s) for s in SEEDS[:n]],
            [star_surface(s, "training") for s in SEEDS[:n]],
            INTERVAL_S,
            ERROR,
            PRODUCT_SCALE,
        )
        calibration[str(n)] = fit.record()
    unit = {
        "cell": "P-large/30min/2%",
        "seed": SEED,
        "plant_runs": runs,
        "product_scale": PRODUCT_SCALE,
        "calibration": calibration,
    }
    return {"data_folder": str(data), "design_folder": str(design), "units": {"u": unit}}


def test_the_sampling_of_a_cell_key() -> None:
    assert script.sampling_of("P-large/30min/2%") == pytest.approx((1800.0, 0.02))
    assert script.sampling_of("P-small/120min/5%") == pytest.approx((7200.0, 0.05))
    with pytest.raises(ValueError, match="not the key"):
        script.sampling_of("P-large/1800/0.02")


def test_the_cost_is_reproduced_and_no_grid_point_lies_below_it(tmp_path: Path) -> None:
    training_ef = artifact(tmp_path)
    out = script.check(training_ef, points=21)
    assert out["calibrations"] == 2
    assert out["grid_step"] == pytest.approx(0.1)
    # the quadratic form of the stacked residuals is the cost the solver reports
    assert out["largest_relative_deviation_of_the_stored_cost"] < 1e-9
    assert out["calibrations_with_a_grid_point_below_the_stored_cost"] == 0
    assert out["largest_share_by_which_a_grid_point_lies_below_the_stored_cost"] <= 1e-9
    # the grid point of the lowest cost is a neighbour of the calibrated constants
    assert out["calibrations_further_than_one_grid_step"] == 0
    for record in out["records"].values():
        assert record["lowest_cost_on_grid"] >= record["cost_stored"] * (1.0 - 1e-9)


def test_a_calibration_off_the_minimum_is_found(tmp_path: Path) -> None:
    training_ef = artifact(tmp_path)
    stored = training_ef["units"]["u"]["calibration"]["3"]
    moved = [stored["unit"][0] - 0.5, stored["unit"][1], stored["unit"][2]]
    # a record that names constants away from the minimum, with the cost of that point
    surfaces = [star_surface(s, "training") for s in SEEDS]
    views = [plant_view(star_grid(s, "training", TRUE), SEED, s) for s in SEEDS]
    observed = [
        script.observations(v, v.samples(INTERVAL_S, ERROR), ERROR, PRODUCT_SCALE) for v in views
    ]
    cost = float(script.cost(script.gram(surfaces, observed), np.asarray([moved]))[0])
    stored.update(unit=moved, cost=cost)
    out = script.check(training_ef, points=21)
    assert out["calibrations_with_a_grid_point_below_the_stored_cost"] == 1
    assert out["calibrations_further_than_one_grid_step"] == 1
