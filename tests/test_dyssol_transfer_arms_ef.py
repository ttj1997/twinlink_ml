"""Transfer study: arms E and F of one cell on synthetic runs (tiny networks, a few epochs)."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("torch")

from test_dyssol_transfer_data import pool
from test_dyssol_transfer_surface import PRODUCT_SCALE, TRUE, plant_run, star_surface
from twinlink_ml.dyssol_dynamic.transfer_arms import INLINE, SIZES, TrainingSettings, yardsticks
from twinlink_ml.dyssol_dynamic.transfer_arms_ef import (
    DESIGN,
    E0_UNIT,
    SIZES_ONLY,
    Variant,
    _f_errors,
    arm_e,
    calibration,
    e_errors,
    evaluate_cell_ef,
    residual_cell,
    surface_values,
)
from twinlink_ml.dyssol_dynamic.transfer_data import CellData, cell_data, size_loss_steps
from twinlink_ml.dyssol_dynamic.transfer_plant import (
    EXHAUST_SENSORS,
    INLINE_TARGETS,
    SIZE_TARGETS,
    inline_origins,
)
from twinlink_ml.dyssol_dynamic.transfer_surface import OBSERVED, PlanSurface

SETTINGS = TrainingSettings(max_epochs=2, patience=1, device="cpu")
CALIBRATION_SEEDS = range(5000, 5008)
TEST_SEEDS = range(6000, 6003)


def star_cell(
    interval_s: float = 1800.0, error: float = 0.02, seed: int = 1
) -> tuple[CellData, dict[str, PlanSurface]]:
    """A cell whose plant is the synthetic unit at ``TRUE``, and the surfaces of its plans."""
    pools = {
        "s_training": pool("s_training", range(1000, 1004), seed=None),
        "s_validation": pool("s_validation", range(4000, 4002), seed=None),
        "calibration": [
            plant_run(f"p_large_calibration_{s}", s, "training", TRUE, seed)
            for s in CALIBRATION_SEEDS
        ],
        "test": [plant_run(f"p_large_test_{s}", s, "slow", TRUE, seed) for s in TEST_SEEDS],
    }
    surfaces = {
        **{f"p_large_calibration_{s}": star_surface(s, "training") for s in CALIBRATION_SEEDS},
        **{f"p_large_test_{s}": star_surface(s, "slow") for s in TEST_SEEDS},
    }
    return cell_data(pools, interval_s, error, seed=seed), surfaces


CELL = star_cell()


def test_arm_e_finds_the_plant_and_predicts_its_test_runs() -> None:
    data, surfaces = CELL
    fit = calibration(data, surfaces, 2, PRODUCT_SCALE)
    assert fit.unit == pytest.approx(TRUE, abs=0.02)
    again, errors = arm_e(data, surfaces, 2, PRODUCT_SCALE)
    assert again == fit
    assert set(errors) == {"sizes/E", "sizes/E_free", "inline/E"}
    sticks = yardsticks(data)
    d50 = errors["sizes/E"]["bed_d50_m"]["2h_true"]
    assert len(d50["runs"]) == len(TEST_SEEDS)
    assert d50["median"] < float(np.median(sticks["bed_d50_m"]["persistence"]))
    # the surface itself is closer to the truth than a prediction that starts from a noisy sample
    free = errors["sizes/E_free"]["bed_d50_m"]["2h_true"]["median"]
    assert free < 0.2 * d50["median"]
    for name in INLINE_TARGETS:
        true = errors["inline/E"][name]["true"]["median"]
        assert true < float(np.median(sticks[name]["persistence"]))
    temperature = errors["inline/E"]["exhaust_temperature_kelvin"]
    assert temperature["true"]["median"] < EXHAUST_SENSORS["exhaust_temperature_kelvin"].noise_sd
    # the simulation with the constants of S is further off
    uncalibrated = e_errors(data, surfaces, E0_UNIT, "E0")
    assert set(uncalibrated) == {"sizes/E0", "sizes/E0_free", "inline/E0"}
    assert uncalibrated["sizes/E0_free"]["bed_d50_m"]["2h_true"]["median"] > 10.0 * free
    assert (
        uncalibrated["inline/E0"]["exhaust_temperature_kelvin"]["true"]["median"]
        > 10.0 * temperature["true"]["median"]
    )


def test_the_residual_cell_replaces_the_targets_of_the_plant_runs_only() -> None:
    data, surfaces = CELL
    runs = (*data.plant_runs(2), *data.roles["test"])
    e_sizes, e_inline = surface_values(surfaces, runs, TRUE)
    residual = residual_cell(data, e_sizes, e_inline)
    first = int(data.sizes.metadata["first_grid_index"])
    for row, run_id in enumerate(data.sizes.run_id):
        same = np.array_equal(residual.sizes.outputs[row], data.sizes.outputs[row])
        assert same == (run_id not in runs)
        # the channels that are inputs of the history only stay as they are
        assert np.array_equal(residual.sizes.outputs[row, :, 3:], data.sizes.outputs[row, :, 3:])
        assert np.array_equal(
            residual.sizes.measurements[row, :, 3:], data.sizes.measurements[row, :, 3:]
        )
        assert np.array_equal(
            residual.inline.measurements[row, :, 3:], data.inline.measurements[row, :, 3:]
        )
    run_id = data.roles["test"][0]
    row = data.sizes.run_id.index(run_id)
    run = data.runs[run_id]
    # the surface at the constants of the plant is the plant: the true residual vanishes
    assert np.abs(residual.sizes.outputs[row, :, :3]).max() < 1e-15
    assert np.abs(residual.inline.outputs[row, :, :3]).max() < 1e-12
    # what the network sees: the error of the held sample and that of the sensors
    samples = run.samples(data.interval_s, data.error)
    noise = samples.sampled - samples.true
    held = residual.sizes.measurements[row, :, :3]
    step = round(data.interval_s / 25.0)
    assert held[step - first] == pytest.approx(noise[1], abs=1e-15)
    assert held[step - first + 5] == pytest.approx(noise[1], abs=1e-15)
    assert held[2 * step - first] == pytest.approx(noise[2], abs=1e-15)
    measured = np.column_stack(
        [run.view.inline[n].measured - run.view.inline[n].true for n in INLINE_TARGETS]
    )
    inline_first = int(data.inline.metadata["first_grid_index"])
    assert residual.inline.measurements[row, :, :3] == pytest.approx(
        measured[inline_first:], abs=1e-12
    )
    with pytest.raises(ValueError, match="same runs in both tasks"):
        residual_cell(data, e_sizes, {})


def test_arm_f_with_no_residual_predicted_is_the_surface() -> None:
    data, surfaces = CELL
    runs = data.roles["test"]
    x = (0.1, 0.2, -0.3)
    e_sizes, e_inline = surface_values(surfaces, runs, x)
    reference = e_errors(data, surfaces, x, "E")
    anchors = data.runs[runs[0]].samples(data.interval_s, data.error).anchors().size
    sizes = _f_errors(data, SIZES, np.zeros((len(runs) * anchors, 288, 3)), e_sizes, e_inline)
    for name in SIZE_TARGETS:
        for metric in ("2h_true", "next_true", "2h_sampled"):
            assert sizes[name][metric]["runs"] == pytest.approx(
                reference["sizes/E_free"][name][metric]["runs"]
            )
    origins = inline_origins(1153).size
    inline = _f_errors(data, INLINE, np.zeros((len(runs) * origins, 36, 3)), e_sizes, e_inline)
    for name in INLINE_TARGETS:
        assert inline[name]["true"]["runs"] == pytest.approx(
            reference["inline/E"][name]["true"]["runs"]
        )
    # a residual that is predicted is added at the samples of the horizon
    shifted = np.zeros((len(runs) * anchors, 288, 3))
    shifted[:, np.asarray(size_loss_steps(data.interval_s)) - 1, :] = 1e-6
    moved = _f_errors(data, SIZES, shifted, e_sizes, e_inline)
    assert moved["bed_d50_m"]["2h_true"]["median"] != pytest.approx(
        sizes["bed_d50_m"]["2h_true"]["median"]
    )


def test_arms_e_and_f_of_a_cell_are_scored_on_the_test_pool() -> None:
    data, surfaces = star_cell(3600.0)
    epochs = {(task, "gru"): 1 for task in (SIZES, INLINE)}
    record = evaluate_cell_ef(
        data, surfaces, epochs, SETTINGS, PRODUCT_SCALE, sizes=(1, 2), networks=("gru",)
    )
    expected = (
        {f"sizes/{label}/n{n}" for label in ("E", "E_free", "F_gru") for n in (1, 2)}
        | {f"inline/{label}/n{n}" for label in ("E", "F_gru") for n in (1, 2)}
        | {"sizes/E0/n0", "sizes/E0_free/n0", "inline/E0/n0"}
    )
    assert set(record["results"]) == expected
    for key, entry in record["results"].items():
        targets = SIZE_TARGETS if key.startswith(SIZES) else INLINE_TARGETS
        metric = "2h_true" if key.startswith(SIZES) else "true"
        for name in targets:
            assert np.isfinite(entry[name][metric]["median"]) and entry[name][metric]["median"] > 0
            assert len(entry[name][metric]["runs"]) == len(TEST_SEEDS)
    trained = record["results"]["sizes/F_gru/n2"]["training"]
    assert trained["epochs"] == dict.fromkeys(SIZE_TARGETS, 1) and trained["windows"] == 2 * 6
    assert set(record["calibration"]) == {"1", "2"}
    fit = record["calibration"]["2"]
    assert fit["unit"] == pytest.approx(TRUE, abs=0.05) and fit["at_bound"] == [False] * 3
    assert set(fit["constants"]) == {
        "overspray",
        "elutriation_share_per_s",
        "heat_loss_gas_w_per_m2_k",
    }
    assert record["plant_runs"] == list(data.roles["calibration"]) and record["seed"] == 1
    assert record["epochs_f"] == {"sizes/gru": 1, "inline/gru": 1}
    assert record["product_scale"] == PRODUCT_SCALE
    # arm E alone needs no network
    only_e = evaluate_cell_ef(data, surfaces, {}, SETTINGS, PRODUCT_SCALE, sizes=(4,), arms=("E",))
    assert set(only_e["results"]) == {
        "sizes/E/n4",
        "sizes/E_free/n4",
        "inline/E/n4",
        "sizes/E0/n0",
        "sizes/E0_free/n0",
        "inline/E0/n0",
    }
    with pytest.raises(ValueError, match="unknown arms"):
        evaluate_cell_ef(data, surfaces, epochs, SETTINGS, PRODUCT_SCALE, arms=("G",))
    with pytest.raises(ValueError, match="no surface for the runs"):
        evaluate_cell_ef(data, {}, epochs, SETTINGS, PRODUCT_SCALE)


def test_arms_e_g_and_f_g_are_built_on_a_calibration_on_the_sizes_alone() -> None:
    """Addendum Phase C: the same cell, the calibration observes the size samples alone."""
    assert (DESIGN.e, DESIGN.f, DESIGN.quantities, DESIGN.uncalibrated) == (
        "E",
        "F",
        OBSERVED,
        True,
    )
    assert Variant("E_g", "F_g", SIZE_TARGETS, False) == SIZES_ONLY
    data, surfaces = star_cell(3600.0)
    epochs = {(task, "gru"): 1 for task in (SIZES, INLINE)}
    record = evaluate_cell_ef(
        data,
        surfaces,
        epochs,
        SETTINGS,
        PRODUCT_SCALE,
        sizes=(2,),
        networks=("gru",),
        variant=SIZES_ONLY,
    )
    # the labels of the addendum; the uncalibrated simulation is not scored again
    assert set(record["results"]) == {
        "sizes/E_g/n2",
        "sizes/E_g_free/n2",
        "inline/E_g/n2",
        "sizes/F_g_gru/n2",
        "inline/F_g_gru/n2",
    }
    assert record["calibrated_on"] == list(SIZE_TARGETS)
    fit = record["calibration"]["2"]
    assert tuple(fit["cost_by_target"]) == SIZE_TARGETS and fit["residuals"] == 2 * 8 * 3
    assert fit == calibration(data, surfaces, 2, PRODUCT_SCALE, SIZE_TARGETS).record()
    # the scale of the product flow has no effect on E_g
    other, errors = arm_e(data, surfaces, 2, 10.0 * PRODUCT_SCALE, SIZES_ONLY)
    assert list(other.unit) == fit["unit"]
    assert set(errors) == {"sizes/E_g", "sizes/E_g_free", "inline/E_g"}
    d50 = record["results"]["sizes/E_g/n2"]["bed_d50_m"]["2h_true"]
    assert d50 == errors["sizes/E_g"]["bed_d50_m"]["2h_true"]
    assert d50["median"] < float(np.median(yardsticks(data)["bed_d50_m"]["persistence"]))
    trained = record["results"]["sizes/F_g_gru/n2"]["training"]
    assert trained["epochs"] == dict.fromkeys(SIZE_TARGETS, 1) and trained["windows"] == 2 * 6
    # arm E of the design is another calibration and keeps its labels and its record
    design = evaluate_cell_ef(data, surfaces, {}, SETTINGS, PRODUCT_SCALE, sizes=(2,), arms=("E",))
    assert design["calibrated_on"] == list(OBSERVED)
    assert design["calibration"]["2"]["unit"] != fit["unit"]
    assert tuple(design["calibration"]["2"]["cost_by_target"]) == OBSERVED
    assert "sizes/E0/n0" in design["results"] and "sizes/E/n2" in design["results"]
