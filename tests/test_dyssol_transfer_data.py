"""Transfer study: the runs of a cell behind the data interface of the sequence models."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from twinlink_ml.data.splits import SplitName
from twinlink_ml.data.windows import HISTORY_ONLY_SUFFIX, TrajectoryWindowDataset
from twinlink_ml.dyssol_dynamic.spray_transfer import transfer_plan
from twinlink_ml.dyssol_dynamic.transfer_data import (
    ACTION_NAMES,
    AGE,
    HISTORY_INPUTS,
    HISTORY_STEPS,
    PRESET_EXCEPTIONS,
    ROLES,
    SIZE_HORIZON_STEPS,
    CellData,
    RunData,
    calibration_order,
    cell_data,
    interval_steps,
    run_data,
    size_loss_steps,
)
from twinlink_ml.dyssol_dynamic.transfer_plant import (
    INLINE_TARGETS,
    SIZE_TARGETS,
    inline_origins,
)

EIGHT_HOURS = 28800


def grid_1s(seed: int, form: str = "training", rate_um_per_h: float = 38.0) -> dict:
    """A run of 8 h on the 1 s grid: the plan as applied, sizes growing with the spray rate."""
    time = np.arange(EIGHT_HOURS + 1, dtype=float)
    plan = transfer_plan(form, seed, float(EIGHT_HOURS))
    grid = {"time_s": time, **{name: plan.applied(name, time) for name in ACTION_NAMES}}
    growth = rate_um_per_h * 1e-6 / 3600.0 * time * (1.0 + 0.01 * (seed % 7))
    grid.update(
        bed_d10_m=334e-6 + growth,
        bed_d50_m=400e-6 + growth,
        bed_d90_m=466e-6 + growth,
        exhaust_temperature_kelvin=grid["gas_temperature_kelvin"] - 40.0,
        exhaust_humidity_kg_per_kg=0.02 + 20.0 * grid["spray_rate_kg_per_s"],
        product_solids_kg_per_s=0.3 * grid["spray_rate_kg_per_s"],
    )
    return grid


def pool(prefix: str, seeds: range, *, seed: int | None, form: str = "training") -> list[RunData]:
    return [
        run_data(
            f"{prefix}_{s}", grid_1s(s, form), transfer_plan(form, s, float(EIGHT_HOURS)),
            seed=seed, run_seed=s,
        )
        for s in seeds
    ]  # fmt: skip


def cell(interval_s: float = 900.0, error: float = 0.02, seed: int = 1) -> CellData:
    pools = {
        "s_training": pool("s_training", range(1000, 1004), seed=None),
        "s_validation": pool("s_validation", range(4000, 4002), seed=None),
        "calibration": pool("p_large_calibration", range(5000, 5008), seed=seed),
        "test": pool("p_large_test", range(6000, 6003), seed=seed, form="slow"),
    }
    return cell_data(pools, interval_s, error, seed=seed)


def test_a_simulation_run_is_exact_and_a_plant_run_carries_the_noise_of_its_seed() -> None:
    plan = transfer_plan("training", 5000, float(EIGHT_HOURS))
    grid = grid_1s(5000)
    exact = run_data("s", grid, plan, seed=None)
    plant = run_data("p", grid, plan, seed=1, run_seed=5000)
    other = run_data("p", grid, plan, seed=2, run_seed=5000)
    assert exact.time_s.size == 1153 and exact.applied.shape == (1153, 3)
    assert np.allclose(exact.applied, exact.planned, rtol=0.0, atol=1e-12)
    temperature = "exhaust_temperature_kelvin"
    assert np.array_equal(
        exact.view.inline[temperature].measured, exact.view.inline[temperature].true
    )
    assert not np.array_equal(
        plant.view.inline[temperature].measured, plant.view.inline[temperature].true
    )
    assert not np.array_equal(
        plant.view.inline[temperature].measured, other.view.inline[temperature].measured
    )
    samples = exact.samples(1800.0, 0.02)
    assert np.array_equal(samples.sampled, samples.true)
    noisy = plant.samples(1800.0, 0.02)
    assert not np.array_equal(noisy.sampled, noisy.true)
    with pytest.raises(ValueError, match="model grid"):
        run_data("s", {**grid, "time_s": 2.0 * grid["time_s"]}, plan, seed=None)


def test_the_steps_of_the_horizon_that_carry_a_sample() -> None:
    assert SIZE_HORIZON_STEPS == 288
    assert [interval_steps(i) for i in (900.0, 1800.0, 3600.0)] == [36, 72, 144]
    assert size_loss_steps(900.0) == (36, 72, 108, 144, 180, 216, 252, 288)
    assert size_loss_steps(1800.0) == (72, 144, 216, 288)
    assert size_loss_steps(3600.0) == (144, 288)
    with pytest.raises(ValueError, match="interval_s"):
        interval_steps(600.0)


def test_a_seed_permutes_the_calibration_pool_once() -> None:
    order = calibration_order(1, 8)
    assert sorted(order) == list(range(8)) and order == calibration_order(1, 8)
    assert order != calibration_order(2, 8)
    data = cell(seed=1)
    ids = data.roles["calibration"]
    assert ids == tuple(f"p_large_calibration_{5000 + i}" for i in order)
    assert data.plant_runs(2) == ids[:2] and data.plant_runs(4)[:2] == data.plant_runs(2)
    with pytest.raises(ValueError, match="between 1 and 8"):
        data.plant_runs(9)
    assert set(data.roles) == set(ROLES) and len(data.runs) == 17


@pytest.mark.parametrize("interval_s", [900.0, 1800.0, 3600.0])
def test_every_size_window_starts_at_a_sample_and_ends_two_hours_later(interval_s: float) -> None:
    data = cell(interval_s)
    window = data.size_window
    assert (window.history_length, window.horizon, window.stride) == (
        HISTORY_STEPS,
        288,
        interval_steps(interval_s),
    )
    assert window.future_actions == "planned" and window.target_names == SIZE_TARGETS
    assert window.history_input_names == HISTORY_INPUTS == (*INLINE_TARGETS, *SIZE_TARGETS)
    assert data.size_spec.window == dataclasses.replace(window, history_input_names=())
    split = data.split(data.plant_runs(2))
    train = TrajectoryWindowDataset.from_trajectory(data.sizes, split, SplitName.TRAIN, window)
    test = TrajectoryWindowDataset.from_trajectory(
        data.sizes, split, SplitName.TEST, window, scalers=train.scalers
    )
    history_names = tuple(name + HISTORY_ONLY_SUFFIX for name in HISTORY_INPUTS)
    assert test.exogenous_names == (*ACTION_NAMES, AGE, *history_names)
    batch = test.full_batch()
    # the measured signals are in the history and masked over the whole horizon
    measured = slice(len(ACTION_NAMES) + 1, len(test.exogenous_names))
    assert np.all(batch.future_exogenous[..., measured] == 0.0)
    assert np.all(np.abs(batch.history_inputs[..., measured]).sum(axis=(0, 1)) > 0.0)
    runs = data.roles["test"]
    per_run = batch.n_windows // len(runs)
    steps = np.asarray(size_loss_steps(interval_s)) - 1
    age_column = len(ACTION_NAMES)
    targets = slice(len(test.exogenous_names), None)
    for position, run_id in enumerate(runs):
        samples = data.runs[run_id].samples(interval_s, 0.02)
        anchors = samples.anchors()
        assert per_run == anchors.size
        rows = slice(position * per_run, (position + 1) * per_run)
        history = test.input_scaler.inverse(batch.history_inputs[rows])
        # the history ends at the sample the prediction starts from, of age 0
        assert history[:, -1, targets] == pytest.approx(samples.sampled[anchors], rel=1e-12)
        assert history[:, -1, age_column] == pytest.approx(0.0, abs=1e-6)
        # ... and carries the sensors and, a second time, the sample (all three quantiles)
        origins = np.searchsorted(data.runs[run_id].time_s, samples.time_s[anchors])
        view = data.runs[run_id].view
        for column, name in enumerate(INLINE_TARGETS, start=measured.start):
            assert history[:, -1, column] == pytest.approx(
                view.inline[name].measured[origins], rel=1e-12
            )
        held = slice(measured.start + len(INLINE_TARGETS), measured.stop)
        assert history[:, -1, held] == pytest.approx(samples.sampled[anchors], rel=1e-12)
        # before it the model sees the sample before, getting older
        assert history[:, -2, targets] == pytest.approx(samples.sampled[anchors - 1], rel=1e-12)
        assert history[:, -2, age_column] == pytest.approx(interval_s - 25.0)
        # the loss steps carry the samples to come, the last of them 2 h ahead
        future = test.target_scaler.inverse(batch.future_targets[rows])
        truth = test.target_scaler.inverse(batch.future_targets_truth[rows])
        for k, step in enumerate(steps, start=1):
            assert future[:, step] == pytest.approx(samples.sampled[anchors + k], rel=1e-12)
            assert truth[:, step] == pytest.approx(samples.true[anchors + k], rel=1e-12)
        assert truth[:, -1] == pytest.approx(
            samples.true[anchors + samples.horizon_samples], rel=1e-12
        )
    # the future inputs are the plan
    run = data.runs[runs[0]]
    first_origin = interval_steps(interval_s)
    future_inputs = test.input_scaler.select(range(3)).inverse(batch.future_exogenous[0, :, :3])
    assert future_inputs == pytest.approx(
        run.planned[first_origin + 1 : first_origin + 289], rel=1e-12
    )


def test_the_inline_windows_cover_every_origin_of_the_evaluated_part() -> None:
    data = cell()
    window = data.inline_window
    assert (window.history_length, window.horizon, window.stride) == (HISTORY_STEPS, 36, 8)
    assert window.target_names == INLINE_TARGETS and data.inline_test_window.stride == 1
    assert window.history_input_names == HISTORY_INPUTS
    assert data.inline_test_window == dataclasses.replace(window, stride=1)
    split = data.split(data.roles["s_training"], data.roles["s_validation"])
    train = TrajectoryWindowDataset.from_trajectory(data.inline, split, SplitName.TRAIN, window)
    test = TrajectoryWindowDataset.from_trajectory(
        data.inline, split, SplitName.TEST, data.inline_test_window, scalers=train.scalers
    )
    history_names = tuple(name + HISTORY_ONLY_SUFFIX for name in HISTORY_INPUTS)
    assert test.exogenous_names == (*ACTION_NAMES, AGE, *history_names)
    batch = test.full_batch()
    assert np.all(batch.future_exogenous[..., 4:] == 0.0)
    runs = data.roles["test"]
    origins = inline_origins(1153)
    assert batch.n_windows == len(runs) * origins.size
    view = data.runs[runs[1]].view
    rows = slice(origins.size, 2 * origins.size)
    history = test.input_scaler.inverse(batch.history_inputs[rows])
    truth = test.target_scaler.inverse(batch.future_targets_truth[rows])
    future = test.target_scaler.inverse(batch.future_targets[rows])
    offset = len(test.exogenous_names)
    for column, name in enumerate(INLINE_TARGETS):
        series = view.inline[name]
        assert history[:, -1, offset + column] == pytest.approx(series.measured[origins], rel=1e-12)
        assert history[:, -1, 4 + column] == pytest.approx(series.measured[origins], rel=1e-12)
        assert truth[:, 0, column] == pytest.approx(series.true[origins + 1], rel=1e-12)
        assert truth[:, -1, column] == pytest.approx(series.true[origins + 36], rel=1e-12)
        assert future[:, -1, column] == pytest.approx(series.measured[origins + 36], rel=1e-12)
    # the held sample and its age at the origin (15 min between samples, a sample at t = 0)
    samples = data.runs[runs[1]].samples(900.0, 0.02)
    last = origins // 36
    assert history[:, -1, 7:10] == pytest.approx(samples.sampled[last], rel=1e-12)
    assert history[:, -1, 3] == pytest.approx((origins % 36) * 25.0, abs=1e-6)

    # the ARX of arm A keeps the task of Befund 94: the three inputs, no measured channel
    arx = TrajectoryWindowDataset.from_trajectory(
        data.inline_arx, split, SplitName.TEST, data.arx_test_window, scalers=None
    )
    assert arx.exogenous_names == ACTION_NAMES and arx.n_windows == test.n_windows
    assert data.arx_window == data.inline_spec.window
    assert data.arx_window.history_input_names == ()
    assert np.array_equal(arx.full_batch().future_targets_truth[..., 0].shape, (test.n_windows, 36))


def test_the_spec_is_the_new_study_preset_and_the_guard_counts_nothing() -> None:
    data = cell()
    for spec in (data.size_spec, data.inline_spec):
        assert spec.is_new_study_preset and spec.constant_run_fraction == 0.0
        assert (spec.n_train_max, spec.n_val, spec.n_test) == (4, 2, 3)
    assert set(PRESET_EXCEPTIONS) == {
        "solid_fraction_process",
        "gas_velocity_cap",
        "measurement_noise",
        "master_seed",
    }
    assert all(entry["steps_off_plan"] == 0 for entry in data.guard.values())
    assert data.guard["test"]["total_steps"] == 3 * data.inline.n_steps
    with pytest.raises(ValueError, match="pools missing"):
        cell_data({"test": []}, 900.0, 0.02, seed=1)
