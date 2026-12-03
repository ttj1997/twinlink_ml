"""Plant path and yardsticks of the transfer study: sensor model, samples, threshold, gate."""

from __future__ import annotations

import math

import numpy as np
import pytest

from twinlink_ml.dyssol_dynamic.transfer_plant import (
    E_NOT_RUN,
    EXHAUST_SENSORS,
    INLINE_HORIZON_STEPS,
    READING_FINE_TUNED,
    READING_SIMPLE,
    Measured,
    SensorModel,
    SizeArx2,
    arx2_regressors,
    cell_yardsticks,
    closed_gap_threshold,
    first_order_lag,
    gate,
    held_samples,
    history_means,
    inline_error,
    inline_origins,
    inline_yardsticks,
    is_read,
    measure,
    sampling_draws,
    size_error,
    size_samples,
    size_yardsticks,
)

EIGHT_HOURS = 28800.0


def growing_bed(rate_um_per_h: float = 38.0) -> tuple[np.ndarray, np.ndarray]:
    """Model grid of 8 h and three quantiles that grow linearly from 334, 400 and 466 um."""
    time = np.arange(0.0, EIGHT_HOURS + 1.0, 25.0)
    start = np.array([334e-6, 400e-6, 466e-6])
    return time, start[None, :] + (rate_um_per_h * 1e-6 / 3600.0) * time[:, None]


# ----------------------------------------------------------------------------------------- sensor


def test_the_lag_follows_a_step_as_a_first_order_system() -> None:
    step = np.concatenate([np.zeros(1), np.ones(200)])
    lagged = first_order_lag(step, 1.0, 30.0)
    k = np.arange(1, 201)
    assert lagged[0] == 0.0
    assert lagged[1:] == pytest.approx(1.0 - np.exp(-k / 30.0))
    assert first_order_lag(step, 1.0, 0.0).tolist() == step.tolist()
    with pytest.raises(ValueError, match="negative"):
        SensorModel(-1.0, 0.1)


def test_the_sensor_lags_first_and_adds_the_same_noise_to_both_readings() -> None:
    true = 350.0 + 5.0 * np.sin(np.arange(3601) / 200.0)
    sensor = EXHAUST_SENSORS["exhaust_temperature_kelvin"]
    assert (sensor.lag_s, sensor.noise_sd) == (30.0, 0.2)
    assert EXHAUST_SENSORS["exhaust_humidity_kg_per_kg"] == SensorModel(60.0, 2.0e-4)
    seen = measure(true, sensor, np.random.default_rng(3))
    assert seen.true.tolist() == true[::25].tolist() and seen.true.size == 145
    lagged = first_order_lag(true, 1.0, 30.0)[::25]
    noise = seen.noise_only - seen.true
    assert seen.measured - lagged == pytest.approx(noise, abs=1e-12)
    assert noise.std() == pytest.approx(0.2, rel=0.25)
    quiet = measure(true, SensorModel(30.0, 0.0), np.random.default_rng(3))
    assert (
        quiet.measured == pytest.approx(lagged) and quiet.noise_only.tolist() == seen.true.tolist()
    )


# ---------------------------------------------------------------------------------------- samples


def test_samples_share_their_draws_between_intervals_and_error_levels() -> None:
    time, sizes = growing_bed()
    draws = sampling_draws(np.random.default_rng(5), EIGHT_HOURS)
    assert draws.shape == (33, 3)
    quarter = size_samples(time, sizes, 900.0, 0.02, draws)
    hour = size_samples(time, sizes, 3600.0, 0.02, draws)
    low = size_samples(time, sizes, 900.0, 0.01, draws)
    assert quarter.time_s.tolist() == [900.0 * k for k in range(33)]
    assert hour.time_s.tolist() == [3600.0 * k for k in range(9)]
    assert quarter.true[4] == pytest.approx(sizes[144])
    # a sample at a full hour is the same sample at both intervals
    assert hour.sampled == pytest.approx(quarter.sampled[::4])
    # the two error levels scale the same draws
    assert quarter.sampled / quarter.true - 1.0 == pytest.approx(0.02 * draws)
    assert (low.sampled / low.true - 1.0) * 2.0 == pytest.approx(
        quarter.sampled / quarter.true - 1.0
    )
    assert (quarter.horizon_samples, hour.horizon_samples) == (8, 2)
    assert (quarter.anchors().size, hour.anchors().size) == (24, 6)
    assert quarter.anchors()[0] == 1
    with pytest.raises(ValueError, match="interval_s"):
        size_samples(time, sizes, 600.0, 0.02, draws)
    with pytest.raises(ValueError, match="sample times"):
        size_samples(time[::7], sizes[::7], 900.0, 0.02, draws)


def test_a_model_sees_the_last_sample_and_its_age() -> None:
    time, sizes = growing_bed()
    samples = size_samples(
        time, sizes, 1800.0, 0.02, sampling_draws(np.random.default_rng(1), EIGHT_HOURS)
    )
    held, age = held_samples(samples, time)
    assert held[0] == pytest.approx(samples.sampled[0]) and age[0] == 0.0
    assert held[71] == pytest.approx(samples.sampled[0]) and age[71] == 1775.0
    assert held[72] == pytest.approx(samples.sampled[1]) and age[72] == 0.0
    assert held[-1] == pytest.approx(samples.sampled[-1]) and age.max() == 1775.0


# ------------------------------------------------------------------------------------- yardsticks


def test_floor_is_the_sampling_error_of_the_anchor_and_persistence_misses_the_growth() -> None:
    time, sizes = growing_bed(38.0)
    draws = sampling_draws(np.random.default_rng(9), EIGHT_HOURS)
    exact = size_samples(time, sizes, 1800.0, 0.0, draws)
    sticks = size_yardsticks(exact)
    assert sticks["floor"] == pytest.approx(0.0, abs=1e-15)
    assert sticks["persistence"] == pytest.approx(76e-6) and sticks["change_rms"] == pytest.approx(
        76e-6
    )
    noisy = size_samples(time, sizes, 1800.0, 0.02, draws)
    anchors = noisy.anchors()
    sticks = size_yardsticks(noisy)
    error = (noisy.sampled - noisy.true)[anchors]
    assert sticks["floor"] == pytest.approx(np.sqrt(np.mean(error**2, axis=0)))
    assert sticks["persistence"] == pytest.approx(np.sqrt(np.mean((error - 76e-6) ** 2, axis=0)))
    # the oracle itself has the floor as its error; a wrong shape is refused
    oracle = noisy.sampled[anchors] + 76e-6
    assert size_error(noisy, oracle) == pytest.approx(sticks["floor"])
    with pytest.raises(ValueError, match="does not match"):
        size_error(noisy, oracle[:-1])


def test_the_gap_closes_in_squares() -> None:
    # numbers of the pre-probe (section 15 of the design): floor 10.1 um, persistence 76.1 um
    assert closed_gap_threshold(10.1, 76.1) == pytest.approx(12.6, abs=0.05)
    assert closed_gap_threshold(5.1, 75.6) == pytest.approx(9.1, abs=0.05)
    # the admitted error in the change is a tenth of the change, whatever the floor
    for floor in (0.0, 5.0, 10.0):
        persistence = math.hypot(floor, 75.0)
        threshold = closed_gap_threshold(floor, persistence)
        assert math.sqrt(threshold**2 - floor**2) == pytest.approx(7.5)
    assert closed_gap_threshold(10.0, 8.0) == 10.0
    assert is_read(10.0, math.sqrt(2.0) * 10.0 + 1e-9) and not is_read(10.0, 14.0)


def test_inline_yardsticks_separate_the_lag_from_the_noise() -> None:
    steps = 400
    ramp = 350.0 + 0.01 * 25.0 * np.arange(steps)  # 0.01 K/s on the 25 s grid
    exact = Measured(ramp, ramp.copy(), ramp.copy())
    sticks = inline_yardsticks(exact)
    assert sticks["floor"] == pytest.approx(0.0, abs=1e-12) and sticks["floor_noise_only"] == 0.0
    j = np.arange(1, INLINE_HORIZON_STEPS + 1)
    assert sticks["persistence"] == pytest.approx(0.25 * math.sqrt(np.mean(j**2)))
    assert sticks["change_rms"] == pytest.approx(sticks["persistence"])
    # a lagged ramp trails by rate x lag: 0.3 K with 30 s; the noise adds in squares
    noise = 0.2 * np.random.default_rng(2).standard_normal(steps)
    seen = Measured(ramp, ramp - 0.3 + noise, ramp + noise)
    sticks = inline_yardsticks(seen)
    origins = inline_origins(steps)
    assert origins[0] == 36 and origins[-1] == steps - 37
    assert sticks["floor_noise_only"] == pytest.approx(np.sqrt(np.mean(noise[origins] ** 2)))
    assert sticks["floor"] == pytest.approx(np.sqrt(np.mean((noise[origins] - 0.3) ** 2)))
    assert sticks["floor_noise_only"] < sticks["floor"] < sticks["persistence"]
    # the true future as a prediction has no error
    truth = ramp[origins[:, None] + j[None, :]]
    assert inline_error(ramp, truth) == 0.0
    with pytest.raises(ValueError, match="does not match"):
        inline_error(ramp, truth[:, :-1])


def test_the_number_of_a_cell_is_the_median_over_runs_then_seeds() -> None:
    values = np.array([[1.0, 2.0, 9.0], [4.0, 5.0, 6.0], [7.0, 8.0, 30.0]])
    assert cell_yardsticks(values) == 5.0
    with pytest.raises(ValueError, match="per seed"):
        cell_yardsticks(values[0])


# ------------------------------------------------------------------------------------------- gate


def test_the_gate_closes_only_if_every_cell_is_met_at_two_runs() -> None:
    cells = {
        "P-small/15min/1%": {"arx": 1, "arx2": None, "D": 4},
        "P-large/60min/2%": {"arx": None, "arx2": 4, "D": 2},
        "P-large/15min/2%": {"arx": 2, "arx2": 8, "D": 0},
    }
    closed = gate(cells)
    assert closed["closed"] is True and closed["arms_e_and_f_run"] is False
    assert closed["cells"]["P-small/15min/1%"] == {
        "met_by": ["arx"],
        "reading": READING_SIMPLE,
        "mark": None,
    }
    assert closed["cells"]["P-large/60min/2%"] == {
        "met_by": ["D"],
        "reading": READING_FINE_TUNED,
        "mark": E_NOT_RUN,
    }
    assert closed["cells"]["P-large/15min/2%"]["met_by"] == ["arx", "D"]
    assert closed["cells"]["P-large/15min/2%"]["reading"] == READING_SIMPLE
    # the ARX with the measured channels (arm A2) counts like the ARX of arm A
    with_a2 = gate({**cells, "P-large/30min/1%": {"arx": None, "arx2": 2, "D": None}})
    assert with_a2["closed"] is True
    assert with_a2["cells"]["P-large/30min/1%"] == {
        "met_by": ["arx2"],
        "reading": READING_SIMPLE,
        "mark": None,
    }
    # one cell that needs four runs opens the gate for all
    opened = gate({**cells, "P-large/30min/2%": {"arx": 4, "arx2": 4, "D": None}})
    assert opened["closed"] is False and opened["arms_e_and_f_run"] is True
    assert all(entry["reading"] is None for entry in opened["cells"].values())
    assert gate({})["closed"] is False
    with pytest.raises(ValueError, match="missing"):
        gate({"x": {"arx": 1, "D": 1}})
    assert "E is not needed" in READING_SIMPLE and "is not tested" in READING_FINE_TUNED


# ---------------------------------------------------------------------------------------- arm A2


def test_the_history_means_of_arm_a2_end_at_the_anchor() -> None:
    time = 25.0 * np.arange(200)
    measured = np.column_stack([np.arange(200.0), 2.0 * np.arange(200.0)])
    means = history_means(time, measured, [25.0 * 31, 25.0 * 100], steps=32)
    # steps 0 to 31 and 69 to 100: nothing after the time enters
    assert means[:, 0] == pytest.approx([15.5, 84.5]) and means[:, 1] == pytest.approx(
        [31.0, 169.0]
    )
    later = measured.copy()
    later[101:] += 1000.0
    assert np.array_equal(history_means(time, later, [25.0 * 100]), means[1:])
    with pytest.raises(ValueError, match="fewer than 32"):
        history_means(time, measured, [25.0 * 30])
    with pytest.raises(ValueError, match="not lie on the grid"):
        history_means(time, measured, [25.0 * 100 + 5.0])


def test_arm_a2_recovers_a_change_that_depends_on_a_measured_signal() -> None:
    rng = np.random.default_rng(3)
    regressors = np.column_stack(
        [rng.uniform(50.0, 150.0, 40), rng.normal(330.0, 5.0, 40), rng.normal(0.03, 0.004, 40)]
    )
    change = np.column_stack(
        [
            1e-6 + 2e-8 * regressors[:, 0] - 1e-4 * (regressors[:, 2] - 0.03),
            3e-8 * regressors[:, 0] + 1e-8 * (regressors[:, 1] - 330.0),
        ]
    )
    model = SizeArx2.fit(change, regressors)
    assert model.determined and model.rank == 4 and model.anchors == 40
    sampled = np.full((5, 2), 4e-4)
    assert model.predict(sampled, regressors[:5]) == pytest.approx(sampled + change[:5], rel=1e-9)
    # a regressor without spread drops out; fewer anchors than coefficients: minimum norm
    flat = regressors.copy()
    flat[:, 1] = 330.0
    assert np.all(SizeArx2.fit(change, flat).coefficients[1] == 0.0)
    few = SizeArx2.fit(change[:3], regressors[:3])
    assert not few.determined and few.rank == 3
    assert few.predict(sampled[:3], regressors[:3]) == pytest.approx(
        sampled[:3] + change[:3], rel=1e-9
    )
    with pytest.raises(ValueError, match="per anchor"):
        SizeArx2.fit(change, regressors[:-1])


def test_the_regressors_of_arm_a2_at_the_anchors_of_a_run() -> None:
    time = 25.0 * np.arange(1153)
    sizes = 4e-4 + 1e-9 * time[:, None] * np.ones((1, 3))
    samples = size_samples(
        time, sizes, 3600.0, 0.02, sampling_draws(np.random.default_rng(1), 28800.0)
    )
    rate = np.full(time.size, 0.01)
    measured = np.column_stack([time, np.ones_like(time), np.zeros_like(time)])
    rows = arx2_regressors(samples, time, rate, measured)
    anchors = samples.anchors()
    assert rows.shape == (anchors.size, 4)
    assert rows[:, 0] == pytest.approx(0.01 * 7200.0)
    # mean of the time over the 32 steps that end at the anchor
    assert rows[:, 1] == pytest.approx(samples.time_s[anchors] - 25.0 * 15.5)
    assert np.all(rows[:, 2] == 1.0) and np.all(rows[:, 3] == 0.0)
