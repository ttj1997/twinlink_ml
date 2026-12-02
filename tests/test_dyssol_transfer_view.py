"""Transfer study: a plant run as a seed sees it, thresholds of a cell, ARX of arm A."""

from __future__ import annotations

import numpy as np
import pytest

from twinlink_ml.dyssol_dynamic.transfer_plant import (
    INLINE_TARGETS,
    SIZE_TARGETS,
    SizeArx,
    arx_training_set,
    cell_thresholds,
    closed_gap_threshold,
    noise_rng,
    planned_spray_mass,
    plant_view,
    run_yardsticks,
    size_error,
)

EIGHT_HOURS = 28800


def grid_1s(rate_um_per_h: float = 38.0) -> dict[str, np.ndarray]:
    """A run of 8 h on the 1 s grid: sizes growing linearly, slowly moving inline signals."""
    time = np.arange(EIGHT_HOURS + 1, dtype=float)
    growth = rate_um_per_h * 1e-6 / 3600.0 * time
    return {
        "time_s": time,
        "bed_d10_m": 334e-6 + growth,
        "bed_d50_m": 400e-6 + growth,
        "bed_d90_m": 466e-6 + growth,
        "exhaust_temperature_kelvin": 330.0 + 5.0 * np.sin(time / 900.0),
        "exhaust_humidity_kg_per_kg": 0.02 + 0.004 * np.sin(time / 1500.0),
        "product_solids_kg_per_s": 1.0e-4 + 2.0e-5 * np.sin(time / 1200.0),
    }


def test_a_view_depends_on_the_seed_of_the_study_and_of_the_run() -> None:
    grid = grid_1s()
    view = plant_view(grid, seed=1, run_seed=6000)
    assert view.time_s.size == 1153 and view.sizes.shape == (1153, 3)
    assert view.draws.shape == (33, 3)
    assert set(view.inline) == set(INLINE_TARGETS)
    again = plant_view(grid, seed=1, run_seed=6000)
    assert np.array_equal(view.draws, again.draws)
    for other in (plant_view(grid, seed=2, run_seed=6000), plant_view(grid, seed=1, run_seed=6001)):
        assert not np.array_equal(view.draws, other.draws)
        assert not np.array_equal(
            view.inline["exhaust_temperature_kelvin"].measured,
            other.inline["exhaust_temperature_kelvin"].measured,
        )
    # the product flow is taken as weighed
    flow = view.inline["product_solids_kg_per_s"]
    assert np.array_equal(flow.true, flow.measured) and np.array_equal(flow.true, flow.noise_only)
    # the streams of the three kinds of noise differ
    first = noise_rng(1, 6000, "sampling").standard_normal(3)
    assert not np.allclose(
        first, noise_rng(1, 6000, "exhaust_temperature_kelvin").standard_normal(3)
    )
    # samples of two error levels share their draws
    low, high = view.samples(1800.0, 0.01), view.samples(1800.0, 0.02)
    assert (high.sampled / high.true - 1.0) == pytest.approx(2.0 * (low.sampled / low.true - 1.0))


def test_thresholds_of_a_cell_come_from_medians_over_runs_and_seeds() -> None:
    grid = grid_1s()
    sticks = [
        [run_yardsticks(plant_view(grid, seed, run), 3600.0, 0.02) for run in (6000, 6001, 6002)]
        for seed in (1, 2, 3)
    ]
    assert set(sticks[0][0]) == {*SIZE_TARGETS, *INLINE_TARGETS}
    cell = cell_thresholds(sticks)
    d50 = cell["bed_d50_m"]
    floors = np.median([[run["bed_d50_m"]["floor"] for run in runs] for runs in sticks], axis=1)
    assert d50["floor"] == pytest.approx(np.median(floors))
    assert d50["change_rms"] == pytest.approx(76e-6)
    assert d50["threshold"] == pytest.approx(closed_gap_threshold(d50["floor"], d50["persistence"]))
    assert d50["read"] is True and 5e-6 < d50["floor"] < 20e-6
    # the product flow has no measurement error: its threshold is a tenth of persistence
    flow = cell["product_solids_kg_per_s"]
    assert flow["floor"] == 0.0 and flow["threshold"] == pytest.approx(0.1 * flow["persistence"])
    # the exhaust temperature has the lag in its floor and a lower floor with the noise alone
    exhaust = cell["exhaust_temperature_kelvin"]
    assert 0.0 < exhaust["floor_noise_only"] < exhaust["floor"] < exhaust["persistence"]
    assert exhaust["floor_noise_only"] == pytest.approx(0.2, rel=0.15)


def test_the_spray_mass_planned_over_two_hours_is_the_integral_of_the_plan() -> None:
    time = np.arange(0.0, EIGHT_HOURS + 1.0, 25.0)
    constant = np.full(time.size, 4.0e-4)
    assert planned_spray_mass(time, constant, [0.0, 3600.0]) == pytest.approx([2.88, 2.88])
    ramp = 1.0e-7 * time
    assert planned_spray_mass(time, ramp, [0.0, 7200.0]) == pytest.approx(
        [0.5e-7 * 7200.0**2, 0.5e-7 * (14400.0**2 - 7200.0**2)]
    )


def test_the_arx_recovers_growth_that_is_linear_in_the_spray_mass() -> None:
    time = np.arange(0.0, EIGHT_HOURS + 1.0, 25.0)
    rate = 3.0e-4 + 1.5e-4 * np.sin(time / 4000.0) ** 2
    cumulated = np.concatenate([[0.0], np.cumsum(0.5 * (rate[1:] + rate[:-1]) * 25.0)])
    start = np.array([334e-6, 400e-6, 466e-6])
    slopes = np.array([2.0e-5, 2.6e-5, 3.2e-5])  # m per kg of suspension
    grid = {
        "time_s": np.arange(EIGHT_HOURS + 1, dtype=float),
        **{
            name: np.interp(np.arange(EIGHT_HOURS + 1), time, start[i] + slopes[i] * cumulated)
            for i, name in enumerate(SIZE_TARGETS)
        },
        **{name: np.ones(EIGHT_HOURS + 1) for name in INLINE_TARGETS},
    }
    view = plant_view(grid, seed=1, run_seed=5000)
    exact = view.samples(900.0, 0.0)
    change, mass = arx_training_set(exact, time, rate)
    assert change.shape == (25, 3) and mass.shape == (25,)
    model = SizeArx.fit(change, mass)
    assert model.slope == pytest.approx(slopes, rel=1e-6)
    assert model.intercept == pytest.approx(0.0, abs=1e-9)
    anchors = exact.anchors()
    prediction = model.predict(exact.sampled[anchors], mass)
    assert size_error(exact, prediction) == pytest.approx(0.0, abs=1e-9)
    # with the sampling error the fit is noisy, but far better than holding the sample
    noisy = view.samples(900.0, 0.02)
    fitted = SizeArx.fit(*arx_training_set(noisy, time, rate))
    error = size_error(noisy, fitted.predict(noisy.sampled[anchors], mass))
    held = size_error(noisy, noisy.sampled[anchors])
    assert np.all(error < 0.5 * held)
    # one anchor, or no spread of the spray mass: the mean change, no slope
    flat = SizeArx.fit(change[:3], np.full(3, 2.5))
    assert not flat.slope.any() and flat.intercept == pytest.approx(change[:3].mean(axis=0))
    with pytest.raises(ValueError, match="one spray mass per anchor"):
        SizeArx.fit(change, mass[:-1])
