"""Probe of the classifying discharge of the stock spray granulator: runs and rules.

No test here needs the Dyssol installation; series are synthetic.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from twinlink_ml.dyssol_dynamic.flowsheets import GAS_FLOW, GAS_TEMPERATURE
from twinlink_ml.dyssol_dynamic.spray_classify import (
    BUDGET_WALL_S,
    CONTENTION_FACTOR,
    EXCITATION_SHARE,
    LEVELS_KG_PER_H,
    MAIN_DURATION_S,
    MIN_LIMIT_S,
    RESERVE_WALL_S,
    START_BEDS,
    STEADY_QUANTITIES,
    ClassifyRun,
    classify_plan,
    classify_setup,
    diagnostic_runs,
    dry_runs,
    main_duration,
    main_runs,
    oscillates,
    pooled_rate_regression,
    probe_runs,
    rate_regression,
    repeat_run,
    stationarity,
    steady_from,
    variant_runs,
    window_means,
)
from twinlink_ml.dyssol_dynamic.spray_granulator import (
    DISCHARGE_MODES,
    SPRAY_COMPOUNDS,
    SPRAY_NOMINAL,
    SPRAY_RATE,
    SprayGranulatorSetup,
    spray_granulator_script,
)
from twinlink_ml.dyssol_dynamic.spray_transfer import TRANSFER_FORMS, TransferRun

KEYS = {name: f"KEY{i}" for i, name in enumerate(SPRAY_COMPOUNDS)}


# ------------------------------------------------------------------------------------------ setup


def test_setup_is_the_simulation_of_befund_140_with_the_classifying_discharge() -> None:
    simulation = TransferRun("s", "x", "S", "fast", 1, 3600.0).setup()
    for bed in START_BEDS:
        setup = classify_setup(bed)
        assert setup.discharge == "bed_height"
        assert DISCHARGE_MODES.index(setup.discharge) == 0
        assert setup.cut_size_m == pytest.approx(7.5e-4)
        assert setup.classes == 60
        assert setup.size_edges_m == simulation.size_edges_m
        for field in (
            "overspray",
            "elutriation_share_per_s",
            "heat_loss_gas_w_per_m2_k",
            "ambient_kelvin",
            "relative_tolerance",
            "absolute_tolerance",
            "spray_type",
            "bed_height_set_m",
            "class_gas_kg_per_s",
            "nuclei_per_spray_solids",
        ):
            assert getattr(setup, field) == getattr(simulation, field), field


def test_start_beds_have_the_same_solids_and_differ_in_size_only() -> None:
    a, n = classify_setup("A"), classify_setup("N")
    assert a.bed_solids_kg == n.bed_solids_kg == SprayGranulatorSetup().bed_solids_kg
    assert a.bed_mass_kg == n.bed_mass_kg
    assert (a.bed_kelvin, a.bed_liquid_fraction) == (n.bed_kelvin, n.bed_liquid_fraction)
    assert a.bed_mean_diameter_m == pytest.approx(4.0e-4)
    assert n.bed_mean_diameter_m == pytest.approx(7.0e-4)
    edges = np.array(n.size_edges_m)
    centres = 0.5 * (edges[1:] + edges[:-1])
    mean = float(np.dot(centres, n.bed_size_fractions))
    assert mean == pytest.approx(7.0e-4, abs=2e-6)


def test_unknown_start_bed_or_level_is_refused() -> None:
    with pytest.raises(ValueError, match="start_bed"):
        classify_setup("X")
    with pytest.raises(ValueError, match="level"):
        ClassifyRun("x", "main", "A", 1.5, 3600.0)


def test_script_writes_the_mode_and_the_cut_size() -> None:
    run = main_runs(3600.0, None)[0]
    text = spray_granulator_script(
        run.setup(),
        run.plan(),
        compound_keys=KEYS,
        materials_db=Path("db.dmdb"),
        models_dir=Path("units"),
        result=Path("r.dflw"),
        export=Path("e.txt"),
    )
    assert 'UNIT_PARAMETER "Granulator" "Granules output" 0' in text
    assert 'UNIT_PARAMETER "Granulator" "d_cut " 0.00075' in text
    assert 'UNIT_PARAMETER "Granulator" "a_elu" 1e-05' in text
    assert "DISTRIBUTION_GRID" in text and " 60 " in text


# ------------------------------------------------------------------------------------------- plan


@pytest.mark.parametrize("level", LEVELS_KG_PER_H)
def test_plan_moves_the_spray_rate_around_its_level_and_holds_the_gas(level: float) -> None:
    plan = classify_plan(level, 7101, MAIN_DURATION_S)
    hold_min, hold_max, ramp = TRANSFER_FORMS["fast"]
    assert (plan.hold_min_s, plan.hold_max_s, plan.edge_s) == (hold_min, hold_max, ramp)
    starts, levels = plan.schedule(SPRAY_RATE)
    rate = level / 3600.0
    assert levels.min() >= rate * (1.0 - EXCITATION_SHARE)
    assert levels.max() <= rate * (1.0 + EXCITATION_SHARE)
    assert np.ptp(levels) > 0.05 * rate  # it moves
    assert np.all(np.diff(starts) >= hold_min) and np.all(np.diff(starts) <= hold_max)
    grid = np.arange(0.0, MAIN_DURATION_S, 25.0)
    for name in (GAS_TEMPERATURE, GAS_FLOW):
        assert np.all(plan.applied(name, grid) == SPRAY_NOMINAL[name])


def test_runs_with_the_same_level_share_the_plan() -> None:
    assert [run.name for run in main_runs(MAIN_DURATION_S, 3600.0)] == [
        "cls_A_090",
        "cls_A_135",
        "cls_A_180",
    ]
    runs = main_runs(MAIN_DURATION_S, 3600.0, ("A", "N"))
    assert len(runs) == 6
    assert len({run.name for run in runs}) == 6
    for level in LEVELS_KG_PER_H:
        pair = [run for run in runs if run.level_kg_per_h == level]
        assert {run.start_bed for run in pair} == {"A", "N"}
        assert pair[0].plan().points(SPRAY_RATE) == pair[1].plan().points(SPRAY_RATE)


def test_dry_probe_and_repeat_runs() -> None:
    dry = dry_runs()
    assert len(dry) == 6 and all(run.duration_s == 600.0 for run in dry)
    assert all(run.wall_limit_s == 1320.0 and run.pool == "dry" for run in dry)
    probe = probe_runs()
    assert [(run.start_bed, run.level_kg_per_h, run.duration_s) for run in probe] == [
        ("A", 0.9, 7200.0),
        ("A", 1.8, 7200.0),
    ]
    again = repeat_run(main_runs(MAIN_DURATION_S, 3600.0)[0])
    assert again.seed == 7102 and again.name == "cls_A_090_seed7102" and again.pool == "repeat"


def test_diagnostic_runs_change_one_thing_each() -> None:
    runs = {run.name: run for run in diagnostic_runs()}
    assert len(runs) == 4 and all(run.level_kg_per_h == 1.35 for run in runs.values())
    n = classify_setup("N")
    assert runs["diag_N_ch_135"].setup() == classify_setup("N", "const_holdup")
    assert runs["diag_N_ch_135"].setup().discharge == "const_holdup"
    c = runs["diag_C_bh_135"].setup()
    assert c.bed_mean_diameter_m == pytest.approx(4.5e-4) and c.discharge == "bed_height"
    nb = runs["diag_NB_bh_135"].setup()
    assert (nb.bed_kelvin, nb.bed_liquid_fraction) == (333.15, 0.01)
    assert nb.bed_mean_diameter_m == n.bed_mean_diameter_m
    assert nb.bed_solids_kg == n.bed_solids_kg
    assert runs["diag_N_bh_135_250s"].duration_s == 250.0
    assert runs["diag_N_bh_135_250s"].setup() == n
    assert {run.start_bed for run in main_runs(MAIN_DURATION_S, None)} == {"A"}


def test_variant_runs_change_one_field_of_n_each() -> None:
    n = classify_setup("N")
    changed = set()
    for run in variant_runs():
        setup = run.setup()
        differing = {
            name for name in n.__dataclass_fields__ if getattr(setup, name) != getattr(n, name)
        }
        assert len(differing) == 1
        changed |= differing
    assert changed == {
        "bed_diameter_sd_m",
        "min_liquid_mass_kg",
        "absolute_tolerance",
        "relative_tolerance",
    }


def test_residence_time_at_the_nominal_rate_is_that_of_befund_137() -> None:
    # 1.5 kg/h is not a level of this probe; the arithmetic is checked through 1.35 kg/h
    run = ClassifyRun("x", "main", "A", 1.35, 3600.0)
    fed = 0.30 * 1.35 / 3600.0 * (1.0 + 0.008 / 0.992)
    assert run.solids_fed_kg_per_s() == pytest.approx(fed)
    assert run.residence_time_s() == pytest.approx(2.0 / fed)
    assert 2.0 / (fed * 1.5 / 1.35) / 3600.0 == pytest.approx(4.4, abs=0.05)


# ----------------------------------------------------------------------------------- stationarity


def test_window_means_use_complete_windows_only() -> None:
    t = np.arange(0.0, 3 * 3600.0 + 1e-9, 25.0)
    means = window_means(t, t)
    assert means.size == 3
    assert means[0] == pytest.approx(np.arange(0.0, 3600.0, 25.0).mean())


def test_steady_from_finds_the_first_window_of_the_settled_tail() -> None:
    means = [100.0, 110.0, 115.0, 115.2, 115.3, 115.35, 115.36]
    assert steady_from(means, tolerance=0.005, min_windows=3) == 2
    assert steady_from([100.0, 110.0, 120.0, 130.0], 0.005, 3) is None
    # a settled tail shorter than the minimum is not enough
    assert steady_from([100.0, 110.0, 120.0, 120.1], 0.005, 3) is None
    assert steady_from([math.nan, 100.0, 100.1, 100.1], 0.005, 3) == 1


def test_oscillation_needs_two_sign_changes_beyond_the_tolerance() -> None:
    assert oscillates([100.0, 110.0, 100.0, 110.0, 100.0], 0.005)
    assert not oscillates([100.0, 110.0, 120.0, 125.0], 0.005)
    # sign changes within the tolerance do not count
    assert not oscillates([100.0, 100.1, 100.0, 100.1, 100.0], 0.005)


def test_stationarity_of_an_approach_and_of_a_ramp() -> None:
    t = np.arange(0.0, 16 * 3600.0 + 1e-9, 25.0)
    approach = 7.5e-4 - 3.5e-4 * np.exp(-t / 7200.0)
    grid = {"time_s": t, **dict.fromkeys(STEADY_QUANTITIES, approach)}
    result = stationarity(grid)
    assert result["steady_from_s"] is not None
    first = result["steady_from_s"] / 3600.0
    means = window_means(t, approach)
    changes = np.abs(np.diff(means) / means[:-1])
    assert changes[int(first)] <= 0.005 < changes[int(first) - 1]
    assert result["not_steady"] == [] and result["oscillating"] == []
    ramp = {"time_s": t, **dict.fromkeys(STEADY_QUANTITIES, 4e-4 + 1e-9 * t)}
    assert stationarity(ramp)["steady_from_s"] is None


# ------------------------------------------------------------------------------------- regression


def test_rate_regression_of_an_integrator_explains_everything() -> None:
    t = np.arange(0.0, 7200.0 + 1e-9, 25.0)
    rng = np.random.default_rng(1)
    spray = np.repeat(rng.uniform(0.95, 1.05, t.size // 12 + 1), 12)[: t.size] / 3600.0
    d50 = 4e-4 + np.concatenate([[0.0], np.cumsum(0.02 * spray[:-1] * 25.0)])
    result = rate_regression(t, d50, spray)
    assert result is not None
    # the window mean takes both end points of the window (as in Befund 137), the integral of a
    # held step only the first: R2 = 144/145 and the slope 12 * 13 / 145 times the true one
    assert result["r2_spray_rate_only"] == pytest.approx(144.0 / 145.0, abs=1e-3)
    assert result["slope_per_s_per_kg_per_s"] == pytest.approx(0.02 * 156.0 / 145.0, rel=1e-2)
    assert result["windows"] == (t[t >= 1800.0].size - 1) // 12


def test_pooled_regression_sees_the_levels_that_a_single_run_does_not() -> None:
    t = np.arange(0.0, 7200.0 + 1e-9, 25.0)
    rng = np.random.default_rng(2)
    runs = []
    for level in (0.9, 1.35, 1.8):
        spray = level * np.repeat(rng.uniform(0.95, 1.05, t.size // 12 + 1), 12)[: t.size] / 3600
        growth = np.concatenate([[0.0], np.cumsum(0.02 * spray[:-1] * 25.0)])
        # a disturbance of the rate that does not follow the spray rate
        wiggle = 2e-6 * np.sin(2.0 * np.pi * t / 600.0)
        runs.append((t, 4e-4 + growth + wiggle, spray))
    single = [rate_regression(*run, start_s=3600.0, end_s=7200.0) for run in runs]
    pooled = pooled_rate_regression(runs, 3600.0, 7200.0)
    assert pooled is not None and pooled["runs"] == 3 and pooled["windows"] == 36
    assert pooled["r2_spray_rate_only"] > max(r["r2_spray_rate_only"] for r in single)
    assert pooled["r2_spray_rate_only"] > 0.9


def test_rate_regression_without_variation_or_windows_is_none() -> None:
    t = np.arange(0.0, 7200.0 + 1e-9, 25.0)
    assert rate_regression(t, np.full(t.size, 4e-4), np.ones(t.size)) is None
    assert rate_regression(t, t, np.ones(t.size), start_s=7000.0) is None


# ---------------------------------------------------------------------------------------- the cut


def test_the_planned_duration_is_kept_when_the_projection_fits() -> None:
    decision = main_duration(0.02, 1200.0, 500 * 2**20, 32 * 2**30)
    assert not decision["cut"] and not decision["stop"]
    assert decision["duration_s"] == MAIN_DURATION_S
    assert (decision["runs"], decision["processes"], decision["rounds"]) == (3, 3, 1)
    projected = CONTENTION_FACTOR * 0.02 * MAIN_DURATION_S
    assert decision["projected_main_wall_s"] == pytest.approx(projected)
    assert decision["wall_limit_s"] == pytest.approx(3.0 * CONTENTION_FACTOR * 0.02 * 57600.0)
    six = main_duration(0.02, 1200.0, 500 * 2**20, 32 * 2**30, runs=6)
    assert (six["processes"], six["rounds"]) == (4, 2)
    assert six["projected_main_wall_s"] == pytest.approx(2.0 * projected)


def test_the_duration_is_cut_to_whole_hours_that_fit() -> None:
    used = 3600.0
    remaining = BUDGET_WALL_S - used - RESERVE_WALL_S
    per_s = 0.2
    decision = main_duration(per_s, used, 500 * 2**20, None, runs=6)
    assert decision["cut"] and not decision["stop"]
    hours = math.floor(remaining / (2 * CONTENTION_FACTOR * per_s) / 3600.0)
    assert decision["duration_s"] == 3600.0 * hours
    assert decision["projected_main_wall_s"] <= remaining
    assert MIN_LIMIT_S <= decision["wall_limit_s"] <= remaining / 2


def test_the_main_run_stops_when_two_hours_do_not_fit() -> None:
    decision = main_duration(2.0, 3600.0, 500 * 2**20, None)
    assert decision["stop"] and decision["duration_s"] is None


def test_memory_rule_reduces_the_processes() -> None:
    decision = main_duration(0.02, 0.0, 10 * 2**30, 32 * 2**30)
    assert (decision["processes"], decision["rounds"]) == (2, 2)
