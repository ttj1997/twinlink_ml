"""Transfer study on the stock spray granulator: script with deviations, runs, rules of the probe.

No test here needs the Dyssol installation; exports and records are synthetic.
"""

from __future__ import annotations

import importlib.util
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from twinlink_ml.dyssol_dynamic.export import parse_export
from twinlink_ml.dyssol_dynamic.spray_granulator import (
    SPRAY_COMPOUNDS,
    SPRAY_RATE,
    FeedDrift,
    SprayGranulatorSetup,
    spray_granulator_script,
    spray_plan,
)
from twinlink_ml.dyssol_dynamic.spray_transfer import (
    AMBIENT_KELVIN_RANGE,
    AMBIENT_KELVIN_S,
    BUDGET_WALL_S,
    GAS_VAPOUR_DRIFT,
    PLANTS,
    SOLID_FRACTION_DRIFT,
    STAR_BOX,
    STUDY_BLOCKS,
    TRANSFER_FORMS,
    DriftSpec,
    TransferRun,
    alone_run,
    choose_test_form,
    class_width_rule,
    plant_disturbance,
    probe_programme,
    projection,
    star_points,
    transfer_plan,
)

ROOT = Path(__file__).resolve().parents[1]
KEYS = {name: f"KEY{i}" for i, name in enumerate(SPRAY_COMPOUNDS)}


def load(script: str):
    name = f"_under_test_{script}"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{script}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def driver():
    return load("run_dyssol_sprgran_transfer")


def script_of(setup: SprayGranulatorSetup, plan, drift: FeedDrift | None = None) -> list[str]:
    text = spray_granulator_script(
        setup,
        plan,
        compound_keys=KEYS,
        materials_db=Path("db.dmdb"),
        models_dir=Path("units"),
        result=Path("result.dflw"),
        export=Path("export.txt"),
        drift=drift,
    )
    return text.splitlines()


def series(lines: list[str], start: str, width: int) -> tuple[list[float], np.ndarray]:
    """Times and values of the one script line that starts with ``start``."""
    (line,) = [row for row in lines if row.startswith(start)]
    numbers = np.array([float(v) for v in line[len(start) :].split()]).reshape(-1, width + 1)
    return numbers[:, 0].tolist(), numbers[:, 1:]


# ----------------------------------------------------------------------------------------- script


def test_unit_constants_are_written_only_when_set() -> None:
    plan = spray_plan(1, 1200.0)
    plain = script_of(SprayGranulatorSetup(), plan)
    assert not [row for row in plain if '"a_elu"' in row or '"T_env"' in row]
    assert not [row for row in plain if '"alpha_conv_loss_gasph"' in row]
    setup = replace(
        SprayGranulatorSetup(),
        elutriation_share_per_s=3e-5,
        heat_loss_gas_w_per_m2_k=9.0,
        ambient_kelvin=301.0,
    )
    rows = script_of(setup, plan)
    assert 'UNIT_PARAMETER "Granulator" "a_elu" 3e-05' in rows
    assert 'UNIT_PARAMETER "Granulator" "alpha_conv_loss_gasph" 9' in rows
    assert 'UNIT_PARAMETER "Granulator" "T_env" 301' in rows
    # nothing else changes
    added = [row for row in rows if row not in plain]
    assert len(added) == 3 and all(row.startswith("UNIT_PARAMETER") for row in added)
    assert [row for row in plain if row not in rows] == []


def test_a_script_without_drift_is_the_script_of_befund_137() -> None:
    plan = spray_plan(2, 1800.0)
    setup = SprayGranulatorSetup()
    assert script_of(setup, plan, FeedDrift()) == script_of(setup, plan)


def test_drifting_compositions_join_the_time_points_of_their_feeds() -> None:
    plan = transfer_plan("training", 3, 3000.0)
    setup = SprayGranulatorSetup()
    drift = FeedDrift(
        gas_vapour_fraction=((0.0, 0.008), (600.0, 0.012), (1200.0, 0.010), (4000.0, 0.014)),
        suspension_solid_fraction=((0.0, 0.28), (1000.0, 0.32), (4000.0, 0.30)),
    )
    plain, rows = script_of(setup, plan), script_of(setup, plan, drift)
    # suspension: phases follow the drift, the mass flow stays the planned function
    start = 'HOLDUP_PHASES "FeedSpray" "InputMaterial" '
    times, phases = series(rows, start, 3)
    assert times[0] == 0.0 and times[-1] == 3000.0 and 1000.0 in times
    assert phases[:, 0] == pytest.approx(drift.at("suspension_solid_fraction", times))
    assert phases[:, 0] + phases[:, 1] == pytest.approx(1.0) and not phases[:, 2].any()
    assert phases[times.index(1000.0), 0] == pytest.approx(0.32)
    flow_times, flow = series(rows, 'HOLDUP_OVERALL "FeedSpray" "InputMaterial" MASS_FLOW ', 1)
    assert flow_times == times
    assert flow[:, 0] == pytest.approx(plan.applied(SPRAY_RATE, np.array(times)), rel=1e-11)
    # every property of the feed is written on the same time points
    for start in (
        'HOLDUP_OVERALL "FeedSpray" "InputMaterial" TEMPERATURE ',
        'HOLDUP_OVERALL "FeedSpray" "InputMaterial" PRESSURE ',
    ):
        assert series(rows, start, 1)[0] == times
    # gas: the vapour fraction follows the drift on the joined time points
    start = 'HOLDUP_COMPOUNDS "FeedGas" "InputMaterial" GAS '
    gas_times, compounds = series(rows, start, 4)
    assert {600.0, 1200.0, 3000.0} <= set(gas_times) and 4000.0 not in gas_times
    assert compounds[:, 3] == pytest.approx(drift.at("gas_vapour_fraction", gas_times))
    assert compounds[:, 0] + compounds[:, 3] == pytest.approx(1.0)
    assert series(rows, 'HOLDUP_OVERALL "FeedGas" "InputMaterial" MASS_FLOW ', 1)[0] == gas_times
    # the nuclei feed, the classification gas and the bed do not see the drift
    for unit in ("FeedNuclei", "FeedClassGas", "Granulator"):
        own = [row for row in rows if f'"{unit}"' in row and row.startswith("HOLDUP")]
        assert own == [row for row in plain if f'"{unit}"' in row and row.startswith("HOLDUP")]


def test_feed_drift_rejects_series_dyssol_could_not_take() -> None:
    with pytest.raises(ValueError, match="start at 0"):
        FeedDrift(gas_vapour_fraction=((10.0, 0.01), (20.0, 0.01)))
    with pytest.raises(ValueError, match="increase"):
        FeedDrift(suspension_solid_fraction=((0.0, 0.3), (0.0, 0.31)))
    with pytest.raises(ValueError, match="between 0 and 1"):
        FeedDrift(suspension_solid_fraction=((0.0, 1.0),))


# ------------------------------------------------------------------------------------------- runs


def test_the_test_forms_differ_from_the_training_form_by_a_factor_of_three() -> None:
    low, high, ramp = TRANSFER_FORMS["training"]
    assert TRANSFER_FORMS["slow"] == (3 * low, 3 * high, 3 * ramp)
    assert tuple(3 * v for v in TRANSFER_FORMS["fast"]) == (low, high, ramp)
    plan = transfer_plan("slow", 4, 28800.0)
    assert (plan.hold_min_s, plan.hold_max_s, plan.edge_s) == (900, 2700, 720.0)
    assert [c.name for c in plan.channels] == [c.name for c in spray_plan(4, 60.0).channels]
    with pytest.raises(ValueError, match="form must be one of"):
        transfer_plan("steps", 1, 600.0)


def test_a_drift_stays_in_its_band_and_a_shorter_run_has_the_same_first_points() -> None:
    for spec in (GAS_VAPOUR_DRIFT, SOLID_FRACTION_DRIFT):
        long = spec.points(np.random.default_rng(7), 28800.0)
        short = spec.points(np.random.default_rng(7), 1500.0)
        assert [t for t, _ in long] == [600.0 * k for k in range(49)]
        assert all(spec.low <= v <= spec.high for _, v in long)
        assert short == long[: len(short)] and short[-1][0] == 1800.0
        values = np.array([v for _, v in long])
        assert np.ptp(values) > 0.1 * (spec.high - spec.low)
    with pytest.raises(ValueError, match="mean"):
        DriftSpec(mean=0.5, low=0.6, high=0.7)


def test_the_plants_share_their_disturbances_and_differ_in_the_unit_constants() -> None:
    small = TransferRun("a", "cal", "P-small", "training", 11, 7200.0, disturbed=True)
    large = replace(small, plant="P-large")
    assert small.disturbance() == large.disturbance() == plant_disturbance(11, 7200.0)
    drift, ambient = small.disturbance()
    assert drift is not None and len(drift.gas_vapour_fraction) == 13
    assert AMBIENT_KELVIN_RANGE[0] <= ambient <= AMBIENT_KELVIN_RANGE[1]
    assert plant_disturbance(12, 7200.0) != plant_disturbance(11, 7200.0)
    a, b = small.setup(), large.setup()
    assert (a.overspray, a.elutriation_share_per_s, a.heat_loss_gas_w_per_m2_k) == (
        0.05,
        1.5e-5,
        3.0,
    )
    assert (b.overspray, b.elutriation_share_per_s, b.heat_loss_gas_w_per_m2_k) == (
        0.15,
        3.0e-5,
        9.0,
    )
    assert a.ambient_kelvin == b.ambient_kelvin == ambient
    assert (
        replace(a, overspray=0.15, elutriation_share_per_s=3e-5, heat_loss_gas_w_per_m2_k=9.0) == b
    )
    assert small.plan() == large.plan() == transfer_plan("training", 11, 7200.0)


def test_the_simulation_has_the_units_defaults_and_no_disturbance() -> None:
    run = TransferRun("s", "S training", "S", "training", 1, 3600.0)
    setup = run.setup()
    assert run.disturbance() == (None, AMBIENT_KELVIN_S)
    assert (setup.overspray, setup.elutriation_share_per_s, setup.heat_loss_gas_w_per_m2_k) == (
        0.0,
        1e-5,
        0.0,
    )
    assert (setup.classes, setup.size_min_m, setup.size_max_m) == (60, 1e-4, 1.6e-3)
    edges = np.array(setup.size_edges_m)
    assert np.diff(edges) == pytest.approx(2.5e-5)
    coarse = replace(run, class_width_m=5.0e-5).setup()
    assert coarse.classes == 30 and np.diff(coarse.size_edges_m) == pytest.approx(5.0e-5)
    # everything else is the setup of Befund 137
    assert replace(
        setup,
        classes=30,
        size_max_m=8.5e-4,
        elutriation_share_per_s=None,
        heat_loss_gas_w_per_m2_k=None,
        ambient_kelvin=None,
    ) == (SprayGranulatorSetup())
    for wrong in ({"plant": "P-huge"}, {"form": "steps"}, {"class_width_m": 1e-5}):
        with pytest.raises(ValueError):
            replace(run, **wrong)
    with pytest.raises(ValueError, match="star design"):
        replace(run, plant="star:corner")


def test_the_star_design_has_the_centre_and_two_points_per_constant() -> None:
    points = star_points()
    assert len(points) == 7 and len(set(points.values())) == 7
    centre = points["centre"]
    assert centre.overspray == pytest.approx(0.125)
    assert centre.elutriation_share_per_s == pytest.approx(2.25e-5)
    assert centre.heat_loss_gas_w_per_m2_k == pytest.approx(6.0)
    for name, (low, high) in STAR_BOX.items():
        for end, value in (("low", low), ("high", high)):
            point = points[f"{name}_{end}"]
            assert getattr(point, name) == value
            assert replace(point, **{name: getattr(centre, name)}) == centre
    # every plant lies inside the box
    for plant in PLANTS.values():
        assert all(low <= getattr(plant, name) <= high for name, (low, high) in STAR_BOX.items())
    run = TransferRun("x", "design", "star:overspray_high", "training", 5, 3600.0)
    assert run.setup().overspray == 0.25 and run.disturbance()[0] is None


def test_the_probe_programme_is_the_one_of_the_design() -> None:
    runs = {run.name: run for run in probe_programme()}
    assert len(runs) == 8
    assert [r.pool for r in runs.values()] == ["batch1"] * 4 + ["batch2"] * 4
    assert all(
        r.duration_s == 28800.0 and r.seed == runs["probe_s_train"].seed for r in runs.values()
    )
    assert [runs[n].form for n in ("probe_pl_train", "probe_pl_slow", "probe_pl_fast")] == [
        "training",
        "slow",
        "fast",
    ]
    # plant runs are disturbed, the simulation and the star points are not
    assert {n for n, r in runs.items() if r.disturbed} == {
        "probe_pl_train",
        "probe_pl_slow",
        "probe_pl_fast",
        "probe_pl_train_50um",
    }
    # the pairs of the class rule differ in the class width alone
    for fine in ("probe_s_train", "probe_pl_train"):
        coarse = runs[f"{fine}_50um"]
        assert replace(coarse, name=fine, pool="batch1", class_width_m=2.5e-5) == runs[fine]
    alone = alone_run(runs["probe_pl_slow"])
    assert (alone.name, alone.pool) == ("probe_pl_slow_alone", "alone")
    assert replace(alone, name="probe_pl_slow", pool="batch1") == runs["probe_pl_slow"]


# ------------------------------------------------------------------------------------------ rules


def test_coarse_classes_are_allowed_within_a_third_of_the_sampling_error() -> None:
    fine = np.array([400e-6, 500e-6, 700e-6])
    limit = 0.02 * fine / 3.0
    inside = class_width_rule(fine, fine + 0.9 * limit)
    assert inside["allowed"] is True
    assert inside["max_difference_over_limit"] == pytest.approx(0.9)
    assert inside["max_difference_over_limit_at_1_percent"] == pytest.approx(1.8)
    outside = class_width_rule(fine, fine - np.array([0.0, 1.1, 0.0]) * limit)
    assert outside["allowed"] is False
    assert outside["max_abs_difference_m"] == pytest.approx(1.1 * limit[1])
    with pytest.raises(ValueError, match="same sample times"):
        class_width_rule(fine, fine[:2])


def test_the_slow_test_form_comes_first_and_must_not_cost_more_than_twice() -> None:
    assert choose_test_form(600.0, {"slow": (True, 1200.0), "fast": (True, 300.0)}) == "slow"
    assert choose_test_form(600.0, {"slow": (True, 1201.0), "fast": (True, 300.0)}) == "fast"
    assert choose_test_form(600.0, {"slow": (False, 100.0), "fast": (True, 1200.0)}) == "fast"
    assert choose_test_form(600.0, {"slow": (False, 100.0), "fast": (True, 1300.0)}) is None


def test_the_projection_counts_220_runs_and_falls_back_to_six_hours() -> None:
    assert sum(runs for _, runs, _, _ in STUDY_BLOCKS) == 220
    assert sum(runs for _, runs, _, gated in STUDY_BLOCKS if not gated) == 84
    kinds = dict.fromkeys(
        ("s_training", "plant_training", "plant_test", "star_training", "star_test"), 1200.0
    )
    result = projection(kinds, spent_s=3600.0, dry_batch_s=60.0)
    batches = 10 + 6 + 5 + 14 + 14 + 6
    eight = result["by_run_length_s"]["28800"]
    assert eight["total_s"] == pytest.approx(3600.0 + batches * 1260.0)
    assert eight["up_to_the_gate_s"] == pytest.approx(3600.0 + 21 * 1260.0)
    assert eight["within_budget"] and result["run_length_s"] == 28800.0
    # 55 batches of 1650 s are 25.2 h, at 6 h they are 18.9 h
    slower = projection(dict.fromkeys(kinds, 1650.0), spent_s=0.0)
    assert not slower["by_run_length_s"]["28800"]["within_budget"]
    assert slower["by_run_length_s"]["21600"]["total_s"] == pytest.approx(55 * 1650.0 * 0.75)
    assert slower["run_length_s"] == 21600.0
    assert projection(dict.fromkeys(kinds, 2200.0), 0.0)["run_length_s"] is None
    assert slower["budget_s"] == BUDGET_WALL_S == 86400.0


# ----------------------------------------------------------------------------------------- driver


@pytest.fixture
def probe_tests():
    """The test module of the probe of Befund 137 (its synthetic export is reused)."""
    name = "test_dyssol_sprgran"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, ROOT / "tests" / f"{name}.py")
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def test_analysis_of_a_synthetic_export_reports_compositions_samples_and_grids(
    tmp_path, probe_tests
) -> None:
    module = driver()
    run = TransferRun("s", "batch1", "S", "training", 1, 1800.0)
    text = probe_tests.synthetic_export(run.setup(), 1800.0)
    data = parse_export(text, phases=3, compounds=4, classes=60)
    record = module.analyse(data, run, probe_tests.THERMAL, tmp_path)
    for name, value in (("gas_vapour_fraction_in", 0.01), ("suspension_solid_fraction_in", 0.3)):
        entry = record["feed_compositions"][name]
        assert entry["planned_min_max"] == [value, value]
        assert entry["exported_min_max"] == pytest.approx([value, value])
        assert entry["max_abs_deviation_on_1s_grid"] < 1e-12
    assert record["samples"]["time_s"] == [0.0, 900.0, 1800.0]
    assert len(record["samples"]["bed_d50_m"]) == 3
    assert record["top_class_share_at_end"] == 0.0 and record["all_values_finite"]
    with np.load(tmp_path / "grid_25s.npz") as grid:
        assert grid["time_s"].size == 73
        assert grid["suspension_solid_fraction_in"] == pytest.approx(0.3)
    with np.load(tmp_path / "grid_1s.npz") as grid:
        assert grid["time_s"].size == 1801
    # a plant run: the planned compositions are the drift, which the constant export misses
    plant = replace(run, plant="P-large", disturbed=True)
    planned = module.planned_compositions(plant, np.array([0.0, 600.0]))
    drift = plant.disturbance()[0]
    assert planned["gas_vapour_fraction_in"].tolist() == [
        v for _, v in drift.gas_vapour_fraction[:2]
    ]
    seen = module.analyse(data, plant, probe_tests.THERMAL, tmp_path / "..")["feed_compositions"]
    assert seen["suspension_solid_fraction_in"]["max_abs_deviation_on_1s_grid"] > 1e-4


def test_a_repeated_process_time_marks_a_stuck_run() -> None:
    module = driver()
    advancing = "\n".join(f"   {t}.5 [s]" for t in range(40))
    assert module.logged_times(advancing) == {
        "logged_times": 40,
        "last_logged_process_s": 39.5,
        "times_the_last_one_was_logged": 1,
        "stuck": False,
    }
    stuck = advancing + "\n" + "\n".join(["   1593.8 [s]"] * 21)
    assert module.logged_times(stuck)["stuck"] is True
    assert module.logged_times("no times")["last_logged_process_s"] is None


def record_of(name: str, wall: float, d50: list[float], **run: object) -> dict:
    return {
        "spec": {"duration_s": 28800.0},
        "provenance": {"git/commit": "abc", "git/dirty": False},
        "memory_total_bytes": 32 * 2**30,
        "run": {
            "returncode": 0,
            "wall_s": wall,
            "simulation_s": 0.9 * wall,
            "peak_bytes": 2**30,
            "stuck": False,
            **run,
        },
        "samples": {"bed_d50_m": d50},
    }


def test_the_decisions_of_the_probe_follow_the_rules_of_the_design() -> None:
    module = driver()
    d50 = [400e-6, 550e-6, 700e-6]
    close = [v * (1.0 + 0.004) for v in d50]  # 0.4 % off: inside a third of 2 %
    far = [v * (1.0 + 0.01) for v in d50]
    records = {
        "probe_s_train": record_of("probe_s_train", 400.0, d50),
        "probe_pl_train": record_of("probe_pl_train", 1000.0, d50),
        "probe_pl_slow": record_of("probe_pl_slow", 2500.0, d50),
        "probe_pl_fast": record_of("probe_pl_fast", 1500.0, d50),
        "probe_s_train_50um": record_of("probe_s_train_50um", 200.0, close),
        "probe_pl_train_50um": record_of("probe_pl_train_50um", 500.0, close),
        "probe_star_overspray_high": record_of("probe_star_overspray_high", 1200.0, d50),
        "probe_star_elutriation_high": record_of("probe_star_elutriation_high", 600.0, d50),
        "probe_pl_slow_alone": record_of("probe_pl_slow_alone", 1800.0, d50),
    }
    groups = {
        "batch1": {"wall_s": 2500.0},
        "batch2": {"wall_s": 1200.0},
        "alone": {"wall_s": 1800.0},
    }
    out = module.decisions(records, groups, dry_batch_s=100.0)
    assert out["class_width"]["class_width_m"] == 5.0e-5
    # the slow form costs 2.5 times the training form, the fast one 1.5 times
    assert out["test_form"]["test_form"] == "fast"
    assert out["alone"] == {
        "probe_pl_slow": {
            "wall_s_in_batch": 2500.0,
            "wall_s_alone": 1800.0,
            "simulation_s_in_batch": 2250.0,
            "simulation_s_alone": 1620.0,
        }
    }
    assert out["memory"]["four_at_the_peak_within_80_percent"] is True
    assert out["stuck_or_stopped"] == {}
    kinds = out["projection"]["kind_wall_s_in_a_batch_of_four"]
    # coarse classes halve the cost; star runs and test-form runs are scaled from the plant run
    assert kinds == pytest.approx(
        {
            "s_training": 200.0,
            "plant_training": 500.0,
            "plant_test": 750.0,
            "star_training": 600.0,
            "star_test": 900.0,
        }
    )
    assert out["projection"]["spent_s"] == pytest.approx(5500.0 + 300.0)
    assert out["run_length_s"] == 28800.0
    # one pair outside the limit keeps the fine classes; a stuck slow run is no candidate
    records["probe_pl_train_50um"] = record_of("probe_pl_train_50um", 500.0, far)
    records["probe_pl_fast"] = record_of("probe_pl_fast", 1500.0, d50, stuck=True)
    records["probe_pl_slow"] = record_of("probe_pl_slow", 1900.0, d50)
    again = module.decisions(records, groups, dry_batch_s=0.0)
    assert again["class_width"]["class_width_m"] == 2.5e-5
    assert again["test_form"]["test_form"] == "slow"
    assert again["stuck_or_stopped"]["probe_pl_fast"]["stuck"] is True
    assert again["projection"]["kind_wall_s_in_a_batch_of_four"]["plant_test"] == pytest.approx(
        1900.0
    )
    # without a test form there is no projection: the choice goes to the project lead
    records["probe_pl_slow"] = record_of("probe_pl_slow", 2500.0, d50)
    none = module.decisions(records, groups, dry_batch_s=0.0)
    assert none["test_form"]["test_form"] is None and none["run_length_s"] is None
