"""Probe of dynamic Dyssol runs: export parser, fixed grid, excitation plan, scripts.

No test here needs the Dyssol installation.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from twinlink_ml.dyssol_dynamic.excitation import Channel, ExcitationPlan
from twinlink_ml.dyssol_dynamic.export import (
    grid_error,
    integrate,
    parse_export,
    resample,
    uniform_grid,
)
from twinlink_ml.dyssol_dynamic.flowsheets import (
    DRYER_COMPOUNDS,
    GAS_FLOW,
    GAS_TEMPERATURE,
    LIQUID_FEED,
    DryerSetup,
    default_plan,
    dryer_script,
    granulator_stock_script,
)
from twinlink_ml.dyssol_dynamic.installation import database_entries, unit_parameters
from twinlink_ml.dyssol_dynamic.runner import parse_log

EXPORT = "\n".join(
    [
        'STREAM_MASS "Product" 0 10 0.5 11 2 14',
        'STREAM_OVERALLS "Product" 0 10 300 101325 2 14 310 101325',
        'STREAM_PHASES "Product" 0 0.9 0.1 0 2 0.8 0.2 0',
        'STREAM_COMPOUNDS "Exhaust" 0 0.98 0.01 0 0.01 2 0.97 0.01 0 0.02',
        'HOLDUP_PSD "Granulator" "HoldupMaterial" 0 0.5 0.5 2 0.25 0.75',
        'UNIT_STATE_VAR "Mtot" 0 8 2 8',
    ]
)


def test_export_is_split_by_the_width_of_each_key() -> None:
    data = parse_export(EXPORT, phases=3, compounds=4, classes=2)
    assert set(data) == {
        "STREAM_MASS:Product",
        "STREAM_OVERALLS:Product",
        "STREAM_PHASES:Product",
        "STREAM_COMPOUNDS:Exhaust",
        "HOLDUP_PSD:Granulator/HoldupMaterial",
        "UNIT_STATE_VAR:Mtot",
    }
    mass = data["STREAM_MASS:Product"]
    assert mass.time.tolist() == [0.0, 0.5, 2.0]
    assert mass.values[:, 0].tolist() == [10.0, 11.0, 14.0]
    assert data["STREAM_OVERALLS:Product"].values.shape == (2, 3)
    assert data["STREAM_COMPOUNDS:Exhaust"].values[1].tolist() == [0.97, 0.01, 0.0, 0.02]
    assert data["HOLDUP_PSD:Granulator/HoldupMaterial"].names == ("Granulator", "HoldupMaterial")


def test_export_with_a_wrong_width_is_rejected() -> None:
    with pytest.raises(ValueError, match="do not fit"):
        parse_export('STREAM_PHASES "Product" 0 0.9 0.1 0', phases=2, compounds=4, classes=2)
    with pytest.raises(ValueError, match="not known"):
        parse_export('SOMETHING_ELSE "x" 0 1', phases=3, compounds=4, classes=2)


def test_fixed_grid_interpolates_linearly_and_keeps_the_integral_of_a_linear_series() -> None:
    data = parse_export(EXPORT, phases=3, compounds=4, classes=2)
    mass = data["STREAM_MASS:Product"]
    grid = uniform_grid(2.0, 0.5)
    assert grid.tolist() == [0.0, 0.5, 1.0, 1.5, 2.0]
    values = resample(mass.time, mass.values, grid)[:, 0]
    assert values.tolist() == [10.0, 11.0, 12.0, 13.0, 14.0]
    assert integrate(grid, values) == pytest.approx(integrate(mass.time, mass.values[:, 0]))
    with pytest.raises(ValueError, match="multiple"):
        uniform_grid(2.0, 0.3)


def test_grid_error_is_zero_for_a_linear_series_and_sees_a_missed_peak() -> None:
    time_points = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    linear = grid_error(time_points, 2.0 * time_points, 2.0)
    assert linear.max_abs == pytest.approx(0.0)
    peak = grid_error(time_points, np.array([0.0, 0.0, 0.0, 5.0, 0.0]), 2.0)
    assert peak.max_abs == pytest.approx(5.0)
    assert peak.value_range == pytest.approx(5.0)
    assert peak.max_relative_to_range == pytest.approx(1.0)
    assert 0.0 < peak.rms < 5.0
    away = grid_error(
        time_points, np.array([0.0, 0.0, 0.0, 5.0, 0.0]), 2.0, keep=np.array([1, 1, 1, 0, 1], bool)
    )
    assert away.max_abs == pytest.approx(0.0)
    assert away.value_range == pytest.approx(0.0)


def _plan(seed: int = 3) -> ExcitationPlan:
    return ExcitationPlan(
        seed=seed,
        duration_s=3600.0,
        hold_min_s=120,
        hold_max_s=600,
        channels=(Channel("a", 1.0, 2.0), Channel("b", -5.0, 5.0)),
    )


def test_plan_is_reproducible_bounded_and_differs_between_channels_and_seeds() -> None:
    plan = _plan()
    starts, levels = plan.schedule("a")
    again_starts, again_levels = _plan().schedule("a")
    assert np.array_equal(starts, again_starts)
    assert np.array_equal(levels, again_levels)
    assert starts[0] == 0.0
    assert starts[-1] < plan.duration_s
    holds = np.diff(starts)
    assert holds.min() >= 120
    assert holds.max() <= 600
    assert np.all(holds == np.round(holds))
    assert levels.min() >= 1.0
    assert levels.max() <= 2.0
    assert not np.array_equal(starts, plan.schedule("b")[0])
    assert not np.array_equal(levels, _plan(seed=4).schedule("a")[1])
    with pytest.raises(KeyError):
        plan.schedule("c")


def test_plan_points_hold_the_level_until_one_edge_before_the_next_step() -> None:
    plan = _plan()
    starts, levels = plan.schedule("a")
    points = plan.points("a")
    assert len(points) == 2 * starts.size
    assert points[0] == (0.0, levels[0])
    assert points[1] == (pytest.approx(starts[1] - plan.edge_s), levels[0])
    assert points[2] == (starts[1], levels[1])
    assert points[-1][0] == pytest.approx(plan.duration_s)
    times = [t for t, _ in points]
    assert times == sorted(times)
    grid = uniform_grid(plan.duration_s, 1.0)
    held = plan.on_grid("a", grid)
    assert held[int(starts[1])] == levels[1]
    assert held[int(starts[1]) - 1] == levels[0]
    assert held[-1] == levels[-1]
    assert plan.step_times().size == starts.size - 1 + plan.schedule("b")[0].size - 1
    assert np.array_equal(plan.applied("a", grid), held)


def test_a_larger_edge_turns_the_steps_into_ramps_that_end_at_the_step_time() -> None:
    ramp = ExcitationPlan(3, 3600.0, 120, 600, (Channel("a", 1.0, 2.0),), edge_s=10.0)
    starts, levels = ramp.schedule("a")
    step = np.array([starts[1] - 10.0, starts[1] - 5.0, starts[1]])
    assert ramp.applied("a", step) == pytest.approx(
        [levels[0], 0.5 * (levels[0] + levels[1]), levels[1]]
    )


def test_invalid_plans_are_rejected() -> None:
    with pytest.raises(ValueError, match="hold"):
        ExcitationPlan(0, 10.0, 5, 4, (Channel("a", 0.0, 1.0),))
    with pytest.raises(ValueError, match="edge_s"):
        ExcitationPlan(0, 10.0, 2, 4, (Channel("a", 0.0, 1.0),), edge_s=2.0)
    with pytest.raises(ValueError, match="unique"):
        ExcitationPlan(0, 10.0, 1, 2, (Channel("a", 0.0, 1.0), Channel("a", 0.0, 1.0)))


def test_granulator_script_changes_only_the_result_path_and_adds_exports() -> None:
    stock = 'JOB\nRESULT_FILE ".\\Granulator_res.dflw"\nSIMULATION_TIME 60\nUNIT "G" "Granulator"\n'
    text = granulator_stock_script(stock, Path("C:/out/result.dflw"), Path("C:/out/export.txt"))
    lines = text.splitlines()
    assert lines[0] == "JOB"
    assert lines[1].startswith("RESULT_FILE") and "Granulator_res" not in lines[1]
    assert lines[2:4] == ["SIMULATION_TIME 60", 'UNIT "G" "Granulator"']
    assert all(line.startswith("EXPORT_") for line in lines[4:])
    assert 'EXPORT_STREAM_MASS "Dust"' in lines
    assert 'EXPORT_HOLDUP_MASS "Granulator" "HoldupMaterial"' in lines
    with pytest.raises(ValueError, match="RESULT_FILE"):
        granulator_stock_script("JOB\n", Path("r"), Path("e"))


def test_dryer_script_writes_the_plan_as_time_dependent_feeds() -> None:
    setup = DryerSetup()
    plan = default_plan(0, 3600.0)
    keys = {name: f"key-{name}" for name in DRYER_COMPOUNDS}
    text = dryer_script(
        setup,
        plan,
        compound_keys=keys,
        materials_db=Path("db.dmdb"),
        models_dir=Path("units"),
        result=Path("result.dflw"),
        export=Path("export.txt"),
    )
    assert "SIMULATION_TIME 3600" in text
    assert 'UNIT_PARAMETER "Dryer" "cmp_liq" "key-H2O"' in text
    assert 'UNIT_PARAMETER "Dryer" "cmp_vap" "key-H2O_gas"' in text
    assert 'UNIT_PARAMETER "Dryer" "X_eq" 0.01' in text
    gas_temperature = next(
        line
        for line in text.splitlines()
        if line.startswith('HOLDUP_OVERALL "FeedGas" "InputMaterial" TEMPERATURE')
    )
    numbers = [float(v) for v in gas_temperature.split()[4:]]
    times, values = numbers[0::2], numbers[1::2]
    own = {t for t, _ in plan.points(GAS_TEMPERATURE)}
    other = {t for t, _ in plan.points(GAS_FLOW)}
    assert times == pytest.approx(sorted(own | other))
    assert values == pytest.approx(
        np.interp(times, *zip(*plan.points(GAS_TEMPERATURE), strict=True))
    )
    grid = uniform_grid(plan.duration_s, 1.0)
    assert np.interp(grid, times, values) == pytest.approx(plan.on_grid(GAS_TEMPERATURE, grid))
    gas_rows = [
        line
        for line in text.splitlines()
        if line.startswith("HOLDUP_") and '"FeedGas" "InputMaterial"' in line
    ]
    assert len(gas_rows) == 7  # flow, temperature, pressure, phases, compounds of three phases
    assert all(row.count(" 3600 ") == 1 for row in gas_rows)  # each one up to the last time point
    feed = next(
        line
        for line in text.splitlines()
        if line.startswith('HOLDUP_OVERALL "FeedSolid" "InputMaterial" MASS_FLOW')
    )
    flows = [float(v) for v in feed.split()[4:]][1::2]
    liquid = [v for _, v in plan.points(LIQUID_FEED)]
    assert flows == pytest.approx([setup.dry_solids_kg_per_s + v for v in liquid])
    phases = next(
        line for line in text.splitlines() if line.startswith('HOLDUP_PHASES "FeedSolid"')
    )
    table = np.array([float(v) for v in phases.split()[3:]]).reshape(-1, 4)
    assert np.allclose(table[:, 1:].sum(axis=1), 1.0)
    assert np.allclose(table[:, 2] * np.array(flows), liquid)
    assert {c.name for c in plan.channels} == {GAS_TEMPERATURE, GAS_FLOW, LIQUID_FEED}
    assert text.count("EXPORT_UNIT_STATE_VARIABLE") == 2 * setup.classes + 2


def test_dryer_setup_checks_its_size_distribution() -> None:
    with pytest.raises(ValueError, match="sum to 1"):
        DryerSetup(size_fractions=(0.5,) + (0.0,) * 9)
    with pytest.raises(ValueError, match="one mass fraction"):
        DryerSetup(size_fractions=(1.0,))


def test_log_times_and_messages_are_read() -> None:
    log = "Simulation finished in 0.214 [s]\nSaving flowsheet\nScript job finished in 5.465 [s]\n"
    assert parse_log(log) == (0.214, 5.465, ())
    failed = "Error during initialization: Port 'Dust' is unconnected.\nFinished with errors!\n"
    simulation, job, messages = parse_log(failed)
    assert simulation is None
    assert job is None
    assert len(messages) == 2


def test_database_entries_are_the_lines_of_the_named_compounds() -> None:
    text = "\n".join(
        [
            "DyssolMaterialsDatabase 3",
            "",
            "21 KEYAIR \t$ Compound's unique key",
            "22 Air \t$ Compound's name",
            "26 121 0.028951 \t$ Molar mass [kg/mol]",
            "21 KEYH2O",
            "22 H2O",
            "27 207 2 10 10000 1000 1e+09 4185  \t$ Heat capacity [J/(kg K)]; Constant",
            "21 KEYOTHER",
            "22 Other stuff",
            "26 121 1",
        ]
    )
    entries = database_entries(text, ("Air", "H2O", "Missing"))
    assert entries == {
        "Air": ["26 121 0.028951 $ Molar mass [kg/mol]"],
        "H2O": ["27 207 2 10 10000 1000 1e+09 4185 $ Heat capacity [J/(kg K)]; Constant"],
    }


def test_unit_parameters_are_read_from_a_result_file(tmp_path) -> None:
    h5py = pytest.importorskip("h5py")
    result = tmp_path / "result.dflw"
    with h5py.File(result, "w") as file:
        other = file.create_group("Flowsheet/Models/Model0/Unit/UnitParameters")
        other.create_dataset("ParamsNames", data=[b"Something"])
        unit = file.create_group("Flowsheet/Models/Model1/Unit")
        parameters = unit.create_group("UnitParameters")
        parameters.create_dataset("ParamsNames", data=[b"X_eq", b"cmp_liq", b"Table"])
        parameters.create_dataset("UnitParameter0/Values", data=[0.01])
        parameters.create_dataset("UnitParameter1/Values", data=[b"KEYH2O"])
        parameters.create_dataset("UnitParameter2/Values", data=[1.0, 2.0])
        unit.create_dataset("Ports/Port0/Name", data=b"External nuclei")
        unit.create_dataset("Ports/Port1/Name", data=b"Product")
    read = unit_parameters(result, "X_eq")
    assert read == {
        "parameters": {"X_eq": 0.01, "cmp_liq": "KEYH2O", "Table": [1.0, 2.0]},
        "ports": ["External nuclei", "Product"],
    }
    with pytest.raises(ValueError, match="no unit"):
        unit_parameters(result, "absent")


RUNS = Path(__file__).resolve().parents[1] / "artifacts" / "runs"


def test_artifact_holds_the_numbers_of_the_document_and_of_the_lab_book_entry() -> None:
    art = json.loads((RUNS / "dyssol_dynamic_probe_v1.json").read_text(encoding="utf-8"))
    first = list(art["stage_b_first_attempt"].values())
    runs = [art["stage_b"][seed] for seed in ("0", "1", "2")]
    ramp, hint, timing = art["variant_ramp_5s"], art["variant_save_hint_1s"], art["timing"]
    records = [art, art["stage_a"], *first, *runs, ramp, hint, timing]
    assert all(r["provenance"]["git/dirty"] is False for r in records)
    assert all(r["provenance"]["code/root_checked"] is True for r in records)

    stage_a = art["stage_a"]
    assert stage_a["run"]["ok"]
    assert stage_a["native_grid"]["points"] == 507
    assert [c["residual_kg"] for c in stage_a["mass_balance_native"].values()] == [0.0, 0.0, 0.0]
    assert [c["residual_kg"] for c in stage_a["mass_balance_fixed_grid"].values()] == [
        0.0,
        0.0,
        0.0,
    ]

    assert all(not r["run"]["ok"] for r in first)
    assert all("do not sum up to 1" in r["run"]["messages"][0] for r in first)

    for record in (*runs, ramp, hint):
        assert record["run"]["ok"]
        assert record["stability"]["all_values_finite"]
        assert record["stability"]["moisture_never_negative"]
    assert [round(r["run"]["wall_s"], 1) for r in runs] == [40.9, 38.2, 26.9]
    assert [round(r["run"]["simulation_s"], 2) for r in runs] == [9.84, 8.34, 5.45]
    assert [r["native_grid"]["points"] for r in runs] == [12391, 11110, 9106]

    def excursion(record: dict, channel: str) -> float:
        per = record["stability"]["excursion_at_steps_by_channel"]["exhaust_temperature_kelvin"]
        return per[channel]["max"]

    assert [round(excursion(r, GAS_FLOW), 1) for r in runs] == [25.5, 10.6, 16.4]
    assert max(excursion(r, LIQUID_FEED) for r in runs) < 0.01
    assert (
        round(max(excursion(ramp, c) for c in (GAS_FLOW, GAS_TEMPERATURE, LIQUID_FEED)), 3) == 0.067
    )
    grid_minimum = [r["stability"]["fixed_grid_exhaust_temperature_min_kelvin"] for r in runs]
    assert [round(v, 2) for v in grid_minimum] == [297.52, 306.68, 292.25]

    def water(record: dict, which: str) -> float:
        return abs(record[which]["water"]["residual_relative_to_in"])

    assert max(water(r, "mass_balance_native") for r in runs) < 1.5e-6
    assert max(water(r, "mass_balance_fixed_grid") for r in runs) < 1.6e-4
    assert round(water(hint, "mass_balance_native"), 3) == 0.006
    assert hint["native_grid"]["points"] == 2042
    assert round(hint["plan_applied_max_abs_deviation_on_grid"][GAS_TEMPERATURE]) == 16

    assert timing["together_all_ok"]
    assert round(timing["alone"]["wall_s"], 1) == 91.5
    assert round(timing["together_batch_wall_s"], 1) == 229.4
    projection = {
        n: (round(p["one_after_another_s"]), round(p["8_at_once_s"]))
        for n, p in timing["projection"].items()
    }
    assert projection == {"16": (1465, 459), "64": (5858, 1835)}

    assert art["model_grid_step_s"] == 25.0
    model = [art["model_grid_error"][f"stage_b/{seed}"] for seed in ("0", "1", "2")]
    temperature = [m["product_temperature_kelvin"]["whole_run"]["max_abs"] for m in model]
    assert [round(v, 2) for v in temperature] == [1.37, 0.94, 0.45]
    moisture = [m["product_moisture_kg_per_kg"]["whole_run"]["max_abs"] for m in model]
    assert [round(v, 6) for v in moisture] == [0.000167, 0.000178, 0.000185]

    entries = art["materials_database"]["entries"]
    assert set(entries) == set(DRYER_COMPOUNDS)
    assert not any(line.startswith("26 121 ") for line in entries["H2O"] + entries["H2O_gas"])
    assert any(line.startswith("27 226 2 ") and " 9.6e-08 " in line for line in entries["H2O_gas"])
    unit = art["dryer_unit_as_saved_by_dyssol"]
    assert unit["ports"] == ["External nuclei", "Fluidization gas", "Dust", "Product"]
    assert len(unit["parameters"]) == 33
    assert unit["parameters"]["X_eq"] == 0.01
    assert set(art["kept_files"]["stage_b/0"]) == {
        "script.txt",
        "dyssol.log",
        "export.txt",
        "grid_1s.npz",
    }
