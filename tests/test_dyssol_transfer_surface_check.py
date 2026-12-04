"""Transfer study: the check of the response surface of arm E and what it needs.

Runs at explicit constants, the star design on the plans of the pilot plant, the stages
``surface-check`` and ``surface-pack``. No test here starts Dyssol; the runs are replaced by
records and synthetic grids.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from typing import Any

import numpy as np
import pytest

from test_dyssol_transfer_design import SETTINGS, driver
from test_dyssol_transfer_surface import TRUE, plant_run, star_grid, star_surface
from twinlink_ml.dyssol_dynamic.spray_transfer import (
    PLANTS,
    TransferRun,
    UnitConstants,
    check_runs,
    constants_key,
    constants_of_key,
    star_points,
)
from twinlink_ml.dyssol_dynamic.transfer_plant import INLINE_TARGETS, SIZE_TARGETS, exact_view
from twinlink_ml.dyssol_dynamic.transfer_surface import (
    calibrate_views,
    from_unit,
    surface_difference,
    to_unit,
)

MEMBERS = {
    "p_small_calibration": [5000, 5001, 5002, 5004, 5005, 5006, 5007, 5008],
    "p_large_calibration": [5000, 5001, 5002, 5004, 5005, 5006, 5007, 5008],
    "p_small_test": list(range(6000, 6008)),
    "p_large_test": list(range(6000, 6008)),
    "pp_tuning": list(range(7000, 7008)),
    "pp_check": list(range(8000, 8004)),
}


def test_constants_given_by_value_name_a_run_inside_the_box() -> None:
    point = UnitConstants(0.1234567890123, 1.7e-5, 7.25)
    key = constants_key(point)
    assert key.startswith("at:") and constants_of_key(key) == point
    run = TransferRun("r", "surface_check", key, "fast", 6000, 28800.0)
    assert run.constants() == point and run.setup().overspray == point.overspray
    assert run.setup().heat_loss_gas_w_per_m2_k == 7.25 and run.disturbance()[0] is None
    # the bounds of the box belong to it, a point beyond them does not
    assert constants_of_key(constants_key(UnitConstants(0.25, 4.0e-5, 0.0))).overspray == 0.25
    with pytest.raises(ValueError, match="outside the box"):
        TransferRun("r", "surface_check", "at:0.3:1.7e-05:7.25", "fast", 6000, 28800.0)
    with pytest.raises(ValueError, match="not a key of explicit constants"):
        constants_of_key("at:0.1:1.7e-05")
    with pytest.raises(ValueError, match="plant must be one of"):
        TransferRun("r", "surface_check", "elsewhere", "fast", 6000, 28800.0)


def test_the_check_runs_are_the_simulation_at_the_calibrated_constants() -> None:
    constants = {"15min": UnitConstants(0.14, 2.9e-5, 8.5), "60min": PLANTS["P-large"]}
    runs = check_runs(SETTINGS, MEMBERS["p_large_test"], constants)
    assert len(runs) == 16 and len({run.name for run in runs}) == 16
    assert runs[0].name == "check_15min_6000" and runs[-1].name == "check_60min_6007"
    assert {run.pool for run in runs} == {"surface_check"} and {run.form for run in runs} == {
        "fast"
    }
    assert {run.disturbed for run in runs} == {False}
    assert [run.constants() for run in runs[:8]] == [constants["15min"]] * 8
    assert runs[8].constants() == PLANTS["P-large"]
    assert {run.wall_limit_s for run in runs} == {7200.0}


def test_the_cost_of_a_calibration_is_split_by_the_observed_quantity() -> None:
    seeds = (5000, 5001)
    runs = [plant_run(f"p_{s}", s, "training", TRUE) for s in seeds]
    surfaces = [star_surface(s, "training") for s in seeds]
    fit = calibrate_views([run.view for run in runs], surfaces, 1800.0, 0.02, 2.5e-6)
    assert set(fit.cost_by_target) == {*SIZE_TARGETS, *INLINE_TARGETS}
    assert sum(fit.cost_by_target.values()) == pytest.approx(fit.cost, rel=1e-12)
    assert fit.unit == pytest.approx(TRUE, abs=0.02)
    # the product flow is weighed without an error and the synthetic plant is the surface
    assert fit.cost_by_target["product_solids_kg_per_s"] < 1e-3 * fit.cost


def test_the_difference_between_the_surface_and_a_direct_run() -> None:
    surface = star_surface(6000, "fast")
    same = surface_difference(surface, TRUE, exact_view(star_grid(6000, "fast", TRUE)), 1800.0)
    assert set(same) == {*SIZE_TARGETS, *INLINE_TARGETS}
    assert set(same["bed_d50_m"]) == {"anchored_2h", "free"}
    assert set(same["exhaust_temperature_kelvin"]) == {"free"}
    assert all(value < 1e-12 for entry in same.values() for value in entry.values())
    # a direct run that is 3 um larger throughout: the change over 2 h is the same
    grid = star_grid(6000, "fast", TRUE)
    grid["bed_d50_m"] = grid["bed_d50_m"] + 3e-6
    grid["exhaust_temperature_kelvin"] = grid["exhaust_temperature_kelvin"] + 0.5
    shifted = surface_difference(surface, TRUE, exact_view(grid), 1800.0)
    assert shifted["bed_d50_m"]["free"] == pytest.approx(3e-6, rel=1e-9)
    assert shifted["bed_d50_m"]["anchored_2h"] < 1e-12
    assert shifted["exhaust_temperature_kelvin"]["free"] == pytest.approx(0.5, rel=1e-9)
    with pytest.raises(ValueError, match="model grid of the surface"):
        surface_difference(surface, TRUE, exact_view(grid, every=50), 1800.0)


# ------------------------------------------------------------------------------------- stages


def prepare(
    module: Any, monkeypatch: Any, tmp_path: Any, bend: dict[str, float]
) -> list[list[str]]:
    """Folders of a data stage and a design stage; grids are made from the names of the runs.

    ``bend``: interval label -> a growth the direct runs of that interval have and the surface
    has not [m over the run, quadratic in time].
    """
    calls: list[list[str]] = []
    constants: dict[str, UnitConstants] = {}
    for name in ("data", "design", "design_pp"):
        (tmp_path / name).mkdir()
        (tmp_path / name / module.base.SUPPLEMENTED_DB).write_text("database", encoding="utf-8")
    (tmp_path / "data" / "data_members.json").write_text(
        json.dumps({"settings": asdict(SETTINGS), "dry_seconds": None, "members": MEMBERS}),
        encoding="utf-8",
    )
    (tmp_path / "design" / "design_members.json").write_text(
        json.dumps({"dry_seconds": None, "failed": [], "data_folder": "data"}), encoding="utf-8"
    )

    def run_group(out, group, runs, workers, resume, env) -> None:
        calls.append([run.name for run in runs])
        for run in runs:
            constants[run.name] = run.constants()
            record = {
                "spec": {"duration_s": run.duration_s},
                "provenance": {},
                "run": {"returncode": 0, "wall_s": 1.0, "stuck": False},
                "samples": {"bed_d50_m": [4e-4]},
            }
            (out / f"{run.name}.json").write_text(json.dumps(record), encoding="utf-8")
        (out / f"group_{group}.json").write_text(json.dumps({"group": group}), encoding="utf-8")

    cache: dict[str, dict] = {}

    def load_grid(out, name: str, key: str) -> dict:
        assert key == "1s"
        if name not in cache:
            parts = name.split("_")
            if name.startswith("star_"):
                role, seed, point = parts[1], int(parts[2]), "_".join(parts[3:])
                form = "training" if role == "calibration" else "fast"
                cache[name] = star_grid(seed, form, to_unit(star_points()[point]))
            elif name.startswith("check_"):
                grid = star_grid(int(parts[2]), "fast", to_unit(constants[name]))
                extra = bend.get(parts[1], 0.0) * (grid["time_s"] / grid["time_s"][-1]) ** 2
                cache[name] = {**grid, **{n: grid[n] + extra for n in SIZE_TARGETS}}
            else:
                cache[name] = star_grid(int(parts[-1]), "training", TRUE)
        return cache[name]

    monkeypatch.setattr(module, "load_settings", lambda: SETTINGS)
    monkeypatch.setattr(module, "run_group", run_group)
    monkeypatch.setattr(module, "load_grid", load_grid)
    monkeypatch.setattr(module.base, "output_dir", lambda name: tmp_path / name)
    monkeypatch.setattr(module.base, "require_dyssol_start", lambda: None)
    monkeypatch.setattr(module.chain, "environment", lambda: {"provenance": {}})
    return calls


def test_the_star_design_of_the_pilot_plant_runs_on_its_plans(tmp_path, monkeypatch) -> None:
    module = driver()
    calls = prepare(module, monkeypatch, tmp_path, {})
    out = tmp_path / "design_pp"
    module.stage_design(out, "data", 8, False, None, "pp")
    assert len(calls) == 1 and len(calls[0]) == 84
    assert calls[0][0] == "star_test_8000_centre" and calls[0][-1].startswith(
        "star_calibration_7007"
    )
    summary = json.loads((out / "design_members.json").read_text(encoding="utf-8"))
    assert summary["plants"] == "pp" and summary["failed"] == []
    assert summary["seeds"] == {"calibration": MEMBERS["pp_tuning"], "test": MEMBERS["pp_check"]}
    # it is not the design the check of the surface or the main stage may read
    with pytest.raises(SystemExit, match="not the star design on the plans of 'main'"):
        module.design_source("design_pp", "data")
    assert module.design_source("design_pp", "data", "pp") == out
    assert module.design_source("design", "data") == tmp_path / "design"
    with pytest.raises(SystemExit, match="belongs to the data folder"):
        module.design_source("design", "other")


def test_the_check_of_the_surface_calibrates_runs_and_compares(tmp_path, monkeypatch) -> None:
    module = driver()
    calls = prepare(module, monkeypatch, tmp_path, {"60min": 4e-5})
    out = tmp_path / "check"
    out.mkdir()
    module.stage_surface_check(out, "data", "design", 8, False, None)
    assert len(calls) == 1 and len(calls[0]) == 24
    assert calls[0][0] == "check_15min_6000" and calls[0][-1] == "check_60min_6007"
    stored = json.loads((out / "calibration.json").read_text(encoding="utf-8"))
    assert (stored["plant"], stored["seed"], stored["error"], stored["n"]) == (
        "P-large",
        1,
        0.02,
        8,
    )
    assert set(stored["calibrations"]) == {"15min", "30min", "60min"}
    for entry in stored["calibrations"].values():
        assert entry["unit"] == pytest.approx(TRUE, abs=0.02)
        assert to_unit(UnitConstants(**entry["constants"])) == pytest.approx(entry["unit"])
    # the runs were made at the calibrated constants
    made = json.loads((out / "surface_check_members.json").read_text(encoding="utf-8"))
    assert made["failed"] == [] and made["test_seeds"] == MEMBERS["p_large_test"]
    assert made["design_folder"] == "design" and len(made["runs"]) == 24
    assert (out / module.base.SUPPLEMENTED_DB).read_text(encoding="utf-8") == "database"
    # a second call: refused without --resume, nothing left to run with it
    with pytest.raises(SystemExit, match="--resume"):
        module.stage_surface_check(out, "data", "design", 8, False, None)
    module.stage_surface_check(out, "data", "design", 8, True, None)
    assert len(calls) == 1

    written: dict[str, Any] = {}
    monkeypatch.setattr(module, "provenance", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(
        module, "write_artifact", lambda name, payload: written.update({name: payload})
    )
    module.stage_surface_pack("check", "design", "artifact")
    payload = written["artifact"]
    assert payload["intervals_not_evaluated"] == ["60min"]
    assert payload["share_of_threshold"] == pytest.approx(1.0 / 3.0)
    for label in ("15min", "30min"):
        entry = payload["intervals"][label]
        assert entry["evaluated"] and entry["difference_m"] < 1e-12
        assert entry["cell"] == f"P-large/{label}/2%" and len(entry["runs"]) == 8
    bent = payload["intervals"]["60min"]
    assert not bent["evaluated"] and bent["difference_over_limit"] > 1.0
    assert bent["limit_m"] == pytest.approx(bent["difference_m"] / bent["difference_over_limit"])
    assert bent["over_runs"]["bed_d50_m"]["free"]["max"] > bent["over_runs"]["bed_d50_m"]["free"][
        "median"
    ] * (1.0 - 1e-12)
    assert bent["over_runs"]["exhaust_temperature_kelvin"]["free"]["median"] < 1e-9
    assert len(payload["run_records"]) == 24 and payload["calibrations"] == stored["calibrations"]
    with pytest.raises(SystemExit, match="belongs to the design folder"):
        module.stage_surface_pack("check", "other", "artifact")


def test_the_check_refuses_calibrations_that_changed_and_a_design_with_failed_runs(
    tmp_path, monkeypatch
) -> None:
    module = driver()
    prepare(module, monkeypatch, tmp_path, {})
    out = tmp_path / "check"
    out.mkdir()
    (out / "calibration.json").write_text(json.dumps({"calibrations": {}}), encoding="utf-8")
    with pytest.raises(SystemExit, match="other calibrations"):
        module.stage_surface_check(out, "data", "design", 8, True, None)
    (tmp_path / "design" / "design_members.json").write_text(
        json.dumps(
            {"dry_seconds": None, "failed": ["star_test_6000_centre"], "data_folder": "data"}
        ),
        encoding="utf-8",
    )
    with pytest.raises(SystemExit, match="runs that failed"):
        module.stage_surface_check(tmp_path / "check2", "data", "design", 8, False, None)
    with pytest.raises(SystemExit, match="at most 8"):
        module.stage_surface_check(out, "data", "design", 9, False, None)
    # a dry run cuts every run and writes its own summary
    (tmp_path / "design" / "design_members.json").write_text(
        json.dumps({"dry_seconds": None, "failed": [], "data_folder": "data"}), encoding="utf-8"
    )
    dry = tmp_path / "dry"
    dry.mkdir()
    module.stage_surface_check(dry, "data", "design", 8, False, 150.0)
    record = json.loads((dry / "check_30min_6003.json").read_text(encoding="utf-8"))
    assert record["spec"]["duration_s"] == 150.0
    summary = json.loads((dry / "surface_check_members.json").read_text(encoding="utf-8"))
    assert summary["dry_seconds"] == 150.0
    with pytest.raises(SystemExit, match="dry run"):
        module.stage_surface_pack("dry", "design", "artifact")
    assert from_unit(TRUE).overspray == pytest.approx(0.175)
    assert np.isfinite(to_unit(PLANTS["P-large"])).all()


def test_a_direct_run_that_failed_twice_is_replaced_by_a_run_one_step_beside(
    tmp_path, monkeypatch
) -> None:
    module = driver()
    calls = prepare(module, monkeypatch, tmp_path, {})
    out = tmp_path / "check"
    out.mkdir()
    module.stage_surface_check(out, "data", "design", 8, False, None)
    with pytest.raises(SystemExit, match="no run that failed twice"):
        module.stage_surface_check_replace(out, "data", 4, None)
    # one direct run stuck twice: its record says so and the summary names it
    failed = "check_30min_6003"
    record = json.loads((out / f"{failed}.json").read_text(encoding="utf-8"))
    record["run"]["stuck"] = True
    (out / f"{failed}.json").write_text(json.dumps(record), encoding="utf-8")
    summary = json.loads((out / "surface_check_members.json").read_text(encoding="utf-8"))
    summary["failed"] = [failed]
    (out / "surface_check_members.json").write_text(json.dumps(summary), encoding="utf-8")
    written: dict[str, Any] = {}
    monkeypatch.setattr(module, "provenance", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(
        module, "write_artifact", lambda name, payload: written.update({name: payload})
    )
    with pytest.raises(SystemExit, match="have no replacement"):
        module.stage_surface_pack("check", "design", "artifact")
    module.stage_surface_check_replace(out, "data", 4, None)
    assert calls[-1] == [f"{failed}_r1"]
    stored = json.loads((out / module.CHECK_REPLACEMENTS_FILE).read_text(encoding="utf-8"))
    unit = json.loads((out / "calibration.json").read_text(encoding="utf-8"))["calibrations"][
        "30min"
    ]["unit"]
    entry = stored["replaced"][failed]
    assert entry["run"] == f"{failed}_r1" and entry["candidate"] == 1
    assert entry["unit"] == pytest.approx([unit[0] + 0.02, unit[1], unit[2]])
    assert to_unit(UnitConstants(**entry["constants"])) == pytest.approx(entry["unit"])
    assert stored["not_replaced"] == [] and stored["wall_limit_s"] == {"surface_check": 3.0}
    module.stage_surface_pack("check", "design", "artifact")
    payload = written["artifact"]
    assert payload["check_replacements"] == stored["replaced"]
    assert len(payload["run_records"]) == 25 and f"{failed}_r1" in payload["run_records"]
    # the synthetic unit is quadratic in each constant: the surface meets the run beside too
    for label in ("15min", "30min", "60min"):
        assert payload["intervals"][label]["evaluated"]
        assert payload["intervals"][label]["difference_m"] < 1e-12
    assert payload["intervals"]["30min"]["runs"][failed]["bed_d50_m"]["anchored_2h"] < 1e-12
    # a second call starts nothing
    module.stage_surface_check_replace(out, "data", 4, None)
    assert calls[-1] == [f"{failed}_r1"] and len(calls) == 2
