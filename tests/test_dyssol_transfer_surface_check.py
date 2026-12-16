"""Transfer study: the check of the response surface of arm E and what it needs.

Runs at explicit constants, the star design on the plans of the pilot plant, the stages
``surface-check`` and ``surface-pack``, and the check at the constants of arm E_g (stages
``surface-check-efg`` and ``surface-pack-efg``). No test here starts Dyssol; the runs are
replaced by records and synthetic grids.
"""

from __future__ import annotations

import gzip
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
    COVERAGE_SETS,
    calibrate_views,
    coverage_sets,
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


# ------------------------------------------- check of the surface at the constants of arm E_g

EFG_UNITS = (
    # overspray, elutriation share, heat loss in the coordinates of the box; the second and the
    # third calibration of a unit differ in the overspray alone
    ((-0.8, 1.0, 0.5), (-0.6, -0.5, 0.2)),
    ((-0.5, 1.0, 0.0), (-0.4, -0.5, 0.9)),
    ((-0.3, -0.4, -0.2), (-0.1, 1.0, 0.3)),
)
EFG_SHIFT = {"P-small": 0.0, "P-large": 0.8}
EFG_LABELS = [
    f"{plant}-{name}"
    for plant in ("small", "large")
    for name in ("lowest", "middle", "highest", "inner")
]


def efg_fit(unit: tuple[float, float, float]) -> dict[str, Any]:
    return {
        "constants": asdict(from_unit(unit)),
        "unit": list(unit),
        "at_bound": [bool(abs(abs(value) - 1.0) <= 1e-9) for value in unit],
    }


def efg_training(tmp_path: Any, **changed: Any) -> dict[str, Any]:
    """A training artifact of arms E_g and F_g with six calibrations per plant."""
    units = {}
    for plant, shift in EFG_SHIFT.items():
        for seed, pair in enumerate(EFG_UNITS, 1):
            key = f"{plant}_15min_1pct_s{seed}"
            units[key] = {
                "key": key,
                "cell": f"{plant}/15min/1%",
                "plant": plant,
                "seed": seed,
                "calibrated_on": list(SIZE_TARGETS),
                "calibration": {
                    str(n): efg_fit((unit[0] + shift, unit[1], unit[2]))
                    for n, unit in zip((1, 8), pair, strict=True)
                },
            }
    return {
        "stage": "training-efg",
        "dry_run": False,
        "probe": False,
        "failed": [],
        "data_folder": str(tmp_path / "data"),
        "design_folder": str(tmp_path / "design"),
        "design_replacements": {},
        "units": units,
        **changed,
    }


def write_training(tmp_path: Any, name: str, training: dict[str, Any]) -> None:
    folder = tmp_path / "artifacts"
    folder.mkdir(exist_ok=True)
    with gzip.open(folder / f"{name}.json.gz", "wt", encoding="utf-8") as handle:
        json.dump(training, handle)


def test_the_sets_of_the_coverage_are_chosen_by_the_calibrated_overspray() -> None:
    found = [
        {"cell": "c", "seed": seed, "n": n, "fit": efg_fit(unit)}
        for seed, pair in enumerate(EFG_UNITS, 1)
        for n, unit in zip((1, 8), pair, strict=True)
    ]
    sets = coverage_sets(list(reversed(found)))
    assert tuple(sets) == COVERAGE_SETS == ("lowest", "middle", "highest", "inner")
    assert [sets[name]["unit"][0] for name in COVERAGE_SETS] == [-0.8, -0.5, -0.1, -0.4]
    # the middle of an even number is the lower of the two; the inner one is taken among the
    # calibrations whose elutriation share is at no bound
    assert (sets["middle"]["rank"], sets["middle"]["of"]) == (3, 6)
    assert (sets["inner"]["rank"], sets["inner"]["of"]) == (2, 3)
    assert (sets["lowest"]["seed"], sets["lowest"]["n"]) == (1, 1)
    assert (sets["highest"]["seed"], sets["highest"]["n"]) == (3, 8)
    assert sets["lowest"]["at_bound"] == [False, True, False] and not any(sets["inner"]["at_bound"])
    assert to_unit(UnitConstants(**sets["inner"]["constants"])) == pytest.approx(
        sets["inner"]["unit"]
    )
    # equal oversprays are ordered by cell, seed and n
    same = [{"cell": "c", "seed": seed, "n": 1, "fit": efg_fit((0.2, 0.0, 0.0))} for seed in (3, 1)]
    assert (
        coverage_sets(same)["lowest"]["seed"] == 1 and coverage_sets(same)["highest"]["seed"] == 3
    )
    with pytest.raises(ValueError, match="at a bound"):
        coverage_sets([found[0]])
    with pytest.raises(ValueError, match="no calibration"):
        coverage_sets([])


def test_the_check_at_the_constants_of_e_g_runs_every_set_and_names_the_cells(
    tmp_path, monkeypatch
) -> None:
    module = driver()
    calls = prepare(module, monkeypatch, tmp_path, {"large-highest": 4e-5})
    monkeypatch.setattr(module, "RUNS_DIR", tmp_path / "artifacts")
    write_training(tmp_path, "training", efg_training(tmp_path))
    out = tmp_path / "check_efg"
    out.mkdir()
    with pytest.raises(SystemExit, match="at most 4"):
        module.stage_surface_check_efg(out, "data", "design", "training", 5, False, None)
    module.stage_surface_check_efg(out, "data", "design", "training", 4, False, None)
    assert len(calls) == 1 and len(calls[0]) == 64
    assert calls[0][0] == "check_small-lowest_6000" and calls[0][-1] == "check_large-inner_6007"
    stored = json.loads((out / "calibration.json").read_text(encoding="utf-8"))
    assert list(stored["sets"]) == EFG_LABELS == list(stored["calibrations"])
    assert stored["sets"]["small-middle"]["unit"] == [-0.5, 1.0, 0.0]
    assert stored["sets"]["large-inner"]["unit"] == pytest.approx([0.4, -0.5, 0.9])
    assert stored["sets"]["large-inner"]["plant"] == "P-large"
    assert stored["calibrations_of_a_plant"]["P-small"] == {
        "calibrations": 6,
        "elutriation_share_at_the_upper_bound": 3,
        "elutriation_share_at_the_lower_bound": 0,
        "elutriation_share_at_no_bound": 3,
        "median_in_the_box_of_those_at_no_bound": -0.5,
    }
    made = json.loads((out / "surface_check_members.json").read_text(encoding="utf-8"))
    assert made["failed"] == [] and made["test_seeds"] == MEMBERS["p_large_test"]
    assert made["sets"] == EFG_LABELS and made["workers"] == 4 and len(made["runs"]) == 64
    # a second call: refused without --resume, nothing left to run with it
    with pytest.raises(SystemExit, match="--resume"):
        module.stage_surface_check_efg(out, "data", "design", "training", 4, False, None)
    module.stage_surface_check_efg(out, "data", "design", "training", 4, True, None)
    assert len(calls) == 1
    # another training artifact would choose other sets: refused
    other = efg_training(tmp_path)
    other["units"]["P-small_15min_1pct_s1"]["calibration"]["1"] = efg_fit((-0.9, 1.0, 0.5))
    write_training(tmp_path, "other", other)
    with pytest.raises(SystemExit, match="other sets"):
        module.stage_surface_check_efg(out, "data", "design", "other", 4, True, None)

    written: dict[str, Any] = {}
    monkeypatch.setattr(module, "provenance", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(
        module, "write_artifact", lambda name, payload: written.update({name: payload})
    )
    module.stage_surface_pack_efg("check_efg", "design", "artifact")
    payload = written["artifact"]
    assert payload["sets_that_fail"] == ["large-highest"]
    assert payload["cells_concerned"] and "P-large/60min/2%" in payload["cells_concerned"]
    assert all(cell.startswith("P-large/") for cell in payload["cells_concerned"])
    assert len(payload["cells"]) == 12 and len(payload["run_records"]) == 64
    for label, chosen in payload["sets"].items():
        assert set(chosen["intervals"]) == {"15min", "30min", "60min"}
        for entry in chosen["intervals"].values():
            assert len(entry["runs"]) == 8 and len(entry["cells"]) == 2
            if label != "large-highest":
                assert entry["difference_m"] < 1e-12
                assert all(cell["within_limit"] for cell in entry["cells"].values())
        assert bool(chosen["fails_in"]) == (label == "large-highest")
    cell = payload["cells"]["P-large/60min/2%"]
    assert cell["concerned"] and cell["sets_that_fail"] == ["large-highest"]
    assert list(cell["sets"]) == EFG_LABELS[4:]
    assert cell["largest_difference_over_limit"] == cell["sets"]["large-highest"] > 1.0
    bent = payload["sets"]["large-highest"]["intervals"]["60min"]
    assert cell["limit_m"] == pytest.approx(bent["difference_m"] / cell["sets"]["large-highest"])
    assert bent["largest_over_the_test_plans_m"] >= bent["difference_m"]
    small = payload["cells"]["P-small/30min/1%"]
    assert not small["concerned"] and list(small["sets"]) == EFG_LABELS[:4]
    # the limit of a cell depends on its sampling error, the number on its sampling interval
    one, two = (payload["cells"][f"P-large/60min/{error}"] for error in ("1%", "2%"))
    assert one["limit_m"] != two["limit_m"]
    assert one["sets"]["large-highest"] * one["limit_m"] == pytest.approx(bent["difference_m"])
    with pytest.raises(SystemExit, match="belongs to the design folder"):
        module.stage_surface_pack_efg("check_efg", "other", "artifact")


def test_the_check_at_the_constants_of_e_g_refuses_what_does_not_belong_to_it(
    tmp_path, monkeypatch
) -> None:
    module = driver()
    calls = prepare(module, monkeypatch, tmp_path, {})
    monkeypatch.setattr(module, "RUNS_DIR", tmp_path / "artifacts")
    out = tmp_path / "check_efg"
    out.mkdir()
    refused = {
        "no_file": (None, "no artifact"),
        "stage": (efg_training(tmp_path, stage="training-ef"), "not the artifact of a full run"),
        "dry": (efg_training(tmp_path, dry_run=True), "not the artifact of a full run"),
        "failed": (efg_training(tmp_path, failed=["a"]), "units that failed"),
        "data": (efg_training(tmp_path, data_folder=str(tmp_path / "x")), "data_folder"),
        "design": (efg_training(tmp_path, design_folder=str(tmp_path / "x")), "design_folder"),
        "replaced": (efg_training(tmp_path, design_replacements={"r": {}}), "other replaced runs"),
    }
    all_signals = efg_training(tmp_path)
    all_signals["units"]["P-large_15min_1pct_s2"]["calibrated_on"] = [*SIZE_TARGETS, "other"]
    refused["signals"] = (all_signals, "not calibrated on the sizes alone")
    for name, (training, message) in refused.items():
        if training is not None:
            write_training(tmp_path, name, training)
        with pytest.raises(SystemExit, match=message):
            module.stage_surface_check_efg(out, "data", "design", name, 4, False, None)
    assert calls == [] and not (out / "calibration.json").exists()
    # a dry run cuts every run; its folder is not packed
    write_training(tmp_path, "training", efg_training(tmp_path))
    module.stage_surface_check_efg(out, "data", "design", "training", 4, False, 150.0)
    record = json.loads((out / "check_small-inner_6003.json").read_text(encoding="utf-8"))
    assert record["spec"]["duration_s"] == 150.0
    with pytest.raises(SystemExit, match="dry run"):
        module.stage_surface_pack_efg("check_efg", "design", "artifact")
    # the folder of the check at the constants of E is not one of this check
    old = tmp_path / "check"
    old.mkdir()
    (old / "surface_check_members.json").write_text(
        json.dumps({"dry_seconds": None, "failed": []}), encoding="utf-8"
    )
    (old / "calibration.json").write_text(json.dumps({"calibrations": {}}), encoding="utf-8")
    with pytest.raises(SystemExit, match="not the folder of the check at the constants of arm E_g"):
        module.stage_surface_pack_efg("check", "design", "artifact")


def test_a_direct_run_at_the_constants_of_e_g_that_failed_twice_is_replaced(
    tmp_path, monkeypatch
) -> None:
    module = driver()
    calls = prepare(module, monkeypatch, tmp_path, {})
    monkeypatch.setattr(module, "RUNS_DIR", tmp_path / "artifacts")
    write_training(tmp_path, "training", efg_training(tmp_path))
    out = tmp_path / "check_efg"
    out.mkdir()
    module.stage_surface_check_efg(out, "data", "design", "training", 4, False, None)
    failed = "check_small-inner_6003"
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
        module.stage_surface_pack_efg("check_efg", "design", "artifact")
    module.stage_surface_check_replace(out, "data", 4, None)
    assert calls[-1] == [f"{failed}_r1"]
    stored = json.loads((out / module.CHECK_REPLACEMENTS_FILE).read_text(encoding="utf-8"))
    assert stored["replaced"][failed]["unit"] == pytest.approx([-0.4 + 0.02, -0.5, 0.9])
    module.stage_surface_pack_efg("check_efg", "design", "artifact")
    payload = written["artifact"]
    assert payload["check_replacements"] == stored["replaced"]
    assert len(payload["run_records"]) == 65 and payload["cells_concerned"] == []
    runs = payload["sets"]["small-inner"]["intervals"]["30min"]["runs"]
    assert runs[failed]["bed_d50_m"]["anchored_2h"] < 1e-12
