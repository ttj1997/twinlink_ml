"""Transfer study on the stock spray granulator: pools, reserves and the data stage of the driver.

No test here starts Dyssol; the runs of the data stage are replaced by records.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from twinlink_ml.dyssol_dynamic.spray_transfer import (
    PAIRED_POOLS,
    POOLS,
    PROBE_SEED,
    StudySettings,
    StudyStopError,
    pool_members,
    pool_runs,
    study_members,
)

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = StudySettings(
    duration_s=28800.0, class_width_m=2.5e-5, test_form="slow", wall_limit_s=3600.0
)
BY_NAME = {pool.name: pool for pool in POOLS}


def driver():
    name = "_under_test_run_dyssol_sprgran_transfer"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            name, ROOT / "scripts" / "run_dyssol_sprgran_transfer.py"
        )
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


# ------------------------------------------------------------------------------------------ pools


def test_the_pools_are_those_of_the_design() -> None:
    runs = [run for pool in POOLS for run in pool_runs(pool, SETTINGS)]
    assert len(runs) == 84 and len({run.name for run in runs}) == 84
    assert {pool.name: pool.runs for pool in POOLS} == {
        "s_training": 32,
        "s_validation": 8,
        "p_small_calibration": 8,
        "p_large_calibration": 8,
        "p_small_test": 8,
        "p_large_test": 8,
        "pp_tuning": 8,
        "pp_check": 4,
    }
    # the simulation is not disturbed, every plant run is
    assert {run.disturbed for run in runs if run.plant == "S"} == {False}
    assert {run.disturbed for run in runs if run.plant != "S"} == {True}
    # test pools run in the test form the probe chose, all others in the training form
    assert {run.form for run in runs if BY_NAME[run.pool].role == "test"} == {"slow"}
    assert {run.form for run in runs if BY_NAME[run.pool].role == "training"} == {"training"}
    fast = pool_runs(BY_NAME["pp_check"], replace(SETTINGS, test_form="fast"))
    assert {run.form for run in fast} == {"fast"}
    # no seed is shared between pools, their reserves and the probe, except by the paired pools
    paired = {name for pair in PAIRED_POOLS for name in pair[1:]}
    seeds = [
        seed
        for pool in POOLS
        if pool.name not in paired
        for seed in (*pool.seeds(), *pool.seeds(reserve=True))
    ]
    assert len(seeds) == len(set(seeds)) and PROBE_SEED not in seeds


def test_the_two_plants_are_paired_run_by_run() -> None:
    for small, large in PAIRED_POOLS:
        a, b = pool_runs(BY_NAME[small], SETTINGS), pool_runs(BY_NAME[large], SETTINGS)
        assert [run.seed for run in a] == [run.seed for run in b]
        for one, other in zip(a, b, strict=True):
            assert one.plan() == other.plan()
            assert one.disturbance() == other.disturbance()
            assert one.setup().overspray != other.setup().overspray


def test_settings_accept_only_what_the_probe_can_decide() -> None:
    for wrong in (
        {"duration_s": 7200.0},
        {"class_width_m": 1e-4},
        {"test_form": "training"},
        {"wall_limit_s": 0.0},
    ):
        with pytest.raises(ValueError):
            replace(SETTINGS, **wrong)


def test_failed_runs_are_replaced_by_the_reserves_in_order() -> None:
    pool = BY_NAME["p_large_test"]
    assert pool_members(pool, ()) == tuple(range(6000, 6008))
    assert pool_members(pool, {6003}) == (6000, 6001, 6002, 6004, 6005, 6006, 6007, 6008)
    # a reserve that fails as well is passed over
    assert pool_members(pool, {6003, 6008})[-1] == 6009
    with pytest.raises(StudyStopError, match="3 of 8"):
        pool_members(pool, {6001, 6003, 6008})
    # a pool of four may lose one run, not two
    assert pool_members(BY_NAME["pp_check"], {8002}) == (8000, 8001, 8003, 8004)
    with pytest.raises(StudyStopError, match="2 of 4"):
        pool_members(BY_NAME["pp_check"], {8001, 8002})
    # the large pool has two reserves only
    with pytest.raises(StudyStopError, match="reserves do not cover"):
        pool_members(BY_NAME["s_training"], {1000, 1001, 1002})


def test_a_seed_replaced_in_one_plant_is_replaced_in_the_other() -> None:
    members = study_members({"p_large_calibration": {5002}})
    assert members["p_small_calibration"] == members["p_large_calibration"]
    assert 5002 not in members["p_small_calibration"] and 5008 in members["p_small_calibration"]
    assert members["p_small_test"] == tuple(range(6000, 6008))
    assert members["s_training"] == tuple(range(1000, 1032))
    with pytest.raises(StudyStopError):
        study_members({"p_large_test": {6000, 6001}, "p_small_test": {6002}})


# ------------------------------------------------------------------------------------- data stage


def test_the_settings_of_the_probe_must_be_entered_before_the_data_stage(
    tmp_path, monkeypatch
) -> None:
    module = driver()
    empty = tmp_path / "empty.yaml"
    empty.write_text(
        "probe: {duration_s: null, class_width_m: 2.5e-5, test_form: null, wall_limit_s: 3600}\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(module, "CONFIG", empty)
    with pytest.raises(SystemExit, match="duration_s.*test_form"):
        module.load_settings()
    filled = tmp_path / "filled.yaml"
    filled.write_text(
        "probe: {duration_s: 21600, class_width_m: 5.0e-5, test_form: fast, wall_limit_s: 2400}\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(module, "CONFIG", filled)
    assert module.load_settings() == StudySettings(21600.0, 5.0e-5, "fast", 2400.0)
    # the committed file is read without an error about its form
    monkeypatch.undo()
    try:
        module.load_settings()
    except SystemExit as stop:
        assert "not set" in str(stop)


def fake_group(stuck: set[str], calls: list[list[str]]):
    """A stand-in for ``run_group`` that writes a record per run and no Dyssol output."""

    def run_group(out, group, runs, workers, resume, env) -> None:
        calls.append([run.name for run in runs])
        for run in runs:
            record = {
                "spec": {"duration_s": run.duration_s},
                "run": {"returncode": 0, "wall_s": 1.0, "stuck": run.name in stuck},
                "samples": {"bed_d50_m": [4e-4]},
            }
            (out / f"{run.name}.json").write_text(json.dumps(record), encoding="utf-8")
        (out / f"group_{group}.json").write_text(json.dumps({"group": group}), encoding="utf-8")

    return run_group


def prepare(module, monkeypatch, tmp_path, stuck: set[str]) -> list[list[str]]:
    calls: list[list[str]] = []
    (tmp_path / module.base.SUPPLEMENTED_DB).write_text("", encoding="utf-8")
    monkeypatch.setattr(module, "load_settings", lambda: SETTINGS)
    monkeypatch.setattr(module, "run_group", fake_group(stuck, calls))
    monkeypatch.setattr(module.base, "require_dyssol_start", lambda: None)
    monkeypatch.setattr(module.chain, "environment", lambda: {"provenance": {}})
    return calls


def test_the_data_stage_replaces_a_stuck_run_in_both_plants(tmp_path, monkeypatch) -> None:
    module = driver()
    calls = prepare(module, monkeypatch, tmp_path, {"p_large_test_6003"})
    module.stage_data(tmp_path, 4, False, None)
    assert len(calls[0]) == 84
    assert sorted(calls[1]) == ["p_large_test_6008", "p_small_test_6008"]
    assert len(calls) == 2
    summary = json.loads((tmp_path / "data_members.json").read_text(encoding="utf-8"))
    assert summary["replaced"] == {"p_large_test": [6003]}
    assert summary["members"]["p_small_test"] == summary["members"]["p_large_test"]
    assert 6003 not in summary["members"]["p_small_test"]
    # a second call without --resume refuses; with it nothing is left to run
    with pytest.raises(SystemExit, match="--resume"):
        module.stage_data(tmp_path, 4, False, None)
    module.stage_data(tmp_path, 4, True, None)
    assert len(calls) == 2


def test_the_data_stage_stops_by_the_rule_of_the_design(tmp_path, monkeypatch) -> None:
    module = driver()
    stuck = {"pp_check_8001", "pp_check_8002"}
    prepare(module, monkeypatch, tmp_path, stuck)
    with pytest.raises(SystemExit, match="stop rule of the design: pp_check: 2 of 4"):
        module.stage_data(tmp_path, 4, False, None)
    (stopped,) = tmp_path.glob("data_stopped_*.json")
    assert json.loads(stopped.read_text(encoding="utf-8"))["failed"] == {"pp_check": [8001, 8002]}
    assert not (tmp_path / "data_members.json").exists()


def test_a_dry_run_of_the_data_stage_covers_all_units_and_replaces_nothing(
    tmp_path, monkeypatch
) -> None:
    module = driver()
    calls = prepare(module, monkeypatch, tmp_path, {"s_training_1000"})
    module.stage_data(tmp_path, 4, False, 150.0)
    assert len(calls) == 1 and len(calls[0]) == 84
    record = json.loads((tmp_path / "s_validation_4000.json").read_text(encoding="utf-8"))
    assert record["spec"]["duration_s"] == 150.0
    summary = json.loads((tmp_path / "data_members.json").read_text(encoding="utf-8"))
    assert summary["dry_seconds"] == 150.0 and summary["replaced"] == {"s_training": [1000]}
    assert with_workers_refused(module, tmp_path)


def with_workers_refused(module, out: Path) -> bool:
    try:
        module.stage_data(out, 9, True, None)
    except SystemExit as stop:
        return "at most 8" in str(stop)
    return False


# ----------------------------------------------------- second call next to a running data stage

TAIL = ["p_small_test", "p_large_test", "pp_tuning", "pp_check"]


def prepare_pools(module, monkeypatch, tmp_path) -> list[str]:
    """``run_one`` replaced by a stand-in that writes a record; returns the names it was given."""
    started: list[str] = []
    (tmp_path / module.base.SUPPLEMENTED_DB).write_text("", encoding="utf-8")
    monkeypatch.setattr(module, "load_settings", lambda: SETTINGS)
    monkeypatch.setattr(module.base, "require_dyssol_start", lambda: None)
    monkeypatch.setattr(module.chain, "environment", lambda: {"provenance": {}})

    def run_one(out, run, resume, workers, env) -> None:
        assert not resume and (out / run.name).is_dir()  # the folder is the claim of the run
        started.append(run.name)
        (out / f"{run.name}.json").write_text("{}", encoding="utf-8")

    monkeypatch.setattr(module, "run_one", run_one)
    return started


def before_the_tail() -> list[str]:
    names = [pool.name for pool in POOLS if pool.name not in TAIL]
    return [f"{pool.name}_{seed}" for pool in POOLS if pool.name in names for seed in pool.seeds()]


def test_the_second_call_takes_the_last_pools_the_short_runs_first(tmp_path, monkeypatch) -> None:
    module = driver()
    started = prepare_pools(module, monkeypatch, tmp_path)
    for pools in (["pp_tuning"], ["pp_check", "pp_tuning"], ["s_training"], []):
        with pytest.raises(SystemExit, match="tail of the order"):
            module.stage_data_pools(tmp_path, pools, 4)
    with pytest.raises(SystemExit, match="at most 4"):
        module.stage_data_pools(tmp_path, TAIL, 5)
    (tmp_path / "pp_check_8001").mkdir()  # begun by somebody else: not touched
    module.stage_data_pools(tmp_path, TAIL, 1)
    assert len(started) == 27 and "pp_check_8001" not in started
    assert [name.rsplit("_", 1)[0] for name in started[:19]] == (
        ["p_small_test"] * 8 + ["p_large_test"] * 8 + ["pp_check"] * 3
    )
    assert all(name.startswith("pp_tuning_") for name in started[19:])
    (group,) = tmp_path.glob("group_data_pools_*.json")
    summary = json.loads(group.read_text(encoding="utf-8"))
    assert summary["runs"] == started and summary["left_to_the_main_call"] == ["pp_check_8001"]
    # the main call does not count this file among its rounds
    assert not list(tmp_path.glob("group_data_round_*.json"))
    assert not (tmp_path / "data_members.json").exists()


def test_the_second_call_starts_nothing_once_the_main_call_is_near(tmp_path, monkeypatch) -> None:
    module = driver()
    started = prepare_pools(module, monkeypatch, tmp_path)
    before = before_the_tail()
    assert len(before) == 56
    # the main call has begun all but 11 of the runs before these pools: one too few
    for name in before[: -(module.AHEAD_RUNS - 1)]:
        (tmp_path / name).mkdir()
    module.stage_data_pools(tmp_path, TAIL, 4)
    assert started == []
    # with 12 left it starts
    (tmp_path / before[-module.AHEAD_RUNS]).rmdir()
    module.stage_data_pools(tmp_path, TAIL, 4)
    assert len(started) == 28


def test_the_stop_file_ends_the_starts_of_the_second_call(tmp_path, monkeypatch) -> None:
    module = driver()
    started = prepare_pools(module, monkeypatch, tmp_path)
    (tmp_path / module.STOP_FILE).write_text("", encoding="utf-8")
    module.stage_data_pools(tmp_path, TAIL, 4)
    assert started == []
    (group,) = tmp_path.glob("group_data_pools_*.json")
    assert len(json.loads(group.read_text(encoding="utf-8"))["left_to_the_main_call"]) == 28


# --------------------------------------------- foreign load and the records of an earlier call

CUT = {
    "returncode": -9,
    "wall_s": 5400.0,
    "stuck": False,
    "stopped_at_wall_limit": True,
    "last_logged_process_s": 20000.0,
}


def test_a_run_cut_under_foreign_load_is_told_from_a_stuck_one() -> None:
    module = driver()
    windows = [(1000.0, 2000.0)]
    cut = {"run": dict(CUT)}
    # began at 600, ended at 6000: overlaps the window
    assert module.cut_under_foreign_load(cut, 6000.0, windows)
    assert module.cut_under_foreign_load(cut, 7399.0, windows)
    # began after the window, or no window at all
    assert not module.cut_under_foreign_load(cut, 7401.0, windows)
    assert not module.cut_under_foreign_load(cut, 6000.0, [])
    # the rule of the stuck run stays; a start that never began and a finished run are not meant
    assert not module.cut_under_foreign_load({"run": {**CUT, "stuck": True}}, 6000.0, windows)
    never = {"run": {**CUT, "wall_s": 120.0, "last_logged_process_s": None}}
    assert not module.cut_under_foreign_load(never, 1500.0, windows)
    done = {"run": {**CUT, "returncode": 0, "stopped_at_wall_limit": False}}
    assert not module.cut_under_foreign_load(done, 6000.0, windows)


def test_the_windows_of_foreign_load_are_read_from_the_yaml(tmp_path, monkeypatch) -> None:
    module = driver()
    config = tmp_path / "config.yaml"
    config.write_text(
        "data:\n  foreign_load:\n"
        '    - {from: "2026-12-03T17:03:00", to: "2026-12-03T17:46:30", what: other work}\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(module, "CONFIG", config)
    ((start, end),) = module.foreign_load_windows()
    assert end - start == 43 * 60 + 30
    config.write_text("probe: {}\n", encoding="utf-8")
    assert module.foreign_load_windows() == []
    # the committed file is read
    monkeypatch.undo()
    assert all(end > start for start, end in module.foreign_load_windows())


def all_records(module, monkeypatch, tmp_path) -> list[list[str]]:
    """A folder with the 84 records of a finished first round and no summary of the members."""
    calls = prepare(module, monkeypatch, tmp_path, set())
    monkeypatch.setattr(module, "foreign_load_windows", lambda: [])
    module.stage_data(tmp_path, 4, False, None)
    (tmp_path / "data_members.json").unlink()
    calls.clear()
    return calls


def test_a_run_cut_under_foreign_load_is_computed_again_without_a_reserve(
    tmp_path, monkeypatch
) -> None:
    module = driver()
    calls = all_records(module, monkeypatch, tmp_path)
    record = tmp_path / "p_large_calibration_5003.json"
    record.write_text(json.dumps({"run": dict(CUT)}), encoding="utf-8")
    ended = record.stat().st_mtime
    monkeypatch.setattr(module, "foreign_load_windows", lambda: [(ended - 60.0, ended + 60.0)])
    module.stage_data(tmp_path, 4, True, None)
    assert calls == [["p_large_calibration_5003"]]
    aside = json.loads((tmp_path / "p_large_calibration_5003.foreign_load_1.json").read_text())
    assert aside["run"]["stopped_at_wall_limit"]
    summary = json.loads((tmp_path / "data_members.json").read_text(encoding="utf-8"))
    assert summary["replaced"] == {}
    assert 5003 in summary["members"]["p_large_calibration"]


def test_a_run_cut_without_foreign_load_is_replaced_also_on_a_later_call(
    tmp_path, monkeypatch
) -> None:
    module = driver()
    calls = all_records(module, monkeypatch, tmp_path)
    record = tmp_path / "p_large_calibration_5003.json"
    record.write_text(json.dumps({"run": dict(CUT)}), encoding="utf-8")
    # the earlier call ended before it read this record: the later call replaces the run
    module.stage_data(tmp_path, 4, True, None)
    assert [sorted(call) for call in calls] == [
        ["p_large_calibration_5008", "p_small_calibration_5008"]
    ]
    assert not list(tmp_path.glob("*.foreign_load_*.json"))
    summary = json.loads((tmp_path / "data_members.json").read_text(encoding="utf-8"))
    assert summary["replaced"] == {"p_large_calibration": [5003]}


# ------------------------------------------------------------------------- reserve runs ahead


def test_reserve_runs_are_computed_ahead_only_in_a_folder_of_their_own(
    tmp_path, monkeypatch
) -> None:
    module = driver()
    calls: list[tuple[str, list[str], int, bool]] = []
    monkeypatch.setattr(module, "load_settings", lambda: SETTINGS)
    monkeypatch.setattr(module.base, "require_dyssol_start", lambda: None)
    monkeypatch.setattr(module.chain, "environment", lambda: {"provenance": {}})
    monkeypatch.setattr(
        module,
        "run_group",
        lambda _out, group, runs, workers, resume, _env: calls.append(
            (group, [run.name for run in runs], workers, resume)
        ),
    )
    pair = ["p_small_calibration", "p_large_calibration"]
    with pytest.raises(SystemExit, match="database"):
        module.stage_data_ahead(tmp_path, pair, [5008], 2)
    (tmp_path / module.base.SUPPLEMENTED_DB).write_text("", encoding="utf-8")
    module.stage_data_ahead(tmp_path, pair, [5008], 2)
    # the runs are those the data stage makes of the reserve seed, in both plants
    expected = [run for name in pair for run in pool_runs(BY_NAME[name], SETTINGS, [5008])]
    assert calls == [("data_ahead_1", [run.name for run in expected], 2, True)]
    assert calls[0][1] == ["p_small_calibration_5008", "p_large_calibration_5008"]
    # a seed that is no reserve of the pool, an unknown pool, too many processes
    with pytest.raises(SystemExit, match="not reserve seeds"):
        module.stage_data_ahead(tmp_path, pair, [5003], 2)
    with pytest.raises(SystemExit, match="unknown pools"):
        module.stage_data_ahead(tmp_path, ["p_calibration"], [5008], 2)
    with pytest.raises(SystemExit, match="at most"):
        module.stage_data_ahead(tmp_path, pair, [5008], 5)
    # its own records (also of a start that never began) do not block a second call ...
    (tmp_path / "p_small_calibration_5008.json").write_text("{}", encoding="utf-8")
    (tmp_path / "p_large_calibration_5008.never_started_1.json").write_text("{}", encoding="utf-8")
    module.stage_data_ahead(tmp_path, pair, [5008], 2)
    assert len(calls) == 2
    # ... the record of any other run does: the folder of a data stage is refused
    (tmp_path / "p_small_calibration_5001.json").write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit, match="folder of its own"):
        module.stage_data_ahead(tmp_path, pair, [5008], 2)
    (tmp_path / "p_small_calibration_5001.json").unlink()
    (tmp_path / "data_members.json").write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit, match="folder of its own"):
        module.stage_data_ahead(tmp_path, pair, [5008], 2)
    assert len(calls) == 2


def test_a_call_beside_a_halted_one_starts_what_is_left_and_the_reserves(
    tmp_path, monkeypatch
) -> None:
    module = driver()
    calls = all_records(module, monkeypatch, tmp_path)
    with pytest.raises(SystemExit, match="summary of a finished data stage"):
        (tmp_path / "data_members.json").write_text("{}", encoding="utf-8")
        module.stage_data_beside(tmp_path, 5)
    (tmp_path / "data_members.json").unlink()
    never = {"run": {**CUT, "wall_s": 120.0, "last_logged_process_s": None}}
    stuck = {"run": {**CUT, "stuck": True}}
    # the state of a halted call: one run stuck, three are being computed (a folder, no
    # record), one start never began, one run was never reached
    (tmp_path / "p_small_calibration_5003.json").write_text(json.dumps(stuck), encoding="utf-8")
    for name in (
        "p_large_calibration_5002",
        "p_large_calibration_5003",
        "p_large_calibration_5005",
    ):
        (tmp_path / f"{name}.json").unlink()
        (tmp_path / name).mkdir()
    (tmp_path / "p_large_calibration_5006.json").write_text(json.dumps(never), encoding="utf-8")
    (tmp_path / "p_large_calibration_5006").mkdir()
    (tmp_path / "p_small_test_6004.json").write_text(json.dumps(never), encoding="utf-8")
    (tmp_path / "p_large_calibration_5007.json").unlink()
    module.stage_data_beside(tmp_path, 5)
    # the short run first; the reserve seed in both plants; the runs of the other call untouched
    assert calls == [
        [
            "p_small_test_6004",
            "p_small_calibration_5008",
            "p_large_calibration_5006",
            "p_large_calibration_5007",
            "p_large_calibration_5008",
        ]
    ]
    assert not (tmp_path / "p_large_calibration_5002.json").exists()
    assert not (tmp_path / "p_large_calibration_5003.json").exists()
    assert (tmp_path / "group_data_beside_1.json").exists()
    assert not (tmp_path / "data_members.json").exists()
    # nothing is left: a second call starts nothing (and makes no start of DyssolC)
    monkeypatch.setattr(module.base, "require_dyssol_start", lambda: pytest.fail("a start"))
    module.stage_data_beside(tmp_path, 5)
    assert len(calls) == 1
    with pytest.raises(SystemExit, match="at most"):
        module.stage_data_beside(tmp_path, 9)
    # the main stage then finds its members from the records: 5003 replaced in both plants
    for name in ("p_large_calibration_5002", "p_large_calibration_5005"):
        done = json.loads((tmp_path / "p_small_calibration_5001.json").read_text(encoding="utf-8"))
        (tmp_path / f"{name}.json").write_text(json.dumps(done), encoding="utf-8")
    # (it only reads the records, so it makes no start of DyssolC either)
    monkeypatch.setattr(module.chain, "environment", lambda: pytest.fail("a start"))
    module.stage_data(tmp_path, 4, True, None)
    summary = json.loads((tmp_path / "data_members.json").read_text(encoding="utf-8"))
    assert summary["replaced"] == {"p_small_calibration": [5003]}
    for pool in ("p_small_calibration", "p_large_calibration"):
        assert summary["members"][pool] == [5000, 5001, 5002, 5004, 5005, 5006, 5007, 5008]
    assert len(calls) == 1
