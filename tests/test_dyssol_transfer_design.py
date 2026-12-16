"""Transfer study on the stock spray granulator: the star design of arm E and its stage.

No test here starts Dyssol; the runs of the stage are replaced by records.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from dataclasses import asdict
from pathlib import Path

import pytest

from twinlink_ml.dyssol_dynamic.runner import STOPPED_BY_RULE, TIMEOUT_RETURNCODE, run_script
from twinlink_ml.dyssol_dynamic.spray_transfer import (
    POOLS,
    StudySettings,
    pool_runs,
    star_points,
    star_runs,
)

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = StudySettings(
    duration_s=28800.0, class_width_m=2.5e-5, test_form="fast", wall_limit_s=7200.0
)
SEEDS = {
    "calibration": [5000, 5001, 5002, 5004, 5005, 5006, 5007, 5008],
    "test": list(range(6000, 6008)),
}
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


def test_the_star_design_runs_every_point_on_every_plan_of_the_main_plants() -> None:
    runs = star_runs(SETTINGS, SEEDS)
    assert len(runs) == 112 and len({run.name for run in runs}) == 112
    # the short runs (test plans) first, the 7 points of a plan one after the other
    assert [run.pool for run in runs] == ["star_test"] * 56 + ["star_calibration"] * 56
    for first in range(0, 112, 7):
        plan = runs[first : first + 7]
        assert len({run.seed for run in plan}) == 1
        assert [run.plant for run in plan] == [f"star:{point}" for point in star_points()]
        assert [run.constants() for run in plan] == list(star_points().values())
    # no disturbance, and the settings of the study
    assert {run.disturbed for run in runs} == {False}
    assert all(run.disturbance()[0] is None for run in runs)
    assert {run.duration_s for run in runs} == {28800.0}
    assert {run.wall_limit_s for run in runs} == {7200.0}
    assert {run.form for run in runs if run.pool == "star_test"} == {"fast"}
    assert {run.form for run in runs if run.pool == "star_calibration"} == {"training"}
    # a run of the star design has the excitation plan of the plant runs of its seed
    by_seed = {run.seed: run for run in runs if run.plant == "star:centre"}
    for pool, role in (("p_large_calibration", "calibration"), ("p_small_test", "test")):
        for plant_run in pool_runs(BY_NAME[pool], SETTINGS, SEEDS[role]):
            assert by_seed[plant_run.seed].plan() == plant_run.plan()
    with pytest.raises(ValueError, match="seeds must be given"):
        star_runs(SETTINGS, {"test": [6000]})


def fake_group(failing: dict[str, int], calls: list[list[str]]):
    """A stand-in for ``run_group``: a record per run; ``failing``: attempts of a run that stick."""

    def run_group(out, group, runs, workers, resume, env) -> None:
        calls.append([run.name for run in runs])
        for run in runs:
            stuck = failing.get(run.name, 0) > 0
            if stuck:
                failing[run.name] -= 1
            record = {
                "spec": {"duration_s": run.duration_s},
                "run": {"returncode": 0, "wall_s": 1.0, "stuck": stuck},
                "samples": {"bed_d50_m": [4e-4]},
            }
            (out / f"{run.name}.json").write_text(json.dumps(record), encoding="utf-8")
        (out / f"group_{group}.json").write_text(json.dumps({"group": group}), encoding="utf-8")

    return run_group


def prepare(
    module, monkeypatch, tmp_path, failing: dict[str, int], **members: object
) -> list[list[str]]:
    calls: list[list[str]] = []
    data = tmp_path / "data"
    data.mkdir()
    (data / module.base.SUPPLEMENTED_DB).write_text("database", encoding="utf-8")
    summary = {
        "settings": asdict(SETTINGS),
        "dry_seconds": None,
        "members": {
            "p_small_calibration": SEEDS["calibration"],
            "p_large_calibration": SEEDS["calibration"],
            "p_small_test": SEEDS["test"],
            "p_large_test": SEEDS["test"],
        },
        **members,
    }
    (data / "data_members.json").write_text(json.dumps(summary), encoding="utf-8")
    (tmp_path / "design").mkdir()
    monkeypatch.setattr(module, "load_settings", lambda: SETTINGS)
    monkeypatch.setattr(module, "run_group", fake_group(failing, calls))
    monkeypatch.setattr(module.base, "output_dir", lambda name: tmp_path / name)
    monkeypatch.setattr(module.base, "require_dyssol_start", lambda: None)
    monkeypatch.setattr(module.chain, "environment", lambda: {"provenance": {}})
    return calls


def test_the_design_stage_runs_the_star_design_on_the_plans_of_the_data_stage(
    tmp_path, monkeypatch
) -> None:
    module = driver()
    calls = prepare(module, monkeypatch, tmp_path, {})
    out = tmp_path / "design"
    module.stage_design(out, "data", 8, False, None)
    assert len(calls) == 1 and len(calls[0]) == 112
    assert calls[0][0] == "star_test_6000_centre"
    assert "star_calibration_5008_overspray_high" in calls[0]
    assert not any("_5003_" in name for name in calls[0])
    # the database is the file of the data stage
    assert (out / module.base.SUPPLEMENTED_DB).read_text(encoding="utf-8") == "database"
    summary = json.loads((out / "design_members.json").read_text(encoding="utf-8"))
    assert summary["failed"] == [] and len(summary["runs"]) == 112
    assert summary["seeds"] == SEEDS and len(summary["points"]) == 7
    assert summary["data_folder"] == "data" and summary["dry_seconds"] is None
    # a second call without --resume refuses; with it nothing is left to run
    with pytest.raises(SystemExit, match="--resume"):
        module.stage_design(out, "data", 8, False, None)
    module.stage_design(out, "data", 8, True, None)
    assert len(calls) == 1
    with pytest.raises(SystemExit, match="at most 8"):
        module.stage_design(out, "data", 9, True, None)
    # another database in the folder is refused
    (out / module.base.SUPPLEMENTED_DB).write_text("other", encoding="utf-8")
    with pytest.raises(SystemExit, match="is not the database"):
        module.stage_design(out, "data", 8, True, None)


def test_a_failed_run_of_the_star_design_is_computed_once_more_and_then_reported(
    tmp_path, monkeypatch
) -> None:
    module = driver()
    once, twice = "star_test_6001_centre", "star_calibration_5004_overspray_low"
    calls = prepare(module, monkeypatch, tmp_path, {once: 1, twice: 2})
    out = tmp_path / "design"
    with pytest.raises(SystemExit, match=f"failed twice: .*{twice}"):
        module.stage_design(out, "data", 4, False, None)
    assert len(calls) == 2 and sorted(calls[1]) == sorted([once, twice])
    assert (out / f"{once}.failed_1.json").exists() and (out / f"{twice}.failed_1.json").exists()
    summary = json.loads((out / "design_members.json").read_text(encoding="utf-8"))
    assert summary["failed"] == [twice]
    # a later call repeats nothing more
    with pytest.raises(SystemExit, match="failed twice"):
        module.stage_design(out, "data", 4, True, None)
    assert len(calls) == 2


def test_a_dry_run_of_the_design_stage_covers_all_units_and_repeats_nothing(
    tmp_path, monkeypatch
) -> None:
    module = driver()
    calls = prepare(module, monkeypatch, tmp_path, {"star_test_6000_centre": 1})
    out = tmp_path / "design"
    module.stage_design(out, "data", 4, False, 150.0)
    assert len(calls) == 1 and len(calls[0]) == 112
    record = json.loads((out / "star_calibration_5000_centre.json").read_text(encoding="utf-8"))
    assert record["spec"]["duration_s"] == 150.0
    summary = json.loads((out / "design_members.json").read_text(encoding="utf-8"))
    assert summary["dry_seconds"] == 150.0 and summary["failed"] == ["star_test_6000_centre"]


def test_the_design_stage_refuses_a_data_folder_that_does_not_fit(tmp_path, monkeypatch) -> None:
    module = driver()
    prepare(module, monkeypatch, tmp_path, {}, dry_seconds=150.0)
    with pytest.raises(SystemExit, match="dry run"):
        module.stage_design(tmp_path / "design", "data", 4, False, None)
    other = {**asdict(SETTINGS), "wall_limit_s": 5400.0}
    (tmp_path / "data" / "data_members.json").write_text(
        json.dumps(
            {
                "settings": other,
                "dry_seconds": None,
                "members": {},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(SystemExit, match="settings"):
        module.stage_design(tmp_path / "design", "data", 4, False, None)


def test_a_run_that_failed_twice_is_replaced_by_a_run_at_a_moved_point(
    tmp_path, monkeypatch
) -> None:
    module = driver()
    twice = "star_calibration_5004_overspray_low"
    centre = "star_test_6002_centre"
    # the first candidate of one run sticks, in the dry run and in the stage
    failing = {twice: 2, centre: 2, f"{twice}_r1": 2}
    calls = prepare(module, monkeypatch, tmp_path, failing)
    out = tmp_path / "design"
    with pytest.raises(SystemExit, match="failed twice"):
        module.stage_design(out, "data", 4, False, None)
    with pytest.raises(SystemExit, match="have no replacement"):
        module.design_source("design", "data")
    # a dry run: the first candidate of every failed run, in a folder of its own
    module.stage_design_replace(out, "data", 4, 150.0)
    assert sorted(calls[-1]) == sorted([f"{centre}_r1", f"{twice}_r1"])
    dry = tmp_path / "design_replace_dry"
    record = json.loads((dry / f"{centre}_r1.json").read_text(encoding="utf-8"))
    assert record["spec"]["duration_s"] == 150.0
    assert (
        not (out / module.REPLACEMENTS_FILE).exists() and not (out / f"{centre}_r1.json").exists()
    )
    # the stage: candidate by candidate; a replacement that fails is not repeated
    before = len(calls)
    module.stage_design_replace(out, "data", 4, None)
    assert [sorted(call) for call in calls[before:]] == [
        sorted([f"{centre}_r1", f"{twice}_r1"]),
        [f"{twice}_r2"],
    ]
    stored = json.loads((out / module.REPLACEMENTS_FILE).read_text(encoding="utf-8"))
    assert stored["step"] == 0.02 and stored["not_replaced"] == []
    assert stored["replaced"][centre]["run"] == f"{centre}_r1"
    assert stored["replaced"][centre]["unit"] == [0.02, 0.0, 0.0]
    assert stored["replaced"][centre]["constants"]["overspray"] == pytest.approx(0.1275)
    assert stored["replaced"][twice]["run"] == f"{twice}_r2"
    assert stored["replaced"][twice]["unit"] == pytest.approx([-0.96, 0.0, 0.0])
    assert [row["failed"] for row in stored["attempts"][twice]] == [True, False]
    # three times the longest finished run of the pool (1 s in the stand-in), below the limit
    assert stored["wall_limit_s"] == {"star_test": 3.0, "star_calibration": 3.0}
    record = json.loads((out / f"{centre}_r1.json").read_text(encoding="utf-8"))
    assert record["spec"]["duration_s"] == 28800.0
    # the folder is now taken, and a second call starts nothing
    assert module.design_source("design", "data") == out
    assert module.design_replacements(out) == stored["replaced"]
    module.stage_design_replace(out, "data", 4, None)
    assert len(calls) == before + 2
    with pytest.raises(SystemExit, match="at most 8"):
        module.stage_design_replace(out, "data", 9, None)


def test_a_run_whose_candidates_all_fail_ends_the_replacement_with_its_name(
    tmp_path, monkeypatch
) -> None:
    module = driver()
    centre = "star_test_6000_centre"
    failing = {centre: 2, **{f"{centre}_r{k}": 1 for k in range(1, 7)}}
    calls = prepare(module, monkeypatch, tmp_path, failing)
    out = tmp_path / "design"
    with pytest.raises(SystemExit, match="failed twice"):
        module.stage_design(out, "data", 4, False, None)
    before = len(calls)
    with pytest.raises(SystemExit, match=f"without a replacement: .*{centre}"):
        module.stage_design_replace(out, "data", 4, None)
    assert calls[before:] == [[f"{centre}_r{k}"] for k in range(1, 7)]
    stored = json.loads((out / module.REPLACEMENTS_FILE).read_text(encoding="utf-8"))
    assert stored["replaced"] == {} and stored["not_replaced"] == [centre]
    assert len(stored["attempts"][centre]) == 6
    with pytest.raises(SystemExit, match="have no replacement"):
        module.design_source("design", "data")


def test_the_replacement_refuses_a_folder_without_a_failed_run(tmp_path, monkeypatch) -> None:
    module = driver()
    prepare(module, monkeypatch, tmp_path, {})
    out = tmp_path / "design"
    module.stage_design(out, "data", 4, False, None)
    with pytest.raises(SystemExit, match="no run that failed twice"):
        module.stage_design_replace(out, "data", 4, None)


def test_a_log_whose_last_process_time_is_repeated_stands_still() -> None:
    module = driver()
    moving = "".join(f"  {t:.6f} [s]\n" for t in range(200))
    assert not module.stands_still(moving) and not module.stands_still("no time yet\n")
    stuck = moving + "  618.361485 [s]\n" * 60
    assert not module.stands_still(stuck)
    assert module.stands_still(stuck + "  618.361485 [s]\n")
    # the rule of the record (more than 20 repeats) holds for every log that is stopped
    assert module.LIVE_STUCK_REPEATS > module.STUCK_REPEATS
    assert module.logged_times(stuck)["stuck"]


@pytest.mark.skipif(sys.platform != "win32", reason="a .cmd file stands in for DyssolC")
def test_a_run_is_stopped_by_a_rule_on_its_output_while_it_runs(tmp_path) -> None:
    def script(name: str) -> Path:
        folder = tmp_path / name
        (folder / "cache").mkdir(parents=True)
        (folder / "script.txt").write_text("JOB\n", encoding="utf-8")
        return folder / "script.txt"

    binaries = tmp_path / "bin"
    binaries.mkdir()
    still = binaries / "still.cmd"
    still.write_text(
        "@echo off\r\necho   100.000000 [s]\r\n:again\r\necho   618.361485 [s]\r\n"
        "ping -n 2 127.0.0.1 > nul\r\ngoto again\r\n",
        encoding="ascii",
    )
    ends = binaries / "ends.cmd"
    ends.write_text(
        "@echo off\r\necho   100.000000 [s]\r\nping -n 2 127.0.0.1 > nul\r\n"
        "echo   200.000000 [s]\r\n",
        encoding="ascii",
    )

    def three_times(log: str) -> bool:
        return log.count("618.361485 [s]") >= 3

    stopped = run_script(still, script("still"), 60.0, 30.0, poll_s=0.2, stop_when=three_times)
    assert stopped.returncode == TIMEOUT_RETURNCODE and stopped.messages == (STOPPED_BY_RULE,)
    assert stopped.wall_s < 30.0
    log = (tmp_path / "still" / "dyssol.log").read_text(encoding="utf-8")
    assert "100.000000 [s]" in log and log.count("618.361485 [s]") >= 3
    # a run that ends is not touched, and the wall-time limit still holds
    done = run_script(ends, script("ends"), 60.0, 30.0, poll_s=0.2, stop_when=three_times)
    assert done.returncode == 0 and done.messages == ()
    assert "200.000000 [s]" in (tmp_path / "ends" / "dyssol.log").read_text(encoding="utf-8")
    slow = run_script(still, script("slow"), 1.0, 30.0, poll_s=0.2, stop_when=lambda _log: False)
    assert slow.returncode == TIMEOUT_RETURNCODE
    assert slow.messages == ("Error: stopped at the wall-time limit of 1 s",)
