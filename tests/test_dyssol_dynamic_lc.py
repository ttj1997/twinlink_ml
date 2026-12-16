"""Learning curves on dynamic Dyssol data: data source, cells, N*, reading.

No test here needs the Dyssol installation; the runs are replaced by a first-order response to
the excitation plan.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from twinlink_ml.data.splits import SplitName
from twinlink_ml.data.windows import TrajectoryWindowDataset
from twinlink_ml.dyssol_dynamic import learning_curve as lc
from twinlink_ml.dyssol_dynamic.datasource import (
    ACTION_NAMES,
    ROLES,
    TARGET_NAMES,
    TEST_CONSTANT,
    TEST_EXCITED,
    TRAIN,
    VALIDATION,
    DyssolData,
    PoolPlan,
    build_trajectory,
    constant_plan,
    dryer_signals,
    grid_loss,
    study_spec,
)
from twinlink_ml.dyssol_dynamic.export import parse_export
from twinlink_ml.dyssol_dynamic.flowsheets import (
    DRYER_COMPOUNDS,
    GAS_FLOW,
    LIQUID_FEED,
    DryerSetup,
    default_plan,
    dryer_script,
)

ROOT = Path(__file__).resolve().parents[1]
SMALL = PoolPlan(duration_s=3000.0, n_train=6, n_validation=2, n_test_excited=3, n_test_constant=2)
START_UP = 500.0


def _fake_grid(plan, duration: float) -> dict[str, np.ndarray]:
    """A stand-in for a Dyssol run: every target is a first-order response to the inputs."""
    time_s = np.arange(round(duration) + 1, dtype=np.float64)
    grid = {"time_s": time_s}
    scaled = []
    for channel, name in zip(default_plan(0, 1000.0).channels, ACTION_NAMES, strict=True):
        grid[name] = plan.applied(name, time_s)
        scaled.append((grid[name] - channel.low) / (channel.high - channel.low))
    drive = np.stack(scaled)
    weights = np.array([[1.0, 0.5, -1.0], [0.8, -0.3, 0.2], [0.2, 0.9, 0.1], [-0.4, 0.6, 1.0]])
    for row, (target, tau) in enumerate(zip(TARGET_NAMES, (200.0, 150.0, 20.0, 60.0), strict=True)):
        forcing = weights[row] @ drive
        state = np.empty_like(time_s)
        state[0] = 0.0
        for i in range(1, time_s.size):
            state[i] = state[i - 1] + (forcing[i] - state[i - 1]) / tau
        grid[target] = state
    return grid


def _small_data() -> DyssolData:
    runs = SMALL.runs()
    grids = {run.run_id: _fake_grid(run.plan, SMALL.duration_s) for run in runs}
    trajectory = build_trajectory(runs, grids, sample_time_s=25.0, start_up_s=START_UP)
    spec = study_spec(SMALL, start_up_s=START_UP, history_length=8, horizon=6, stride=4)
    roles = {role: tuple(r.run_id for r in runs if r.role == role) for role in ROLES}
    return DyssolData(trajectory, spec, roles, "test")


def test_constant_plan_is_one_hold_inside_the_inner_range_and_gives_a_script() -> None:
    plan = constant_plan(seed=7, duration_s=7200.0, edge_s=5.0, inner_fraction=0.6)
    reference = default_plan(7, 7200.0, 5.0)
    for channel, wide in zip(plan.channels, reference.channels, strict=True):
        starts, levels = plan.schedule(channel.name)
        assert starts.tolist() == [0.0]
        margin = 0.2 * (wide.high - wide.low)
        assert wide.low + margin <= levels[0] <= wide.high - margin
        assert np.ptp(plan.applied(channel.name, np.linspace(0.0, 7200.0, 50))) == 0.0
    assert plan.step_times().size == 0
    keys = {name: f"KEY{i}" for i, name in enumerate(DRYER_COMPOUNDS)}
    script = dryer_script(
        DryerSetup(),
        plan,
        compound_keys=keys,
        materials_db=Path("m.dmdb"),
        models_dir=Path("units"),
        result=Path("r.dflw"),
        export=Path("e.txt"),
    )
    assert script.count("SIMULATION_TIME 7200\n") == 1
    with pytest.raises(ValueError, match="inner_fraction"):
        constant_plan(1, 7200.0, 5.0, 0.0)


def test_pools_have_seeds_of_their_own_and_a_fingerprint() -> None:
    pool = PoolPlan()
    runs = pool.runs()
    assert [sum(r.role == role for r in runs) for role in ROLES] == [64, 16, 16, 8]
    assert len({r.seed for r in runs}) == len(runs) == 104
    assert len({r.run_id for r in runs}) == 104
    assert all(r.plan.edge_s == 5.0 and r.plan.duration_s == 7200.0 for r in runs)
    assert all(r.plan.step_times().size == 0 for r in runs if r.role == TEST_CONSTANT)
    assert all(r.plan.step_times().size > 10 for r in runs if r.role != TEST_CONSTANT)
    assert pool.fingerprint == PoolPlan().fingerprint
    assert pool.fingerprint != dataclasses.replace(pool, train_first_seed=1001).fingerprint
    with pytest.raises(ValueError, match="share a seed"):
        PoolPlan(validation_first_seed=1010)


def test_dryer_signals_are_those_of_the_probe() -> None:
    path = ROOT / "scripts" / "run_dyssol_dynamic_probe.py"
    sys.path.insert(0, str(path.parent / "verify"))
    spec = importlib.util.spec_from_file_location("probe_script", path)
    assert spec is not None and spec.loader is not None
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)
    rng = np.random.default_rng(3)
    times = [0.0, 0.4, 1.0, 2.5, 4.0]
    lines = []
    for stream in ("Wet", "Gas", "Product", "Exhaust"):
        for key, width in (("STREAM_OVERALLS", 3), ("STREAM_PHASES", 3), ("STREAM_COMPOUNDS", 4)):
            numbers = " ".join(
                f"{t} " + " ".join(f"{v:.6f}" for v in rng.uniform(0.1, 1.0, width)) for t in times
            )
            lines.append(f'{key} "{stream}" {numbers}')
    data = parse_export("\n".join(lines), phases=3, compounds=4, classes=10)
    grid = np.linspace(0.0, 4.0, 9)
    ours, theirs = dryer_signals(data, grid), probe.dryer_signals(data, grid)
    assert set(ours) == set(theirs)
    assert all(np.array_equal(ours[k], theirs[k]) for k in ours)
    assert set(TARGET_NAMES) == set(probe.OUTPUTS)


def test_grid_loss_is_zero_for_a_linear_series_and_known_for_a_kink() -> None:
    assert grid_loss(np.linspace(0.0, 3.0, 51), 25) == pytest.approx((0.0, 0.0), abs=1e-12)
    kink = np.concatenate([np.zeros(13), np.ones(13)])  # 26 samples: one coarse step of 25
    largest, rms = grid_loss(kink, 25)
    assert largest == pytest.approx(12 / 25)
    assert 0.0 < rms < largest
    with pytest.raises(ValueError, match="whole number"):
        grid_loss(np.zeros(27), 25)


def test_trajectory_is_on_the_model_grid_with_plan_and_applied_inputs() -> None:
    data = _small_data()
    trajectory = data.trajectory
    assert trajectory.n_runs == 13
    assert trajectory.time_s[0] == START_UP and trajectory.time_s[-1] == SMALL.duration_s
    assert np.allclose(np.diff(trajectory.time_s), 25.0)
    assert trajectory.outputs.shape == (13, 101, 4)
    assert trajectory.disturbances.shape == (13, 101, 0)
    assert np.array_equal(trajectory.outputs, trajectory.measurements)
    assert trajectory.requested_actions is not None and trajectory.n_projected_steps is not None
    run = SMALL.runs()[0]
    row = trajectory.run_id.index(run.run_id)
    for column, name in enumerate(ACTION_NAMES):
        assert np.array_equal(
            trajectory.requested_actions[row, :, column], run.plan.on_grid(name, trajectory.time_s)
        )
        assert np.array_equal(
            trajectory.actions[row, :, column], run.plan.applied(name, trajectory.time_s)
        )
    # the guard counts the grid points inside a ramp: applied differs from planned exactly there
    off = np.any(~np.isclose(trajectory.actions, trajectory.requested_actions), axis=2).sum(axis=1)
    assert np.array_equal(off, trajectory.n_projected_steps)
    assert off.sum() > 0
    constant = [trajectory.run_id.index(r) for r in data.roles[TEST_CONSTANT]]
    assert trajectory.n_projected_steps[constant].tolist() == [0, 0]
    guard = data.guard
    assert guard[TEST_CONSTANT]["steps_off_plan"] == 0
    assert guard[TRAIN]["total_steps"] == 6 * 101
    with pytest.raises(ValueError, match="multiple of the sample time"):
        build_trajectory(
            SMALL.runs(),
            {r.run_id: _fake_grid(r.plan, SMALL.duration_s) for r in SMALL.runs()},
            sample_time_s=25.0,
            start_up_s=510.0,
        )


def test_spec_is_the_new_study_preset_with_the_window_of_befund_94() -> None:
    spec = study_spec(PoolPlan(), start_up_s=1200.0)
    assert spec.is_new_study_preset and spec.new_study_version == 2
    assert (spec.sample_time_s, spec.history_length, spec.horizon, spec.stride) == (25.0, 32, 36, 8)
    assert (spec.n_train_max, spec.n_val, spec.n_test) == (64, 16, 16)
    assert spec.target_names == TARGET_NAMES
    assert spec.run_duration_s == 6000.0
    data = _small_data()
    with pytest.raises(ValueError, match="new_study"):
        dataclasses.replace(data, spec=dataclasses.replace(data.spec, future_actions="realised"))


def test_a_seed_permutes_the_pool_nested_over_n_and_leaves_the_test_sets() -> None:
    data = _small_data()
    first, second = data.split(1), data.split(2)
    assert sorted(first.train) == sorted(data.roles[TRAIN])
    assert first.train != second.train
    assert first.train == data.split(1).train
    assert first.subset(2).train == first.train[:2]
    assert first.val == second.val == data.roles[VALIDATION]
    assert first.test == data.roles[TEST_EXCITED]
    assert data.split(1, TEST_CONSTANT).test == data.roles[TEST_CONSTANT]
    assert first.digest != second.digest
    with pytest.raises(ValueError, match="not a test set"):
        data.split(1, TRAIN)


def test_windows_see_the_plan_in_the_future_and_the_applied_inputs_in_the_history() -> None:
    data = _small_data()
    window = data.spec.window
    assert window.future_actions == "planned"
    split = data.split(1)
    train = TrajectoryWindowDataset.from_trajectory(data.trajectory, split, SplitName.TRAIN, window)
    assert train.exogenous_names == ACTION_NAMES
    batch = train.full_batch()
    assert batch.history_inputs.shape[1:] == (8, 7)
    assert batch.future_exogenous.shape[1:] == (6, 3)
    row = data.trajectory.run_id.index(split.train[0])
    scaler = train.input_scaler
    history = batch.history_inputs[0, :, :3] * scaler.scale[:3] + scaler.mean[:3]
    future = batch.future_exogenous[0] * scaler.scale[:3] + scaler.mean[:3]
    assert np.allclose(history, data.trajectory.actions[row, :8])
    assert data.trajectory.requested_actions is not None
    assert np.allclose(future, data.trajectory.requested_actions[row, 8:14])


def test_cells_cover_baselines_once_and_networks_per_arm() -> None:
    cells = lc.all_cells((1, 2, 4, 8, 16, 32, 64), (1, 2, 3, 4, 5))
    assert len(cells) == 2 * 35 + 3 * 2 * 35
    assert len({c.key for c in cells}) == len(cells)
    assert {c.label for c in cells} == {
        "persistence",
        "arx",
        "gru_V",
        "lstm_V",
        "gru_F",
        "lstm_F",
        "gru_R",
        "lstm_R",
    }
    with pytest.raises(ValueError, match="no arm"):
        lc.Cell("arx", "V", 1, 1)
    with pytest.raises(ValueError, match="unknown arm"):
        lc.Cell("gru", lc.NO_ARM, 1, 1)


def test_baseline_cells_are_scored_on_both_test_sets_and_persistence_ignores_n() -> None:
    data = _small_data()
    settings = lc.TrainingSettings()
    records = {
        (model, n): lc.evaluate_cell(data, lc.Cell(model, lc.NO_ARM, n, 1), settings)
        for model in lc.BASELINES
        for n in (1, 6)
    }
    record = records["arx", 6]
    assert record["n_val"] == 0 and record["n_budget"] == 6
    assert record["full_horizon"] == 101 - 8
    assert record["train_runs"] == list(data.split(1).train)
    for test in ("excited", "constant"):
        for target in TARGET_NAMES:
            for horizon, full in ((1, False), (6, False), (93, True)):
                value = record["metrics"][lc.metric_key(test, target, horizon, full=full)]
                assert value is not None and value >= 0.0
    key = lc.metric_key("excited", TARGET_NAMES[0], 6)
    assert records["persistence", 1]["metrics"][key] == pytest.approx(
        records["persistence", 6]["metrics"][key], rel=1e-9
    )
    # the stand-in is linear and of first order: ARX on six runs beats persistence over the horizon
    assert records["arx", 6]["metrics"][key] < records["persistence", 6]["metrics"][key]
    assert records["arx", 1]["train_runs"] == records["arx", 6]["train_runs"][:1]


def test_network_cells_run_in_every_arm() -> None:
    pytest.importorskip("torch")
    data = _small_data()
    settings = lc.TrainingSettings(max_epochs=2, patience=20)
    by_arm = {arm: lc.evaluate_cell(data, lc.Cell("gru", arm, 2, 1), settings) for arm in lc.ARMS}
    assert by_arm["V"]["n_val"] == 2 and by_arm["V"]["n_budget"] == 4
    assert by_arm["F"]["n_val"] == 0 and by_arm["F"]["n_budget"] == 2
    assert by_arm["F"]["model"]["net_patience"] == 0
    assert by_arm["V"]["model"]["net_patience"] == 20
    assert by_arm["V"]["model"]["net_max_epochs"] == 2
    key = lc.metric_key("excited", TARGET_NAMES[1], 6)
    assert all(math.isfinite(by_arm[arm]["metrics"][key]) for arm in lc.ARMS)
    # arm R is arm V on targets that differ by a relative 1e-12
    assert by_arm["R"]["metrics"][key] == pytest.approx(by_arm["V"]["metrics"][key], rel=1e-3)
    changed = lc.perturbed(data, 1)
    ratio = (
        changed.trajectory.outputs[data.trajectory.outputs != 0.0]
        / (data.trajectory.outputs[data.trajectory.outputs != 0.0])
    )
    assert 0.0 < np.max(np.abs(ratio - 1.0)) <= 1.01e-12


def test_n_star_is_the_smallest_n_from_which_on_the_threshold_is_met() -> None:
    assert lc.n_star({1: 5.0, 2: 0.9, 4: 1.2, 8: 0.8, 16: 0.7}, 1.0) == 8
    assert lc.n_star({1: 0.5, 2: 0.9}, 1.0) == 1
    assert lc.n_star({1: 0.5, 2: 1.1}, 1.0) is None
    medians = {8: 2.0, 16: 1.004, 32: 0.9, 64: 0.8}
    assert lc.n_star_range(medians, 1.0, {}) == (32, 32)
    assert lc.n_star_range(medians, 1.0, {16: 0.01}) == (16, 32)
    near = {8: 2.0, 16: 0.998, 32: 0.9, 64: 0.8}
    assert lc.n_star_range(near, 1.0, {16: 0.01}) == (16, 32)
    assert lc.n_star_range({32: 2.0, 64: 0.999}, 1.0, {64: 0.01}) == (64, None)


def test_holm_and_family_tests() -> None:
    assert lc.holm([0.01, 0.04, 0.03]).tolist() == pytest.approx([0.03, 0.06, 0.06])
    assert lc.holm([math.nan, 0.5]).tolist() == [1.0, 1.0]
    seeds = (1, 2, 3, 4, 5)
    reference = {n: {s: 1.0 + 0.01 * s for s in seeds} for n in (1, 2, 4)}
    candidate = {
        1: {s: 0.5 + 0.011 * s for s in seeds},  # clearly better
        2: {s: 1.0 + 0.01 * s + (0.2 if s % 2 else -0.2) for s in seeds},  # scattered
        4: {s: 1.5 + 0.012 * s for s in seeds},  # clearly worse
    }
    tests = lc.family_tests(candidate, reference, candidate_label="c", reference_label="r")
    assert [tests[n]["verdict"] for n in (1, 2, 4)] == ["better", "unresolved", "worse"]
    assert tests[1]["seeds_candidate_lower"] == 5 and tests[4]["seeds_candidate_lower"] == 0
    assert tests[1]["p_holm"] >= tests[1]["p_value"]
    assert [tests[n]["verdict_log"] for n in (1, 2, 4)] == ["better", "unresolved", "worse"]
    same = lc.family_tests(reference, reference, candidate_label="c", reference_label="r")
    assert all(t["degenerate"] and t["verdict"] == "unresolved" for t in same.values())
    # one diverged rollout of the reference: the raw test is lost in it, the log test is not,
    # and an error that left the floats leaves the N without a test
    wild = {n: dict(v) for n, v in reference.items()}
    wild[1][3] = 1e112
    wild[4][2] = math.inf
    lost = lc.family_tests(candidate, wild, candidate_label="c", reference_label="r")
    assert lost[1]["verdict"] == "unresolved" and lost[1]["verdict_log"] == "unresolved"
    assert lost[1]["seeds_candidate_lower"] == 5 and lost[1]["tested"]
    assert not lost[4]["tested"] and lost[4]["verdict"] == "unresolved"
    assert lost[4]["p_value"] is None and lost[4]["p_holm"] == 1.0
    mild = {n: dict(v) for n, v in reference.items()}
    mild[1][3] = 3.0
    one = lc.family_tests(candidate, mild, candidate_label="c", reference_label="r")[1]
    assert (one["verdict"], one["verdict_log"]) == ("unresolved", "better")


def test_reading_names_every_outcome() -> None:
    always = dict.fromkeys((1, 2, 4, 8, 16, 32, 64), True)
    never = dict.fromkeys((1, 2, 4, 8, 16, 32, 64), False)

    def read(ranges, better):
        return lc.reading(ranges, better)["reading"]

    assert read({"gru": (8, 8), "lstm": (None, None)}, {"gru": always, "lstm": never}) == "L0"
    assert read({"gru": (16, 32), "lstm": (64, 64)}, {"gru": always, "lstm": always}) == "L0/L1"
    assert read({"gru": (32, 32), "lstm": (None, None)}, {"gru": always, "lstm": never}) == "L1"
    assert read({"gru": (8, 8), "lstm": (4, 4)}, {"gru": never, "lstm": never}) == "LA"
    assert read({"gru": (None, None), "lstm": (64, None)}, {"gru": never}) == "undecided"
    assert read({"gru": (None, None), "lstm": (None, None)}, {}) == "L2"
    # one qualifying network decides, whatever the other does
    assert read({"gru": (64, 64), "lstm": (8, 8)}, {"gru": always, "lstm": always}) == "L0"
    assert read({"gru": (8, 8), "lstm": (32, 32)}, {"gru": never, "lstm": always}) == "L1"


def test_settings_of_the_study() -> None:
    config = yaml.safe_load(
        (ROOT / "conf" / "dyssol_dynamic" / "dyssol_dynamic_lc.yaml").read_text(encoding="utf-8")
    )
    assert config["dyssol"] == {"duration_s": 7200, "ramp_s": 5, "fine_grid_s": 1}
    assert config["window"] == {
        "sample_time_s": 25,
        "history_length": 32,
        "horizon": 36,
        "stride": 8,
    }
    assert config["learning_curve"] == {"sizes": [1, 2, 4, 8, 16, 32, 64], "seeds": [1, 2, 3, 4, 5]}
    assert config["training"] == {"max_epochs": 200, "patience": 20}
    pools = config["pools"]
    assert [pools[r]["runs"] for r in ROLES] == [64, 16, 16, 8]
    used = {s for r in ROLES for s in range(pools[r]["first_seed"], pools[r]["first_seed"] + 64)}
    startup = config["startup"]
    assert not used & set(startup["excited_seeds"]) and not used & set(startup["constant_seeds"])
    reading = config["reading"]
    assert reading["target"] == "product_moisture_kg_per_kg" and reading["arm"] == "V"
    assert (reading["test_set"], reading["horizon"], reading["early"]) == ("excited", 36, 16)
    assert reading["threshold_fraction"] == 0.10
    assert reading["thresholds"] is None or set(reading["thresholds"]) == set(TARGET_NAMES)
    assert GAS_FLOW in ACTION_NAMES and LIQUID_FEED in ACTION_NAMES


def _load_script(name: str):
    path = ROOT / "scripts" / f"{name}.py"
    sys.path.insert(0, str(path.parent / "verify"))
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _fake_training(
    level: dict[str, float],
    thresholds: dict[str, float],
    networks: tuple[str, ...] = lc.NETWORKS,
    arms: tuple[str, ...] = lc.ARMS,
) -> dict:
    """A training artifact whose errors are ``level[label] / sqrt(N)`` with a small seed effect."""
    sizes, seeds, full = [1, 2, 4, 8, 16, 32, 64], [1, 2, 3, 4, 5], 209
    cells = {}
    for cell in lc.all_cells(sizes, seeds, arms, networks):
        metrics = {"excited/inference_us_per_window": 10.0}
        for test in lc.TEST_SETS:
            for target in TARGET_NAMES:
                for horizon, is_full in ((1, False), (36, False), (full, True)):
                    value = level[cell.label] / math.sqrt(cell.n_train)
                    value *= 1.0 + 0.01 * cell.seed * (1.0 if cell.model == "arx" else 0.5)
                    metrics[lc.metric_key(test, target, horizon, full=is_full)] = value
        cells[cell.key] = {
            "key": cell.key,
            "cell": dataclasses.asdict(cell),
            "label": cell.label,
            "n_val": 16 if cell.arm in ("V", "R") else 0,
            "full_horizon": full,
            "metrics": metrics,
            "training": {"elapsed_s": 1.0, "epochs_run/a": 30, "best_epoch/a": 9},
            "train_runs": [f"train_{i}" for i in range(cell.n_train)],
            "scaler/digest": f"digest_{cell.n_train}_{cell.seed}",
            "fingerprints": {"split/digest": f"split_{cell.seed}"},
            "n_train_windows": 19 * cell.n_train,
        }
    return {
        "sizes": sizes,
        "seeds": seeds,
        "thresholds": thresholds,
        "failed": [],
        "cells": cells,
        "dry_run": False,
        "probe": False,
        "networks": list(networks),
        "arms": list(arms),
        "max_epochs": 200,
        "patience": 20,
        "data": {
            "packed_grid_sha256": "abc",
            "source_fingerprint": "source",
            "start_up_s": 1800.0,
            "n_steps": 217,
            "spec": {"horizon": 36},
        },
    }


def test_analysis_reads_the_curves_as_pre_registered() -> None:
    analysis = _load_script("analyze_dyssol_dynamic_lc")
    config = yaml.safe_load(analysis.CONFIG.read_text(encoding="utf-8"))
    thresholds = dict.fromkeys(TARGET_NAMES, 1.0)
    precheck = {"grid_loss_25s_against_1s": {}, "persistence": {}}
    level = {
        "persistence": 40.0,
        "arx": 6.0,
        "gru_V": 2.0,
        "gru_R": 2.0,
        "gru_F": 3.0,
        "lstm_V": 9.0,
        "lstm_R": 9.0,
        "lstm_F": 9.0,
    }
    result = analysis.analyse(_fake_training(level, thresholds), precheck, config)
    moisture = result["n_star"]["excited"]["product_moisture_kg_per_kg"]
    # 2 / sqrt(N) * 1.015 <= 1 from N = 8; 6 / sqrt(N) * 1.03 <= 1 from N = 64
    assert (moisture["gru_V"]["lower"], moisture["gru_V"]["upper"]) == (8, 8)
    assert moisture["arx"]["plain"] == 64 and moisture["persistence"]["plain"] is None
    assert moisture["lstm_V"]["plain"] is None
    assert result["reading"]["reading"] == "L0"
    assert result["reading"]["per_network"] == {"gru": "L0", "lstm": "L2"}
    family = result["families"]["gru_V_vs_arx"]["excited"]["product_moisture_kg_per_kg"]["h36"]
    assert all(family[str(n)]["verdict"] == "better" for n in (1, 8, 64))
    feasible = result["feasibility_seeds_at_or_below_threshold"]["excited"]
    assert feasible["product_moisture_kg_per_kg"]["gru_V"] == {
        "1": 0,
        "2": 0,
        "4": 0,
        "8": 5,
        "16": 5,
        "32": 5,
        "64": 5,
    }
    curve = result["curves"]["constant"]["exhaust_humidity_kg_per_kg"]["full_run"]["gru_F"]["4"]
    assert curve["median"] == pytest.approx(1.5 * 1.015) and curve["min"] < curve["max"]
    assert result["n_val_arm_v"] == 16 and result["cells"] == 280
    assert result["reproduction_noise_of_median"]["excited"]["product_moisture_kg_per_kg"][
        "gru_V"
    ] == dict.fromkeys(("1", "2", "4", "8", "16", "32", "64"), 0.0)

    # the network reaches the threshold late and ARX is as good: no advantage is read
    late = analysis.analyse(
        _fake_training({**level, "gru_V": 6.0, "gru_R": 6.0}, thresholds), precheck, config
    )
    assert late["reading"]["reading"] in ("LA", "L1")
    slow = {**level, "gru_V": 30.0, "gru_R": 30.0}
    assert (
        analysis.analyse(_fake_training(slow, thresholds), precheck, config)["reading"]["reading"]
        == "L2"
    )


# --------------------------------------------------- extension by the other architectures


def test_extension_adds_cells_and_leaves_those_of_befund_136() -> None:
    sizes, seeds = (1, 2, 4, 8, 16, 32, 64), (1, 2, 3, 4, 5)
    assert lc.NETWORKS == ("gru", "lstm") and lc.ARMS == ("V", "F", "R")
    assert lc.EXTENSION_NETWORKS == ("xlstm", "mamba", "transformer")
    assert lc.EXTENSION_ARMS == ("V", "R")
    assert set(lc.ALL_NETWORKS) == {"gru", "lstm", "xlstm", "mamba", "transformer"}
    assert lc.ALL_NETWORKS[:2] == lc.NETWORKS and lc.ALL_NETWORKS[2:] == lc.EXTENSION_NETWORKS
    cells = lc.all_cells(sizes, seeds, lc.EXTENSION_ARMS, lc.EXTENSION_NETWORKS)
    assert len(cells) == 2 * 35 + 2 * 3 * 35
    assert len({c.key for c in cells}) == len(cells)
    assert {c.label for c in cells} == {
        "persistence",
        "arx",
        *(f"{n}_{a}" for n in lc.EXTENSION_NETWORKS for a in lc.EXTENSION_ARMS),
    }
    # the baseline cells are those of Befund 136 (the identity gate pairs them by key)
    base = {c.key for c in lc.all_cells(sizes, seeds) if c.model in lc.BASELINES}
    assert base == {c.key for c in cells if c.model in lc.BASELINES}
    assert not {c.key for c in cells if c.model not in lc.BASELINES} & {
        c.key for c in lc.all_cells(sizes, seeds)
    }
    with pytest.raises(ValueError, match="unknown model"):
        lc.Cell("slstm", "V", 1, 1)


def test_extension_networks_have_the_configuration_of_befund_94() -> None:
    pytest.importorskip("torch")
    from twinlink_ml.models.torch_sequence import TorchSequenceConfig

    settings = lc.TrainingSettings()
    # the networks of Befund 136 are built as before
    for network in lc.NETWORKS:
        for arm, patience in (("V", 20), ("F", 0), ("R", 20)):
            model = lc.build_model(lc.Cell(network, arm, 1, 1), settings)
            assert model.config == TorchSequenceConfig(
                core=network, max_epochs=200, patience=patience
            )
            assert model.config == dataclasses.replace(
                lc.network_config(network), patience=patience
            )
    expected = {
        "xlstm": TorchSequenceConfig(core="xlstm"),
        "mamba": TorchSequenceConfig(core="mamba", hidden_size=16, state_size=16, num_layers=1),
        "transformer": TorchSequenceConfig(
            core="transformer", hidden_size=16, num_heads=2, num_layers=1
        ),
    }
    for network, config in expected.items():
        assert lc.network_config(network) == config
        assert lc.build_model(lc.Cell(network, "V", 1, 1), settings).config == config
        short = lc.build_model(lc.Cell(network, "F", 1, 1), lc.TrainingSettings(max_epochs=3))
        assert short.config == dataclasses.replace(config, max_epochs=3, patience=0)
    assert expected["xlstm"].hidden_size == 64 and expected["xlstm"].max_epochs == 200
    with pytest.raises(ValueError, match="unknown network"):
        lc.network_config("slstm")


@pytest.mark.parametrize("network", lc.EXTENSION_NETWORKS)
def test_extension_network_cells_run(network: str) -> None:
    pytest.importorskip("torch")
    data = _small_data()
    settings = lc.TrainingSettings(max_epochs=1, patience=20)
    record = lc.evaluate_cell(data, lc.Cell(network, "V", 2, 1), settings)
    assert record["label"] == f"{network}_V" and record["n_val"] == 2
    assert record["model"]["net_core"] == network
    assert record["model"]["net_hidden_size"] == (64 if network == "xlstm" else 16)
    assert record["model"]["composite/n_submodels"] == 4
    for test in ("excited", "constant"):
        for target in TARGET_NAMES:
            for horizon, full in ((1, False), (6, False), (93, True)):
                value = record["metrics"][lc.metric_key(test, target, horizon, full=full)]
                assert value is not None and math.isfinite(value)


def test_extension_reading_names_every_outcome() -> None:
    sizes = (1, 2, 4, 8, 16, 32, 64)

    def verdicts(at: dict[int, str] | None = None) -> dict[int, str]:
        return {n: (at or {}).get(n, "unresolved") for n in sizes}

    none = {"gru": verdicts(), "lstm": verdicts()}
    ahead = {"gru": verdicts({8: "better"}), "lstm": verdicts({4: "better", 8: "better"})}
    partly = {"gru": verdicts(), "lstm": verdicts({8: "better"})}
    behind = {"gru": verdicts({16: "worse"}), "lstm": verdicts()}
    mixed = {"gru": verdicts({1: "worse"}), "lstm": verdicts({8: "better"})}

    def read(ranges, rank):
        return lc.extension_reading(ranges, rank)

    one = read({"xlstm": (8, 8)}, {"xlstm": ahead})
    assert one == {
        "reading": "E+",
        "per_network": {"xlstm": {"data_need": "within", "rank": "ahead"}},
        "within": 16,
    }
    ranks = {"xlstm": none, "mamba": partly, "transformer": behind}
    result = read({"xlstm": (16, 16), "mamba": (4, 8), "transformer": (2, 2)}, ranks)
    assert result["reading"] == "E0"
    assert [result["per_network"][n]["rank"] for n in ranks] == [
        "not distinguishable",
        "partly ahead",
        "behind",
    ]
    assert read({"xlstm": (2, 2)}, {"xlstm": mixed})["per_network"]["xlstm"]["rank"] == "mixed"
    # ahead only counts together with a need within 16 runs
    late = read({"xlstm": (32, 32), "mamba": (16, 16)}, {"xlstm": ahead, "mamba": none})
    assert late["reading"] == "E0"
    assert late["per_network"]["xlstm"] == {"data_need": "beyond", "rank": "ahead"}
    spanning = read({"xlstm": (16, 32), "mamba": (None, None)}, {"xlstm": ahead, "mamba": none})
    assert spanning["reading"] == "E0/E-"
    assert spanning["per_network"]["xlstm"]["data_need"] == "within/beyond"
    beyond = read(
        {"xlstm": (32, 32), "mamba": (None, None), "transformer": (64, None)},
        {"xlstm": ahead, "mamba": none, "transformer": none},
    )
    assert beyond["reading"] == "E-"
    assert {e["data_need"] for e in beyond["per_network"].values()} == {"beyond"}
    assert (
        read(
            {"xlstm": (8, 8)},
            {"xlstm": none},
        )["reading"]
        == "E0"
    )
    assert lc.extension_reading({"xlstm": (32, 32)}, {"xlstm": none}, within=32)["reading"] == "E0"
    with pytest.raises(ValueError, match="no network"):
        read({}, {})


_BASE_LEVEL = {
    "persistence": 40.0,
    "arx": 6.0,
    "gru_V": 2.0,
    "gru_R": 2.0,
    "gru_F": 3.0,
    "lstm_V": 9.0,
    "lstm_R": 9.0,
    "lstm_F": 9.0,
}


def _extension_inputs(new: dict[str, float]) -> tuple[dict, dict, dict, dict, dict, object]:
    """Base and extension training, pre-check, stored base analysis, config, the script."""
    base_script = _load_script("analyze_dyssol_dynamic_lc")
    script = _load_script("analyze_dyssol_dynamic_lc_arch")
    config = yaml.safe_load(base_script.CONFIG.read_text(encoding="utf-8"))
    thresholds = dict.fromkeys(TARGET_NAMES, 1.0)
    precheck = {"grid_loss_25s_against_1s": {}, "persistence": {}}
    base = _fake_training(_BASE_LEVEL, thresholds)
    level = {"persistence": 40.0, "arx": 6.0}
    for network, value in new.items():
        level[f"{network}_V"] = level[f"{network}_R"] = value
    extension = _fake_training(level, thresholds, lc.EXTENSION_NETWORKS, lc.EXTENSION_ARMS)
    stored = json.loads(json.dumps(base_script.analyse(base, precheck, config)))
    return base, extension, precheck, stored, config, script


def test_extension_analysis_gates_reproduces_and_reads() -> None:
    moisture = "product_moisture_kg_per_kg"
    new = {"xlstm": 1.0, "mamba": 2.0, "transformer": 30.0}
    base, extension, precheck, stored, config, script = _extension_inputs(new)
    result = script.analyse_extension(base, extension, precheck, stored, config)
    gate = result["identity_gate"]
    assert gate["passed"] and gate["cells_compared"] == 70 and gate["n_mismatches"] == 0
    assert gate["values_compared"] == 70 * 24 and gate["largest_relative_deviation"] == 0.0
    assert result["reproduction_of_befund_136"]["passed"]
    # 70 baseline cells, GRU and LSTM in the arms V and R, the three new networks in V and R
    assert result["cells"] == 70 + 2 * 2 * 35 + 3 * 2 * 35
    stars = result["n_star"]["excited"][moisture]
    # 1 / sqrt(N) * 1.015 <= 1 from N = 2; 2 / sqrt(N) * 1.015 <= 1 from N = 8
    assert (stars["xlstm_V"]["lower"], stars["xlstm_V"]["upper"]) == (2, 2)
    assert stars["mamba_V"]["plain"] == 8 and stars["transformer_V"]["plain"] is None
    assert stars["gru_V"]["plain"] == 8 and "gru_F" not in stars
    reading = result["reading"]
    assert reading["reading"] == "E+" and reading["within"] == 16
    assert reading["per_network"] == {
        "xlstm": {"data_need": "within", "rank": "ahead"},
        # the same curve as the GRU (degenerate pairs), better than the LSTM
        "mamba": {"data_need": "within", "rank": "partly ahead"},
        "transformer": {"data_need": "beyond", "rank": "behind"},
    }
    assert reading["n_star_ranges"] == {
        "xlstm": (2, 2),
        "mamba": (8, 8),
        "transformer": (None, None),
    }
    assert set(reading["rank_verdicts"]["xlstm"]) == {"gru", "lstm"}
    assert set(reading["rank_verdicts"]["xlstm"]["gru"].values()) == {"better"}
    assert set(reading["rank_verdicts"]["mamba"]["gru"].values()) == {"unresolved"}
    assert reading["code_of_befund_136"] == {"xlstm": "L0", "mamba": "L0", "transformer": "L2"}
    assert result["codes_by_the_rule_of_befund_136"]["per_network"]["gru"] == "L0"
    between = result["families"]["xlstm_V_vs_transformer_V"]["excited"][moisture]["h36"]
    assert all(cell["verdict"] == "better" for cell in between.values())
    assert set(result["families"]) == {f"{c}_vs_{r}" for c, r in script.PAIRS}
    assert len(script.PAIRS) == 3 + 3 * 4 + 3
    json.dumps(result)  # the artifact is serialisable

    slow = dict.fromkeys(lc.EXTENSION_NETWORKS, 30.0)
    base, extension, precheck, stored, config, script = _extension_inputs(slow)
    result = script.analyse_extension(base, extension, precheck, stored, config)
    assert result["reading"]["reading"] == "E-"
    same = {"xlstm": 2.0, "mamba": 30.0, "transformer": 30.0}
    base, extension, precheck, stored, config, script = _extension_inputs(same)
    result = script.analyse_extension(base, extension, precheck, stored, config)
    assert result["reading"]["reading"] == "E0"


def test_extension_analysis_gives_no_reading_when_a_check_fails() -> None:
    new = {"xlstm": 1.0, "mamba": 2.0, "transformer": 30.0}
    base, extension, precheck, stored, config, script = _extension_inputs(new)
    key = lc.metric_key("excited", TARGET_NAMES[0], 36)

    # a baseline of the extension that is not the baseline of Befund 136
    moved = json.loads(json.dumps(extension))
    moved["cells"]["arx_none_n08_s3"]["metrics"][key] *= 1.0 + 1e-6
    result = script.analyse_extension(base, moved, precheck, stored, config)
    assert result["reading"] is None and not result["identity_gate"]["passed"]
    assert result["identity_gate"]["n_mismatches"] == 1
    assert "arx_none_n08_s3" in result["identity_gate"]["mismatches"][0]
    assert "curves" not in result and "reproduction_of_befund_136" not in result
    # inside the tolerance, and timings do not count
    close = json.loads(json.dumps(extension))
    close["cells"]["arx_none_n08_s3"]["metrics"][key] *= 1.0 + 1e-11
    close["cells"]["arx_none_n08_s3"]["metrics"]["excited/inference_us_per_window"] = 99.0
    assert script.analyse_extension(base, close, precheck, stored, config)["reading"] is not None
    other_runs = json.loads(json.dumps(extension))
    other_runs["cells"]["persistence_none_n01_s1"]["train_runs"] = ["train_9"]
    gate = script.identity_gate(base["cells"], other_runs["cells"])
    assert not gate["passed"] and "train_runs" in gate["mismatches"][0]
    missing = {k: v for k, v in extension["cells"].items() if k != "arx_none_n64_s5"}
    assert not script.identity_gate(base["cells"], missing)["passed"]

    # the stored analysis of Befund 136 is not reproduced
    changed = json.loads(json.dumps(stored))
    changed["n_star"]["excited"][TARGET_NAMES[0]]["gru_V"]["upper"] = 16
    result = script.analyse_extension(base, extension, precheck, changed, config)
    assert result["reading"] is None and result["identity_gate"]["passed"]
    assert not result["reproduction_of_befund_136"]["passed"]
    assert "n_star" in result["reproduction_of_befund_136"]["mismatches"][0]
    drifted = json.loads(json.dumps(stored))
    drifted["curves"]["excited"][TARGET_NAMES[0]]["h36"]["lstm_V"]["4"]["median"] *= 1.0 + 1e-9
    assert not script.reproduction_check(
        script._base_script().analyse(
            script.merged_training(base, extension),
            precheck,
            config,
            labels=script.LABELS,
            pairs=script.PAIRS,
            networks=lc.ALL_NETWORKS,
        ),
        drifted,
    )["passed"]

    # the two artifacts must be on the same data and settings
    for field, value in (("sizes", [1, 2]), ("max_epochs", 100), ("networks", ["xlstm"])):
        with pytest.raises(SystemExit, match=field.replace("_", ".")):
            script.merged_training(base, {**extension, field: value})
    with pytest.raises(SystemExit, match="packed_grid_sha256"):
        other = {**extension, "data": {**extension["data"], "packed_grid_sha256": "xyz"}}
        script.merged_training(base, other)
    with pytest.raises(SystemExit, match="dry run"):
        script.merged_training(base, {**extension, "dry_run": True})


def _probe_record(cells: dict[str, tuple[str, str, float, int]], **changes: object) -> dict:
    """A probe record with the fields the collection reads: key -> (network, arm, fit, epochs)."""
    record = {
        "probe": True,
        "dry_run": False,
        "workers": 1,
        "failed": [],
        "provenance": {
            "git/commit": "abc",
            "git/dirty": False,
            "code/interpreter": "venv",
            "platform": "os",
            "python": "3",
        },
        "max_epochs": 200,
        "patience": 20,
        "sizes": [1, 64],
        "seeds": [1, 2],
        "thresholds": {"t": 1.0},
        "data": {"packed_grid_sha256": "d", "start_up_s": 1800.0},
        "cells": {
            key: {
                "cell": {"model": network, "arm": arm, "n_train": 64, "seed": 1},
                "model": {"model": f"composite_{network}", "n_parameters": 10},
                "n_train_windows": 1216,
                "wall_s": fit + 1.0,
                "peak_bytes_worker": 1,
                "training": {"elapsed_s": fit, "epochs_run/a": epochs, "epochs_run/b": epochs},
            }
            for key, (network, arm, fit, epochs) in cells.items()
        },
    }
    return {**record, **changes}


def test_single_worker_times_use_arm_v_and_the_mean_of_the_reference() -> None:
    script = _load_script("collect_dyssol_dynamic_lc_single_worker")
    gru = {"gru_V_n64_s1": ("gru", "V", 100.0, 50)}
    new = {
        "mamba_V_n64_s1": ("mamba", "V", 420.0, 100),
        "mamba_R_n64_s1": ("mamba", "R", 630.0, 100),
    }
    records = {
        "gru_1": _probe_record(gru),
        "gru_2": _probe_record({"gru_V_n64_s1": ("gru", "V", 110.0, 50)}),
        "new": _probe_record(new),
    }
    out = script.summarise(records)
    node = out["networks"]["gru"]
    # fit time over the epochs of both targets; the reference is the mean of the two
    assert node["fit_s_per_epoch"] == [1.0, 1.1] and node["n_measurements"] == 2
    assert node["relative_to_reference"] == pytest.approx([1.0 / 1.05, 1.1 / 1.05])
    assert node["relative_to_reference_mean"] == pytest.approx(1.0)
    assert node["repeat_spread"] == pytest.approx(1.1)
    mamba = out["networks"]["mamba"]
    assert mamba["relative_to_reference"] == pytest.approx([2.1 / 1.05])
    assert mamba["repeat_spread"] is None and mamba["epochs_run_sum"] == 200
    # arm R is reported next to its twin and enters no ratio
    assert [entry["cell"] for entry in out["reported_not_used"]] == ["mamba_R_n64_s1"]
    assert out["reported_not_used"][0]["wall_s_over_arm_v_of_the_record"] == pytest.approx(
        631.0 / 421.0
    )
    assert [entry["record"] for entry in out["measurements"]] == ["gru_1", "gru_2", "new"]
    assert out["conditions"]["workers"] == 1 and out["conditions"]["n_train"] == 64
    assert out["rule"]["reference"] == "gru" and out["rule"]["arm"] == "V"
    json.dumps(out)  # the artifact is serialisable

    # records that are not comparable stop the collection
    other = {**_probe_record(gru)["provenance"], "git/commit": "other"}
    dirty = {**_probe_record(gru)["provenance"], "git/dirty": True}
    small = _probe_record(gru)
    small["cells"]["gru_V_n64_s1"]["cell"]["n_train"] = 1
    for changed, match in (
        ({**records, "gru_2": _probe_record(gru, provenance=other)}, "git/commit"),
        ({**records, "gru_2": _probe_record(gru, patience=10)}, "patience"),
        ({**records, "gru_2": _probe_record(gru, workers=8)}, "one worker"),
        ({**records, "gru_2": _probe_record(gru, probe=False)}, "probe record"),
        ({**records, "gru_2": _probe_record(gru, provenance=dirty)}, "dirty tree"),
        ({**records, "gru_2": _probe_record(gru, failed=["x"])}, "failed cells"),
        ({**records, "gru_2": _probe_record({"gru_V_n64_s1": ("gru", "V", 9.0, 40)})}, "same ep"),
        ({**records, "gru_2": small}, "N = 64, seed 1"),
        ({"new": records["new"]}, "reference network"),
        ({}, "no record"),
    ):
        with pytest.raises(SystemExit, match=match):
            script.summarise(changed)


RUNS = ROOT / "artifacts" / "runs"


def _artifact(name: str) -> dict:
    path = RUNS / name
    if path.suffix == ".gz":
        import gzip

        with gzip.open(path, "rt", encoding="utf-8") as handle:
            return json.load(handle)
    return json.loads(path.read_text(encoding="utf-8"))


def test_artifacts_hold_the_numbers_of_the_document_and_of_the_lab_book_entry() -> None:
    moisture = "product_moisture_kg_per_kg"
    names = (
        "dyssol_dynamic_lc_startup_v1.json",
        "dyssol_dynamic_lc_startup_v2.json",
        "dyssol_dynamic_lc_startup_v1_residual.json",
        "dyssol_dynamic_lc_startup_v2_residual.json",
        "dyssol_dynamic_lc_data_v1.json.gz",
        "dyssol_dynamic_lc_precheck_v1.json",
        "dyssol_dynamic_lc_v1_training.json.gz",
        "dyssol_dynamic_lc_v1_timing.json",
        "dyssol_dynamic_lc_v1_analysis.json",
    )
    art = {name.split(".")[0]: _artifact(name) for name in names}
    for record in art.values():
        assert record["provenance"]["git/dirty"] is False
        assert record["provenance"]["code/root_checked"] is True
        assert record["provenance"]["preset/new_study_version"] == 2

    # start-up: the rule, both measurements, what is left after 1800 s
    v1, v2 = art["dyssol_dynamic_lc_startup_v1"], art["dyssol_dynamic_lc_startup_v2"]
    assert (v1["start_up_by_rule_s"], v1["within_limit"]) == (7200.0, False)
    assert (v2["start_up_by_rule_s"], v2["within_limit"]) == (5100.0, False)
    assert v2["longest_start_up_s_by_kind"] == {"excited": 4883.0, "constant": 1388.0}
    per_plan = v2["per_plan"]
    assert sorted(v["start_up_s"] for k, v in per_plan.items() if k.startswith("excited")) == [
        991.0,
        1387.0,
        1458.0,
        1632.0,
        1740.0,
        2268.0,
        3894.0,
        4883.0,
    ]
    assert v1["runs"]["failed"] == [] and v2["runs"]["failed"] == []
    worst = art["dyssol_dynamic_lc_startup_v2_residual"]["worst_max_abs_over_std_excited"]
    assert round(worst[moisture]["1800"], 3) == 0.029
    assert round(worst[moisture]["1500"], 3) == 0.139
    assert max(worst[t]["1800"] for t in TARGET_NAMES if t != moisture) < 0.015
    solids = art["dyssol_dynamic_lc_startup_v1_residual"]["per_plan"]["excited_9002"]
    assert [round(solids["bed_solids_kg"][s][0], 3) for s in ("first", "second")] == [
        34.164,
        35.604,
    ]

    # data stage and settings
    config = yaml.safe_load(
        (ROOT / "conf" / "dyssol_dynamic" / "dyssol_dynamic_lc.yaml").read_text(encoding="utf-8")
    )
    assert config["startup"]["selected_s"] == 1800
    data = art["dyssol_dynamic_lc_data_v1"]
    assert (data["runs"]["units"], data["runs"]["ok"], data["runs"]["failed"]) == (104, 104, [])
    assert data["dry_run"] is False and data["pool_fingerprint"] == PoolPlan().fingerprint
    assert all(r["run"]["all_finite"] for r in data["records"].values())

    # pre-check: thresholds as entered in the YAML, the task is not trivial
    pre = art["dyssol_dynamic_lc_precheck_v1"]
    assert pre["thresholds"] == config["reading"]["thresholds"]
    assert pre["data"]["n_steps"] == 217 and pre["data"]["start_up_s"] == 1800.0
    assert pre["trivial_for_reading_target"] is False
    assert round(pre["thresholds"][moisture], 6) == 0.000136
    assert round(pre["persistence_over_threshold"]["excited"][f"{moisture}/h36"], 1) == 9.2
    assert round(pre["persistence_over_threshold"]["excited"][f"{moisture}/h1"], 2) == 1.38
    assert round(pre["threshold_over_grid_rms_median"]["exhaust_humidity_kg_per_kg"], 1) == 1.2
    assert pre["guard"]["train"] == {
        "total_steps": 13888,
        "steps_off_plan": 458,
        "runs_off_plan": 64,
    }
    assert pre["guard"]["test_constant"]["steps_off_plan"] == 0

    # training: all cells, the thresholds of the YAML, the commit of the run
    training = art["dyssol_dynamic_lc_v1_training"]
    assert len(training["cells"]) == 280 and training["failed"] == []
    assert training["thresholds"] == config["reading"]["thresholds"]
    assert training["max_epochs"] == 200 and training["dry_run"] is False
    assert training["data"]["packed_grid_sha256"] == data["packed_grid"]["sha256"]

    # analysis: the reading and the numbers around it
    analysis = art["dyssol_dynamic_lc_v1_analysis"]
    assert analysis["training_commit"] == training["provenance"]["git/commit"]
    reading = analysis["reading"]
    assert reading["reading"] == "L0"
    assert reading["per_network"] == {"gru": "LA", "lstm": "L0"}
    assert reading["n_star_ranges"] == {"gru": [8, 8], "lstm": [16, 16]}
    stars = analysis["n_star"]["excited"][moisture]
    assert stars["arx"]["plain"] is None and stars["persistence"]["plain"] is None
    assert (stars["gru_F"]["plain"], stars["lstm_F"]["plain"]) == (8, 16)
    curve = analysis["curves"]["excited"][moisture]["h36"]
    assert [f"{curve['gru_V'][n]['median']:.3g}" for n in ("8", "16", "64")] == [
        "0.000117",
        "9.29e-05",
        "6.74e-05",
    ]
    assert [f"{curve['lstm_V'][n]['median']:.3g}" for n in ("8", "16", "64")] == [
        "0.000148",
        "9.32e-05",
        "7.26e-05",
    ]
    assert f"{curve['arx']['64']['median']:.3g}" == "0.000987"
    feasible = analysis["feasibility_seeds_at_or_below_threshold"]["excited"][moisture]
    assert list(feasible["gru_V"].values()) == [0, 0, 1, 4, 5, 5, 5]
    assert list(feasible["lstm_V"].values()) == [0, 0, 0, 1, 4, 5, 5]
    assert set(feasible["arx"].values()) == {0}
    families = analysis["families"]
    lstm_16 = families["lstm_V_vs_arx"]["excited"][moisture]["h36"]["16"]
    gru_8 = families["gru_V_vs_arx"]["excited"][moisture]["h36"]["8"]
    assert lstm_16["verdict"] == "better" and round(lstm_16["p_holm"], 4) == 0.0204
    assert (gru_8["verdict"], gru_8["verdict_log"]) == ("unresolved", "better")
    assert gru_8["seeds_candidate_lower"] == 5 and round(gru_8["p_holm"], 3) == 0.109
    between = families["gru_V_vs_lstm_V"]["excited"][moisture]["h36"]
    assert all(cell["verdict"] == "unresolved" for cell in between.values())
    noise = analysis["reproduction_noise_of_median"]["excited"][moisture]
    assert f"{noise['lstm_V']['16']:.2g}" == "9.9e-06"
    assert max(v for k, v in noise["lstm_V"].items() if k != "16") < 1e-7
    others = analysis["n_star"]["excited"]
    assert [
        (others[t]["gru_V"]["plain"], others[t]["lstm_V"]["plain"]) for t in TARGET_NAMES[1:]
    ] == [(4, 2), (2, 2), (16, 32)]
    assert all(others[t]["arx"]["plain"] is None for t in TARGET_NAMES)

    timing = art["dyssol_dynamic_lc_v1_timing"]["models"]
    per_window = {m: 1e3 * timing[m]["one_window_36_steps"]["median_s"] for m in timing}
    assert [f"{per_window[m]:.3g}" for m in ("arx", "gru", "lstm")] == ["0.164", "6.54", "8.8"]


def _fits_at_cap(training: dict, label: str, target: str = "", n: int = 0) -> tuple[int, int]:
    """(fits that ran all epochs, fits) of a label; a fit is one target of one cell."""
    fits = [
        epochs
        for cell in training["cells"].values()
        if cell["label"] == label and n in (0, cell["cell"]["n_train"])
        for key, epochs in cell["training"].items()
        if key.startswith("epochs_run/") and key.endswith(target)
    ]
    return sum(1 for epochs in fits if epochs == training["max_epochs"]), len(fits)


def _timings(models: dict, model: str) -> list[float]:
    """Window [ms], rollout over a run [ms], batch per window [us] of a timing artifact."""
    node = models[model]
    return [
        1e3 * node["one_window_36_steps"]["median_s"],
        1e3 * node["one_run_rollout"]["median_s"],
        1e6 * node["batch_of_all_windows"]["median_s"] / node["windows_in_batch"],
    ]


def test_extension_artifacts_hold_the_numbers_of_the_document_and_of_the_lab_book_entry() -> None:
    moisture = "product_moisture_kg_per_kg"
    sizes = ("1", "2", "4", "8", "16", "32", "64")
    new = ("xlstm", "mamba", "transformer")
    names = (
        "dyssol_dynamic_lc_v1_training.json.gz",
        "dyssol_dynamic_lc_v1_timing.json",
        "dyssol_dynamic_lc_precheck_v1.json",
        "dyssol_dynamic_lc_arch_v1_training.json.gz",
        "dyssol_dynamic_lc_arch_v1_timing.json",
        "dyssol_dynamic_lc_arch_v1_timing_ref.json",
        "dyssol_dynamic_lc_arch_v1_analysis.json",
        "dyssol_dynamic_lc_arch_v1_single_worker.json",
    )
    art = {name.split(".")[0]: _artifact(name) for name in names}
    for record in art.values():
        assert record["provenance"]["git/dirty"] is False
        assert record["provenance"]["code/root_checked"] is True
        assert record["provenance"]["preset/new_study_version"] == 2
    base = art["dyssol_dynamic_lc_v1_training"]
    training = art["dyssol_dynamic_lc_arch_v1_training"]
    analysis = art["dyssol_dynamic_lc_arch_v1_analysis"]
    single = art["dyssol_dynamic_lc_arch_v1_single_worker"]
    commits = {name: record["provenance"]["git/commit"][:7] for name, record in art.items()}
    assert commits["dyssol_dynamic_lc_arch_v1_training"] == "c6fa316"
    assert commits["dyssol_dynamic_lc_arch_v1_timing"] == "9c325dd"
    assert commits["dyssol_dynamic_lc_arch_v1_analysis"] == "1103337"
    assert commits["dyssol_dynamic_lc_arch_v1_timing_ref"] == "30cdd8c"
    assert commits["dyssol_dynamic_lc_arch_v1_single_worker"] == "4fb87b7"

    # main run: all cells on the data of Befund 136, the cost
    assert len(training["cells"]) == 280 and training["failed"] == []
    assert (training["workers"], training["max_epochs"], training["dry_run"]) == (8, 200, False)
    assert (training["networks"], training["arms"]) == (list(new), ["V", "R"])
    assert training["data"]["packed_grid_sha256"] == base["data"]["packed_grid_sha256"]
    assert round(training["wall_s_this_invocation"]) == 18572
    assert f"{training['wall_s_this_invocation'] / 3600:.2f}" == "5.16"
    assert f"{training['cell_wall_s_sum'] / 3600:.1f}" == "41.0"
    assert round(training["cell_wall_s_max"]) == 3948
    assert round(training["peak_bytes_worker_max"] / 2**20) == 1029

    # limit of the statements: parameters and fits at the cap of 200 epochs
    parameters = {
        cell["cell"]["model"]: cell["model"]["n_parameters"]
        for payload in (base, training)
        for cell in payload["cells"].values()
        if cell["label"].endswith("_V")
    }
    assert parameters == {
        "gru": 54020,
        "lstm": 71940,
        "xlstm": 7436,
        "mamba": 9812,
        "transformer": 31108,
    }
    assert f"{parameters['lstm'] / parameters['xlstm']:.1f}" == "9.7"
    assert [f"{parameters[n] / parameters['gru']:.3g}" for n in ("lstm", *new)] == [
        "1.33",
        "0.138",
        "0.182",
        "0.576",
    ]
    capped = {
        network: (
            _fits_at_cap(payload, f"{network}_V"),
            _fits_at_cap(payload, f"{network}_V", moisture),
            _fits_at_cap(payload, f"{network}_V", moisture, 64),
        )
        for payload, networks in ((base, ("gru", "lstm")), (training, new))
        for network in networks
    }
    assert capped == {
        "gru": ((93, 140), (19, 35), (3, 5)),
        "lstm": ((80, 140), (10, 35), (0, 5)),
        "xlstm": ((38, 140), (7, 35), (3, 5)),
        "mamba": ((72, 140), (8, 35), (2, 5)),
        "transformer": ((105, 140), (18, 35), (2, 5)),
    }

    # the two checks and the reading
    assert analysis["extension_training_commit"] == training["provenance"]["git/commit"]
    assert analysis["base_training_commit"] == base["provenance"]["git/commit"]
    gate = analysis["identity_gate"]
    assert gate["passed"] and (gate["cells_compared"], gate["values_compared"]) == (70, 15680)
    assert gate["largest_relative_deviation"] == 0.0 and gate["n_mismatches"] == 0
    reproduction = analysis["reproduction_of_befund_136"]
    assert reproduction["passed"] and reproduction["n_mismatches"] == 0
    assert analysis["cells"] == 420
    reading = analysis["reading"]
    assert reading["reading"] == "E-" and reading["within"] == 16
    for network in new:
        assert reading["per_network"][network] == {"data_need": "beyond", "rank": "behind"}
        assert reading["n_star_ranges"][network] == [None, None]
        assert reading["code_of_befund_136"][network] == "L2"
    codes = analysis["codes_by_the_rule_of_befund_136"]
    assert (codes["reading"], codes["per_network"]["gru"], codes["per_network"]["lstm"]) == (
        "L0",
        "LA",
        "L0",
    )

    # product moisture, excited test set, h = 36
    curve = analysis["curves"]["excited"][moisture]["h36"]
    medians = {n: [f"{curve[f'{n}_V'][s]['median']:.3g}" for s in sizes] for n in new}
    assert medians == {
        "xlstm": ["0.00132", "0.0011", "0.00112", "0.000735", "0.000525", "0.000257", "0.000161"],
        "mamba": ["0.00125", "0.000707", "0.000854", "0.000635", "0.000508", "0.000479", "0.00043"],
        "transformer": [
            "0.000698",
            "0.000523",
            "0.000376",
            "0.00027",
            "0.000193",
            "0.000188",
            "0.000143",
        ],
    }
    feasible = analysis["feasibility_seeds_at_or_below_threshold"]["excited"][moisture]
    assert list(feasible["xlstm_V"].values()) == [0, 0, 0, 0, 0, 0, 1]
    assert list(feasible["transformer_V"].values()) == [0, 0, 0, 0, 0, 0, 1]
    assert set(feasible["mamba_V"].values()) == {0}
    last = {n: curve[f"{n}_V"]["64"]["median"] for n in new}
    threshold = analysis["thresholds"][moisture]
    assert [f"{last[n] / threshold:.2f}" for n in new] == ["1.18", "3.16", "1.05"]
    assert [f"{last[n] / curve['gru_V']['64']['median']:.1f}" for n in new] == ["2.4", "6.4", "2.1"]
    assert [f"{last[n] / curve['arx']['64']['median']:.3f}" for n in new] == [
        "0.163",
        "0.436",
        "0.145",
    ]
    noise = analysis["reproduction_noise_of_median"]["excited"][moisture]
    assert max(noise["xlstm_V"], key=noise["xlstm_V"].get) == "16"
    assert f"{noise['xlstm_V']['16']:.2g}" == "7.6e-05"
    assert f"{noise['xlstm_V']['16'] / threshold:.2f}" == "0.56"
    assert max(noise["transformer_V"], key=noise["transformer_V"].get) == "32"
    assert f"{noise['transformer_V']['32']:.2g}" == "1.7e-05"
    assert f"{noise['transformer_V']['32'] / threshold:.2f}" == "0.12"
    assert max(noise["mamba_V"].values()) < 1e-10

    # rank claims: resolved leads of GRU and LSTM, and the cells that are not resolved
    families = analysis["families"]

    def verdicts(family: str, key: str = "verdict") -> list[str]:
        return [families[family]["excited"][moisture]["h36"][s][key] for s in sizes]

    def holm(family: str, n: str) -> float:
        return families[family]["excited"][moisture]["h36"][n]["p_holm"]

    worse_from_8 = ["unresolved"] * 3 + ["worse"] * 4
    worse_at_2_8_64 = (
        ["unresolved", "worse", "unresolved", "worse"] + ["unresolved"] * 2 + ["worse"]
    )
    assert verdicts("xlstm_V_vs_gru_V") == verdicts("xlstm_V_vs_lstm_V") == worse_at_2_8_64
    assert verdicts("mamba_V_vs_gru_V") == verdicts("mamba_V_vs_lstm_V") == worse_from_8
    assert verdicts("transformer_V_vs_gru_V") == worse_from_8
    assert verdicts("transformer_V_vs_lstm_V") == ["unresolved"] * 4 + ["worse"] * 3
    assert [f"{holm('mamba_V_vs_gru_V', '16'):.3g}", f"{holm('mamba_V_vs_lstm_V', '8'):.3g}"] == [
        "0.000282",
        "0.0208",
    ]
    assert [f"{holm('transformer_V_vs_gru_V', n):.3g}" for n in ("16", "64")] == [
        "0.00688",
        "0.00136",
    ]
    assert [f"{holm('transformer_V_vs_lstm_V', n):.3g}" for n in ("8", "16", "64")] == [
        "0.0759",
        "0.0326",
        "0.00774",
    ]
    assert [f"{holm(f'xlstm_V_vs_{r}_V', n):.3g}" for r, n in (("gru", "2"), ("lstm", "64"))] == [
        "0.0276",
        "0.0346",
    ]
    for reference in ("gru", "lstm"):
        for n in ("16", "32"):
            cell = families[f"xlstm_V_vs_{reference}_V"]["excited"][moisture]["h36"][n]
            assert 0.066 < cell["p_holm"] < 0.0705 and cell["seeds_candidate_lower"] == 0
    better_than_arx = {n: [s for s in sizes if reading["better_than_arx"][n][s]] for n in new}
    assert better_than_arx == {
        "xlstm": ["32", "64"],
        "mamba": ["32", "64"],
        "transformer": ["16", "32", "64"],
    }
    assert verdicts("transformer_V_vs_persistence") == ["better"] * 7
    assert verdicts("mamba_V_vs_persistence") == ["unresolved"] + ["better"] * 6
    assert verdicts("xlstm_V_vs_persistence") == ["unresolved"] * 3 + ["better"] * 4
    assert verdicts("mamba_V_vs_transformer_V") == ["unresolved"] * 2 + ["worse"] * 5
    assert (
        verdicts("xlstm_V_vs_transformer_V") == ["unresolved"] + ["worse"] * 3 + ["unresolved"] * 3
    )
    between = verdicts("xlstm_V_vs_mamba_V")
    assert (between[1], between[6]) == ("worse", "better") and between.count("unresolved") == 5
    # no cell of any target, test set or number in which a new network is the better one
    assert not [
        (family, test, target, number, n)
        for family, node in families.items()
        if family.split("_vs_")[0].removesuffix("_V") in new
        and family.split("_vs_")[1] in ("gru_V", "lstm_V")
        for test, by_target in node.items()
        for target, by_number in by_target.items()
        for number, cells in by_number.items()
        for n, cell in cells.items()
        if cell["verdict"] == "better"
    ]

    # the other targets and the constant-run test set: N* as (lower, upper)
    def stars(test: str) -> dict[str, list[tuple[int | None, int | None]]]:
        node = analysis["n_star"][test]
        return {
            n: [(node[t][f"{n}_V"]["lower"], node[t][f"{n}_V"]["upper"]) for t in TARGET_NAMES]
            for n in new
        }

    none = (None, None)
    assert stars("excited") == {
        "xlstm": [none, (32, 64), (16, None), none],
        "mamba": [none, none, none, none],
        "transformer": [none, (16, 16), (8, 8), none],
    }
    assert stars("constant") == {
        "xlstm": [(32, 32), (16, 16), (16, 64), none],
        "mamba": [none, (4, 4), (4, 4), (8, 8)],
        "transformer": [(16, 16), (2, 2), (2, 2), (2, 2)],
    }
    temperature_noise = analysis["reproduction_noise_of_median"]["excited"]
    assert f"{max(temperature_noise[TARGET_NAMES[1]]['xlstm_V'].values()):.2g}" == "0.5"
    assert f"{max(temperature_noise[TARGET_NAMES[2]]['xlstm_V'].values()):.2g}" == "1.1"
    excited = analysis["curves"]["excited"]

    def at_64(number: str, label: str) -> list[str]:
        return [f"{excited[t][number][label]['64']['median']:.3g}" for t in TARGET_NAMES]

    assert at_64("h1", "arx")[:3] == ["5.45e-05", "0.263", "0.263"]
    assert at_64("h1", "xlstm_V") == ["8.12e-05", "0.432", "0.539", "0.00127"]
    assert at_64("h1", "mamba_V") == ["0.000124", "0.534", "0.579", "0.000603"]
    assert at_64("h1", "transformer_V") == ["0.000108", "0.499", "0.496", "0.000389"]
    assert at_64("full_run", "transformer_V") == ["0.00127", "7.85", "5.67", "0.00351"]
    assert at_64("full_run", "arx") == ["0.00131", "1.54", "1.54", "0.00106"]
    assert at_64("full_run", "xlstm_V")[0] == "0.000175"
    assert at_64("full_run", "mamba_V")[0] == "0.000453"
    assert at_64("h36", "transformer_V")[3] == "0.000427"
    constant = analysis["curves"]["constant"][moisture]["h36"]
    assert f"{constant['mamba_V']['64']['median']:.3g}" == "0.000456"

    # epochs and training time in the main run (reported, not compared)
    epochs = analysis["training_epochs"]
    run = {n: [epochs[f"{n}_V"]["epochs_run"][s]["median"] for s in sizes] for n in new}
    assert run == {
        "xlstm": [51, 89, 76, 104.5, 154, 193.5, 165],
        "mamba": [98, 198, 200, 200, 177.5, 200, 200],
        "transformer": [162, 200, 200, 200, 200, 200, 200],
    }
    assert epochs["transformer_V"]["epochs_run"]["8"]["min"] == 200
    best = {n: [epochs[f"{n}_V"]["best_epoch"][s]["median"] for s in sizes] for n in new}
    assert (min(best["transformer"][1:]), max(best["transformer"][1:])) == (191, 197.5)
    assert best["xlstm"] == [30, 68, 55, 83.5, 133, 180, 144]
    elapsed = analysis["training_elapsed_s_median"]
    assert {n: [f"{elapsed[f'{n}_V'][s]:.0f}" for s in sizes] for n in new} == {
        "xlstm": ["63", "117", "107", "270", "516", "1102", "1908"],
        "mamba": ["42", "64", "90", "136", "219", "385", "746"],
        "transformer": ["274", "380", "421", "716", "1173", "2091", "3887"],
    }
    loaded = analysis["inference_us_per_window_under_load_median"]
    assert [f"{loaded[f'{n}_V']['64']:.3g}" for n in ("gru", "lstm", *new)] == [
        "238",
        "159",
        "3.08e+03",
        "929",
        "4.77e+03",
    ]

    # training time alone in one worker: the comparison between networks
    conditions = single["conditions"]
    assert conditions["git/commit"] == training["provenance"]["git/commit"]
    assert conditions["code/interpreter"] == training["provenance"]["code/interpreter"]
    assert conditions["platform"] == training["provenance"]["platform"]
    assert (conditions["workers"], conditions["n_train"], conditions["seed"]) == (1, 64, 1)
    assert single["rule"]["reference"] == "gru" and single["rule"]["arm"] == "V"
    alone = single["networks"]
    assert [alone[n]["n_measurements"] for n in ("gru", "lstm", *new)] == [2, 2, 1, 1, 1]
    assert [alone[n]["epochs_run_sum"] for n in ("gru", "lstm", *new)] == [645, 698, 782, 642, 762]
    assert [f"{w:.1f}" for n in ("gru", "lstm", *new) for w in alone[n]["wall_s"]] == [
        "104.5",
        "105.1",
        "130.7",
        "132.4",
        "907.4",
        "331.4",
        "1926.3",
    ]
    assert [f"{v:.4f}" for n in ("gru", "lstm") for v in alone[n]["fit_s_per_epoch"]] == [
        "0.1618",
        "0.1627",
        "0.1870",
        "0.1894",
    ]
    assert [f"{alone[n]['fit_s_per_epoch'][0]:.3f}" for n in new] == ["1.160", "0.516", "2.523"]
    assert [f"{v:.3f}" for n in ("gru", "lstm") for v in alone[n]["relative_to_reference"]] == [
        "0.997",
        "1.003",
        "1.153",
        "1.168",
    ]
    assert [f"{alone[n]['relative_to_reference_mean']:.3g}" for n in ("lstm", *new)] == [
        "1.16",
        "7.15",
        "3.18",
        "15.6",
    ]
    assert [f"{alone[n]['repeat_spread']:.3f}" for n in ("gru", "lstm")] == ["1.005", "1.013"]
    assert all(alone[n]["repeat_spread"] is None for n in new)
    probe_epochs = {
        entry["network"]: [entry["epochs_run"][t] for t in TARGET_NAMES]
        for entry in single["measurements"]
        if entry["network"] in new
    }
    assert probe_epochs == {
        "xlstm": [182, 200, 200, 200],
        "mamba": [97, 145, 200, 200],
        "transformer": [162, 200, 200, 200],
    }
    reported = {entry["cell"]: entry for entry in single["reported_not_used"]}
    assert {
        key: (f"{entry['wall_s']:.1f}", f"{entry['wall_s_over_arm_v_of_the_record']:.3f}")
        for key, entry in reported.items()
    } == {
        "xlstm_R_n64_s1": ("922.5", "1.017"),
        "mamba_R_n64_s1": ("364.4", "1.100"),
        "transformer_R_n64_s1": ("2099.5", "1.090"),
    }
    # the same cell in the main run (eight workers) against the cell alone
    assert [
        f"{training['cells'][f'{n}_V_n64_s1']['wall_s'] / alone[n]['wall_s'][0]:.2f}" for n in new
    ] == ["3.24", "2.13", "1.95"]

    # inference: the new networks, and GRU and LSTM measured again on the same day
    timing = art["dyssol_dynamic_lc_arch_v1_timing"]["models"]
    again = art["dyssol_dynamic_lc_arch_v1_timing_ref"]["models"]
    earlier = art["dyssol_dynamic_lc_v1_timing"]["models"]
    today = {**timing, **again}
    assert {m: [f"{v:.3g}" for v in _timings(today, m)] for m in ("gru", "lstm", *new)} == {
        "gru": ["6.4", "26.1", "133"],
        "lstm": ["8.69", "42", "86.3"],
        "xlstm": ["27.3", "90.1", "558"],
        "mamba": ["19.3", "64.7", "440"],
        "transformer": ["33.9", "247", "2.9e+03"],
    }
    gru = _timings(today, "gru")
    assert {
        m: [f"{v / g:.3g}" for v, g in zip(_timings(today, m), gru, strict=True)]
        for m in ("lstm", *new)
    } == {
        "lstm": ["1.36", "1.61", "0.648"],
        "xlstm": ["4.26", "3.45", "4.19"],
        "mamba": ["3.02", "2.48", "3.31"],
        "transformer": ["5.3", "9.44", "21.8"],
    }
    assert 900.0 / (1e-3 * _timings(today, "transformer")[0]) > 1e4
    repeat_arx = [
        a / b for a, b in zip(_timings(again, "arx"), _timings(timing, "arx"), strict=True)
    ]
    assert (f"{min(repeat_arx):.3f}", f"{max(repeat_arx):.3f}") == ("0.994", "1.008")
    repeat_persistence = [
        a / b
        for a, b in zip(
            _timings(again, "persistence"), _timings(timing, "persistence"), strict=True
        )
    ]
    assert all(abs(ratio - 1.0) < 0.05 for ratio in repeat_persistence)
    against_136 = [
        a / b
        for m in ("gru", "lstm")
        for a, b in zip(_timings(again, m), _timings(earlier, m), strict=True)
    ]
    assert (f"{min(against_136):.3f}", f"{max(against_136):.3f}") == ("0.978", "1.006")

    # the target lies close to a constant (caveat taken over from Befund 136)
    spread = art["dyssol_dynamic_lc_precheck_v1"]["spread"]["test_excited"][moisture]
    assert [f"{spread['run_mean'][k]:.3g}" for k in ("min", "median", "max")] == [
        "0.0107",
        "0.0112",
        "0.0125",
    ]
    assert (f"{spread['min']:.3g}", f"{spread['max']:.3g}") == ("0.0101", "0.0231")
    assert f"{spread['run_std']['median']:.3g}" == "0.00136"
