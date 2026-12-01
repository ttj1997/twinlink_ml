"""Learning curves on dynamic Dyssol data: data source, cells, N*, reading.

No test here needs the Dyssol installation; the runs are replaced by a first-order response to
the excitation plan.
"""

from __future__ import annotations

import dataclasses
import importlib.util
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


def _fake_training(level: dict[str, float], thresholds: dict[str, float]) -> dict:
    """A training artifact whose errors are ``level[label] / sqrt(N)`` with a small seed effect."""
    sizes, seeds, full = [1, 2, 4, 8, 16, 32, 64], [1, 2, 3, 4, 5], 209
    cells = {}
    for cell in lc.all_cells(sizes, seeds):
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
        }
    return {
        "sizes": sizes,
        "seeds": seeds,
        "thresholds": thresholds,
        "failed": [],
        "cells": cells,
        "dry_run": False,
        "probe": False,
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
