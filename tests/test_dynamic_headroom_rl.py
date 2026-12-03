"""Tests of the RL arm of the dynamic headroom problem (``twinlink_ml.headroom.rl``).

The policy frame (observation, action mapping), the training environment (rounds, truncation,
reward, seeds of the training families) and the evaluation (same truth run as R0-R3, margin search
inside the trained bracket) on a shortened family; a one-round training run per algorithm.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("casadi")
pytest.importorskip("stable_baselines3")

from twinlink_ml.headroom.config import study_process_config
from twinlink_ml.headroom.rl import (
    OBSERVATION_DIM,
    HeadroomVecEnv,
    PolicyFrame,
    RlStudyConfig,
    TestSet,
    evaluate_policy,
    load_rl_config,
    search_margin,
    train_agent,
    training_seed,
)
from twinlink_ml.headroom.study import RunRecord, Solvers, run_controller
from twinlink_ml.headroom.truth import TruthPlant
from twinlink_ml.simulation import ProcessConfig


def _short(config: RlStudyConfig, hours: float) -> RlStudyConfig:
    """The study with a family of 8 scenarios of ``hours`` (4 ambient, 1 of each other type)."""
    scenarios = config.study.scenarios
    study = dataclasses.replace(
        config.study,
        scenarios=dataclasses.replace(
            scenarios,
            duration_s=hours * 3600.0,
            per_type=1,
            ambient=dataclasses.replace(scenarios.ambient, grid_points_per_axis=2),
        ),
    )
    return dataclasses.replace(config, study=study, learning_starts=40, eval_every_rounds=1)


@pytest.fixture(scope="module")
def config() -> RlStudyConfig:
    return _short(load_rl_config(), 1.0)


@pytest.fixture(scope="module")
def process(config: RlStudyConfig) -> ProcessConfig:
    return study_process_config(config.study)


@pytest.fixture(scope="module")
def solvers(config: RlStudyConfig, process: ProcessConfig) -> Solvers:
    return Solvers(config.study, process, steady_cold_starts=config.steady_cold_starts)


@pytest.fixture(scope="module")
def frame(config: RlStudyConfig, process: ProcessConfig, solvers: Solvers) -> PolicyFrame:
    return PolicyFrame.build(config, process, solvers)


@pytest.fixture(scope="module")
def test_set(config: RlStudyConfig, process: ProcessConfig, solvers: Solvers) -> TestSet:
    return TestSet.build(config.study, process, solvers)


def test_config_reads_the_study_and_keeps_the_margin_inside_its_bracket() -> None:
    full = load_rl_config()
    assert full.steady_cold_starts == 8
    assert full.margin_range_kg_per_kg[1] <= full.study.control.margin_upper_kg_per_kg
    assert full.fingerprint != full.study.fingerprint
    assert set(full.budget_cut_seeds) <= set(full.seeds)
    assert full.budget_cut_rounds < full.rounds


def test_training_families_never_use_the_test_seed() -> None:
    full = load_rl_config()
    seeds = {training_seed(full, s, r) for s in full.seeds for r in range(full.rounds + 1)}
    assert len(seeds) == len(full.seeds) * (full.rounds + 1)
    assert full.study.scenarios.seed not in seeds
    clash = dataclasses.replace(full, training_seed_base=full.study.scenarios.seed)
    with pytest.raises(ValueError, match="test family"):
        training_seed(clash, 0, 0)


def test_action_mapping_starts_at_the_fixed_point_and_reaches_the_box(frame: PolicyFrame) -> None:
    zero = frame.command(np.zeros((1, 2)))[0]
    assert zero == pytest.approx(frame.anchor_command, abs=1e-9)
    assert frame.command(np.ones((1, 2)))[0] == pytest.approx(frame.high)
    assert frame.command(-np.ones((1, 2)))[0] == pytest.approx(frame.low)
    # outputs outside [-1, 1] are clipped, never extrapolated
    assert frame.command(np.full((1, 2), 7.0))[0] == pytest.approx(frame.high)


def test_observation_carries_the_bound(frame: PolicyFrame, test_set: TestSet) -> None:
    n = len(test_set.scenarios)
    disturbance = np.stack([s.disturbances[:, 0] for s in test_set.scenarios])
    low = frame.observe(test_set.states, test_set.commands, disturbance, np.full(n, 0.10))
    high = frame.observe(test_set.states, test_set.commands, disturbance, np.full(n, 0.15))
    assert low.shape == (n, OBSERVATION_DIM)
    assert low.dtype == np.float32
    changed = np.flatnonzero(np.any(low != high, axis=0))
    assert list(changed) == [1, 2]  # the bound and the distance to it, nothing else
    assert np.all(np.isfinite(low))
    # the realised command equals the commanded initial point: inside the box
    assert np.all(np.abs(low[:, 5:7]) <= 1.0 + 1e-6)


def test_zero_policy_is_the_fixed_point_controller(
    config: RlStudyConfig,
    process: ProcessConfig,
    solvers: Solvers,
    frame: PolicyFrame,
    test_set: TestSet,
) -> None:
    """The evaluation is the truth run of R0-R3: output 0 reproduces R0 at the start margin."""
    study = config.study
    records = evaluate_policy(
        lambda obs: np.zeros((len(obs), 2)), "zero", 0.02, test_set, study, process, frame
    )
    reference = run_controller("R0", study.line.start_margin_kg_per_kg, test_set.scenarios, solvers)
    assert [r.scenario for r in records] == [r.scenario for r in reference]
    for mine, theirs in zip(records, reference, strict=True):
        assert mine.energy_kwh == pytest.approx(theirs.energy_kwh, rel=1e-9)
        assert mine.max_violation == pytest.approx(theirs.max_violation, abs=1e-12)
        assert mine.margin == 0.02
        assert len(mine.commands) == 12


def test_environment_runs_rounds_and_truncates(
    config: RlStudyConfig, process: ProcessConfig, solvers: Solvers, frame: PolicyFrame
) -> None:
    env = HeadroomVecEnv(config, process, solvers, frame, seed=3)
    assert env.num_envs == 8
    assert env.steps_per_round == 8 * 12
    first = env.reset()
    assert first.shape == (8, OBSERVATION_DIM)
    assert env.round_index == 0
    scenarios, margins = env._scenarios, env._margins.copy()
    low, high = config.margin_range_kg_per_kg
    assert np.all((margins >= low) & (margins <= high))

    # reward of the first interval against an independent truth run
    plant = TruthPlant(
        process,
        scenarios,
        env._plant.state.copy(),
        env._plant.last_commands,
        interval_s=config.study.control.interval_s,
        gas_heater_efficiency=config.study.control.gas_heater_efficiency,
    )
    actions = np.full((8, 2), -0.2)
    plant.advance(frame.command(actions))
    limit = np.array([s.moisture_limit[0] for s in scenarios])
    excess = np.maximum(plant.moisture_so_far - (limit - margins)[:, None], 0.0).mean(axis=1)
    control = config.study.control
    expected = (
        frame.energy_ref_kwh
        - plant.energy_kwh_so_far[:, 0]
        - control.soft_constraint_weight_kwh * control.steps_per_interval * excess
    ) / frame.energy_ref_kwh
    env.step_async(actions)
    _, reward, dones, infos = env.step_wait()
    assert reward == pytest.approx(expected.astype(np.float32), rel=1e-6)
    assert excess.max() > 0.0  # a colder inlet with a large margin exceeds the bound
    assert not dones.any()
    assert infos == [{}] * 8

    for _ in range(10):
        env.step_async(np.zeros((8, 2)))
        _, _, dones, _ = env.step_wait()
        assert not dones.any()
    env.step_async(np.zeros((8, 2)))
    observation, _, dones, infos = env.step_wait()
    assert dones.all()
    assert all(info["TimeLimit.truncated"] for info in infos)
    assert all(info["terminal_observation"].shape == (OBSERVATION_DIM,) for info in infos)
    # the next round has started: another family, the returned observation is its first
    assert env.round_index == 1
    assert env.scenario_seeds == [training_seed(config, 3, 0), training_seed(config, 3, 1)]
    assert env._plant.k == 0
    assert not np.array_equal(observation[0], infos[0]["terminal_observation"])
    assert len(env.round_stats) == 1
    assert 0.0 <= env.round_stats[0]["share_intervals_bound_exceeded"] <= 1.0


def _fake_records(margin: float, threshold: float) -> list[RunRecord]:
    violation = 0.0 if margin >= threshold else 1e-3
    return [
        RunRecord(
            scenario=f"observed/fake/{i:02d}",
            family="observed",
            kind="fake",
            index=i,
            controller="fake",
            margin=margin,
            variant=None,
            energy_kwh=10.0 + margin,
            co2_kg=1.0,
            electric_kwh=1.0,
            gas_kwh=9.0,
            max_violation=violation if i == 1 else 0.0,
            max_bed_temperature=50.0,
            energy_kwh_per_interval=[],
            moisture_max_per_interval=[],
            commands=[],
            solver={"failures": 0},
        )
        for i in range(3)
    ]


def test_margin_search_stays_inside_the_trained_bracket(config: RlStudyConfig) -> None:
    study = config.study
    search, evaluations, final = search_margin(
        lambda m: _fake_records(m, 0.0123), study, upper=0.05, tolerance=2.5e-4
    )
    assert search.converged
    assert 0.0123 <= search.margin <= 0.0123 + 2.5e-4
    assert final[0].margin == search.margin
    assert [e["margin"] for e in evaluations] == sorted(e["margin"] for e in evaluations)
    assert evaluations[0]["n_violating"] == 1

    # no feasible margin up to the upper end: reported, the bracket is not enlarged
    search, evaluations, final = search_margin(
        lambda m: _fake_records(m, 0.08), study, upper=0.05, tolerance=2.5e-4
    )
    assert not search.converged
    assert max(e["margin"] for e in evaluations) == 0.05
    assert final[0].margin == 0.05


def test_bed_temperature_above_its_limit_is_infeasible(config: RlStudyConfig) -> None:
    def hot(margin: float) -> list[RunRecord]:
        records = _fake_records(margin, 0.0)
        return [dataclasses.replace(r, max_bed_temperature=80.5) for r in records]

    search, evaluations, _ = search_margin(hot, config.study, upper=0.05, tolerance=2.5e-4)
    assert not search.converged
    assert not any(e["bed_temperature_ok"] for e in evaluations)


@pytest.mark.parametrize("algorithm", ["SAC", "TD3"])
def test_one_round_of_training_gives_a_complete_record(
    algorithm: str,
    config: RlStudyConfig,
    process: ProcessConfig,
    solvers: Solvers,
    test_set: TestSet,
    tmp_path: Path,
) -> None:
    result = train_agent(
        config,
        process,
        solvers,
        test_set,
        algorithm,
        0,
        rounds=1,
        curve_margin=0.01,
        search_tolerance=0.0125,
        checkpoint_dir=tmp_path,
        log=lambda _message: None,
    )
    assert result["steps"] == result["steps_per_round"] == 8 * 12
    assert result["training_scenario_seeds"] == [training_seed(config, 0, 0)]
    assert len(result["learning_curve"]) == 1
    assert len(result["training_rounds"]) == 1
    assert len(result["records"]) == 8
    assert all(np.isfinite(r["energy_kwh"]) for r in result["records"])
    assert len(result["records"][0]["inlet_command_per_interval"]) == 12
    assert result["search"]["margin"] <= config.margin_range_kg_per_kg[1]
    assert (tmp_path / result["checkpoint_final"]).is_file()
    margins = [e["margin"] for e in result["evaluations"]]
    assert result["search"]["margin"] in margins
