r"""RL controllers (SAC, TD3) for the dynamic headroom problem (docs/NN_dynamic_headroom_rl.md).

The problem is that of ``docs/24_dynamic_headroom.md`` unchanged: truth = the grey-box model on
:class:`~.truth.TruthPlant`, commands (inlet temperature, gas velocity) piecewise constant on the
control grid, product-moisture limit as a path condition at every truth sample. This module adds a
learned controller with the information of R3 (no disturbance preview).

Policy input (``OBSERVATION_DIM`` entries, all scaled to order one)
    product moisture ``X``, the moisture bound ``limit - m``, their difference, bed temperature,
    solid mass, the realised (rate-limited) command, the five disturbance channels at the interval
    start. The planning margin ``m`` enters through the bound: one trained policy can be asked for
    any margin, so the smallest family-wide margin is searched AFTER training, as for R0-R3.
Action
    ``delta`` in ``[-1, 1]^2``; executed normalised command ``clip(anchor + s * delta, -1, 1)``
    with the anchor at the fixed operating point (steady optimum at the nominal disturbance, bound
    ``limit - start margin``) and ``s = rl.action_scale``. The actor's output layer starts at zero,
    so the untrained deterministic policy is the fixed point.
Reward per control interval
    ``(E_ref - E - w * n_nodes * mean_samples(max(X - bound, 0))) / E_ref`` with ``E`` the energy
    of the interval on the truth model (kWh), ``w = control.soft_constraint_weight_kwh`` and
    ``n_nodes = control.steps_per_interval`` -- the L1 penalty of the R3 optimiser (weight per
    30 s node and kg/kg), taken over the truth samples -- and ``E_ref`` the energy of one interval
    at the anchor. No step, no sentinel value (CLAUDE.md, known pitfalls).
Training
    One round = one freshly drawn family "observed" (the generators of the study with another
    seed), all scenarios in lockstep as ONE vectorised environment (a truth interval costs about
    the same for 1 and for 105 scenarios). Episode = one scenario from its common initial state,
    truncated at its end. The margin of an episode is uniform in ``rl.margin_range_kg_per_kg``.
    The test family (``scenarios.seed`` of the study) is never drawn.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import yaml
from stable_baselines3.common.vec_env import VecEnv

from twinlink_ml.simulation import ProcessConfig

from .config import REPO_ROOT, HeadroomStudyConfig, load_headroom_config
from .controllers import nominal_disturbance
from .margin import MarginSearch, bisect_margin
from .scenarios import Scenario, build_scenarios
from .study import RunRecord, Solvers, initial_conditions
from .truth import TruthPlant

__all__ = [
    "DEFAULT_RL_CONFIG_PATH",
    "OBSERVATION_DIM",
    "HeadroomVecEnv",
    "PolicyFrame",
    "RlStudyConfig",
    "TestSet",
    "evaluate_policy",
    "load_rl_config",
    "make_agent",
    "record_summary",
    "search_margin",
    "summarise_evaluation",
    "train_agent",
    "training_seed",
    "zero_init_actor_output",
]

DEFAULT_RL_CONFIG_PATH = REPO_ROOT / "conf" / "headroom" / "dynamic_headroom_rl.yaml"
OBSERVATION_DIM = 12
FAMILY = "observed"

# Scales of the observation (fixed constants of the encoding, not study settings).
_MOISTURE_CENTRE = 0.125
_MOISTURE_SCALE = 0.025
_GAP_SCALE = 0.005
_GAP_CLIP = 5.0
_BED_CENTRE_C = 45.0
_BED_SCALE_K = 15.0
_SOLID_MASS_GAIN = 10.0
_SPRAY_RELATIVE_SCALE = 0.1
_OFFSET_SCALE_K = 3.0

Predictor = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True, slots=True)
class RlStudyConfig:
    """Settings of ``conf/headroom/dynamic_headroom_rl.yaml`` plus the study they refer to."""

    version: int
    study: HeadroomStudyConfig
    steady_cold_starts: int
    algorithms: tuple[str, ...]
    seeds: tuple[int, ...]
    rounds: int
    training_seed_base: int
    learning_starts: int
    eval_every_rounds: int
    margin_range_kg_per_kg: tuple[float, float]
    action_scale: float
    td3_action_noise_std: float
    budget_wall_clock_h: float
    budget_cut_seeds: tuple[int, ...]
    budget_cut_rounds: int
    raw: dict[str, Any] = dataclasses.field(compare=False, repr=False)

    @property
    def fingerprint(self) -> str:
        """Hash of this YAML and of the study YAML it reads (sorted JSON)."""
        text = json.dumps({"rl": self.raw, "study": self.study.raw}, sort_keys=True)
        return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def load_rl_config(path: Path | str = DEFAULT_RL_CONFIG_PATH) -> RlStudyConfig:
    """Read the RL YAML and the study YAML it names."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    rl, budget = raw["rl"], raw["budget"]
    study = load_headroom_config(REPO_ROOT / raw["study_config"])
    low, high = (float(v) for v in rl["margin_range_kg_per_kg"])
    if not 0.0 <= low < high <= study.control.margin_upper_kg_per_kg + 1e-12:
        raise ValueError(
            "margin_range_kg_per_kg must lie inside the bisection bracket of the study"
        )
    algorithms = tuple(str(a) for a in rl["algorithms"])
    if set(algorithms) - {"SAC", "TD3"}:
        raise ValueError(f"unknown algorithms {algorithms}")
    return RlStudyConfig(
        version=int(raw["version"]),
        study=study,
        steady_cold_starts=int(raw["steady_cold_starts"]),
        algorithms=algorithms,
        seeds=tuple(int(s) for s in rl["seeds"]),
        rounds=int(rl["rounds"]),
        training_seed_base=int(rl["training_seed_base"]),
        learning_starts=int(rl["learning_starts"]),
        eval_every_rounds=int(rl["eval_every_rounds"]),
        margin_range_kg_per_kg=(low, high),
        action_scale=float(rl["action_scale"]),
        td3_action_noise_std=float(rl["td3_action_noise_std"]),
        budget_wall_clock_h=float(budget["wall_clock_h"]),
        budget_cut_seeds=tuple(int(s) for s in budget["cut_seeds"]),
        budget_cut_rounds=int(budget["cut_rounds"]),
        raw=raw,
    )


def training_seed(config: RlStudyConfig, seed: int, round_index: int) -> int:
    """Scenario seed of training round ``round_index`` of agent seed ``seed``."""
    value = config.training_seed_base + 1000 * seed + round_index
    if value == config.study.scenarios.seed:
        raise ValueError("a training round would draw the test family")
    return value


@dataclass(frozen=True, eq=False)
class PolicyFrame:
    """Encoding shared by training and evaluation: observation, action mapping, reward scale."""

    low: np.ndarray  # action box, (inlet temperature, gas velocity)
    high: np.ndarray
    anchor_normalised: np.ndarray
    anchor_command: np.ndarray
    action_scale: float
    energy_ref_kwh: float
    solid_mass_kg: float
    nominal_spray_kg_per_h: float
    disturbance_low: np.ndarray  # ambient temperature, relative humidity, solid fraction
    disturbance_high: np.ndarray

    @classmethod
    def build(cls, config: RlStudyConfig, process: ProcessConfig, solvers: Solvers) -> PolicyFrame:
        """Frame of the study: anchor = fixed point with the start margin (one steady solve)."""
        study = config.study
        inlet, gas = process.actions.inlet_temperature_celsius, process.actions.gas_velocity_m_per_s
        low = np.array([inlet.minimum, gas.minimum])
        high = np.array([inlet.maximum, gas.maximum])
        bound = study.line.product_moisture_limit_kg_per_kg - study.line.start_margin_kg_per_kg
        point = solvers.steady.solve(nominal_disturbance(study, process), bound)
        anchor = np.clip(2.0 * (point.command - low) / (high - low) - 1.0, -1.0, 1.0)
        dist = process.disturbances
        ranges = (
            dist.ambient_temperature_celsius,
            dist.ambient_relative_humidity,
            dist.suspension_solid_fraction,
        )
        return cls(
            low=low,
            high=high,
            anchor_normalised=anchor,
            anchor_command=point.command.copy(),
            action_scale=config.action_scale,
            energy_ref_kwh=point.power_kw * study.control.interval_s / 3600.0,
            solid_mass_kg=float(process.geometry.bed_mass_solid_setpoint_kg),
            nominal_spray_kg_per_h=study.line.nominal_spray_rate_kg_per_h,
            disturbance_low=np.array([r.minimum for r in ranges]),
            disturbance_high=np.array([r.maximum for r in ranges]),
        )

    def command(self, delta: np.ndarray) -> np.ndarray:
        """Commands ``(n, 2)`` in physical units for agent outputs ``delta`` in ``[-1, 1]^2``."""
        clipped = np.clip(np.asarray(delta, dtype=np.float64), -1.0, 1.0)
        normalised = np.clip(self.anchor_normalised + self.action_scale * clipped, -1.0, 1.0)
        return self.low + 0.5 * (normalised + 1.0) * (self.high - self.low)

    def observe(
        self,
        state: np.ndarray,
        realised: np.ndarray,
        disturbance: np.ndarray,
        bound: np.ndarray,
    ) -> np.ndarray:
        """Observation ``(n, OBSERVATION_DIM)`` from true state ``(n, 4)`` and inputs."""
        moisture = state[:, 1] / state[:, 0]
        ambient = (
            2.0
            * (disturbance[:, 0:3] - self.disturbance_low)
            / (self.disturbance_high - self.disturbance_low)
            - 1.0
        )
        columns = [
            (moisture - _MOISTURE_CENTRE) / _MOISTURE_SCALE,
            (bound - _MOISTURE_CENTRE) / _MOISTURE_SCALE,
            np.clip((bound - moisture) / _GAP_SCALE, -_GAP_CLIP, _GAP_CLIP),
            (state[:, 3] - _BED_CENTRE_C) / _BED_SCALE_K,
            _SOLID_MASS_GAIN * (state[:, 0] / self.solid_mass_kg - 1.0),
            *(2.0 * (realised - self.low) / (self.high - self.low) - 1.0).T,
            *ambient.T,
            (disturbance[:, 3] / self.nominal_spray_kg_per_h - 1.0) / _SPRAY_RELATIVE_SCALE,
            disturbance[:, 4] / _OFFSET_SCALE_K,
        ]
        return np.stack(columns, axis=1).astype(np.float32)


def _disturbance_at(scenarios: Sequence[Scenario], sample: int) -> np.ndarray:
    return np.stack([s.disturbances[:, min(sample, s.n_samples - 1)] for s in scenarios])


def _limit_at(scenarios: Sequence[Scenario], sample: int) -> np.ndarray:
    return np.array([s.moisture_limit[min(sample, s.n_samples - 1)] for s in scenarios])


class HeadroomVecEnv(VecEnv):
    """Vectorised training environment: one family of scenarios in lockstep (module docstring)."""

    def __init__(
        self,
        config: RlStudyConfig,
        process: ProcessConfig,
        solvers: Solvers,
        frame: PolicyFrame,
        seed: int,
    ) -> None:
        self._config = config
        self._study = config.study
        self._process = process
        self._solvers = solvers
        self._frame = frame
        self._agent_seed = seed
        control = self._study.control
        self._spi = round(control.interval_s / self._study.scenarios.sample_time_s)
        self._nodes = control.steps_per_interval
        self._weight = control.soft_constraint_weight_kwh
        self.round_index = -1
        self.round_stats: list[dict[str, float]] = []
        self.scenario_seeds: list[int] = []
        self._actions = np.zeros((0, 2))
        self._start_round()
        super().__init__(
            len(self._scenarios),
            gym.spaces.Box(-np.inf, np.inf, shape=(OBSERVATION_DIM,), dtype=np.float32),
            gym.spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32),
        )

    # ------------------------------------------------------------------ rounds

    def _start_round(self) -> None:
        self.round_index += 1
        seed = training_seed(self._config, self._agent_seed, self.round_index)
        study = dataclasses.replace(
            self._study, scenarios=dataclasses.replace(self._study.scenarios, seed=seed)
        )
        self._scenarios = build_scenarios(study, self._process, FAMILY)
        states, commands = initial_conditions(self._solvers, self._scenarios)
        self._plant = TruthPlant(
            self._process,
            self._scenarios,
            states,
            commands,
            interval_s=self._study.control.interval_s,
            gas_heater_efficiency=self._study.control.gas_heater_efficiency,
        )
        rng = np.random.default_rng([self._config.training_seed_base, self._agent_seed, seed])
        low, high = self._config.margin_range_kg_per_kg
        self._margins = rng.uniform(low, high, len(self._scenarios))
        self.scenario_seeds.append(seed)
        self._stats = {"reward": 0.0, "bound_exceeded": 0.0, "limit_exceeded": 0.0, "energy": 0.0}

    def _observation(self) -> np.ndarray:
        sample = self._plant.k * self._spi
        bound = _limit_at(self._scenarios, sample) - self._margins
        return self._frame.observe(
            self._plant.state,
            self._plant.last_commands,
            _disturbance_at(self._scenarios, sample),
            bound,
        )

    # ------------------------------------------------------------------ VecEnv interface

    def reset(self) -> np.ndarray:
        """Observation at the start of the current round (a started round is replaced)."""
        if self._plant.k:
            self._start_round()
        return self._observation()

    def step_async(self, actions: np.ndarray) -> None:
        """Store the actions of the next interval."""
        self._actions = np.asarray(actions, dtype=np.float64)

    def step_wait(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
        """Simulate one control interval on the truth model."""
        plant = self._plant
        limit = _limit_at(self._scenarios, plant.k * self._spi)
        bound = limit - self._margins
        plant.advance(self._frame.command(self._actions))
        moisture = plant.moisture_so_far[:, -self._spi :]
        energy = plant.energy_kwh_so_far[:, -1]
        excess = np.maximum(moisture - bound[:, None], 0.0).mean(axis=1)
        penalty = self._weight * self._nodes * excess
        reference = self._frame.energy_ref_kwh
        reward = (reference - energy - penalty) / reference
        stats = self._stats
        stats["reward"] += float(reward.mean())
        stats["energy"] += float(energy.mean())
        stats["bound_exceeded"] += float((excess > 0.0).mean())
        stats["limit_exceeded"] += float((moisture.max(axis=1) > limit).mean())
        done = plant.k >= plant.n_intervals
        infos: list[dict[str, Any]] = [{} for _ in range(self.num_envs)]
        if done:
            terminal = self._observation()
            for i, info in enumerate(infos):
                info["TimeLimit.truncated"] = True
                info["terminal_observation"] = terminal[i]
            steps = plant.n_intervals
            self.round_stats.append(
                {
                    "round": float(self.round_index),
                    "mean_reward": stats["reward"] / steps,
                    "mean_energy_kwh_per_interval": stats["energy"] / steps,
                    "share_intervals_bound_exceeded": stats["bound_exceeded"] / steps,
                    "share_intervals_limit_exceeded": stats["limit_exceeded"] / steps,
                }
            )
            self._start_round()
        observation = self._observation()
        dones = np.full(self.num_envs, done)
        return observation, reward.astype(np.float32), dones, infos

    def close(self) -> None:
        """Nothing to release."""

    def get_attr(self, attr_name: str, indices: Any = None) -> list[Any]:  # noqa: ARG002
        """Attribute of this environment, once per sub-environment (stable-baselines3 interface)."""
        return [getattr(self, attr_name, None)] * self.num_envs

    def set_attr(self, attr_name: str, value: Any, indices: Any = None) -> None:
        """Not supported (the sub-environments are one batch)."""
        raise NotImplementedError("the sub-environments are one batch")

    def env_method(
        self,
        method_name: str,
        *method_args: Any,
        indices: Any = None,
        **method_kwargs: Any,
    ) -> list[Any]:
        """Not supported (the sub-environments are one batch)."""
        raise NotImplementedError("the sub-environments are one batch")

    def env_is_wrapped(self, wrapper_class: Any, indices: Any = None) -> list[bool]:  # noqa: ARG002
        """No wrappers."""
        return [False] * self.num_envs

    @property
    def steps_per_round(self) -> int:
        """Environment steps of one round (scenarios x control intervals)."""
        return self.num_envs * self._plant.n_intervals


# ---------------------------------------------------------------------------------- evaluation


@dataclass(frozen=True, eq=False)
class TestSet:
    """Test scenarios with their common initial conditions (as :func:`~.study.run_controller`)."""

    __test__ = False  # not a pytest class

    scenarios: list[Scenario]
    states: np.ndarray
    commands: np.ndarray

    @classmethod
    def build(cls, study: HeadroomStudyConfig, process: ProcessConfig, solvers: Solvers) -> TestSet:
        """The family "observed" of the study (its own seed) and its initial conditions."""
        scenarios = build_scenarios(study, process, FAMILY)
        states, commands = initial_conditions(solvers, scenarios)
        return cls(scenarios, states, commands)


def evaluate_policy(
    predict: Predictor,
    label: str,
    margin: float,
    test: TestSet,
    study: HeadroomStudyConfig,
    process: ProcessConfig,
    frame: PolicyFrame,
) -> list[RunRecord]:
    """Run a deterministic policy with planning margin ``margin`` on the test scenarios.

    ``predict`` maps observations ``(n, OBSERVATION_DIM)`` to agent outputs ``(n, 2)``. The
    records have the form of :func:`~.study.run_controller` (truth model, every sample).
    """
    plant = TruthPlant(
        process,
        test.scenarios,
        test.states,
        test.commands,
        interval_s=study.control.interval_s,
        gas_heater_efficiency=study.control.gas_heater_efficiency,
    )
    for _ in range(plant.n_intervals):
        bound = plant.current_limit() - margin
        observation = frame.observe(
            plant.state, plant.last_commands, plant.current_disturbance(), bound
        )
        plant.advance(frame.command(predict(observation)))
    result = plant.result()
    spi = round(study.control.interval_s / result.sample_time_s)
    return [
        RunRecord(
            scenario=scenario.name,
            family=scenario.family,
            kind=scenario.kind,
            index=scenario.index,
            controller=label,
            margin=float(margin),
            variant=None,
            energy_kwh=float(result.energy_kwh[i]),
            co2_kg=float(result.co2_kg[i]),
            electric_kwh=float(result.electric_kwh_per_interval[i].sum()),
            gas_kwh=float(result.gas_kwh_per_interval[i].sum()),
            max_violation=float(result.max_violation[i]),
            max_bed_temperature=float(result.bed_temperature[i].max()),
            energy_kwh_per_interval=[float(v) for v in result.energy_kwh_per_interval[i]],
            moisture_max_per_interval=[
                float(v) for v in result.moisture[i].reshape(-1, spi).max(axis=1)
            ],
            commands=[[float(a), float(b)] for a, b in result.commands[i]],
            solver={"failures": 0},
        )
        for i, scenario in enumerate(test.scenarios)
    ]


def summarise_evaluation(
    records: Sequence[RunRecord], study: HeadroomStudyConfig
) -> dict[str, Any]:
    """Feasibility and energy of one evaluation (all test scenarios at one margin).

    Feasible: the moisture path condition holds in every scenario (tolerance of the study) and
    the bed temperature stays at or below its limit.
    """
    tolerance = study.control.violation_tolerance_kg_per_kg
    violation = np.array([r.max_violation for r in records])
    bed = np.array([r.max_bed_temperature for r in records])
    bed_ok = bool(bed.max() <= study.line.bed_temperature_limit_celsius)
    return {
        "margin": float(records[0].margin),
        "feasible": bool(np.all(violation <= tolerance)) and bed_ok,
        "n_violating": int(np.sum(violation > tolerance)),
        "max_violation": float(violation.max()),
        "max_bed_temperature": float(bed.max()),
        "bed_temperature_ok": bed_ok,
        "energy_kwh_total": float(sum(r.energy_kwh for r in records)),
        "energy_kwh": [float(f"{r.energy_kwh:.8g}") for r in records],
        "max_violation_per_scenario": [float(f"{r.max_violation:.4g}") for r in records],
    }


def search_margin(
    evaluate: Callable[[float], list[RunRecord]],
    study: HeadroomStudyConfig,
    *,
    upper: float,
    tolerance: float,
) -> tuple[MarginSearch, list[dict[str, Any]], list[RunRecord]]:
    """Smallest margin in ``[0, upper]`` at which the policy is feasible on every test scenario.

    Bisection as for R0-R3 (:func:`~.margin.bisect_margin`), on all scenarios at every step and
    WITHOUT enlarging the bracket: the policy was trained for margins up to ``upper`` only. The
    returned margin was evaluated as feasible, unless ``converged`` is false (then no margin up to
    ``upper`` holds and the records are those at ``upper``). Monotonicity in the margin is assumed
    by the bisection and not guaranteed for a learned policy; every evaluation is returned, so the
    analysis can count feasible margins below infeasible ones.
    """
    evaluations: dict[float, tuple[dict[str, Any], list[RunRecord]]] = {}

    def feasible(margin: float) -> bool:
        records = evaluate(margin)
        evaluations[margin] = (summarise_evaluation(records, study), records)
        return bool(evaluations[margin][0]["feasible"])

    search = bisect_margin(feasible, lower=0.0, upper=upper, tolerance=tolerance, max_upper=upper)
    summaries = [evaluations[m][0] for m in sorted(evaluations)]
    return search, summaries, evaluations[search.margin][1]


# ---------------------------------------------------------------------------------- training


def zero_init_actor_output(model: Any) -> None:
    """Zero the output layer of the actor mean (SAC: ``mu``; TD3: last linear layer of ``mu``)."""
    import torch

    mu = model.actor.mu
    layer = (
        mu
        if isinstance(mu, torch.nn.Linear)
        else [m for m in mu if isinstance(m, torch.nn.Linear)][-1]
    )
    layer.weight.data.zero_()
    layer.bias.data.zero_()
    if hasattr(model, "actor_target"):
        model.actor_target.load_state_dict(model.actor.state_dict())


def make_agent(config: RlStudyConfig, algorithm: str, seed: int, env: HeadroomVecEnv) -> Any:
    """SAC or TD3 with the stable-baselines3 defaults and the settings of the config."""
    from stable_baselines3 import SAC, TD3
    from stable_baselines3.common.noise import NormalActionNoise

    common: dict[str, Any] = {
        "learning_starts": config.learning_starts,
        "train_freq": 1,
        "gradient_steps": -1,
        "seed": seed,
        "device": "cpu",
        "verbose": 0,
    }
    if algorithm == "SAC":
        model: Any = SAC("MlpPolicy", env, **common)
    elif algorithm == "TD3":
        noise = NormalActionNoise(np.zeros(2), np.full(2, config.td3_action_noise_std))
        model = TD3("MlpPolicy", env, action_noise=noise, **common)
    else:
        raise ValueError(f"unknown algorithm {algorithm!r}")
    zero_init_actor_output(model)
    return model


def _command_statistics(records: Sequence[RunRecord], frame: PolicyFrame) -> dict[str, Any]:
    """Spread of the commands over scenarios and intervals (a collapsed policy has none)."""
    commands = np.array([r.commands for r in records])  # (n, intervals, 2)
    flat = commands.reshape(-1, 2)
    at_low = np.isclose(flat, frame.low, atol=1e-6).mean(axis=0)
    at_high = np.isclose(flat, frame.high, atol=1e-6).mean(axis=0)
    return {
        "inlet_mean": float(flat[:, 0].mean()),
        "inlet_std": float(flat[:, 0].std()),
        "gas_velocity_mean": float(flat[:, 1].mean()),
        "gas_velocity_std": float(flat[:, 1].std()),
        "share_at_lower_bound": [float(v) for v in at_low],
        "share_at_upper_bound": [float(v) for v in at_high],
    }


def record_summary(record: RunRecord) -> dict[str, Any]:
    """Record for the artifact: scalars plus the rounded per-interval courses."""
    data = record.as_dict()
    commands = np.array(data.pop("commands"))
    data["energy_kwh_per_interval"] = [float(f"{v:.6g}") for v in data["energy_kwh_per_interval"]]
    data["moisture_max_per_interval"] = [
        float(f"{v:.6g}") for v in data["moisture_max_per_interval"]
    ]
    data["inlet_command_per_interval"] = [float(f"{v:.5g}") for v in commands[:, 0]]
    data["gas_velocity_command_per_interval"] = [float(f"{v:.5g}") for v in commands[:, 1]]
    return data


def train_agent(
    config: RlStudyConfig,
    process: ProcessConfig,
    solvers: Solvers,
    test: TestSet,
    algorithm: str,
    seed: int,
    *,
    rounds: int,
    curve_margin: float,
    search_tolerance: float,
    checkpoint_dir: Path | None,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Train one agent, record its learning curve and search its family-wide margin.

    Selection rule (fixed before the run): the policy after ``rounds`` rounds is the one that is
    evaluated; the learning curve (deterministic policy on the test family at ``curve_margin``
    every ``eval_every_rounds`` rounds) is recorded and used for no choice.
    """
    import torch

    torch.set_num_threads(1)
    study = config.study
    frame = PolicyFrame.build(config, process, solvers)
    env = HeadroomVecEnv(config, process, solvers, frame, seed)
    model = make_agent(config, algorithm, seed, env)
    label = f"{algorithm}_s{seed}"

    def predict(observation: np.ndarray) -> np.ndarray:
        return np.asarray(model.predict(observation, deterministic=True)[0])

    def evaluate(margin: float) -> list[RunRecord]:
        return evaluate_policy(predict, algorithm, margin, test, study, process, frame)

    curve: list[dict[str, Any]] = []
    round_seconds: list[float] = []
    eval_seconds: list[float] = []
    done = 0
    while done < rounds:
        chunk = min(config.eval_every_rounds, rounds - done)
        start = time.perf_counter()
        model.learn(
            total_timesteps=chunk * env.steps_per_round,
            reset_num_timesteps=False,
            progress_bar=False,
        )
        round_seconds += [(time.perf_counter() - start) / chunk] * chunk
        done += chunk
        start = time.perf_counter()
        records = evaluate(curve_margin)
        eval_seconds.append(time.perf_counter() - start)
        point = summarise_evaluation(records, study)
        point.update(
            {
                "round": done,
                "steps": int(model.num_timesteps),
                "commands": _command_statistics(records, frame),
            }
        )
        curve.append(point)
        log(
            f"{label} round {done}/{rounds}: test energy {point['energy_kwh_total']:.2f} kWh at "
            f"margin {curve_margin:.5f}, {point['n_violating']} scenarios violate (max "
            f"{point['max_violation']:.2e}), {round_seconds[-1]:.0f} s per round"
        )
    checkpoint = None
    if checkpoint_dir is not None:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        path = checkpoint_dir / f"{label}_final.zip"
        model.save(path)
        checkpoint = path.name
    start = time.perf_counter()
    search, evaluations, final = search_margin(
        evaluate,
        study,
        upper=config.margin_range_kg_per_kg[1],
        tolerance=search_tolerance,
    )
    search_seconds = time.perf_counter() - start
    log(
        f"{label} margin {search.margin:.6f} (converged {search.converged}, "
        f"{len(evaluations)} evaluations, {search_seconds / 60:.1f} min)"
    )
    return {
        "algorithm": algorithm,
        "seed": seed,
        "rounds": rounds,
        "steps": int(model.num_timesteps),
        "steps_per_round": env.steps_per_round,
        "n_envs": env.num_envs,
        "training_scenario_seeds": env.scenario_seeds[:rounds],
        "anchor_command": [float(v) for v in frame.anchor_command],
        "energy_ref_kwh": frame.energy_ref_kwh,
        "curve_margin": float(curve_margin),
        "learning_curve": curve,
        "training_rounds": env.round_stats[:rounds],
        "search": {
            "margin": search.margin,
            "bracket": list(search.bracket),
            "converged": search.converged,
            "evaluations": [[m, ok] for m, ok in search.evaluations],
        },
        "evaluations": evaluations,
        "records": [record_summary(r) for r in final],
        "final_commands": _command_statistics(final, frame),
        "checkpoint_final": checkpoint,
        "round_seconds": round_seconds,
        "eval_seconds": eval_seconds,
        "search_seconds": search_seconds,
    }
