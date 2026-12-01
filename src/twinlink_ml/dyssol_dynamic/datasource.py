"""Dynamic Dyssol runs behind the data interface of the sequence models.

Study ``docs/NN_dyssol_dynamic_lc.md``. Chain and flowsheet are those of the probe (Befund 135,
``docs/54``), unchanged: :func:`~twinlink_ml.dyssol_dynamic.flowsheets.dryer_script` with a
:class:`~twinlink_ml.dyssol_dynamic.excitation.ExcitationPlan` per run. This module adds

* the pools of the study (:class:`PoolPlan`): training pool, validation pool, excited test set and
  constant-run test set, each with seeds of its own;
* the signals of the dryer from an export (:func:`dryer_signals`, the definition of the probe);
* the container the training code consumes (:class:`DyssolData`): a
  :class:`~twinlink_ml.simulation.base.Trajectory`, run-level splits and a
  ``DataSpec.new_study(...)``.

``DataSpec.new_study`` in spirit (decision of the project lead, 2026-12-01)
--------------------------------------------------------------------------
What carries over:

* **Planned future set points.** ``Trajectory.requested_actions`` holds the levels of the
  excitation plan (the set point a controller would command), ``Trajectory.actions`` the inputs as
  Dyssol applied them (from the export). With ``future_actions="planned"`` the future part of a
  window sees the plan, the history the applied inputs.
* **The counted guard.** ``Trajectory.n_projected_steps`` counts, per run, the grid steps at which
  an applied input differs from its planned level. No limiter exists in the flowsheet; the only
  expected cause is a grid point inside a ramp.
* **Run-level splits, nested training subsets**, the preset version in records and fingerprints.

What does not carry over (reasoned exceptions, recorded as :data:`PRESET_EXCEPTIONS`):

* ``solid_fraction_process="independent"``: the flowsheet has no disturbance channel at all; the
  dry solids flow and the state of the feeds are constant.
* ``gas_velocity_cap="initial_diameter"``: the stock unit has no growth and no fluidisation
  window, so there is no terminal velocity to cap at and no projection.
* The sensor model: ``Trajectory.measurements`` equals ``Trajectory.outputs`` (no noise model for
  quantities of an invented design).
* One master seed per pool realisation: the pool is fixed (Dyssol runs are the cost); a seed of
  the learning curve permutes the pool and initialises the network (as in ``docs/45``).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from twinlink_ml.data.splits import RunSplit
from twinlink_ml.dyssol_dynamic.excitation import Channel, ExcitationPlan
from twinlink_ml.dyssol_dynamic.export import Series, resample
from twinlink_ml.dyssol_dynamic.flowsheets import (
    DRYER_COMPOUNDS,
    GAS_FLOW,
    GAS_TEMPERATURE,
    LIQUID_FEED,
    DryerSetup,
    default_plan,
)
from twinlink_ml.evaluation.experiments import DataSpec
from twinlink_ml.simulation.base import Trajectory
from twinlink_ml.utils.seeding import SeedBundle

__all__ = [
    "ACTION_NAMES",
    "PRESET_EXCEPTIONS",
    "ROLES",
    "TARGET_NAMES",
    "DyssolData",
    "PoolPlan",
    "RunPlan",
    "build_trajectory",
    "constant_plan",
    "dryer_signals",
    "grid_loss",
    "setup_fingerprint",
    "study_spec",
]

TARGET_NAMES: Final[tuple[str, ...]] = (
    "product_moisture_kg_per_kg",
    "product_temperature_kelvin",
    "exhaust_temperature_kelvin",
    "exhaust_humidity_kg_per_kg",
)
ACTION_NAMES: Final[tuple[str, ...]] = (GAS_TEMPERATURE, GAS_FLOW, LIQUID_FEED)

TRAIN: Final = "train"
VALIDATION: Final = "validation"
TEST_EXCITED: Final = "test_excited"
TEST_CONSTANT: Final = "test_constant"
ROLES: Final[tuple[str, ...]] = (TRAIN, VALIDATION, TEST_EXCITED, TEST_CONSTANT)

PRESET_EXCEPTIONS: Final[dict[str, str]] = {
    "solid_fraction_process": "no disturbance channel in the flowsheet (feeds constant)",
    "gas_velocity_cap": "the stock unit has no growth and no fluidisation window; no projection",
    "measurement_noise": "measurements equal outputs (no sensor model for an invented design)",
    "master_seed": "fixed pool; a seed permutes the pool and initialises the network (docs/45)",
}
"""Options of ``DataSpec.new_study`` (and of the protocol of Befund 94) without a counterpart."""

SPLIT_LABEL: Final = "dyssol_dynamic_lc"


@dataclass(frozen=True)
class RunPlan:
    """One Dyssol run of the study: its role, its seed and its excitation plan."""

    run_id: str
    role: str
    seed: int
    plan: ExcitationPlan


def constant_plan(
    seed: int, duration_s: float, edge_s: float, inner_fraction: float
) -> ExcitationPlan:
    """One hold over the whole run; levels drawn in the central part of every channel's range.

    ``inner_fraction`` 0.6 means the central 60 % of the range of the excited plan. The plan is an
    ordinary :class:`ExcitationPlan` with one hold, so script and export are those of the chain.
    """
    if not 0.0 < inner_fraction <= 1.0:
        raise ValueError("inner_fraction must lie in (0, 1]")
    margin = 0.5 * (1.0 - inner_fraction)
    hold = round(duration_s)
    channels = tuple(
        Channel(c.name, c.low + margin * (c.high - c.low), c.high - margin * (c.high - c.low))
        for c in default_plan(seed, duration_s, edge_s).channels
    )
    return ExcitationPlan(
        seed=seed,
        duration_s=duration_s,
        hold_min_s=hold,
        hold_max_s=hold,
        channels=channels,
        edge_s=edge_s,
    )


@dataclass(frozen=True)
class PoolPlan:
    """The four pools of the study; every pool has consecutive seeds of its own."""

    duration_s: float = 7200.0
    edge_s: float = 5.0
    train_first_seed: int = 1000
    n_train: int = 64
    validation_first_seed: int = 4000
    n_validation: int = 16
    test_excited_first_seed: int = 2000
    n_test_excited: int = 16
    test_constant_first_seed: int = 3000
    n_test_constant: int = 8
    constant_inner_fraction: float = 0.6

    def __post_init__(self) -> None:
        ranges = [set(self.seeds(role)) for role in ROLES]
        if sum(len(r) for r in ranges) != len(set().union(*ranges)):
            raise ValueError("the pools must not share a seed")

    def seeds(self, role: str) -> tuple[int, ...]:
        first, count = {
            TRAIN: (self.train_first_seed, self.n_train),
            VALIDATION: (self.validation_first_seed, self.n_validation),
            TEST_EXCITED: (self.test_excited_first_seed, self.n_test_excited),
            TEST_CONSTANT: (self.test_constant_first_seed, self.n_test_constant),
        }[role]
        return tuple(range(first, first + count))

    def runs(self, roles: Sequence[str] = ROLES) -> tuple[RunPlan, ...]:
        """All runs of the given roles, in the order of the roles and of their seeds."""
        out = []
        for role in roles:
            for seed in self.seeds(role):
                plan = (
                    constant_plan(seed, self.duration_s, self.edge_s, self.constant_inner_fraction)
                    if role == TEST_CONSTANT
                    else default_plan(seed, self.duration_s, self.edge_s)
                )
                out.append(RunPlan(f"{role}_{seed}", role, seed, plan))
        return tuple(out)

    @property
    def fingerprint(self) -> str:
        """Digest of the pool definition and of every plan's time points."""
        payload = {
            "pool": dataclasses.asdict(self),
            "plans": {
                run.run_id: {c.name: run.plan.points(c.name) for c in run.plan.channels}
                for run in self.runs()
            },
        }
        text = json.dumps(payload, sort_keys=True)
        return hashlib.blake2b(text.encode(), digest_size=8).hexdigest()


def _on(series: Series, reference: NDArray[np.float64]) -> NDArray[np.float64]:
    if series.time.shape == reference.shape and np.array_equal(series.time, reference):
        return series.values
    return resample(series.time, series.values, reference)


def dryer_signals(
    data: Mapping[str, Series], time_points: NDArray[np.float64]
) -> dict[str, NDArray[np.float64]]:
    """Inputs as applied by Dyssol and outputs of the dryer at the given time points.

    The definition of the probe (``scripts/run_dyssol_dynamic_probe.py``; a test compares the two).
    """
    air, sand, water, vapour = (DRYER_COMPOUNDS.index(c) for c in DRYER_COMPOUNDS)
    overall = {
        s: _on(data[f"STREAM_OVERALLS:{s}"], time_points)
        for s in ("Wet", "Gas", "Product", "Exhaust")
    }
    phases = {
        s: _on(data[f"STREAM_PHASES:{s}"], time_points) for s in ("Wet", "Product", "Exhaust")
    }
    compounds = {s: _on(data[f"STREAM_COMPOUNDS:{s}"], time_points) for s in ("Gas", "Exhaust")}
    return {
        GAS_TEMPERATURE: overall["Gas"][:, 1],
        GAS_FLOW: overall["Gas"][:, 0],
        LIQUID_FEED: overall["Wet"][:, 0] * phases["Wet"][:, 1],
        "solids_feed_kg_per_s": overall["Wet"][:, 0] * phases["Wet"][:, 0],
        "gas_vapour_in_kg_per_s": overall["Gas"][:, 0] * compounds["Gas"][:, vapour],
        "product_kg_per_s": overall["Product"][:, 0],
        "product_solids_kg_per_s": overall["Product"][:, 0] * phases["Product"][:, 0],
        "product_liquid_kg_per_s": overall["Product"][:, 0] * phases["Product"][:, 1],
        "product_moisture_kg_per_kg": phases["Product"][:, 1] / phases["Product"][:, 0],
        "product_temperature_kelvin": overall["Product"][:, 1],
        "exhaust_kg_per_s": overall["Exhaust"][:, 0],
        "exhaust_temperature_kelvin": overall["Exhaust"][:, 1],
        "exhaust_solids_kg_per_s": overall["Exhaust"][:, 0] * compounds["Exhaust"][:, sand],
        "exhaust_water_kg_per_s": overall["Exhaust"][:, 0]
        * (compounds["Exhaust"][:, water] + compounds["Exhaust"][:, vapour]),
        "exhaust_humidity_kg_per_kg": compounds["Exhaust"][:, vapour]
        / compounds["Exhaust"][:, air],
    }


def grid_loss(values: NDArray[np.float64], factor: int) -> tuple[float, float]:
    """What a grid ``factor`` times coarser loses of a series on a fine uniform grid.

    Every ``factor``-th sample is kept, the kept samples are interpolated linearly back onto the
    fine grid, and the difference to the fine series is returned as (largest absolute value, root
    mean square). The series must end on a kept sample.
    """
    if factor < 1 or (values.size - 1) % factor:
        raise ValueError("the series must span a whole number of coarse steps")
    fine = np.arange(values.size, dtype=np.float64)
    coarse = fine[::factor]
    difference = np.interp(fine, coarse, values[::factor]) - values
    return float(np.max(np.abs(difference))), float(np.sqrt(np.mean(difference**2)))


def study_spec(
    pool: PoolPlan,
    *,
    start_up_s: float,
    sample_time_s: float = 25.0,
    history_length: int = 32,
    horizon: int = 36,
    stride: int = 8,
) -> DataSpec:
    """``DataSpec.new_study`` with the window of Befund 94 and the pools of this study."""
    return DataSpec.new_study(
        sample_time_s=sample_time_s,
        run_duration_s=pool.duration_s - start_up_s,
        n_train_max=pool.n_train,
        n_val=pool.n_validation,
        n_test=pool.n_test_excited,
        history_length=history_length,
        horizon=horizon,
        stride=stride,
        target_names=TARGET_NAMES,
        constant_run_fraction=0.0,
    )


def build_trajectory(
    runs: Sequence[RunPlan],
    grids: Mapping[str, Mapping[str, NDArray[np.float64]]],
    *,
    sample_time_s: float,
    start_up_s: float,
    grid_step_s: float = 1.0,
    guard_tolerance: float = 1e-9,
) -> Trajectory:
    """Runs on the model grid, start-up discarded, as one :class:`Trajectory`.

    ``grids[run_id]`` holds the signals of :func:`dryer_signals` on the fine uniform grid (step
    ``grid_step_s``, starting at 0). The model grid takes every ``sample_time_s / grid_step_s``-th
    sample from ``start_up_s`` on; since the fine grid is itself a linear interpolation of Dyssol's
    time points and contains the model grid, this equals interpolating Dyssol's time points onto
    the model grid.

    ``guard_tolerance`` is relative to the width of the channel's range.
    """
    factor = round(sample_time_s / grid_step_s)
    first = round(start_up_s / grid_step_s)
    if abs(factor * grid_step_s - sample_time_s) > 1e-9 or factor < 1:
        raise ValueError("the sample time must be a multiple of the fine grid step")
    if abs(first * grid_step_s - start_up_s) > 1e-9 or first % factor:
        raise ValueError("the start-up must be a multiple of the sample time")
    if not runs:
        raise ValueError("no runs")
    channels = default_plan(0, 1000.0).channels
    if tuple(c.name for c in channels) != ACTION_NAMES:
        raise ValueError("the channels of the excitation plan are not the action names")
    width = np.array([c.high - c.low for c in channels])
    time_s: NDArray[np.float64] | None = None
    actions, planned, outputs, guard = [], [], [], []
    for run in runs:
        grid = grids[run.run_id]
        index = np.arange(first, grid["time_s"].size, factor)
        times = np.asarray(grid["time_s"], dtype=np.float64)[index]
        if abs(float(grid["time_s"][1] - grid["time_s"][0]) - grid_step_s) > 1e-9:
            raise ValueError(f"{run.run_id}: the fine grid has another step than {grid_step_s}")
        if time_s is None:
            time_s = times
        elif times.shape != time_s.shape or not np.allclose(times, time_s):
            raise ValueError(f"{run.run_id}: time grid differs from the first run")
        applied = np.column_stack([np.asarray(grid[name])[index] for name in ACTION_NAMES])
        levels = np.column_stack([run.plan.on_grid(name, times) for name in ACTION_NAMES])
        guard.append(int(np.any(np.abs(applied - levels) > guard_tolerance * width, axis=1).sum()))
        actions.append(applied)
        planned.append(levels)
        outputs.append(np.column_stack([np.asarray(grid[name])[index] for name in TARGET_NAMES]))
    assert time_s is not None
    out = np.stack(outputs)
    if not np.all(np.isfinite(out)):
        raise ValueError("non-finite target value")
    empty = np.zeros((len(runs), time_s.size, 0), dtype=np.float64)
    return Trajectory(
        run_id=tuple(run.run_id for run in runs),
        time_s=time_s,
        actions=np.stack(actions),
        disturbances=empty,
        states=empty.copy(),
        outputs=out,
        measurements=out.copy(),
        metadata={
            "output_names": TARGET_NAMES,
            "action_names": ACTION_NAMES,
            "disturbance_names": (),
            "source": "dyssol_dynamic",
            "start_up_s": start_up_s,
        },
        requested_actions=np.stack(planned),
        projection_active=True,
        n_projected_steps=np.asarray(guard, dtype=np.int64),
    )


@dataclass(frozen=True)
class DyssolData:
    """Data set of the study: what the window data sets and the records need.

    The counterpart of ``GeneratedData`` for a fixed pool: one trajectory with every run, the run
    ids by role, the spec and the fingerprint of the source.
    """

    trajectory: Trajectory
    spec: DataSpec
    roles: Mapping[str, tuple[str, ...]]
    source_fingerprint: str

    def __post_init__(self) -> None:
        if not self.spec.is_new_study_preset:
            raise ValueError("the spec of a new study is built with DataSpec.new_study")
        known = set(self.trajectory.run_id)
        for role in ROLES:
            missing = set(self.roles[role]) - known
            if missing:
                raise ValueError(f"{role}: runs missing in the trajectory: {sorted(missing)}")

    def train_order(self, seed: int) -> tuple[str, ...]:
        """The training pool permuted with the data seed of ``seed`` (nested over N)."""
        rng = np.random.default_rng(SeedBundle.from_master(seed).data_seed)
        ids = self.roles[TRAIN]
        return tuple(ids[i] for i in rng.permutation(len(ids)))

    def split(self, seed: int, test_role: str = TEST_EXCITED) -> RunSplit:
        """Run-level split of one seed: permuted training pool, validation pool, one test set."""
        if test_role not in (TEST_EXCITED, TEST_CONSTANT):
            raise ValueError(f"{test_role!r} is not a test set")
        return RunSplit(
            train=self.train_order(seed),
            val=self.roles[VALIDATION],
            test=self.roles[test_role],
            splitter_digest=f"{SPLIT_LABEL}:{seed}",
        )

    @property
    def guard(self) -> dict[str, dict[str, int]]:
        """Per role: grid steps at which an applied input differs from its planned level."""
        steps = self.trajectory.n_projected_steps
        assert steps is not None
        by_run = dict(zip(self.trajectory.run_id, steps.tolist(), strict=True))
        return {
            role: {
                "total_steps": len(self.roles[role]) * self.trajectory.n_steps,
                "steps_off_plan": int(sum(by_run[r] for r in self.roles[role])),
                "runs_off_plan": int(sum(by_run[r] > 0 for r in self.roles[role])),
            }
            for role in ROLES
        }

    def fingerprints(self, seed: int) -> dict[str, Any]:
        return {
            "source/fingerprint": self.source_fingerprint,
            "split/digest": self.split(seed).digest,
            "preset/new_study_version": str(self.spec.new_study_version),
            "window/future_actions": self.spec.future_actions,
        }


def setup_fingerprint(setup: DryerSetup) -> str:
    """Digest of the dryer's dimensions, constants and initial state."""
    text = json.dumps(dataclasses.asdict(setup), sort_keys=True)
    return hashlib.blake2b(text.encode(), digest_size=8).hexdigest()
