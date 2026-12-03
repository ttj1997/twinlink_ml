"""Runs of the transfer study behind the data interface of the sequence models.

Design: ``docs/NN_dyssol_sprgran_transfer.md``, sections 5 to 7. The runs of a cell (one plant,
one sampling interval, one sampling error) as one seed of the study sees them become two
:class:`~twinlink_ml.simulation.base.Trajectory` objects, one per task:

* **sizes**: d10, d50 and d90 of the bed. ``outputs`` holds the true sizes on the model grid,
  ``measurements`` the last sample held; the age of that sample is a known channel
  (``disturbances``). A window starts at a sample (its history ends there) and reaches 2 h
  (288 steps) ahead; the loss is taken at the steps of the horizon that carry a sample
  (:func:`size_loss_steps`).
* **inline**: exhaust temperature, exhaust humidity and the solids mass flow of the product.
  ``measurements`` carries the sensor model, ``outputs`` the true values; windows of Befund 94
  (history 32, horizon 36).

Runs of the simulation pass through the same path with an exact view (no sensor model, no
sampling error), so that a network is trained per sampling interval for the task it is tested on.

``DataSpec.new_study`` in spirit, as in ``datasource.py`` (docs/55, section 2.1)
--------------------------------------------------------------------------------
Carried over: planned future inputs (``requested_actions`` is the plan as written into the
script, ramps included; the history holds the inputs as Dyssol applied them), the counted guard
(grid steps at which an applied input differs from the plan), run-level splits, nested subsets,
the preset version. Not carried over: :data:`PRESET_EXCEPTIONS`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np
from numpy.typing import NDArray

from twinlink_ml.data.splits import RunSplit
from twinlink_ml.data.windows import WindowConfig
from twinlink_ml.dyssol_dynamic.excitation import ExcitationPlan
from twinlink_ml.dyssol_dynamic.flowsheets import GAS_FLOW, GAS_TEMPERATURE
from twinlink_ml.dyssol_dynamic.spray_granulator import SPRAY_BOUNDS, SPRAY_RATE
from twinlink_ml.dyssol_dynamic.transfer_plant import (
    INLINE_FIRST_ORIGIN,
    INLINE_HORIZON_STEPS,
    INLINE_TARGETS,
    SAMPLE_INTERVALS_S,
    SIZE_HORIZON_S,
    SIZE_TARGETS,
    PlantView,
    SizeSamples,
    exact_view,
    held_samples,
    plant_view,
)
from twinlink_ml.evaluation.experiments import DataSpec
from twinlink_ml.simulation.base import Trajectory
from twinlink_ml.utils.seeding import SeedBundle

__all__ = [
    "ACTION_NAMES",
    "AGE",
    "HISTORY_STEPS",
    "MODEL_STEP_S",
    "PRESET_EXCEPTIONS",
    "ROLES",
    "SIZE_HORIZON_STEPS",
    "CellData",
    "RunData",
    "calibration_order",
    "cell_data",
    "inline_trajectory",
    "interval_steps",
    "run_data",
    "size_loss_steps",
    "size_trajectory",
]

MODEL_STEP_S: Final = 25.0
HISTORY_STEPS: Final = 32
"""History of a window (Befund 94)."""
SIZE_HORIZON_STEPS: Final = round(SIZE_HORIZON_S / MODEL_STEP_S)
INLINE_TRAIN_STRIDE: Final = 8
"""Distance of the training windows of the inline targets (Befund 94); the test uses 1."""
ACTION_NAMES: Final[tuple[str, ...]] = (GAS_TEMPERATURE, GAS_FLOW, SPRAY_RATE)
AGE: Final = "sample_age_s"
"""Known channel of the size task: seconds since the last sample."""
GUARD_TOLERANCE: Final = 1e-9
"""Relative to the width of a channel's range."""

S_TRAIN: Final = "s_training"
S_VALIDATION: Final = "s_validation"
CALIBRATION: Final = "calibration"
TEST: Final = "test"
ROLES: Final[tuple[str, ...]] = (S_TRAIN, S_VALIDATION, CALIBRATION, TEST)

PRESET_EXCEPTIONS: Final[dict[str, str]] = {
    "solid_fraction_process": (
        "the drift of the suspension solid fraction is deviation (b2) of the plant, written "
        "into the script per run; the simulation has none"
    ),
    "gas_velocity_cap": "bounds of Befund 137; the flowsheet has no limiter and no projection",
    "measurement_noise": (
        "sensor model and sampling error of the plant path (transfer_plant), drawn per seed "
        "of the study and run; the simulation runs carry none"
    ),
    "master_seed": (
        "fixed pools; a seed permutes the calibration pool, initialises the networks and "
        "draws the noise of the plant path"
    ),
}
"""Options of ``DataSpec.new_study`` without a counterpart in this study."""


def interval_steps(interval_s: float) -> int:
    """Model-grid steps between two samples."""
    if interval_s not in SAMPLE_INTERVALS_S:
        raise ValueError(f"interval_s must be one of {SAMPLE_INTERVALS_S}")
    return round(interval_s / MODEL_STEP_S)


def size_loss_steps(interval_s: float) -> tuple[int, ...]:
    """Steps of the 2 h horizon (1-based) that carry a sample: 8, 4 or 2 of them."""
    stride = interval_steps(interval_s)
    return tuple(range(stride, SIZE_HORIZON_STEPS + 1, stride))


def calibration_order(seed: int, size: int) -> tuple[int, ...]:
    """Positions of the calibration pool as a seed permutes them (nested over n).

    The same for both plants, because the pools of the two plants are paired run by run.
    """
    rng = np.random.default_rng(SeedBundle.from_master(seed).data_seed)
    return tuple(int(i) for i in rng.permutation(size))


@dataclass(frozen=True)
class RunData:
    """One finished run on the model grid, as a seed of the study sees it."""

    run_id: str
    time_s: NDArray[np.float64]
    applied: NDArray[np.float64]
    """Inputs as Dyssol applied them, columns as :data:`ACTION_NAMES`."""
    planned: NDArray[np.float64]
    """Inputs as the plan gives them to the script (ramps included)."""
    view: PlantView

    def samples(self, interval_s: float, error: float) -> SizeSamples:
        return self.view.samples(interval_s, error)


def run_data(
    run_id: str,
    grid_1s: Mapping[str, NDArray[np.float64]],
    plan: ExcitationPlan,
    *,
    seed: int | None,
    run_seed: int = 0,
    every: int = 25,
) -> RunData:
    """A run from its 1 s grid and its plan.

    ``seed``: the seed of the study for a plant run (sensor noise and sampling draws of
    ``(seed, run_seed)``), ``None`` for a run of the simulation (exact view).
    """
    time_1s = np.asarray(grid_1s["time_s"], dtype=np.float64)
    if abs(float(time_1s[1] - time_1s[0]) * every - MODEL_STEP_S) > 1e-9:
        raise ValueError(f"{run_id}: the fine grid does not give a model grid of {MODEL_STEP_S} s")
    view = (
        exact_view(grid_1s, every) if seed is None else plant_view(grid_1s, seed, run_seed, every)
    )
    time = view.time_s
    return RunData(
        run_id=run_id,
        time_s=time,
        applied=np.column_stack(
            [np.asarray(grid_1s[name], dtype=np.float64)[::every] for name in ACTION_NAMES]
        ),
        planned=np.column_stack([plan.applied(name, time) for name in ACTION_NAMES]),
        view=view,
    )


def _guard(run: RunData, first: int) -> int:
    width = np.array([SPRAY_BOUNDS[name][1] - SPRAY_BOUNDS[name][0] for name in ACTION_NAMES])
    off = np.abs(run.applied[first:] - run.planned[first:]) > GUARD_TOLERANCE * width
    return int(np.any(off, axis=1).sum())


def _trajectory(
    runs: Sequence[RunData],
    first: int,
    *,
    outputs: Sequence[NDArray[np.float64]],
    measurements: Sequence[NDArray[np.float64]],
    disturbances: Sequence[NDArray[np.float64]] | None,
    output_names: tuple[str, ...],
    disturbance_names: tuple[str, ...],
    source: str,
) -> Trajectory:
    if not runs:
        raise ValueError("no runs")
    if len({run.run_id for run in runs}) != len(runs):
        raise ValueError("run ids must be unique")
    time = runs[0].time_s[first:]
    for run in runs:
        if run.time_s[first:].shape != time.shape or not np.allclose(run.time_s[first:], time):
            raise ValueError(f"{run.run_id}: time grid differs from the first run")
    out = np.stack([values[first:] for values in outputs])
    measured = np.stack([values[first:] for values in measurements])
    if not (np.all(np.isfinite(out)) and np.all(np.isfinite(measured))):
        raise ValueError("non-finite target value")
    known = (
        np.zeros((len(runs), time.size, 0), dtype=np.float64)
        if disturbances is None
        else np.stack([values[first:] for values in disturbances])
    )
    return Trajectory(
        run_id=tuple(run.run_id for run in runs),
        time_s=time,
        actions=np.stack([run.applied[first:] for run in runs]),
        disturbances=known,
        states=np.zeros((len(runs), time.size, 0), dtype=np.float64),
        outputs=out,
        measurements=measured,
        metadata={
            "output_names": output_names,
            "action_names": ACTION_NAMES,
            "disturbance_names": disturbance_names,
            "source": source,
            "first_grid_index": first,
        },
        requested_actions=np.stack([run.planned[first:] for run in runs]),
        projection_active=True,
        n_projected_steps=np.asarray([_guard(run, first) for run in runs], dtype=np.int64),
    )


def size_trajectory(runs: Sequence[RunData], interval_s: float, error: float) -> Trajectory:
    """The size task of the runs at one sampling interval and one sampling error.

    The trajectory starts ``interval - (history - 1)`` steps into the run, so that with a stride
    of one interval the history of every window ends at a sample, the first at the first sample
    after the start of the run (the anchors of :meth:`SizeSamples.anchors`).
    """
    first = interval_steps(interval_s) - (HISTORY_STEPS - 1)
    held, age = [], []
    for run in runs:
        value, seconds = held_samples(run.samples(interval_s, error), run.time_s)
        held.append(value)
        age.append(seconds[:, None])
    return _trajectory(
        runs,
        first,
        outputs=[run.view.sizes for run in runs],
        measurements=held,
        disturbances=age,
        output_names=SIZE_TARGETS,
        disturbance_names=(AGE,),
        source=f"dyssol_sprgran_transfer/sizes/{round(interval_s)}s/{error:g}",
    )


def inline_trajectory(runs: Sequence[RunData]) -> Trajectory:
    """The inline task of the runs: measured and true values of the three inline targets.

    The trajectory starts so that the first origin of a rollout is the first evaluated step of
    the run (:data:`~twinlink_ml.dyssol_dynamic.transfer_plant.INLINE_FIRST_ORIGIN`).
    """
    first = INLINE_FIRST_ORIGIN - (HISTORY_STEPS - 1)
    return _trajectory(
        runs,
        first,
        outputs=[
            np.column_stack([run.view.inline[n].true for n in INLINE_TARGETS]) for run in runs
        ],
        measurements=[
            np.column_stack([run.view.inline[n].measured for n in INLINE_TARGETS]) for run in runs
        ],
        disturbances=None,
        output_names=INLINE_TARGETS,
        disturbance_names=(),
        source="dyssol_sprgran_transfer/inline",
    )


@dataclass(frozen=True)
class CellData:
    """The runs of one cell under one seed of the study, for both tasks.

    ``roles``: run ids of the simulation pools, of the calibration pool **in the order of the
    seed** (the first n are the plant runs of a point of the learning curve) and of the test pool
    of the plant.
    """

    interval_s: float
    error: float
    seed: int
    runs: Mapping[str, RunData]
    roles: Mapping[str, tuple[str, ...]]
    sizes: Trajectory
    inline: Trajectory
    size_spec: DataSpec
    inline_spec: DataSpec

    def split(self, train: Sequence[str], validation: Sequence[str] = ()) -> RunSplit:
        """Run-level split with the test pool of the plant as the test set."""
        return RunSplit(
            train=tuple(train),
            val=tuple(validation),
            test=self.roles[TEST],
            splitter_digest=f"dyssol_sprgran_transfer:{self.seed}",
        )

    def plant_runs(self, n: int) -> tuple[str, ...]:
        """The first ``n`` runs of the calibration pool in the order of the seed."""
        pool = self.roles[CALIBRATION]
        if not 1 <= n <= len(pool):
            raise ValueError(f"n must lie between 1 and {len(pool)}")
        return pool[:n]

    @property
    def inline_test_window(self) -> WindowConfig:
        """Windows of the inline test: every origin of the evaluated part of a run."""
        window = self.inline_spec.window
        return WindowConfig(
            history_length=window.history_length,
            horizon=window.horizon,
            target_names=window.target_names,
            stride=1,
            future_actions=window.future_actions,
        )

    @property
    def guard(self) -> dict[str, dict[str, int]]:
        """Per role: grid steps of the inline task at which an applied input is off the plan."""
        steps = self.inline.n_projected_steps
        assert steps is not None
        by_run = dict(zip(self.inline.run_id, steps.tolist(), strict=True))
        return {
            role: {
                "total_steps": len(ids) * self.inline.n_steps,
                "steps_off_plan": int(sum(by_run[r] for r in ids)),
                "runs_off_plan": int(sum(by_run[r] > 0 for r in ids)),
            }
            for role, ids in self.roles.items()
        }


def cell_data(
    pools: Mapping[str, Sequence[RunData]], interval_s: float, error: float, *, seed: int
) -> CellData:
    """The data of a cell from its four pools (:data:`ROLES`).

    The plant runs must have been built with the same ``seed`` (:func:`run_data`); the
    calibration pool is given in the order of its seeds and permuted here.
    """
    missing = set(ROLES) - set(pools)
    if missing:
        raise ValueError(f"pools missing: {sorted(missing)}")
    calibration = list(pools[CALIBRATION])
    order = calibration_order(seed, len(calibration))
    ordered = {
        S_TRAIN: list(pools[S_TRAIN]),
        S_VALIDATION: list(pools[S_VALIDATION]),
        CALIBRATION: [calibration[i] for i in order],
        TEST: list(pools[TEST]),
    }
    runs = [run for role in ROLES for run in ordered[role]]
    steps = interval_steps(interval_s)
    duration = float(runs[0].time_s[-1])
    common = {
        "sample_time_s": MODEL_STEP_S,
        "run_duration_s": duration,
        "n_train_max": len(ordered[S_TRAIN]),
        "n_val": len(ordered[S_VALIDATION]),
        "n_test": len(ordered[TEST]),
        "history_length": HISTORY_STEPS,
        "constant_run_fraction": 0.0,
    }
    return CellData(
        interval_s=interval_s,
        error=error,
        seed=seed,
        runs={run.run_id: run for run in runs},
        roles={role: tuple(run.run_id for run in ordered[role]) for role in ROLES},
        sizes=size_trajectory(runs, interval_s, error),
        inline=inline_trajectory(runs),
        size_spec=DataSpec.new_study(
            **common, horizon=SIZE_HORIZON_STEPS, stride=steps, target_names=SIZE_TARGETS
        ),
        inline_spec=DataSpec.new_study(
            **common,
            horizon=INLINE_HORIZON_STEPS,
            stride=INLINE_TRAIN_STRIDE,
            target_names=INLINE_TARGETS,
        ),
    )
