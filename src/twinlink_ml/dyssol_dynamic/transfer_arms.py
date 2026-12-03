"""Arms A to D of the transfer study: the fits and errors of one cell under one seed.

Design: ``docs/NN_dyssol_sprgran_transfer.md``, sections 6 to 8.

``A``  persistence (in the yardsticks of the record) and ARX: for the sizes the change over 2 h
       regressed on the suspension mass planned over them, for the inline targets ARX(4, 2) of
       Befund 94; fitted on the n plant runs.
``A2`` the ARX of the sizes with the measured inline signals the networks see as further
       regressors (their means over the history before the anchor); sizes only, counts in the
       gate (decision of 2026-12-03).
``B``  composite GRU and LSTM trained on the simulation, early stopping on its validation pool;
       no plant run (n = 0).
``C``  the same networks trained on the n plant runs only, fixed number of epochs.
``D``  ``B`` trained further on the n plant runs, fixed number of epochs and learning rate; the
       scalers stay those of the simulation.
``R``  ``D`` repeated with every target multiplied by ``1 + 1e-12 u`` (pretraining included):
       the reproduction noise of its medians.

Per task (sizes, inline targets) every network arm is one
:class:`~twinlink_ml.dyssol_dynamic.transfer_models.TransferComposite`. Its networks see the three
inputs and the age of the sample over the whole window and every measured signal in the history
only (``CellData.size_window``, ``CellData.inline_window``). Errors are those of section 8, per
run of the test pool of the plant, in physical units.
"""

from __future__ import annotations

import dataclasses
import time
import zlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from twinlink_ml.data.splits import SplitName
from twinlink_ml.data.windows import Standardizer, TrajectoryWindowDataset, WindowConfig
from twinlink_ml.dyssol_dynamic.spray_granulator import SPRAY_RATE
from twinlink_ml.dyssol_dynamic.transfer_data import (
    ACTION_NAMES,
    CALIBRATION,
    S_TRAIN,
    S_VALIDATION,
    TEST,
    CellData,
    size_loss_steps,
)
from twinlink_ml.dyssol_dynamic.transfer_models import TransferComposite
from twinlink_ml.dyssol_dynamic.transfer_plant import (
    INLINE_TARGETS,
    SIZE_TARGETS,
    SizeArx,
    SizeArx2,
    SizeSamples,
    arx2_regressors,
    arx_training_set,
    inline_error,
    planned_spray_mass,
    rms,
    run_yardsticks,
)
from twinlink_ml.models.base import SequenceModel
from twinlink_ml.models.baselines import LinearARXModel
from twinlink_ml.models.torch_sequence import TorchSequenceConfig
from twinlink_ml.models.transfer import FreezeSpec
from twinlink_ml.simulation.base import Trajectory
from twinlink_ml.utils.seeding import SeedBundle

__all__ = [
    "ARMS",
    "INLINE",
    "NETWORKS",
    "N_GRID",
    "SIZES",
    "TASKS",
    "TrainingSettings",
    "TuningSettings",
    "evaluate_cell",
    "inline_errors",
    "perturbed",
    "pretrain",
    "size_errors",
]

NETWORKS: Final[tuple[str, ...]] = ("gru", "lstm")
N_GRID: Final[tuple[int, ...]] = (1, 2, 4, 8)
SIZES: Final = "sizes"
INLINE: Final = "inline"
TASKS: Final[tuple[str, ...]] = (SIZES, INLINE)
ARMS: Final[tuple[str, ...]] = ("A", "A2", "B", "C", "D", "R")
PERTURBATION: Final = 1e-12
ADAPT: Final[dict[str, FreezeSpec]] = {"all": FreezeSpec(), "head": FreezeSpec(core=True)}
"""What arm D adapts: every parameter, or the output heads with the recurrent cores frozen."""
PREDICT_BATCH: Final = 2048


@dataclass(frozen=True)
class TrainingSettings:
    """Training on the simulation (arm B): the defaults of Befund 94."""

    max_epochs: int = 200
    patience: int = 20
    device: str | None = None


@dataclass(frozen=True)
class TuningSettings:
    """What the tuning stage on the pilot plant fixes for one task and one network."""

    epochs_c: int
    epochs_d: int
    learning_rate_d: float
    adapt_d: str = "all"

    def __post_init__(self) -> None:
        if self.epochs_c < 1 or self.epochs_d < 1 or self.learning_rate_d <= 0.0:
            raise ValueError("epochs must be at least 1 and the learning rate positive")
        if self.adapt_d not in ADAPT:
            raise ValueError(f"adapt_d must be one of {sorted(ADAPT)}")


def network_config(
    core: str, settings: TrainingSettings, *, epochs: int | None = None
) -> TorchSequenceConfig:
    """Configuration of Befund 94; with ``epochs`` a fixed budget without early stopping."""
    return TorchSequenceConfig(
        core=core,  # type: ignore[arg-type]
        max_epochs=settings.max_epochs if epochs is None else epochs,
        patience=settings.patience if epochs is None else 0,
        device=settings.device,
    )


def _model_seed(data: CellData) -> int:
    return SeedBundle.from_master(data.seed).model_seed


def _task(data: CellData, task: str) -> tuple[Trajectory, WindowConfig, WindowConfig]:
    """Trajectory, training window and test window of a task."""
    if task == SIZES:
        return data.sizes, data.size_window, data.size_window
    if task == INLINE:
        return data.inline, data.inline_window, data.inline_test_window
    raise ValueError(f"task must be one of {TASKS}")


def _targets(task: str) -> tuple[str, ...]:
    if task not in TASKS:
        raise ValueError(f"task must be one of {TASKS}")
    return SIZE_TARGETS if task == SIZES else INLINE_TARGETS


def _loss_steps(data: CellData, task: str) -> tuple[int, ...] | None:
    return size_loss_steps(data.interval_s) if task == SIZES else None


def _sets(
    data: CellData,
    task: str,
    train_runs: Sequence[str],
    validation_runs: Sequence[str] = (),
    *,
    scalers: tuple[Standardizer, Standardizer] | None = None,
) -> tuple[TrajectoryWindowDataset, TrajectoryWindowDataset | None, TrajectoryWindowDataset]:
    """Training, validation and test windows; scalers from the training runs unless given."""
    trajectory, window, test_window = _task(data, task)
    split = data.split(train_runs, validation_runs)
    train = TrajectoryWindowDataset.from_trajectory(
        trajectory, split, SplitName.TRAIN, window, scalers=scalers
    )
    validation = (
        TrajectoryWindowDataset.from_trajectory(
            trajectory, split, SplitName.VAL, window, scalers=train.scalers
        )
        if validation_runs
        else None
    )
    test = TrajectoryWindowDataset.from_trajectory(
        trajectory, split, SplitName.TEST, test_window, scalers=train.scalers
    )
    return train, validation, test


def _predict(model: SequenceModel, test: TrajectoryWindowDataset) -> NDArray[np.float64]:
    """Predictions of every test window in physical units, shape (windows, horizon, targets)."""
    parts = [model.predict(batch) for batch in test.iter_batches(PREDICT_BATCH)]
    return np.asarray(test.target_scaler.inverse(np.concatenate(parts)), dtype=np.float64)


# ------------------------------------------------------------------------------------- errors


def _none(values: NDArray[np.float64]) -> list[float | None]:
    return [float(v) if np.isfinite(v) else None for v in values]


def size_metrics(samples: SizeSamples, at_samples: NDArray[np.float64]) -> dict[str, Any]:
    """Errors of one run, per quantile, from the predictions at the samples of the horizon.

    ``at_samples``: (anchors, samples of the horizon, quantiles); NaN where an arm predicts
    nothing (the ARX of arm A gives the value 2 h ahead only). ``2h_true`` is the number of the
    reading; ``next`` is the next sample, ``sampled`` the error against the noisy samples.
    """
    anchors, horizon = samples.anchors(), samples.horizon_samples
    if at_samples.shape != (anchors.size, horizon, samples.true.shape[1]):
        raise ValueError(f"predictions {at_samples.shape} do not match the anchors of the run")
    return {
        "2h_true": _none(rms(at_samples[:, -1] - samples.true[anchors + horizon])),
        "2h_sampled": _none(rms(at_samples[:, -1] - samples.sampled[anchors + horizon])),
        "next_true": _none(rms(at_samples[:, 0] - samples.true[anchors + 1])),
        "next_sampled": _none(rms(at_samples[:, 0] - samples.sampled[anchors + 1])),
    }


def _by_target(per_run: Sequence[Mapping[str, Sequence[Any]]], names: Sequence[str]) -> dict:
    """``per_run[run][metric][column]`` -> ``target -> metric -> {runs, median}``."""
    out: dict[str, dict[str, Any]] = {}
    for column, name in enumerate(names):
        out[name] = {}
        for metric in per_run[0]:
            values = [run[metric][column] for run in per_run]
            known = [v for v in values if v is not None]
            out[name][metric] = {
                "runs": values,
                "median": float(np.median(known)) if len(known) == len(values) else None,
            }
    return out


def size_errors(data: CellData, prediction: NDArray[np.float64]) -> dict[str, Any]:
    """Errors of the size task on the test pool from the predictions of its windows.

    ``prediction``: (windows, 288, quantiles), the windows run by run (the order of a test set).
    """
    runs = data.roles[TEST]
    per_run = prediction.shape[0] // len(runs)
    steps = np.asarray(size_loss_steps(data.interval_s)) - 1
    metrics = []
    for position, run_id in enumerate(runs):
        samples = data.runs[run_id].samples(data.interval_s, data.error)
        rows = prediction[position * per_run : (position + 1) * per_run]
        metrics.append(size_metrics(samples, rows[:, steps, :]))
    return _by_target(metrics, SIZE_TARGETS)


def inline_errors(data: CellData, prediction: NDArray[np.float64]) -> dict[str, Any]:
    """Errors of the inline task on the test pool: rollout steps 1 to 36 from every origin.

    ``prediction``: (windows, 36, targets). ``true`` is the number that is read, ``measured``
    the error against the sensor.
    """
    runs = data.roles[TEST]
    per_run = prediction.shape[0] // len(runs)
    metrics = []
    for position, run_id in enumerate(runs):
        rows = prediction[position * per_run : (position + 1) * per_run]
        view = data.runs[run_id].view
        metrics.append(
            {
                "true": [
                    inline_error(view.inline[name].true, rows[:, :, column])
                    for column, name in enumerate(INLINE_TARGETS)
                ],
                "measured": [
                    inline_error(view.inline[name].measured, rows[:, :, column])
                    for column, name in enumerate(INLINE_TARGETS)
                ],
            }
        )
    return _by_target(metrics, INLINE_TARGETS)


# -------------------------------------------------------------------------------------- arm A


def arx_sizes(data: CellData, n: int) -> dict[str, Any]:
    """ARX of the sizes: fitted on the n plant runs, errors on the test pool."""
    spray = ACTION_NAMES.index(SPRAY_RATE)
    changes, masses = [], []
    for run_id in data.plant_runs(n):
        run = data.runs[run_id]
        change, mass = arx_training_set(
            run.samples(data.interval_s, data.error), run.time_s, run.planned[:, spray]
        )
        changes.append(change)
        masses.append(mass)
    model = SizeArx.fit(np.concatenate(changes), np.concatenate(masses))
    metrics = []
    for run_id in data.roles[TEST]:
        run = data.runs[run_id]
        samples = run.samples(data.interval_s, data.error)
        anchors = samples.anchors()
        mass = planned_spray_mass(run.time_s, run.planned[:, spray], samples.time_s[anchors])
        at = np.full((anchors.size, samples.horizon_samples, len(SIZE_TARGETS)), np.nan)
        at[:, -1] = model.predict(samples.sampled[anchors], mass)
        metrics.append(size_metrics(samples, at))
    return {
        **_by_target(metrics, SIZE_TARGETS),
        "coefficients": {"intercept": model.intercept.tolist(), "slope": model.slope.tolist()},
    }


def _measured_inline(data: CellData, run_id: str) -> NDArray[np.float64]:
    view = data.runs[run_id].view
    return np.column_stack([view.inline[name].measured for name in INLINE_TARGETS])


def arx2_sizes(data: CellData, n: int) -> dict[str, Any]:
    """Arm A2: the ARX of the sizes with the measured inline signals, fitted on the n plant runs.

    Regressors at an anchor: the spray mass planned over the 2 h ahead and the mean of every
    measured inline signal over the history of a window before the anchor
    (:func:`~twinlink_ml.dyssol_dynamic.transfer_plant.arx2_regressors`).
    """
    spray = ACTION_NAMES.index(SPRAY_RATE)

    def regressors(run_id: str) -> tuple[SizeSamples, NDArray[np.float64]]:
        run = data.runs[run_id]
        samples = run.samples(data.interval_s, data.error)
        return samples, arx2_regressors(
            samples, run.time_s, run.planned[:, spray], _measured_inline(data, run_id)
        )

    changes, rows = [], []
    for run_id in data.plant_runs(n):
        samples, row = regressors(run_id)
        anchors = samples.anchors()
        changes.append(
            samples.sampled[anchors + samples.horizon_samples] - samples.sampled[anchors]
        )
        rows.append(row)
    model = SizeArx2.fit(np.concatenate(changes), np.concatenate(rows))
    metrics = []
    for run_id in data.roles[TEST]:
        samples, row = regressors(run_id)
        anchors = samples.anchors()
        at = np.full((anchors.size, samples.horizon_samples, len(SIZE_TARGETS)), np.nan)
        at[:, -1] = model.predict(samples.sampled[anchors], row)
        metrics.append(size_metrics(samples, at))
    return {
        **_by_target(metrics, SIZE_TARGETS),
        "coefficients": {
            "regressors": ["planned_spray_mass_kg", *(f"mean_{name}" for name in INLINE_TARGETS)],
            "intercept": model.intercept.tolist(),
            "standardised": model.coefficients.tolist(),
            "mean": model.mean.tolist(),
            "scale": model.scale.tolist(),
        },
        "anchors": model.anchors,
        "rank": model.rank,
        "determined": model.determined,
    }


def arx_inline(data: CellData, n: int) -> dict[str, Any]:
    """ARX(4, 2) of Befund 94 on the inline targets of the n plant runs (inputs alone)."""
    split = data.split(data.plant_runs(n))
    train = TrajectoryWindowDataset.from_trajectory(
        data.inline_arx, split, SplitName.TRAIN, data.arx_window
    )
    test = TrajectoryWindowDataset.from_trajectory(
        data.inline_arx, split, SplitName.TEST, data.arx_test_window, scalers=train.scalers
    )
    model = LinearARXModel()
    model.fit(train, seed=_model_seed(data))
    return inline_errors(data, _predict(model, test))


def yardsticks(data: CellData) -> dict[str, dict[str, list[float]]]:
    """Floor and persistence of every target, per run of the test pool (section 9.2)."""
    per_run = [
        run_yardsticks(data.runs[run_id].view, data.interval_s, data.error)
        for run_id in data.roles[TEST]
    ]
    return {
        name: {key: [run[name][key] for run in per_run] for key in per_run[0][name]}
        for name in (*SIZE_TARGETS, *INLINE_TARGETS)
    }


# ----------------------------------------------------------------------------- network arms


def pretrain(data: CellData, core: str, task: str, settings: TrainingSettings) -> TransferComposite:
    """Arm B of one task: trained on the simulation, early stopping on its validation pool.

    Depends on the sampling interval (sizes) and on the seed, not on the plant or on the
    sampling error: one pretraining serves every cell of its interval and seed.
    """
    train, validation, _ = _sets(data, task, data.roles[S_TRAIN], data.roles[S_VALIDATION])
    model = TransferComposite(network_config(core, settings), _loss_steps(data, task))
    model.fit(train, seed=_model_seed(data), validation=validation)
    return model


def _score(data: CellData, task: str, model: SequenceModel, test: TrajectoryWindowDataset) -> dict:
    prediction = _predict(model, test)
    return size_errors(data, prediction) if task == SIZES else inline_errors(data, prediction)


def _epochs(model: TransferComposite) -> dict[str, int]:
    return {target: len(history) for target, history in model.training_history.items()}


def arm_b(data: CellData, task: str, pretrained: TransferComposite) -> dict[str, Any]:
    """The pretrained networks on the test pool of the plant, scalers of the simulation."""
    _, _, test = _sets(data, task, data.roles[S_TRAIN])
    return _score(data, task, pretrained, test)


def arm_c(
    data: CellData, task: str, core: str, n: int, epochs: int, settings: TrainingSettings
) -> dict[str, Any]:
    """Networks trained on the n plant runs only: fixed epochs, scalers of those runs."""
    train, _, test = _sets(data, task, data.plant_runs(n))
    model = TransferComposite(
        network_config(core, settings, epochs=epochs), _loss_steps(data, task)
    )
    start = time.perf_counter()
    model.fit(train, seed=_model_seed(data))
    elapsed = time.perf_counter() - start
    return {
        **_score(data, task, model, test),
        "training": {"elapsed_s": elapsed, "windows": train.n_windows, "epochs": _epochs(model)},
    }


def arm_d(
    data: CellData, task: str, pretrained: TransferComposite, n: int, tuning: TuningSettings
) -> dict[str, Any]:
    """The pretrained networks trained further on the n plant runs."""
    s_train, _, test = _sets(data, task, data.roles[S_TRAIN])
    trajectory, window, _ = _task(data, task)
    plant = TrajectoryWindowDataset.from_trajectory(
        trajectory, data.split(data.plant_runs(n)), SplitName.TRAIN, window, scalers=s_train.scalers
    )
    model = pretrained.copy()
    start = time.perf_counter()
    model.fine_tune(
        plant,
        seed=_model_seed(data),
        learning_rate=tuning.learning_rate_d,
        max_epochs=tuning.epochs_d,
        freeze=ADAPT[tuning.adapt_d],
    )
    elapsed = time.perf_counter() - start
    return {
        **_score(data, task, model, test),
        "training": {"elapsed_s": elapsed, "windows": plant.n_windows, "epochs": _epochs(model)},
    }


def perturbed(data: CellData) -> CellData:
    """The cell with every target multiplied by ``1 + 1e-12 u`` (arm R).

    ``u`` is uniform in [-1, 1], drawn per run from the seed of the study and the run's id, so a
    simulation run carries the same factors in every cell (its pretraining is shared). Only the
    targets of a task are perturbed (the first channels of its trajectory), not the measured
    signals that enter its networks as inputs.
    """

    def scaled(trajectory: Trajectory, task: str) -> Trajectory:
        targets = _targets(task)
        names = tuple(trajectory.metadata["output_names"])
        if names[: len(targets)] != targets:
            raise ValueError(f"the trajectory of {task} does not start with its targets")
        steps = trajectory.outputs.shape[1]
        factors = np.ones_like(trajectory.outputs)
        for row, run_id in enumerate(trajectory.run_id):
            rng = np.random.default_rng([data.seed, 131, zlib.crc32(run_id.encode())])
            factors[row, :, : len(targets)] += PERTURBATION * rng.uniform(
                -1.0, 1.0, (steps, len(targets))
            )
        return dataclasses.replace(
            trajectory,
            outputs=trajectory.outputs * factors,
            measurements=trajectory.measurements * factors,
        )

    return dataclasses.replace(
        data, sizes=scaled(data.sizes, SIZES), inline=scaled(data.inline, INLINE)
    )


def evaluate_cell(
    data: CellData,
    pretrained: Mapping[tuple[str, str], TransferComposite],
    tuning: Mapping[tuple[str, str], TuningSettings],
    settings: TrainingSettings,
    *,
    sizes: Sequence[int] = N_GRID,
    networks: Sequence[str] = NETWORKS,
    arms: Sequence[str] = ARMS,
    tasks: Sequence[str] = TASKS,
    pretrained_r: Mapping[tuple[str, str], TransferComposite] | None = None,
) -> dict[str, Any]:
    """Every arm of one cell under one seed.

    ``pretrained[(task, core)]``: arm B of the cell's interval and seed (:func:`pretrain`);
    ``pretrained_r``: the same trained on :func:`perturbed` data, needed for arm ``R``.
    ``tuning[(task, core)]``: the settings of arms C and D. The result maps ``<task>/<label>/n<n>``
    to the errors per target; labels are ``arx``, ``arx2`` (sizes only), ``B_<core>``,
    ``C_<core>``, ``D_<core>`` and ``R_<core>``.
    """
    unknown = set(arms) - set(ARMS)
    if unknown:
        raise ValueError(f"unknown arms: {sorted(unknown)}")
    if "R" in arms and pretrained_r is None:
        raise ValueError("arm R needs the pretraining on the perturbed data")
    results: dict[str, Any] = {}
    noisy = perturbed(data) if "R" in arms else None
    for task in tasks:
        if "A" in arms:
            for n in sizes:
                results[f"{task}/arx/n{n}"] = (
                    arx_sizes(data, n) if task == SIZES else arx_inline(data, n)
                )
        if "A2" in arms and task == SIZES:
            for n in sizes:
                results[f"{task}/arx2/n{n}"] = arx2_sizes(data, n)
        for core in networks:
            key = (task, core)
            if "B" in arms:
                results[f"{task}/B_{core}/n0"] = arm_b(data, task, pretrained[key])
            for n in sizes:
                if "C" in arms:
                    results[f"{task}/C_{core}/n{n}"] = arm_c(
                        data, task, core, n, tuning[key].epochs_c, settings
                    )
                if "D" in arms:
                    results[f"{task}/D_{core}/n{n}"] = arm_d(
                        data, task, pretrained[key], n, tuning[key]
                    )
                if "R" in arms:
                    assert noisy is not None and pretrained_r is not None
                    results[f"{task}/R_{core}/n{n}"] = arm_d(
                        noisy, task, pretrained_r[key], n, tuning[key]
                    )
    return {
        "interval_s": data.interval_s,
        "error": data.error,
        "seed": data.seed,
        "seeds": SeedBundle.from_master(data.seed).as_parameters(),
        "plant_runs": list(data.roles[CALIBRATION]),
        "test_runs": list(data.roles[TEST]),
        "guard": data.guard,
        "preset/new_study_version": data.size_spec.new_study_version,
        "history_input_names": list(data.size_window.history_input_names),
        "tuning": {f"{task}/{core}": dataclasses.asdict(t) for (task, core), t in tuning.items()},
        "yardsticks": yardsticks(data),
        "results": results,
    }
