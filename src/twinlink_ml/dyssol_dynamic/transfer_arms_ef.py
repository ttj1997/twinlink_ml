"""Arms E and F of the transfer study: the fits and errors of one cell under one seed.

Design: ``docs/NN_dyssol_sprgran_transfer.md``, section 6. Both arms run only if the gate after
arms A to D stays open.

``E``  the simulation with its three constants calibrated on the n plant runs, read from the
       response surface of the star design
       (:mod:`twinlink_ml.dyssol_dynamic.transfer_surface`). Sizes: the anchored prediction (the
       last sample plus the change the surface gives; label ``E``, the one that is read) and the
       surface itself (``E_free``). Inline targets: the surface over the rollout.
``E0`` the uncalibrated simulation: the surface at the constants of S, which lie on the edge of
       the box (approximate; n = 0).
``F``  ``E`` plus a composite GRU or LSTM on the residual (plant minus ``E``), trained on the n
       plant runs for a fixed number of epochs. The networks are those of arm C with the targets
       of their task replaced by the residual: in the history they see the residual of the held
       sample (sizes) or of the measured signal (inline targets) next to the other measured
       signals as they are. Scalers of the n plant runs.

Errors are those of section 8, per run of the test pool of the plant, in physical units, against
the plant (for ``F``: the predicted residual plus ``E``).

**Addendum Phase C** (section 30 of the design document; :data:`SIZES_ONLY`):

``E_g`` arm ``E`` with its three constants calibrated on the size samples alone (d10, d50, d90,
        each divided by the sampling error times the sample); the measured exhaust signals and
        the solids flow of the product are not observed. Everything else as ``E`` (surfaces,
        box, starts, anchored and not anchored, the inline targets of the surface).
``F_g`` arm ``F`` built on ``E_g``: the same networks and epochs on plant minus ``E_g``.
"""

from __future__ import annotations

import dataclasses
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
from numpy.typing import ArrayLike, NDArray

from twinlink_ml.dyssol_dynamic.spray_transfer import PLANTS
from twinlink_ml.dyssol_dynamic.transfer_arms import (
    INLINE,
    N_GRID,
    NETWORKS,
    SIZES,
    TASKS,
    TrainingSettings,
    _by_target,
    _epochs,
    _loss_steps,
    _model_seed,
    _predict,
    _sets,
    _targets,
    inline_errors,
    network_config,
    size_metrics,
)
from twinlink_ml.dyssol_dynamic.transfer_data import (
    CALIBRATION,
    TEST,
    CellData,
    size_loss_steps,
)
from twinlink_ml.dyssol_dynamic.transfer_models import TransferComposite
from twinlink_ml.dyssol_dynamic.transfer_plant import (
    INLINE_HORIZON_STEPS,
    SIZE_TARGETS,
    SizeSamples,
    held_samples,
    inline_origins,
)
from twinlink_ml.dyssol_dynamic.transfer_surface import (
    OBSERVED,
    Calibration,
    PlanSurface,
    calibrate_views,
    inline_predictions,
    size_predictions,
    to_unit,
)
from twinlink_ml.simulation.base import Trajectory
from twinlink_ml.utils.seeding import SeedBundle

__all__ = [
    "ARMS_EF",
    "DESIGN",
    "SIZES_ONLY",
    "Variant",
    "arm_e",
    "arm_f",
    "calibration",
    "evaluate_cell_ef",
    "residual_cell",
    "surface_values",
]

ARMS_EF: Final[tuple[str, ...]] = ("E", "F")
E0_UNIT: Final = to_unit(PLANTS["S"])
"""The constants of S in the coordinates of the box (on its edge)."""


@dataclass(frozen=True)
class Variant:
    """What the calibrated simulation of arms E and F observes, and the labels of the results."""

    e: str
    """Label of the calibrated simulation (``<e>``, ``<e>_free``)."""
    f: str
    """Label of the hybrid arm (``<f>_<core>``)."""
    quantities: tuple[str, ...]
    """The observed quantities of the calibration (names of ``transfer_surface.OBSERVED``)."""
    uncalibrated: bool
    """Whether the uncalibrated simulation (``E0``) is scored next to it."""


DESIGN: Final = Variant("E", "F", OBSERVED, True)
"""Arms E and F of the design: every observation, each divided by its error."""
SIZES_ONLY: Final = Variant("E_g", "F_g", SIZE_TARGETS, False)
"""Arms E_g and F_g of the addendum Phase C: the calibration observes the size samples alone."""


def _sample_steps(samples: SizeSamples, time_s: NDArray[np.float64]) -> NDArray[np.int64]:
    step = float(time_s[1] - time_s[0])
    steps = np.rint(samples.time_s / step).astype(np.int64)
    if not np.allclose(time_s[steps], samples.time_s):
        raise ValueError("a sample does not lie on the model grid")
    return steps


def calibration(
    data: CellData,
    surfaces: Mapping[str, PlanSurface],
    n: int,
    product_scale: float,
    quantities: Sequence[str] = OBSERVED,
) -> Calibration:
    """Arm E calibrated on the first n plant runs of the cell (order of the seed).

    ``quantities``: the observed quantities that enter (all of them for arm E).
    """
    runs = data.plant_runs(n)
    return calibrate_views(
        [data.runs[run_id].view for run_id in runs],
        [surfaces[run_id] for run_id in runs],
        data.interval_s,
        data.error,
        product_scale,
        quantities,
    )


def _e_sizes(
    data: CellData, surfaces: Mapping[str, PlanSurface], x: ArrayLike, *, anchored: bool
) -> dict[str, Any]:
    metrics = []
    for run_id in data.roles[TEST]:
        samples = data.runs[run_id].samples(data.interval_s, data.error)
        metrics.append(
            size_metrics(samples, size_predictions(surfaces[run_id], x, samples, anchored=anchored))
        )
    return _by_target(metrics, SIZE_TARGETS)


def _e_inline(data: CellData, surfaces: Mapping[str, PlanSurface], x: ArrayLike) -> dict[str, Any]:
    return inline_errors(
        data,
        np.concatenate([inline_predictions(surfaces[run_id], x) for run_id in data.roles[TEST]]),
    )


def e_errors(
    data: CellData, surfaces: Mapping[str, PlanSurface], x: ArrayLike, label: str
) -> dict[str, dict[str, Any]]:
    """Errors of the surface at ``x`` on the test pool: ``<task>/<label>`` -> errors per target."""
    return {
        f"{SIZES}/{label}": _e_sizes(data, surfaces, x, anchored=True),
        f"{SIZES}/{label}_free": _e_sizes(data, surfaces, x, anchored=False),
        f"{INLINE}/{label}": _e_inline(data, surfaces, x),
    }


def arm_e(
    data: CellData,
    surfaces: Mapping[str, PlanSurface],
    n: int,
    product_scale: float,
    variant: Variant = DESIGN,
) -> tuple[Calibration, dict[str, dict[str, Any]]]:
    """Arm E (or E_g) at n plant runs: the calibration and the errors on the test pool."""
    fit = calibration(data, surfaces, n, product_scale, variant.quantities)
    return fit, e_errors(data, surfaces, fit.unit, variant.e)


# ------------------------------------------------------------------------------------------ arm F


def surface_values(
    surfaces: Mapping[str, PlanSurface], runs: Sequence[str], x: ArrayLike
) -> tuple[dict[str, NDArray[np.float64]], dict[str, NDArray[np.float64]]]:
    """Arm E on the model grid of the given runs: run -> sizes, run -> inline targets."""
    return (
        {run_id: surfaces[run_id].sizes.at(x) for run_id in runs},
        {run_id: surfaces[run_id].inline.at(x) for run_id in runs},
    )


def residual_cell(
    data: CellData,
    e_sizes: Mapping[str, NDArray[np.float64]],
    e_inline: Mapping[str, NDArray[np.float64]],
) -> CellData:
    """The cell with the targets of each task replaced by plant minus E (arm F).

    ``e_sizes[run]``, ``e_inline[run]``: arm E on the whole model grid of a run, shape (grid
    steps, 3). Changed are the target channels of a task in the runs E is given for: the true
    values, and what a network sees of them in the history (sizes: the held sample minus E at the
    time of that sample; inline targets: the measured value minus E). The other channels stay.
    """

    def replaced(trajectory: Trajectory, task: str) -> Trajectory:
        targets = _targets(task)
        names = tuple(trajectory.metadata["output_names"])
        if names[: len(targets)] != targets:
            raise ValueError(f"the trajectory of {task} does not start with its targets")
        first = int(trajectory.metadata["first_grid_index"])
        outputs, measurements = trajectory.outputs.copy(), trajectory.measurements.copy()
        width = len(targets)
        for row, run_id in enumerate(trajectory.run_id):
            if run_id not in e_sizes:
                continue
            run = data.runs[run_id]
            if task == SIZES:
                surface = np.asarray(e_sizes[run_id], dtype=np.float64)
                samples = run.samples(data.interval_s, data.error)
                shifted = dataclasses.replace(
                    samples,
                    sampled=samples.sampled - surface[_sample_steps(samples, run.time_s)],
                )
                outputs[row, :, :width] -= surface[first:]
                measurements[row, :, :width] = held_samples(shifted, run.time_s)[0][first:]
            else:
                surface = np.asarray(e_inline[run_id], dtype=np.float64)
                outputs[row, :, :width] -= surface[first:]
                measurements[row, :, :width] -= surface[first:]
        return dataclasses.replace(trajectory, outputs=outputs, measurements=measurements)

    if set(e_sizes) != set(e_inline):
        raise ValueError("arm E is needed for the same runs in both tasks")
    return dataclasses.replace(
        data, sizes=replaced(data.sizes, SIZES), inline=replaced(data.inline, INLINE)
    )


def _f_errors(
    data: CellData,
    task: str,
    residual: NDArray[np.float64],
    e_sizes: Mapping[str, NDArray[np.float64]],
    e_inline: Mapping[str, NDArray[np.float64]],
) -> dict[str, Any]:
    """Errors of arm F against the plant: the predicted residual of every test window plus E."""
    runs = data.roles[TEST]
    per_run = residual.shape[0] // len(runs)
    if task == INLINE:
        steps = np.arange(1, INLINE_HORIZON_STEPS + 1)
        total = []
        for position, run_id in enumerate(runs):
            surface = e_inline[run_id]
            origins = inline_origins(surface.shape[0])
            rows = residual[position * per_run : (position + 1) * per_run]
            total.append(rows + surface[origins[:, None] + steps[None, :]])
        return inline_errors(data, np.concatenate(total))
    loss_steps = np.asarray(size_loss_steps(data.interval_s)) - 1
    metrics = []
    for position, run_id in enumerate(runs):
        run = data.runs[run_id]
        samples = run.samples(data.interval_s, data.error)
        at_samples = e_sizes[run_id][_sample_steps(samples, run.time_s)]
        anchors = samples.anchors()
        later = anchors[:, None] + np.arange(1, samples.horizon_samples + 1)[None, :]
        rows = residual[position * per_run : (position + 1) * per_run]
        metrics.append(size_metrics(samples, rows[:, loss_steps, :] + at_samples[later]))
    return _by_target(metrics, SIZE_TARGETS)


def arm_f(
    data: CellData,
    residual: CellData,
    e_sizes: Mapping[str, NDArray[np.float64]],
    e_inline: Mapping[str, NDArray[np.float64]],
    task: str,
    core: str,
    n: int,
    epochs: int,
    settings: TrainingSettings,
) -> dict[str, Any]:
    """Arm F of one task and network: trained on the residual of the n plant runs.

    ``residual``: :func:`residual_cell` of ``data`` with arm E calibrated on the same n runs
    (or its perturbed copy, for the reproduction noise of the tuning).
    """
    train, _, test = _sets(residual, task, residual.plant_runs(n))
    model = TransferComposite(
        network_config(core, settings, epochs=epochs), _loss_steps(residual, task)
    )
    start = time.perf_counter()
    model.fit(train, seed=_model_seed(data))
    elapsed = time.perf_counter() - start
    return {
        **_f_errors(data, task, _predict(model, test), e_sizes, e_inline),
        "training": {"elapsed_s": elapsed, "windows": train.n_windows, "epochs": _epochs(model)},
    }


def evaluate_cell_ef(
    data: CellData,
    surfaces: Mapping[str, PlanSurface],
    epochs_f: Mapping[tuple[str, str], int],
    settings: TrainingSettings,
    product_scale: float,
    *,
    sizes: Sequence[int] = N_GRID,
    networks: Sequence[str] = NETWORKS,
    arms: Sequence[str] = ARMS_EF,
    tasks: Sequence[str] = TASKS,
    variant: Variant = DESIGN,
) -> dict[str, Any]:
    """Arms E (with E0) and F of one cell under one seed.

    ``surfaces``: plant run of the cell (calibration and test pool) -> the surfaces of its plan.
    ``epochs_f[(task, core)]``: epochs of the residual networks. The result maps
    ``<task>/<label>/n<n>`` to the errors per target; labels are ``E``, ``E_free`` (sizes only),
    ``E0``, ``E0_free`` (n = 0) and ``F_<core>``. ``variant``: what the calibration observes and
    the labels; with :data:`SIZES_ONLY` the labels are ``E_g``, ``E_g_free`` and ``F_g_<core>``
    and ``E0`` is not scored (``arms`` still names the two kinds of arm as ``E`` and ``F``).
    """
    unknown = set(arms) - set(ARMS_EF)
    if unknown:
        raise ValueError(f"unknown arms: {sorted(unknown)}")
    missing = [
        run_id
        for role in (CALIBRATION, TEST)
        for run_id in data.roles[role]
        if run_id not in surfaces
    ]
    if missing:
        raise ValueError(f"no surface for the runs {missing}")
    results: dict[str, Any] = {}
    calibrations: dict[str, Any] = {}
    if "E" in arms and variant.uncalibrated:
        for key, errors in e_errors(data, surfaces, E0_UNIT, "E0").items():
            results[f"{key}/n0"] = errors
    for n in sizes:
        fit, errors = arm_e(data, surfaces, n, product_scale, variant)
        calibrations[str(n)] = fit.record()
        if "E" in arms:
            for key, value in errors.items():
                results[f"{key}/n{n}"] = value
        if "F" in arms:
            runs = (*data.plant_runs(n), *data.roles[TEST])
            e_sizes, e_inline = surface_values(surfaces, runs, fit.unit)
            residual = residual_cell(data, e_sizes, e_inline)
            for task in tasks:
                for core in networks:
                    results[f"{task}/{variant.f}_{core}/n{n}"] = arm_f(
                        data,
                        residual,
                        e_sizes,
                        e_inline,
                        task,
                        core,
                        n,
                        epochs_f[(task, core)],
                        settings,
                    )
    return {
        "interval_s": data.interval_s,
        "error": data.error,
        "seed": data.seed,
        "seeds": SeedBundle.from_master(data.seed).as_parameters(),
        "plant_runs": list(data.roles[CALIBRATION]),
        "test_runs": list(data.roles[TEST]),
        "product_scale": product_scale,
        "calibrated_on": list(variant.quantities),
        "epochs_f": {f"{task}/{core}": epochs for (task, core), epochs in epochs_f.items()},
        "calibration": calibrations,
        "results": results,
    }
