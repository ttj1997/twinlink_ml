"""Learning curves on dynamic Dyssol data: cells, metrics, N*, pre-registered reading.

Study ``docs/55_dyssol_dynamic_lc.md``. The models and their configuration are those of Befund 94
(``scripts/run_arch_learning_curve_worker.py``): persistence, ARX(4, 2), and the composite GRU and
LSTM with the defaults of ``TorchSequenceConfig`` (one network per target, rollout loss over the
horizon, at most 200 epochs).

Arms (decision of the project lead, 2026-12-01)
-----------------------------------------------
``V``  early stopping (patience 20) on the fixed validation pool, as in Befund 94. The reading is
       defined on this arm; every point uses ``n_train`` training runs plus the validation runs.
``F``  no validation pool, fixed epoch budget (patience 0). Reported descriptively.
``R``  arm ``V`` repeated with every target multiplied by ``1 + 1e-12 * u`` (``u`` uniform in
       [-1, 1], seeded): the reproduction noise of the medians (CLAUDE.md, Befund 131).

Baselines have no training history and no arm (:data:`NO_ARM`).

A seed permutes the training pool once (nested over ``n_train``, different between seeds) and
initialises the networks.

Extension by the other architectures of Befund 94 (``docs/NN_dyssol_dynamic_lc_arch.md``)
-------------------------------------------------------------------------------------------
:data:`EXTENSION_NETWORKS` (xLSTM, Mamba, Transformer) are trained on the same data, cells and
seeds with their capacity defaults of Befund 94 (``models/composite.py``), in the arms
:data:`EXTENSION_ARMS`. Nothing of the study above changes: :data:`NETWORKS` and the defaults of
:func:`all_cells` are those of Befund 136, and the model of a GRU or LSTM cell is built as
before. :func:`extension_reading` is the pre-registered reading of the extension.
"""

from __future__ import annotations

import dataclasses
import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from twinlink_ml.data.splits import SplitName
from twinlink_ml.data.windows import TrajectoryWindowDataset
from twinlink_ml.dyssol_dynamic.datasource import (
    TARGET_NAMES,
    TEST_CONSTANT,
    TEST_EXCITED,
    DyssolData,
)
from twinlink_ml.evaluation.evaluator import RolloutEvaluator
from twinlink_ml.evaluation.paired_resolution import PairedComparison, paired_comparison
from twinlink_ml.models.base import SequenceModel
from twinlink_ml.utils.seeding import SeedBundle

__all__ = [
    "ALL_NETWORKS",
    "ARMS",
    "BASELINES",
    "EXTENSION_ARMS",
    "EXTENSION_NETWORKS",
    "NETWORKS",
    "NO_ARM",
    "Cell",
    "TrainingSettings",
    "all_cells",
    "build_model",
    "evaluate_cell",
    "extension_reading",
    "family_tests",
    "holm",
    "n_star",
    "n_star_range",
    "network_config",
    "perturbed",
    "reading",
]

NETWORKS: Final[tuple[str, ...]] = ("gru", "lstm")
"""The networks of Befund 136 (default of :func:`all_cells`)."""
EXTENSION_NETWORKS: Final[tuple[str, ...]] = ("xlstm", "mamba", "transformer")
"""The other architectures of Befund 94, added by the extension."""
ALL_NETWORKS: Final[tuple[str, ...]] = (*NETWORKS, *EXTENSION_NETWORKS)
BASELINES: Final[tuple[str, ...]] = ("persistence", "arx")
ARM_EARLY_STOPPING: Final = "V"
ARM_FIXED_EPOCHS: Final = "F"
ARM_REPRODUCTION: Final = "R"
ARMS: Final[tuple[str, ...]] = (ARM_EARLY_STOPPING, ARM_FIXED_EPOCHS, ARM_REPRODUCTION)
EXTENSION_ARMS: Final[tuple[str, ...]] = (ARM_EARLY_STOPPING, ARM_REPRODUCTION)
"""Arms of the extension: the arm of the reading and its reproduction noise."""
NO_ARM: Final = "none"
TEST_SETS: Final[dict[str, str]] = {"excited": TEST_EXCITED, "constant": TEST_CONSTANT}
"""Name of a test set in the records -> role of its runs."""
PERTURBATION: Final = 1e-12
METRIC: Final = "rmse_run_median_physical"
"""Per run the root mean square error over the steps 1..h in physical units, median over runs."""


@dataclass(frozen=True, order=True)
class Cell:
    """One unit of the training stage."""

    model: str
    arm: str
    n_train: int
    seed: int

    def __post_init__(self) -> None:
        if self.model in ALL_NETWORKS:
            if self.arm not in ARMS:
                raise ValueError(f"unknown arm {self.arm!r}")
        elif self.model in BASELINES:
            if self.arm != NO_ARM:
                raise ValueError("a baseline has no arm")
        else:
            raise ValueError(f"unknown model {self.model!r}")

    @property
    def key(self) -> str:
        return f"{self.model}_{self.arm}_n{self.n_train:02d}_s{self.seed}"

    @property
    def label(self) -> str:
        """Name of the method in tables: the model, for a network with its arm."""
        return self.model if self.arm == NO_ARM else f"{self.model}_{self.arm}"


def all_cells(
    sizes: Sequence[int],
    seeds: Sequence[int],
    arms: Sequence[str] = ARMS,
    networks: Sequence[str] = NETWORKS,
) -> tuple[Cell, ...]:
    """Every cell: baselines once per (N, seed), networks once per (arm, N, seed).

    The defaults are the cells of Befund 136. The baselines are part of every set of cells: in
    the extension they are the identity gate against the records of Befund 136.
    """
    out = [Cell(model, NO_ARM, n, seed) for model in BASELINES for n in sizes for seed in seeds]
    out += [
        Cell(model, arm, n, seed)
        for arm in arms
        for model in networks
        for n in sizes
        for seed in seeds
    ]
    return tuple(out)


@dataclass(frozen=True)
class TrainingSettings:
    """What deviates from the defaults of ``TorchSequenceConfig`` (nothing, outside a dry run)."""

    max_epochs: int = 200
    patience: int = 20


def build_model(cell: Cell, settings: TrainingSettings) -> SequenceModel:
    """Model of a cell with the configuration of Befund 94."""
    if cell.model == "persistence":
        from twinlink_ml.models.baselines import PersistenceModel

        return PersistenceModel()
    if cell.model == "arx":
        from twinlink_ml.models.baselines import LinearARXModel

        return LinearARXModel()
    from twinlink_ml.models.composite import CompositeSequenceModel
    from twinlink_ml.models.torch_sequence import TorchSequenceConfig

    patience = 0 if cell.arm == ARM_FIXED_EPOCHS else settings.patience
    if cell.model in EXTENSION_NETWORKS:
        return CompositeSequenceModel(
            dataclasses.replace(
                network_config(cell.model), max_epochs=settings.max_epochs, patience=patience
            )
        )
    return CompositeSequenceModel(
        TorchSequenceConfig(
            core=cell.model,  # type: ignore[arg-type]
            max_epochs=settings.max_epochs,
            patience=patience,
        )
    )


def network_config(network: str) -> Any:
    """Configuration of a network as in Befund 94: the default of its factory in ``composite.py``.

    GRU, LSTM and xLSTM have the defaults of ``TorchSequenceConfig`` (hidden size 64); the
    Transformer and Mamba have the small defaults fixed there (hidden size 16). Nothing is tuned
    for the Dyssol data.
    """
    from twinlink_ml.models import composite

    factories = {
        "gru": composite.CompositeGruSequenceModel,
        "lstm": composite.CompositeLstmSequenceModel,
        "xlstm": composite.CompositeXLSTMSequenceModel,
        "mamba": composite.CompositeMambaSequenceModel,
        "transformer": composite.CompositeTransformerSequenceModel,
    }
    if network not in factories:
        raise ValueError(f"unknown network {network!r}")
    return factories[network]().config


def perturbed(data: DyssolData, seed: int) -> DyssolData:
    """The data set with every target multiplied by ``1 + PERTURBATION * u`` (arm ``R``)."""
    rng = np.random.default_rng([seed, 131])
    factor = 1.0 + PERTURBATION * rng.uniform(-1.0, 1.0, data.trajectory.outputs.shape)
    outputs = data.trajectory.outputs * factor
    trajectory = dataclasses.replace(data.trajectory, outputs=outputs, measurements=outputs.copy())
    return dataclasses.replace(data, trajectory=trajectory)


def _finite(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def evaluate_cell(data: DyssolData, cell: Cell, settings: TrainingSettings) -> dict[str, Any]:
    """Fit the model of a cell and score it on both test sets.

    Per test set: the windows of Befund 94 (history 32, horizon 36, stride 8) at h = 1 (one-step
    error) and h = 36, and one window per run that starts after the first history and rolls out to
    the end of the run (``<test set>_full``). Scalers come from the training runs of the cell.
    """
    source = perturbed(data, cell.seed) if cell.arm == ARM_REPRODUCTION else data
    trajectory, window = source.trajectory, source.spec.window
    split = source.split(cell.seed).subset(cell.n_train)
    train = TrajectoryWindowDataset.from_trajectory(trajectory, split, SplitName.TRAIN, window)
    with_validation = cell.arm in (ARM_EARLY_STOPPING, ARM_REPRODUCTION)
    validation = (
        TrajectoryWindowDataset.from_trajectory(
            trajectory, split, SplitName.VAL, window, scalers=train.scalers
        )
        if with_validation
        else None
    )
    model = build_model(cell, settings)
    start = time.perf_counter()
    model.fit(train, seed=SeedBundle.from_master(cell.seed).model_seed, validation=validation)
    elapsed = time.perf_counter() - start

    full_horizon = trajectory.n_steps - window.history_length
    full_window = dataclasses.replace(window, horizon=full_horizon, stride=1)
    metrics: dict[str, Any] = {}
    for name, role in TEST_SETS.items():
        test_split = source.split(cell.seed, role).subset(cell.n_train)
        for suffix, config, horizons in (
            ("", window, (1, window.horizon)),
            ("_full", full_window, (full_horizon,)),
        ):
            dataset = TrajectoryWindowDataset.from_trajectory(
                trajectory, test_split, SplitName.TEST, config, scalers=train.scalers
            )
            result = RolloutEvaluator(horizons=horizons).evaluate(model, dataset)
            for key, value in result.as_flat_metrics().items():
                metrics[f"{name}{suffix}/{key}"] = _finite(float(value))
    n_val = len(split.val) if with_validation else 0
    return {
        "key": cell.key,
        "cell": dataclasses.asdict(cell),
        "label": cell.label,
        "n_val": n_val,
        "n_budget": cell.n_train + n_val,
        "n_train_windows": train.n_windows,
        "full_horizon": full_horizon,
        "train_runs": list(split.train),
        "scaler/digest": train.target_scaler.digest,
        "seed": SeedBundle.from_master(cell.seed).as_parameters(),
        "fingerprints": source.fingerprints(cell.seed),
        "model": {k: _finite(v) for k, v in model.describe().items()},
        "training": {
            "elapsed_s": elapsed,
            **{k: _finite(v) for k, v in model.training_diagnostics().items()},
        },
        "metrics": metrics,
    }


def metric_key(test_set: str, target: str, horizon: int, *, full: bool = False) -> str:
    """Key of the reported number in the ``metrics`` of a cell record.

    ``horizon`` is a number of steps: 1 or 36 on the windows of Befund 94, or, with ``full``, the
    length of the rollout over the whole run (``full_horizon`` of the record).
    """
    if target not in TARGET_NAMES:
        raise KeyError(target)
    return f"{test_set}{'_full' if full else ''}/{METRIC}/{target}/h{horizon}"


# ------------------------------------------------------------------------------------ reading


def n_star(medians: Mapping[int, float], threshold: float) -> int | None:
    """Smallest N of the grid from which on the median meets the threshold at every larger N."""
    found: int | None = None
    for n in sorted(medians, reverse=True):
        if medians[n] <= threshold:
            found = n
        else:
            break
    return found


def n_star_range(
    medians: Mapping[int, float], threshold: float, noise: Mapping[int, float]
) -> tuple[int | None, int | None]:
    """N* as (lower, upper) under the reproduction noise of the medians.

    A median within its reproduction noise of the threshold counts as met for the lower end and
    as not met for the upper end. Both ends equal: a single value. ``None`` for an end: no N of
    the grid qualifies.
    """
    optimistic = {
        n: (threshold if abs(v - threshold) <= noise.get(n, 0.0) else v) for n, v in medians.items()
    }
    pessimistic = {
        n: (math.inf if abs(v - threshold) <= noise.get(n, 0.0) else v) for n, v in medians.items()
    }
    return n_star(optimistic, threshold), n_star(pessimistic, threshold)


def holm(p_values: Sequence[float]) -> NDArray[np.float64]:
    """Holm step-down adjusted p values (a missing p value counts as 1)."""
    p = np.array([1.0 if (v is None or math.isnan(v)) else v for v in p_values], dtype=np.float64)
    order = np.argsort(p)
    adjusted = np.empty(p.size)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (p.size - rank) * p[index])
        adjusted[index] = min(1.0, running)
    return adjusted


def _paired(
    candidate: Mapping[int, float],
    reference: Mapping[int, float],
    alpha: float,
    *,
    log: bool = False,
) -> PairedComparison | None:
    """Paired test of one N, or ``None`` where a value is missing, not finite or (log) not > 0."""
    values = [*candidate.values(), *reference.values()]
    if any(v is None or not math.isfinite(v) or (log and v <= 0.0) for v in values):
        return None
    if log:
        candidate = {s: math.log(v) for s, v in candidate.items()}
        reference = {s: math.log(v) for s, v in reference.items()}
    return paired_comparison(candidate, reference, confidence=1.0 - alpha)


def _verdicts(tests: Sequence[PairedComparison | None], alpha: float) -> list[tuple[str, float]]:
    """(verdict, Holm-adjusted p) per test of a family; a missing test is unresolved with p 1."""
    adjusted = holm([math.nan if t is None else t.p_value for t in tests])
    out = []
    for test, q in zip(tests, adjusted, strict=True):
        verdict = "unresolved"
        if test is not None and test.is_resolved and float(q) < alpha:
            verdict = "better" if test.mean_difference > 0.0 else "worse"
        out.append((verdict, float(q)))
    return out


def family_tests(
    candidate: Mapping[int, Mapping[int, float]],
    reference: Mapping[int, Mapping[int, float]],
    *,
    candidate_label: str,
    reference_label: str,
    alpha: float = 0.05,
) -> dict[int, dict[str, Any]]:
    """One family: candidate against reference at every N, paired over the seeds, Holm over N.

    ``candidate[n][seed]`` and ``reference[n][seed]`` are errors (lower is better). ``verdict`` is
    ``"better"`` or ``"worse"`` (candidate against reference) only where the uncorrected test is
    resolved and the Holm-adjusted p value is below ``alpha``; otherwise ``"unresolved"``. This is
    the test of the reading (on the mean of the paired differences of the errors).

    ``verdict_log`` is the same family tested on the logarithms of the errors (the mean of the
    paired log ratios), **descriptive**: a rollout of ARX that diverges in one seed dominates the
    mean of the raw differences. An N with a missing or non-finite error has no test (unresolved).
    """
    del candidate_label, reference_label  # the family is named by its key in the artifact
    sizes = sorted(candidate)
    raw = [_paired(candidate[n], reference[n], alpha) for n in sizes]
    logs = [_paired(candidate[n], reference[n], alpha, log=True) for n in sizes]
    out: dict[int, dict[str, Any]] = {}
    for n, test, (verdict, q), log_test, (verdict_log, q_log) in zip(
        sizes, raw, _verdicts(raw, alpha), logs, _verdicts(logs, alpha), strict=True
    ):
        lower = sum(
            c is not None and r is not None and c < r
            for c, r in ((candidate[n][s], reference[n][s]) for s in candidate[n])
        )
        out[n] = {
            "n_pairs": len(candidate[n]),
            "tested": test is not None,
            "mean_candidate": None if test is None else _finite(test.mean_candidate),
            "mean_reference": None if test is None else _finite(test.mean_reference),
            "mean_difference": None if test is None else _finite(test.mean_difference),
            "threshold": None if test is None else _finite(test.threshold),
            "p_value": None if test is None else _finite(test.p_value),
            "p_holm": q,
            "degenerate": test is None or test.degenerate,
            "resolved_uncorrected": test is not None and test.is_resolved,
            "verdict": verdict,
            "seeds_candidate_lower": int(lower),
            "mean_log_ratio_reference_over_candidate": None
            if log_test is None
            else _finite(log_test.mean_difference),
            "p_value_log": None if log_test is None else _finite(log_test.p_value),
            "p_holm_log": q_log,
            "verdict_log": verdict_log,
        }
    return out


def reading(
    ranges: Mapping[str, tuple[int | None, int | None]],
    better_than_arx: Mapping[str, Mapping[int, bool]],
    *,
    early: int = 16,
) -> dict[str, Any]:
    """The pre-registered reading on the product moisture (arm ``V``, excited test set, h = 36).

    ``ranges[network]`` is the N* of a network as (lower, upper); ``better_than_arx[network][n]``
    says whether the network is resolved better than ARX at N (paired, Holm over the seven N).
    A network *qualifies* at its N* (for a range: at the upper end) when it is better than ARX
    there.

    * ``L0``    a network qualifies with N* at or below ``early`` (both ends);
    * ``L0/L1`` a network qualifies, the range of its N* reaches from at or below ``early`` to
                above it (not separable within the reproduction noise);
    * ``L1``    a network qualifies with N* above ``early``;
    * ``LA``    a network has an N*, none qualifies (threshold met, advantage over ARX not
                resolved);
    * ``undecided`` a network meets the threshold only within the reproduction noise (lower end
                without an upper end) and no network has an N*;
    * ``L2``    no network has an N*, not even within the reproduction noise.
    """
    per_network: dict[str, str] = {}
    for network, (lower, upper) in ranges.items():
        if upper is None:
            per_network[network] = "L2" if lower is None else "undecided"
        elif not better_than_arx.get(network, {}).get(upper, False):
            per_network[network] = "LA"
        elif upper <= early:
            per_network[network] = "L0"
        elif lower is not None and lower <= early:
            per_network[network] = "L0/L1"
        else:
            per_network[network] = "L1"
    for code in ("L0", "L0/L1", "L1", "LA", "undecided", "L2"):
        if code in per_network.values():
            return {"reading": code, "per_network": per_network}
    raise ValueError("no network")


def _data_need(star: tuple[int | None, int | None], within: int) -> str:
    lower, upper = star
    if upper is not None and upper <= within:
        return "within"
    if lower is not None and lower <= within:
        return "within/beyond"
    return "beyond"


def _rank(against: Mapping[str, Mapping[int, str]]) -> str:
    better = {reference: "better" in verdicts.values() for reference, verdicts in against.items()}
    worse = {reference: "worse" in verdicts.values() for reference, verdicts in against.items()}
    if any(better.values()) and any(worse.values()):
        return "mixed"
    if all(better.values()):
        return "ahead"
    if any(better.values()):
        return "partly ahead"
    if any(worse.values()):
        return "behind"
    return "not distinguishable"


def extension_reading(
    ranges: Mapping[str, tuple[int | None, int | None]],
    rank: Mapping[str, Mapping[str, Mapping[int, str]]],
    *,
    within: int = 16,
) -> dict[str, Any]:
    """The pre-registered reading of the extension (``docs/NN_dyssol_dynamic_lc_arch.md``).

    On the product moisture, arm ``V``, excited test set, h = 36, as the reading of Befund 136.
    ``ranges[network]`` is the N* of a new network as (lower, upper); ``rank[network][reference]
    [n]`` is the verdict of the family (network against reference) at N, ``"better"``,
    ``"worse"`` or ``"unresolved"`` (paired over the seeds, Holm over the seven N); the references
    are the networks of Befund 136.

    Per network, the **data need** against ``within`` (16 runs, the N* of the LSTM of Befund 136):

    * ``within``         the upper end of N* is at or below ``within``;
    * ``within/beyond``  only the lower end is (not separable within the reproduction noise);
    * ``beyond``         N* lies above ``within`` or the network has none;

    and the **rank** against the references:

    * ``ahead``               better than every reference at one N or more, worse than none;
    * ``partly ahead``        better than one reference somewhere, worse than none;
    * ``behind``              worse than a reference at one N or more, better than none;
    * ``mixed``               better somewhere and worse somewhere;
    * ``not distinguishable`` no resolved verdict against any reference at any N.

    The reading:

    * ``E+``     a new network is ``within`` and ``ahead`` (a resolved gain at no larger need);
    * ``E0``     a new network is ``within``, none of those is ``ahead``;
    * ``E0/E-``  no new network is ``within``, one is ``within/beyond``;
    * ``E-``     every new network is ``beyond``.
    """
    if not ranges:
        raise ValueError("no network")
    per_network = {
        network: {"data_need": _data_need(star, within), "rank": _rank(rank.get(network, {}))}
        for network, star in ranges.items()
    }
    needs = [entry["data_need"] for entry in per_network.values()]
    if any(e["data_need"] == "within" and e["rank"] == "ahead" for e in per_network.values()):
        code = "E+"
    elif "within" in needs:
        code = "E0"
    elif "within/beyond" in needs:
        code = "E0/E-"
    else:
        code = "E-"
    return {"reading": code, "per_network": per_network, "within": within}
