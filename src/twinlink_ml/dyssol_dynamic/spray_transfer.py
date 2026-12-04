"""Simulation and "plant" of the transfer study on the stock spray granulator.

Design and pre-registered reading: ``docs/NN_dyssol_sprgran_transfer.md``. Everything here is a
rehearsal on a placeholder: the simulation S is the stock unit with the setup of Befund 137, the
plants are the same unit with deliberate deviations. Nothing comes from a plant or a partner
model, and every number is a PLACEHOLDER approved for the study by the project lead.

A run of the study is a :class:`TransferRun`: which unit constants it has (:data:`PLANTS`, or a
point of the star design of arm E), which form of excitation (:data:`TRANSFER_FORMS`), whether
the unmeasured disturbances act (drift of the vapour content of the fluidization gas, drift of
the solid fraction of the suspension, an ambient temperature drawn per run), and the width of
the size classes.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Mapping
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import ArrayLike

from twinlink_ml.dyssol_dynamic.excitation import Channel, ExcitationPlan
from twinlink_ml.dyssol_dynamic.spray_granulator import (
    SPRAY_BOUNDS,
    FeedDrift,
    SprayGranulatorSetup,
)

TRANSFER_FORMS: dict[str, tuple[int, int, float]] = {
    "training": (300, 900, 240.0),
    "slow": (900, 2700, 720.0),
    "fast": (100, 300, 80.0),
}
"""Form of excitation -> shortest hold [s], longest hold [s], length of the ramp [s].

``training``: the form of the simulation pools and of the calibration pools. ``slow`` and
``fast``: the two candidates of the test form; hold and ramp lengths differ from the training
form by a factor of 3 (section 4 of the design; the probe chooses between them).
"""

SIZE_MAX_M = 1.6e-3
"""Upper end of the size grid of the study (runs of 8 h; the grid of Befund 137 ends at 850 um)."""
CLASS_WIDTHS_M = (2.5e-5, 5.0e-5)


def transfer_plan(form: str, seed: int, duration_s: float) -> ExcitationPlan:
    """Excitation of gas temperature, gas flow and spray rate in one of the study's forms."""
    if form not in TRANSFER_FORMS:
        raise ValueError(f"form must be one of {sorted(TRANSFER_FORMS)}")
    hold_min, hold_max, ramp = TRANSFER_FORMS[form]
    return ExcitationPlan(
        seed=seed,
        duration_s=duration_s,
        hold_min_s=hold_min,
        hold_max_s=hold_max,
        channels=tuple(Channel(name, low, high) for name, (low, high) in SPRAY_BOUNDS.items()),
        edge_s=ramp,
    )


@dataclass(frozen=True)
class UnitConstants:
    """The three constants of the unit in which simulation and plant differ (deviation (a))."""

    overspray: float
    """``K_os`` [-]: share of the suspension that bypasses the bed to the dust."""
    elutriation_share_per_s: float
    """``a_elu`` [1/s]."""
    heat_loss_gas_w_per_m2_k: float
    """``alpha_conv_loss_gasph`` [W/(m2 K)]."""


PLANTS: dict[str, UnitConstants] = {
    "S": UnitConstants(0.0, 1.0e-5, 0.0),
    "P-small": UnitConstants(0.05, 1.5e-5, 3.0),
    "PP": UnitConstants(0.08, 2.0e-5, 5.0),
    "P-large": UnitConstants(0.15, 3.0e-5, 9.0),
}
"""Simulation and plants (PLACEHOLDERS). S has the unit's defaults, written out."""

STAR_BOX: dict[str, tuple[float, float]] = {
    "overspray": (0.0, 0.25),
    "elutriation_share_per_s": (5.0e-6, 4.0e-5),
    "heat_loss_gas_w_per_m2_k": (0.0, 12.0),
}
"""Box of the calibration of arm E: lower and upper bound of each constant."""


def star_points() -> dict[str, UnitConstants]:
    """The 7 points of the star design: the centre and, per constant, its two bounds."""
    centre = {name: 0.5 * (low + high) for name, (low, high) in STAR_BOX.items()}
    points = {"centre": UnitConstants(**centre)}
    for name, (low, high) in STAR_BOX.items():
        points[f"{name}_low"] = UnitConstants(**{**centre, name: low})
        points[f"{name}_high"] = UnitConstants(**{**centre, name: high})
    return points


@dataclass(frozen=True)
class DriftSpec:
    """A mean-reverting random walk on time points ``step_s`` apart, kept within its bounds.

    ``x[k+1] = x[k] + reversion * (mean - x[k]) + sd * e[k]`` with standard normal ``e`` and
    ``sd = sd_share * (high - low)``, clipped to the bounds; the first value is drawn from the
    stationary distribution of the walk and clipped as well. With the defaults the stationary
    standard deviation is 0.19 of the width of the band and the correlation time about ten
    steps. PLACEHOLDERS, chosen without a source.
    """

    mean: float
    low: float
    high: float
    step_s: float = 600.0
    reversion: float = 0.1
    sd_share: float = 1.0 / 12.0

    def __post_init__(self) -> None:
        if not self.low < self.mean < self.high:
            raise ValueError("the mean must lie within the bounds")
        if not 0.0 < self.reversion <= 1.0 or self.sd_share <= 0.0 or self.step_s <= 0.0:
            raise ValueError("reversion in (0, 1], sd_share and step_s positive")

    def points(
        self, rng: np.random.Generator, duration_s: float
    ) -> tuple[tuple[float, float], ...]:
        """(time, value) points from 0 to the first time point at or after the end of the run.

        The values are drawn one after the other, so a shorter run has the first points of a
        longer one.
        """
        sd = self.sd_share * (self.high - self.low)
        stationary = sd / np.sqrt(self.reversion * (2.0 - self.reversion))
        value = float(np.clip(self.mean + stationary * rng.standard_normal(), self.low, self.high))
        out = [(0.0, value)]
        while out[-1][0] < duration_s:
            value += self.reversion * (self.mean - value) + sd * float(rng.standard_normal())
            value = float(np.clip(value, self.low, self.high))
            out.append((out[-1][0] + self.step_s, value))
        return tuple(out)


GAS_VAPOUR_DRIFT = DriftSpec(mean=0.010, low=0.004, high=0.016)
"""Deviation (b): vapour mass fraction of the fluidization gas (S: constant 0.010)."""
SOLID_FRACTION_DRIFT = DriftSpec(mean=0.30, low=0.26, high=0.34)
"""Deviation (b2): solid mass fraction of the suspension (S: constant 0.30)."""
AMBIENT_KELVIN_RANGE = (288.0, 303.0)
"""Deviation (b): ambient temperature, one value per plant run (S: 293 K, the unit's default)."""
AMBIENT_KELVIN_S = 293.0
_GAS_STREAM, _SOLID_STREAM, _AMBIENT_STREAM = 101, 102, 103
"""Sub-streams of the seed for the disturbances (the excitation plan uses 0 to 2)."""


def plant_disturbance(seed: int, duration_s: float) -> tuple[FeedDrift, float]:
    """The unmeasured disturbances of the plant run with this seed: both drifts and ``T_env``.

    They depend on the seed alone, so the plants of different strength share them run by run.
    """
    drift = FeedDrift(
        gas_vapour_fraction=GAS_VAPOUR_DRIFT.points(
            np.random.default_rng([seed, _GAS_STREAM]), duration_s
        ),
        suspension_solid_fraction=SOLID_FRACTION_DRIFT.points(
            np.random.default_rng([seed, _SOLID_STREAM]), duration_s
        ),
    )
    ambient = float(np.random.default_rng([seed, _AMBIENT_STREAM]).uniform(*AMBIENT_KELVIN_RANGE))
    return drift, ambient


AT_PREFIX = "at:"
BOX_TOLERANCE = 1e-9
"""Relative to the width of the box: how far a constant given by its value may lie outside."""


def constants_key(constants: UnitConstants) -> str:
    """``at:<K_os>:<a_elu>:<heat loss>``: the name of a run's unit at explicit constants."""
    return AT_PREFIX + ":".join(repr(float(getattr(constants, name))) for name in STAR_BOX)


def constants_of_key(key: str) -> UnitConstants:
    """The constants a :func:`constants_key` names; they must lie within the box."""
    parts = key[len(AT_PREFIX) :].split(":") if key.startswith(AT_PREFIX) else []
    if len(parts) != len(STAR_BOX):
        raise ValueError(f"not a key of explicit constants: {key!r}")
    values = dict(zip(STAR_BOX, (float(part) for part in parts), strict=True))
    for name, (low, high) in STAR_BOX.items():
        slack = BOX_TOLERANCE * (high - low)
        if not low - slack <= values[name] <= high + slack:
            raise ValueError(f"{name} = {values[name]} lies outside the box of the star design")
    return UnitConstants(**values)


@dataclass(frozen=True)
class TransferRun:
    """One Dyssol run of the study."""

    name: str
    pool: str
    plant: str
    """Key of :data:`PLANTS`, ``star:<point>`` for a point of :func:`star_points`, or
    ``at:<K_os>:<a_elu>:<heat loss>`` for constants inside the box (:func:`constants_key`)."""
    form: str
    seed: int
    """Seed of the excitation plan and of the disturbances."""
    duration_s: float
    disturbed: bool = False
    """Whether the drifts and the drawn ambient temperature act (plant runs: yes; S and the
    runs of the star design: no)."""
    class_width_m: float = 2.5e-5
    wall_limit_s: float | None = None

    def __post_init__(self) -> None:
        self.constants()
        if self.form not in TRANSFER_FORMS:
            raise ValueError(f"form must be one of {sorted(TRANSFER_FORMS)}")
        if self.class_width_m not in CLASS_WIDTHS_M:
            raise ValueError(f"class_width_m must be one of {CLASS_WIDTHS_M}")

    def constants(self) -> UnitConstants:
        if self.plant.startswith("star:"):
            points = star_points()
            key = self.plant.split(":", 1)[1]
            if key not in points:
                raise ValueError(f"unknown point of the star design: {key!r}")
            return points[key]
        if self.plant.startswith(AT_PREFIX):
            return constants_of_key(self.plant)
        if self.plant not in PLANTS:
            raise ValueError(f"plant must be one of {sorted(PLANTS)}, star:<point> or at:<...>")
        return PLANTS[self.plant]

    def disturbance(self) -> tuple[FeedDrift | None, float]:
        """Drifts (``None`` without disturbance) and the ambient temperature of the run."""
        if not self.disturbed:
            return None, AMBIENT_KELVIN_S
        return plant_disturbance(self.seed, self.duration_s)

    def setup(self) -> SprayGranulatorSetup:
        base = SprayGranulatorSetup()
        constants = self.constants()
        classes = round((SIZE_MAX_M - base.size_min_m) / self.class_width_m)
        return replace(
            base,
            classes=classes,
            size_max_m=SIZE_MAX_M,
            overspray=constants.overspray,
            elutriation_share_per_s=constants.elutriation_share_per_s,
            heat_loss_gas_w_per_m2_k=constants.heat_loss_gas_w_per_m2_k,
            ambient_kelvin=self.disturbance()[1],
        )

    def plan(self) -> ExcitationPlan:
        return transfer_plan(self.form, self.seed, self.duration_s)


PROBE_SEED = 9001
"""Seed of the probe runs (the pools of the study use other seeds)."""
PROBE_BATCHES = ("batch1", "batch2", "alone")


def probe_programme(
    duration_s: float = 28800.0, wall_limit_s: float = 3600.0
) -> tuple[TransferRun, ...]:
    """The eight runs of the two batches of the probe (section 12 of the design).

    Batch 1: S and P-large in the training form, P-large in both candidates of the test form.
    Batch 2: the pairs with size classes of 50 um, and two points of the star design on the
    training plan. The two runs of the third step (the two of batch 1 that took longest, each
    alone) are named by :func:`alone_run` once batch 1 is known.
    """

    def run(
        name: str, pool: str, plant: str, form: str = "training", **fields: object
    ) -> TransferRun:
        return TransferRun(
            name,
            pool,
            plant,
            form,
            PROBE_SEED,
            duration_s,
            disturbed=plant in PLANTS and plant != "S",
            wall_limit_s=wall_limit_s,
            **fields,  # type: ignore[arg-type]
        )

    return (
        run("probe_s_train", "batch1", "S"),
        run("probe_pl_train", "batch1", "P-large"),
        run("probe_pl_slow", "batch1", "P-large", "slow"),
        run("probe_pl_fast", "batch1", "P-large", "fast"),
        run("probe_s_train_50um", "batch2", "S", class_width_m=5.0e-5),
        run("probe_pl_train_50um", "batch2", "P-large", class_width_m=5.0e-5),
        run("probe_star_overspray_high", "batch2", "star:overspray_high"),
        run("probe_star_elutriation_high", "batch2", "star:elutriation_share_per_s_high"),
    )


def alone_run(run: TransferRun) -> TransferRun:
    """The same run under another name, to be run with no other ``DyssolC`` process beside it."""
    return replace(run, name=f"{run.name}_alone", pool="alone")


# ------------------------------------------------------------ rules that are read from the probe

SAMPLING_ERRORS = (0.01, 0.02)
"""Relative sampling error of a size sample (standard deviation), the two levels of the study."""
RUN_LENGTHS_S = (28800.0, 21600.0)
"""Run length of the study: 8 h if the projection lies within the budget, else 6 h."""
BUDGET_WALL_S = 24.0 * 3600.0
"""Wall time of all Dyssol work of the study (decision of the project lead of 2026-12-02)."""
BATCH = 4
"""``DyssolC`` processes at once."""
STUDY_BLOCKS: tuple[tuple[str, int, str, bool], ...] = (
    ("S training and validation", 40, "s_training", False),
    ("plants in the training form (P calibration 2 x 8, PP tuning 8)", 24, "plant_training", False),
    ("plants in the test form (P test 2 x 8, PP check 4)", 20, "plant_test", False),
    ("star design on the calibration plans (7 x 8)", 56, "star_training", True),
    ("star design on the test plans (7 x 8)", 56, "star_test", True),
    ("check of the response surface on P-large (3 x 8)", 24, "plant_test", True),
)
"""Block of Dyssol runs, number of runs, kind of run it is costed with, only after the gate."""


def class_width_rule(d50_fine_m: ArrayLike, d50_coarse_m: ArrayLike) -> dict[str, float | bool]:
    """Section 4 of the design: whether the size classes may be 50 um wide instead of 25 um.

    They may if the median of the bed of the run with the coarse classes differs from that of
    the run with the fine ones, at every sample time, by at most a third of the sampling error
    of 2 % (``0.02 * d50 / 3``). The largest difference is also given against the 1 % level.
    """
    fine = np.asarray(d50_fine_m, dtype=float)
    coarse = np.asarray(d50_coarse_m, dtype=float)
    if fine.shape != coarse.shape or fine.size == 0:
        raise ValueError("the two runs need the same sample times")
    difference = np.abs(coarse - fine)
    low, high = (error * fine / 3.0 for error in SAMPLING_ERRORS)
    return {
        "max_abs_difference_m": float(difference.max()),
        "max_difference_over_limit": float((difference / high).max()),
        "max_difference_over_limit_at_1_percent": float((difference / low).max()),
        "allowed": bool(np.all(difference <= high)),
    }


def choose_test_form(
    training_wall_s: float, candidates: Mapping[str, tuple[bool, float]]
) -> str | None:
    """Section 4 of the design: the test form, read from the probe runs on one plant.

    ``candidates``: form -> (finished without sticking, wall time). The slow form if it finished
    and cost at most twice the run in the training form, else the fast form under the same
    condition, else ``None`` (the choice goes to the project lead).
    """
    for form in ("slow", "fast"):
        finished, wall = candidates[form]
        if finished and wall <= 2.0 * training_wall_s:
            return form
    return None


def projection(
    kind_wall_s: Mapping[str, float], spent_s: float, dry_batch_s: float = 0.0
) -> dict[str, object]:
    """Section 12 of the design: wall time of the Dyssol part, and the run length it allows.

    Per block the number of batches of four times the wall time of a probe run of its kind in a
    batch of four (``kind_wall_s``, for runs of 8 h), plus one dry-run batch per batch
    (``dry_batch_s``) and the time already spent (``spent_s``). For 6 h the runs are scaled with
    the run length. The run length is the longest one whose total lies within the budget;
    ``None`` if neither does.
    """
    blocks = []
    for name, runs, kind, gated in STUDY_BLOCKS:
        batches = math.ceil(runs / BATCH)
        blocks.append(
            {
                "block": name,
                "runs": runs,
                "batches": batches,
                "kind": kind,
                "only_after_the_gate": gated,
                "wall_s_at_8_h": batches * kind_wall_s[kind],
                "dry_wall_s": batches * dry_batch_s,
            }
        )
    by_length: dict[str, dict[str, float | bool]] = {}
    chosen: float | None = None
    for length in RUN_LENGTHS_S:
        scale = length / RUN_LENGTHS_S[0]

        def total(rows: list[dict[str, object]], scale: float = scale) -> float:
            return spent_s + sum(
                scale * float(r["wall_s_at_8_h"]) + float(r["dry_wall_s"])  # type: ignore[arg-type]
                for r in rows
            )

        all_runs = total(blocks)
        by_length[f"{length:g}"] = {
            "total_s": all_runs,
            "up_to_the_gate_s": total([b for b in blocks if not b["only_after_the_gate"]]),
            "within_budget": all_runs <= BUDGET_WALL_S,
        }
        if chosen is None and all_runs <= BUDGET_WALL_S:
            chosen = length
    return {
        "budget_s": BUDGET_WALL_S,
        "spent_s": spent_s,
        "blocks": blocks,
        "by_run_length_s": by_length,
        "run_length_s": chosen,
    }


# ----------------------------------------------------------------------------- pools of the study


@dataclass(frozen=True)
class StudySettings:
    """What the probe fixes for every run of the study (entered in the YAML by an own commit)."""

    duration_s: float
    class_width_m: float
    test_form: str
    wall_limit_s: float

    def __post_init__(self) -> None:
        if self.duration_s not in RUN_LENGTHS_S:
            raise ValueError(f"duration_s must be one of {RUN_LENGTHS_S}")
        if self.class_width_m not in CLASS_WIDTHS_M:
            raise ValueError(f"class_width_m must be one of {CLASS_WIDTHS_M}")
        if self.test_form not in ("slow", "fast"):
            raise ValueError("test_form must be slow or fast")
        if self.wall_limit_s <= 0.0:
            raise ValueError("wall_limit_s must be positive")


@dataclass(frozen=True)
class Pool:
    """A pool of runs: one plant, one role of the excitation, consecutive seeds, reserves."""

    name: str
    plant: str
    role: str
    """``training`` (the training form) or ``test`` (the test form the probe chose)."""
    first_seed: int
    runs: int
    reserves: int = 2

    def seeds(self, reserve: bool = False) -> tuple[int, ...]:
        """Seeds of the pool, or of its reserve runs (the seeds that follow)."""
        if reserve:
            return tuple(
                range(self.first_seed + self.runs, self.first_seed + self.runs + self.reserves)
            )
        return tuple(range(self.first_seed, self.first_seed + self.runs))


POOLS: tuple[Pool, ...] = (
    Pool("s_training", "S", "training", 1000, 32),
    Pool("s_validation", "S", "training", 4000, 8),
    Pool("p_small_calibration", "P-small", "training", 5000, 8),
    Pool("p_large_calibration", "P-large", "training", 5000, 8),
    Pool("p_small_test", "P-small", "test", 6000, 8),
    Pool("p_large_test", "P-large", "test", 6000, 8),
    Pool("pp_tuning", "PP", "training", 7000, 8),
    Pool("pp_check", "PP", "test", 8000, 4),
)
"""The pools of section 5 of the design: 84 runs without the reserves."""
PAIRED_POOLS: tuple[tuple[str, str], ...] = (
    ("p_small_calibration", "p_large_calibration"),
    ("p_small_test", "p_large_test"),
)
"""Pools of the two plants that share plans and disturbances seed by seed: a seed that is
replaced in one of them is replaced in the other as well, so that the pairing holds."""


class StudyStopError(RuntimeError):
    """A stop rule of the design applies: the study stops and reports."""


def pool_runs(
    pool: Pool, settings: StudySettings, seeds: Collection[int] | None = None
) -> tuple[TransferRun, ...]:
    """The runs of a pool (or of the given seeds of it) with the settings of the study."""
    form = "training" if pool.role == "training" else settings.test_form
    return tuple(
        TransferRun(
            f"{pool.name}_{seed}",
            pool.name,
            pool.plant,
            form,
            seed,
            settings.duration_s,
            disturbed=pool.plant != "S",
            class_width_m=settings.class_width_m,
            wall_limit_s=settings.wall_limit_s,
        )
        for seed in (pool.seeds() if seeds is None else seeds)
    )


def pool_members(pool: Pool, failed: Collection[int]) -> tuple[int, ...]:
    """Seeds that make the pool once the failed ones are replaced by the reserves, in order.

    Section 4 of the design: a run that stuck or exceeded its wall-time limit is replaced by the
    next reserve seed of its pool; if more than a quarter of the runs of a pool have to be
    replaced, or the reserves run out, the study stops.
    """
    lost = [seed for seed in (*pool.seeds(), *pool.seeds(reserve=True)) if seed in failed]
    if len(lost) > pool.runs / 4:
        raise StudyStopError(f"{pool.name}: {len(lost)} of {pool.runs} runs had to be replaced")
    usable = [seed for seed in (*pool.seeds(), *pool.seeds(reserve=True)) if seed not in failed]
    if len(usable) < pool.runs:
        raise StudyStopError(f"{pool.name}: the reserves do not cover {len(lost)} replaced runs")
    return tuple(usable[: pool.runs])


STAR_ROLES: dict[str, str] = {"test": "test", "calibration": "training"}
"""Role of a plan in the star design of arm E -> role of the excitation (as :class:`Pool`). The
plans in the test form come first: they are the short runs."""


def star_runs(
    settings: StudySettings, seeds: Mapping[str, Collection[int]]
) -> tuple[TransferRun, ...]:
    """The runs of the star design of arm E (section 6 of the design).

    The simulation at each of the 7 points of :func:`star_points` on every plan of the main
    plants: ``seeds["test"]`` are the seeds of the test pools, ``seeds["calibration"]`` those
    of the calibration pools (the two plants share them). A run has the excitation plan of the
    plant runs of its seed and none of their disturbances. Order: the test plans first, plan by
    plan, the 7 points of a plan one after the other.
    """
    if set(seeds) != set(STAR_ROLES):
        raise ValueError(f"seeds must be given for {sorted(STAR_ROLES)}")
    return tuple(
        TransferRun(
            f"star_{role}_{seed}_{point}",
            f"star_{role}",
            f"star:{point}",
            "training" if STAR_ROLES[role] == "training" else settings.test_form,
            seed,
            settings.duration_s,
            disturbed=False,
            class_width_m=settings.class_width_m,
            wall_limit_s=settings.wall_limit_s,
        )
        for role in STAR_ROLES
        for seed in seeds[role]
        for point in star_points()
    )


CHECK_POOL = "surface_check"


def check_runs(
    settings: StudySettings, seeds: Collection[int], constants: Mapping[str, UnitConstants]
) -> tuple[TransferRun, ...]:
    """The direct runs of the check of the response surface (section 6 of the design, point 5).

    ``constants``: label (the sampling interval of the calibration) -> the calibrated constants.
    The simulation at these constants on every test plan (``seeds``), without the disturbances
    of the plant runs, named ``check_<label>_<seed>``.
    """
    return tuple(
        TransferRun(
            f"check_{label}_{seed}",
            CHECK_POOL,
            constants_key(point),
            settings.test_form,
            seed,
            settings.duration_s,
            disturbed=False,
            class_width_m=settings.class_width_m,
            wall_limit_s=settings.wall_limit_s,
        )
        for label, point in constants.items()
        for seed in seeds
    )


def study_members(failed: Mapping[str, Collection[int]]) -> dict[str, tuple[int, ...]]:
    """Seeds of every pool given the failed seeds per pool (paired pools share their failures)."""
    partner = {a: b for pair in PAIRED_POOLS for a, b in (pair, pair[::-1])}
    members = {}
    for pool in POOLS:
        lost = set(failed.get(pool.name, ()))
        if pool.name in partner:
            lost |= set(failed.get(partner[pool.name], ()))
        members[pool.name] = pool_members(pool, lost)
    return members
