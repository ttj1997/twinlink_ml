"""Classifying discharge of the stock spray granulator: does a steady size distribution set in.

Design and rules: ``docs/60_dyssol_sprgran_classify_probe.md``. A descriptive probe on the stock
unit "Fluidized bed spray granulator" of Dyssol with the setup of the simulation S of Befund 140
(the setup of Befund 137 on the size grid of Befund 140), but with the classifying discharge
"Target bed height" instead of "Const holdup". Nothing here comes from a plant or a partner model;
every number is a PLACEHOLDER of Befund 137/140 or chosen here with the reason given.

Why this mode (help of the unit, ``Help/003_models/unit_fluidizedbedspraygranulator.html``; the
unit ships without source): of the two classifying modes only "Target bed height" takes the cut
size of the separation function as a parameter (``d_cut``, with the number of stages ``z``); in
"Zig-zag" the cut size is computed from the velocity of the classification gas in the sifter
channel (``b_zz``, ``d_zz``), so 750 um cannot be set directly.

A run is a :class:`ClassifyRun`: a start bed, a spray level, an excitation plan around the level,
a process time. The functions below the runs are the rules of the probe, fixed before its first
run: the stationarity criterion, the regression of the rate of change of a size quantile on the
spray rate (as in Befund 137), the projection and the cut of the process time, the memory rule.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from twinlink_ml.dyssol_dynamic.excitation import Channel, ExcitationPlan
from twinlink_ml.dyssol_dynamic.flowsheets import GAS_FLOW, GAS_TEMPERATURE
from twinlink_ml.dyssol_dynamic.spray_granulator import (
    SPRAY_NOMINAL,
    SPRAY_RATE,
    FeedDrift,
    SprayGranulatorSetup,
)
from twinlink_ml.dyssol_dynamic.spray_transfer import (
    AMBIENT_KELVIN_S,
    PLANTS,
    SIZE_MAX_M,
    TRANSFER_FORMS,
    UnitConstants,
)

DISCHARGE = "bed_height"
"""The unit's mode "Target bed height" (``Granules output`` 0): the cut size is a parameter."""
CLASS_WIDTH_M = 2.5e-5
"""Size grid of Befund 140: 60 classes of 25 um from 100 um to 1.6 mm."""
LEVELS_KG_PER_H = (0.9, 1.35, 1.8)
"""Spray levels [kg/h of suspension]: the bounds and the middle of the band of Befund 137."""
EXCITATION_SHARE = 0.05
"""Spray rate moves within +-5 % of its level; gas temperature and gas flow are constant."""
FORM = "fast"
"""Holds of 100 to 300 s, ramps of 80 s: the test form "fast" of Befund 140."""
SEED = 7101
"""Seed of the excitation; the same for every run, so the runs differ only in level and bed."""
START_BEDS: dict[str, tuple[float, float, float]] = {
    "A": (313.15, 0.05, 4.0e-4),
    "N": (313.15, 0.05, 7.0e-4),
}
"""Bed temperature [K], liquid fraction and mean diameter [m] (standard deviation 50 um as in
Befund 137); the same solids mass of 2.0 kg. A is state A of Befund 137, N ("near the cut") has
a mean of 700 um, 50 um below the cut size of 750 um."""
DIAGNOSTIC_BEDS: dict[str, tuple[float, float, float]] = {
    "C": (313.15, 0.05, 4.5e-4),
    "NB": (333.15, 0.01, 7.0e-4),
}
"""Beds of the diagnosis after the dry run (section 10 of the design document): C is state C of
Befund 137 (as A with a mean of 450 um), NB is N with the temperature and liquid of state B."""
BEDS = {**START_BEDS, **DIAGNOSTIC_BEDS}
MAIN_DURATION_S = 57600.0
"""16 h of process time, about 3.6 residence times of the solids at 1.5 kg/h (2 kg over
1.26e-4 kg/s = 4.4 h, from the design of Befund 137)."""
PROBE_DURATION_S = 7200.0
DRY_DURATION_S = 600.0
MAIN_BEDS = ("A",)
"""Start beds of the main run. Designed as A and N; N is dropped by the rule of setting 17
(section 10.2 of the design document): every start bed other than A stalled with this unit, N
also with each of four single changes."""
PROBE_RUNS = (("A", 0.9), ("A", 1.8))
"""The two runs of the probe: the bed A at the two ends of the spray band (designed as A at 0.9
and N at 1.8 kg/h; N dropped by setting 17)."""


def classify_setup(start_bed: str, discharge: str = DISCHARGE) -> SprayGranulatorSetup:
    """The simulation S of Befund 140 with the classifying discharge and a start bed."""
    if start_bed not in BEDS:
        raise ValueError(f"start_bed must be one of {sorted(BEDS)}")
    base = SprayGranulatorSetup()
    simulation = PLANTS["S"]
    setup = replace(
        base,
        discharge=discharge,
        classes=round((SIZE_MAX_M - base.size_min_m) / CLASS_WIDTH_M),
        size_max_m=SIZE_MAX_M,
        overspray=simulation.overspray,
        elutriation_share_per_s=simulation.elutriation_share_per_s,
        heat_loss_gas_w_per_m2_k=simulation.heat_loss_gas_w_per_m2_k,
        ambient_kelvin=AMBIENT_KELVIN_S,
    )
    return setup.with_initial_state(*BEDS[start_bed])


GAS_CHANNELS = (GAS_TEMPERATURE, GAS_FLOW)
"""Held at the nominal point of Befund 137 (363.15 K, 0.031 kg/s)."""


def classify_plan(level_kg_per_h: float, seed: int, duration_s: float) -> ExcitationPlan:
    """Spray rate within +-5 % of its level in the form "fast"; gas temperature and flow fixed.

    The gas channels are channels with equal bounds: their time points are written, their value
    never changes.
    """
    hold_min, hold_max, ramp = TRANSFER_FORMS[FORM]
    rate = level_kg_per_h / 3600.0
    low, high = rate * (1.0 - EXCITATION_SHARE), rate * (1.0 + EXCITATION_SHARE)
    return ExcitationPlan(
        seed=seed,
        duration_s=duration_s,
        hold_min_s=hold_min,
        hold_max_s=hold_max,
        channels=(
            *(Channel(name, SPRAY_NOMINAL[name], SPRAY_NOMINAL[name]) for name in GAS_CHANNELS),
            Channel(SPRAY_RATE, low, high),
        ),
        edge_s=ramp,
    )


@dataclass(frozen=True)
class ClassifyRun:
    """One Dyssol run of the probe.

    It offers what the run stage of the transfer study reads of a run (``setup``, ``plan``,
    ``disturbance``, ``constants``, ``duration_s``, ``wall_limit_s``), so that stage's function
    for a single run is used as it is.
    """

    name: str
    pool: str
    """``dry``, ``probe``, ``main``, ``repeat`` or ``diag``."""
    start_bed: str
    level_kg_per_h: float
    duration_s: float
    seed: int = SEED
    wall_limit_s: float | None = None
    discharge: str = DISCHARGE
    overrides: tuple[tuple[str, Any], ...] = ()
    """Fields of :class:`SprayGranulatorSetup` that differ (variants of the diagnosis)."""

    def __post_init__(self) -> None:
        if self.start_bed not in BEDS:
            raise ValueError(f"start_bed must be one of {sorted(BEDS)}")
        if self.level_kg_per_h not in LEVELS_KG_PER_H:
            raise ValueError(f"level_kg_per_h must be one of {LEVELS_KG_PER_H}")

    def setup(self) -> SprayGranulatorSetup:
        return replace(classify_setup(self.start_bed, self.discharge), **dict(self.overrides))

    def plan(self) -> ExcitationPlan:
        return classify_plan(self.level_kg_per_h, self.seed, self.duration_s)

    def disturbance(self) -> tuple[FeedDrift | None, float]:
        """No drift; the ambient temperature of the simulation S (it acts through no heat loss)."""
        return None, AMBIENT_KELVIN_S

    def constants(self) -> UnitConstants:
        return PLANTS["S"]

    def solids_fed_kg_per_s(self) -> float:
        """Solids of suspension and nuclei at the level (the nuclei follow the suspension)."""
        setup = self.setup()
        spray = self.level_kg_per_h / 3600.0
        return setup.suspension_solid_fraction * spray + setup.nuclei_flow(spray)

    def residence_time_s(self) -> float:
        """Solids of the start bed over the solids fed at the level (from the design)."""
        return self.setup().bed_solids_kg / self.solids_fed_kg_per_s()


def run_name(start_bed: str, level_kg_per_h: float, prefix: str = "cls") -> str:
    """``<prefix>_<start bed>_<level in units of 0.01 kg/h>``, e.g. ``cls_A_090``."""
    return f"{prefix}_{start_bed}_{round(100 * level_kg_per_h):03d}"


def main_runs(
    duration_s: float, wall_limit_s: float | None, beds: tuple[str, ...] | None = None
) -> tuple[ClassifyRun, ...]:
    """The start beds of the main run (:data:`MAIN_BEDS` unless given) times three levels."""
    return tuple(
        ClassifyRun(run_name(bed, level), "main", bed, level, duration_s, wall_limit_s=wall_limit_s)
        for bed in (MAIN_BEDS if beds is None else beds)
        for level in LEVELS_KG_PER_H
    )


def dry_runs() -> tuple[ClassifyRun, ...]:
    """The six runs of the main run cut to 600 s; stopped after 2 s per process second + 2 min."""
    return tuple(
        replace(run, name=run_name(run.start_bed, run.level_kg_per_h, "dry"), pool="dry")
        for run in main_runs(DRY_DURATION_S, 2.0 * DRY_DURATION_S + 120.0, tuple(START_BEDS))
    )


PROBE_WALL_LIMIT_S = 1800.0


def probe_runs() -> tuple[ClassifyRun, ...]:
    """Two runs of 2 h, at once."""
    return tuple(
        ClassifyRun(
            run_name(bed, level, "probe"),
            "probe",
            bed,
            level,
            PROBE_DURATION_S,
            wall_limit_s=PROBE_WALL_LIMIT_S,
        )
        for bed, level in PROBE_RUNS
    )


def diagnostic_runs() -> tuple[ClassifyRun, ...]:
    """Four runs of the diagnosis after the dry run, at 1.35 kg/h (section 10 of the design).

    N with the const-holdup discharge (does the bed stick without the classifying discharge?);
    state C of Befund 137 with the classifying discharge (does a bed other than A stick?); N with
    the temperature and liquid of state B (does the drying of the start bed matter?); N cut to
    250 s (an export just before the time at which the dry run of N at this level stuck, 370.6 s).
    """
    limit = 2.0 * DRY_DURATION_S + 120.0
    return (
        ClassifyRun(
            "diag_N_ch_135",
            "diag",
            "N",
            1.35,
            DRY_DURATION_S,
            wall_limit_s=limit,
            discharge="const_holdup",
        ),
        ClassifyRun("diag_C_bh_135", "diag", "C", 1.35, DRY_DURATION_S, wall_limit_s=limit),
        ClassifyRun("diag_NB_bh_135", "diag", "NB", 1.35, DRY_DURATION_S, wall_limit_s=limit),
        ClassifyRun("diag_N_bh_135_250s", "diag", "N", 1.35, 250.0, wall_limit_s=limit),
    )


VARIANTS: dict[str, tuple[tuple[str, Any], ...]] = {
    "sd100": (("bed_diameter_sd_m", 1.0e-4),),
    "minliq1e5": (("min_liquid_mass_kg", 1.0e-5),),
    "abs1e9": (("absolute_tolerance", 1.0e-9),),
    "rel1e4": (("relative_tolerance", 1.0e-4),),
}
"""Single changes of the bed N after the diagnosis (section 10 of the design), in the order of
preference: the width of its distribution (changes N only), the unit's ``Min liquid mass`` (a
stabiliser of the drying, 1e-4 kg by default), the absolute and the relative tolerance."""


def variant_runs() -> tuple[ClassifyRun, ...]:
    """N at 1.35 kg/h for 600 s with one change of :data:`VARIANTS` each, four at once."""
    limit = 2.0 * DRY_DURATION_S + 120.0
    return tuple(
        ClassifyRun(
            f"var_N_{key}_135",
            "variants",
            "N",
            1.35,
            DRY_DURATION_S,
            wall_limit_s=limit,
            overrides=fields,
        )
        for key, fields in VARIANTS.items()
    )


def repeat_run(run: ClassifyRun) -> ClassifyRun:
    """A main run that stuck or hit its limit, once more with the next seed."""
    return replace(run, name=f"{run.name}_seed{run.seed + 1}", pool="repeat", seed=run.seed + 1)


# ------------------------------------------------------------------------------- stationarity

WINDOW_S = 3600.0
"""Width of the windows whose means the stationarity criterion compares (one hour: about 18
holds of the excitation, so the means hardly carry it)."""
STEADY_TOLERANCE = 0.005
"""Largest relative change of a window mean against the one before, per hour."""
STEADY_MIN_WINDOWS = 3
"""A quantity counts as stationary only if at least three windows (two changes) lie in the part
that meets the tolerance, i.e. from at least 3 h before the end of the run."""
STEADY_QUANTITIES = ("bed_d10_m", "bed_d50_m", "bed_d90_m", "bed_solids_kg", "product_d50_m")
"""The quantities of the criterion: the three quantiles and the solids mass of the bed and the
median of the product."""


def window_means(
    t: ArrayLike, values: ArrayLike, window_s: float = WINDOW_S
) -> NDArray[np.float64]:
    """Means over ``[k w, (k + 1) w)`` for every complete window of the series."""
    t, values = np.asarray(t, dtype=float), np.asarray(values, dtype=float)
    count = math.floor((t[-1] - t[0]) / window_s + 1e-9)
    out = np.full(count, np.nan)
    for k in range(count):
        inside = (t >= t[0] + k * window_s) & (t < t[0] + (k + 1) * window_s)
        out[k] = values[inside].mean()
    return out


def relative_changes(means: ArrayLike) -> NDArray[np.float64]:
    """Change of each window mean against the one before, relative to the one before."""
    means = np.asarray(means, dtype=float)
    return np.diff(means) / np.abs(means[:-1])


def steady_from(
    means: ArrayLike, tolerance: float = STEADY_TOLERANCE, min_windows: int = STEADY_MIN_WINDOWS
) -> int | None:
    """First window from which every change to the end lies within the tolerance.

    ``None`` if there is none with at least ``min_windows`` windows (or a mean is not finite).
    """
    means = np.asarray(means, dtype=float)
    changes = relative_changes(means)
    for k in range(means.size - min_windows + 1):
        part = changes[k:]
        if np.all(np.isfinite(means[k:])) and np.all(np.abs(part) <= tolerance):
            return k
    return None


def oscillates(means: ArrayLike, tolerance: float = STEADY_TOLERANCE) -> bool:
    """Whether the changes beyond the tolerance change their sign at least twice."""
    changes = relative_changes(means)
    big = changes[np.isfinite(changes) & (np.abs(changes) > tolerance)]
    return bool(np.count_nonzero(np.diff(np.sign(big)) != 0) >= 2)


def stationarity(
    grid: Mapping[str, NDArray[np.float64]],
    quantities: tuple[str, ...] = STEADY_QUANTITIES,
    window_s: float = WINDOW_S,
) -> dict[str, Any]:
    """The criterion per quantity and for the run (all quantities from the same window on)."""
    t = grid["time_s"]
    per: dict[str, Any] = {}
    for name in quantities:
        means = window_means(t, grid[name], window_s)
        first = steady_from(means)
        per[name] = {
            "window_means": [float(v) for v in means],
            "relative_changes": [float(v) for v in relative_changes(means)],
            "steady_from_window": first,
            "steady_from_s": None if first is None else first * window_s,
            "oscillates": oscillates(means),
            "last_change": float(relative_changes(means)[-1]) if means.size > 1 else None,
        }
    firsts = [per[name]["steady_from_window"] for name in quantities]
    overall = None if any(k is None for k in firsts) else max(firsts)
    return {
        "window_s": window_s,
        "tolerance_per_window": STEADY_TOLERANCE,
        "min_windows": STEADY_MIN_WINDOWS,
        "quantities": per,
        "steady_from_s": None if overall is None else overall * window_s,
        "not_steady": [name for name, k in zip(quantities, firsts, strict=True) if k is None],
        "oscillating": [name for name in quantities if per[name]["oscillates"]],
    }


# ------------------------------------------------------------------------------ rate regression

RATE_WINDOW_STEPS = 12
"""Windows of 300 s on the grid of 25 s (Befund 137)."""
RATE_START_S = 1800.0
"""The first 30 min are left out (Befund 137)."""


def window_rates(
    t: ArrayLike,
    series: ArrayLike,
    spray: ArrayLike,
    start_s: float = RATE_START_S,
    end_s: float | None = None,
    window_steps: int = RATE_WINDOW_STEPS,
) -> tuple[NDArray[np.float64], NDArray[np.float64], float, float] | None:
    """Rates of change over windows, the spray rate's window means, first and last time.

    The windows start at the first grid time at or after ``start_s``; the mean of a window takes
    both its end points (Befund 137). ``None`` if fewer than three windows fit.
    """
    t, series, spray = (np.asarray(v, dtype=float) for v in (t, series, spray))
    keep = (t >= start_s) & (t <= (np.inf if end_s is None else end_s))
    t, series, spray = t[keep], series[keep], spray[keep]
    blocks = (t.size - 1) // window_steps if t.size else 0
    if blocks < 3:
        return None
    step = (t[-1] - t[0]) / (t.size - 1)
    rate = np.array(
        [
            (series[(i + 1) * window_steps] - series[i * window_steps]) / (window_steps * step)
            for i in range(blocks)
        ]
    )
    means = np.array(
        [spray[i * window_steps : (i + 1) * window_steps + 1].mean() for i in range(blocks)]
    )
    return rate, means, float(t[0]), float(t[blocks * window_steps])


def _fit(rate: NDArray[np.float64], means: NDArray[np.float64]) -> dict[str, Any] | None:
    if not np.all(np.isfinite(rate)) or np.ptp(rate) == 0.0:
        return None
    design = np.column_stack([np.ones(rate.size), means])
    coefficients, *_ = np.linalg.lstsq(design, rate, rcond=None)
    residual = rate - design @ coefficients
    return {
        "windows": int(rate.size),
        "rate_mean_per_s": float(rate.mean()),
        "rate_sd_per_s": float(rate.std()),
        "intercept_per_s": float(coefficients[0]),
        "slope_per_s_per_kg_per_s": float(coefficients[1]),
        "r2_spray_rate_only": float(1.0 - residual.var() / rate.var()),
    }


def rate_regression(
    t: ArrayLike,
    series: ArrayLike,
    spray: ArrayLike,
    start_s: float = RATE_START_S,
    end_s: float | None = None,
    window_steps: int = RATE_WINDOW_STEPS,
) -> dict[str, Any] | None:
    """Rate of change of a quantity over windows on the spray rate's window means (Befund 137).

    Least squares with an intercept; the share of the variance of the rate that the spray rate
    alone explains (R2), the slope, the mean rate. ``None`` if fewer than three windows or the
    rate does not vary.
    """
    windows = window_rates(t, series, spray, start_s, end_s, window_steps)
    if windows is None:
        return None
    rate, means, first, last = windows
    fit = _fit(rate, means)
    return None if fit is None else {**fit, "from_s": first, "to_s": last}


def pooled_rate_regression(
    runs: Sequence[tuple[ArrayLike, ArrayLike, ArrayLike]],
    start_s: float,
    end_s: float,
    window_steps: int = RATE_WINDOW_STEPS,
) -> dict[str, Any] | None:
    """The regression of :func:`rate_regression` on the windows of several runs at once.

    ``runs``: (time, quantity, spray rate) per run. Pooled over the levels of the main run, the
    spray rate varies by a factor of two (0.9 to 1.89 kg/h) instead of +-5 % within a run, which
    is the span of the excitation of Befund 137 (setting 20 of the design document).
    """
    rates, means = [], []
    for t, series, spray in runs:
        windows = window_rates(t, series, spray, start_s, end_s, window_steps)
        if windows is None:
            return None
        rates.append(windows[0])
        means.append(windows[1])
    fit = _fit(np.concatenate(rates), np.concatenate(means))
    return None if fit is None else {**fit, "from_s": start_s, "to_s": end_s, "runs": len(runs)}


# ------------------------------------------------------------------------- projection and cut

BUDGET_WALL_S = 6.0 * 3600.0
"""Wall time of Dyssol for the whole probe (dry run, probe, main run, repetitions)."""
RESERVE_WALL_S = 1800.0
"""Kept back from the budget for the repetition of runs that stuck."""
CONTENTION_FACTOR = 1.6
"""Wall time of a run among four processes over that of a run alone: 122.8 s / 76.5 s in Befund
137 (docs/56, section 12). Applied to the probe's runs, which ran two at once (conservative)."""
MAX_PROCESSES = 4
MEMORY_SHARE = 0.8
LIMIT_FACTOR = 3.0
"""Wall-time limit of a main run: three times its projected wall time (the cost per process
second may change once a bed reaches the cut), at least 30 min, at most the remaining budget
over the rounds."""
MIN_LIMIT_S = 1800.0


def main_duration(
    probe_wall_per_process_s: float,
    used_wall_s: float,
    peak_bytes: int,
    memory_bytes: int | None,
    duration_s: float = MAIN_DURATION_S,
    runs: int | None = None,
) -> dict[str, Any]:
    """The cut rule, fixed before the main run.

    ``probe_wall_per_process_s``: the largest wall time per process second of the probe runs.
    The main run is projected as ``rounds * CONTENTION_FACTOR * probe_wall_per_process_s * T``
    with ``rounds`` the number of main runs over the number of processes, rounded up (designed:
    six runs, two rounds; after setting 17 three runs, one round).
    If that does not fit into the budget left (``BUDGET_WALL_S - used_wall_s - RESERVE_WALL_S``),
    the process time is cut to the largest whole number of hours that fits, but not below the
    2 h of the probe; if even that does not fit, the main run does not start (``stop``). The
    number of processes is four unless four peaks exceed 80 % of the memory.
    """
    runs = len(MAIN_BEDS) * len(LEVELS_KG_PER_H) if runs is None else runs
    processes = min(MAX_PROCESSES, runs)
    if memory_bytes is not None:
        while processes > 1 and processes * peak_bytes > MEMORY_SHARE * memory_bytes:
            processes -= 1
    rounds = math.ceil(runs / processes)
    remaining = BUDGET_WALL_S - used_wall_s - RESERVE_WALL_S
    per_s = CONTENTION_FACTOR * probe_wall_per_process_s

    def projected(seconds: float) -> float:
        return rounds * per_s * seconds

    chosen = duration_s
    if projected(duration_s) > remaining:
        chosen = 3600.0 * math.floor(remaining / (rounds * per_s) / 3600.0)
    stop = chosen < PROBE_DURATION_S or projected(PROBE_DURATION_S) > remaining
    limit = min(max(LIMIT_FACTOR * per_s * chosen, MIN_LIMIT_S), remaining / rounds)
    return {
        "budget_wall_s": BUDGET_WALL_S,
        "used_wall_s": used_wall_s,
        "reserve_wall_s": RESERVE_WALL_S,
        "remaining_wall_s": remaining,
        "probe_wall_per_process_s": probe_wall_per_process_s,
        "projected_wall_per_process_s": per_s,
        "projected_main_wall_s_at_planned_duration": projected(duration_s),
        "planned_duration_s": duration_s,
        "duration_s": None if stop else chosen,
        "cut": (not stop) and chosen < duration_s,
        "stop": stop,
        "projected_main_wall_s": None if stop else projected(chosen),
        "wall_limit_s": None if stop else limit,
        "processes": processes,
        "runs": runs,
        "rounds": rounds,
        "peak_bytes": peak_bytes,
        "memory_bytes": memory_bytes,
    }
