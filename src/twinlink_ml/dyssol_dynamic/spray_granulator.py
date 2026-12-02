"""``DyssolC`` script around the stock unit ``Fluidized bed spray granulator``.

Nothing here comes from a plant or a partner model. The unit, its help and the materials database
are the ones shipped with Dyssol 1.6.0; the library of the unit is copy-protected and ships
without source, so port, parameter, holdup and state-variable names were found by trial runs and
from a saved result file (``installation.unit_parameters``). The dimensions are PLACEHOLDERS at
laboratory scale, taken from the placeholder columns of ``docs/02_prozess_setup.md`` where that
document has a value (:class:`SprayGranulatorSetup` names the source of every field).

Flowsheet: four ``Inlet flow`` units (suspension, external nuclei, fluidization gas,
classification gas -- the unit refuses to start with an unconnected port), the granulator, two
``Outlet flow`` units (product; exhaust, which carries the gas and the elutriated solids). The
three excited inputs are time-dependent feeds: temperature and mass flow of the fluidization gas
and the mass flow of the suspension. The nuclei feed follows the solids of the suspension at a
fixed ratio unless :attr:`SprayGranulatorSetup.nuclei_fixed_kg_per_s` is set.

The result file stores the options of ``Granules output``, ``Spray type`` and ``Geometry`` as an
index; which index is which option was read from the behaviour of trial runs
(:data:`DISCHARGE_MODES`, :data:`SPRAY_TYPES`); ``Geometry`` 0 is taken to be the cylinder (the
sides of the rectangular variant are set to the same cross-section, so it does not matter).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import numpy as np

from twinlink_ml.dyssol_dynamic.excitation import Channel, ExcitationPlan
from twinlink_ml.dyssol_dynamic.flowsheets import (
    DRYER_COMPOUNDS,
    DRYER_PHASES,
    GAS_FLOW,
    GAS_TEMPERATURE,
    _fmt,
    _series,
)

SPRAY_RATE = "spray_rate_kg_per_s"
"""Mass flow of the suspension (solids and liquid) [kg/s]."""

SPRAY_MODEL = "Fluidized bed spray granulator"
SPRAY_COMPOUNDS = DRYER_COMPOUNDS
"""Gas, solid, liquid, vapour -- the four compounds of the dryer probe (Befund 135)."""
SPRAY_PHASES = DRYER_PHASES
UNIT = "Granulator"
BED_HOLDUP = "Holdup"
ZONES = ("spz", "drz")
"""Spraying zone and drying zone, as the unit abbreviates them."""
INLET_PORTS = {
    "Spray": "Suspension",
    "Nuclei": "External nuclei",
    "Gas": "Fluidization gas",
    "ClassGas": "Classification gas",
}
OUTLET_PORTS = {"Product": "Product", "Exhaust": "Dust"}
STREAMS = (*INLET_PORTS, *OUTLET_PORTS)
PSD_STREAMS = ("Nuclei", "Product", "Exhaust")
DISCHARGE_MODES = ("bed_height", "const_holdup", "zigzag")
"""Position = value of the unit parameter ``Granules output`` (assumed from the help's order)."""
SPRAY_TYPES = ("top", "bottom")
"""Position = value of the unit parameter ``Spray type``.

Found by behaviour, against the order of the help: with 0 no fluidization gas enters the spraying
zone (the help's top spray, ``psi_flu = 0``), with 1 the gas is split between the zones by
``psi_hld`` (the help's bottom spray).
"""
SCALAR_STATE_VARIABLES = (
    "i_m_sol_spz",
    "i_m_sol_drz",
    "m_gas_spz",
    "m_gas_drz",
    "m_vap_spz",
    "m_vap_drz",
    "mdot_sol_sep",
    "H_solph_spz",
    "H_solph_drz",
    "H_gasph_spz",
    "H_gasph_drz",
)
PLOT_CURVES = (
    ("Temperatures", "T_solph_spz"),
    ("Temperatures", "T_solph_drz"),
    ("Temperatures", "T_gasph_spz"),
    ("Temperatures", "T_gasph_drz"),
    ("Bed height", "bed"),
    ("Bed porosity", "bed"),
    ("Residence times", "bed"),
    ("Cut size in zig-zag", "d_cut_zz"),
    ("Gas velocity in zig-zag", "v_zz"),
    ("Mass flows gas", "flu -> spz"),
    ("Mass flows gas", "flu -> drz"),
)
"""Plot curves of the unit that the script exports (plot name, curve name)."""


def state_variables(classes: int) -> tuple[str, ...]:
    """Names of the exported state variables.

    The scalars and, per zone and size class, the liquid mass [kg] and the mass density of the
    size distribution ``q3`` [1/m] (the unit's holdup ``Holdup`` is exported with its initial
    state only, so the bed's distribution is taken from these).
    """
    liquid = [f"m_liq_{zone}{i}" for zone in ZONES for i in range(classes)]
    density = [f"i_q3_{zone}_i{i}" for zone in ZONES for i in range(classes)]
    return (*SCALAR_STATE_VARIABLES, *liquid, *density)


@dataclass(frozen=True)
class SprayGranulatorSetup:
    """Dimensions, constants and initial state of the probe's spray granulator.

    PLACEHOLDERS throughout. "docs/02" marks a value of the placeholder columns of
    ``docs/02_prozess_setup.md``; "unit default" a value the unit has when the script sets
    nothing; "chosen" a value set for the probe without a source.
    """

    diameter_m: float = 0.15
    """docs/02: cross-section 0.0177 m2 (150 mm) assumed."""
    height_m: float = 0.6
    """Chosen (docs/02 has no chamber height)."""
    spray_type: str = "bottom"
    """Chosen against docs/02 (two-fluid nozzle, top spray). With the unit's top spray no
    fluidization gas passes the spraying zone, and the run is slow at this scale: 150 s of an
    excited plan took 23 s of simulation in a trial run against 3 s with the bottom spray, and
    more with the supplemented materials database (the variant ``var_top_spray`` of the probe
    records it)."""
    discharge: str = "const_holdup"
    bed_height_set_m: float = 0.25
    """Chosen: the bed height the unit reports for the initial bed at the nominal gas flow
    (0.251 m after 120 s in a trial run of the probe)."""
    cut_size_m: float = 7.5e-4
    """docs/02: target grain 750 um."""
    separation_stages: int = 5
    """Unit default (``z``)."""
    zigzag_width_m: float = 0.03
    zigzag_depth_m: float = 0.03
    """Chosen (unit defaults 0.4 m belong to the default granulator of 2 m)."""
    spray_zone_fraction: float = 0.05
    """Unit default (``psi_hld``)."""
    spray_zone_residence_s: float = 10.0
    """Unit default (``tau_spz``)."""
    growth_moment: int = 2
    """Unit default (``k``; 2 is size-independent growth)."""
    overspray: float = 0.0
    """Unit default (``K_os``)."""
    elutriation_share_per_s: float | None = None
    """``a_elu`` [1/s], the share of the bed the unit considers for elutriation (unit default
    1e-05; Befund 137: all of it leaves as dust). ``None``: not written, the default acts."""
    heat_loss_gas_w_per_m2_k: float | None = None
    """``alpha_conv_loss_gasph`` [W/(m2 K)], heat loss of the gas phase through the wall (unit
    default 0). ``None``: not written."""
    ambient_kelvin: float | None = None
    """``T_env`` [K], the temperature the heat loss goes to (unit default 293 K). A constant of
    the unit: it cannot change within a run. ``None``: not written."""
    equilibrium_moisture: float = 0.01
    """Unit default ``X_eq`` [kg/kg dry]; a constant, PLACEHOLDER for a sorption isotherm."""
    critical_moisture: float = 0.2
    drying_exponent: float = 1.2
    relative_tolerance: float = 1e-5
    absolute_tolerance: float = 1e-8
    """Chosen: tolerances of the unit's solver (``Relative tolerance``, ``Absolute tolerance``;
    the unit's default is 0 for both, which a trial run showed to act like 1e-3 and 1e-6). With
    the default a bed at the equilibrium moisture ``X_eq`` -- the normal state at this scale --
    is solved in steps of about 0.1 s: 150 s of process time took 122 s of simulation in a trial
    run, 1.3 s with 1e-4 and 1e-8 (the variant ``var_default_tolerance`` of the probe repeats
    that comparison). The window is narrow: with 1e-4 and 1e-8 an excited run of 2 h did not get
    past 1593.8 s of process time (the same time point printed without end; variant
    ``var_exc_s1_rel_1e4``), with 1e-6 and 1e-9 trial runs crawled again; with the values set
    here two excited runs of 2 h took 46 and 109 s of simulation."""
    min_liquid_mass_kg: float = 1e-4
    """Unit default (``Min liquid mass``): below this liquid mass in a size class of a zone the
    unit scales the evaporation of that class down ("for stability reasons", help)."""
    suspension_solid_fraction: float = 0.30
    """docs/02: nominal solid fraction of the suspension."""
    suspension_kelvin: float = 293.15
    nuclei_per_spray_solids: float = 0.008 / 0.992
    """docs/02: nuclei share 0.008 of the solids leaving (steady diameter 750 um from 150 um)."""
    nuclei_fixed_kg_per_s: float | None = None
    """If set, the nuclei feed is this constant instead of following the suspension."""
    nuclei_diameter_m: float = 1.5e-4
    """docs/02: nuclei 150 um."""
    nuclei_kelvin: float = 293.15
    class_gas_kg_per_s: float = 0.003
    """Chosen: about a tenth of the nominal fluidization gas."""
    class_gas_kelvin: float = 293.15
    gas_vapour_fraction: float = 0.01
    """As in the dryer probe."""
    pressure_pa: float = 101325.0
    bed_solids_kg: float = 2.0
    """docs/02: bed mass 2.0 kg (solids, dry)."""
    bed_kelvin: float = 313.15
    bed_liquid_fraction: float = 0.05
    bed_gas_fraction: float = 0.005
    """Chosen: about the gas the unit holds in the chamber in operation (0.0102 kg in a trial
    run). With 0.001, as in the dryer probe, the first second of process time alone took 1933
    solver steps: the unit fills its gas phase first."""
    bed_mean_diameter_m: float = 4.0e-4
    """docs/02: start bed 400 um."""
    bed_diameter_sd_m: float = 5.0e-5
    """Chosen."""
    classes: int = 30
    size_min_m: float = 1.0e-4
    size_max_m: float = 8.5e-4
    """Chosen: 30 classes of 25 um from 100 to 850 um, the sizes a run of two hours reaches from
    the start bed (a run to the steady state needs a wider grid)."""

    def __post_init__(self) -> None:
        if self.discharge not in DISCHARGE_MODES:
            raise ValueError(f"discharge must be one of {DISCHARGE_MODES}")
        if self.spray_type not in SPRAY_TYPES:
            raise ValueError(f"spray_type must be one of {SPRAY_TYPES}")
        if not 0.0 < self.suspension_solid_fraction < 1.0:
            raise ValueError("the suspension needs solids and liquid")
        if self.bed_liquid_fraction + self.bed_gas_fraction >= 1.0:
            raise ValueError("the bed needs solids")
        if not 0.0 <= self.size_min_m < self.size_max_m:
            raise ValueError("the size grid needs 0 <= size_min_m < size_max_m")
        if not self.size_min_m < self.nuclei_diameter_m < self.size_max_m:
            raise ValueError("the nuclei must lie on the size grid")

    @property
    def size_edges_m(self) -> tuple[float, ...]:
        return tuple(
            float(v) for v in np.linspace(self.size_min_m, self.size_max_m, self.classes + 1)
        )

    @property
    def bed_mass_kg(self) -> float:
        """Total mass of the initial bed that holds :attr:`bed_solids_kg` of solids."""
        return self.bed_solids_kg / (1.0 - self.bed_liquid_fraction - self.bed_gas_fraction)

    @property
    def bed_size_fractions(self) -> tuple[float, ...]:
        """Mass fractions of a normal distribution over the diameter, cut at the grid's ends."""
        edges = np.array(self.size_edges_m)
        scaled = (edges - self.bed_mean_diameter_m) / (self.bed_diameter_sd_m * math.sqrt(2.0))
        cumulative = np.array([0.5 * (1.0 + math.erf(v)) for v in scaled])
        fractions = np.diff(cumulative)
        return tuple(float(v) for v in fractions / fractions.sum())

    @property
    def nuclei_size_fractions(self) -> tuple[float, ...]:
        """All nuclei in the class that holds their diameter (split evenly on a class edge)."""
        edges = np.array(self.size_edges_m)
        fractions = np.zeros(self.classes)
        on_edge = np.nonzero(np.isclose(edges, self.nuclei_diameter_m, rtol=0.0, atol=1e-12))[0]
        if on_edge.size:
            fractions[on_edge[0] - 1] = fractions[on_edge[0]] = 0.5
        else:
            fractions[int(np.searchsorted(edges, self.nuclei_diameter_m)) - 1] = 1.0
        return tuple(float(v) for v in fractions)

    @property
    def suspension_size_fractions(self) -> tuple[float, ...]:
        """The suspended solids sit in the finest class (the unit layers them, whatever it is)."""
        return (1.0, *([0.0] * (self.classes - 1)))

    def nuclei_flow(self, spray_kg_per_s: float) -> float:
        """Nuclei feed [kg/s] that belongs to a suspension flow."""
        if self.nuclei_fixed_kg_per_s is not None:
            return self.nuclei_fixed_kg_per_s
        return self.nuclei_per_spray_solids * self.suspension_solid_fraction * spray_kg_per_s

    def with_initial_state(
        self, bed_kelvin: float, bed_liquid_fraction: float, bed_mean_diameter_m: float
    ) -> SprayGranulatorSetup:
        """Another initial state of the bed with the same mass of solids."""
        from dataclasses import replace

        return replace(
            self,
            bed_kelvin=bed_kelvin,
            bed_liquid_fraction=bed_liquid_fraction,
            bed_mean_diameter_m=bed_mean_diameter_m,
        )


@dataclass(frozen=True)
class FeedDrift:
    """Compositions of two feeds that change within a run.

    Each series is a tuple of (time [s], value) points, the first at 0; Dyssol interpolates
    linearly between the time points of a feed, and the value of the last point is held after
    it. An empty series leaves the constant of :class:`SprayGranulatorSetup` in place.
    """

    gas_vapour_fraction: tuple[tuple[float, float], ...] = ()
    """Vapour mass fraction of the fluidization gas."""
    suspension_solid_fraction: tuple[tuple[float, float], ...] = ()
    """Solid mass fraction of the suspension (its mass flow stays the planned one)."""

    def __post_init__(self) -> None:
        for name in ("gas_vapour_fraction", "suspension_solid_fraction"):
            series = getattr(self, name)
            if not series:
                continue
            times = [t for t, _ in series]
            if times[0] != 0.0 or any(b <= a for a, b in pairwise(times)):
                raise ValueError(f"{name}: times must start at 0 and increase")
            if not all(0.0 < v < 1.0 for _, v in series):
                raise ValueError(f"{name}: a mass fraction must lie between 0 and 1")

    def at(self, name: str, times: Sequence[float]) -> list[float]:
        """Value of a series at the given times as Dyssol interpolates its points."""
        at, values = zip(*getattr(self, name), strict=True)
        return [float(v) for v in np.interp(np.asarray(times, dtype=float), at, values)]


def _with_drift_times(
    times: Sequence[float], series: Sequence[tuple[float, float]], duration_s: float
) -> list[float]:
    """Time points of a feed with those of a drifting composition, up to the end of the run."""
    return sorted({*times, *(t for t, _ in series if t < duration_s), float(duration_s)})


SPRAY_BOUNDS = {
    GAS_TEMPERATURE: (343.15, 373.15),
    GAS_FLOW: (0.026, 0.040),
    SPRAY_RATE: (0.9 / 3600.0, 1.8 / 3600.0),
}
"""Bounds of the excited inputs (PLACEHOLDERS).

Gas temperature 70 to 100 degC (docs/02: 60 to 120 degC; the upper end here is the last
temperature of the air viscosity table of the materials database). Gas mass flow: about 1.3 to
2.1 m/s in the 150 mm chamber at bed conditions (docs/02: 0.8 to 2.5 m/s, laboratory 1.26 to
1.88 m/s). Spray rate 0.9 to 1.8 kg/h (docs/02: 0.4 to 3.0 kg/h; the upper end is that of the
main band of Befund 126, 1.2 to 1.8 kg/h).

The lower ends of gas temperature and gas flow and the upper end of the spray rate are set so
that the water sprayed stays below the adiabatic drying capacity of the gas in the worst corner
(rough estimate: 0.026 kg/s from 70 degC take up about 4.4e-4 kg/s, the spray brings at most
3.5e-4 kg/s). Beyond it the unit all but stalls: a trial run at 60 degC with 2.4 kg/h reached
48 s of process time in 7 min.
"""
SPRAY_NOMINAL = {GAS_TEMPERATURE: 363.15, GAS_FLOW: 0.031, SPRAY_RATE: 1.5 / 3600.0}
"""Operating point of docs/02: 90 degC, 1.6 m/s (as a mass flow at bed conditions), 1.5 kg/h."""


def spray_plan(seed: int, duration_s: float, edge_s: float = 5.0) -> ExcitationPlan:
    """Excitation of gas temperature, gas flow and spray rate: holds of 2 to 10 min, ramps."""
    return ExcitationPlan(
        seed=seed,
        duration_s=duration_s,
        hold_min_s=120,
        hold_max_s=600,
        channels=tuple(Channel(name, low, high) for name, (low, high) in SPRAY_BOUNDS.items()),
        edge_s=edge_s,
    )


def constant_plan(duration_s: float, levels: Mapping[str, float] | None = None) -> ExcitationPlan:
    """A plan that holds every input at one level (default: the nominal point) for the run."""
    chosen = {**SPRAY_NOMINAL, **(levels or {})}
    if set(chosen) != set(SPRAY_NOMINAL):
        raise ValueError(f"levels must name some of {sorted(SPRAY_NOMINAL)}")
    hold = math.ceil(duration_s)
    return ExcitationPlan(
        seed=0,
        duration_s=duration_s,
        hold_min_s=hold,
        hold_max_s=hold,
        channels=tuple(Channel(name, chosen[name], chosen[name]) for name in SPRAY_NOMINAL),
        edge_s=min(1.0, 0.5 * hold),
    )


def spray_granulator_script(
    setup: SprayGranulatorSetup,
    plan: ExcitationPlan,
    *,
    compound_keys: Mapping[str, str],
    materials_db: Path,
    models_dir: Path,
    result: Path,
    export: Path,
    drift: FeedDrift | None = None,
) -> str:
    """Script of the spray granulator flowsheet with the plan written as time-dependent feeds.

    ``compound_keys``: name -> unique key of the materials database (the compound parameters of
    the unit take keys, not names). Every property of a feed is written on all time points of that
    feed (Dyssol wants it so, Befund 135). ``drift``: compositions of the fluidization gas and of
    the suspension that change within the run; their time points join those of the feed, and the
    nuclei feed keeps following the planned suspension flow at the nominal solid fraction.
    """
    _gas, solid, liquid, vapour = SPRAY_COMPOUNDS
    y = setup.gas_vapour_fraction
    fractions = {"SOLID": [0.0, 1.0, 0.0, 0.0], "LIQUID": [0.0, 0.0, 1.0, 0.0]}
    fractions["GAS"] = [1.0 - y, 0.0, 0.0, y]
    spray_points = plan.points(SPRAY_RATE)
    vapour_drift = drift.gas_vapour_fraction if drift is not None else ()
    solid_drift = drift.suspension_solid_fraction if drift is not None else ()
    times = {
        "FeedSpray": [t for t, _ in spray_points],
        "FeedNuclei": [t for t, _ in spray_points],
        "FeedGas": sorted({t for c in (GAS_FLOW, GAS_TEMPERATURE) for t, _ in plan.points(c)}),
        "FeedClassGas": [0.0],
        UNIT: [0.0],
    }
    if solid_drift:
        times["FeedSpray"] = _with_drift_times(times["FeedSpray"], solid_drift, plan.duration_s)
    if vapour_drift:
        times["FeedGas"] = _with_drift_times(times["FeedGas"], vapour_drift, plan.duration_s)
    feeds = {
        "FeedSpray": "Spray",
        "FeedNuclei": "Nuclei",
        "FeedGas": "Gas",
        "FeedClassGas": "ClassGas",
    }

    def held(unit: str, values: Sequence[float]) -> str:
        return _series([(t, values) for t in times[unit]])

    def gas_channel(name: str) -> str:
        values = plan.applied(name, np.array(times["FeedGas"]))
        return _series([(t, [float(v)]) for t, v in zip(times["FeedGas"], values, strict=True)])

    def phase_series(unit: str) -> str:
        if unit == "FeedSpray" and drift is not None and solid_drift:
            values = drift.at("suspension_solid_fraction", times[unit])
            return _series(
                [(t, [v, 1.0 - v, 0.0]) for t, v in zip(times[unit], values, strict=True)]
            )
        return held(unit, phases[unit])

    def compound_series(unit: str, phase: str, constant: Sequence[float]) -> str:
        if unit == "FeedGas" and phase == "GAS" and drift is not None and vapour_drift:
            values = drift.at("gas_vapour_fraction", times[unit])
            return _series(
                [(t, [1.0 - v, 0.0, 0.0, v]) for t, v in zip(times[unit], values, strict=True)]
            )
        return held(unit, constant)

    if solid_drift:
        # the planned mass flow on the joined time points (the same piecewise linear function)
        applied = plan.applied(SPRAY_RATE, np.array(times["FeedSpray"]))
        spray_flow = [(t, float(v)) for t, v in zip(times["FeedSpray"], applied, strict=True)]
    else:
        spray_flow = spray_points
    w = setup.suspension_solid_fraction
    side = math.sqrt(math.pi * setup.diameter_m**2 / 4.0)
    bed_solid = 1.0 - setup.bed_liquid_fraction - setup.bed_gas_fraction
    parameters: list[tuple[str, str]] = [
        ("cmp_liq", f'"{compound_keys[liquid]}"'),
        ("cmp_vap", f'"{compound_keys[vapour]}"'),
        ("Geometry", "0"),
        ("d_gran", _fmt(setup.diameter_m)),
        ("a_gran", _fmt(side)),
        ("b_gran", _fmt(side)),
        ("H_gran", _fmt(setup.height_m)),
        ("Spray type", str(SPRAY_TYPES.index(setup.spray_type))),
        ("psi_hld", _fmt(setup.spray_zone_fraction)),
        ("tau_spz", _fmt(setup.spray_zone_residence_s)),
        ("k", str(setup.growth_moment)),
        ("K_os", _fmt(setup.overspray)),
        ("Granules output", str(DISCHARGE_MODES.index(setup.discharge))),
        ("h_bed_set", _fmt(setup.bed_height_set_m)),
        ("d_cut ", _fmt(setup.cut_size_m)),  # the unit's name ends with a blank
        ("z", str(setup.separation_stages)),
        ("b_zz", _fmt(setup.zigzag_width_m)),
        ("d_zz", _fmt(setup.zigzag_depth_m)),
        ("X_eq", _fmt(setup.equilibrium_moisture)),
        ("X_crit", _fmt(setup.critical_moisture)),
        ("n_phi", _fmt(setup.drying_exponent)),
        ("Min liquid mass", _fmt(setup.min_liquid_mass_kg)),
        ("Relative tolerance", _fmt(setup.relative_tolerance)),
        ("Absolute tolerance", _fmt(setup.absolute_tolerance)),
    ]
    for name, value in (
        ("a_elu", setup.elutriation_share_per_s),
        ("alpha_conv_loss_gasph", setup.heat_loss_gas_w_per_m2_k),
        ("T_env", setup.ambient_kelvin),
    ):
        if value is not None:
            parameters.append((name, _fmt(value)))
    rows = [
        "JOB",
        f'RESULT_FILE "{result}"',
        f'MATERIALS_DATABASE "{materials_db}"',
        f'MODELS_PATH "{models_dir}"',
        f"SIMULATION_TIME {_fmt(plan.duration_s)}",
        "SAVE_TIME_STEP_HINT 0",
        "COMPOUNDS " + " ".join(f'"{c}"' for c in SPRAY_COMPOUNDS),
        'PHASES "PhaseSol" SOLID "PhaseLiq" LIQUID "PhaseVap" GAS',
        "KEEP_EXISTING_GRIDS_VALUES NO",
        f'DISTRIBUTION_GRID "GLOBAL" SIZE NUMERIC MANUAL DIAMETER {setup.classes} '
        + " ".join(_fmt(v) for v in setup.size_edges_m),
        "KEEP_EXISTING_UNITS NO",
        f'UNIT "{UNIT}" "{SPRAY_MODEL}"',
        *[f'UNIT "{feed}" "Inlet flow"' for feed in feeds],
        *[f'UNIT "Out{stream}" "Outlet flow"' for stream in OUTLET_PORTS],
        "KEEP_EXISTING_STREAMS NO",
        *[
            f'STREAM "{stream}" "{feed}" "InletMaterial" "{UNIT}" "{INLET_PORTS[stream]}"'
            for feed, stream in feeds.items()
        ],
        *[
            f'STREAM "{stream}" "{UNIT}" "{port}" "Out{stream}" "In"'
            for stream, port in OUTLET_PORTS.items()
        ],
        *[f'UNIT_PARAMETER "{UNIT}" "{name}" {value}' for name, value in parameters],
        "KEEP_EXISTING_HOLDUPS_VALUES NO",
        'HOLDUP_OVERALL "FeedSpray" "InputMaterial" MASS_FLOW '
        + _series([(t, [v]) for t, v in spray_flow]),
        'HOLDUP_OVERALL "FeedNuclei" "InputMaterial" MASS_FLOW '
        + _series([(t, [setup.nuclei_flow(v)]) for t, v in spray_points]),
        f'HOLDUP_OVERALL "FeedGas" "InputMaterial" MASS_FLOW {gas_channel(GAS_FLOW)}',
        f'HOLDUP_OVERALL "FeedGas" "InputMaterial" TEMPERATURE {gas_channel(GAS_TEMPERATURE)}',
        f'HOLDUP_OVERALL "FeedClassGas" "InputMaterial" MASS_FLOW {_fmt(setup.class_gas_kg_per_s)}',
        f'HOLDUP_OVERALL "{UNIT}" "{BED_HOLDUP}" MASS {_fmt(setup.bed_mass_kg)}',
        f'HOLDUP_OVERALL "{UNIT}" "{BED_HOLDUP}" TEMPERATURE {_fmt(setup.bed_kelvin)}',
    ]
    for feed, kelvin in (
        ("FeedSpray", setup.suspension_kelvin),
        ("FeedNuclei", setup.nuclei_kelvin),
        ("FeedClassGas", setup.class_gas_kelvin),
    ):
        rows.append(f'HOLDUP_OVERALL "{feed}" "InputMaterial" TEMPERATURE ' + held(feed, [kelvin]))
    holdups = [(feed, "InputMaterial") for feed in feeds] + [(UNIT, BED_HOLDUP)]
    phases = {
        "FeedSpray": [w, 1.0 - w, 0.0],
        "FeedNuclei": [1.0, 0.0, 0.0],
        "FeedGas": [0.0, 0.0, 1.0],
        "FeedClassGas": [0.0, 0.0, 1.0],
        UNIT: [bed_solid, setup.bed_liquid_fraction, setup.bed_gas_fraction],
    }
    sizes = {
        "FeedSpray": setup.suspension_size_fractions,
        "FeedNuclei": setup.nuclei_size_fractions,
        UNIT: setup.bed_size_fractions,
    }
    for unit, holdup in holdups:
        rows.append(
            f'HOLDUP_OVERALL "{unit}" "{holdup}" PRESSURE ' + held(unit, [setup.pressure_pa])
        )
        rows.append(f'HOLDUP_PHASES "{unit}" "{holdup}" ' + phase_series(unit))
        rows += [
            f'HOLDUP_COMPOUNDS "{unit}" "{holdup}" {phase} {compound_series(unit, phase, values)}'
            for phase, values in fractions.items()
        ]
        if unit in sizes:
            rows.append(
                f'HOLDUP_DISTRIBUTION "{unit}" "{holdup}" SIZE "{solid}" MASS_FRACTION DIAMETER '
                f"MANUAL {held(unit, sizes[unit])}"
            )
    rows += [f'EXPORT_FILE "{export}"', "EXPORT_PRECISION 12"]
    for stream in STREAMS:
        rows.append(f'EXPORT_STREAM_OVERALLS "{stream}"')
        rows.append(f'EXPORT_STREAM_PHASES_FRACTIONS "{stream}"')
        rows.append(f'EXPORT_STREAM_COMPOUNDS_FRACTIONS "{stream}"')
    rows += [f'EXPORT_STREAM_PSD "{stream}"' for stream in PSD_STREAMS]
    rows += [
        f'EXPORT_HOLDUP_OVERALLS "{UNIT}" "{BED_HOLDUP}"',
        f'EXPORT_HOLDUP_PHASES_FRACTIONS "{UNIT}" "{BED_HOLDUP}"',
        f'EXPORT_HOLDUP_PSD "{UNIT}" "{BED_HOLDUP}"',
    ]
    rows += [
        f'EXPORT_UNIT_STATE_VARIABLE "{UNIT}" "{name}"' for name in state_variables(setup.classes)
    ]
    rows += [f'EXPORT_UNIT_PLOT "{UNIT}" "{plot}" "{curve}"' for plot, curve in PLOT_CURVES]
    return "\n".join(rows) + "\n"
