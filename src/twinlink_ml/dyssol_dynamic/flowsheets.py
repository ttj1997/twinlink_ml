"""``DyssolC`` scripts of the probe: the stock granulator example and a small dryer flowsheet.

Nothing here comes from a plant or a partner model. The granulator script is the example shipped
with Dyssol, with the result path replaced and export keys appended. The dryer flowsheet (two
inlets, the stock unit ``Fluidized bed dryer``, two outlets) uses compounds of the materials
database shipped with Dyssol and dimensions chosen for the probe (:class:`DryerSetup`).

The dryer unit has no unit parameter that takes a time series and no spray inlet: liquid enters
with the wet solids only. The three excited inputs are therefore written as time-dependent feeds
-- temperature and mass flow of the gas inlet, and the liquid mass flow carried by the solids
feed (the dry solids flow stays constant).

``X_eq`` (equilibrium moisture content) is one constant of the unit, not a sorption isotherm: the
value used here is the unit's default and a PLACEHOLDER.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from twinlink_ml.dyssol_dynamic.excitation import Channel, ExcitationPlan

GAS_TEMPERATURE = "gas_temperature_kelvin"
GAS_FLOW = "gas_mass_flow_kg_per_s"
LIQUID_FEED = "liquid_feed_kg_per_s"

DRYER_MODEL = "Fluidized bed dryer"
DRYER_COMPOUNDS = ("Air", "Sand", "H2O", "H2O_gas")
"""Gas, solid, liquid, vapour: names in the materials database shipped with Dyssol."""
DRYER_PHASES = ("solid", "liquid", "gas")
BED_STATE_VARIABLES = ("H_solph", "mdot_sol_prd")

GRANULATOR_STREAMS = ("Suspension", "Nuclei", "Gas", "Product", "Dust")
GRANULATOR_STATE_VARIABLES = ("Mtot", "Atot", "Mout", "Mdust", "G")


def _fmt(value: float) -> str:
    return f"{value:.12g}"


def granulator_stock_script(stock: str, result: Path, export: Path) -> str:
    """The shipped granulator example with its own result path and with export keys.

    Flowsheet, parameters, holdups and solver settings stay as shipped.
    """
    rows = []
    replaced = False
    for line in stock.splitlines():
        if line.startswith("RESULT_FILE"):
            line = f'RESULT_FILE "{result}"'
            replaced = True
        rows.append(line)
    if not replaced:
        raise ValueError("the stock script has no RESULT_FILE line")
    rows += [f'EXPORT_FILE "{export}"', "EXPORT_PRECISION 12"]
    for stream in GRANULATOR_STREAMS:
        rows.append(f'EXPORT_STREAM_MASS "{stream}"')
        rows.append(f'EXPORT_STREAM_PHASES_FRACTIONS "{stream}"')
    rows.append('EXPORT_HOLDUP_MASS "Granulator" "HoldupMaterial"')
    rows.append('EXPORT_HOLDUP_PSD "Granulator" "HoldupMaterial"')
    rows += [f'EXPORT_UNIT_STATE_VARIABLE "Granulator" "{v}"' for v in GRANULATOR_STATE_VARIABLES]
    return "\n".join(rows) + "\n"


@dataclass(frozen=True)
class DryerSetup:
    """Dimensions, constants and initial state of the probe's dryer (chosen for the probe)."""

    diameter_m: float = 0.5
    height_m: float = 1.5
    weir_height_m: float = 0.2
    equilibrium_moisture: float = 0.01
    """``X_eq`` [kg/kg dry]: default of the unit, PLACEHOLDER for a sorption isotherm."""
    critical_moisture: float = 0.2
    drying_exponent: float = 1.2
    dry_solids_kg_per_s: float = 0.02
    solids_feed_kelvin: float = 293.15
    gas_vapour_fraction: float = 0.01
    pressure_pa: float = 101325.0
    bed_mass_kg: float = 36.0
    bed_kelvin: float = 313.15
    bed_liquid_fraction: float = 0.05
    bed_gas_fraction: float = 0.001
    size_edges_m: tuple[float, ...] = (
        0.0,
        0.0002,
        0.0004,
        0.0006,
        0.0008,
        0.001,
        0.0012,
        0.0014,
        0.0016,
        0.0018,
        0.002,
    )
    size_fractions: tuple[float, ...] = (0.0, 0.05, 0.25, 0.4, 0.25, 0.05, 0.0, 0.0, 0.0, 0.0)

    def __post_init__(self) -> None:
        if len(self.size_fractions) != len(self.size_edges_m) - 1:
            raise ValueError("one mass fraction per size class is required")
        if abs(sum(self.size_fractions) - 1.0) > 1e-9:
            raise ValueError("the size fractions must sum to 1")

    @property
    def classes(self) -> int:
        return len(self.size_fractions)


def default_plan(seed: int, duration_s: float) -> ExcitationPlan:
    """The probe's excitation: gas temperature, gas flow and liquid feed, holds of 2 to 10 min."""
    return ExcitationPlan(
        seed=seed,
        duration_s=duration_s,
        hold_min_s=120,
        hold_max_s=600,
        channels=(
            Channel(GAS_TEMPERATURE, 333.15, 373.15),
            Channel(GAS_FLOW, 0.15, 0.25),
            Channel(LIQUID_FEED, 0.001, 0.004),
        ),
    )


def _series(points: Sequence[tuple[float, Sequence[float]]]) -> str:
    return " ".join(f"{_fmt(t)} {' '.join(_fmt(v) for v in values)}" for t, values in points)


def dryer_script(
    setup: DryerSetup,
    plan: ExcitationPlan,
    *,
    compound_keys: Mapping[str, str],
    materials_db: Path,
    models_dir: Path,
    result: Path,
    export: Path,
    save_step_hint_s: float = 0.0,
) -> str:
    """Script of the dryer flowsheet with the excitation written as time-dependent feeds.

    ``compound_keys``: name -> unique key of the materials database (the compound parameters of
    the unit take keys, not names).
    """
    _gas, solid, liquid, vapour = DRYER_COMPOUNDS
    y = setup.gas_vapour_fraction
    fractions = {"SOLID": [0.0, 1.0, 0.0, 0.0], "LIQUID": [0.0, 0.0, 1.0, 0.0]}
    fractions["GAS"] = [1.0 - y, 0.0, 0.0, y]
    dry = setup.dry_solids_kg_per_s
    # Dyssol wants every property of a holdup at every time point of that holdup, so each feed
    # gets one set of time points: the solids feed those of the liquid feed, the gas feed the
    # union of those of its flow and of its temperature.
    liquid_points = plan.points(LIQUID_FEED)
    times = {
        "FeedSolid": [t for t, _ in liquid_points],
        "FeedGas": sorted({t for c in (GAS_FLOW, GAS_TEMPERATURE) for t, _ in plan.points(c)}),
        "Dryer": [0.0],
    }

    def held(unit: str, values: Sequence[float]) -> str:
        return _series([(t, values) for t in times[unit]])

    def channel(name: str) -> str:
        at, levels = zip(*plan.points(name), strict=True)
        values = np.interp(times["FeedGas"], at, levels)
        return _series([(t, [float(v)]) for t, v in zip(times["FeedGas"], values, strict=True)])

    feed_flow = _series([(t, [dry + v]) for t, v in liquid_points])
    feed_phases = _series([(t, [dry / (dry + v), v / (dry + v), 0.0]) for t, v in liquid_points])
    bed_solid = 1.0 - setup.bed_liquid_fraction - setup.bed_gas_fraction
    side = (3.141592653589793 * setup.diameter_m**2 / 4.0) ** 0.5
    rows = [
        "JOB",
        f'RESULT_FILE "{result}"',
        f'MATERIALS_DATABASE "{materials_db}"',
        f'MODELS_PATH "{models_dir}"',
        f"SIMULATION_TIME {_fmt(plan.duration_s)}",
        f"SAVE_TIME_STEP_HINT {_fmt(save_step_hint_s)}",
        "COMPOUNDS " + " ".join(f'"{c}"' for c in DRYER_COMPOUNDS),
        'PHASES "PhaseSol" SOLID "PhaseLiq" LIQUID "PhaseVap" GAS',
        "KEEP_EXISTING_GRIDS_VALUES NO",
        f'DISTRIBUTION_GRID "GLOBAL" SIZE NUMERIC MANUAL DIAMETER {setup.classes} '
        + " ".join(_fmt(v) for v in setup.size_edges_m),
        "KEEP_EXISTING_UNITS NO",
        f'UNIT "Dryer" "{DRYER_MODEL}"',
        'UNIT "FeedSolid" "Inlet flow"',
        'UNIT "FeedGas" "Inlet flow"',
        'UNIT "OutDust" "Outlet flow"',
        'UNIT "OutProduct" "Outlet flow"',
        "KEEP_EXISTING_STREAMS NO",
        'STREAM "Wet" "FeedSolid" "InletMaterial" "Dryer" "External nuclei"',
        'STREAM "Gas" "FeedGas" "InletMaterial" "Dryer" "Fluidization gas"',
        'STREAM "Exhaust" "Dryer" "Dust" "OutDust" "In"',
        'STREAM "Product" "Dryer" "Product" "OutProduct" "In"',
        f'UNIT_PARAMETER "Dryer" "cmp_liq" "{compound_keys[liquid]}"',
        f'UNIT_PARAMETER "Dryer" "cmp_vap" "{compound_keys[vapour]}"',
        'UNIT_PARAMETER "Dryer" "Geometry" 0',
        f'UNIT_PARAMETER "Dryer" "d_dryer" {_fmt(setup.diameter_m)}',
        f'UNIT_PARAMETER "Dryer" "a_dryer" {_fmt(side)}',
        f'UNIT_PARAMETER "Dryer" "b_dryer" {_fmt(side)}',
        f'UNIT_PARAMETER "Dryer" "H_dryer" {_fmt(setup.height_m)}',
        'UNIT_PARAMETER "Dryer" "Outflow type" 0',
        f'UNIT_PARAMETER "Dryer" "H_weir" {_fmt(setup.weir_height_m)}',
        f'UNIT_PARAMETER "Dryer" "X_eq" {_fmt(setup.equilibrium_moisture)}',
        f'UNIT_PARAMETER "Dryer" "X_crit" {_fmt(setup.critical_moisture)}',
        f'UNIT_PARAMETER "Dryer" "n_phi" {_fmt(setup.drying_exponent)}',
        "KEEP_EXISTING_HOLDUPS_VALUES NO",
        f'HOLDUP_OVERALL "FeedSolid" "InputMaterial" MASS_FLOW {feed_flow}',
        'HOLDUP_OVERALL "FeedSolid" "InputMaterial" TEMPERATURE '
        + held("FeedSolid", [setup.solids_feed_kelvin]),
        'HOLDUP_OVERALL "FeedSolid" "InputMaterial" PRESSURE '
        + held("FeedSolid", [setup.pressure_pa]),
        f'HOLDUP_PHASES "FeedSolid" "InputMaterial" {feed_phases}',
        f'HOLDUP_OVERALL "FeedGas" "InputMaterial" MASS_FLOW {channel(GAS_FLOW)}',
        f'HOLDUP_OVERALL "FeedGas" "InputMaterial" TEMPERATURE {channel(GAS_TEMPERATURE)}',
        'HOLDUP_OVERALL "FeedGas" "InputMaterial" PRESSURE ' + held("FeedGas", [setup.pressure_pa]),
        'HOLDUP_PHASES "FeedGas" "InputMaterial" ' + held("FeedGas", [0.0, 0.0, 1.0]),
        f'HOLDUP_OVERALL "Dryer" "Holdup" MASS {_fmt(setup.bed_mass_kg)}',
        f'HOLDUP_OVERALL "Dryer" "Holdup" TEMPERATURE {_fmt(setup.bed_kelvin)}',
        f'HOLDUP_OVERALL "Dryer" "Holdup" PRESSURE {_fmt(setup.pressure_pa)}',
        f'HOLDUP_PHASES "Dryer" "Holdup" 0 {_fmt(bed_solid)} '
        f"{_fmt(setup.bed_liquid_fraction)} {_fmt(setup.bed_gas_fraction)}",
    ]
    for unit, holdup in (
        ("FeedSolid", "InputMaterial"),
        ("FeedGas", "InputMaterial"),
        ("Dryer", "Holdup"),
    ):
        rows += [
            f'HOLDUP_COMPOUNDS "{unit}" "{holdup}" {phase} {held(unit, values)}'
            for phase, values in fractions.items()
        ]
    for unit, holdup in (("FeedSolid", "InputMaterial"), ("Dryer", "Holdup")):
        rows.append(
            f'HOLDUP_DISTRIBUTION "{unit}" "{holdup}" SIZE "{solid}" MASS_FRACTION DIAMETER '
            f"MANUAL {held(unit, setup.size_fractions)}"
        )
    rows += [f'EXPORT_FILE "{export}"', "EXPORT_PRECISION 12"]
    for stream in ("Wet", "Gas", "Product", "Exhaust"):
        rows.append(f'EXPORT_STREAM_OVERALLS "{stream}"')
        rows.append(f'EXPORT_STREAM_PHASES_FRACTIONS "{stream}"')
        rows.append(f'EXPORT_STREAM_COMPOUNDS_FRACTIONS "{stream}"')
    names = [f"m_sol{i}" for i in range(setup.classes)]
    names += [f"m_liq{i}" for i in range(setup.classes)]
    names += list(BED_STATE_VARIABLES)
    rows += [f'EXPORT_UNIT_STATE_VARIABLE "Dryer" "{name}"' for name in names]
    return "\n".join(rows) + "\n"
