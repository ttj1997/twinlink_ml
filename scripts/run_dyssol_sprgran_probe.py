"""Probe of the stock unit "Fluidized bed spray granulator" of Dyssol as a data source.

No study, no pre-registered reading, no training. Package ``twinlink_ml.dyssol_dynamic`` (module
``spray_granulator``); the chain of the probe of Befund 135 (``run_dyssol_dynamic_probe.py``:
script, run, export, fixed grid, balances) is imported and extended, not copied. Nothing here
comes from a plant or a partner model: unit, help and materials database are the ones shipped
with Dyssol, the dimensions are placeholders at laboratory scale (``SprayGranulatorSetup``).

Stages
------
``--stage database``
    Writes the supplemented copy of the materials database into the output folder (the installed
    file is never written) and records what was replaced (``MATERIAL_SUPPLEMENTS``).
``--stage inventory``
    One short run at the nominal point; ports, parameters, holdups, state variables and plots of
    the unit are read from the result file Dyssol saved. The result file is deleted afterwards.
``--stage runs --group <g> [<g> ...] [--workers n] [--resume] [--dry-seconds s]``
    The runs of the named groups of ``PROGRAMME`` in one pool (the runs are the units of this
    stage; one ``DyssolC`` process per run, at most ``--workers`` at once). ``--dry-seconds``
    cuts every run to that process time (the dry run over all units before the main run). Per run: time, messages of Dyssol, behaviour
    at the ramps, mass and heat balance, size distribution, error of the model grid; the 1 s and
    the 25 s grid are kept. A finished run is written at once, ``--resume`` skips it, a failing
    run is recorded and does not stop the others. The result file (``.dflw``) is deleted after
    its size is recorded; the export is kept gzipped.
``--stage pack [--dry-name <folder>]``
    No Dyssol run. Collects the records of all groups found in the output folder into
    ``artifacts/runs/<artifact>.json`` and adds what needs several runs: start-up from pairs of
    initial states, response of the size distribution to the inputs, the throughput table, the
    projection for 32 and 64 runs, digests and sizes of the kept files.

Output of the stages before ``pack``: ``$TWINLINK_RUNS_DIR/<name>/`` (default
``C:/twinlink_runs/<branch>/<name>/``), never overwritten. Clean tree required; start with
``tools/run_here.sh scripts/run_dyssol_sprgran_probe.py ...``. No Python file may lie in a run
folder: DyssolC imports every ``.py`` it finds next to the script it runs.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
import threading
import time
import traceback
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "verify"))
sys.path.insert(0, str(ROOT / "scripts"))

import run_dyssol_dynamic_probe as chain  # noqa: E402
from _common import (  # noqa: E402
    NO_HEAT_NETWORK,
    RUNS_DIR,
    provenance,
    require_clean_tree,
    write_artifact,
)

from twinlink_ml.dyssol_dynamic.excitation import ExcitationPlan  # noqa: E402
from twinlink_ml.dyssol_dynamic.export import (  # noqa: E402
    Series,
    grid_error,
    integrate,
    parse_export,
    psd_quantiles,
    sauter_diameter,
    uniform_grid,
)
from twinlink_ml.dyssol_dynamic.flowsheets import GAS_FLOW, GAS_TEMPERATURE  # noqa: E402
from twinlink_ml.dyssol_dynamic.installation import (  # noqa: E402
    database_entries,
    replace_dependent_property,
    unit_inventory,
    unit_parameters,
)
from twinlink_ml.dyssol_dynamic.runner import TIMEOUT_RETURNCODE, run_script  # noqa: E402
from twinlink_ml.dyssol_dynamic.spray_granulator import (  # noqa: E402
    SPRAY_COMPOUNDS,
    SPRAY_NOMINAL,
    SPRAY_RATE,
    STREAMS,
    ZONES,
    SprayGranulatorSetup,
    constant_plan,
    spray_granulator_script,
    spray_plan,
)
from twinlink_ml.dyssol_steady.materials import (  # noqa: E402
    DEFAULT_MOLAR_MASS,
    compound_names,
    sha256_of,
)

MODEL_GRID_STEP_S = chain.MODEL_GRID_STEP_S
FINE_GRID_STEP_S = 1.0
PROJECTED_RUNS = (32, 64)
REFERENCE_KELVIN = 298.15
"""``T0`` of the unit (parameter default): reference of its enthalpies."""
SETTLE_S = chain.SETTLE_S
SUPPLEMENTED_DB = "Materials_supplemented.dmdb"
KEPT_FILES = ("script.txt", "dyssol.log", "export.txt.gz", "grid_1s.npz", "grid_25s.npz")

VAPOUR_VISCOSITY_LINE = (
    "27 226 0 273.15 473.15 1000 1e+09 273.15 9.22e-06 298.15 9.87e-06 323.15 1.062e-05 "
    "348.15 1.139e-05 373.15 1.227e-05 423.15 1.418e-05 473.15 1.618e-05 "
    "\t$ Dynamic Viscosity [Pa s]; List of T-values (PLACEHOLDER, supplemented for the probe)"
)
MATERIAL_SUPPLEMENTS = (("H2O_gas", 226, VAPOUR_VISCOSITY_LINE),)
"""Compound, property number and new line of every deviation from the shipped database.

The unit asks for a temperature-dependent viscosity of the gas compounds. The shipped database
gives the vapour one constant, 9.6e-08 Pa s, two orders of magnitude below water vapour (open
point 2 of Befund 135). The table above (9.2e-06 Pa s at 0 degC to 1.6e-05 Pa s at 200 degC) is of
the size found in steam tables; it was written down without a source at hand and is a
PLACEHOLDER.
"""

INITIAL_STATES = {
    "A": (313.15, 0.05, 4.0e-4),
    "B": (333.15, 0.01, 4.0e-4),
    "C": (313.15, 0.05, 4.5e-4),
}
"""Bed temperature [K], liquid fraction and mean diameter [m]; all with the same solids mass.

A and B are the two states of the start-up rule of the learning-curve study on the dryer (docs/55,
section 3); C differs from A in the size distribution only.
"""


@dataclass(frozen=True)
class RunSpec:
    """One run of the probe."""

    name: str
    group: str
    discharge: str
    seed: int | None
    """Seed of the excitation plan; ``None`` holds the inputs constant."""
    duration_s: float
    initial: str = "A"
    levels: tuple[tuple[str, float], ...] = ()
    """Constant runs: inputs that differ from the nominal point."""
    overrides: tuple[tuple[str, Any], ...] = ()
    """Fields of ``SprayGranulatorSetup`` that differ from ``BASE_SETUP``."""
    database: str = "supplemented"
    wall_limit_s: float | None = None
    """Wall time after which the run is stopped; ``None``: :func:`wall_limit`."""

    def setup(self) -> SprayGranulatorSetup:
        setup = replace(BASE_SETUP, discharge=self.discharge, **dict(self.overrides))
        return setup.with_initial_state(*INITIAL_STATES[self.initial])

    def plan(self) -> ExcitationPlan:
        if self.seed is None:
            return constant_plan(self.duration_s, dict(self.levels))
        return spray_plan(self.seed, self.duration_s)


BASE_SETUP = SprayGranulatorSetup()
TWO_HOURS = 7200.0
KG_PER_H = 1.0 / 3600.0

ZIGZAG = (("class_gas_kg_per_s", 1.34e-4),)
"""Classification gas of the zig-zag mode: in a trial run with 0.003 kg/s the unit reported a
cut size of 8.4 m; the unit's cut size goes with the third power of the gas velocity in the
channel, which gives about 750 um at this flow."""
MODES = {"ch": ("const_holdup", ()), "bh": ("bed_height", ()), "zz": ("zigzag", ZIGZAG)}
"""Short name -> discharge mode and the setup fields that go with it."""
WIDE_GRID = (("classes", 80), ("size_max_m", 4.1e-3), ("relative_tolerance", 1e-4))
"""Runs to the steady state: 80 size classes of 50 um from 100 um to 4.1 mm, and a relative
tolerance of 1e-4. With the base tolerance of 1e-5 the constant run of 2 h of the main run took
289 s of simulation (the excited ones 47 to 112 s), which puts 100000 s out of reach; trial runs
at constant inputs with 1e-4 ended with steps of 20 s."""
STEADY_WALL_LIMIT_S = 1800.0
STEADY_SECONDS = 100000.0
"""About six times the residence time of the solids at the nominal point (2 kg over 1.26e-4
kg/s = 4.4 h)."""
SLOW = {"relative_tolerance": 0.0, "absolute_tolerance": 0.0}


def _programme() -> tuple[RunSpec, ...]:
    def spray(kg_per_h: float) -> tuple[tuple[str, float], ...]:
        return ((SPRAY_RATE, kg_per_h * KG_PER_H),)

    runs = [
        # cost: one excited run of 2 h by itself, then the same run four times at once
        RunSpec("alone_s1", "alone", "const_holdup", 1, TWO_HOURS),
        *(RunSpec(f"four_s1_{c}", "timing4", "const_holdup", 1, TWO_HOURS) for c in "abcd"),
    ]
    for short, (mode, extra) in MODES.items():
        # three excited plans of 2 h per discharge mode
        runs += [
            RunSpec(f"exc_{short}_s{seed}", "excited", mode, seed, TWO_HOURS, overrides=extra)
            for seed in (1, 2, 3)
        ]
        # constant inputs from initial states of the same solids mass (start-up, docs/55)
        runs += [
            RunSpec(
                f"con_{short}_{state}", "constant", mode, None, TWO_HOURS, state, overrides=extra
            )
            for state in ("A", "B", "C")
        ]
        # throughput at the same solids fed as 1.2 kg/h over 7200 s (1.5 kg/h: con_*_A at 5760 s)
        runs += [
            RunSpec(f"thr_{short}_12", "throughput", mode, None, 7200.0, "A", spray(1.2), extra),
            RunSpec(f"thr_{short}_18", "throughput", mode, None, 4800.0, "A", spray(1.8), extra),
        ]
        # throughput to the steady state on the wide grid
        runs += [
            RunSpec(
                f"std_{short}_{round(10 * rate)}",
                "steady",
                mode,
                None,
                STEADY_SECONDS,
                "A",
                spray(rate),
                (*extra, *WIDE_GRID),
                wall_limit_s=STEADY_WALL_LIMIT_S,
            )
            for rate in (1.2, 1.5, 1.8)
        ]
    # the nuclei feed held at its nominal value instead of following the suspension
    fixed = (("nuclei_fixed_kg_per_s", BASE_SETUP.nuclei_flow(SPRAY_NOMINAL[SPRAY_RATE])),)
    runs += [
        RunSpec(
            f"std_ch_{round(10 * rate)}_nuclei_fixed",
            "steady",
            "const_holdup",
            None,
            STEADY_SECONDS,
            "A",
            spray(rate),
            (*fixed, *WIDE_GRID),
            wall_limit_s=STEADY_WALL_LIMIT_S,
        )
        for rate in (1.2, 1.8)
    ]

    def variant(name: str, seconds: float = TWO_HOURS, **fields: Any) -> RunSpec:
        own = ("initial", "levels", "database", "wall_limit_s")
        known = {k: fields.pop(k) for k in own if k in fields}
        return RunSpec(
            f"var_{name}",
            "variants",
            "const_holdup",
            None,
            seconds,
            **known,
            overrides=tuple(fields.items()),
        )

    # variants at constant nominal inputs (const holdup), one change each
    runs += [
        variant("stock_db", database="stock"),
        variant("10_classes", classes=10),
        variant("15_classes", classes=15),
        variant("60_classes", classes=60),
        variant("top_spray", wall_limit_s=900.0, spray_type="top"),
        variant("psi_020", spray_zone_fraction=0.2),
        variant("nphi_10", drying_exponent=1.0),
        # the unit's default tolerances, from a bed at the equilibrium moisture (state B)
        variant("default_tolerance", 150.0, wall_limit_s=600.0, initial="B", **SLOW),
        # the initial gas content of the dryer probe (0.001)
        variant("gas_start", 25.0, wall_limit_s=600.0, bed_gas_fraction=0.001),
        # more water than the gas can take up
        variant(
            "overload",
            600.0,
            wall_limit_s=600.0,
            levels=((GAS_TEMPERATURE, 333.15), (SPRAY_RATE, 2.4 * KG_PER_H)),
        ),
    ]
    # the excited run that did not get past 1593.8 s with a relative tolerance of 1e-4
    runs.append(
        RunSpec(
            "var_exc_s1_rel_1e4",
            "variants",
            "const_holdup",
            1,
            TWO_HOURS,
            overrides=(("relative_tolerance", 1e-4),),
            wall_limit_s=300.0,
        )
    )
    return tuple(runs)


PROGRAMME: tuple[RunSpec, ...] = _programme()
"""The runs of the probe.

The first version of the programme was cut hard before any main run, because a run of 2 h took
more than an hour (dry runs ``probe_v1_dry`` and ``probe_v2_dry`` at the unit's default
tolerances). With the tolerances of ``SprayGranulatorSetup`` a run of 2 h is a matter of
seconds, and the cuts were taken back: all three discharge modes, three initial states, the cost
of a run of 2 h measured directly, and the throughput comparison also to the steady state."""


# ------------------------------------------------------------------------------------- utilities


DEFAULT_WALL_LIMIT_S = 1800.0
MAX_ATTEMPTS = 4
START_LIMIT_S = 120.0
"""A start of ``DyssolC`` that has not begun its job after this wall time is stopped, and the
stage starts nothing more (instruction of the project lead of 2026-12-02: the licence warning of
Dyssol can wait for a click in a dialog window, and every start waits with it)."""
RETRY_STOPPED: set[str] = set()
"""Names of runs whose record says "stopped at the wall-time limit" and that are to be run again
(``--retry-stopped``); the earlier record is kept as ``<name>.stopped_<k>.json``."""
HALT = threading.Event()
"""Set when a start hung: the runs still waiting in the pool are not started."""


def require_dyssol_start() -> None:
    """One ``DyssolC --version`` before a stage; the stage does not begin if it hangs."""
    try:
        subprocess.run(
            [str(chain.EXECUTABLE), "--version"],
            capture_output=True,
            check=False,
            timeout=START_LIMIT_S,
        )
    except subprocess.TimeoutExpired:
        raise SystemExit(
            f"DyssolC --version did not answer within {START_LIMIT_S:g} s -- nothing started"
        ) from None


def wall_limit(spec: RunSpec) -> float:
    """Wall time [s] after which a run is stopped: its own limit, else half an hour.

    (A quarter of an hour up to the third stage of the main run, where a constant run of 2 h
    that was still advancing was stopped 181 s of process time before its end.) A run of the
    probe takes seconds to some minutes of simulation. Two things were seen to hold
    a process far longer (dry run ``probe_v4_dry``): the solver of the unit not getting past a
    time point (the same process time printed without end), and the start of ``DyssolC``
    waiting for minutes before any simulation (the libraries of the unit are licence-protected;
    the licence is checked at every start).
    """
    return DEFAULT_WALL_LIMIT_S if spec.wall_limit_s is None else spec.wall_limit_s


def never_started(record: dict[str, Any]) -> bool:
    """True for a run that was stopped at its wall-time limit before Dyssol simulated anything."""
    run = record.get("run", {})
    return bool(run.get("stopped_at_wall_limit")) and run.get("last_logged_process_s") is None


def last_logged_time(log: str) -> float | None:
    """Last process time [s] Dyssol printed for the granulator (its output is buffered, so the
    time a stopped run really reached can be later)."""
    times = re.findall(r"^\s*([0-9.]+) \[s\]\s*$", log, flags=re.MULTILINE)
    return float(times[-1]) if times else None


def output_dir(name: str) -> Path:
    return chain.runs_dir() / name


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def database_path(out: Path, which: str) -> Path:
    if which == "stock":
        return chain.MATERIALS_DB
    if which == "supplemented":
        return out / SUPPLEMENTED_DB
    raise ValueError(f"unknown database {which!r}")


def thermal_constants(database: Path) -> dict[str, float]:
    """Heat capacities [J/(kg K)] and heat of vaporization [J/kg] as the unit reads them.

    Constant heat capacities (``27 207 2 ...``); the heat of vaporization of the vapour is its
    molar value over its molar mass, with Dyssol's default where the database has none.
    """
    text = database.read_text(encoding="latin-1")
    entries = database_entries(text, SPRAY_COMPOUNDS)
    out: dict[str, float] = {}
    for name in SPRAY_COMPOUNDS:
        rows = [line.split("$", 1)[0].split() for line in entries[name]]
        capacity = [r for r in rows if r[:3] == ["27", "207", "2"]]
        if len(capacity) != 1:
            raise SystemExit(f"{database}: {name} has no constant heat capacity")
        out[f"cp_{name}"] = float(capacity[0][-1])
    vapour = [line.split("$", 1)[0].split() for line in entries[SPRAY_COMPOUNDS[3]]]
    heat = [float(r[2]) for r in vapour if r[:2] == ["26", "115"]]
    molar = [float(r[2]) for r in vapour if r[:2] == ["26", "121"]]
    out["molar_mass_vapour"] = molar[0] if molar else DEFAULT_MOLAR_MASS
    out["molar_mass_vapour_is_default"] = float(not molar)
    out["heat_of_vaporization_j_per_kg"] = heat[0] / out["molar_mass_vapour"]
    return out


def write_script(folder: Path, spec: RunSpec, database: Path) -> Path:
    if list(folder.glob("*.py")):
        raise SystemExit(f"{folder} holds a Python file -- DyssolC would import it")
    keys = {name: key for key, name in compound_names(database).items()}
    script = folder / "script.txt"
    script.write_text(
        spray_granulator_script(
            spec.setup(),
            spec.plan(),
            compound_keys=keys,
            materials_db=chain.windows(database),
            models_dir=chain.windows(chain.UNITS_DIR),
            result=chain.windows(folder / "result.dflw"),
            export=chain.windows(folder / "export.txt"),
        ),
        encoding="utf-8",
    )
    return script


def message_summary(messages: tuple[str, ...] | list[str]) -> dict[str, Any]:
    """Counts of Dyssol's error and warning lines with the numbers taken out of their text."""
    kinds = Counter(re.sub(r"[-+]?\d[\d.eE+-]*", "#", m) for m in messages)
    return {
        "lines": len(messages),
        "errors": sum(1 for m in messages if "error" in m.lower()),
        "kinds": dict(kinds.most_common(12)),
        "first": list(messages[:3]),
    }


# --------------------------------------------------------------------------------------- signals

OUTPUTS = (
    "product_moisture_kg_per_kg",
    "product_temperature_kelvin",
    "exhaust_temperature_kelvin",
    "exhaust_humidity_kg_per_kg",
    "bed_moisture_kg_per_kg",
    "bed_solids_kg",
    "product_solids_kg_per_s",
    "dust_solids_kg_per_s",
    "product_d10_m",
    "product_d50_m",
    "product_d90_m",
    "bed_d10_m",
    "bed_d50_m",
    "bed_d90_m",
)
SIZE_OUTPUTS = tuple(name for name in OUTPUTS if name.endswith(("d10_m", "d50_m", "d90_m")))
START_UP_TARGETS = (
    "product_moisture_kg_per_kg",
    "product_temperature_kelvin",
    "exhaust_temperature_kelvin",
    "exhaust_humidity_kg_per_kg",
    "bed_solids_kg",
    "product_d50_m",
    "bed_d50_m",
)


def scalar(data: dict[str, Series], label: str, t: NDArray[np.float64]) -> NDArray[np.float64]:
    return chain.on(data[label], t)[:, 0]


def ratio(top: NDArray[np.float64], bottom: NDArray[np.float64]) -> NDArray[np.float64]:
    return np.divide(top, bottom, out=np.full(top.shape, np.nan), where=bottom > 0.0)


def bed_distribution(
    data: dict[str, Series], t: NDArray[np.float64], setup: SprayGranulatorSetup
) -> NDArray[np.float64]:
    """Mass fractions of the size classes in the bed: both zones, weighted with their solids.

    The unit keeps the mass density ``q3`` [1/m] of each zone as state variables; the fraction of
    a class is its density times its width. (The holdup ``Holdup`` of the unit is exported with
    its initial state only.)
    """
    width = np.diff(np.array(setup.size_edges_m))
    total = np.zeros((t.size, setup.classes))
    for zone in ZONES:
        density = np.column_stack(
            [scalar(data, f"UNIT_STATE_VAR:i_q3_{zone}_i{i}", t) for i in range(setup.classes)]
        )
        total += density * width * scalar(data, f"UNIT_STATE_VAR:i_m_sol_{zone}", t)[:, None]
    return total / total.sum(axis=1, keepdims=True)


def granulator_signals(
    data: dict[str, Series], t: NDArray[np.float64], setup: SprayGranulatorSetup
) -> dict[str, NDArray[np.float64]]:
    """Inputs as applied by Dyssol, outputs and bed state of the granulator at the times ``t``."""
    air, sand, water, vapour = range(4)
    overall = {s: chain.on(data[f"STREAM_OVERALLS:{s}"], t) for s in STREAMS}
    compounds = {s: chain.on(data[f"STREAM_COMPOUNDS:{s}"], t) for s in STREAMS}
    flow = {s: overall[s][:, :1] * compounds[s] for s in STREAMS}
    liquid = sum(
        scalar(data, f"UNIT_STATE_VAR:m_liq_{zone}{i}", t)
        for zone in ZONES
        for i in range(setup.classes)
    )
    solids = sum(scalar(data, f"UNIT_STATE_VAR:i_m_sol_{zone}", t) for zone in ZONES)
    edges = np.array(setup.size_edges_m)
    out = {
        GAS_TEMPERATURE: overall["Gas"][:, 1],
        GAS_FLOW: overall["Gas"][:, 0],
        SPRAY_RATE: overall["Spray"][:, 0],
        "nuclei_kg_per_s": overall["Nuclei"][:, 0],
        "product_kg_per_s": overall["Product"][:, 0],
        "product_solids_kg_per_s": flow["Product"][:, sand],
        "product_liquid_kg_per_s": flow["Product"][:, water],
        "product_moisture_kg_per_kg": ratio(flow["Product"][:, water], flow["Product"][:, sand]),
        "product_temperature_kelvin": overall["Product"][:, 1],
        "exhaust_kg_per_s": overall["Exhaust"][:, 0],
        "exhaust_temperature_kelvin": overall["Exhaust"][:, 1],
        "exhaust_humidity_kg_per_kg": ratio(flow["Exhaust"][:, vapour], flow["Exhaust"][:, air]),
        "dust_solids_kg_per_s": flow["Exhaust"][:, sand],
        "bed_solids_kg": solids,
        "bed_liquid_kg": liquid,
        "bed_moisture_kg_per_kg": ratio(liquid, solids),
        "bed_gas_kg": sum(scalar(data, f"UNIT_STATE_VAR:m_gas_{z}", t) for z in ZONES),
        "bed_vapour_kg": sum(scalar(data, f"UNIT_STATE_VAR:m_vap_{z}", t) for z in ZONES),
        "bed_enthalpy_j": sum(
            scalar(data, f"UNIT_STATE_VAR:H_{phase}_{z}", t)
            for phase in ("solph", "gasph")
            for z in ZONES
        ),
        "bed_height_m": scalar(data, "UNIT_PLOT:Bed height/bed", t),
        "solids_temperature_drz_kelvin": scalar(data, "UNIT_PLOT:Temperatures/T_solph_drz", t),
        "solids_temperature_spz_kelvin": scalar(data, "UNIT_PLOT:Temperatures/T_solph_spz", t),
        "zigzag_cut_size_m": scalar(data, "UNIT_PLOT:Cut size in zig-zag/d_cut_zz", t),
    }
    for name, fractions in (
        ("product", chain.on(data["STREAM_PSD:Product"], t)),
        ("bed", bed_distribution(data, t, setup)),
    ):
        quantiles = psd_quantiles(edges, fractions)
        for column, label in enumerate(("d10", "d50", "d90")):
            out[f"{name}_{label}_m"] = quantiles[:, column]
        out[f"{name}_d32_m"] = sauter_diameter(edges, fractions)
    out["_flows"] = np.concatenate([flow[s] for s in STREAMS], axis=1)
    out["_temperatures"] = np.column_stack([overall[s][:, 1] for s in STREAMS])
    return out


def balances(
    signals: dict[str, NDArray[np.float64]], t: NDArray[np.float64], thermal: dict[str, float]
) -> dict[str, Any]:
    """Mass balances of solids, water and dry gas and the heat balance over the run.

    Enthalpy of a stream as the help of the unit defines it: ``cp (T - T0)`` per compound, plus
    the heat of vaporization for the vapour. The unit's heat-loss coefficients are zero, so the
    enthalpy that enters must leave or stay in the four enthalpy states of the unit.
    """
    air, sand, water, vapour = range(4)
    flows = signals["_flows"].reshape(t.size, len(STREAMS), 4)
    temperatures = signals["_temperatures"]
    inlets = [STREAMS.index(s) for s in ("Spray", "Nuclei", "Gas", "ClassGas")]
    outlets = [STREAMS.index(s) for s in ("Product", "Exhaust")]

    def total(streams: list[int], columns: list[int]) -> float:
        return sum(integrate(t, flows[:, s, c]) for s in streams for c in columns)

    def change(*names: str) -> float:
        return float(sum(signals[n][-1] - signals[n][0] for n in names))

    capacity = np.array([thermal[f"cp_{name}"] for name in SPRAY_COMPOUNDS])
    specific = capacity * (temperatures[:, :, None] - REFERENCE_KELVIN)
    specific[:, :, vapour] += thermal["heat_of_vaporization_j_per_kg"]
    enthalpy = (flows * specific).sum(axis=2)
    heat_in = sum(integrate(t, enthalpy[:, s]) for s in inlets)
    heat_out = sum(integrate(t, enthalpy[:, s]) for s in outlets)
    stored = change("bed_enthalpy_j")
    return {
        "solids": chain.closure(
            total(inlets, [sand]), total(outlets, [sand]), change("bed_solids_kg")
        ),
        "water": chain.closure(
            total(inlets, [water, vapour]),
            total(outlets, [water, vapour]),
            change("bed_liquid_kg", "bed_vapour_kg"),
        ),
        "dry_gas": chain.closure(total(inlets, [air]), total(outlets, [air]), change("bed_gas_kg")),
        "heat": {
            "in_j": heat_in,
            "out_j": heat_out,
            "stored_change_j": stored,
            "residual_j": heat_in - heat_out - stored,
            "residual_relative_to_in": (heat_in - heat_out - stored) / heat_in,
        },
    }


def away_from_ramps(
    t: NDArray[np.float64], plan: ExcitationPlan, start_s: float
) -> NDArray[np.bool_]:
    """Time points after ``start_s`` and outside the ramps (and ``SETTLE_S`` after each)."""
    keep = t > start_s
    for step in plan.step_times():
        keep &= ~((t >= step - plan.edge_s - 1e-6) & (t <= step + SETTLE_S))
    return keep


def settled_after(t: NDArray[np.float64], values: NDArray[np.float64]) -> float | None:
    """Last time the series is further than 1 % of its total change from its final value."""
    band = 0.01 * abs(values[-1] - values[0])
    if not np.isfinite(band) or band == 0.0:
        return None
    outside = np.nonzero(np.abs(values - values[-1]) > band)[0]
    return float(t[min(outside[-1] + 1, t.size - 1)]) if outside.size else 0.0


def analyse(
    data: dict[str, Series], spec: RunSpec, thermal: dict[str, float], folder: Path
) -> dict[str, Any]:
    setup, plan = spec.setup(), spec.plan()
    reference = data["STREAM_OVERALLS:Product"].time
    native = granulator_signals(data, reference, setup)
    grids = {
        "1s": uniform_grid(plan.duration_s, FINE_GRID_STEP_S),
        "25s": uniform_grid(plan.duration_s, MODEL_GRID_STEP_S),
    }
    fixed = {key: granulator_signals(data, grid, setup) for key, grid in grids.items()}
    for key, grid in grids.items():
        arrays = {n: v for n, v in fixed[key].items() if not n.startswith("_")}
        np.savez_compressed(folder / f"grid_{key}.npz", time_s=grid, **arrays)
    half = reference >= 0.5 * plan.duration_s
    start = min(60.0, 0.5 * plan.duration_s)
    late = reference > start
    quiet = away_from_ramps(reference, plan, 0.25 * plan.duration_s)
    finite = {n: bool(np.all(np.isfinite(native[n]))) for n in OUTPUTS}
    applied = {
        c.name: float(np.max(np.abs(fixed["1s"][c.name] - plan.applied(c.name, grids["1s"]))))
        for c in plan.channels
    }
    steps = plan.step_times()
    hour = 3600.0
    last = reference >= plan.duration_s - hour
    return {
        "native_grid": chain.describe_grid(reference),
        "after_start_s": start,
        "points_per_process_second_after_start": float(late.sum() / (plan.duration_s - start)),
        "plan_applied_max_abs_deviation_on_1s_grid": applied,
        "ramps": int(steps.size),
        "stability": {
            "all_values_finite": all(finite.values()),
            "not_finite": [n for n, ok in finite.items() if not ok],
            "bed_moisture_min_max": [
                float(np.nanmin(native["bed_moisture_kg_per_kg"])),
                float(np.nanmax(native["bed_moisture_kg_per_kg"])),
            ],
            "bed_height_min_max_after_start_m": [
                float(native["bed_height_m"][late].min()),
                float(native["bed_height_m"][late].max()),
            ],
            "excursion_at_ramps_by_channel": {
                name: chain.step_excursions(reference, native[name], plan)
                for name in OUTPUTS
                if finite[name]
            },
        },
        "balances_native": balances(native, reference, thermal),
        "balances_25s_grid": balances(fixed["25s"], grids["25s"], thermal),
        "first_last": {n: [float(native[n][0]), float(native[n][-1])] for n in OUTPUTS},
        "range_second_half": {
            n: [float(np.nanmin(native[n][half])), float(np.nanmax(native[n][half]))]
            for n in OUTPUTS
        },
        "mean_last_hour": {n: float(np.nanmean(fixed["25s"][n][-145:])) for n in OUTPUTS},
        "top_class_share_at_end": {
            "bed": float(bed_distribution(data, reference[-1:], setup)[0, -1]),
            "product": float(data["STREAM_PSD:Product"].values[-1, -1]),
        },
        "change_over_last_hour": {n: float(native[n][-1] - native[n][last][0]) for n in OUTPUTS},
        "time_to_within_1_percent_of_final_s": {
            n: settled_after(reference, native[n]) for n in OUTPUTS if finite[n]
        },
        "model_grid_error": {
            n: {
                "whole_run": asdict(grid_error(reference, native[n], MODEL_GRID_STEP_S)),
                "after_first_quarter_away_from_ramps": asdict(
                    grid_error(reference, native[n], MODEL_GRID_STEP_S, quiet)
                ),
            }
            for n in OUTPUTS
            if finite[n]
        },
    }


# ---------------------------------------------------------------------------------------- stages


def stage_database(out: Path) -> None:
    target = out / SUPPLEMENTED_DB
    text = chain.MATERIALS_DB.read_bytes().decode("latin-1")
    record: dict[str, Any] = {
        **chain.environment(),
        "source": str(chain.MATERIALS_DB),
        "source_sha256": sha256_of(chain.MATERIALS_DB),
        "supplements": [],
    }
    for compound, prop, line in MATERIAL_SUPPLEMENTS:
        text, removed = replace_dependent_property(text, compound, prop, line)
        record["supplements"].append(
            {"compound": compound, "property": prop, "removed": removed, "added": line}
        )
    if target.exists():
        raise SystemExit(f"{target} exists -- outputs are never overwritten; use another --name")
    target.write_bytes(text.encode("latin-1"))
    record["sha256"] = sha256_of(target)
    record["thermal_constants"] = thermal_constants(target)
    chain.write_json(out / "database.json", record)


def stage_inventory(out: Path) -> None:
    folder = out / "inventory"
    folder.mkdir(parents=True)
    spec = RunSpec("inventory", "inventory", BASE_SETUP.discharge, None, 5.0)
    run = run_script(
        chain.EXECUTABLE, write_script(folder, spec, database_path(out, "supplemented"))
    )
    record: dict[str, Any] = {
        **chain.environment(),
        "run": chain.run_record(run, spec.duration_s, folder),
        "messages": message_summary(run.messages),
    }
    result = folder / "result.dflw"
    if run.returncode == 0 and result.exists():
        record["unit"] = unit_parameters(result, "X_eq")
        record["unit"].update(unit_inventory(result, "X_eq"))
        result.unlink()
    shutil.rmtree(folder / "cache", ignore_errors=True)
    chain.write_json(out / "inventory.json", record)


def run_one(out: Path, spec: RunSpec, resume: bool, workers: int, env: dict[str, Any]) -> None:
    target = out / f"{spec.name}.json"
    if HALT.is_set():
        print(f"{spec.name}: not started, an earlier start hung", flush=True)
        return
    if target.exists():
        if not resume:
            raise SystemExit(f"{target} exists -- use --resume or another --name")
        earlier = sorted(out.glob(f"{spec.name}.never_started_*.json"))
        record = read_json(target)
        if spec.name in RETRY_STOPPED and record.get("run", {}).get("stopped_at_wall_limit"):
            stopped = len(list(out.glob(f"{spec.name}.stopped_*.json")))
            target.rename(out / f"{spec.name}.stopped_{stopped + 1}.json")
            print(f"{spec.name}: stopped at its wall-time limit before, repeated", flush=True)
        elif never_started(record) and len(earlier) + 1 < MAX_ATTEMPTS:
            # stopped while DyssolC waited at its start: the record is kept under another name
            # and the run is repeated
            target.rename(out / f"{spec.name}.never_started_{len(earlier) + 1}.json")
            print(f"{spec.name}: never started in attempt {len(earlier) + 1}, repeated", flush=True)
        else:
            print(f"{spec.name}: exists, skipped", flush=True)
            return
    folder = out / spec.name
    database = database_path(out, spec.database)
    payload: dict[str, Any] = {
        **env,
        "spec": asdict(spec),
        "setup": asdict(spec.setup()),
        "plan": asdict(spec.plan()),
        "plan_holds": {
            c.name: int(spec.plan().schedule(c.name)[0].size) for c in spec.plan().channels
        },
        "database_sha256": sha256_of(database),
        "workers": workers,
        "attempts_that_never_started": len(list(out.glob(f"{spec.name}.never_started_*.json"))),
    }
    try:
        if folder.exists():  # left by an interrupted attempt: no record was written for it
            shutil.rmtree(folder)
        folder.mkdir(parents=True)
        limit = wall_limit(spec)
        run = run_script(
            chain.EXECUTABLE,
            write_script(folder, spec, database),
            timeout_s=limit,
            start_timeout_s=START_LIMIT_S,
        )
        payload["run"] = chain.run_record(run, spec.duration_s, folder)
        payload["run"]["wall_limit_s"] = limit
        payload["run"]["stopped_at_wall_limit"] = run.returncode == TIMEOUT_RETURNCODE
        payload["run"]["last_logged_process_s"] = last_logged_time(
            (folder / "dyssol.log").read_text(encoding="utf-8")
        )
        payload["messages"] = message_summary(run.messages)
        if never_started(payload):
            HALT.set()
        (folder / "result.dflw").unlink(missing_ok=True)
        shutil.rmtree(folder / "cache", ignore_errors=True)
        export = folder / "export.txt"
        on_grid = math.isclose(spec.duration_s % MODEL_GRID_STEP_S, 0.0, abs_tol=1e-9)
        if run.returncode == 0 and export.exists() and on_grid:
            started = time.perf_counter()
            text = export.read_text(encoding="utf-8")
            data = parse_export(text, phases=3, compounds=4, classes=spec.setup().classes)
            payload.update(analyse(data, spec, thermal_constants(database), folder))
            with gzip.open(folder / "export.txt.gz", "wt", encoding="utf-8") as packed:
                packed.write(text)
            export.unlink()
            payload["export_sha256"] = hashlib.sha256(text.encode("utf-8")).hexdigest()
            payload["export_gz_bytes"] = (folder / "export.txt.gz").stat().st_size
            payload["analysis_wall_s"] = time.perf_counter() - started
    except Exception:  # one failing run must not discard the others
        payload["failure"] = traceback.format_exc()
        print(f"{spec.name}: FAILED\n{payload['failure']}", flush=True)
    chain.write_json(target, payload)
    record = payload.get("run", {})
    print(
        f"{spec.name}: done, return code {record.get('returncode')}, "
        f"wall {record.get('wall_s', math.nan):.1f} s, simulation {record.get('simulation_s')} s, "
        f"messages {payload.get('messages', {}).get('lines')}",
        flush=True,
    )


def stage_runs(
    out: Path,
    groups: list[str],
    workers: int,
    resume: bool,
    dry_seconds: float | None,
    wall_limit_s: float | None = None,
) -> None:
    specs = [spec for spec in PROGRAMME if spec.group in groups]
    missing = set(groups) - {spec.group for spec in specs}
    if missing:
        raise SystemExit(
            f"no runs in {sorted(missing)}; groups: {sorted({s.group for s in PROGRAMME})}"
        )
    if dry_seconds is not None:
        # a dry run is stopped after 2 s of wall time per process second plus two minutes
        specs = [
            replace(
                spec,
                duration_s=min(spec.duration_s, dry_seconds),
                wall_limit_s=min(wall_limit(spec), 2.0 * dry_seconds + 120.0),
            )
            for spec in specs
        ]
    if RETRY_STOPPED:
        specs = [spec for spec in specs if spec.name in RETRY_STOPPED]
    if wall_limit_s is not None:
        specs = [replace(spec, wall_limit_s=wall_limit_s) for spec in specs]
    group = "+".join(groups)
    if workers > 4:
        raise SystemExit("at most 4 DyssolC processes at once (limit of the probe)")
    if not (out / SUPPLEMENTED_DB).exists():
        raise SystemExit("run --stage database first")
    require_dyssol_start()
    env = chain.environment()
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(lambda spec: run_one(out, spec, resume, workers, env), specs))
    if HALT.is_set():
        raise SystemExit(
            f"a start of DyssolC hung for {START_LIMIT_S:g} s -- the rest of {group} was not started"
        )
    summary = out / f"group_{group}.json"
    if not summary.exists():
        chain.write_json(
            summary,
            {
                "group": group,
                "workers": workers,
                "runs": [spec.name for spec in specs],
                "wall_s": time.perf_counter() - started,
                "resumed": resume,
                "dry_seconds": dry_seconds,
            },
        )


# ------------------------------------------------------------------------------------------ pack


def load_grid(out: Path, name: str, key: str) -> dict[str, NDArray[np.float64]]:
    with np.load(out / name / f"grid_{key}.npz") as file:
        return {n: file[n] for n in file.files}


def start_up(out: Path, records: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Start-up by the rule of docs/55, section 3, per discharge mode and pair of initial states.

    Tolerance of a target: 1 % of the smallest range it covers in the second hour of the excited
    runs of the mode (first state). The start-up of a pair ends at the last time at which the two
    trajectories differ by more than the tolerance (1 s grid); ``None`` if they still do at the
    end of the run.
    """
    result: dict[str, Any] = {}
    ok = {n: r for n, r in records.items() if "native_grid" in r}
    for mode in sorted({r["spec"]["discharge"] for r in ok.values()}):
        excited = [
            n
            for n, r in ok.items()
            if r["spec"]["discharge"] == mode and r["spec"]["group"] == "excited"
        ]
        constant = {
            r["spec"]["initial"]: n
            for n, r in ok.items()
            if r["spec"]["discharge"] == mode
            and r["spec"]["seed"] is None
            and r["spec"]["group"] == "constant"
        }
        if not excited or "A" not in constant:
            continue
        tolerance = {}
        for target in START_UP_TARGETS:
            ranges = []
            for name in dict.fromkeys(excited):
                grid = load_grid(out, name, "1s")
                second = grid["time_s"] >= 3600.0
                ranges.append(
                    float(np.nanmax(grid[target][second]) - np.nanmin(grid[target][second]))
                )
            tolerance[target] = 0.01 * min(ranges)
        first = load_grid(out, constant["A"], "1s")
        pairs = {}
        for other in sorted(set(constant) - {"A"}):
            second = load_grid(out, constant[other], "1s")
            entry = {}
            for target in START_UP_TARGETS:
                difference = np.abs(first[target] - second[target])
                if not np.all(np.isfinite(difference)) or not np.isfinite(tolerance[target]):
                    # e.g. the moisture of a product stream without a flow
                    entry[target] = {"start_up_s": None, "not_finite": True}
                    continue
                above = np.nonzero(difference > tolerance[target])[0]
                end = (
                    None
                    if above.size and above[-1] == difference.size - 1
                    else (float(first["time_s"][above[-1] + 1]) if above.size else 0.0)
                )
                entry[target] = {
                    "start_up_s": end,
                    "difference_at_start": float(difference[0]),
                    "difference_at_1800_s": float(difference[1800]),
                    "difference_at_end": float(difference[-1]),
                }
            pairs[f"A_vs_{other}"] = entry
        result[mode] = {"excited_runs": excited, "tolerance": tolerance, "pairs": pairs}
    return result


def size_response(out: Path, records: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Rate of change of the size quantiles against the inputs, per excited run (25 s grid).

    Least squares of the rate [m/s] over a window of 300 s on the window means of spray rate,
    gas flow and gas temperature (with an intercept), after the first 1800 s. Reported: the
    coefficients, the share of the variance explained, and the same with the spray rate alone.
    """
    result = {}
    window = 12
    for name, record in records.items():
        if "native_grid" not in record or record["spec"]["seed"] is None:
            continue
        grid = load_grid(out, name, "25s")
        keep = grid["time_s"] >= 1800.0
        blocks = int(keep.sum() - 1) // window
        entry = {}
        inputs = np.column_stack([grid[c][keep] for c in (SPRAY_RATE, GAS_FLOW, GAS_TEMPERATURE)])
        means = np.array(
            [inputs[i * window : (i + 1) * window + 1].mean(axis=0) for i in range(blocks)]
        )
        for target in SIZE_OUTPUTS:
            series = grid[target][keep]
            rate = np.array(
                [
                    (series[(i + 1) * window] - series[i * window]) / (window * MODEL_GRID_STEP_S)
                    for i in range(blocks)
                ]
            )
            if not np.all(np.isfinite(rate)) or np.ptp(rate) == 0.0:
                continue
            fits = {}
            for label, columns in (("all_inputs", [0, 1, 2]), ("spray_rate_only", [0])):
                design = np.column_stack([np.ones(blocks), means[:, columns]])
                coefficients, *_ = np.linalg.lstsq(design, rate, rcond=None)
                residual = rate - design @ coefficients
                fits[label] = {
                    "coefficients_intercept_then_inputs": [float(c) for c in coefficients],
                    "r2": float(1.0 - residual.var() / rate.var()),
                }
            entry[target] = {
                "windows": blocks,
                "change_over_run_m": float(grid[target][-1] - grid[target][0]),
                "rate_mean_m_per_s": float(rate.mean()),
                "rate_min_max_m_per_s": [float(rate.min()), float(rate.max())],
                **fits,
            }
        result[name] = entry
    return result


def throughput(out: Path, records: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Constant runs at different spray rates, compared at the same mass of solids fed.

    Per discharge mode: the constant run from state A at the nominal point and the runs of the
    group ``throughput`` (other spray rates; the nuclei follow the suspension). The runs are read
    at the time at which each has received the same mass of solids (suspension solids and
    nuclei) -- the smallest total of the runs of the mode. If the size distribution depended on
    the solids fed only, the rows of a mode would agree.
    """
    result: dict[str, Any] = {}
    names = (*SIZE_OUTPUTS, "product_d32_m", "bed_d32_m", "bed_solids_kg", "bed_moisture_kg_per_kg")
    ok = {
        n: r
        for n, r in records.items()
        if "native_grid" in r
        and r["spec"]["initial"] == "A"
        and r["spec"]["group"] in ("constant", "throughput")
    }
    for mode in sorted({r["spec"]["discharge"] for r in ok.values()}):
        runs = {n: r for n, r in ok.items() if r["spec"]["discharge"] == mode}
        if len(runs) < 2:
            continue
        rate = {}
        for name, record in runs.items():
            spray = dict(record["spec"]["levels"]).get(SPRAY_RATE, SPRAY_NOMINAL[SPRAY_RATE])
            setup = record["setup"]
            rate[name] = (
                spray
                * setup["suspension_solid_fraction"]
                * (1.0 + setup["nuclei_per_spray_solids"])
            )
        fed = min(rate[n] * runs[n]["spec"]["duration_s"] for n in runs)
        rows = []
        for name in sorted(runs, key=lambda n: rate[n]):
            grid = load_grid(out, name, "1s")
            at = fed / rate[name]
            upto = grid["time_s"] <= at + 1e-9
            rows.append(
                {
                    "run": name,
                    "spray_kg_per_h": rate[name]
                    / (
                        runs[name]["setup"]["suspension_solid_fraction"]
                        * (1.0 + runs[name]["setup"]["nuclei_per_spray_solids"])
                    )
                    / KG_PER_H,
                    "time_s": at,
                    "values": {n: float(np.interp(at, grid["time_s"], grid[n])) for n in names},
                    "product_solids_kg": integrate(
                        grid["time_s"][upto], grid["product_solids_kg_per_s"][upto]
                    ),
                    "dust_solids_kg": integrate(
                        grid["time_s"][upto], grid["dust_solids_kg_per_s"][upto]
                    ),
                }
            )
        spread = {
            n: float(max(r["values"][n] for r in rows) - min(r["values"][n] for r in rows))
            for n in names
        }
        initial = load_grid(out, rows[0]["run"], "1s")
        result[mode] = {
            "solids_fed_kg": fed,
            "rows": rows,
            "spread_between_rows": spread,
            "change_from_start_first_row": {
                n: float(rows[0]["values"][n] - initial[n][0]) for n in names
            },
        }
    return result


def variants(out: Path, records: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Runs of the group ``variants`` against the constant run from state A of the same mode.

    Both hold the inputs at the nominal point; the outputs are compared at the end of the
    variant (1 s grid). A variant without an analysis (too short for the grid) has its times
    only.
    """
    result: dict[str, Any] = {}
    for name, record in records.items():
        if record["spec"]["group"] != "variants" or "run" not in record:
            continue
        entry: dict[str, Any] = {
            "overrides": record["spec"]["overrides"],
            "database": record["spec"]["database"],
            "process_seconds": record["spec"]["duration_s"],
            "wall_s": record["run"]["wall_s"],
            "simulation_s": record["run"]["simulation_s"],
            "saved_points": record.get("native_grid", {}).get("points"),
            "stopped_at_wall_limit": record["run"]["stopped_at_wall_limit"],
            "last_logged_process_s": record["run"]["last_logged_process_s"],
        }
        reference = next(
            (
                n
                for n, r in records.items()
                if r["spec"]["group"] == "constant"
                and r["spec"]["initial"] == record["spec"]["initial"]
                and r["spec"]["discharge"] == record["spec"]["discharge"]
                and "native_grid" in r
            ),
            None,
        )
        same_inputs = not record["spec"]["levels"] and record["spec"]["seed"] is None
        if reference is not None and "native_grid" in record and same_inputs:
            own, base = load_grid(out, name, "1s"), load_grid(out, reference, "1s")
            at = float(own["time_s"][-1])
            index = int(np.searchsorted(base["time_s"], at))
            entry["reference"] = reference
            entry["at_s"] = at
            entry["values"] = {n: float(own[n][-1]) for n in OUTPUTS}
            entry["reference_values"] = {n: float(base[n][index]) for n in OUTPUTS}
            entry["difference"] = {n: float(own[n][-1] - base[n][index]) for n in OUTPUTS}
        result[name] = entry
    return result


def steady(out: Path, records: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """The long constant runs on the wide grid, per discharge mode one row per spray rate.

    Values at the end of the run, their change over the last tenth of the run (how far from
    steady the run still is), the share of the mass in the top size class (whether the grid
    reaches far enough) and the residence time of the solids at the end.
    """
    names = (*SIZE_OUTPUTS, "bed_solids_kg", "bed_moisture_kg_per_kg", "product_solids_kg_per_s")
    result: dict[str, Any] = {}
    for name, record in records.items():
        if record["spec"]["group"] != "steady" or "native_grid" not in record:
            continue
        grid = load_grid(out, name, "25s")
        tenth = int(0.9 * (grid["time_s"].size - 1))
        setup = record["setup"]
        spray = dict(record["spec"]["levels"])[SPRAY_RATE]
        fixed = setup["nuclei_fixed_kg_per_s"]
        nuclei = (
            fixed
            if fixed is not None
            else setup["nuclei_per_spray_solids"] * setup["suspension_solid_fraction"] * spray
        )
        solids_in = spray * setup["suspension_solid_fraction"] + nuclei
        leaving = grid["product_solids_kg_per_s"][-1] + grid["dust_solids_kg_per_s"][-1]
        key = record["spec"]["discharge"] + ("_nuclei_fixed" if fixed is not None else "")
        result.setdefault(key, []).append(
            {
                "run": name,
                "spray_kg_per_h": spray / KG_PER_H,
                "process_seconds": record["spec"]["duration_s"],
                "solids_fed_per_initial_bed": solids_in
                * record["spec"]["duration_s"]
                / setup["bed_solids_kg"],
                "at_end": {n: float(grid[n][-1]) for n in names},
                "change_over_last_tenth": {n: float(grid[n][-1] - grid[n][tenth]) for n in names},
                "dust_solids_kg_per_s_at_end": float(grid["dust_solids_kg_per_s"][-1]),
                "solids_residence_time_at_end_s": float(grid["bed_solids_kg"][-1] / leaving),
                "top_class_share_at_end": record["top_class_share_at_end"],
                "wall_s": record["run"]["wall_s"],
                "simulation_s": record["run"]["simulation_s"],
                "saved_points": record["native_grid"]["points"],
            }
        )
    for rows in result.values():
        rows.sort(key=lambda row: row["spray_kg_per_h"])
    return result


def projection(
    records: dict[str, dict[str, Any]], groups: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    """Cost of 32 and 64 excited runs of 2 h.

    ``alone``: one excited run of 2 h by itself. ``timing4``: the same run four times at once.
    "One after another" is the number of runs times the wall time of the run alone, "four at
    once" the number of batches times the wall time of the batch of four.
    """

    def of(group: str) -> list[dict[str, Any]]:
        return [r for r in records.values() if r["spec"]["group"] == group and "run" in r]

    alone, together = of("alone"), of("timing4")
    if not alone or not together or "timing4" not in groups:
        return {}
    both = alone + together
    out: dict[str, Any] = {
        "process_seconds_per_run": alone[0]["spec"]["duration_s"],
        "alone": {k: alone[0]["run"][k] for k in ("wall_s", "simulation_s", "job_s")},
        "four_at_once_batch_wall_s": groups["timing4"]["wall_s"],
        "four_at_once_wall_s_per_run": sorted(r["run"]["wall_s"] for r in together),
        "four_at_once_simulation_s_per_run": sorted(r["run"]["simulation_s"] for r in together),
        "analysis_wall_s_per_run": sorted(r.get("analysis_wall_s", math.nan) for r in both),
        "identical_exports_among_the_five": len({r.get("export_sha256") for r in both}) == 1,
        "export_bytes": alone[0]["run"]["export_bytes"],
        "export_gz_bytes": alone[0].get("export_gz_bytes"),
        "result_bytes": alone[0]["run"]["result_bytes"],
        "peak_bytes_max": max(r["run"]["peak_bytes"] or 0 for r in both),
        "runs": {},
    }
    for n in PROJECTED_RUNS:
        out["runs"][str(n)] = {
            "one_after_another_s": n * out["alone"]["wall_s"],
            "four_at_once_s": math.ceil(n / 4) * out["four_at_once_batch_wall_s"],
            "export_bytes": n * out["export_bytes"],
            "export_gz_bytes": n * (out["export_gz_bytes"] or 0),
            "result_files_bytes_if_kept": n * (out["result_bytes"] or 0),
        }
    return out


def stopped_runs(out: Path, records: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """The runs that were stopped at a limit, and how: never started, stuck or still advancing.

    From the kept log of Dyssol: a run whose last logged process time is printed many times did
    not get past that time point; one whose logged times are all different was still advancing.
    """
    result = {}
    for name, record in records.items():
        run = record.get("run", {})
        if not run.get("stopped_at_wall_limit"):
            continue
        log = out / name / "dyssol.log"
        times = (
            re.findall(r"^\s*([0-9.]+) \[s\]\s*$", log.read_text(encoding="utf-8"), flags=re.M)
            if log.exists()
            else []
        )
        result[name] = {
            "wall_s": run["wall_s"],
            "wall_limit_s": run["wall_limit_s"],
            "peak_bytes": run["peak_bytes"],
            "never_started": never_started(record),
            "last_logged_process_s": run["last_logged_process_s"],
            "logged_times": len(times),
            "times_the_last_one_was_logged": times.count(times[-1]) if times else 0,
            "process_seconds": record["spec"]["duration_s"],
        }
    return result


def load_records(out: Path) -> dict[str, dict[str, Any]]:
    return {
        spec.name: read_json(out / f"{spec.name}.json")
        for spec in PROGRAMME
        if (out / f"{spec.name}.json").exists()
    }


def dry_run_block(out: Path) -> dict[str, Any]:
    """Short form of the records of a dry run (every run cut to the same process time).

    Per run the specification as run, the times, the messages, the number of saved points and
    the residuals of the balances; and the comparison of the variants with the constant run of
    the dry run.
    """
    records = load_records(out)
    short = {}
    for name, record in records.items():
        short[name] = {
            "duration_s": record["spec"]["duration_s"],
            "commit": record["provenance"].get("git/commit"),
            "dirty": record["provenance"].get("git/dirty"),
            "run": record.get("run"),
            "messages": record.get("messages"),
            "saved_points": record.get("native_grid", {}).get("points"),
            "balance_residuals_native": {
                k: v["residual_relative_to_in"]
                for k, v in record.get("balances_native", {}).items()
            },
        }
    return {
        "runs_folder": str(out),
        "runs": short,
        "variants": variants(out, records),
        "stopped_runs": stopped_runs(out, records),
    }


def stage_pack(name: str, artifact: str, dry_name: str | None = None) -> None:
    out = output_dir(name)
    payload: dict[str, Any] = {
        "_provenance": provenance(NO_HEAT_NETWORK, ignore_paths=[RUNS_DIR / f"{artifact}.json"]),
        "runs_folder": str(out),
        "model_grid_step_s": MODEL_GRID_STEP_S,
        "base_setup": asdict(BASE_SETUP),
        "initial_states": {k: list(v) for k, v in INITIAL_STATES.items()},
        "programme": [asdict(spec) for spec in PROGRAMME],
        "database": read_json(out / "database.json"),
        "inventory": read_json(out / "inventory.json"),
        "materials_database_entries": database_entries(
            chain.MATERIALS_DB.read_text(encoding="latin-1"), SPRAY_COMPOUNDS
        ),
        "groups": {},
        "runs": {},
        "kept_files": {},
        "earlier_attempts": {},
    }
    for path in sorted(out.glob("group_*.json")):
        record = read_json(path)
        payload["groups"][record["group"]] = record
    for spec in PROGRAMME:
        path = out / f"{spec.name}.json"
        if not path.exists():
            print(f"pack: {spec.name} has no record", flush=True)
            continue
        payload["runs"][spec.name] = read_json(path)
        for earlier in sorted(out.glob(f"{spec.name}.*_[0-9].json")):
            run = read_json(earlier).get("run", {})
            payload["earlier_attempts"].setdefault(spec.name, []).append(
                {
                    "record": earlier.name,
                    **{
                        k: run.get(k)
                        for k in ("wall_s", "wall_limit_s", "last_logged_process_s", "peak_bytes")
                    },
                }
            )
        folder = out / spec.name
        payload["kept_files"][spec.name] = {
            file: {"bytes": (folder / file).stat().st_size, "sha256": sha256_of(folder / file)}
            for file in KEPT_FILES
            if (folder / file).exists()
        }
    payload["start_up"] = start_up(out, payload["runs"])
    payload["size_response"] = size_response(out, payload["runs"])
    payload["throughput"] = throughput(out, payload["runs"])
    payload["projection"] = projection(payload["runs"], payload["groups"])
    payload["variants"] = variants(out, payload["runs"])
    payload["steady"] = steady(out, payload["runs"])
    payload["stopped_runs"] = stopped_runs(out, payload["runs"])
    payload["not_run"] = [spec.name for spec in PROGRAMME if spec.name not in payload["runs"]]
    if dry_name is not None:
        payload["dry_run"] = dry_run_block(output_dir(dry_name))
    write_artifact(artifact, payload)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stage", required=True, choices=("database", "inventory", "runs", "pack"))
    parser.add_argument("--name", required=True, help="output folder below the runs folder")
    parser.add_argument("--group", nargs="+", help="runs: group(s) of the programme, one pool")
    parser.add_argument(
        "--dry-seconds",
        type=float,
        help="runs: dry run, every run of the group(s) cut to this process time (own --name)",
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--retry-stopped",
        nargs="+",
        default=[],
        help="runs (with --resume): only these runs, and run them again if their record says "
        "that they were stopped at the wall-time limit (the record is kept under another name)",
    )
    parser.add_argument("--wall-limit", type=float, help="runs: wall-time limit [s] of every run")
    parser.add_argument("--artifact", help="pack: name of the artifact")
    parser.add_argument("--dry-name", help="pack: output folder of the dry run to include")
    args = parser.parse_args()
    require_clean_tree()
    if args.stage == "pack":
        if not args.artifact:
            raise SystemExit("--artifact is required for --stage pack")
        stage_pack(args.name, args.artifact, args.dry_name)
        return
    out = output_dir(args.name)
    out.mkdir(parents=True, exist_ok=True)
    if args.stage == "database":
        stage_database(out)
    elif args.stage == "inventory":
        stage_inventory(out)
    else:
        if not args.group:
            raise SystemExit("--group is required for --stage runs")
        RETRY_STOPPED.update(args.retry_stopped)
        stage_runs(out, args.group, args.workers, args.resume, args.dry_seconds, args.wall_limit)


if __name__ == "__main__":
    main()
