"""Probe of dynamic Dyssol runs as a data source (tool chain only, no training, no study).

Package ``twinlink_ml.dyssol_dynamic``. Nothing here comes from a plant or a partner model: the
units, the example and the materials database are the ones shipped with Dyssol, the dryer's
dimensions and the excitation are chosen for the probe.

Stages
------
``--stage a``
    The granulator example shipped with Dyssol, run unchanged (result path and export keys are the
    only additions): export, fixed time grid, mass balance on Dyssol's time points and on the grid.
``--stage b``
    A small flowsheet around the stock unit ``Fluidized bed dryer`` with a piecewise-constant
    excitation of gas temperature, gas mass flow and liquid feed (``--seeds``, one run of
    ``--duration`` seconds of process time per seed; the runs are the units of this stage). Per
    run: time per process second, whether Dyssol applied the plan, behaviour at the steps, mass
    balances, error of the fixed grid. A finished run is written at once; ``--resume`` skips it; a
    failing run is recorded and does not stop the others. Variants: ``--edge`` (seconds over
    which a level changes into the next; default 1 ms, i.e. a step) and ``--save-hint`` (Dyssol's
    ``SAVE_TIME_STEP_HINT`` in seconds; default 0, i.e. every time point of the solvers).
``--stage timing``
    Time only: one run of ``--timing-duration`` seconds alone, then ``--workers`` such runs at the
    same time; from both the projection for 16 and 64 runs. The result files (``.dflw``) of this
    stage are deleted after their size is recorded.
``--stage pack``
    No Dyssol run. Collects the records of the stages above (the folders named in ``PACKED``) into
    ``artifacts/runs/<name>.json``, adds the digests and sizes of the files kept per run (script,
    Dyssol log, export, 1-s grid) and, computed from the kept exports, the error of a fixed grid of
    ``MODEL_GRID_STEP_S`` seconds for every run of stage b. Also recorded: the lines of the four
    compounds in the materials database, and the parameters and ports of the dryer unit as Dyssol
    saved them in the result file of run 0 of stage b.

Output of the stages a, b and timing: ``$TWINLINK_RUNS_DIR/<name>/`` (default
``C:/twinlink_runs/<branch>/<name>/``), never overwritten. ``$DYSSOL_HOME`` (default
``C:/Program Files/Dyssol``). Clean tree required; start with
``tools/run_here.sh scripts/run_dyssol_dynamic_probe.py ...``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "verify"))

from _common import (  # noqa: E402
    NO_HEAT_NETWORK,
    RUNS_DIR,
    _json_default,
    git,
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
    resample,
    uniform_grid,
)
from twinlink_ml.dyssol_dynamic.flowsheets import (  # noqa: E402
    DRYER_COMPOUNDS,
    GAS_FLOW,
    GAS_TEMPERATURE,
    GRANULATOR_STATE_VARIABLES,
    LIQUID_FEED,
    DryerSetup,
    default_plan,
    dryer_script,
    granulator_stock_script,
)
from twinlink_ml.dyssol_dynamic.installation import (  # noqa: E402
    database_entries,
    unit_parameters,
)
from twinlink_ml.dyssol_dynamic.runner import DyssolRun, run_script  # noqa: E402
from twinlink_ml.dyssol_steady.materials import compound_names, sha256_of  # noqa: E402

DYSSOL_HOME = Path(os.environ.get("DYSSOL_HOME", "C:/Program Files/Dyssol"))
EXECUTABLE = DYSSOL_HOME / "DyssolC.exe"
MATERIALS_DB = DYSSOL_HOME / "Materials.dmdb"
UNITS_DIR = DYSSOL_HOME / "Units"
STOCK_GRANULATOR = DYSSOL_HOME / "Example Scripts" / "Units" / "Granulator.txt"
GRID_STEP_S = 1.0
GRID_STEPS_B = (1.0, 5.0, 10.0, 30.0, 60.0)
GRID_STEPS_A = (0.1, 0.5, 1.0)
PROJECTED_RUNS = (16, 64)
START_UP_S = 5.0
"""The first seconds of a run (the initial state settles) are left out of the 'smooth' part."""
SETTLE_S = 2.0
"""Seconds after a step that count as the step's own window."""
MODEL_GRID_STEP_S = 25.0
"""Grid of the sequence models since Befund 94 (decision of the project lead, 2026-12-01)."""
KEPT_FILES = ("script.txt", "dyssol.log", "export.txt", "grid_1s.npz")
PACKED = {
    "stage_a": ("probe_v1", "stage_a"),
    "stage_b_first_attempt/0": ("probe_v1", "stage_b_run0"),
    "stage_b_first_attempt/1": ("probe_v1", "stage_b_run1"),
    "stage_b_first_attempt/2": ("probe_v1", "stage_b_run2"),
    "stage_b/0": ("probe_v3", "stage_b_run0"),
    "stage_b/1": ("probe_v3", "stage_b_run1"),
    "stage_b/2": ("probe_v3", "stage_b_run2"),
    "variant_ramp_5s": ("probe_v3_ramp5", "stage_b_run2"),
    "variant_save_hint_1s": ("probe_v3_hint1", "stage_b_run2"),
    "timing": ("probe_v3_timing", "timing"),
}
"""Key of the artifact -> folder below the runs folder and name of the record in it."""


def runs_dir() -> Path:
    branch = git("rev-parse", "--abbrev-ref", "HEAD") or "detached"
    return Path(os.environ.get("TWINLINK_RUNS_DIR", f"C:/twinlink_runs/{branch}"))


def windows(path: Path) -> Path:
    """Backslash form of a path for the script (Dyssol's own examples use it)."""
    return Path(str(path).replace("/", "\\"))


def dyssol_version() -> str:
    done = subprocess.run(
        [str(EXECUTABLE), "--version"], capture_output=True, text=True, check=False, timeout=300
    )
    return " ".join(done.stdout.split())


def environment() -> dict[str, Any]:
    return {
        "provenance": provenance(NO_HEAT_NETWORK),
        "dyssol/version": dyssol_version(),
        "dyssol/materials_db_sha256": sha256_of(MATERIALS_DB),
    }


def write_json(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise SystemExit(f"{path} exists -- outputs are never overwritten; use another --name")
    path.write_text(json.dumps(payload, indent=1, default=_json_default), encoding="utf-8")
    print(f"wrote {path}", flush=True)


def run_record(run: DyssolRun, process_seconds: float, folder: Path) -> dict[str, Any]:
    record: dict[str, Any] = asdict(run)
    record["ok"] = run.ok
    for name in ("result.dflw", "export.txt"):
        file = folder / name
        record[f"{name.split('.')[0]}_bytes"] = file.stat().st_size if file.exists() else None
    record["process_seconds"] = process_seconds
    record["wall_s_per_process_second"] = run.wall_s / process_seconds
    if run.simulation_s is not None:
        record["simulation_s_per_process_second"] = run.simulation_s / process_seconds
    return record


def describe_grid(time_points: NDArray[np.float64]) -> dict[str, Any]:
    steps = np.diff(time_points)
    return {
        "points": int(time_points.size),
        "end_s": float(time_points[-1]),
        "step_min_s": float(steps.min()),
        "step_median_s": float(np.median(steps)),
        "step_max_s": float(steps.max()),
        "steps_below_1ms": int((steps < 1e-3).sum()),
    }


def on(series: Series, reference: NDArray[np.float64]) -> NDArray[np.float64]:
    """Values of a series at the reference time points, shape (n, k)."""
    if series.time.shape == reference.shape and np.array_equal(series.time, reference):
        return series.values
    return resample(series.time, series.values, reference)


def closure(inflow: float, outflow: float, change: float) -> dict[str, float]:
    residual = inflow - outflow - change
    return {
        "in_kg": inflow,
        "out_kg": outflow,
        "holdup_change_kg": change,
        "residual_kg": residual,
        "residual_relative_to_in": residual / inflow if inflow else math.nan,
    }


# --------------------------------------------------------------------------------------- stage a


def stage_a(out: Path) -> None:
    folder = out / "stage_a"
    folder.mkdir(parents=True)
    stock = STOCK_GRANULATOR.read_text(encoding="utf-8")
    script = folder / "script.txt"
    script.write_text(
        granulator_stock_script(
            stock, windows(folder / "result.dflw"), windows(folder / "export.txt")
        ),
        encoding="utf-8",
    )
    run = run_script(EXECUTABLE, script)
    print(f"stage a: return code {run.returncode}, wall {run.wall_s:.1f} s", flush=True)
    payload: dict[str, Any] = {
        **environment(),
        "stock_script_sha256": sha256_of(STOCK_GRANULATOR),
        "run": run_record(run, 60.0, folder),
    }
    if run.ok:
        data = parse_export(
            (folder / "export.txt").read_text(encoding="utf-8"), phases=3, compounds=3, classes=100
        )
        payload.update(analyse_granulator(data, folder))
    write_json(out / "stage_a.json", payload)


def analyse_granulator(data: dict[str, Series], folder: Path) -> dict[str, Any]:
    reference = data["STREAM_MASS:Product"].time
    end = float(reference[-1])
    grid = uniform_grid(end, GRID_STEP_S)
    inlets, outlets = ("Suspension", "Nuclei", "Gas"), ("Product", "Dust")

    def flows(time_points: NDArray[np.float64]) -> dict[str, dict[str, NDArray[np.float64]]]:
        result = {}
        for stream in inlets + outlets:
            mass = on(data[f"STREAM_MASS:{stream}"], time_points)[:, 0]
            fractions = on(data[f"STREAM_PHASES:{stream}"], time_points)
            result[stream] = {
                "total": mass,
                "solid": mass * fractions[:, 0],
                "fluid": mass * (fractions[:, 1] + fractions[:, 2]),
            }
        return result

    def balances(time_points: NDArray[np.float64]) -> dict[str, Any]:
        f = flows(time_points)
        holdup = on(data["HOLDUP_MASS:Granulator/HoldupMaterial"], time_points)[:, 0]
        solids = on(data["UNIT_STATE_VAR:Mtot"], time_points)[:, 0]
        result = {}
        for part, change in (
            ("total", float(holdup[-1] - holdup[0])),
            ("solid", float(solids[-1] - solids[0])),
            ("fluid", float((holdup[-1] - solids[-1]) - (holdup[0] - solids[0]))),
        ):
            inflow = sum(integrate(time_points, f[s][part]) for s in inlets)
            outflow = sum(integrate(time_points, f[s][part]) for s in outlets)
            result[part] = closure(inflow, outflow, change)
        return result

    psd = data["HOLDUP_PSD:Granulator/HoldupMaterial"]
    edges = np.linspace(0.0, 3e-6, 101)  # size grid of the shipped example: 100 classes to 3 um
    mean_diameter = (psd.values * (0.5 * (edges[:-1] + edges[1:]))).sum(axis=1) / psd.values.sum(
        axis=1
    )
    dynamic = {
        "Atot": (data["UNIT_STATE_VAR:Atot"].time, data["UNIT_STATE_VAR:Atot"].values[:, 0]),
        "G": (data["UNIT_STATE_VAR:G"].time, data["UNIT_STATE_VAR:G"].values[:, 0]),
        "mass_mean_diameter_m": (psd.time, mean_diameter),
    }
    errors = {
        name: [asdict(grid_error(t, v, step)) for step in GRID_STEPS_A]
        for name, (t, v) in dynamic.items()
    }
    settled = {}
    for name, (t, v) in dynamic.items():
        band = 0.01 * abs(v[-1] - v[0])
        outside = np.nonzero(np.abs(v - v[-1]) > band)[0]
        settled[name] = float(t[min(outside[-1] + 1, t.size - 1)]) if outside.size else 0.0
    arrays = {"time_s": grid}
    for variable in GRANULATOR_STATE_VARIABLES:
        arrays[variable] = on(data[f"UNIT_STATE_VAR:{variable}"], grid)[:, 0]
    arrays["mass_mean_diameter_m"] = np.interp(grid, psd.time, mean_diameter)
    np.savez_compressed(folder / "grid_1s.npz", **arrays)
    return {
        "native_grid": describe_grid(reference),
        "fixed_grid": {"step_s": GRID_STEP_S, "points": int(grid.size)},
        "mass_balance_native": balances(reference),
        "mass_balance_fixed_grid": balances(grid),
        "value_first_last": {n: [float(v[0]), float(v[-1])] for n, (_, v) in dynamic.items()},
        "time_to_within_1_percent_of_final_s": settled,
        "grid_error": errors,
    }


# --------------------------------------------------------------------------------------- stage b


def write_dryer_script(
    folder: Path, plan: ExcitationPlan, setup: DryerSetup, save_hint: float = 0.0
) -> Path:
    keys = {name: key for key, name in compound_names(MATERIALS_DB).items()}
    script = folder / "script.txt"
    script.write_text(
        dryer_script(
            setup,
            plan,
            compound_keys=keys,
            materials_db=windows(MATERIALS_DB),
            models_dir=windows(UNITS_DIR),
            result=windows(folder / "result.dflw"),
            export=windows(folder / "export.txt"),
            save_step_hint_s=save_hint,
        ),
        encoding="utf-8",
    )
    return script


def dryer_signals(
    data: dict[str, Series], time_points: NDArray[np.float64]
) -> dict[str, NDArray[np.float64]]:
    """Inputs as applied by Dyssol and outputs of the dryer at the given time points."""
    air, sand, water, vapour = (DRYER_COMPOUNDS.index(c) for c in DRYER_COMPOUNDS)
    overall = {
        s: on(data[f"STREAM_OVERALLS:{s}"], time_points)
        for s in ("Wet", "Gas", "Product", "Exhaust")
    }
    phases = {s: on(data[f"STREAM_PHASES:{s}"], time_points) for s in ("Wet", "Product", "Exhaust")}
    compounds = {s: on(data[f"STREAM_COMPOUNDS:{s}"], time_points) for s in ("Gas", "Exhaust")}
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


OUTPUTS = (
    "product_moisture_kg_per_kg",
    "product_temperature_kelvin",
    "exhaust_temperature_kelvin",
    "exhaust_humidity_kg_per_kg",
)


def smooth_part(time_points: NDArray[np.float64], plan: ExcitationPlan) -> NDArray[np.bool_]:
    """Time points after the start-up and outside the windows of the steps."""
    keep = time_points > START_UP_S
    for step in plan.step_times():
        keep &= ~((time_points >= step - plan.edge_s - 1e-6) & (time_points <= step + SETTLE_S))
    return keep


def step_excursions(
    time_points: NDArray[np.float64], values: NDArray[np.float64], plan: ExcitationPlan
) -> dict[str, dict[str, float]]:
    """Per channel: how far an output leaves the band between its values before and after a step.

    'Before' is the value just before the level starts to change, 'after' the value ``SETTLE_S``
    after the step time; the excursion is the largest distance of the output from the band
    between the two, within that window and within its last second (``late``).
    """
    out = {}
    for channel in plan.channels:
        whole, late = [0.0], [0.0]
        for step in plan.schedule(channel.name)[0][1:]:
            before = float(np.interp(step - plan.edge_s - 0.01, time_points, values))
            after = float(np.interp(step + SETTLE_S, time_points, values))
            low, high = min(before, after), max(before, after)
            for store, start in ((whole, step - plan.edge_s), (late, step + SETTLE_S - 1.0)):
                window = values[(time_points >= start) & (time_points <= step + SETTLE_S)]
                if window.size:
                    store.append(max(float(window.max()) - high, low - float(window.min()), 0.0))
        out[channel.name] = {"max": max(whole), "max_in_last_second_of_window": max(late)}
    return out


def analyse_dryer(
    data: dict[str, Series], plan: ExcitationPlan, setup: DryerSetup, folder: Path
) -> dict[str, Any]:
    reference = data["STREAM_OVERALLS:Product"].time
    grid = uniform_grid(plan.duration_s, GRID_STEP_S)
    native, fixed = dryer_signals(data, reference), dryer_signals(data, grid)

    def bed(time_points: NDArray[np.float64], kind: str) -> NDArray[np.float64]:
        parts = [
            on(data[f"UNIT_STATE_VAR:m_{kind}{i}"], time_points)[:, 0] for i in range(setup.classes)
        ]
        return np.sum(parts, axis=0)

    def balances(signals: dict[str, NDArray[np.float64]], t: NDArray[np.float64]) -> dict[str, Any]:
        liquid, solids = bed(t, "liq"), bed(t, "sol")
        return {
            "water": closure(
                integrate(t, signals[LIQUID_FEED])
                + integrate(t, signals["gas_vapour_in_kg_per_s"]),
                integrate(t, signals["product_liquid_kg_per_s"])
                + integrate(t, signals["exhaust_water_kg_per_s"]),
                float(liquid[-1] - liquid[0]),
            ),
            "solids": closure(
                integrate(t, signals["solids_feed_kg_per_s"]),
                integrate(t, signals["product_solids_kg_per_s"])
                + integrate(t, signals["exhaust_solids_kg_per_s"]),
                float(solids[-1] - solids[0]),
            ),
        }

    applied = {
        channel.name: float(np.max(np.abs(fixed[channel.name] - plan.applied(channel.name, grid))))
        for channel in plan.channels
    }
    smooth = smooth_part(reference, plan)
    bed_moisture = bed(reference, "liq") / bed(reference, "sol")
    steps = plan.step_times()
    after = [int(((reference > s) & (reference <= s + 1.0)).sum()) for s in steps]
    finite = all(bool(np.all(np.isfinite(v))) for v in native.values())
    lowest = min(setup.solids_feed_kelvin, setup.bed_kelvin)
    highest = max(c.high for c in plan.channels if c.name == GAS_TEMPERATURE)
    temperatures = np.concatenate(
        [native["product_temperature_kelvin"], native["exhaust_temperature_kelvin"]]
    )
    jumps = {}
    for name in OUTPUTS:
        values = native[name]
        span = float(values.max() - values.min())
        fast = np.diff(reference) <= 2.0 * plan.edge_s
        jump = np.abs(np.diff(values))[fast]
        jumps[name] = float(jump.max() / span) if jump.size and span > 0.0 else 0.0
    stability = {
        "all_values_finite": finite,
        "moisture_min_kg_per_kg": float(native["product_moisture_kg_per_kg"].min()),
        "moisture_never_negative": bool(native["product_moisture_kg_per_kg"].min() >= -1e-12),
        "temperature_min_kelvin": float(temperatures.min()),
        "temperature_max_kelvin": float(temperatures.max()),
        "temperatures_within_feed_bounds": bool(
            temperatures.min() >= lowest - 0.5 and temperatures.max() <= highest + 0.5
        ),
        "exhaust_temperature_min_kelvin_smooth_part": float(
            native["exhaust_temperature_kelvin"][smooth].min()
        ),
        "excursion_at_steps_by_channel": {
            name: step_excursions(reference, native[name], plan) for name in OUTPUTS
        },
        "fixed_grid_exhaust_temperature_min_kelvin": float(
            fixed["exhaust_temperature_kelvin"].min()
        ),
        "steps": int(steps.size),
        "saved_points_in_first_second_after_step_min_median_max": [
            int(np.min(after)),
            float(np.median(after)),
            int(np.max(after)),
        ],
        "largest_change_across_a_step_edge_relative_to_range": jumps,
        "product_against_bed_moisture_max_abs": float(
            np.max(np.abs(native["product_moisture_kg_per_kg"] - bed_moisture))
        ),
    }
    errors = {
        name: [asdict(grid_error(reference, native[name], step)) for step in GRID_STEPS_B]
        for name in OUTPUTS
    }
    errors_smooth = {
        name: [asdict(grid_error(reference, native[name], step, smooth)) for step in GRID_STEPS_B]
        for name in OUTPUTS
    }
    np.savez_compressed(folder / "grid_1s.npz", time_s=grid, **fixed)
    return {
        "native_grid": describe_grid(reference),
        "fixed_grid": {"step_s": GRID_STEP_S, "points": int(grid.size)},
        "plan_applied_max_abs_deviation_on_grid": applied,
        "stability": stability,
        "mass_balance_native": balances(native, reference),
        "mass_balance_fixed_grid": balances(fixed, grid),
        "output_ranges": {n: [float(native[n].min()), float(native[n].max())] for n in OUTPUTS},
        "grid_error": errors,
        "smooth_part": {
            "start_up_s": START_UP_S,
            "settle_s": SETTLE_S,
            "share_of_saved_points": float(smooth.mean()),
        },
        "grid_error_smooth_part": errors_smooth,
    }


def stage_b(
    out: Path, seeds: list[int], duration: float, resume: bool, edge: float, save_hint: float
) -> None:
    setup = DryerSetup()
    env = environment()
    for seed in seeds:
        target = out / f"stage_b_run{seed}.json"
        if target.exists():
            if resume:
                print(f"stage b: run {seed} exists, skipped", flush=True)
                continue
            raise SystemExit(f"{target} exists -- use --resume or another --name")
        folder = out / f"stage_b_run{seed}"
        plan = default_plan(seed, duration, edge)
        payload: dict[str, Any] = {
            **env,
            "seed": seed,
            "save_time_step_hint_s": save_hint,
            "setup": asdict(setup),
            "plan": asdict(plan),
            "plan_holds": {c.name: int(plan.schedule(c.name)[0].size) for c in plan.channels},
        }
        try:
            folder.mkdir(parents=True, exist_ok=resume)
            run = run_script(EXECUTABLE, write_dryer_script(folder, plan, setup, save_hint))
            payload["run"] = run_record(run, duration, folder)
            if run.ok:
                data = parse_export(
                    (folder / "export.txt").read_text(encoding="utf-8"),
                    phases=3,
                    compounds=len(DRYER_COMPOUNDS),
                    classes=setup.classes,
                )
                payload.update(analyse_dryer(data, plan, setup, folder))
        except Exception:  # one failing run must not discard the others
            payload["failure"] = traceback.format_exc()
            print(f"stage b: run {seed} FAILED\n{payload['failure']}", flush=True)
        write_json(target, payload)
        record = payload.get("run", {})
        print(
            f"stage b: run {seed} done, ok={record.get('ok')}, wall {record.get('wall_s', math.nan):.1f} s, "
            f"simulation {record.get('simulation_s')} s",
            flush=True,
        )


# ---------------------------------------------------------------------------------------- timing


def stage_timing(out: Path, duration: float, workers: int, save_hint: float) -> None:
    setup = DryerSetup()
    env = environment()
    physical = os.cpu_count() or 1

    def one(seed: int) -> dict[str, Any]:
        folder = out / f"timing_run{seed}"
        folder.mkdir(parents=True)
        plan = default_plan(seed, duration)
        run = run_script(EXECUTABLE, write_dryer_script(folder, plan, setup, save_hint))
        record = run_record(run, duration, folder)
        (folder / "result.dflw").unlink(missing_ok=True)
        return {"seed": seed, **record}

    alone = one(100)
    print(f"timing: alone, wall {alone['wall_s']:.1f} s, ok={alone['ok']}", flush=True)
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        together = list(pool.map(one, range(101, 101 + workers)))
    batch_wall = time.perf_counter() - t0
    print(f"timing: {workers} at once, wall {batch_wall:.1f} s", flush=True)
    peaks = [r["peak_bytes"] for r in [alone, *together] if r["peak_bytes"]]
    projection = {}
    for n in PROJECTED_RUNS:
        projection[str(n)] = {
            "one_after_another_s": n * alone["wall_s"],
            f"{workers}_at_once_s": math.ceil(n / workers) * batch_wall,
            "result_files_bytes": n * (alone["result_bytes"] or 0),
            "export_files_bytes": n * (alone["export_bytes"] or 0),
        }
    write_json(
        out / "timing.json",
        {
            **env,
            "process_seconds_per_run": duration,
            "save_time_step_hint_s": save_hint,
            "logical_processors": physical,
            "workers": workers,
            "alone": alone,
            "together": together,
            "together_all_ok": all(r["ok"] for r in together),
            "together_batch_wall_s": batch_wall,
            "peak_bytes_max": max(peaks) if peaks else None,
            "projection": projection,
        },
    )


# ------------------------------------------------------------------------------------------ pack


def model_grid_error(folder: Path, record: dict[str, Any]) -> dict[str, Any]:
    """Error of the model grid for one run of stage b, from its kept export (no Dyssol run)."""
    plan = default_plan(record["seed"], record["plan"]["duration_s"], record["plan"]["edge_s"])
    if json.loads(json.dumps(asdict(plan))) != record["plan"]:
        raise SystemExit(f"{folder}: the plan of the record is not the plan of this code")
    data = parse_export(
        (folder / "export.txt").read_text(encoding="utf-8"),
        phases=3,
        compounds=len(DRYER_COMPOUNDS),
        classes=len(record["setup"]["size_fractions"]),
    )
    reference = data["STREAM_OVERALLS:Product"].time
    native = dryer_signals(data, reference)
    smooth = smooth_part(reference, plan)
    return {
        name: {
            "whole_run": asdict(grid_error(reference, native[name], MODEL_GRID_STEP_S)),
            "smooth_part": asdict(grid_error(reference, native[name], MODEL_GRID_STEP_S, smooth)),
        }
        for name in OUTPUTS
    }


def stage_pack(name: str) -> None:
    base = runs_dir()
    payload: dict[str, Any] = {
        "_provenance": provenance(NO_HEAT_NETWORK, ignore_paths=[RUNS_DIR / f"{name}.json"]),
        "runs_folder": str(base),
        "packed": {key: "/".join(source) for key, source in PACKED.items()},
        "model_grid_step_s": MODEL_GRID_STEP_S,
        "model_grid_error": {},
        "kept_files": {},
        "materials_database": {
            "sha256": sha256_of(MATERIALS_DB),
            "entries": database_entries(
                MATERIALS_DB.read_text(encoding="utf-8", errors="replace"), DRYER_COMPOUNDS
            ),
        },
        "dryer_unit_as_saved_by_dyssol": unit_parameters(
            base / "probe_v3" / "stage_b_run0" / "result.dflw", "X_eq"
        ),
    }
    for key, (folder, record_name) in PACKED.items():
        record = json.loads((base / folder / f"{record_name}.json").read_text(encoding="utf-8"))
        node = payload
        *parents, leaf = key.split("/")
        for parent in parents:
            node = node.setdefault(parent, {})
        node[leaf] = record
        run_folder = base / folder / record_name
        if run_folder.is_dir():
            payload["kept_files"][key] = {
                file: {
                    "bytes": (run_folder / file).stat().st_size,
                    "sha256": sha256_of(run_folder / file),
                }
                for file in KEPT_FILES
                if (run_folder / file).exists()
            }
        if record.get("run", {}).get("ok") and "plan" in record:
            payload["model_grid_error"][key] = model_grid_error(run_folder, record)
        print(f"pack: {key} from {folder}/{record_name}", flush=True)
    write_artifact(name, payload)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stage", required=True, choices=("a", "b", "timing", "pack"))
    parser.add_argument(
        "--name", required=True, help="output folder below the runs folder; pack: the artifact"
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--duration", type=float, default=3600.0)
    parser.add_argument("--timing-duration", type=float, default=7200.0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--edge", type=float, default=1e-3)
    parser.add_argument("--save-hint", type=float, default=0.0)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    require_clean_tree()
    if args.stage == "pack":
        stage_pack(args.name)
        return
    out = runs_dir() / args.name
    out.mkdir(parents=True, exist_ok=True)
    if args.stage == "a":
        stage_a(out)
    elif args.stage == "b":
        stage_b(out, args.seeds, args.duration, args.resume, args.edge, args.save_hint)
    else:
        stage_timing(out, args.timing_duration, args.workers, args.save_hint)


if __name__ == "__main__":
    main()
