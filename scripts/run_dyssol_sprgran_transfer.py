"""Transfer study on the stock spray granulator of Dyssol: the Dyssol stages.

Design and pre-registered reading: ``docs/NN_dyssol_sprgran_transfer.md``. The runs are
:class:`twinlink_ml.dyssol_dynamic.spray_transfer.TransferRun`; the chain of the probe of Befund
137 (``run_dyssol_sprgran_probe.py``: start check, signals, balances, database supplement) is
imported, not copied. Nothing here comes from a plant or a partner model.

Stages
------
``--stage database``
    Writes the supplemented copy of the materials database into the output folder (as the probe
    of Befund 137 does; the installed file is never written).
``--stage probe [--resume] [--dry-seconds s] [--workers n]``
    The probe of section 12 of the design: batch 1 and batch 2 (four ``DyssolC`` processes at
    once each), then the two runs of batch 1 that took longest, each alone. The runs are the
    units: a finished run is written at once, ``--resume`` skips it, a failing run is recorded
    and does not stop the others. ``--dry-seconds`` cuts every run to that process time (the dry
    run over all units; own ``--name``). Before the stage one ``DyssolC --version``; a start that
    has not begun its job after 2 min is stopped and nothing more is started (licence dialog,
    rule of the project lead of 2026-12-02). The result file is deleted after its size is
    recorded; the export is kept gzipped, the 1 s and the 25 s grid as ``.npz``.
``--stage data [--resume] [--dry-seconds s] [--workers n]``
    The 84 runs of the pools of section 5 (simulation S, plants P-small, P-large and PP), four
    at once, with the run length, class width and test form that the probe fixed (YAML). A run
    that stuck, was stopped at its limit or failed is replaced by the next reserve seed of its
    pool (in both plants, where two pools are paired); the stop rule of section 4 ends the stage
    with a record. ``--dry-seconds``: the dry run over all units, nothing is replaced.
    A run that was stopped at its wall-time limit while other work ran on the machine (windows
    in the YAML, ``data.foreign_load``; decision of the project lead of 2026-12-04) is not
    replaced: its record is set aside as ``<run>.foreign_load_<n>.json`` and it is computed
    again. The records are read at the start of a call, so a run that failed in an earlier call
    is replaced as well.
``--stage data-pools --pools <names> [--workers n]``
    A second call next to a running ``data`` call, into the same folder (decision of the project
    lead of 2026-12-03: eight processes, without stopping the running call): the runs of the
    last pools of the order, the short ones first. A run is started only while the main call
    still has ``AHEAD_RUNS`` runs to start before it reaches these pools; what is not started is
    left to the main call, which also makes every replacement. A file ``stop_data_pools`` in
    the folder ends the starts.
``--stage data-ahead --pools <names> --seeds <reserve seeds> [--workers n]``
    Reserve runs computed ahead of their use, in a folder of their own (project lead,
    2026-12-04: the starts of ``DyssolC`` that are still to come are brought into the time in
    which a dialog of the licence can be acknowledged). A running ``data`` call starts the
    reserve runs of a replaced run only after its round, and a second call in its folder would
    collide with it (it removes a run folder that has no record). The folder must hold the
    supplemented database (``--stage database``) and no other run. The runs are those the data
    stage would make of these seeds; whether they are used is decided and documented apart.
``--stage data-beside [--workers n]``
    A call next to a ``data`` call that has halted after a start that hung and still computes
    its running runs (project lead, 2026-12-04, as ``data-ahead``). The halted call starts
    nothing more, so this call starts, in one round, what is left: the runs without a record
    and without a folder, the runs whose start never began, and the reserve runs of the runs
    that failed by the records so far. A run whose folder exists without a record is being
    computed by the other call and is left alone. It replaces nothing after its round and writes
    no summary of the members: ``--stage data --resume`` does that from the records once every
    call has ended.
``--stage design --data-name <folder> [--design-of main|pp] [--resume] [--dry-seconds s] [--workers n]``
    Only after the gate stayed open. The star design of arm E (section 6 of the design): the
    simulation at the 7 points of the box of the three constants on every test plan and every
    calibration plan of the main plants (the seeds of ``data_members.json`` in the folder of the
    data stage), 112 runs without the disturbances of the plant runs, the test plans first. The
    materials database is the file of the data stage, copied. A run that failed (stuck, stopped
    at its limit, no export) is computed once more; it has no reserve, since its plan is that of
    plant runs that exist. If it fails again the stage ends with its name in
    ``design_members.json`` and reports. ``--dry-seconds``: the dry run over all units.
    ``--design-of pp``: the same on the plans of the pilot plant (tuning pool and check pool,
    84 runs, own ``--name``), for the tuning of arm F.
``--stage design-replace --name <folder of the design stage> --data-name <folder> [--dry-seconds s]``
    Only for a folder whose design stage ended with runs that failed twice (setting 50 of the
    design document): each such run is computed at a point moved by 0.02 in the coordinates of
    the box, candidate by candidate, until one finishes; ``design_replacements.json`` names the
    replacements, and the surfaces of those plans are solved from their 7 points as they are.
    ``--dry-seconds``: the first candidate of every failed run in a folder beside ``--name``.
``--stage surface-check-replace --name <folder of the check> --data-name <folder> [--dry-seconds s]``
    The same for a direct run of the check of the surface that failed twice (setting 51): it is
    computed one step beside its calibrated constants, ``check_replacements.json`` names the
    replacement, and the surface is compared with it at that point.
``--stage surface-check --data-name <folder> --design-name <folder> [--resume] [--dry-seconds s]``
    The check of the response surface (section 6 of the design, point 5). First, without Dyssol,
    arm E is calibrated on P-large for n = 8, seed 1, a sampling error of 2 % and each of the
    three sampling intervals (``calibration.json`` in the output folder). Then the simulation is
    run directly at the calibrated constants on the 8 test plans (24 runs, no disturbances, the
    database of the data stage). Failed runs as in ``design``.
``--stage surface-pack --design-name <folder> --artifact <name>``
    No Dyssol run. Surface minus direct run per interval, test plan and target, and whether E is
    evaluated for an interval: it is not where the median over the test plans of the difference
    in d50, taken on the change over 2 h from every anchor (the anchored prediction of the
    reading), exceeds a third of the threshold of d50 of the cell.
``--stage surface-check-efg --data-name <folder> --design-name <folder> --training-artifact <name> [--resume] [--dry-seconds s]``
    The check of the surface at the constants of arm E_g (section 33 of the design, settings 60
    to 66). No fit: per plant four calibrations are taken from the training artifact of the
    stage ``training-efg`` (the lowest, the middle and the highest calibrated overspray, and the
    middle one among those with the elutriation share at no bound) and written to
    ``calibration.json``. Then the simulation is run directly at the constants of each set on
    the 8 test plans (64 runs, no disturbances, at most 4 ``DyssolC`` processes). Failed runs
    as in ``surface-check``; ``surface-check-replace`` works on the folder as it is.
``--stage surface-pack-efg --design-name <folder> --artifact <name>``
    No Dyssol run. Surface minus direct run per set, sampling interval, test plan and target.
    Each set is compared in the six cells of its plant with a third of the threshold of d50 of
    the cell (the number of ``surface-pack`` at the sampling interval of the cell); a cell in
    which a set of its plant fails is named as concerned.
``--stage precheck --artifact <name>``
    No Dyssol run, no fit. From the test pools of the two plants in the folder of the data
    stage: floor, persistence and threshold of every target in the twelve cells (section 9.2 of
    the design; sampling errors and sensor noise of the five seeds), which targets are not read,
    the spread of the targets per pool and the change of the sizes between samples. The
    thresholds are entered by an own commit before the tuning stage; if the median of the bed is
    not read in any cell the study stops.
``--stage probe-pack --artifact <name> [--dry-name <folder>]``
    No Dyssol run. Collects the records into ``artifacts/runs/<artifact>.json`` and reads the
    rules of the design from them: class width, test form, projection against the budget and
    run length, memory, runs that stuck, whether the drifting feed compositions were applied.

Output of the stages before ``probe-pack``: ``$TWINLINK_RUNS_DIR/<name>/`` (default
``C:/twinlink_runs/<branch>/<name>/``), never overwritten. Clean tree required; start with
``tools/run_here.sh scripts/run_dyssol_sprgran_transfer.py ...``. No Python file may lie in a run
folder: DyssolC imports every ``.py`` it finds next to the script it runs.
"""

from __future__ import annotations

import argparse
import ctypes
import gzip
import hashlib
import json
import math
import re
import shutil
import sys
import threading
import time
import traceback
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from numpy.typing import NDArray

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "verify"))
sys.path.insert(0, str(ROOT / "scripts"))

import run_dyssol_sprgran_probe as base  # noqa: E402
from _common import (  # noqa: E402
    NO_HEAT_NETWORK,
    RUNS_DIR,
    provenance,
    require_clean_tree,
    write_artifact,
)

from twinlink_ml.dyssol_dynamic.export import Series, parse_export, uniform_grid  # noqa: E402
from twinlink_ml.dyssol_dynamic.runner import (  # noqa: E402
    STOPPED_BY_RULE,
    TIMEOUT_RETURNCODE,
    run_script,
)
from twinlink_ml.dyssol_dynamic.spray_granulator import (  # noqa: E402
    SprayGranulatorSetup,
    spray_granulator_script,
)
from twinlink_ml.dyssol_dynamic.spray_transfer import (  # noqa: E402
    BATCH,
    PAIRED_POOLS,
    PLANTS,
    POOLS,
    STAR_BOX,
    TRANSFER_FORMS,
    StudySettings,
    StudyStopError,
    TransferRun,
    UnitConstants,
    alone_run,
    check_runs,
    choose_test_form,
    class_width_rule,
    constants_key,
    pool_runs,
    probe_programme,
    projection,
    star_points,
    star_runs,
    study_members,
)
from twinlink_ml.dyssol_dynamic.transfer_data import calibration_order  # noqa: E402
from twinlink_ml.dyssol_dynamic.transfer_plant import (  # noqa: E402
    INLINE_TARGETS,
    SAMPLE_INTERVALS_S,
    SAMPLING_ERRORS,
    SIZE_HORIZON_S,
    SIZE_TARGETS,
    STUDY_SEEDS,
    cell_thresholds,
    exact_view,
    plant_view,
    run_yardsticks,
)
from twinlink_ml.dyssol_dynamic.transfer_surface import (  # noqa: E402
    PARAMETERS,
    REPLACEMENT_STEP,
    Calibration,
    PlanSurface,
    calibrate_views,
    coverage_sets,
    from_unit,
    moved_candidates,
    plan_surface,
    replacement_candidates,
    star_plan_runs,
    surface_difference,
)
from twinlink_ml.dyssol_steady.materials import compound_names, sha256_of  # noqa: E402

chain = base.chain
CONFIG = ROOT / "conf" / "dyssol_dynamic" / "dyssol_sprgran_transfer.yaml"
MODEL_GRID_STEP_S = base.MODEL_GRID_STEP_S
FINE_GRID_STEP_S = base.FINE_GRID_STEP_S
SAMPLE_STEP_S = 900.0
"""Shortest sampling interval of the study (15 min)."""
STUCK_REPEATS = 20
"""A run whose last logged process time was printed more often than this did not get past it
(rule of Befund 137)."""
MEMORY_SHARE = 0.8
VAPOUR, SOLID = 3, 1
"""Columns of the compounds (gas, solid, liquid, vapour) in a stream's composition."""
SIZE_NAMES = ("bed_d10_m", "bed_d50_m", "bed_d90_m")
KEPT_FILES = base.KEPT_FILES


# ------------------------------------------------------------------------------------- utilities


def total_memory_bytes() -> int | None:
    """Physical memory of the machine (Windows only)."""
    if sys.platform != "win32":
        return None

    class Status(ctypes.Structure):
        _fields_ = [  # noqa: RUF012
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    status = Status()
    status.dwLength = ctypes.sizeof(Status)
    kernel32 = ctypes.WinDLL("kernel32")  # type: ignore[attr-defined,unused-ignore]
    if not kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return None
    return int(status.ullTotalPhys)


def write_script(folder: Path, run: TransferRun, database: Path) -> Path:
    if list(folder.glob("*.py")):
        raise SystemExit(f"{folder} holds a Python file -- DyssolC would import it")
    keys = {name: key for key, name in compound_names(database).items()}
    script = folder / "script.txt"
    script.write_text(
        spray_granulator_script(
            run.setup(),
            run.plan(),
            compound_keys=keys,
            materials_db=chain.windows(database),
            models_dir=chain.windows(chain.UNITS_DIR),
            result=chain.windows(folder / "result.dflw"),
            export=chain.windows(folder / "export.txt"),
            drift=run.disturbance()[0],
        ),
        encoding="utf-8",
    )
    return script


LIVE_STUCK_REPEATS = 60
"""A run started with ``stop_when_stuck`` is stopped as soon as its last process time has
been printed more often than this (setting 52: no finished run printed a time twice, a
stuck one prints its last time about every 5 s until its wall-time limit)."""


def stands_still(log: str) -> bool:
    """Whether the last process time of a log was printed more than LIVE_STUCK_REPEATS times."""
    return bool(logged_times(log)["times_the_last_one_was_logged"] > LIVE_STUCK_REPEATS)


def logged_times(log: str) -> dict[str, Any]:
    """How often Dyssol printed a process time, and how often the last one (a stuck run)."""
    times = re.findall(r"^\s*([0-9.]+) \[s\]\s*$", log, flags=re.MULTILINE)
    repeats = times.count(times[-1]) if times else 0
    return {
        "logged_times": len(times),
        "last_logged_process_s": float(times[-1]) if times else None,
        "times_the_last_one_was_logged": repeats,
        "stuck": repeats > STUCK_REPEATS,
    }


# --------------------------------------------------------------------------------------- signals


def transfer_signals(
    data: dict[str, Series], t: NDArray[np.float64], setup: SprayGranulatorSetup
) -> dict[str, NDArray[np.float64]]:
    """The signals of the probe of Befund 137 and the two feed compositions that can drift."""
    out = base.granulator_signals(data, t, setup)
    out["gas_vapour_fraction_in"] = chain.on(data["STREAM_COMPOUNDS:Gas"], t)[:, VAPOUR]
    out["suspension_solid_fraction_in"] = chain.on(data["STREAM_COMPOUNDS:Spray"], t)[:, SOLID]
    return out


def planned_compositions(
    run: TransferRun, t: NDArray[np.float64]
) -> dict[str, NDArray[np.float64]]:
    """Feed compositions as the script of the run writes them, at the times ``t``."""
    setup = run.setup()
    drift = run.disturbance()[0]
    if drift is None:
        return {
            "gas_vapour_fraction_in": np.full(t.size, setup.gas_vapour_fraction),
            "suspension_solid_fraction_in": np.full(t.size, setup.suspension_solid_fraction),
        }
    return {
        "gas_vapour_fraction_in": np.array(drift.at("gas_vapour_fraction", list(t))),
        "suspension_solid_fraction_in": np.array(drift.at("suspension_solid_fraction", list(t))),
    }


def analyse(
    data: dict[str, Series], run: TransferRun, thermal: dict[str, float], folder: Path
) -> dict[str, Any]:
    """What the probe reports of a finished run; the 1 s and the 25 s grid are written."""
    setup, plan = run.setup(), run.plan()
    reference = data["STREAM_OVERALLS:Product"].time
    native = transfer_signals(data, reference, setup)
    grids = {
        "1s": uniform_grid(plan.duration_s, FINE_GRID_STEP_S),
        "25s": uniform_grid(plan.duration_s, MODEL_GRID_STEP_S),
    }
    fixed = {key: transfer_signals(data, grid, setup) for key, grid in grids.items()}
    for key, grid in grids.items():
        arrays = {n: v for n, v in fixed[key].items() if not n.startswith("_")}
        np.savez_compressed(folder / f"grid_{key}.npz", time_s=grid, **arrays)
    fine = fixed["1s"]
    planned = planned_compositions(run, grids["1s"])
    samples = np.arange(0.0, plan.duration_s + 1e-9, SAMPLE_STEP_S)
    finite = {n: bool(np.all(np.isfinite(native[n]))) for n in base.OUTPUTS}
    return {
        "native_grid": chain.describe_grid(reference),
        "plan_applied_max_abs_deviation_on_1s_grid": {
            c.name: float(np.max(np.abs(fine[c.name] - plan.applied(c.name, grids["1s"]))))
            for c in plan.channels
        },
        "feed_compositions": {
            name: {
                "planned_min_max": [float(series.min()), float(series.max())],
                "exported_min_max": [float(fine[name].min()), float(fine[name].max())],
                "max_abs_deviation_on_1s_grid": float(np.max(np.abs(fine[name] - series))),
            }
            for name, series in planned.items()
        },
        "all_values_finite": all(finite.values()),
        "not_finite": [n for n, ok in finite.items() if not ok],
        "balances_native": base.balances(native, reference, thermal),
        "first_last": {n: [float(native[n][0]), float(native[n][-1])] for n in base.OUTPUTS},
        "min_max_after_900_s": {
            n: [
                float(np.nanmin(fine[n][grids["1s"] >= min(900.0, 0.5 * plan.duration_s)])),
                float(np.nanmax(fine[n][grids["1s"] >= min(900.0, 0.5 * plan.duration_s)])),
            ]
            for n in base.OUTPUTS
        },
        "top_class_share_at_end": float(base.bed_distribution(data, reference[-1:], setup)[0, -1]),
        "samples": {
            "time_s": [float(v) for v in samples],
            **{n: [float(v) for v in np.interp(samples, grids["1s"], fine[n])] for n in SIZE_NAMES},
        },
    }


# ---------------------------------------------------------------------------------------- stages


def run_one(out: Path, run: TransferRun, resume: bool, workers: int, env: dict[str, Any]) -> None:
    """One run: script, ``DyssolC``, record. Nothing of another run is touched."""
    target = out / f"{run.name}.json"
    if base.HALT.is_set():
        print(f"{run.name}: not started, an earlier start hung", flush=True)
        return
    if target.exists():
        if not resume:
            raise SystemExit(f"{target} exists -- use --resume or another --name")
        earlier = sorted(out.glob(f"{run.name}.never_started_*.json"))
        if base.never_started(base.read_json(target)) and len(earlier) + 1 < base.MAX_ATTEMPTS:
            target.rename(out / f"{run.name}.never_started_{len(earlier) + 1}.json")
            print(f"{run.name}: never started in attempt {len(earlier) + 1}, repeated", flush=True)
        else:
            print(f"{run.name}: exists, skipped", flush=True)
            return
    folder = out / run.name
    database = base.database_path(out, "supplemented")
    drift, ambient = run.disturbance()
    payload: dict[str, Any] = {
        **env,
        "spec": asdict(run),
        "constants": asdict(run.constants()),
        "setup": asdict(run.setup()),
        "plan": asdict(run.plan()),
        "plan_holds": {
            c.name: int(run.plan().schedule(c.name)[0].size) for c in run.plan().channels
        },
        "ambient_kelvin": ambient,
        "drift": None if drift is None else asdict(drift),
        "database_sha256": sha256_of(database),
        "workers": workers,
        "attempts_that_never_started": len(list(out.glob(f"{run.name}.never_started_*.json"))),
    }
    try:
        if folder.exists():  # left by an interrupted attempt: no record was written for it
            shutil.rmtree(folder)
        folder.mkdir(parents=True)
        limit = base.DEFAULT_WALL_LIMIT_S if run.wall_limit_s is None else run.wall_limit_s
        done = run_script(
            chain.EXECUTABLE,
            write_script(folder, run, database),
            timeout_s=limit,
            start_timeout_s=base.START_LIMIT_S,
            stop_when=stands_still if env.get("stop_when_stuck") else None,
        )
        payload["run"] = chain.run_record(done, run.duration_s, folder)
        payload["run"]["wall_limit_s"] = limit
        by_rule = STOPPED_BY_RULE in done.messages
        payload["run"]["stopped_at_wall_limit"] = (
            done.returncode == TIMEOUT_RETURNCODE and not by_rule
        )
        if env.get("stop_when_stuck"):
            payload["run"]["stopped_when_stuck"] = by_rule
        payload["run"].update(logged_times((folder / "dyssol.log").read_text(encoding="utf-8")))
        payload["messages"] = base.message_summary(done.messages)
        if base.never_started(payload):
            base.HALT.set()
        (folder / "result.dflw").unlink(missing_ok=True)
        shutil.rmtree(folder / "cache", ignore_errors=True)
        export = folder / "export.txt"
        on_grid = math.isclose(run.duration_s % MODEL_GRID_STEP_S, 0.0, abs_tol=1e-9)
        if done.returncode == 0 and export.exists() and on_grid:
            started = time.perf_counter()
            text = export.read_text(encoding="utf-8")
            data = parse_export(text, phases=3, compounds=4, classes=run.setup().classes)
            payload.update(analyse(data, run, base.thermal_constants(database), folder))
            with gzip.open(folder / "export.txt.gz", "wt", encoding="utf-8") as packed:
                packed.write(text)
            export.unlink()
            payload["export_sha256"] = hashlib.sha256(text.encode("utf-8")).hexdigest()
            payload["export_gz_bytes"] = (folder / "export.txt.gz").stat().st_size
            payload["analysis_wall_s"] = time.perf_counter() - started
    except Exception:  # one failing run must not discard the others
        payload["failure"] = traceback.format_exc()
        print(f"{run.name}: FAILED\n{payload['failure']}", flush=True)
    chain.write_json(target, payload)
    record = payload.get("run", {})
    print(
        f"{run.name}: done, return code {record.get('returncode')}, "
        f"wall {record.get('wall_s', math.nan):.1f} s, simulation {record.get('simulation_s')} s, "
        f"messages {payload.get('messages', {}).get('lines')}",
        flush=True,
    )


def run_group(
    out: Path, group: str, runs: list[TransferRun], workers: int, resume: bool, env: dict[str, Any]
) -> None:
    """The runs of one group in a pool of ``workers`` processes, and the wall time of the group."""
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(lambda run: run_one(out, run, resume, workers, env), runs))
    if base.HALT.is_set():
        raise SystemExit(
            f"a start of DyssolC hung for {base.START_LIMIT_S:g} s -- "
            f"the rest of the stage was not started (group {group})"
        )
    summary = out / f"group_{group}.json"
    if not summary.exists():
        chain.write_json(
            summary,
            {
                "group": group,
                "workers": workers,
                "runs": [run.name for run in runs],
                "wall_s": time.perf_counter() - started,
                "resumed": resume,
            },
        )


def longest_of(out: Path, runs: list[TransferRun], count: int = 2) -> list[TransferRun]:
    """The ``count`` runs that took longest among those that finished (by their records)."""
    walls = {}
    for run in runs:
        record = base.read_json(out / f"{run.name}.json").get("run", {})
        if record.get("returncode") == 0:
            walls[run.name] = record["wall_s"]
    chosen = sorted(walls, key=lambda name: -walls[name])[:count]
    return [run for run in runs if run.name in chosen]


def stage_probe(out: Path, workers: int, resume: bool, dry_seconds: float | None) -> None:
    if workers > BATCH:
        raise SystemExit(f"at most {BATCH} DyssolC processes at once")
    if not (out / base.SUPPLEMENTED_DB).exists():
        raise SystemExit("run --stage database first")
    runs = list(probe_programme())
    if dry_seconds is not None:
        # a dry run is stopped after 2 s of wall time per process second plus two minutes
        runs = [
            replace(run, duration_s=dry_seconds, wall_limit_s=2.0 * dry_seconds + 120.0)
            for run in runs
        ]
    base.require_dyssol_start()
    env = {**chain.environment(), "memory_total_bytes": total_memory_bytes()}
    for batch in ("batch1", "batch2"):
        run_group(out, batch, [run for run in runs if run.pool == batch], workers, resume, env)
    first = [run for run in runs if run.pool == "batch1"]
    alone = [alone_run(run) for run in longest_of(out, first)]
    run_group(out, "alone", alone, 1, resume, env)


def load_settings() -> StudySettings:
    """What the probe fixed, from the YAML; a stage does not run while an entry is null."""
    probe = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))["probe"]
    keys = ("duration_s", "class_width_m", "test_form", "wall_limit_s")
    missing = [key for key in keys if probe.get(key) is None]
    if missing:
        raise SystemExit(f"{CONFIG.name}: {missing} not set -- enter the outcome of the probe")
    return StudySettings(
        duration_s=float(probe["duration_s"]),
        class_width_m=float(probe["class_width_m"]),
        test_form=str(probe["test_form"]),
        wall_limit_s=float(probe["wall_limit_s"]),
    )


def run_failed(record: dict[str, Any]) -> bool:
    """A run that has to be replaced: stuck, stopped at its limit, failed or not analysed."""
    return not finished(record) or bool(record["run"].get("stuck")) or "failure" in record


FOREIGN_LOAD = "foreign_load"
"""Part of the name of a record that was set aside by the rule of the foreign load."""


def foreign_load_windows() -> list[tuple[float, float]]:
    """Times (seconds of the epoch) in which other work ran on the machine (YAML, ``data``)."""
    data = yaml.safe_load(CONFIG.read_text(encoding="utf-8")).get("data") or {}
    return [
        (
            datetime.fromisoformat(str(window["from"])).timestamp(),
            datetime.fromisoformat(str(window["to"])).timestamp(),
        )
        for window in data.get("foreign_load") or []
    ]


def cut_under_foreign_load(
    record: dict[str, Any], ended_at: float, windows: list[tuple[float, float]]
) -> bool:
    """A run that was stopped at its wall-time limit while other work ran on the machine.

    Decision of the project lead of 2026-12-04: such a run does not count as stuck, uses no
    reserve and is computed again. A run that stuck (the last process time printed more than 20
    times) or never started is not meant. ``ended_at``: when its record was written.
    """
    run = record.get("run", {})
    if not run.get("stopped_at_wall_limit") or run.get("stuck") or base.never_started(record):
        return False
    began = ended_at - float(run["wall_s"])
    return any(began < end and ended_at > start for start, end in windows)


DATA_WORKERS_MAX = 8
"""``data``: processes at once at most. Four by default; eight (the physical cores of the
machine) by decision of the project lead of 2026-12-03 for the data stage."""


def stage_data(out: Path, workers: int, resume: bool, dry_seconds: float | None) -> None:
    if workers > DATA_WORKERS_MAX:
        raise SystemExit(f"at most {DATA_WORKERS_MAX} DyssolC processes at once")
    if not (out / base.SUPPLEMENTED_DB).exists():
        raise SystemExit("run --stage database first")
    settings = load_settings()
    pools = {pool.name: pool for pool in POOLS}
    if not resume and list(out.glob("*_[0-9]*.json")):
        raise SystemExit(f"{out} holds records -- use --resume or another --name")
    # DyssolC is started (the check, and its version for the records) only once a run is to be
    # made: a call that only reads the records and writes the members makes no start
    env: dict[str, Any] | None = None
    started = time.perf_counter()
    failed: dict[str, set[int]] = {name: set() for name in pools}
    windows = foreign_load_windows()
    while True:
        try:
            members = study_members(failed)
        except StudyStopError as stop:
            lost = {name: sorted(seeds) for name, seeds in failed.items() if seeds}
            chain.write_json(
                out / f"data_stopped_{int(time.time())}.json", {"reason": str(stop), "failed": lost}
            )
            raise SystemExit(f"stop rule of the design: {stop}") from None
        runs = [
            run
            for name, seeds in members.items()
            for run in pool_runs(pools[name], settings, seeds)
        ]
        if dry_seconds is not None:
            runs = [
                replace(run, duration_s=dry_seconds, wall_limit_s=2.0 * dry_seconds + 120.0)
                for run in runs
            ]

        def record_of(run: TransferRun) -> dict[str, Any] | None:
            path = out / f"{run.name}.json"
            return base.read_json(path) if path.exists() else None

        if dry_seconds is None:
            # the records as they are, also those of an earlier call: first the runs that were
            # cut under foreign load (set aside, computed again), then the runs to be replaced
            for run in runs:
                path = out / f"{run.name}.json"
                earlier = len(list(out.glob(f"{run.name}.{FOREIGN_LOAD}_*.json")))
                if (
                    path.exists()
                    and earlier + 1 < base.MAX_ATTEMPTS
                    and cut_under_foreign_load(base.read_json(path), path.stat().st_mtime, windows)
                ):
                    path.rename(out / f"{run.name}.{FOREIGN_LOAD}_{earlier + 1}.json")
                    print(
                        f"{run.name}: stopped at its limit under foreign load "
                        f"(attempt {earlier + 1}), computed again",
                        flush=True,
                    )
            new = [
                run
                for run in runs
                if (record := record_of(run)) is not None
                and not base.never_started(record)
                and run_failed(record)
                and run.seed not in failed[run.pool]
            ]
            if new:
                for run in new:
                    failed[run.pool].add(run.seed)
                continue
        todo = [
            run for run in runs if (record := record_of(run)) is None or base.never_started(record)
        ]
        if not todo:
            break
        rounds = len(list(out.glob("group_data_round_*.json")))
        if env is None:
            base.require_dyssol_start()
            env = {**chain.environment(), "memory_total_bytes": total_memory_bytes()}
        run_group(out, f"data_round_{rounds + 1}", todo, workers, True, env)
        if dry_seconds is not None:  # a dry run replaces nothing
            for run in runs:
                record = record_of(run)
                if record is not None and run_failed(record):
                    failed[run.pool].add(run.seed)
            break
    summary = out / "data_members.json"
    if not summary.exists():
        chain.write_json(
            summary,
            {
                "settings": asdict(settings),
                "dry_seconds": dry_seconds,
                "members": {name: list(seeds) for name, seeds in members.items()},
                "replaced": {name: sorted(seeds) for name, seeds in failed.items() if seeds},
                "wall_s_of_this_call": time.perf_counter() - started,
                "resumed": resume,
            },
        )


AHEAD_RUNS = 12
"""``data-pools``: a run is started only while the main call has this many runs left to start
before it reaches the pools of the second call (three rounds of its four processes)."""
STOP_FILE = "stop_data_pools"
"""A file of this name in the output folder: the second call starts nothing more."""


def not_started(out: Path, runs: list[TransferRun]) -> list[TransferRun]:
    """The runs of which the folder holds neither a record nor a run folder."""
    return [
        run
        for run in runs
        if not (out / f"{run.name}.json").exists() and not (out / run.name).exists()
    ]


def stage_data_pools(out: Path, names: list[str], workers: int) -> None:
    """Runs of the last pools of a running ``data`` call, by a second call next to it.

    The main call works through the pools in their order with four processes and skips a run
    whose record it finds. This call takes pools from the end of that order (``names``, a tail of
    the order) and starts a run of them only while the main call still has ``AHEAD_RUNS`` runs
    of the pools before them to start, so that the run has ended before the main call arrives.
    It replaces nothing (the main call does, from the records) and writes no summary of the
    members. A file ``STOP_FILE`` in the folder ends the starts; running runs finish.
    """
    if workers > BATCH:
        raise SystemExit(f"at most {BATCH} DyssolC processes at once in a call")
    if not (out / base.SUPPLEMENTED_DB).exists():
        raise SystemExit("run --stage database first")
    order = [pool.name for pool in POOLS]
    if not names or names != order[-len(names) :]:
        raise SystemExit(f"--pools must be a tail of the order of the pools: {order}")
    settings = load_settings()
    pools = {pool.name: pool for pool in POOLS}
    members = study_members({name: set() for name in pools})
    # the short runs (test form) first, then the long ones
    by_cost = sorted(names, key=lambda name: pools[name].role != "test")
    mine = [run for name in by_cost for run in pool_runs(pools[name], settings, members[name])]
    before = [
        run
        for name in order
        if name not in names
        for run in pool_runs(pools[name], settings, members[name])
    ]
    base.require_dyssol_start()
    env = {**chain.environment(), "memory_total_bytes": total_memory_bytes()}
    started = time.perf_counter()
    begun: list[str] = []
    lock = threading.Lock()

    def one(run: TransferRun) -> None:
        with lock:  # the check and the claim of the run folder by one thread at a time
            if base.HALT.is_set():
                print(f"{run.name}: not started, an earlier start hung", flush=True)
                return
            if (out / STOP_FILE).exists():
                print(f"{run.name}: not started, {STOP_FILE} is set", flush=True)
                return
            ahead = len(not_started(out, before))
            if ahead < AHEAD_RUNS:
                print(
                    f"{run.name}: left to the main call ({ahead} runs before these pools are "
                    "not started yet)",
                    flush=True,
                )
                return
            if not not_started(out, [run]):
                print(f"{run.name}: record or run folder exists, skipped", flush=True)
                return
            (out / run.name).mkdir(parents=True)
            begun.append(run.name)
        run_one(out, run, False, workers, env)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(one, mine))
    chain.write_json(
        out / f"group_data_pools_{len(list(out.glob('group_data_pools_*.json'))) + 1}.json",
        {
            "group": "data_pools",
            "pools": names,
            "workers": workers,
            "ahead_runs": AHEAD_RUNS,
            "runs": begun,
            "left_to_the_main_call": [run.name for run in mine if run.name not in begun],
            "wall_s": time.perf_counter() - started,
        },
    )
    if base.HALT.is_set():
        raise SystemExit(
            f"a start of DyssolC hung for {base.START_LIMIT_S:g} s -- "
            "the rest of the pools was not started"
        )


SHORT_FIRST = ("p_small_test", "p_large_test", "pp_check", "pp_tuning")
"""``data-beside``: the pools whose runs are started first, so that processes get free early."""


def stage_data_beside(out: Path, workers: int) -> None:
    """What a halted ``data`` call left to start, next to the runs it still computes."""
    if workers > DATA_WORKERS_MAX:
        raise SystemExit(f"at most {DATA_WORKERS_MAX} DyssolC processes at once")
    if not (out / base.SUPPLEMENTED_DB).exists():
        raise SystemExit("run --stage database first")
    if (out / "data_members.json").exists():
        raise SystemExit(f"{out} holds the summary of a finished data stage")
    settings = load_settings()
    pools = {pool.name: pool for pool in POOLS}
    windows = foreign_load_windows()

    def record_of(name: str) -> dict[str, Any] | None:
        path = out / f"{name}.json"
        return base.read_json(path) if path.exists() else None

    failed: dict[str, set[int]] = {name: set() for name in pools}
    for pool in POOLS:
        for seed in (*pool.seeds(), *pool.seeds(reserve=True)):
            path = out / f"{pool.name}_{seed}.json"
            record = record_of(f"{pool.name}_{seed}")
            if (
                record is not None
                and not base.never_started(record)
                and run_failed(record)
                # left to --stage data --resume, which computes it again without a reserve
                and not cut_under_foreign_load(record, path.stat().st_mtime, windows)
            ):
                failed[pool.name].add(seed)
    try:
        members = study_members(failed)
    except StudyStopError as stop:
        raise SystemExit(f"stop rule of the design: {stop}") from None
    runs = [
        run for name, seeds in members.items() for run in pool_runs(pools[name], settings, seeds)
    ]
    computing = [
        run.name for run in runs if record_of(run.name) is None and (out / run.name).exists()
    ]
    todo = [
        run
        for run in runs
        if ((record := record_of(run.name)) is None and not (out / run.name).exists())
        or (record is not None and base.never_started(record))
    ]
    todo.sort(key=lambda run: run.pool not in SHORT_FIRST)
    print(f"replaced so far: { {k: sorted(v) for k, v in failed.items() if v} }", flush=True)
    print(f"left to the other call (folder without a record): {computing}", flush=True)
    print(f"to start here: {[run.name for run in todo]}", flush=True)
    if not todo:
        return
    base.require_dyssol_start()
    env = {**chain.environment(), "memory_total_bytes": total_memory_bytes()}
    number = len(list(out.glob("group_data_beside_*.json"))) + 1
    run_group(out, f"data_beside_{number}", todo, workers, True, env)


def stage_data_ahead(out: Path, names: list[str], seeds: list[int], workers: int) -> None:
    """Reserve runs of pools, computed ahead in a folder that holds no other run."""
    if workers > BATCH:
        raise SystemExit(f"at most {BATCH} DyssolC processes at once in a call")
    if not (out / base.SUPPLEMENTED_DB).exists():
        raise SystemExit("run --stage database first")
    pools = {pool.name: pool for pool in POOLS}
    unknown = [name for name in names if name not in pools]
    if unknown or not names or not seeds:
        raise SystemExit(f"--pools and --seeds are required; unknown pools: {unknown}")
    settings = load_settings()
    runs: list[TransferRun] = []
    for name in names:
        wrong = [seed for seed in seeds if seed not in pools[name].seeds(reserve=True)]
        if wrong:
            raise SystemExit(f"{name}: {wrong} are not reserve seeds of the pool")
        runs += pool_runs(pools[name], settings, seeds)
    mine = {run.name for run in runs}
    other = sorted(
        {path.name.split(".")[0] for path in out.glob("*_[0-9]*.json")} - mine
        | {path.name for path in out.glob("data_members.json")}
    )
    if other:
        raise SystemExit(f"{out} holds other runs ({other[:3]} ...): take a folder of its own")
    base.require_dyssol_start()
    env = {**chain.environment(), "memory_total_bytes": total_memory_bytes()}
    number = len(list(out.glob("group_data_ahead_*.json"))) + 1
    run_group(out, f"data_ahead_{number}", runs, workers, True, env)


# ------------------------------------------------------------------------------------------ pack


STAR_ATTEMPTS = 2
"""``design``: a run of the star design that failed is computed once more, then reported (it has
no reserve: its plan is the plan of plant runs that exist)."""
STAR_FAILED = "failed"
"""Part of the name of the record of a failed run of the star design that was set aside."""


DESIGN_POOLS: dict[str, dict[str, tuple[str, ...]]] = {
    "main": dict(zip(("calibration", "test"), PAIRED_POOLS, strict=True)),
    "pp": {"calibration": ("pp_tuning",), "test": ("pp_check",)},
}
"""``design``: whose plans the star design runs on -> role of a plan -> the pools that have it
(the pools of a role share their seeds)."""


def data_source(data_name: str, settings: StudySettings) -> tuple[Path, dict[str, Any]]:
    """Folder and members of a full data stage with the settings of the YAML."""
    source = base.output_dir(data_name)
    members = base.read_json(source / "data_members.json")
    if members.get("dry_seconds") is not None:
        raise SystemExit(f"{source} is the folder of a dry run")
    if members["settings"] != asdict(settings):
        raise SystemExit(f"the settings of {source} are not those of {CONFIG.name}")
    return source, members


def shared_database(out: Path, source: Path) -> Path:
    """The materials database of the data stage in ``out`` (copied once, then compared)."""
    database = out / base.SUPPLEMENTED_DB
    if not database.exists():
        shutil.copyfile(source / base.SUPPLEMENTED_DB, database)
    if sha256_of(database) != sha256_of(source / base.SUPPLEMENTED_DB):
        raise SystemExit(f"{database} is not the database of {source}")
    return database


def run_with_one_repetition(
    out: Path,
    runs: list[TransferRun],
    group: str,
    workers: int,
    dry_seconds: float | None,
) -> list[str]:
    """Run what has no record; a failed run is computed once more. Returns what failed twice."""

    def record_of(run: TransferRun) -> dict[str, Any] | None:
        path = out / f"{run.name}.json"
        return base.read_json(path) if path.exists() else None

    def failed_runs() -> list[TransferRun]:
        return [
            run
            for run in runs
            if (record := record_of(run)) is not None
            and not base.never_started(record)
            and run_failed(record)
        ]

    env: dict[str, Any] | None = None
    while True:
        if dry_seconds is None:
            # a run that failed (stuck, stopped at its limit, no export) is computed once more
            for run in failed_runs():
                earlier = len(list(out.glob(f"{run.name}.{STAR_FAILED}_*.json")))
                if earlier + 1 < STAR_ATTEMPTS:
                    (out / f"{run.name}.json").rename(
                        out / f"{run.name}.{STAR_FAILED}_{earlier + 1}.json"
                    )
                    print(f"{run.name}: failed in attempt {earlier + 1}, repeated", flush=True)
        todo = [
            run for run in runs if (record := record_of(run)) is None or base.never_started(record)
        ]
        if not todo:
            break
        rounds = len(list(out.glob(f"group_{group}_round_*.json")))
        if env is None:
            base.require_dyssol_start()
            env = {
                **chain.environment(),
                "memory_total_bytes": total_memory_bytes(),
                "stop_when_stuck": True,
            }
        run_group(out, f"{group}_round_{rounds + 1}", todo, workers, True, env)
        if dry_seconds is not None:  # a dry run repeats nothing
            break
    return [run.name for run in failed_runs()]


def cut_for_dry_run(runs: list[TransferRun], dry_seconds: float | None) -> list[TransferRun]:
    if dry_seconds is None:
        return runs
    return [
        replace(run, duration_s=dry_seconds, wall_limit_s=2.0 * dry_seconds + 120.0) for run in runs
    ]


def stage_design(
    out: Path,
    data_name: str,
    workers: int,
    resume: bool,
    dry_seconds: float | None,
    plants: str = "main",
) -> None:
    """The star design of arm E: 7 points on every test plan and calibration plan.

    ``plants``: ``main`` (the two plants of the study, 112 runs) or ``pp`` (the pilot plant, 84
    runs, for the tuning of arm F).
    """
    if workers > DATA_WORKERS_MAX:
        raise SystemExit(f"at most {DATA_WORKERS_MAX} DyssolC processes at once")
    settings = load_settings()
    source, members = data_source(data_name, settings)
    seeds: dict[str, list[int]] = {}
    for role, pools in DESIGN_POOLS[plants].items():
        if any(members["members"][pool] != members["members"][pools[0]] for pool in pools):
            raise SystemExit(f"{' and '.join(pools)} do not share their seeds")
        seeds[role] = [int(seed) for seed in members["members"][pools[0]]]
    # the materials database of the data stage, not a new one: surface and plant runs share it
    database = shared_database(out, source)
    runs = cut_for_dry_run(list(star_runs(settings, seeds)), dry_seconds)
    if not resume and list(out.glob("star_*.json")):
        raise SystemExit(f"{out} holds records -- use --resume or another --name")
    started = time.perf_counter()
    failed = run_with_one_repetition(out, runs, "design", workers, dry_seconds)
    summary = out / "design_members.json"
    if not summary.exists():
        chain.write_json(
            summary,
            {
                "settings": asdict(settings),
                "dry_seconds": dry_seconds,
                "data_folder": data_name,
                "plants": plants,
                "database_sha256": sha256_of(database),
                "seeds": seeds,
                "points": {name: asdict(point) for name, point in star_points().items()},
                "runs": [run.name for run in runs],
                "failed": failed,
                "wall_s_of_this_call": time.perf_counter() - started,
                "resumed": resume,
            },
        )
    if failed and dry_seconds is None:
        raise SystemExit(f"runs of the star design that failed twice: {failed}")


REPLACEMENTS_FILE = "design_replacements.json"
REPLACEMENT_LIMIT_FACTOR = 3.0
"""``design-replace``: the wall-time limit of a replacement run is this multiple of the longest
finished run of its pool in the folder, and not above the limit of the settings."""


def design_replacements(design: Path) -> dict[str, dict[str, Any]]:
    """Run of the star design that failed twice -> its replacement (empty without the file)."""
    path = design / REPLACEMENTS_FILE
    return dict(base.read_json(path)["replaced"]) if path.exists() else {}


def replacement_limits(out: Path, runs: list[TransferRun], limit_s: float) -> dict[str, float]:
    """Pool of the star design -> wall-time limit of a replacement run."""
    walls: dict[str, list[float]] = {}
    for run in runs:
        path = out / f"{run.name}.json"
        record = base.read_json(path) if path.exists() else None
        if finished(record) and not run_failed(record):  # type: ignore[arg-type]
            walls.setdefault(run.pool, []).append(float(record["run"]["wall_s"]))  # type: ignore[index]
    return {
        pool: min(limit_s, REPLACEMENT_LIMIT_FACTOR * max(found)) for pool, found in walls.items()
    }


Candidates = dict[str, list[tuple[tuple[float, float, float], TransferRun]]]


def replace_failed(
    folder: Path, candidates: Candidates, workers: int, dry_seconds: float | None
) -> tuple[dict[str, Any], dict[str, list[Any]]]:
    """Failed run -> the first of its candidates that finishes, and every attempt made.

    ``candidates``: failed run -> (coordinates in the box, run) in the order tried. Candidate by
    candidate, one group per position: a candidate that fails is not repeated, the next one is
    tried. A dry run computes the first candidate of every run, cut to ``dry_seconds``.
    """
    replaced: dict[str, Any] = {}
    attempts: dict[str, list[Any]] = {}
    env: dict[str, Any] | None = None

    def open_run(run: TransferRun) -> bool:
        path = folder / f"{run.name}.json"
        return not path.exists() or base.never_started(base.read_json(path))

    for k in range(max(len(found) for found in candidates.values())):
        pending = [
            (name, *found[k])
            for name, found in candidates.items()
            if name not in replaced and k < len(found)
        ]
        if not pending:
            break
        todo = [run for _name, _unit, run in pending if open_run(run)]
        if todo:
            if env is None:
                base.require_dyssol_start()
                env = {
                    **chain.environment(),
                    "memory_total_bytes": total_memory_bytes(),
                    "stop_when_stuck": True,
                }
            group = f"replace_round_{k + 1}"
            run_group(folder, group, cut_for_dry_run(todo, dry_seconds), workers, True, env)
        if dry_seconds is not None:
            break
        for name, unit, run in pending:
            ok = not run_failed(base.read_json(folder / f"{run.name}.json"))
            entry = {
                "run": run.name,
                "unit": list(unit),
                "constants": asdict(run.constants()),
                "candidate": k + 1,
                "wall_limit_s": run.wall_limit_s,
            }
            attempts.setdefault(name, []).append({**entry, "failed": not ok})
            if ok:
                replaced[name] = entry
            print(f"{name}: replacement {run.name} {'taken' if ok else 'failed'}", flush=True)
    return replaced, attempts


def replacement_stage(
    out: Path,
    file: str,
    failed: list[str],
    candidates_of: Callable[[str, float], Candidates],
    runs: list[TransferRun],
    data_name: str,
    workers: int,
    dry_seconds: float | None,
) -> None:
    """The common part of ``design-replace`` and ``surface-check-replace``.

    The file of the replacements is written once, when every candidate round is through; a call
    after an interruption (a start that hung) goes on where the records end. A dry run works in
    a folder of its own beside ``out`` and writes no such file.
    """
    if workers > DATA_WORKERS_MAX:
        raise SystemExit(f"at most {DATA_WORKERS_MAX} DyssolC processes at once")
    if not failed:
        raise SystemExit(f"{out} has no run that failed twice")
    settings = load_settings()
    source, _members = data_source(data_name, settings)
    stored = out / file
    if stored.exists() and dry_seconds is None:
        left = base.read_json(stored)["not_replaced"]
        if left:
            raise SystemExit(f"runs without a replacement: {left}")
        print(f"{stored} exists, every failed run has its replacement", flush=True)
        return
    limits = replacement_limits(out, runs, settings.wall_limit_s)
    folder = out if dry_seconds is None else out.with_name(f"{out.name}_replace_dry")
    folder.mkdir(exist_ok=True)
    shared_database(folder, source)
    started = time.perf_counter()
    candidates: Candidates = {}
    for name in failed:
        candidates.update(candidates_of(name, limits[next(r.pool for r in runs if r.name == name)]))
    replaced, attempts = replace_failed(folder, candidates, workers, dry_seconds)
    if dry_seconds is not None:
        return
    left = [name for name in failed if name not in replaced]
    chain.write_json(
        stored,
        {
            "step": REPLACEMENT_STEP,
            "data_folder": data_name,
            "replaced": replaced,
            "attempts": attempts,
            "not_replaced": left,
            "wall_limit_s": limits,
            "wall_s_of_this_call": time.perf_counter() - started,
        },
    )
    if left:
        raise SystemExit(f"runs without a replacement: {left}")


def stage_design_replace(
    out: Path, data_name: str, workers: int, dry_seconds: float | None
) -> None:
    """Runs of the star design that failed twice, computed at a moved point (setting 50).

    The candidates of a run are those of its point (``replacement_candidates``); a run whose
    candidates all fail ends the stage with its name.
    """
    summary = base.read_json(out / "design_members.json")
    if summary.get("dry_seconds") is not None or summary["data_folder"] != data_name:
        raise SystemExit(f"{out} is not the folder of a full design stage on {data_name!r}")
    star = list(star_runs(load_settings(), summary["seeds"]))
    by_name = {run.name: run for run in star}

    def candidates_of(name: str, limit_s: float) -> Candidates:
        run = by_name[name]
        return {
            name: [
                (
                    unit,
                    replace(
                        run,
                        name=f"{name}_r{k}",
                        plant=constants_key(from_unit(unit)),
                        wall_limit_s=limit_s,
                    ),
                )
                for k, unit in enumerate(replacement_candidates(run.plant.split(":", 1)[1]), 1)
            ]
        }

    failed = [str(name) for name in summary["failed"]]
    replacement_stage(
        out, REPLACEMENTS_FILE, failed, candidates_of, star, data_name, workers, dry_seconds
    )


def load_records(out: Path) -> dict[str, dict[str, Any]]:
    """All run records of a probe folder (the alone runs are named after their batch-1 run)."""
    names = [run.name for run in probe_programme()]
    names += [f"{name}_alone" for name in names]
    return {n: base.read_json(out / f"{n}.json") for n in names if (out / f"{n}.json").exists()}


def finished(record: dict[str, Any] | None) -> bool:
    return bool(record) and record.get("run", {}).get("returncode") == 0 and "samples" in record


def short_record(record: dict[str, Any]) -> dict[str, Any]:
    """The part of a record that the table of the probe needs."""
    run = record.get("run", {})
    keys = (
        "returncode",
        "wall_s",
        "simulation_s",
        "job_s",
        "peak_bytes",
        "result_bytes",
        "export_bytes",
        "wall_limit_s",
        "stopped_at_wall_limit",
        "logged_times",
        "last_logged_process_s",
        "times_the_last_one_was_logged",
        "stuck",
    )
    return {
        "duration_s": record["spec"]["duration_s"],
        "commit": record["provenance"].get("git/commit"),
        "dirty": record["provenance"].get("git/dirty"),
        **{key: run.get(key) for key in keys},
        "saved_points": record.get("native_grid", {}).get("points"),
        "messages": record.get("messages", {}).get("lines"),
        "failure": record.get("failure"),
        "top_class_share_at_end": record.get("top_class_share_at_end"),
        "feed_compositions": record.get("feed_compositions"),
        "plan_applied_max_abs_deviation_on_1s_grid": record.get(
            "plan_applied_max_abs_deviation_on_1s_grid"
        ),
        "balance_residuals_native": {
            k: v["residual_relative_to_in"] for k, v in record.get("balances_native", {}).items()
        },
    }


def decisions(
    records: dict[str, dict[str, Any]], groups: dict[str, dict[str, Any]], dry_batch_s: float
) -> dict[str, Any]:
    """The rules of sections 4 and 12 of the design, read from the records of the probe."""

    def wall(name: str) -> float | None:
        record = records.get(name)
        return record["run"]["wall_s"] if finished(record) else None

    out: dict[str, Any] = {}
    # class width: both pairs must allow the coarse classes
    pairs = {}
    for fine, coarse in (
        ("probe_s_train", "probe_s_train_50um"),
        ("probe_pl_train", "probe_pl_train_50um"),
    ):
        if finished(records.get(fine)) and finished(records.get(coarse)):
            pairs[fine] = {
                **class_width_rule(
                    records[fine]["samples"]["bed_d50_m"], records[coarse]["samples"]["bed_d50_m"]
                ),
                "wall_s_fine": wall(fine),
                "wall_s_coarse": wall(coarse),
            }
    coarse_allowed = len(pairs) == 2 and all(pair["allowed"] for pair in pairs.values())
    out["class_width"] = {
        "pairs": pairs,
        "class_width_m": 5.0e-5 if coarse_allowed else 2.5e-5,
        "both_pairs_finished": len(pairs) == 2,
    }
    # test form: slow before fast, at most twice the cost of the training form on the same plant
    training = wall("probe_pl_train")
    candidates = {}
    for form in ("slow", "fast"):
        record = records.get(f"probe_pl_{form}")
        ok = finished(record) and not record["run"]["stuck"]  # type: ignore[index]
        candidates[form] = (ok, wall(f"probe_pl_{form}") if ok else math.inf)
    form = choose_test_form(training, candidates) if training is not None else None
    out["test_form"] = {
        "training_wall_s": training,
        "candidates": {
            name: {"finished_without_sticking": ok, "wall_s": None if math.isinf(w) else w}
            for name, (ok, w) in candidates.items()
        },
        "test_form": form,
        "holds_and_ramp_s": TRANSFER_FORMS.get(form) if form else None,
    }
    # cost alone against cost in a batch of four
    out["alone"] = {
        name: {
            "wall_s_in_batch": wall(name),
            "wall_s_alone": wall(f"{name}_alone"),
            "simulation_s_in_batch": records[name]["run"].get("simulation_s"),
            "simulation_s_alone": records[f"{name}_alone"]["run"].get("simulation_s"),
        }
        for name in records
        if f"{name}_alone" in records
    }
    # memory: four processes at the largest peak must stay below 80 % of the memory
    peaks = [r["run"].get("peak_bytes") or 0 for r in records.values() if "run" in r]
    total = next((r.get("memory_total_bytes") for r in records.values()), None)
    out["memory"] = {
        "peak_bytes_max": max(peaks, default=0),
        "memory_total_bytes": total,
        "four_at_the_peak_within_80_percent": (
            None if not total else BATCH * max(peaks, default=0) <= MEMORY_SHARE * total
        ),
    }
    out["stuck_or_stopped"] = {
        name: {
            key: record["run"].get(key)
            for key in ("stuck", "stopped_at_wall_limit", "last_logged_process_s", "wall_s")
        }
        for name, record in records.items()
        if "run" in record and (record["run"].get("stuck") or record["run"].get("returncode") != 0)
    }
    # projection against the budget, for the chosen class width and test form
    suffix = "_50um" if coarse_allowed else ""
    s_wall = wall(f"probe_s_train{suffix}")
    plant_wall = wall(f"probe_pl_train{suffix}")
    star = [wall("probe_star_overspray_high"), wall("probe_star_elutriation_high")]
    needed = [s_wall, plant_wall, training, *star]
    if form is None or any(value is None for value in needed):
        out["projection"] = None
        out["run_length_s"] = None
        return out
    width_factor = plant_wall / training  # type: ignore[operator]
    form_factor = candidates[form][1] / training  # type: ignore[operator]
    star_wall = max(star) * width_factor  # type: ignore[type-var,operator]
    kinds = {
        "s_training": s_wall,
        "plant_training": plant_wall,
        "plant_test": plant_wall * form_factor,  # type: ignore[operator]
        "star_training": star_wall,
        "star_test": star_wall * form_factor,
    }
    spent = sum(group["wall_s"] for group in groups.values())
    out["projection"] = {
        "kind_wall_s_in_a_batch_of_four": kinds,
        "dry_batch_s": dry_batch_s,
        **projection(kinds, spent + dry_batch_s * len(groups), dry_batch_s),  # type: ignore[arg-type]
    }
    out["run_length_s"] = out["projection"]["run_length_s"]
    return out


TEST_POOLS = {"P-small": "p_small_test", "P-large": "p_large_test"}
READ_TARGET = "bed_d50_m"


def cell_key(plant: str, interval_s: float, error: float) -> str:
    return f"{plant}/{round(interval_s / 60)}min/{round(100 * error)}%"


def load_grid(out: Path, name: str, key: str) -> dict[str, NDArray[np.float64]]:
    with np.load(out / name / f"grid_{key}.npz") as file:
        return {n: file[n] for n in file.files}


CHECKED_SIGNALS = (
    *SIZE_TARGETS,
    *INLINE_TARGETS,
    "gas_temperature_kelvin",
    "gas_mass_flow_kg_per_s",
    "spray_rate_kg_per_s",
)
"""Targets and inputs of the models of the study: finite in every run, or the pre-check stops."""
PRODUCT_FLOW = "product_solids_kg_per_s"


def check_finite(out: Path, members: dict[str, list[int]]) -> dict[str, Any]:
    """Targets and inputs of every run of every pool are finite on both grids, else a stop.

    Also the runs in which the solids flow of the product is zero after the first 900 s (the
    ratios over the product stream are undefined there; none of them is a target).
    """
    bad: list[str] = []
    without_product: dict[str, int] = {}
    runs = 0
    for pool, seeds in members.items():
        for seed in seeds:
            runs += 1
            name = f"{pool}_{seed}"
            for key in ("1s", "25s"):
                grid = load_grid(out, name, key)
                bad += [
                    f"{name}/{key}/{signal}"
                    for signal in CHECKED_SIGNALS
                    if not np.all(np.isfinite(grid[signal]))
                ]
                if key == "1s":
                    closed = int(np.sum(grid[PRODUCT_FLOW][grid["time_s"] >= 900.0] <= 0.0))
                    if closed:
                        without_product[name] = closed
    if bad:
        raise SystemExit(f"targets or inputs that are not finite: {bad}")
    return {
        "runs": runs,
        "signals": list(CHECKED_SIGNALS),
        "all_finite": True,
        "seconds_without_product_flow_after_900_s": without_product,
    }


def dropped_targets() -> dict[str, list[str]]:
    """Run -> targets that are not evaluated in this run (YAML, ``data.dropped_targets``)."""
    data = yaml.safe_load(CONFIG.read_text(encoding="utf-8")).get("data") or {}
    return {run: list(targets) for run, targets in (data.get("dropped_targets") or {}).items()}


def precheck(
    out: Path, members: dict[str, list[int]], dropped: dict[str, list[str]] | None = None
) -> dict[str, Any]:
    """Thresholds of the twelve cells and the descriptive numbers of the pre-check.

    ``dropped``: run -> targets not evaluated in it. The thresholds of these targets are taken
    from the other runs of the pool; the thresholds with all runs are given next to them.
    """
    finite = check_finite(out, members)
    dropped = dropped or {}
    unknown = [
        run
        for run in dropped
        if run.rsplit("_", 1)[0] not in members
        or int(run.rsplit("_", 1)[1]) not in members[run.rsplit("_", 1)[0]]
    ]
    if unknown:
        raise SystemExit(f"dropped targets of runs of no pool: {unknown}")
    other = {run: targets for run, targets in dropped.items() if set(targets) - {PRODUCT_FLOW}}
    if other:
        # rule of the project lead of 2026-12-04: only the side target can fall away for a run;
        # a run whose sizes are affected is replaced by the reserve run of its pool
        raise SystemExit(f"only {PRODUCT_FLOW} can be dropped for a run: {other}")
    thresholds: dict[str, Any] = {}
    with_all_runs: dict[str, Any] = {}
    size_change: dict[str, Any] = {}
    for plant, pool in TEST_POOLS.items():
        skip: dict[str, list[int]] = {}
        for position, seed in enumerate(members[pool]):
            for target in dropped.get(f"{pool}_{seed}", ()):
                skip.setdefault(target, []).append(position)
        grids = {seed: load_grid(out, f"{pool}_{seed}", "1s") for seed in members[pool]}
        views = {
            seed: [plant_view(grids[run], seed, run) for run in members[pool]]
            for seed in STUDY_SEEDS
        }
        for interval in SAMPLE_INTERVALS_S:
            for error in SAMPLING_ERRORS:
                sticks = [
                    [run_yardsticks(view, interval, error) for view in views[seed]]
                    for seed in STUDY_SEEDS
                ]
                cell = cell_key(plant, interval, error)
                thresholds[cell] = cell_thresholds(sticks, skip)
                if skip:
                    every = cell_thresholds(sticks)
                    with_all_runs[cell] = {target: every[target] for target in skip}
            steps = round(SIZE_HORIZON_S / interval)
            exact = [view.samples(interval, 0.0).true for view in views[STUDY_SEEDS[0]]]
            between = np.concatenate([np.diff(true, axis=0) for true in exact])
            horizon = np.concatenate([true[steps:] - true[:-steps] for true in exact])
            size_change[f"{plant}/{round(interval / 60)}min"] = {
                name: {
                    "between_samples_mean_m": float(between[:, column].mean()),
                    "between_samples_sd_m": float(between[:, column].std()),
                    "over_2_h_mean_m": float(horizon[:, column].mean()),
                    "over_2_h_sd_m": float(horizon[:, column].std()),
                }
                for column, name in enumerate(SIZE_TARGETS)
            }
    spread: dict[str, Any] = {}
    for pool, seeds in members.items():
        grids25 = [load_grid(out, f"{pool}_{seed}", "25s") for seed in seeds]
        spread[pool] = {}
        for name in (*SIZE_TARGETS, *INLINE_TARGETS):
            values = np.concatenate([grid[name][grid["time_s"] >= 900.0] for grid in grids25])
            spread[pool][name] = {
                "min": float(values.min()),
                "max": float(values.max()),
                "sd": float(values.std()),
            }
    not_read = [
        [cell, name]
        for cell, targets in thresholds.items()
        for name in targets
        if not targets[name]["read"]
    ]
    read_cells = [cell for cell, targets in thresholds.items() if targets[READ_TARGET]["read"]]
    return {
        "thresholds": thresholds,
        "not_read": not_read,
        "cells_in_which_the_median_is_read": read_cells,
        "study_stops": not read_cells,
        "finite": finite,
        "dropped_targets": dropped,
        "thresholds_with_all_runs_of_dropped_targets": with_all_runs,
        "size_change": size_change,
        "pool_spread": spread,
    }


def stage_precheck(name: str, artifact: str) -> None:
    out = base.output_dir(name)
    summary = base.read_json(out / "data_members.json")
    if summary.get("dry_seconds") is not None:
        raise SystemExit(f"{out} is the folder of a dry run")
    payload = {
        "_provenance": provenance(NO_HEAT_NETWORK, ignore_paths=[RUNS_DIR / f"{artifact}.json"]),
        "runs_folder": str(out),
        "settings": summary["settings"],
        "members": summary["members"],
        "replaced": summary["replaced"],
        "seeds": list(STUDY_SEEDS),
        **precheck(out, summary["members"], dropped_targets()),
    }
    write_artifact(artifact, payload)
    if payload["study_stops"]:
        raise SystemExit("the median of the bed is not read in any cell -- the study stops")


# ------------------------------------------------------------------------ check of the surface

CHECK_PLANT = "P-large"
CHECK_POOLS = ("p_large_calibration", "p_large_test")
CHECK_SEED = STUDY_SEEDS[0]
CHECK_ERROR = SAMPLING_ERRORS[1]
CHECK_SHARE = 1.0 / 3.0
"""Section 6 of the design, point 5: n = 8 (the whole calibration pool), seed 1, a sampling error
of 2 %, the three intervals; E is not evaluated where the difference exceeds a third of the
threshold of d50."""
CALIBRATION_FILE = "calibration.json"


def interval_label(interval_s: float) -> str:
    return f"{round(interval_s / 60)}min"


def star_surfaces(design: Path, role: str, seeds: list[int]) -> dict[int, PlanSurface]:
    """Seed of a plan -> the response surfaces of the plan, from the folder of ``design``.

    A run that failed twice is taken from its replacement (``design_replacements.json``).
    """
    replaced = design_replacements(design)
    out = {}
    for seed in seeds:
        names, at = star_plan_runs(f"star_{role}_{seed}", replaced)
        out[seed] = plan_surface(
            {point: exact_view(load_grid(design, name, "1s")) for point, name in names.items()},
            at,
        )
    return out


def design_source(design_name: str, data_name: str | None, plants: str = "main") -> Path:
    """Folder of a full ``design`` stage on the plans of ``plants``.

    Every run finished or, having failed twice, has a replacement (``design-replace``).
    """
    design = base.output_dir(design_name)
    summary = base.read_json(design / "design_members.json")
    if summary.get("dry_seconds") is not None:
        raise SystemExit(f"{design} is the folder of a dry run")
    replaced = design_replacements(design)
    left = [name for name in summary["failed"] if name not in replaced]
    if left:
        raise SystemExit(f"{design} has runs that failed and have no replacement: {left}")
    if summary.get("plants", "main") != plants:
        raise SystemExit(f"{design} is not the star design on the plans of {plants!r}")
    if data_name is not None and summary["data_folder"] != data_name:
        raise SystemExit(f"{design} belongs to the data folder {summary['data_folder']!r}")
    return design


def product_scales() -> dict[str, float]:
    """Cell -> the scale of the product flow in the calibration of arm E: its threshold."""
    thresholds = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))["precheck"]["thresholds"]
    if thresholds is None:
        raise SystemExit("precheck.thresholds is not set -- run and commit the pre-check first")
    return {cell: float(entry[PRODUCT_FLOW]["threshold"]) for cell, entry in thresholds.items()}


def check_calibrations(
    data: Path, design: Path, seeds: list[int], scales: dict[str, float]
) -> dict[str, Calibration]:
    """Interval -> arm E calibrated on the whole calibration pool of P-large as seed 1 sees it."""
    surfaces = star_surfaces(design, "calibration", seeds)
    order = [seeds[index] for index in calibration_order(CHECK_SEED, len(seeds))]
    views = {
        seed: plant_view(load_grid(data, f"{CHECK_POOLS[0]}_{seed}", "1s"), CHECK_SEED, seed)
        for seed in seeds
    }
    return {
        interval_label(interval): calibrate_views(
            [views[seed] for seed in order],
            [surfaces[seed] for seed in order],
            interval,
            CHECK_ERROR,
            scales[cell_key(CHECK_PLANT, interval, CHECK_ERROR)],
        )
        for interval in SAMPLE_INTERVALS_S
    }


def stage_surface_check(
    out: Path,
    data_name: str,
    design_name: str,
    workers: int,
    resume: bool,
    dry_seconds: float | None,
) -> None:
    """The direct runs of the check of the surface: 24 runs at the calibrated constants."""
    if workers > DATA_WORKERS_MAX:
        raise SystemExit(f"at most {DATA_WORKERS_MAX} DyssolC processes at once")
    settings = load_settings()
    source, members = data_source(data_name, settings)
    design = design_source(design_name, data_name)
    calibration_seeds, test_seeds = ([int(s) for s in members["members"][p]] for p in CHECK_POOLS)
    fits = check_calibrations(source, design, calibration_seeds, product_scales())
    calibrations = {label: fit.record() for label, fit in fits.items()}
    stored = out / CALIBRATION_FILE
    if stored.exists():
        if base.read_json(stored)["calibrations"] != calibrations:
            raise SystemExit(f"{stored} holds other calibrations than those computed now")
    else:
        chain.write_json(
            stored,
            {
                "plant": CHECK_PLANT,
                "seed": CHECK_SEED,
                "error": CHECK_ERROR,
                "n": len(calibration_seeds),
                "data_folder": data_name,
                "design_folder": design_name,
                "calibrations": calibrations,
            },
        )
    database = shared_database(out, source)
    constants = {label: fit.constants for label, fit in fits.items()}
    runs = cut_for_dry_run(list(check_runs(settings, test_seeds, constants)), dry_seconds)
    if not resume and list(out.glob("check_*.json")):
        raise SystemExit(f"{out} holds records -- use --resume or another --name")
    started = time.perf_counter()
    failed = run_with_one_repetition(out, runs, "check", workers, dry_seconds)
    summary = out / "surface_check_members.json"
    if not summary.exists():
        chain.write_json(
            summary,
            {
                "settings": asdict(settings),
                "dry_seconds": dry_seconds,
                "data_folder": data_name,
                "design_folder": design_name,
                "database_sha256": sha256_of(database),
                "test_seeds": test_seeds,
                "runs": [run.name for run in runs],
                "failed": failed,
                "wall_s_of_this_call": time.perf_counter() - started,
                "resumed": resume,
            },
        )
    if failed and dry_seconds is None:
        raise SystemExit(f"runs of the check of the surface that failed twice: {failed}")


CHECK_REPLACEMENTS_FILE = "check_replacements.json"


def check_replacements(out: Path) -> dict[str, dict[str, Any]]:
    """Direct run of the check that failed twice -> its replacement (empty without the file)."""
    path = out / CHECK_REPLACEMENTS_FILE
    return dict(base.read_json(path)["replaced"]) if path.exists() else {}


def stage_surface_check_replace(
    out: Path, data_name: str, workers: int, dry_seconds: float | None
) -> None:
    """Direct runs of the check that failed twice, computed one step beside (setting 51).

    The candidates of a run are the points one step beside its calibrated constants
    (``moved_candidates``); the surface is then compared with the direct run at that point.
    """
    summary = base.read_json(out / "surface_check_members.json")
    if summary.get("dry_seconds") is not None or summary["data_folder"] != data_name:
        raise SystemExit(f"{out} is not the folder of a full check of the surface on {data_name!r}")
    stored = base.read_json(out / CALIBRATION_FILE)
    constants = {
        label: UnitConstants(**entry["constants"])
        for label, entry in stored["calibrations"].items()
    }
    units = {label: entry["unit"] for label, entry in stored["calibrations"].items()}
    runs = list(check_runs(load_settings(), summary["test_seeds"], constants))
    by_name = {run.name: run for run in runs}

    def candidates_of(name: str, limit_s: float) -> Candidates:
        run = by_name[name]
        label = name.split("_")[1]
        return {
            name: [
                (
                    unit,
                    replace(
                        run,
                        name=f"{name}_r{k}",
                        plant=constants_key(from_unit(unit)),
                        wall_limit_s=limit_s,
                    ),
                )
                for k, unit in enumerate(moved_candidates(units[label]), 1)
            ]
        }

    failed = [str(name) for name in summary["failed"]]
    replacement_stage(
        out, CHECK_REPLACEMENTS_FILE, failed, candidates_of, runs, data_name, workers, dry_seconds
    )


def over_test_plans(per_run: dict[str, dict[str, dict[str, float]]]) -> dict[str, Any]:
    """Median and largest value over the test plans, per target and kind of difference."""
    over_runs: dict[str, Any] = {}
    for name in (*SIZE_TARGETS, *INLINE_TARGETS):
        over_runs[name] = {}
        for kind in next(iter(per_run.values()))[name]:
            values = [run[name][kind] for run in per_run.values()]
            over_runs[name][kind] = {
                "median": float(np.median(values)),
                "max": float(np.max(values)),
            }
    return over_runs


def surface_check(
    out: Path,
    design: Path,
    test_seeds: list[int],
    units: dict[str, list[float]],
    limits: dict[str, float],
) -> dict[str, Any]:
    """Surface minus direct run per interval, and whether E is evaluated for the interval.

    ``units``: interval -> the calibrated constants in the coordinates of the box. ``limits``:
    interval -> a third of the threshold of d50 of its cell. A direct run that failed twice is
    taken from its replacement, and the surface at the point of that replacement.
    """
    surfaces = star_surfaces(design, "test", test_seeds)
    replaced = check_replacements(out)
    result: dict[str, Any] = {}
    for interval in SAMPLE_INTERVALS_S:
        label = interval_label(interval)
        per_run = {}
        for seed in test_seeds:
            name = f"check_{label}_{seed}"
            entry = replaced.get(name, {"run": name, "unit": units[label]})
            per_run[name] = surface_difference(
                surfaces[seed],
                entry["unit"],
                exact_view(load_grid(out, entry["run"], "1s")),
                interval,
            )
        over_runs = over_test_plans(per_run)
        number = over_runs[READ_TARGET]["anchored_2h"]["median"]
        result[label] = {
            "cell": cell_key(CHECK_PLANT, interval, CHECK_ERROR),
            "limit_m": limits[label],
            "difference_m": number,
            "difference_over_limit": number / limits[label],
            "evaluated": bool(number <= limits[label]),
            "over_runs": over_runs,
            "runs": per_run,
        }
    return result


def stage_surface_pack(name: str, design_name: str, artifact: str) -> None:
    out = base.output_dir(name)
    summary = base.read_json(out / "surface_check_members.json")
    if summary.get("dry_seconds") is not None:
        raise SystemExit(f"{out} is the folder of a dry run")
    replaced = check_replacements(out)
    left = [run for run in summary["failed"] if run not in replaced]
    if left:
        raise SystemExit(f"{out} has runs that failed and have no replacement: {left}")
    if summary["design_folder"] != design_name:
        raise SystemExit(f"{out} belongs to the design folder {summary['design_folder']!r}")
    design = design_source(design_name, summary["data_folder"])
    stored = base.read_json(out / CALIBRATION_FILE)
    thresholds = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))["precheck"]["thresholds"]
    limits = {
        interval_label(interval): CHECK_SHARE
        * float(thresholds[cell_key(CHECK_PLANT, interval, CHECK_ERROR)][READ_TARGET]["threshold"])
        for interval in SAMPLE_INTERVALS_S
    }
    units = {label: entry["unit"] for label, entry in stored["calibrations"].items()}
    intervals = surface_check(out, design, summary["test_seeds"], units, limits)
    payload = {
        "_provenance": provenance(NO_HEAT_NETWORK, ignore_paths=[RUNS_DIR / f"{artifact}.json"]),
        "runs_folder": str(out),
        "design_folder": str(design),
        "design_replacements": design_replacements(design),
        "check_replacements": replaced,
        "data_folder": summary["data_folder"],
        "settings": summary["settings"],
        "plant": CHECK_PLANT,
        "seed": CHECK_SEED,
        "error": CHECK_ERROR,
        "n": stored["n"],
        "share_of_threshold": CHECK_SHARE,
        "criterion": (
            "median over the test plans of the root mean square, over the anchors, of the "
            "difference between surface and direct run in the change of d50 over 2 h"
        ),
        "calibrations": stored["calibrations"],
        "intervals": intervals,
        "intervals_not_evaluated": [
            label for label, entry in intervals.items() if not entry["evaluated"]
        ],
        "run_records": {
            run: short_record(base.read_json(out / f"{run}.json"))
            for run in (*summary["runs"], *(entry["run"] for entry in replaced.values()))
        },
        "groups": group_records(out),
    }
    write_artifact(artifact, payload)
    print(f"intervals for which E is not evaluated: {payload['intervals_not_evaluated']}")


# ------------------------------------------- check of the surface at the constants of arm E_g

EFG_PLANTS = {"P-small": "small", "P-large": "large"}
"""Plant -> the prefix of its sets in the names of the direct runs. No underscore: a run is named
``check_<set>_<seed>`` and the replacement stage reads the set from that name."""
EFG_STAGE = "training-efg"
EFG_CHECK = "coverage of the constants of arm E_g (settings 60 to 66)"
ELUTRIATION = PARAMETERS.index("elutriation_share_per_s")


def read_training_efg(name: str, source: Path, design: Path) -> dict[str, Any]:
    """The training artifact of arms E_g and F_g, checked against the folders of the check."""
    path = RUNS_DIR / f"{name}.json.gz"
    if not path.exists():
        raise SystemExit(f"no artifact {path}")
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        training = json.load(handle)
    if training.get("stage") != EFG_STAGE or training.get("dry_run") or training.get("probe"):
        raise SystemExit(f"{path} is not the artifact of a full run of the stage {EFG_STAGE}")
    if training.get("failed"):
        raise SystemExit(f"{path} has units that failed: {training['failed']}")
    for key, folder in (("data_folder", source), ("design_folder", design)):
        if Path(training[key]).resolve() != folder.resolve():
            raise SystemExit(f"{path} belongs to the {key} {training[key]!r}")
    if training["design_replacements"] != design_replacements(design):
        raise SystemExit(f"{path} was made with other replaced runs of the star design")
    for unit in training["units"].values():
        if tuple(unit["calibrated_on"]) != SIZE_TARGETS:
            raise SystemExit(f"unit {unit['key']} of {path} was not calibrated on the sizes alone")
    return training


def efg_sets(
    training: dict[str, Any],
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Label of a set -> the set (settings 60 and 61), and per plant where its calibrations lie.

    The second part counts the calibrations of a plant by their elutriation share: at the upper
    bound of the box, at the lower bound, at no bound (and the median of the last ones in the
    coordinates of the box).
    """
    sets: dict[str, dict[str, Any]] = {}
    spread: dict[str, dict[str, Any]] = {}
    for plant, prefix in EFG_PLANTS.items():
        found = [
            {"cell": unit["cell"], "seed": int(unit["seed"]), "n": int(n), "fit": fit}
            for unit in training["units"].values()
            if unit["plant"] == plant
            for n, fit in unit["calibration"].items()
        ]
        for name, entry in coverage_sets(found).items():
            sets[f"{prefix}-{name}"] = {"plant": plant, "set": name, **entry}
        share = [float(entry["fit"]["unit"][ELUTRIATION]) for entry in found]
        at_bound = [bool(entry["fit"]["at_bound"][ELUTRIATION]) for entry in found]
        inner = [value for value, at in zip(share, at_bound, strict=True) if not at]
        spread[plant] = {
            "calibrations": len(found),
            "elutriation_share_at_the_upper_bound": sum(
                at and value > 0.0 for value, at in zip(share, at_bound, strict=True)
            ),
            "elutriation_share_at_the_lower_bound": sum(
                at and value < 0.0 for value, at in zip(share, at_bound, strict=True)
            ),
            "elutriation_share_at_no_bound": len(inner),
            "median_in_the_box_of_those_at_no_bound": float(np.median(inner)),
        }
    return sets, spread


def stage_surface_check_efg(
    out: Path,
    data_name: str,
    design_name: str,
    training_name: str,
    workers: int,
    resume: bool,
    dry_seconds: float | None,
) -> None:
    """The direct runs of the check at the constants of E_g: every set on the 8 test plans."""
    if workers > BATCH:
        raise SystemExit(f"at most {BATCH} DyssolC processes at once")
    settings = load_settings()
    source, members = data_source(data_name, settings)
    design = design_source(design_name, data_name)
    pools = [[int(s) for s in members["members"][TEST_POOLS[plant]]] for plant in EFG_PLANTS]
    if any(pool != pools[0] for pool in pools):
        raise SystemExit("the test pools of the plants do not hold the same plans")
    test_seeds = pools[0]
    sets, spread = efg_sets(read_training_efg(training_name, source, design))
    chosen = {
        "check": EFG_CHECK,
        "training_artifact": training_name,
        "data_folder": data_name,
        "design_folder": design_name,
        "calibrations_of_a_plant": spread,
        "sets": sets,
        "calibrations": {
            label: {key: entry[key] for key in ("constants", "unit", "at_bound")}
            for label, entry in sets.items()
        },
    }
    stored = out / CALIBRATION_FILE
    if stored.exists():
        if base.read_json(stored) != chosen:
            raise SystemExit(f"{stored} holds other sets than those chosen now")
    else:
        chain.write_json(stored, chosen)
    database = shared_database(out, source)
    constants = {label: UnitConstants(**entry["constants"]) for label, entry in sets.items()}
    runs = cut_for_dry_run(list(check_runs(settings, test_seeds, constants)), dry_seconds)
    if not resume and list(out.glob("check_*.json")):
        raise SystemExit(f"{out} holds records -- use --resume or another --name")
    started = time.perf_counter()
    failed = run_with_one_repetition(out, runs, "check", workers, dry_seconds)
    summary = out / "surface_check_members.json"
    if not summary.exists():
        chain.write_json(
            summary,
            {
                "check": EFG_CHECK,
                "settings": asdict(settings),
                "dry_seconds": dry_seconds,
                "data_folder": data_name,
                "design_folder": design_name,
                "training_artifact": training_name,
                "database_sha256": sha256_of(database),
                "test_seeds": test_seeds,
                "sets": list(sets),
                "runs": [run.name for run in runs],
                "failed": failed,
                "workers": workers,
                "wall_s_of_this_call": time.perf_counter() - started,
                "resumed": resume,
            },
        )
    if failed and dry_seconds is None:
        raise SystemExit(f"runs of the check of the surface that failed twice: {failed}")


def coverage_check(
    out: Path,
    design: Path,
    test_seeds: list[int],
    sets: dict[str, dict[str, Any]],
    thresholds: dict[str, Any],
) -> dict[str, Any]:
    """Surface minus direct run per set and sampling interval, against the limits of the cells.

    Every direct run of a set is sampled at each sampling interval; the number is that of
    :func:`surface_check`. It is compared, in each cell of the plant of the set with that
    sampling interval, with a third of the threshold of d50 of the cell. A direct run that
    failed twice is taken from its replacement, and the surface at the point of that
    replacement.
    """
    surfaces = star_surfaces(design, "test", test_seeds)
    replaced = check_replacements(out)
    result: dict[str, Any] = {}
    for label, chosen in sets.items():
        direct = {}
        for seed in test_seeds:
            name = f"check_{label}_{seed}"
            entry = replaced.get(name, {"run": name, "unit": chosen["unit"]})
            direct[name] = (seed, entry["unit"], exact_view(load_grid(out, entry["run"], "1s")))
        intervals: dict[str, Any] = {}
        fails_in: list[str] = []
        for interval in SAMPLE_INTERVALS_S:
            per_run = {
                name: surface_difference(surfaces[seed], unit, view, interval)
                for name, (seed, unit, view) in direct.items()
            }
            over_runs = over_test_plans(per_run)
            number = over_runs[READ_TARGET]["anchored_2h"]["median"]
            cells = {}
            for error in SAMPLING_ERRORS:
                cell = cell_key(chosen["plant"], interval, error)
                limit = CHECK_SHARE * float(thresholds[cell][READ_TARGET]["threshold"])
                within = bool(number <= limit)
                cells[cell] = {
                    "limit_m": limit,
                    "difference_over_limit": number / limit,
                    "within_limit": within,
                }
                if not within:
                    fails_in.append(cell)
            intervals[interval_label(interval)] = {
                "difference_m": number,
                "largest_over_the_test_plans_m": over_runs[READ_TARGET]["anchored_2h"]["max"],
                "cells": cells,
                "over_runs": over_runs,
                "runs": per_run,
            }
        result[label] = {**chosen, "fails_in": fails_in, "intervals": intervals}
    return result


def cells_of_the_check(sets: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Cell -> the sets of its plant, those that fail in it, and whether it is concerned.

    A cell is concerned where at least one set of its plant fails in it (setting 64); arms E_g
    and F_g are then marked as not reliable in that cell.
    """
    cells: dict[str, dict[str, Any]] = {}
    for label, chosen in sets.items():
        for interval in chosen["intervals"].values():
            for cell, found in interval["cells"].items():
                entry = cells.setdefault(
                    cell,
                    {
                        "limit_m": found["limit_m"],
                        "sets": {},
                        "sets_that_fail": [],
                        "largest_difference_over_limit": 0.0,
                    },
                )
                entry["sets"][label] = found["difference_over_limit"]
                if not found["within_limit"]:
                    entry["sets_that_fail"].append(label)
                entry["largest_difference_over_limit"] = max(
                    entry["largest_difference_over_limit"], found["difference_over_limit"]
                )
    for entry in cells.values():
        entry["concerned"] = bool(entry["sets_that_fail"])
    return dict(sorted(cells.items()))


def stage_surface_pack_efg(name: str, design_name: str, artifact: str) -> None:
    out = base.output_dir(name)
    summary = base.read_json(out / "surface_check_members.json")
    if summary.get("dry_seconds") is not None:
        raise SystemExit(f"{out} is the folder of a dry run")
    stored = base.read_json(out / CALIBRATION_FILE)
    if stored.get("check") != EFG_CHECK:
        raise SystemExit(f"{out} is not the folder of the check at the constants of arm E_g")
    replaced = check_replacements(out)
    left = [run for run in summary["failed"] if run not in replaced]
    if left:
        raise SystemExit(f"{out} has runs that failed and have no replacement: {left}")
    if summary["design_folder"] != design_name:
        raise SystemExit(f"{out} belongs to the design folder {summary['design_folder']!r}")
    design = design_source(design_name, summary["data_folder"])
    thresholds = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))["precheck"]["thresholds"]
    sets = coverage_check(out, design, summary["test_seeds"], stored["sets"], thresholds)
    cells = cells_of_the_check(sets)
    payload = {
        "_provenance": provenance(NO_HEAT_NETWORK, ignore_paths=[RUNS_DIR / f"{artifact}.json"]),
        "check": EFG_CHECK,
        "runs_folder": str(out),
        "design_folder": str(design),
        "design_replacements": design_replacements(design),
        "check_replacements": replaced,
        "data_folder": summary["data_folder"],
        "training_artifact": stored["training_artifact"],
        "settings": summary["settings"],
        "test_seeds": summary["test_seeds"],
        "share_of_threshold": CHECK_SHARE,
        "criterion": (
            "per set and sampling interval the median over the test plans of the root mean "
            "square, over the anchors, of the difference between surface and direct run in the "
            "change of d50 over 2 h; compared in each cell of the plant of the set with that "
            "sampling interval with a third of the threshold of d50 of the cell"
        ),
        "calibrations_of_a_plant": stored["calibrations_of_a_plant"],
        "calibrations": stored["calibrations"],
        "sets": sets,
        "sets_that_fail": [label for label, chosen in sets.items() if chosen["fails_in"]],
        "cells": cells,
        "cells_concerned": [cell for cell, entry in cells.items() if entry["concerned"]],
        "run_records": {
            run: short_record(base.read_json(out / f"{run}.json"))
            for run in (*summary["runs"], *(entry["run"] for entry in replaced.values()))
        },
        "groups": group_records(out),
    }
    write_artifact(artifact, payload)
    print(f"sets that fail in a cell: {payload['sets_that_fail']}")
    print(f"cells in which E_g and F_g are marked as not reliable: {payload['cells_concerned']}")


def group_records(out: Path) -> dict[str, dict[str, Any]]:
    return {
        record["group"]: record
        for record in (base.read_json(path) for path in sorted(out.glob("group_*.json")))
    }


def stage_probe_pack(name: str, artifact: str, dry_name: str | None) -> None:
    out = base.output_dir(name)
    records = load_records(out)
    groups = group_records(out)
    dry: dict[str, Any] | None = None
    dry_batch_s = 0.0
    if dry_name is not None:
        dry_out = base.output_dir(dry_name)
        dry_groups = group_records(dry_out)
        batches = [g["wall_s"] for key, g in dry_groups.items() if key != "alone"]
        dry_batch_s = max(batches, default=0.0)
        dry = {
            "runs_folder": str(dry_out),
            "groups": dry_groups,
            "runs": {n: short_record(r) for n, r in load_records(dry_out).items()},
        }
    payload: dict[str, Any] = {
        "_provenance": provenance(NO_HEAT_NETWORK, ignore_paths=[RUNS_DIR / f"{artifact}.json"]),
        "runs_folder": str(out),
        "model_grid_step_s": MODEL_GRID_STEP_S,
        "sample_step_s": SAMPLE_STEP_S,
        "plants": {key: asdict(value) for key, value in PLANTS.items()},
        "star_box": {key: list(value) for key, value in STAR_BOX.items()},
        "star_points": {key: asdict(value) for key, value in star_points().items()},
        "forms": {key: list(value) for key, value in TRANSFER_FORMS.items()},
        "programme": [asdict(run) for run in probe_programme()],
        "database": base.read_json(out / "database.json"),
        "groups": groups,
        "runs": records,
        "table": {n: short_record(r) for n, r in records.items()},
        "decisions": decisions(records, groups, dry_batch_s),
        "kept_files": {
            n: {
                file: {
                    "bytes": (out / n / file).stat().st_size,
                    "sha256": sha256_of(out / n / file),
                }
                for file in KEPT_FILES
                if (out / n / file).exists()
            }
            for n in records
        },
        "not_run": [run.name for run in probe_programme() if run.name not in records],
    }
    if dry is not None:
        payload["dry_run"] = dry
    write_artifact(artifact, payload)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--stage",
        required=True,
        choices=(
            "database",
            "probe",
            "data",
            "data-pools",
            "data-ahead",
            "data-beside",
            "design",
            "design-replace",
            "surface-check",
            "surface-check-replace",
            "surface-pack",
            "surface-check-efg",
            "surface-pack-efg",
            "precheck",
            "probe-pack",
        ),
    )
    parser.add_argument(
        "--data-name", help="design, surface-check: output folder of the data stage"
    )
    parser.add_argument(
        "--design-name", help="surface-check, surface-pack: output folder of the design stage"
    )
    parser.add_argument(
        "--training-artifact",
        help="surface-check-efg: training artifact of arms E_g and F_g (.json.gz, without suffix)",
    )
    parser.add_argument(
        "--design-of",
        choices=sorted(DESIGN_POOLS),
        default="main",
        help="design: the plans of the main plants or of the pilot plant",
    )
    parser.add_argument(
        "--pools", nargs="+", help="data-pools: the last pools of the order; data-ahead: pools"
    )
    parser.add_argument("--seeds", nargs="+", type=int, help="data-ahead: reserve seeds")
    parser.add_argument("--name", required=True, help="output folder below the runs folder")
    parser.add_argument(
        "--dry-seconds",
        type=float,
        help="probe: dry run, every run cut to this process time (own --name)",
    )
    parser.add_argument("--workers", type=int, default=BATCH)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--artifact", help="probe-pack, precheck, surface-pack: name of the artifact"
    )
    parser.add_argument("--dry-name", help="probe-pack: output folder of the dry run to include")
    args = parser.parse_args()
    require_clean_tree()
    if args.stage in ("probe-pack", "precheck", "surface-pack", "surface-pack-efg"):
        if not args.artifact:
            raise SystemExit(f"--artifact is required for --stage {args.stage}")
        if args.stage == "precheck":
            stage_precheck(args.name, args.artifact)
        elif args.stage in ("surface-pack", "surface-pack-efg"):
            if not args.design_name:
                raise SystemExit(f"--design-name is required for --stage {args.stage}")
            pack = stage_surface_pack if args.stage == "surface-pack" else stage_surface_pack_efg
            pack(args.name, args.design_name, args.artifact)
        else:
            stage_probe_pack(args.name, args.artifact, args.dry_name)
        return
    out = base.output_dir(args.name)
    out.mkdir(parents=True, exist_ok=True)
    if args.stage == "database":
        base.stage_database(out)
    elif args.stage == "data":
        stage_data(out, args.workers, args.resume, args.dry_seconds)
    elif args.stage == "data-pools":
        stage_data_pools(out, args.pools or [], args.workers)
    elif args.stage == "data-beside":
        stage_data_beside(out, args.workers)
    elif args.stage == "data-ahead":
        stage_data_ahead(out, args.pools or [], args.seeds or [], args.workers)
    elif args.stage == "design":
        if not args.data_name:
            raise SystemExit("--data-name is required for --stage design")
        stage_design(
            out, args.data_name, args.workers, args.resume, args.dry_seconds, args.design_of
        )
    elif args.stage == "design-replace":
        if not args.data_name:
            raise SystemExit("--data-name is required for --stage design-replace")
        stage_design_replace(out, args.data_name, args.workers, args.dry_seconds)
    elif args.stage == "surface-check-replace":
        if not args.data_name:
            raise SystemExit("--data-name is required for --stage surface-check-replace")
        stage_surface_check_replace(out, args.data_name, args.workers, args.dry_seconds)
    elif args.stage == "surface-check-efg":
        if not (args.data_name and args.design_name and args.training_artifact):
            raise SystemExit(
                "--data-name, --design-name and --training-artifact are required for "
                "--stage surface-check-efg"
            )
        stage_surface_check_efg(
            out,
            args.data_name,
            args.design_name,
            args.training_artifact,
            args.workers,
            args.resume,
            args.dry_seconds,
        )
    elif args.stage == "surface-check":
        if not args.data_name or not args.design_name:
            raise SystemExit("--data-name and --design-name are required for --stage surface-check")
        stage_surface_check(
            out, args.data_name, args.design_name, args.workers, args.resume, args.dry_seconds
        )
    else:
        stage_probe(out, args.workers, args.resume, args.dry_seconds)


if __name__ == "__main__":
    main()
