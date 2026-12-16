"""Learning curves on dynamic Dyssol data: start-up measurement, data, pre-check, training, timing.

Design and pre-registered reading: ``docs/55_dyssol_dynamic_lc.md``; settings:
``conf/dyssol_dynamic/dyssol_dynamic_lc.yaml``; package ``twinlink_ml.dyssol_dynamic``
(``datasource``, ``learning_curve``). Chain and flowsheet are those of the probe (Befund 135).

Stages
------
``--stage startup --name <n>``
    Measures the length of the start-up by the rule of the YAML (same inputs from two initial
    states of the bed). One Dyssol run per (plan, state); artifact ``artifacts/runs/<n>.json``.
    The result is copied into ``startup.selected_s`` (own commit) before the data stage.
``--stage startup-residual --name <n> --data <start-up measurement>``
    No Dyssol run: what is left of the difference between the two initial states after 600 to
    3600 s, and the solids hold-up of the bed in both states. Artifact ``artifacts/runs/<n>.json``.
``--stage data --name <n>``
    One Dyssol run per run of the four pools (the units of this stage). A finished run writes its
    record and its files (script, Dyssol log, export, 1-s grid) at once; the result file is
    deleted after the export. ``--resume`` skips finished runs; a failing run is recorded and does
    not stop the others. At the end the 1-s grids are packed into ``<runs>/<n>/grid_1s.npz`` and
    the records into ``artifacts/runs/<n>.json.gz`` (no arrays; digests of the kept files).
    With ``--dry-run`` every run is started with its own script but for ``DRY_SECONDS`` of process
    time only: the scripts of all units are checked, time and peak memory per process recorded;
    nothing is packed into the repository.
``--stage precheck --name <n> --data <data>``
    Before the reading gets its numbers: spread of the targets over the runs, error of persistence
    on both test sets, loss of the 25-s grid against the 1-s grid, the thresholds by the rule of
    the YAML and whether the task is trivial for the product moisture (persistence within the
    threshold). Artifact ``artifacts/runs/<n>.json``. The thresholds are copied into
    ``reading.thresholds`` (own commit) before any training.
``--stage training --name <n> --data <data>``
    Every cell (model x arm x N x seed) is fitted and scored on both test sets; a finished cell
    is written at once to ``<runs>/<n>/cells/``; ``--resume`` skips finished cells; a failing cell
    is recorded and does not stop the others. At the end the cells are packed into
    ``artifacts/runs/<n>.json.gz``. ``--dry-run``: every cell with one epoch (output stays in the
    runs folder). ``--probe``: the largest cells (N = 64, seed 1) of every network and arm with
    the full settings, one after another: time and peak memory per worker.
``--stage timing --name <n> --data <data>``
    Inference time on an idle machine, one thread, as in Befund 97: the four models at N = 64,
    seed 1 (networks fitted for 2 epochs; the cost does not depend on the weights), per window of
    36 steps and for the rollout over a whole run. Artifact ``artifacts/runs/<n>.json``.

``--networks`` and ``--arms`` (training, timing) choose the networks and arms; their defaults are
those of Befund 136 (GRU and LSTM, arms V, F, R). The extension by the other architectures of
Befund 94 (``docs/58_dyssol_dynamic_lc_arch.md``) runs the training stage with
``--networks xlstm,mamba,transformer --arms V,R``; the baselines are part of every set of cells
and serve there as the identity gate against the records of Befund 136.

Runs folder: ``$TWINLINK_RUNS_DIR`` (default ``C:/twinlink_runs/<branch>``). ``$DYSSOL_HOME``
(default ``C:/Program Files/Dyssol``). Clean tree required; start with
``tools/run_here.sh scripts/run_dyssol_dynamic_lc.py ...``.
"""

from __future__ import annotations

import argparse
import dataclasses
import gzip
import json
import math
import os
import statistics
import subprocess
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import yaml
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
)

from twinlink_ml.data.splits import SplitName  # noqa: E402
from twinlink_ml.data.windows import TrajectoryWindowDataset  # noqa: E402
from twinlink_ml.dyssol_dynamic import learning_curve as lc  # noqa: E402
from twinlink_ml.dyssol_dynamic.datasource import (  # noqa: E402
    ACTION_NAMES,
    PRESET_EXCEPTIONS,
    ROLES,
    TARGET_NAMES,
    TEST_EXCITED,
    DyssolData,
    PoolPlan,
    build_trajectory,
    constant_plan,
    dryer_signals,
    grid_loss,
    setup_fingerprint,
    study_spec,
)
from twinlink_ml.dyssol_dynamic.excitation import ExcitationPlan  # noqa: E402
from twinlink_ml.dyssol_dynamic.export import parse_export, uniform_grid  # noqa: E402
from twinlink_ml.dyssol_dynamic.flowsheets import (  # noqa: E402
    DRYER_COMPOUNDS,
    DryerSetup,
    default_plan,
    dryer_script,
)
from twinlink_ml.dyssol_dynamic.runner import run_script  # noqa: E402
from twinlink_ml.dyssol_steady.flowsheet import peak_working_set  # noqa: E402
from twinlink_ml.dyssol_steady.materials import compound_names, sha256_of  # noqa: E402
from twinlink_ml.evaluation.evaluator import RolloutEvaluator  # noqa: E402
from twinlink_ml.models.baselines import PersistenceModel  # noqa: E402

CONFIG = ROOT / "conf" / "dyssol_dynamic" / "dyssol_dynamic_lc.yaml"
DYSSOL_HOME = Path(os.environ.get("DYSSOL_HOME", "C:/Program Files/Dyssol"))
EXECUTABLE = DYSSOL_HOME / "DyssolC.exe"
MATERIALS_DB = DYSSOL_HOME / "Materials.dmdb"
UNITS_DIR = DYSSOL_HOME / "Units"
DRY_SECONDS = 60.0
KEPT_FILES = ("script.txt", "dyssol.log", "export.txt", "grid_1s.npz")
_WORKER: dict[str, Any] = {}


# ------------------------------------------------------------------------------------- helpers


def runs_dir() -> Path:
    branch = git("rev-parse", "--abbrev-ref", "HEAD") or "detached"
    return Path(os.environ.get("TWINLINK_RUNS_DIR", f"C:/twinlink_runs/{branch}"))


def windows(path: Path) -> Path:
    """Backslash form of a path for the script (Dyssol's own examples use it)."""
    return Path(str(path).replace("/", "\\"))


def load_config() -> dict[str, Any]:
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


def pool_plan(config: dict[str, Any]) -> PoolPlan:
    pools = config["pools"]
    return PoolPlan(
        duration_s=float(config["dyssol"]["duration_s"]),
        edge_s=float(config["dyssol"]["ramp_s"]),
        train_first_seed=pools["train"]["first_seed"],
        n_train=pools["train"]["runs"],
        validation_first_seed=pools["validation"]["first_seed"],
        n_validation=pools["validation"]["runs"],
        test_excited_first_seed=pools["test_excited"]["first_seed"],
        n_test_excited=pools["test_excited"]["runs"],
        test_constant_first_seed=pools["test_constant"]["first_seed"],
        n_test_constant=pools["test_constant"]["runs"],
        constant_inner_fraction=pools["test_constant"]["inner_fraction"],
    )


def dyssol_version() -> str:
    done = subprocess.run(
        [str(EXECUTABLE), "--version"], capture_output=True, text=True, check=False, timeout=300
    )
    return " ".join(done.stdout.split())


def environment(ignore: list[Path] | None = None) -> dict[str, Any]:
    return {
        "provenance": provenance(NO_HEAT_NETWORK, ignore_paths=ignore or ()),
        "config_sha256": sha256_of(CONFIG),
    }


def dyssol_environment() -> dict[str, Any]:
    return {
        "dyssol/version": dyssol_version(),
        "dyssol/materials_db_sha256": sha256_of(MATERIALS_DB),
    }


def write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write a new file atomically; existing files are never overwritten."""
    if path.exists():
        raise SystemExit(f"{path} exists -- outputs are never overwritten; use another --name")
    text = json.dumps(payload, indent=1, default=_json_default)
    temporary = path.with_suffix(path.suffix + ".tmp")
    if path.suffix == ".gz":
        with gzip.open(temporary, "wt", encoding="utf-8") as handle:
            handle.write(text)
    else:
        temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)
    print(f"wrote {path}", flush=True)


def read_json(path: Path) -> dict[str, Any]:
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            return json.load(handle)
    return json.loads(path.read_text(encoding="utf-8"))


def summary(values: list[float]) -> dict[str, float]:
    return {"median": statistics.median(values), "min": min(values), "max": max(values)}


# --------------------------------------------------------------------------------- Dyssol runs


def run_dyssol(
    folder: Path, plan: ExcitationPlan, setup: DryerSetup, process_seconds: float | None = None
) -> dict[str, Any]:
    """One Dyssol run in ``folder``: script, log, export, 1-s grid; the result file is deleted.

    ``process_seconds`` shortens the simulated time of the script (dry run); the plan is unchanged.
    """
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("result.dflw", "export.txt", "grid_1s.npz"):
        (folder / name).unlink(missing_ok=True)
    keys = {name: key for key, name in compound_names(MATERIALS_DB).items()}
    text = dryer_script(
        setup,
        plan,
        compound_keys=keys,
        materials_db=windows(MATERIALS_DB),
        models_dir=windows(UNITS_DIR),
        result=windows(folder / "result.dflw"),
        export=windows(folder / "export.txt"),
    )
    duration = plan.duration_s
    if process_seconds is not None:
        full = f"SIMULATION_TIME {plan.duration_s:.12g}\n"
        if text.count(full) != 1:
            raise RuntimeError("the script has no unique SIMULATION_TIME line")
        text = text.replace(full, f"SIMULATION_TIME {process_seconds:.12g}\n")
        duration = process_seconds
    script = folder / "script.txt"
    script.write_text(text, encoding="utf-8")
    run = run_script(EXECUTABLE, script)
    record: dict[str, Any] = {**asdict(run), "ok": run.ok, "process_seconds": duration}
    result = folder / "result.dflw"
    record["result_bytes"] = result.stat().st_size if result.exists() else None
    result.unlink(missing_ok=True)
    export = folder / "export.txt"
    record["export_bytes"] = export.stat().st_size if export.exists() else None
    if run.ok:
        data = parse_export(
            export.read_text(encoding="utf-8"),
            phases=3,
            compounds=len(DRYER_COMPOUNDS),
            classes=setup.classes,
        )
        native = data["STREAM_OVERALLS:Product"].time
        grid = uniform_grid(duration, 1.0)
        signals = dryer_signals(data, grid)
        np.savez_compressed(folder / "grid_1s.npz", time_s=grid, **signals)
        applied = {
            name: float(np.max(np.abs(signals[name] - plan.applied(name, grid))))
            for name in ACTION_NAMES
        }
        record.update(
            {
                "native_points": int(native.size),
                "native_end_s": float(native[-1]),
                "all_finite": all(bool(np.all(np.isfinite(v))) for v in signals.values()),
                "moisture_min": float(signals["product_moisture_kg_per_kg"].min()),
                "plan_applied_max_abs_deviation_1s": applied,
                "kept_files": {
                    name: {
                        "bytes": (folder / name).stat().st_size,
                        "sha256": sha256_of(folder / name),
                    }
                    for name in KEPT_FILES
                },
            }
        )
    return record


def run_units(
    out: Path,
    units: list[tuple[str, ExcitationPlan, DryerSetup, dict[str, Any]]],
    *,
    workers: int,
    resume: bool,
    process_seconds: float | None = None,
) -> dict[str, dict[str, Any]]:
    """Run the units (name, plan, setup, extra record fields); one record file per unit."""
    records: dict[str, dict[str, Any]] = {}
    todo = []
    for name, plan, setup, extra in units:
        target = out / f"{name}.json"
        if target.exists() and not resume:
            raise SystemExit(f"{target} exists -- use --resume or another --name")
        if target.exists() and read_json(target).get("run", {}).get("ok"):
            records[name] = read_json(target)
            print(f"{name}: exists, skipped", flush=True)
            continue
        # a unit recorded as failed is run again on --resume
        target.unlink(missing_ok=True)
        todo.append((name, plan, setup, extra))

    def one(unit: tuple[str, ExcitationPlan, DryerSetup, dict[str, Any]]) -> tuple[str, dict]:
        name, plan, setup, extra = unit
        record: dict[str, Any] = {"unit": name, **extra, "plan": asdict(plan)}
        try:
            record["run"] = run_dyssol(out / name, plan, setup, process_seconds)
        except Exception:  # one failing unit must not discard the others
            record["failure"] = traceback.format_exc()
        write_json(out / f"{name}.json", record)
        return name, record

    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for done, (name, record) in enumerate(pool.map(one, todo), start=1):
            records[name] = record
            run = record.get("run", {})
            print(
                f"[{done}/{len(todo)}] {name}: ok={run.get('ok')}, "
                f"wall {run.get('wall_s', math.nan):.1f} s, "
                f"elapsed {time.perf_counter() - start:.0f} s"
                + (" FAILED" if "failure" in record else ""),
                flush=True,
            )
    return records


def run_statistics(records: dict[str, dict[str, Any]]) -> dict[str, Any]:
    runs = [r["run"] for r in records.values() if "run" in r]
    ok = [r for r in runs if r["ok"]]
    return {
        "units": len(records),
        "ok": len(ok),
        "failed": sorted(n for n, r in records.items() if not r.get("run", {}).get("ok")),
        "wall_s": summary([r["wall_s"] for r in ok]) if ok else None,
        "simulation_s": summary([r["simulation_s"] for r in ok if r["simulation_s"]])
        if ok
        else None,
        "peak_bytes_max": max((r["peak_bytes"] or 0) for r in runs) if runs else None,
        "export_bytes_total": sum((r["export_bytes"] or 0) for r in runs),
        "result_bytes_max": max((r["result_bytes"] or 0) for r in runs) if runs else None,
    }


# ------------------------------------------------------------------------------------- startup


def stage_startup(name: str, workers: int, resume: bool) -> None:
    config = load_config()
    rule = config["startup"]
    pool = pool_plan(config)
    first = DryerSetup()
    second = dataclasses.replace(first, **rule["second_state"])
    plans: dict[str, ExcitationPlan] = {}
    for seed in rule["excited_seeds"]:
        plans[f"excited_{seed}"] = default_plan(seed, pool.duration_s, pool.edge_s)
    for seed in rule["constant_seeds"]:
        plans[f"constant_{seed}"] = constant_plan(
            seed, pool.duration_s, pool.edge_s, pool.constant_inner_fraction
        )
    out = runs_dir() / name
    out.mkdir(parents=True, exist_ok=True)
    units = [
        (f"{plan_name}_{state}", plan, setup, {"plan_name": plan_name, "state": state})
        for plan_name, plan in plans.items()
        for state, setup in (("first", first), ("second", second))
    ]
    records = run_units(out, units, workers=workers, resume=resume)
    failed = run_statistics(records)["failed"]
    if failed:
        raise SystemExit(f"start-up measurement: runs failed: {failed}")

    def grid(unit: str) -> dict[str, NDArray[np.float64]]:
        with np.load(out / unit / "grid_1s.npz") as data:
            return {key: data[key] for key in data.files}

    half = round(pool.duration_s / 2)
    tolerance = {
        target: rule["tolerance_fraction"]
        * min(
            float(np.ptp(grid(f"excited_{seed}_first")[target][half:]))
            for seed in rule["excited_seeds"]
        )
        for target in TARGET_NAMES
    }
    per_plan: dict[str, dict[str, Any]] = {}
    for plan_name in plans:
        a, b = grid(f"{plan_name}_first"), grid(f"{plan_name}_second")
        entry: dict[str, Any] = {}
        for target in TARGET_NAMES:
            difference = np.abs(a[target] - b[target])
            beyond = np.nonzero(difference > tolerance[target])[0]
            entry[target] = {
                "last_time_beyond_tolerance_s": float(a["time_s"][beyond[-1]])
                if beyond.size
                else 0.0,
                "difference_at_s": {
                    str(t): float(difference[t]) for t in (0, 60, 300, 600, 900, 1200, 1800, 3600)
                },
                "difference_at_end": float(difference[-1]),
            }
        entry["start_up_s"] = max(entry[t]["last_time_beyond_tolerance_s"] for t in TARGET_NAMES)
        per_plan[plan_name] = entry
    step = float(rule["round_to_s"])
    by_kind = {
        kind: max(v["start_up_s"] for k, v in per_plan.items() if k.startswith(kind))
        for kind in ("excited", "constant")
    }
    longest = max(by_kind.values())
    selected = math.ceil(longest / step) * step
    payload = {
        **environment([RUNS_DIR / f"{name}.json"]),
        **dyssol_environment(),
        "rule": rule,
        "first_state": asdict(first),
        "second_state": asdict(second),
        "tolerance": tolerance,
        "per_plan": per_plan,
        "longest_start_up_s_by_kind": by_kind,
        "longest_start_up_s": longest,
        "start_up_by_rule_s": selected,
        "within_limit": selected <= rule["limit_s"],
        "runs": run_statistics(records),
        "runs_folder": str(out),
    }
    write_json(RUNS_DIR / f"{name}.json", payload)
    print(f"start-up by the rule: {selected:.0f} s (longest {longest:.0f} s, by kind {by_kind})")
    if not payload["within_limit"]:
        print(f"ABOVE THE LIMIT of {rule['limit_s']} s: stop and report", flush=True)


def stage_startup_residual(name: str, startup_name: str) -> None:
    """What is left of the difference between the two initial states after a given time.

    No Dyssol run: reads the kept grids and exports of a start-up measurement. Per excited plan and
    target the largest and the root mean square difference of the two trajectories from a cut time
    on, absolute and relative to the standard deviation of the target in the run from the first
    state (from ``REFERENCE_FROM_S`` on); per plan the solids hold-up of the bed in both states.
    """
    config = load_config()
    rule = config["startup"]
    source = read_json(RUNS_DIR / f"{startup_name}.json")
    out = Path(source["runs_folder"])
    setup = DryerSetup()
    cuts = (600, 900, 1200, 1500, 1800, 2400, 3600)
    reference_from = 1800
    hold_up_at = (0.0, 600.0, 1800.0, 3600.0, 7200.0)
    plans = [f"excited_{seed}" for seed in rule["excited_seeds"]]
    plans += [f"constant_{seed}" for seed in rule["constant_seeds"]]
    per_plan: dict[str, Any] = {}
    for plan_name in plans:
        grids, solids = {}, {}
        for state in ("first", "second"):
            folder = out / f"{plan_name}_{state}"
            with np.load(folder / "grid_1s.npz") as data:
                grids[state] = {key: data[key] for key in data.files}
            export = parse_export(
                (folder / "export.txt").read_text(encoding="utf-8"),
                phases=3,
                compounds=len(DRYER_COMPOUNDS),
                classes=setup.classes,
            )
            times = export["UNIT_STATE_VAR:m_sol0"].time
            mass = sum(
                export[f"UNIT_STATE_VAR:m_sol{i}"].values[:, 0] for i in range(setup.classes)
            )
            solids[state] = [float(np.interp(t, times, mass)) for t in hold_up_at]
        entry: dict[str, Any] = {"bed_solids_kg": {"at_s": list(hold_up_at), **solids}}
        for target in TARGET_NAMES:
            difference = np.abs(grids["first"][target] - grids["second"][target])
            spread = float(grids["first"][target][reference_from:].std())
            entry[target] = {
                "std_first_state": spread,
                "after_s": {
                    str(cut): {
                        "max_abs": float(difference[cut:].max()),
                        "rms": float(np.sqrt(np.mean(difference[cut:] ** 2))),
                        "max_abs_over_std": float(difference[cut:].max() / spread)
                        if spread > 0.0
                        else None,
                    }
                    for cut in cuts
                },
            }
        per_plan[plan_name] = entry
    excited = [p for p in plans if p.startswith("excited")]
    worst = {
        target: {
            str(cut): max(
                per_plan[p][target]["after_s"][str(cut)]["max_abs_over_std"] for p in excited
            )
            for cut in cuts
        }
        for target in TARGET_NAMES
    }
    payload = {
        **environment([RUNS_DIR / f"{name}.json"]),
        "startup_artifact": startup_name,
        "startup_commit": source["provenance"]["git/commit"],
        "reference_from_s": reference_from,
        "per_plan": per_plan,
        "worst_max_abs_over_std_excited": worst,
    }
    write_json(RUNS_DIR / f"{name}.json", payload)
    print(json.dumps(worst, indent=1), flush=True)


# ---------------------------------------------------------------------------------------- data


def stage_data(name: str, workers: int, resume: bool, dry: bool) -> None:
    config = load_config()
    start_up = config["startup"]["selected_s"]
    if start_up is None and not dry:
        raise SystemExit("startup.selected_s is not set -- run and commit the start-up stage")
    pool = pool_plan(config)
    setup = DryerSetup()
    runs = pool.runs()
    out = runs_dir() / name
    out.mkdir(parents=True, exist_ok=True)
    plan_summary = {
        run.run_id: {
            "holds": {c.name: int(run.plan.schedule(c.name)[0].size) for c in run.plan.channels},
            "levels_min": {
                c.name: float(run.plan.schedule(c.name)[1].min()) for c in run.plan.channels
            },
            "levels_max": {
                c.name: float(run.plan.schedule(c.name)[1].max()) for c in run.plan.channels
            },
        }
        for run in runs
    }
    units = [(run.run_id, run.plan, setup, {"role": run.role, "seed": run.seed}) for run in runs]
    records = run_units(
        out, units, workers=workers, resume=resume, process_seconds=DRY_SECONDS if dry else None
    )
    stats = run_statistics(records)
    payload: dict[str, Any] = {
        **environment([RUNS_DIR / f"{name}.json.gz"]),
        **dyssol_environment(),
        "dry_run": dry,
        "workers": workers,
        "pool": asdict(pool),
        "pool_fingerprint": pool.fingerprint,
        "setup": asdict(setup),
        "setup_fingerprint": setup_fingerprint(setup),
        "plan_summary": plan_summary,
        "runs": stats,
        "records": records,
        "runs_folder": str(out),
    }
    if dry:
        write_json(out / f"{name}.json", payload)
        print(f"dry run: {stats['ok']} of {stats['units']} units ok, failed: {stats['failed']}")
        print(f"peak working set of a process: {stats['peak_bytes_max']} bytes", flush=True)
        return
    if stats["failed"]:
        print(f"FAILED runs (not packed): {stats['failed']}", flush=True)
    arrays: dict[str, NDArray[np.float64]] = {}
    for run in runs:
        if run.run_id in stats["failed"]:
            continue
        with np.load(out / run.run_id / "grid_1s.npz") as data:
            for key in data.files:
                arrays[f"{run.run_id}/{key}"] = data[key]
    packed = out / "grid_1s.npz"
    if packed.exists():
        raise SystemExit(f"{packed} exists -- outputs are never overwritten")
    np.savez_compressed(packed, **arrays)
    payload["packed_grid"] = {
        "file": str(packed),
        "bytes": packed.stat().st_size,
        "sha256": sha256_of(packed),
    }
    write_json(RUNS_DIR / f"{name}.json.gz", payload)


def load_data(data_name: str, config: dict[str, Any]) -> tuple[DyssolData, dict[str, Any]]:
    """The data set of a data stage: packed grid (digest checked) -> trajectory on the model grid."""
    artifact = read_json(RUNS_DIR / f"{data_name}.json.gz")
    if artifact["runs"]["failed"]:
        raise SystemExit(f"the data stage has failed runs: {artifact['runs']['failed']}")
    packed = Path(artifact["packed_grid"]["file"])
    if sha256_of(packed) != artifact["packed_grid"]["sha256"]:
        raise SystemExit(f"{packed} is not the file of the data artifact (digest differs)")
    pool = pool_plan(config)
    if pool.fingerprint != artifact["pool_fingerprint"]:
        raise SystemExit("the pools of the YAML are not those of the data artifact")
    start_up = config["startup"]["selected_s"]
    if start_up is None:
        raise SystemExit("startup.selected_s is not set")
    window = config["window"]
    runs = pool.runs()
    grids: dict[str, dict[str, NDArray[np.float64]]] = {run.run_id: {} for run in runs}
    with np.load(packed) as data:
        for key in data.files:
            run_id, signal = key.split("/", 1)
            grids[run_id][signal] = data[key]
    trajectory = build_trajectory(
        runs, grids, sample_time_s=float(window["sample_time_s"]), start_up_s=float(start_up)
    )
    spec = study_spec(
        pool,
        start_up_s=float(start_up),
        sample_time_s=float(window["sample_time_s"]),
        history_length=window["history_length"],
        horizon=window["horizon"],
        stride=window["stride"],
    )
    roles = {role: tuple(r.run_id for r in runs if r.role == role) for role in ROLES}
    fingerprint = (
        f"{pool.fingerprint}:{artifact['setup_fingerprint']}:"
        f"{artifact['packed_grid']['sha256'][:16]}:{start_up:g}"
    )
    info = {
        "data_artifact": data_name,
        "data_commit": artifact["provenance"]["git/commit"],
        "packed_grid_sha256": artifact["packed_grid"]["sha256"],
        "start_up_s": float(start_up),
        "n_steps": trajectory.n_steps,
        "spec": spec.as_parameters(),
        "preset_exceptions": PRESET_EXCEPTIONS,
        "source_fingerprint": fingerprint,
        "fine_grids": grids,
        "runs": runs,
    }
    return DyssolData(trajectory, spec, roles, fingerprint), info


def public_info(info: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in info.items() if k not in ("fine_grids", "runs")}


# ------------------------------------------------------------------------------------ precheck


def persistence_errors(data: DyssolData) -> dict[str, dict[str, float]]:
    """Error of persistence on both test sets: h = 1, h = 36 and the rollout over the whole run."""
    trajectory, window = data.trajectory, data.spec.window
    split = data.split(1)
    train = TrajectoryWindowDataset.from_trajectory(trajectory, split, SplitName.TRAIN, window)
    model = PersistenceModel()
    model.fit(train, seed=0)
    full_horizon = trajectory.n_steps - window.history_length
    out: dict[str, dict[str, float]] = {}
    for name, role in lc.TEST_SETS.items():
        test_split = data.split(1, role)
        metrics: dict[str, float] = {}
        for suffix, config, horizons in (
            ("", window, (1, window.horizon)),
            ("_full", dataclasses.replace(window, horizon=full_horizon, stride=1), (full_horizon,)),
        ):
            dataset = TrajectoryWindowDataset.from_trajectory(
                trajectory, test_split, SplitName.TEST, config, scalers=train.scalers
            )
            result = RolloutEvaluator(horizons=horizons).evaluate(model, dataset)
            for target, by_horizon in result.rmse_run_median_physical.items():
                for horizon, value in by_horizon.items():
                    metrics[f"{target}/h{horizon}{suffix}"] = value
        out[name] = metrics
    return out


def stage_precheck(name: str, data_name: str) -> None:
    config = load_config()
    data, info = load_data(data_name, config)
    trajectory = data.trajectory
    rule = config["reading"]
    index = {run_id: i for i, run_id in enumerate(trajectory.run_id)}
    factor = round(float(config["window"]["sample_time_s"]))
    first = round(info["start_up_s"])
    spread: dict[str, dict[str, Any]] = {}
    loss: dict[str, dict[str, Any]] = {}
    for role in ROLES:
        rows = [index[r] for r in data.roles[role]]
        spread[role], loss[role] = {}, {}
        for column, target in enumerate(TARGET_NAMES):
            values = trajectory.outputs[rows][..., column]
            spread[role][target] = {
                "run_mean": summary(values.mean(axis=1).tolist()),
                "run_mean_std_over_runs": float(values.mean(axis=1).std()),
                "run_std": summary(values.std(axis=1).tolist()),
                "run_range": summary(np.ptp(values, axis=1).tolist()),
                "pooled_std": float(values.std()),
                "min": float(values.min()),
                "max": float(values.max()),
            }
            losses = [
                grid_loss(info["fine_grids"][r][target][first:], factor) for r in data.roles[role]
            ]
            loss[role][target] = {
                "max_abs": summary([v[0] for v in losses]),
                "rms": summary([v[1] for v in losses]),
            }
    thresholds = {
        target: rule["threshold_fraction"] * spread[TEST_EXCITED][target]["run_std"]["median"]
        for target in TARGET_NAMES
    }
    persistence = persistence_errors(data)
    horizon = rule["horizon"]
    key = f"{rule['target']}/h{horizon}"
    trivial = persistence[rule["test_set"]][key] <= thresholds[rule["target"]]
    payload = {
        **environment([RUNS_DIR / f"{name}.json"]),
        "data": public_info(info),
        "guard": data.guard,
        "spread": spread,
        "grid_loss_25s_against_1s": loss,
        "persistence": persistence,
        "threshold_rule": {
            "fraction": rule["threshold_fraction"],
            "of": "median over the runs of the excited test set of the within-run standard deviation",
        },
        "thresholds": thresholds,
        "threshold_over_grid_rms_median": {
            target: thresholds[target] / loss[TEST_EXCITED][target]["rms"]["median"]
            for target in TARGET_NAMES
        },
        "persistence_over_threshold": {
            test: {
                f"{target}/h{h}": persistence[test][f"{target}/h{h}"] / thresholds[target]
                for target in TARGET_NAMES
                for h in (1, horizon)
            }
            for test in persistence
        },
        "trivial_for_reading_target": bool(trivial),
    }
    write_json(RUNS_DIR / f"{name}.json", payload)
    print(json.dumps({"thresholds": thresholds, "trivial": bool(trivial)}, indent=1), flush=True)


# ------------------------------------------------------------------------------------ training


def _init_worker(data_name: str, max_epochs: int) -> None:
    import torch

    torch.set_num_threads(1)
    config = load_config()
    data, _ = load_data(data_name, config)
    _WORKER["data"] = data
    _WORKER["settings"] = lc.TrainingSettings(
        max_epochs=max_epochs, patience=config["training"]["patience"]
    )


def _run_cell(cell: lc.Cell, folder: str) -> tuple[str, bool, float, int | None]:
    target = Path(folder) / f"{cell.key}.json"
    start = time.perf_counter()
    try:
        record = lc.evaluate_cell(_WORKER["data"], cell, _WORKER["settings"])
        record["peak_bytes_worker"] = peak_working_set()
        record["pid"] = os.getpid()
    except Exception:  # one failing cell must not discard the others
        record = {"key": cell.key, "cell": asdict(cell), "failure": traceback.format_exc()}
    elapsed = time.perf_counter() - start
    record["wall_s"] = elapsed
    temporary = target.with_suffix(".tmp")
    temporary.write_text(json.dumps(record, default=_json_default), encoding="utf-8")
    temporary.replace(target)
    return cell.key, "failure" not in record, elapsed, peak_working_set()


def stage_training(
    name: str,
    data_name: str,
    workers: int,
    resume: bool,
    dry: bool,
    probe: bool,
    networks: tuple[str, ...] = lc.NETWORKS,
    arms: tuple[str, ...] = lc.ARMS,
) -> None:
    config = load_config()
    thresholds = config["reading"]["thresholds"]
    if thresholds is None:
        raise SystemExit("reading.thresholds is not set -- run and commit the pre-check first")
    sizes, seeds = config["learning_curve"]["sizes"], config["learning_curve"]["seeds"]
    cells = list(lc.all_cells(sizes, seeds, arms, networks))
    max_epochs = 1 if dry else config["training"]["max_epochs"]
    if probe:
        cells = [
            c
            for c in cells
            if c.model in lc.ALL_NETWORKS and c.n_train == max(sizes) and c.seed == 1
        ]
        workers = 1
    _, info = load_data(data_name, config)
    out = runs_dir() / name
    folder = out / "cells"
    folder.mkdir(parents=True, exist_ok=True)
    done = {p.stem for p in folder.glob("*.json")}
    if done and not resume:
        raise SystemExit(f"{folder} holds cells -- use --resume or another --name")
    # a cell recorded as failed is run again on --resume
    for key in sorted(done):
        if "failure" in read_json(folder / f"{key}.json"):
            (folder / f"{key}.json").unlink()
            done.discard(key)
    todo = [c for c in cells if c.key not in done]
    # large cells first: the tail of the run is short cells
    todo.sort(key=lambda c: (c.model in lc.BASELINES, -c.n_train, c.arm, c.model, c.seed))
    print(f"{len(cells)} cells, {len(done)} done, {len(todo)} to do, {workers} workers", flush=True)
    start = time.perf_counter()
    peaks: dict[int, int] = {}
    with ProcessPoolExecutor(
        max_workers=workers, initializer=_init_worker, initargs=(data_name, max_epochs)
    ) as pool:
        futures = [pool.submit(_run_cell, cell, str(folder)) for cell in todo]
        for count, future in enumerate(as_completed(futures), start=1):
            key, ok, elapsed, peak = future.result()
            print(
                f"[{count}/{len(todo)}] {key}: {'ok' if ok else 'FAILED'}, {elapsed:.1f} s, "
                f"peak {(peak or 0) / 2**20:.0f} MB, elapsed {time.perf_counter() - start:.0f} s",
                flush=True,
            )
    records = {c.key: read_json(folder / f"{c.key}.json") for c in cells}
    for record in records.values():
        if record.get("pid") is not None and record.get("peak_bytes_worker"):
            peaks[record["pid"]] = max(peaks.get(record["pid"], 0), record["peak_bytes_worker"])
    failed = sorted(k for k, r in records.items() if "failure" in r)
    payload = {
        **environment([RUNS_DIR / f"{name}.json.gz"]),
        "data": public_info(info),
        "dry_run": dry,
        "probe": probe,
        "workers": workers,
        "networks": list(networks),
        "arms": list(arms),
        "max_epochs": max_epochs,
        "patience": config["training"]["patience"],
        "sizes": sizes,
        "seeds": seeds,
        "thresholds": thresholds,
        "wall_s_this_invocation": time.perf_counter() - start,
        "cell_wall_s_sum": sum(r["wall_s"] for r in records.values()),
        "cell_wall_s_max": max(r["wall_s"] for r in records.values()),
        "peak_bytes_worker_max": max(peaks.values()) if peaks else None,
        "failed": failed,
        "cells": records,
    }
    if dry or probe:
        write_json(out / f"{name}.json.gz", payload)
    else:
        write_json(RUNS_DIR / f"{name}.json.gz", payload)
    print(
        f"cells {len(records)}, failed {failed}, largest cell {payload['cell_wall_s_max']:.1f} s, "
        f"peak per worker {(payload['peak_bytes_worker_max'] or 0) / 2**20:.0f} MB",
        flush=True,
    )


# -------------------------------------------------------------------------------------- timing


def stage_timing(name: str, data_name: str, networks: tuple[str, ...] = lc.NETWORKS) -> None:
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        if os.environ.get(variable) != "1":
            raise SystemExit(f"start the timing stage with {variable}=1")
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    config = load_config()
    data, info = load_data(data_name, config)
    trajectory, window = data.trajectory, data.spec.window
    n_train = max(config["learning_curve"]["sizes"])
    split = data.split(1).subset(n_train)
    train = TrajectoryWindowDataset.from_trajectory(trajectory, split, SplitName.TRAIN, window)
    validation = TrajectoryWindowDataset.from_trajectory(
        trajectory, split, SplitName.VAL, window, scalers=train.scalers
    )
    test = TrajectoryWindowDataset.from_trajectory(
        trajectory, split, SplitName.TEST, window, scalers=train.scalers
    )
    full_horizon = trajectory.n_steps - window.history_length
    full = TrajectoryWindowDataset.from_trajectory(
        trajectory,
        split,
        SplitName.TEST,
        dataclasses.replace(window, horizon=full_horizon, stride=1),
        scalers=train.scalers,
    )

    def timed(call: Any, repeats: int) -> dict[str, float]:
        for _ in range(3):
            call()
        times = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            call()
            times.append(time.perf_counter() - t0)
        return {"median_s": statistics.median(times), "min_s": min(times), "repeats": repeats}

    settings = lc.TrainingSettings(max_epochs=2, patience=config["training"]["patience"])
    results: dict[str, Any] = {}
    for label in (*lc.BASELINES, *networks):
        arm = lc.NO_ARM if label in lc.BASELINES else lc.ARM_EARLY_STOPPING
        model = lc.build_model(lc.Cell(label, arm, n_train, 1), settings)
        model.fit(train, seed=1, validation=validation)
        batch, single, run = test.full_batch(), test.batch([0]), full.batch([0])
        results[label] = {
            "n_parameters": model.n_parameters,
            "windows_in_batch": batch.n_windows,
            "batch_of_all_windows": timed(lambda m=model, b=batch: m.predict(b), 15),
            "one_window_36_steps": timed(lambda m=model, b=single: m.predict(b), 300),
            "one_run_rollout": timed(lambda m=model, b=run: m.predict(b), 100),
        }
        print(label, results[label]["one_window_36_steps"], flush=True)
    payload = {
        **environment([RUNS_DIR / f"{name}.json"]),
        "data": public_info(info),
        "threads": 1,
        "fit_epochs": 2,
        "networks": list(networks),
        "n_train": n_train,
        "horizon_steps": window.horizon,
        "full_rollout_steps": full_horizon,
        "sample_time_s": data.spec.sample_time_s,
        "models": results,
    }
    write_json(RUNS_DIR / f"{name}.json", payload)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--stage",
        required=True,
        choices=("startup", "startup-residual", "data", "precheck", "training", "timing"),
    )
    parser.add_argument("--name", required=True, help="name of the output (folder and artifact)")
    parser.add_argument(
        "--data",
        help="name of the data artifact (precheck, training, timing) or of the start-up "
        "measurement (startup-residual)",
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--probe", action="store_true")
    parser.add_argument(
        "--networks",
        default=",".join(lc.NETWORKS),
        help="networks of the training and timing stage, comma-separated (default: Befund 136)",
    )
    parser.add_argument(
        "--arms",
        default=",".join(lc.ARMS),
        help="arms of the training stage, comma-separated (default: Befund 136)",
    )
    args = parser.parse_args()
    if args.workers > 8:
        raise SystemExit("at most 8 workers (physical cores)")
    networks = tuple(args.networks.split(","))
    arms = tuple(args.arms.split(","))
    if not set(networks) <= set(lc.ALL_NETWORKS) or len(set(networks)) != len(networks):
        raise SystemExit(f"--networks: distinct names of {lc.ALL_NETWORKS}")
    if not set(arms) <= set(lc.ARMS) or len(set(arms)) != len(arms):
        raise SystemExit(f"--arms: distinct names of {lc.ARMS}")
    require_clean_tree()
    if args.stage == "startup":
        stage_startup(args.name, args.workers, args.resume)
    elif args.stage == "data":
        stage_data(args.name, args.workers, args.resume, args.dry_run)
    elif args.stage == "startup-residual":
        if not args.data:
            raise SystemExit("--stage startup-residual needs --data <start-up measurement>")
        stage_startup_residual(args.name, args.data)
    else:
        if not args.data:
            raise SystemExit(f"--stage {args.stage} needs --data")
        if args.stage == "precheck":
            stage_precheck(args.name, args.data)
        elif args.stage == "training":
            stage_training(
                args.name,
                args.data,
                args.workers,
                args.resume,
                args.dry_run,
                args.probe,
                networks,
                arms,
            )
        else:
            stage_timing(args.name, args.data, networks)


if __name__ == "__main__":
    main()
