"""Classifying discharge of the stock spray granulator: the Dyssol stages and the pack.

Design and rules: ``docs/NN_dyssol_sprgran_classify_probe.md``. The runs are
:class:`twinlink_ml.dyssol_dynamic.spray_classify.ClassifyRun`; script, run, export, balances and
the live check for a run that stands still are those of the transfer study of Befund 140
(``run_dyssol_sprgran_transfer.run_one``) and of the probe of Befund 137, imported, not copied.
Nothing here comes from a plant or a partner model. Descriptive: no training, no reading.

Stages
------
``--stage runs --set dry|probe|main|repeat --name <folder> [--resume] [--main-name <folder>]``
    Writes the supplemented materials database into the folder if it is not there (as the probe
    of Befund 137), checks one ``DyssolC --version`` and runs the set: ``dry`` the six runs of
    the main run cut to 600 s (four processes), ``probe`` two runs of 2 h at once, ``main`` the
    six runs with the process time, wall-time limit and number of processes of the YAML (filled
    from the stage ``cut`` by an own commit), ``repeat`` the runs of ``--main-name`` that stuck
    or hit their limit, once, with the next seed. A run is a unit: its record is written when it
    ends, ``--resume`` skips it, a failing run does not stop the others. A start that has not
    begun its job after 2 min is stopped and nothing more is started (licence dialog). A run
    whose last process time is printed more than 60 times is stopped while it runs.
``--stage runs --set diag --name <folder>``
    The four runs of the diagnosis after the dry run (section 10 of the design), four at once.
``--stage runs --set variants --name <folder>``
    Four single changes of the bed N after the diagnosis (section 10 of the design), four at once.
``--stage cut --dry-name <folder> --probe-name <folder> [--extra-names <folders>]``
    No Dyssol run. The cut rule of the design from the records of dry run and probe (the wall
    time of the sets in ``--extra-names``, diagnosis and variants, counts as used); writes
    ``cut.json`` into the probe folder and prints the entries for the YAML.
``--stage pack --name <main folder> --dry-name <folder> --probe-name <folder> --artifact <name> [--repeat-names <folders>] [--extra-names <folders>]``
    No Dyssol run. Stationarity, regressions, hourly tables, size distributions at every hour,
    balances and cost of every run into ``artifacts/runs/<artifact>.json``.

Output of the run stages: ``C:/twinlink_runs/<branch>/<name>/``, never overwritten. Clean tree
required; start with ``tools/run_here.sh scripts/run_dyssol_sprgran_classify_probe.py ...``.
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from numpy.typing import NDArray

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "verify"))
sys.path.insert(0, str(ROOT / "scripts"))

import run_dyssol_sprgran_probe as base  # noqa: E402
import run_dyssol_sprgran_transfer as transfer  # noqa: E402
from _common import NO_HEAT_NETWORK, provenance, require_clean_tree, write_artifact  # noqa: E402

from twinlink_ml.dyssol_dynamic.export import parse_export  # noqa: E402
from twinlink_ml.dyssol_dynamic.spray_classify import (  # noqa: E402
    LEVELS_KG_PER_H,
    MAX_PROCESSES,
    STEADY_QUANTITIES,
    STEADY_TOLERANCE,
    WINDOW_S,
    ClassifyRun,
    diagnostic_runs,
    dry_runs,
    main_duration,
    main_runs,
    pooled_rate_regression,
    probe_runs,
    rate_regression,
    repeat_run,
    run_name,
    stationarity,
    variant_runs,
    window_means,
)
from twinlink_ml.dyssol_dynamic.spray_granulator import SPRAY_RATE  # noqa: E402

chain = base.chain
CONFIG = ROOT / "conf" / "dyssol_dynamic" / "dyssol_sprgran_classify_probe.yaml"
SETS = ("dry", "diag", "variants", "probe", "main", "repeat")
RATE_TARGETS = ("bed_d50_m", "bed_d10_m", "bed_d90_m", "product_d50_m")
SNAPSHOT_S = 3600.0
HOURLY = (
    "bed_d10_m",
    "bed_d50_m",
    "bed_d90_m",
    "product_d10_m",
    "product_d50_m",
    "product_d90_m",
    "bed_solids_kg",
    "bed_height_m",
    "product_solids_kg_per_s",
    "dust_solids_kg_per_s",
    "nuclei_kg_per_s",
    SPRAY_RATE,
    "bed_moisture_kg_per_kg",
    "exhaust_temperature_kelvin",
)


def load_config() -> dict[str, Any]:
    return dict(yaml.safe_load(CONFIG.read_text(encoding="utf-8")))


def failed(record: dict[str, Any]) -> bool:
    run = record.get("run", {})
    return run.get("returncode") != 0 or "native_grid" not in record


def repeated_anywhere(runs_dir: Path, name: str) -> bool:
    """Whether a folder ``repeat_*`` beside the output folder holds this repetition already."""
    return any(
        (folder / f"{name}.json").exists() or (folder / name).exists()
        for folder in runs_dir.glob("repeat_*")
    )


def stage_runs(
    out: Path,
    which: str,
    resume: bool,
    main_name: str | None,
    workers_given: int | None,
    wall_limit: float | None = None,
) -> None:
    if not (out / base.SUPPLEMENTED_DB).exists():
        base.stage_database(out)
    workers = MAX_PROCESSES
    if which == "dry":
        runs = list(dry_runs())
    elif which == "diag":
        runs = list(diagnostic_runs())
    elif which == "variants":
        runs = list(variant_runs())
    elif which == "probe":
        runs, workers = list(probe_runs()), 2
    elif which == "main":
        main = load_config()["main"]
        if main.get("duration_s") is None or main.get("wall_limit_s") is None:
            raise SystemExit("the YAML has no process time yet -- run --stage cut and commit it")
        runs = list(main_runs(float(main["duration_s"]), float(main["wall_limit_s"])))
        workers = int(main["processes"])
    else:
        if not main_name:
            raise SystemExit("--main-name is required for --set repeat")
        source = base.output_dir(main_name)
        main = load_config()["main"]
        # only runs that have ended and failed: the main run may still be computing the others
        runs = [
            repeat_run(run)
            for run in main_runs(float(main["duration_s"]), float(main["wall_limit_s"]))
            if (source / f"{run.name}.json").exists()
            and failed(base.read_json(source / f"{run.name}.json"))
            and not repeated_anywhere(out.parent, repeat_run(run).name)
        ]
        if not runs:
            print("no run of the main run failed -- nothing to repeat", flush=True)
            return
        workers = min(len(runs), workers_given or 1)
        if wall_limit is not None:  # setting 23: a repetition ends before the budget does
            runs = [
                replace(run, wall_limit_s=min(run.wall_limit_s or wall_limit, wall_limit))
                for run in runs
            ]
    if workers > MAX_PROCESSES:
        raise SystemExit(f"at most {MAX_PROCESSES} DyssolC processes at once")
    base.require_dyssol_start()
    env = {
        **chain.environment(),
        "memory_total_bytes": transfer.total_memory_bytes(),
        "stop_when_stuck": True,
        "set": which,
    }
    transfer.run_group(out, which, runs, workers, resume, env)


# ------------------------------------------------------------------------------------------ cut


def records_of(out: Path, runs: list[ClassifyRun]) -> dict[str, dict[str, Any]]:
    return {
        run.name: base.read_json(out / f"{run.name}.json")
        for run in runs
        if (out / f"{run.name}.json").exists()
    }


def group_wall(out: Path, group: str) -> float:
    return float(base.read_json(out / f"group_{group}.json")["wall_s"])


def extra_walls(folders: list[Path]) -> dict[str, float]:
    """Wall time of every set in further folders (diagnosis, variants): part of the budget."""
    return {
        f"{folder.name}/{path.stem}": float(base.read_json(path)["wall_s"])
        for folder in folders
        for path in sorted(folder.glob("group_*.json"))
    }


def stage_cut(dry: Path, probe: Path, extra: list[Path]) -> None:
    dry_records = records_of(dry, list(dry_runs()))
    probe_records = records_of(probe, list(probe_runs()))
    if len(probe_records) != len(probe_runs()) or any(failed(r) for r in probe_records.values()):
        raise SystemExit("a probe run failed or is missing -- the cut rule has no basis; report")
    per_s = max(r["run"]["wall_s_per_process_second"] for r in probe_records.values())
    peaks = [
        r["run"]["peak_bytes"]
        for r in (*dry_records.values(), *probe_records.values())
        if r.get("run", {}).get("peak_bytes")
    ]
    walls = {
        "dry": group_wall(dry, "dry"),
        "probe": group_wall(probe, "probe"),
        **extra_walls(extra),
    }
    memory = next(iter(probe_records.values())).get("memory_total_bytes")
    decision = main_duration(per_s, sum(walls.values()), max(peaks), memory)
    decision["used_wall_s_by_set"] = walls
    decision["dry_runs_failed"] = sorted(n for n, r in dry_records.items() if failed(r))
    decision["dry_runs"] = len(dry_records)
    chain.write_json(probe / "cut.json", decision)
    print(json.dumps(decision, indent=1))
    if not decision["stop"]:
        print(
            "YAML main: duration_s "
            f"{decision['duration_s']:.0f}, wall_limit_s {decision['wall_limit_s']:.0f}, "
            f"processes {decision['processes']}"
        )


# ----------------------------------------------------------------------------------------- pack


def cost(record: dict[str, Any]) -> dict[str, Any]:
    run = record.get("run", {})
    keys = (
        "returncode",
        "wall_s",
        "simulation_s",
        "job_s",
        "peak_bytes",
        "process_seconds",
        "wall_s_per_process_second",
        "simulation_s_per_process_second",
        "wall_limit_s",
        "stopped_at_wall_limit",
        "stopped_when_stuck",
        "last_logged_process_s",
        "times_the_last_one_was_logged",
        "stuck",
        "result_bytes",
    )
    return {
        **{key: run.get(key) for key in keys},
        "messages": record.get("messages"),
        "native_points": record.get("native_grid", {}).get("points"),
        "export_gz_bytes": record.get("export_gz_bytes"),
        "analysis_wall_s": record.get("analysis_wall_s"),
        "failure": record.get("failure"),
    }


def hourly(grid: dict[str, NDArray[np.float64]], run: ClassifyRun) -> dict[str, Any]:
    t = grid["time_s"]
    means = {name: window_means(t, grid[name]) for name in HOURLY}
    setup = run.setup()
    fed = setup.suspension_solid_fraction * means[SPRAY_RATE] + means["nuclei_kg_per_s"]
    return {
        **{name: [float(v) for v in values] for name, values in means.items()},
        "solids_fed_kg_per_s": [float(v) for v in fed],
        "product_over_fed": [float(v) for v in means["product_solids_kg_per_s"] / fed],
        "dust_over_fed": [float(v) for v in means["dust_solids_kg_per_s"] / fed],
    }


def regressions(
    grid: dict[str, NDArray[np.float64]], steady_from_s: float | None
) -> dict[str, Any]:
    t = grid["time_s"]
    phases: dict[str, tuple[float, float | None]] = {"after_1800_s": (1800.0, None)}
    if steady_from_s is not None:
        phases["before_steady"] = (1800.0, steady_from_s)
        phases["steady"] = (max(steady_from_s, 1800.0), None)
    return {
        phase: {
            target: rate_regression(t, grid[target], grid[SPRAY_RATE], start, end)
            for target in RATE_TARGETS
        }
        for phase, (start, end) in phases.items()
    }


def pooled_by_hour(
    grids: dict[str, dict[str, NDArray[np.float64]]], runs: list[ClassifyRun]
) -> dict[str, Any]:
    """Per hour of process time, the regression of the rate on the spray rate pooled over the
    runs of one start bed at the three levels (setting 20); the first hour from 1800 s on."""
    out: dict[str, Any] = {}
    for bed in sorted({run.start_bed for run in runs}):
        members = [run for run in runs if run.start_bed == bed and run.name in grids]
        if len(members) < 2:
            continue
        hours = int(min(run.duration_s for run in members) // WINDOW_S)
        out[bed] = {
            target: [
                pooled_rate_regression(
                    [
                        (grids[r.name]["time_s"], grids[r.name][target], grids[r.name][SPRAY_RATE])
                        for r in members
                    ],
                    max(k * WINDOW_S, 1800.0),
                    (k + 1) * WINDOW_S,
                )
                for k in range(hours)
            ]
            for target in RATE_TARGETS
        }
    return out


def snapshots(folder: Path, run: ClassifyRun) -> dict[str, Any]:
    """Mass fractions of the size classes of bed and product at every full hour."""
    with gzip.open(folder / "export.txt.gz", "rt", encoding="utf-8") as packed:
        text = packed.read()
    setup = run.setup()
    data = parse_export(text, phases=3, compounds=4, classes=setup.classes)
    times = np.arange(0.0, run.duration_s + 1e-9, SNAPSHOT_S)
    bed = base.bed_distribution(data, times, setup)
    product = chain.on(data["STREAM_PSD:Product"], times)
    return {
        "edges_m": list(setup.size_edges_m),
        "time_s": [float(v) for v in times],
        "bed": [[float(v) for v in row] for row in bed],
        "product": [[float(v) for v in row] for row in product],
    }


def first_agreement(
    a: dict[str, NDArray[np.float64]], b: dict[str, NDArray[np.float64]]
) -> dict[str, Any]:
    """From which window on the window means of two runs differ by at most the tolerance."""
    out: dict[str, Any] = {}
    for name in STEADY_QUANTITIES:
        ma = window_means(a["time_s"], a[name])
        mb = window_means(b["time_s"], b[name])
        size = min(ma.size, mb.size)
        gap = np.abs(ma[:size] - mb[:size]) / np.abs(0.5 * (ma[:size] + mb[:size]))
        within = np.isfinite(gap) & (gap <= STEADY_TOLERANCE)
        start = next((k for k in range(size) if np.all(within[k:])), None)
        out[name] = {
            "relative_gap": [float(v) for v in gap],
            "within_tolerance_from_s": None if start is None else start * WINDOW_S,
        }
    return out


def stage_pack(
    name: str,
    dry_name: str,
    probe_name: str,
    artifact: str,
    repeat_names: list[str],
    extra_names: list[str],
) -> None:
    out, dry, probe = (base.output_dir(n) for n in (name, dry_name, probe_name))
    main = load_config()["main"]
    runs = list(main_runs(float(main["duration_s"]), float(main["wall_limit_s"])))
    records = records_of(out, runs)
    grids: dict[str, dict[str, NDArray[np.float64]]] = {}
    per_run: dict[str, Any] = {}
    for run in runs:
        record = records.get(run.name)
        if record is None:
            per_run[run.name] = {"missing": True}
            continue
        entry: dict[str, Any] = {
            "start_bed": run.start_bed,
            "level_kg_per_h": run.level_kg_per_h,
            "solids_fed_kg_per_s_at_level": run.solids_fed_kg_per_s(),
            "residence_time_s_from_design": run.residence_time_s(),
            "plan_holds": record.get("plan_holds"),
            "cost": cost(record),
        }
        if not failed(record):
            grid = base.load_grid(out, run.name, "25s")
            grids[run.name] = grid
            steady = stationarity(grid)
            entry.update(
                {
                    "balances_native": record["balances_native"],
                    "first_last": record["first_last"],
                    "top_class_share_at_end": record["top_class_share_at_end"],
                    "all_values_finite": record["all_values_finite"],
                    "not_finite": record["not_finite"],
                    "plan_applied": record["plan_applied_max_abs_deviation_on_1s_grid"],
                    "stationarity": steady,
                    "steady_from_residence_times": (
                        None
                        if steady["steady_from_s"] is None
                        else steady["steady_from_s"] / run.residence_time_s()
                    ),
                    "hourly": hourly(grid, run),
                    "rate_regression": regressions(grid, steady["steady_from_s"]),
                    "size_distributions": snapshots(out / run.name, run),
                }
            )
        per_run[run.name] = entry
    start_beds = {
        f"{level:g}": first_agreement(grids[run_name("A", level)], grids[run_name("N", level)])
        for level in LEVELS_KG_PER_H
        if run_name("A", level) in grids and run_name("N", level) in grids
    }
    repeats: dict[str, Any] = {}
    repeated: list[ClassifyRun] = []
    for folder in (base.output_dir(n) for n in repeat_names):
        for path in sorted(folder.glob("cls_*.json")):
            record = base.read_json(path)
            entry: dict[str, Any] = {"cost": cost(record)}
            if not failed(record):
                spec = record["spec"]
                run = ClassifyRun(
                    **{k: v for k, v in spec.items() if k != "overrides"},
                    overrides=tuple(tuple(x) for x in spec.get("overrides", ())),
                )
                grid = base.load_grid(folder, run.name, "25s")
                steady = stationarity(grid)
                entry.update(
                    {
                        "balances_native": record["balances_native"],
                        "first_last": record["first_last"],
                        "top_class_share_at_end": record["top_class_share_at_end"],
                        "stationarity": steady,
                        "hourly": hourly(grid, run),
                        "rate_regression": regressions(grid, steady["steady_from_s"]),
                        "size_distributions": snapshots(folder / run.name, run),
                    }
                )
                grids[run.name] = grid
                repeated.append(run)
            repeats[path.stem] = entry
    payload = {
        "_provenance": provenance(NO_HEAT_NETWORK),
        "design": "docs/NN_dyssol_sprgran_classify_probe.md",
        "config": load_config(),
        "runs": per_run,
        "start_bed_agreement": start_beds,
        # a repetition that finished stands in for its main run (which has no grid)
        "pooled_rate_regression_by_hour": pooled_by_hour(grids, [*runs, *repeated]),
        "repeat": repeats,
        "dry_run": {n: cost(r) for n, r in records_of(dry, list(dry_runs())).items()},
        "probe": {
            n: {
                "cost": cost(r),
                "first_last": r.get("first_last"),
                "balances_native": r.get("balances_native"),
            }
            for n, r in records_of(probe, list(probe_runs())).items()
        },
        "cut": base.read_json(probe / "cut.json"),
        "diagnosis": {
            extra: {
                path.stem: cost(base.read_json(path))
                for path in sorted(base.output_dir(extra).glob("*.json"))
                if path.stem not in ("database",) and not path.stem.startswith("group_")
            }
            for extra in extra_names
        },
        "extra_set_walls": extra_walls([base.output_dir(n) for n in extra_names]),
        "groups": {
            group: base.read_json(folder / f"group_{group}.json")
            for group, folder in (("dry", dry), ("probe", probe), ("main", out))
            if (folder / f"group_{group}.json").exists()
        },
        "database": base.read_json(out / "database.json"),
        "run_specs": {run.name: asdict(run) for run in runs},
    }
    write_artifact(artifact, payload)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stage", required=True, choices=("runs", "cut", "pack"))
    parser.add_argument("--set", choices=SETS, help="runs: which set")
    parser.add_argument("--name", help="runs, pack: output folder below the runs folder")
    parser.add_argument("--dry-name")
    parser.add_argument("--probe-name")
    parser.add_argument("--main-name", help="runs --set repeat: folder of the main run")
    parser.add_argument(
        "--repeat-names", nargs="*", default=[], help="pack: folders of the repetitions, if any"
    )
    parser.add_argument(
        "--wall-limit",
        type=float,
        help="runs --set repeat: cap of the wall-time limit [s] (setting 23: the end of the budget)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        help="runs --set repeat: processes for the repetitions (default 1; the main run may "
        "still hold processes)",
    )
    parser.add_argument(
        "--extra-names",
        nargs="*",
        default=[],
        help="cut, pack: folders of the diagnosis and the variants (their wall time counts)",
    )
    parser.add_argument("--artifact")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    require_clean_tree()
    if args.stage == "runs":
        if not (args.set and args.name):
            raise SystemExit("--set and --name are required for --stage runs")
        out = base.output_dir(args.name)
        out.mkdir(parents=True, exist_ok=True)
        stage_runs(out, args.set, args.resume, args.main_name, args.workers, args.wall_limit)
    elif args.stage == "cut":
        if not (args.dry_name and args.probe_name):
            raise SystemExit("--dry-name and --probe-name are required for --stage cut")
        extra = [base.output_dir(n) for n in args.extra_names]
        stage_cut(base.output_dir(args.dry_name), base.output_dir(args.probe_name), extra)
    else:
        if not (args.name and args.dry_name and args.probe_name and args.artifact):
            raise SystemExit("--name, --dry-name, --probe-name and --artifact are required")
        stage_pack(
            args.name,
            args.dry_name,
            args.probe_name,
            args.artifact,
            args.repeat_names,
            args.extra_names,
        )


if __name__ == "__main__":
    main()
