r"""Driver of the case-size study: cases 1 and 2 over the size ratio of the two lines.

Design: ``docs/53_case_size.md``; the pre-registered reading is in the docstring of
``scripts/analyze_case_size.py``. This script only evaluates the points: the eight inputs of
Befund 121 and the size ratio of the lines (dry-air flow of line 2 over line 1), with the
evaluator of Befund 121 in its three modes and circuits that grow with their lines. Units: one
chunk of one set (``box``, ``test``) in one circuit variant (``main``; on the test stream also
both circuits times the factors of the configuration).

Every finished unit is appended to a cache outside the working tree
(``$TWINLINK_RUNS_DIR/<name>_cache.jsonl``, default ``C:/twinlink_runs/<branch>``), so that an
interrupted run continues with ``--resume``; a failure in one unit is logged and does not discard
the others. At the end the arrays are written to ``artifacts/runs/<name>.npz`` and the record
with the controls (a) and (b) to ``artifacts/runs/<name>.json``. Artifacts are never overwritten.

``--dry-run``: the same units with two points each, in memory; the timing, the peak memory per
worker and the controls are printed, the analysis is run once on the sample to exercise its code
(its numbers are not printed), nothing is written and the tree may be dirty.

Run from a clean working tree with ``tools/run_here.sh scripts/run_case_size.py``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS / "verify"))

from _common import (  # noqa: E402
    NO_HEAT_NETWORK,
    REPO_ROOT,
    RUNS_DIR,
    git,
    provenance,
    require_clean_tree,
)

from twinlink_ml.case_size import analysis, study  # noqa: E402
from twinlink_ml.case_size.config import (  # noqa: E402
    DEFAULT_CONFIG_PATH,
    CaseSizeConfig,
    load_config,
)
from twinlink_ml.case_size.design import INPUT_NAMES  # noqa: E402
from twinlink_ml.dyssol_steady.flowsheet import peak_working_set  # noqa: E402

DEFAULT_NAME = "case_size_v1"
_WORKER: dict[str, Any] = {}


def runs_dir() -> Path:
    default = Path("C:/twinlink_runs") / (git("rev-parse", "--abbrev-ref", "HEAD") or "detached")
    return Path(os.environ.get("TWINLINK_RUNS_DIR", default))


def _init(config: CaseSizeConfig, dry_run: bool) -> None:
    _WORKER["config"] = config
    _WORKER["dry_run"] = dry_run


def _task_worker(task: study.Task) -> dict[str, Any]:
    t0 = time.perf_counter()
    try:
        result = study.run_task(_WORKER["config"], task, _WORKER["dry_run"])
    except Exception:
        return {
            "task": list(task),
            "ok": False,
            "error": traceback.format_exc(),
            "seconds": time.perf_counter() - t0,
        }
    peak = peak_working_set()
    return {
        "task": list(task),
        "ok": True,
        "result": result,
        "peak_memory_mb": peak / 2**20 if peak else None,
    }


class Cache:
    """Finished units: in memory, and appended to a JSONL file unless ``path`` is ``None``."""

    def __init__(self, path: Path | None, header: dict[str, Any], resume: bool) -> None:
        self.path = path
        self.done: dict[str, dict[str, Any]] = {}
        if path is None:
            return
        if path.exists():
            if not resume:
                raise SystemExit(f"{path} exists -- pass --resume or use a new name")
            with path.open(encoding="utf-8") as handle:
                first = json.loads(handle.readline())
                if first.get("header") != header:
                    raise SystemExit(f"{path} was written by another commit or config: {first}")
                for line in handle:
                    record = json.loads(line)
                    if record.get("ok"):
                        self.done[study.task_key(tuple(record["task"]))] = record
            print(f"resume: {len(self.done)} cached units", flush=True)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"header": header}) + "\n", encoding="utf-8")

    def add(self, record: dict[str, Any]) -> None:
        if self.path is not None:
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record) + "\n")
        if record.get("ok"):
            self.done[study.task_key(tuple(record["task"]))] = record


def run_pool(
    tasks: list[study.Task], cache: Cache, workers: int, config: CaseSizeConfig, dry_run: bool
) -> list[dict[str, Any]]:
    todo = [t for t in tasks if study.task_key(t) not in cache.done]
    failures: list[dict[str, Any]] = []
    print(f"{len(todo)} of {len(tasks)} units to run, {workers} workers", flush=True)
    if not todo:
        return failures
    t0 = time.perf_counter()
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(config, dry_run)) as pool:
        futures = [pool.submit(_task_worker, t) for t in todo]
        for k, future in enumerate(as_completed(futures), 1):
            record = future.result()
            cache.add(record)
            elapsed = time.perf_counter() - t0
            status = (
                f"ok, {len(record['result']['points'])} points, "
                f"{record['result']['point_errors']} point errors"
                if record["ok"]
                else "FAILED"
            )
            print(f"[{elapsed:6.0f} s] {k}/{len(todo)} {record['task']} {status}", flush=True)
            if not record["ok"]:
                print(record["error"], flush=True)
                failures.append({"task": record["task"], "error": record["error"][-400:]})
    return failures


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", maxsplit=1)[0])
    parser.add_argument("--name", default=DEFAULT_NAME, help="name of the artifact")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--dry-run", action="store_true", help="two points per unit, write nothing")
    parser.add_argument("--resume", action="store_true", help="continue from the cache")
    args = parser.parse_args()
    config = load_config()
    if not 1 <= args.workers <= config.max_workers:
        raise SystemExit(f"1 to {config.max_workers} workers (physical cores of this machine)")
    json_path, npz_path = RUNS_DIR / f"{args.name}.json", RUNS_DIR / f"{args.name}.npz"
    cache_path = None
    if not args.dry_run:
        require_clean_tree()
        for path in (json_path, npz_path):
            if path.exists():
                raise SystemExit(f"{path} exists -- artifacts are never overwritten")
        cache_path = runs_dir() / f"{args.name}_cache.jsonl"
    record = provenance(NO_HEAT_NETWORK)
    header = {"commit": record["git/commit"], "config": config.fingerprint}
    cache = Cache(cache_path, header, args.resume)

    t0 = time.perf_counter()
    controls = study.controls(config)
    print(f"controls (a) and (b) on {controls['points']} points: {controls}", flush=True)
    tasks = study.task_list(config)
    failures = run_pool(tasks, cache, args.workers, config, args.dry_run)
    wall = time.perf_counter() - t0
    done = cache.done
    point_errors = sum(r["result"]["point_errors"] for r in done.values())
    peaks = [r["peak_memory_mb"] for r in done.values() if r.get("peak_memory_mb")]
    seconds = sum(r["result"]["seconds"] for r in done.values())
    points = sum(len(r["result"]["points"]) for r in done.values())
    run_controls = {
        **controls,
        "units_total": len(tasks),
        "units_done": len(done),
        "failed_units": failures,
        "point_errors": point_errors,
    }
    print(
        f"{len(done)} of {len(tasks)} units, {len(failures)} failed, {point_errors} point errors, "
        f"{points} points in {seconds:.0f} CPU s ({wall:.0f} s wall), peak memory per worker "
        f"{max(peaks) if peaks else float('nan'):.0f} MB",
        flush=True,
    )
    if args.dry_run:
        full = sum(len(study.task_points(config, t, dry_run=False)) for t in tasks)
        print(
            f"projected main run: {full} points, {seconds / max(points, 1) * full / 60:.1f} CPU min, "
            f"{seconds / max(points, 1) * full / 60 / args.workers:.1f} min wall with "
            f"{args.workers} workers (timing, not a result)"
        )
        if len(done) == len(tasks):
            sample = dict(config.points)
            small = study.assemble(config, {k: r["result"] for k, r in done.items()})
            result = analysis.analyse(small, config, run_controls)
            decided = {m: result["modes"][m]["reading_g"]["n"] for m in result["modes"]}
            print(f"analysis ran on the dry-run sample of {sample} (decided test points {decided})")
            print("its hit rates and codes are not printed: the sample is no result")
        print("dry run: nothing written")
        return
    if failures or len(done) != len(tasks):
        raise SystemExit("units failed or are missing -- fix and continue with --resume")
    arrays = study.assemble(config, {k: r["result"] for k, r in done.items()})
    np.savez_compressed(npz_path, **arrays)
    payload: dict[str, Any] = {
        "provenance": record,
        "study": "case_size",
        "name": args.name,
        "config_path": str(DEFAULT_CONFIG_PATH.relative_to(REPO_ROOT)).replace("\\", "/"),
        "config_fingerprint": config.fingerprint,
        "config": config.raw,
        "case_ranking_config_fingerprint": config.ranking.fingerprint,
        "box": config.ranking.box.as_dict(),
        "input_names": list(INPUT_NAMES),
        "controls": run_controls,
        "points": dict(config.points),
        "variants": {name: list(config.variants(name)) for name in config.points},
        "peak_memory_mb_per_worker_max": max(peaks) if peaks else None,
        "cpu_seconds": seconds,
        "wall_seconds": wall,
        "timing_context": f"workers = {args.workers} on this machine; not a result",
        "arrays": npz_path.name,
        "array_keys": sorted(arrays),
    }
    json_path.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print(f"wrote {npz_path} and {json_path}")


if __name__ == "__main__":
    main()
