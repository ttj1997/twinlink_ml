"""RL arm of the dynamic headroom problem: SAC and TD3 against R0 and R1 on the grey-box truth model.

Study document: ``docs/57_dynamic_headroom_rl.md``; settings and placeholders:
``conf/headroom/dynamic_headroom_rl.yaml`` (reads ``conf/headroom/dynamic_headroom.yaml``); reading
(pre-registered): docstring of ``scripts/analyze_dynamic_headroom_rl.py``.

Question: Befund 105 compared R0-R3 in continuous operation and contains no learned controller.
Where do SAC and TD3 land on the same problem -- same truth model, same 105 scenarios of the family
"observed", same commands every 5 min, same path condition, each with the smallest family-wide
moisture margin that keeps it?

Stages (in this order)
----------------------
``reference``
    R1 and R0 with the cold multi-start of the steady optimiser (``steady_cold_starts``, rule for
    new studies): family-wide margin by ``margin.bisect_margin_over_scenarios`` as in
    ``scripts/run_dynamic_headroom.py``, records at the margins. R2 and R3 are NOT re-run; their
    figures are cited from Befund 105.
``rl``
    One unit per (algorithm, seed): training (``twinlink_ml.headroom.rl.train_agent``), learning
    curve on the test family at R1's margin, margin search of the final policy in the trained
    bracket, records at its margin. Final checkpoint to
    ``artifacts/checkpoints/dynamic_headroom_rl/<name>/`` (gitignored).
``decomposition``
    R1 at the margin of every agent with a feasible margin (margin share and policy share).

Modes (``--mode``)
------------------
``dry``
    ALL units at minimal cost: scenarios of 2 h, 2 rounds, coarse searches; full-size batches
    (105 scenarios in lockstep, stable-baselines3 batch size). Gate of the chain: no errored unit,
    workers x peak memory below 80 % of the RAM.
``probe``
    Full-length units for the time and memory estimate: both algorithms, as many seeds as fill the
    workers, 2 rounds, one curve point, a coarse search, one R1 evaluation. Applies the budget rule
    of the config to the estimate (``probe.choice``); the reference stage is not run (curve margin
    = start margin).
``main``
    The study. ``--seeds`` / ``--rounds`` only as cuts chosen by the probe (recorded).

Output: ``artifacts/runs/<name>[_dryrun|_probe].json.gz`` (once at the end, never overwritten).
Every finished unit is appended to ``artifacts/runs/_<name>..._cache.jsonl`` (gitignored);
``--resume`` reuses it (same commit, config and cuts required). A unit that raises is logged and
does not discard the others; the driver then exits non-zero without an artifact unless
``--allow-errors`` is passed (the artifact lists the errors). Run from the worktree:
``tools/run_here.sh scripts/run_dynamic_headroom_rl.py --mode dry --name dynamic_headroom_rl_v1``.
"""

from __future__ import annotations

import argparse
import dataclasses
import gzip
import json
import math
import os
import sys
import time
import traceback
import warnings
from collections.abc import Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from pathlib import Path
from typing import Any

import numpy as np

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS / "verify"))

from _common import REPO_ROOT, RUNS_DIR, git, provenance, require_clean_tree  # noqa: E402

from twinlink_ml.headroom.config import study_process_config  # noqa: E402
from twinlink_ml.headroom.margin import MarginSearch, bisect_margin_over_scenarios  # noqa: E402
from twinlink_ml.headroom.scenarios import build_scenarios  # noqa: E402
from twinlink_ml.load_following.memory import peak_memory_mb  # noqa: E402
from twinlink_ml.simulation import PlaceholderConfigWarning  # noqa: E402

MODES = ("dry", "probe", "main")
SUFFIX = {"dry": "_dryrun", "probe": "_probe", "main": ""}
MAX_MARGIN = 0.12  # cap of the R0 / R1 bracket, as scripts/run_dynamic_headroom.py
DRY_HOURS = 2.0
DRY_ROUNDS = 2
DRY_LEARNING_STARTS = 1000
PROBE_ROUNDS = 2
COARSE_TOLERANCE = 0.0125
CHECKPOINT_ROOT = REPO_ROOT / "artifacts" / "checkpoints" / "dynamic_headroom_rl"
TIMING_NOTE = (
    "measured under parallel load: {workers} worker processes of this run, other studies may run "
    "on the machine at the same time"
)


def effective_config(config_path: str, mode: str) -> Any:
    """Config of the mode: ``dry`` shortens scenarios and training, ``probe`` the training."""
    from twinlink_ml.headroom.rl import load_rl_config

    config = load_rl_config(config_path)
    if mode == "dry":
        scenarios = dataclasses.replace(config.study.scenarios, duration_s=DRY_HOURS * 3600.0)
        return dataclasses.replace(
            config,
            study=dataclasses.replace(config.study, scenarios=scenarios),
            rounds=DRY_ROUNDS,
            eval_every_rounds=1,
            learning_starts=DRY_LEARNING_STARTS,
        )
    if mode == "probe":
        return dataclasses.replace(config, rounds=PROBE_ROUNDS, eval_every_rounds=PROBE_ROUNDS)
    return config


# ------------------------------------------------------------------------------ worker side

_WORKER: dict[str, Any] = {}


def _init_worker(config_path: str, mode: str) -> None:
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(name, "1")
    warnings.simplefilter("ignore", PlaceholderConfigWarning)
    from twinlink_ml.headroom.study import Solvers

    config = effective_config(config_path, mode)
    process = study_process_config(config.study)
    _WORKER["config"] = config
    _WORKER["process"] = process
    _WORKER["solvers"] = Solvers(
        config.study, process, steady_cold_starts=config.steady_cold_starts
    )
    _WORKER["scenarios"] = None
    _WORKER["test"] = None


def _stamp(result: dict[str, Any], started: float) -> dict[str, Any]:
    result["pid"] = os.getpid()
    result["peak_mb"] = peak_memory_mb()
    result["seconds_total"] = time.perf_counter() - started
    return result


def task_reference(kind: str, margin: float, ids: list[int]) -> dict[str, Any]:
    """R0 or R1 at ``margin`` on the test scenarios ``ids`` (one lockstep truth batch)."""
    from twinlink_ml.headroom.study import run_controller

    started = time.perf_counter()
    if _WORKER["scenarios"] is None:
        config = _WORKER["config"]
        _WORKER["scenarios"] = build_scenarios(config.study, _WORKER["process"], "observed")
    scenarios = [_WORKER["scenarios"][i] for i in ids]
    records = run_controller(kind, margin, scenarios, _WORKER["solvers"])  # type: ignore[arg-type]
    return _stamp({"records": [r.as_dict() for r in records]}, started)


def task_rl(
    algorithm: str,
    seed: int,
    rounds: int,
    curve_margin: float,
    search_tolerance: float,
    checkpoint_dir: str,
) -> dict[str, Any]:
    """Training, learning curve and margin search of one agent; an exception becomes a record."""
    started = time.perf_counter()
    key = f"rl|{algorithm}|{seed}"
    try:
        from twinlink_ml.headroom.rl import TestSet, train_agent

        config = _WORKER["config"]
        if _WORKER["test"] is None:
            _WORKER["test"] = TestSet.build(config.study, _WORKER["process"], _WORKER["solvers"])
        result = train_agent(
            config,
            _WORKER["process"],
            _WORKER["solvers"],
            _WORKER["test"],
            algorithm,
            seed,
            rounds=rounds,
            curve_margin=curve_margin,
            search_tolerance=search_tolerance,
            checkpoint_dir=Path(checkpoint_dir),
            log=lambda message: print(message, flush=True),
        )
    except Exception:  # a failed unit must not discard the others (CLAUDE.md, long runs)
        return _stamp({"key": key, "error": traceback.format_exc()}, started)
    result["key"] = key
    return _stamp(result, started)


# ------------------------------------------------------------------------------ driver side


def _search_dict(search: MarginSearch) -> dict[str, Any]:
    return {
        "margin": search.margin,
        "bracket": list(search.bracket),
        "converged": search.converged,
        "evaluations": [[m, ok] for m, ok in search.evaluations],
    }


def _reference_summary(record: dict[str, Any], *, arrays: bool) -> dict[str, Any]:
    keep = {
        k: v
        for k, v in record.items()
        if k not in ("energy_kwh_per_interval", "moisture_max_per_interval", "commands")
    }
    commands = np.array(record["commands"])
    keep["gas_velocity_command_range"] = [float(commands[:, 1].min()), float(commands[:, 1].max())]
    keep["inlet_command_mean"] = float(commands[:, 0].mean())
    if arrays:
        keep["energy_kwh_per_interval"] = [
            float(f"{v:.6g}") for v in record["energy_kwh_per_interval"]
        ]
        keep["moisture_max_per_interval"] = [
            float(f"{v:.6g}") for v in record["moisture_max_per_interval"]
        ]
        keep["inlet_command_per_interval"] = [float(f"{v:.5g}") for v in commands[:, 0]]
        keep["gas_velocity_command_per_interval"] = [float(f"{v:.5g}") for v in commands[:, 1]]
    return keep


class Run:
    """Pool, resumable cache of finished units, peak memory per worker."""

    def __init__(
        self,
        pool: ProcessPoolExecutor,
        workers: int,
        cache: Path,
        header: dict[str, Any],
        names: list[str],
    ) -> None:
        self.pool = pool
        self.workers = workers
        self.cache_path = cache
        self.names = names
        self.done: dict[str, dict[str, Any]] = {}
        self.peak_mb: dict[int, float] = {}
        self.errors: list[dict[str, Any]] = []
        self.units_run = 0
        self.started = time.time()
        if cache.exists():
            lines = [json.loads(x) for x in cache.read_text(encoding="utf-8").splitlines() if x]
            if lines[0].get("header") != header:
                raise SystemExit(f"{cache}: header differs from this run, cannot resume")
            self.done = {x["key"]: x["value"] for x in lines[1:]}
            print(f"resume: {len(self.done)} units from {cache.name}", flush=True)
        else:
            cache.write_text(json.dumps({"header": header}) + "\n", encoding="utf-8")

    def _store(self, key: str, value: dict[str, Any]) -> None:
        self.done[key] = value
        with self.cache_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"key": key, "value": value}) + "\n")

    def _note(self, result: dict[str, Any]) -> None:
        pid, peak = int(result["pid"]), float(result["peak_mb"])
        self.peak_mb[pid] = max(self.peak_mb.get(pid, 0.0), peak)
        self.units_run += 1

    @staticmethod
    def _ref_key(kind: str, margin: float, scenario: str) -> str:
        return f"ref|{kind}|{margin!r}|{scenario}"

    def reference(self, kind: str, margin: float, ids: Sequence[int]) -> list[dict[str, Any]]:
        """Records of R0 / R1 at ``margin`` for the scenarios ``ids`` (missing ones computed)."""
        missing = [i for i in ids if self._ref_key(kind, margin, self.names[i]) not in self.done]
        chunks = [missing[w :: self.workers] for w in range(self.workers)]
        futures = [
            self.pool.submit(task_reference, kind, margin, chunk) for chunk in chunks if chunk
        ]
        for future in futures:
            result = future.result()
            self._note(result)
            for record in result["records"]:
                self._store(self._ref_key(kind, margin, record["scenario"]), record)
        if missing:
            minutes = (time.time() - self.started) / 60
            print(
                f"[{minutes:6.1f} min] {kind} at margin {margin:.6f}: {len(missing)} scenarios",
                flush=True,
            )
        return [self.done[self._ref_key(kind, margin, self.names[i])] for i in ids]

    def agents(self, jobs: list[tuple[str, tuple[Any, ...]]]) -> None:
        """Run the RL units that are not cached; errors are collected, not raised."""
        pending: dict[Future[dict[str, Any]], str] = {}
        for key, args in jobs:
            if key not in self.done:
                pending[self.pool.submit(task_rl, *args)] = key
        while pending:
            finished, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in finished:
                key = pending.pop(future)
                result = future.result()
                self._note(result)
                minutes = (time.time() - self.started) / 60
                if "error" in result:
                    self.errors.append({"key": key, "error": result["error"]})
                    print(f"[{minutes:6.1f} min] ERROR {key}\n{result['error']}", flush=True)
                    continue
                self._store(key, result)
                print(
                    f"[{minutes:6.1f} min] done {key}: margin {result['search']['margin']:.6f} "
                    f"(converged {result['search']['converged']}), "
                    f"{result['seconds_total'] / 60:.1f} min, {len(pending)} units pending",
                    flush=True,
                )


def stage_reference(run: Run, config: Any, tolerance: float) -> dict[str, Any]:
    control = config.study.control
    n = len(run.names)
    searches: dict[str, Any] = {}
    margins: dict[str, float] = {}
    timing: dict[str, float] = {}
    for kind in ("R1", "R0"):
        start = time.time()

        def violations(m: float, ids: Sequence[int], kind: str = kind) -> np.ndarray:
            return np.array([r["max_violation"] for r in run.reference(kind, m, ids)])

        search, final = bisect_margin_over_scenarios(
            violations,
            n,
            tolerance_violation=control.violation_tolerance_kg_per_kg,
            upper=control.margin_upper_kg_per_kg,
            tolerance=tolerance,
            max_upper=MAX_MARGIN,
        )
        searches[kind] = _search_dict(search)
        margins[kind] = search.margin
        timing[f"search_{kind}_s"] = time.time() - start
        print(
            f"[reference] {kind}: margin {search.margin:.6f} (bracket {search.bracket}), max "
            f"final violation {final.max():.2e}, {timing[f'search_{kind}_s'] / 60:.1f} min",
            flush=True,
        )
    ids = list(range(n))
    return {
        "steady_cold_starts": config.steady_cold_starts,
        "margins": margins,
        "searches": searches,
        "records": {
            kind: [
                _reference_summary(r, arrays=kind == "R1")
                for r in run.reference(kind, margins[kind], ids)
            ]
            for kind in ("R0", "R1")
        },
        "timing_s": timing,
    }


def stage_decomposition(run: Run, keys: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    ids = list(range(len(run.names)))
    for key in keys:
        result = run.done.get(key)
        if result is None or not result["search"]["converged"]:
            continue
        margin = float(result["search"]["margin"])
        records = run.reference("R1", margin, ids)
        out[key] = {
            "margin": margin,
            "R1_at_agent_margin": [_reference_summary(r, arrays=False) for r in records],
        }
    return out


def probe_estimate(
    results: list[dict[str, Any]], config_path: str, workers: int, r1_eval_seconds: float
) -> dict[str, Any]:
    """Extrapolation of the main run from the probe units and the choice by the budget rule."""
    from twinlink_ml.headroom.rl import load_rl_config

    full = load_rl_config(config_path)
    control = full.study.control
    upper = full.margin_range_kg_per_kg[1]
    n_search = 2 + math.ceil(math.log2(upper / control.margin_tolerance_kg_per_kg))
    per_algorithm: dict[str, dict[str, float]] = {}
    for algorithm in sorted({r["algorithm"] for r in results}):
        mine = [r for r in results if r["algorithm"] == algorithm]
        # the last round of the probe learns from its first step on (learning_starts is over)
        s_round = float(np.median([r["round_seconds"][-1] for r in mine]))
        per_eval = [
            *(s for r in mine for s in r["eval_seconds"]),
            *(r["search_seconds"] / max(1, len(r["evaluations"])) for r in mine),
        ]
        per_algorithm[algorithm] = {
            "seconds_per_round": s_round,
            "seconds_per_evaluation": float(np.median(per_eval)),
        }

    def hours(seeds: Sequence[int], rounds: int) -> dict[str, float]:
        job_h = max(
            (
                rounds * p["seconds_per_round"]
                + (math.ceil(rounds / full.eval_every_rounds) + n_search)
                * p["seconds_per_evaluation"]
            )
            / 3600.0
            for p in per_algorithm.values()
        )
        jobs = len(full.algorithms) * len(seeds)
        rl_h = math.ceil(jobs / workers) * job_h
        # reference: two searches (R0 costs less than R1); decomposition: one R1 run per agent
        other_h = (2 * n_search + jobs) * r1_eval_seconds / 3600.0
        return {
            "job_h": job_h,
            "jobs": jobs,
            "rl_h": rl_h,
            "other_h": other_h,
            "wall_h": rl_h + other_h,
        }

    options = {
        "full": {"seeds": list(full.seeds), "rounds": full.rounds},
        "cut_seeds": {"seeds": list(full.budget_cut_seeds), "rounds": full.rounds},
        "cut_seeds_and_rounds": {
            "seeds": list(full.budget_cut_seeds),
            "rounds": full.budget_cut_rounds,
        },
    }
    for option in options.values():
        option["estimate"] = hours(option["seeds"], option["rounds"])
    choice = "cut_seeds_and_rounds"
    for name in ("full", "cut_seeds", "cut_seeds_and_rounds"):
        if options[name]["estimate"]["wall_h"] <= full.budget_wall_clock_h:
            choice = name
            break
    return {
        "note": TIMING_NOTE.format(workers=workers),
        "per_algorithm": per_algorithm,
        "evaluations_per_margin_search": n_search,
        "r1_evaluation_seconds": r1_eval_seconds,
        "workers": workers,
        "budget_wall_clock_h": full.budget_wall_clock_h,
        "rule": "above the budget: seeds cut first, then rounds (config, budget)",
        "options": options,
        "choice": choice,
        "seeds": options[choice]["seeds"],
        "rounds": options[choice]["rounds"],
        "within_budget": options[choice]["estimate"]["wall_h"] <= full.budget_wall_clock_h,
    }


def main() -> int:
    from twinlink_ml.headroom.rl import DEFAULT_RL_CONFIG_PATH, load_rl_config

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--name", required=True)
    parser.add_argument("--mode", required=True, choices=MODES)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--allow-errors", action="store_true")
    parser.add_argument("--seeds", default=None, help="cut chosen by the probe (e.g. 0,1,2)")
    parser.add_argument("--rounds", type=int, default=None, help="cut chosen by the probe")
    parser.add_argument(
        "--budget-probe", default=None, help="probe artifact, copied into the record"
    )
    parser.add_argument("--config", default=str(DEFAULT_RL_CONFIG_PATH))
    args = parser.parse_args()
    physical = max(1, (os.cpu_count() or 2) // 2)
    if not 1 <= args.workers <= physical:
        raise SystemExit(f"--workers must be 1..{physical} (physical cores)")
    warnings.simplefilter("ignore", PlaceholderConfigWarning)
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(name, "1")

    mode = args.mode
    full = load_rl_config(args.config)
    config = effective_config(args.config, mode)
    process = study_process_config(config.study)
    seeds = list(full.seeds) if args.seeds is None else [int(s) for s in args.seeds.split(",")]
    if set(seeds) - set(full.seeds):
        raise SystemExit("--seeds must be a subset of the configured seeds")
    rounds = config.rounds
    if args.rounds is not None:
        if mode != "main":
            raise SystemExit("--rounds is a cut of the main run")
        rounds = args.rounds
    if mode == "probe":
        seeds = seeds[: max(1, math.ceil(args.workers / len(full.algorithms)))]
    control = config.study.control
    tolerance = control.margin_tolerance_kg_per_kg if mode == "main" else COARSE_TOLERANCE

    suffix = SUFFIX[mode]
    output = RUNS_DIR / f"{args.name}{suffix}.json.gz"
    cache = RUNS_DIR / f"_{args.name}{suffix}_cache.jsonl"
    if output.exists():
        raise SystemExit(f"{output} exists -- artifacts are never overwritten; use a new name")
    if cache.exists() and not args.resume:
        raise SystemExit(f"{cache} exists -- pass --resume to continue it, or use a new name")
    require_clean_tree([output, cache])
    prov = provenance("not used", ignore_paths=[output, cache])
    header = {
        "commit": git("rev-parse", "HEAD"),
        "fingerprint": full.fingerprint,
        "process_fingerprint": process.fingerprint,
        "mode": mode,
        "seeds": seeds,
        "rounds": rounds,
    }
    checkpoint_dir = CHECKPOINT_ROOT / f"{args.name}{suffix}"
    names = [s.name for s in build_scenarios(config.study, process, "observed")]
    keys = [f"rl|{a}|{s}" for a in full.algorithms for s in seeds]
    started = time.time()
    stage_runtime: dict[str, float] = {}
    payload: dict[str, Any] = {
        "provenance": prov,
        "study": "RL arm of the dynamic headroom problem (docs/57_dynamic_headroom_rl.md)",
        "mode": mode,
        "config": full.raw,
        "study_config": full.study.raw,
        "fingerprint": full.fingerprint,
        "study_fingerprint": full.study.fingerprint,
        "process_config_fingerprint": process.fingerprint,
        "test_set": {
            "family": "observed",
            "scenario_seed": config.study.scenarios.seed,
            "n_scenarios": len(names),
            "duration_s": config.study.scenarios.duration_s,
            "scenarios": names,
        },
        "algorithms": list(full.algorithms),
        "seeds": seeds,
        "rounds": rounds,
        "margin_tolerance": tolerance,
        "cuts": {
            "seeds_cut": args.seeds is not None,
            "rounds_cut": args.rounds is not None,
            "rule": "above the budget: seeds cut first, then rounds (config, budget)",
        },
        "workers": args.workers,
        "timing_note": TIMING_NOTE.format(workers=args.workers),
        "checkpoint_dir": str(checkpoint_dir.relative_to(REPO_ROOT)),
    }
    if args.budget_probe:
        with gzip.open(args.budget_probe, "rt", encoding="utf-8") as handle:
            payload["budget_probe"] = json.load(handle)["probe"]
    with ProcessPoolExecutor(
        max_workers=args.workers, initializer=_init_worker, initargs=(args.config, mode)
    ) as pool:
        run = Run(pool, args.workers, cache, header, names)
        ids = list(range(len(names)))
        t0 = time.time()
        if mode == "probe":
            curve_margin = config.study.line.start_margin_kg_per_kg
            run.reference("R1", curve_margin, ids)
            r1_eval_seconds = time.time() - t0
        else:
            payload["reference"] = stage_reference(run, config, tolerance)
            curve_margin = float(payload["reference"]["margins"]["R1"])
        stage_runtime["reference"] = time.time() - t0
        t0 = time.time()
        run.agents(
            [
                (
                    f"rl|{a}|{s}",
                    (a, s, rounds, curve_margin, tolerance, str(checkpoint_dir)),
                )
                for a in full.algorithms
                for s in seeds
            ]
        )
        stage_runtime["rl"] = time.time() - t0
        payload["rl"] = {key: run.done[key] for key in keys if key in run.done}
        t0 = time.time()
        if mode != "probe":
            payload["decomposition"] = stage_decomposition(run, keys)
        stage_runtime["decomposition"] = time.time() - t0
        if mode == "probe":
            payload["probe"] = probe_estimate(
                list(payload["rl"].values()), args.config, args.workers, r1_eval_seconds
            )
            print(json.dumps(payload["probe"], indent=1), flush=True)
    payload["errors"] = run.errors
    payload["units_run"] = run.units_run
    payload["peak_memory_mb_per_worker"] = sorted(run.peak_mb.values())
    payload["stage_runtime_s"] = stage_runtime
    payload["runtime_s"] = time.time() - started
    if run.errors and not args.allow_errors:
        print(
            f"{len(run.errors)} units failed: {[e['key'] for e in run.errors]}; finished units "
            "are in the cache (--resume retries the failed ones, --allow-errors writes the "
            "artifact with the errors listed)",
            flush=True,
        )
        return 1
    with gzip.open(output, "wt", encoding="utf-8") as handle:
        json.dump(payload, handle)
    print(
        f"wrote {output} ({output.stat().st_size / 1e6:.2f} MB), {run.units_run} units, peak "
        f"memory per worker {payload['peak_memory_mb_per_worker']} MB, "
        f"{payload['runtime_s'] / 60:.1f} min",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
