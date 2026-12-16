"""Transfer study on the stock spray granulator of Dyssol: the training stages (no Dyssol run).

Design and pre-registered reading: ``docs/59_dyssol_sprgran_transfer.md``. The runs come from the
folder of ``run_dyssol_sprgran_transfer.py --stage data``; the arms are those of
:mod:`twinlink_ml.dyssol_dynamic.transfer_arms`.

Stages
------
``--stage pretrain --data-name <folder>``
    Arm B: composite GRU and LSTM trained on the simulation pools, per task (the sizes and the
    inline targets, each at the three sampling intervals: the networks see the held sample in
    the history) and seed, once on the data as they are and once on the data of arm R (targets
    times ``1 + 1e-12 u``). 120 units; every unit writes its networks (``.pt``) and a record.
``--stage tuning --data-name <folder> --pretrain-name <folder> --artifact <name>``
    On the pilot plant PP: arms C and D at n = 4 for every entry of the grid of the YAML, scored
    on the PP check runs, each fitted a second time on the data of arm R (the reproduction
    noise of its score). Units are the cells of PP (interval x sampling error) per seed of
    ``tuning.seeds`` (18 units). The artifact holds every score and the settings selected per
    task and network (rule in :func:`select`); they are entered in the YAML by an own commit
    before ``training``.
``--stage training --data-name <folder> --pretrain-name <folder> --artifact <name>``
    Arms A, A2, B, C, D and the repetition R in the twelve cells of the two plants, five seeds:
    60 units, one record each, collected into ``artifacts/runs/<artifact>.json.gz``.
``--stage tuning-f --data-name <folder> --design-name <folder> --artifact <name>``
    Only after the gate stayed open. On the pilot plant PP: arm E calibrated at n = 4 on the
    response surfaces of the star design on the plans of PP (``--stage design --design-of pp``
    of the Dyssol driver), then arm F for every number of epochs of ``tuning_f.grid``, scored on
    the PP check runs, each fitted a second time on the residual times ``1 + 1e-12 u``. Units
    and selection rule as in ``tuning``; the selected epochs are entered in the YAML
    (``tuning_f.selected``) by an own commit before ``training-ef``.
``--stage training-ef --data-name <folder> --design-name <folder> --artifact <name>``
    Arms E (with E0) and F in the twelve cells of the two plants, five seeds: 60 units,
    collected into ``artifacts/runs/<artifact>.json.gz``. The response surfaces come from the
    folder of ``--stage design`` of the Dyssol driver (plans of the main plants).
``--stage training-efg --data-name <folder> --design-name <folder> --artifact <name>``
    Addendum Phase C (section 30 of the design document): arms E_g and F_g in the same 60 units.
    E_g is arm E calibrated on the size samples alone; F_g is arm F on the residual of E_g with
    the epochs of F (``tuning_f.selected``). The same runs, surfaces, seeds and n; E0 is not
    computed again.

``--dry-run`` runs every unit of a stage with one epoch (own ``--name``; the dry run of
``tuning`` and ``training`` needs the folder of a dry ``pretrain``). ``--probe`` runs the one
unit expected to be the largest at full size with one worker and reports wall time and peak
memory. Units are written at once, ``--resume`` skips finished ones and repeats failed ones; a
failing unit is recorded and does not stop the others. One thread per worker.

Output of the units: ``$TWINLINK_RUNS_DIR/<name>/`` (default ``C:/twinlink_runs/<branch>/<name>/``).
Clean tree required; start with ``tools/run_here.sh scripts/run_dyssol_sprgran_transfer_training.py``.
"""

from __future__ import annotations

import argparse
import gzip
import itertools
import json
import os
import sys
import time
import traceback
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import yaml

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

from twinlink_ml.dyssol_dynamic import transfer_arms as arms  # noqa: E402
from twinlink_ml.dyssol_dynamic import transfer_arms_ef as ef  # noqa: E402
from twinlink_ml.dyssol_dynamic.spray_transfer import (  # noqa: E402
    POOLS,
    StudySettings,
    pool_runs,
)
from twinlink_ml.dyssol_dynamic.transfer_data import (  # noqa: E402
    ACTION_NAMES,
    PRESET_EXCEPTIONS,
    CellData,
    RunData,
    cell_data,
    run_data,
)
from twinlink_ml.dyssol_dynamic.transfer_models import TransferComposite  # noqa: E402
from twinlink_ml.dyssol_dynamic.transfer_plant import (  # noqa: E402
    INLINE_TARGETS,
    SAMPLE_INTERVALS_S,
    SAMPLING_ERRORS,
    SIZE_TARGETS,
    STUDY_SEEDS,
    exact_view,
)
from twinlink_ml.dyssol_dynamic.transfer_surface import (  # noqa: E402
    PlanSurface,
    plan_surface,
    star_plan_runs,
)
from twinlink_ml.dyssol_steady.flowsheet import peak_working_set  # noqa: E402

CONFIG = ROOT / "conf" / "dyssol_dynamic" / "dyssol_sprgran_transfer.yaml"
PLANT_POOLS = {
    "P-small": ("p_small_calibration", "p_small_test"),
    "P-large": ("p_large_calibration", "p_large_test"),
    "PP": ("pp_tuning", "pp_check"),
}
"""Plant -> its calibration pool and its test pool."""
MAIN_PLANTS = ("P-small", "P-large")
GRID_KEYS = ("time_s", *ACTION_NAMES, *SIZE_TARGETS, *INLINE_TARGETS)
VARIANTS = ("plain", "R")
READ_TARGET = "bed_d50_m"
PRODUCT_FLOW = "product_solids_kg_per_s"
STAR_KEYS = ("time_s", *SIZE_TARGETS, *INLINE_TARGETS)
DESIGN_OF = {"P-small": "main", "P-large": "main", "PP": "pp"}
"""Plant -> the star design its plans belong to (``--design-of`` of the Dyssol driver)."""
_WORKER: dict[str, Any] = {}


# ------------------------------------------------------------------------------------- utilities


def runs_dir() -> Path:
    branch = git("rev-parse", "--abbrev-ref", "HEAD") or "detached"
    return Path(os.environ.get("TWINLINK_RUNS_DIR", f"C:/twinlink_runs/{branch}"))


def read_json(path: Path) -> dict[str, Any]:
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            return json.load(handle)
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write a new file atomically; existing files are never overwritten."""
    if path.exists():
        raise SystemExit(f"{path} exists -- outputs are never overwritten; use another name")
    text = json.dumps(payload, indent=1, default=_json_default)
    temporary = path.with_suffix(path.suffix + ".tmp")
    if path.suffix == ".gz":
        with gzip.open(temporary, "wt", encoding="utf-8") as handle:
            handle.write(text)
    else:
        temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)
    print(f"wrote {path}", flush=True)


def load_config() -> dict[str, Any]:
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


def cell_key(plant: str, interval_s: float, error: float) -> str:
    """Name of a cell, as in the artifact of the pre-check."""
    return f"{plant}/{round(interval_s / 60)}min/{round(100 * error)}%"


def file_key(text: str) -> str:
    return text.replace("/", "_").replace("%", "pct")


def size_task(interval_s: float) -> str:
    return f"sizes{round(interval_s)}"


def inline_task(interval_s: float) -> str:
    return f"inline{round(interval_s)}"


# ------------------------------------------------------------------------------------------ data


def load_members(data_name: str) -> tuple[Path, dict[str, Any]]:
    out = runs_dir() / data_name
    summary = read_json(out / "data_members.json")
    if summary.get("dry_seconds") is not None:
        raise SystemExit(f"{out} is the folder of a dry run of the data stage")
    return out, summary


def grid_of(out: Path, run_name: str) -> dict[str, np.ndarray]:
    """The signals a model needs from the 1 s grid of a run (kept per process)."""
    cache = _WORKER.setdefault("grids", {})
    if run_name not in cache:
        with np.load(out / run_name / "grid_1s.npz") as file:
            cache[run_name] = {key: file[key] for key in GRID_KEYS}
    return cache[run_name]


def pool_data(out: Path, summary: dict[str, Any], pool_name: str, seed: int) -> list[RunData]:
    """The runs of a pool as a seed of the study sees them (simulation pools: exact)."""
    pool = next(p for p in POOLS if p.name == pool_name)
    settings = StudySettings(**summary["settings"])
    runs = pool_runs(pool, settings, summary["members"][pool_name])
    return [
        run_data(
            run.name,
            grid_of(out, run.name),
            run.plan(),
            seed=None if pool.plant == "S" else seed,
            run_seed=run.seed,
        )
        for run in runs
    ]


def build_cell(
    out: Path, summary: dict[str, Any], plant: str, interval_s: float, error: float, seed: int
) -> CellData:
    calibration, test = PLANT_POOLS[plant]
    simulation = _WORKER.setdefault("simulation", {})
    for name in ("s_training", "s_validation"):
        if name not in simulation:
            simulation[name] = pool_data(out, summary, name, seed)
    pools = {
        "s_training": simulation["s_training"],
        "s_validation": simulation["s_validation"],
        "calibration": pool_data(out, summary, calibration, seed),
        "test": pool_data(out, summary, test, seed),
    }
    return cell_data(pools, interval_s, error, seed=seed)


# --------------------------------------------------------------------------------- arms E and F


REPLACEMENTS_FILE = "design_replacements.json"


def design_replacements(design: Path) -> dict[str, dict[str, Any]]:
    """Run of the star design that failed twice -> its replacement (empty without the file)."""
    path = design / REPLACEMENTS_FILE
    return dict(read_json(path)["replaced"]) if path.exists() else {}


def load_design(design_name: str, data_name: str, plants: str) -> Path:
    """Folder of a full ``design`` stage on the plans of ``plants``.

    Every run finished or, having failed twice, has a replacement (``design-replace``).
    """
    folder = runs_dir() / design_name
    summary = read_json(folder / "design_members.json")
    if summary.get("dry_seconds") is not None:
        raise SystemExit(f"{folder} is the folder of a dry run of the design stage")
    replaced = design_replacements(folder)
    left = [name for name in summary["failed"] if name not in replaced]
    if left:
        raise SystemExit(f"{folder} has runs that failed and have no replacement: {left}")
    if summary.get("plants", "main") != plants:
        raise SystemExit(f"{folder} is not the star design on the plans of {plants!r}")
    if summary["data_folder"] != data_name:
        raise SystemExit(f"{folder} belongs to the data folder {summary['data_folder']!r}")
    return folder


def plan_surfaces(design: Path, summary: dict[str, Any], plant: str) -> dict[str, PlanSurface]:
    """Plant run of a cell -> the response surfaces of its plan (kept per process).

    The two main plants share their plans seed by seed and so their surfaces. A run that
    failed twice is taken from its replacement (``design_replacements.json``).
    """
    cache = _WORKER.setdefault("surfaces", {})
    replaced = design_replacements(design)
    out = {}
    for pool, role in zip(PLANT_POOLS[plant], ("calibration", "test"), strict=True):
        for seed in summary["members"][pool]:
            key = (str(design), role, int(seed))
            if key not in cache:
                names, at = star_plan_runs(f"star_{role}_{seed}", replaced)
                views = {}
                for point, run in names.items():
                    with np.load(design / run / "grid_1s.npz") as file:
                        views[point] = exact_view({name: file[name] for name in STAR_KEYS})
                cache[key] = plan_surface(views, at)
            out[f"{pool}_{seed}"] = cache[key]
    return out


def product_scale(config: dict[str, Any], plant: str, interval_s: float, error: float) -> float:
    """Scale of the product flow in the calibration of arm E (weighed without an error).

    The threshold of this target in the cell; on the pilot plant, which has no thresholds, the
    median of the thresholds of the twelve cells.
    """
    thresholds = config["precheck"]["thresholds"]
    if plant in MAIN_PLANTS:
        return float(thresholds[cell_key(plant, interval_s, error)][PRODUCT_FLOW]["threshold"])
    return float(np.median([entry[PRODUCT_FLOW]["threshold"] for entry in thresholds.values()]))


def selected_epochs_f(config: dict[str, Any], dry: bool) -> dict[tuple[str, str], int]:
    selected = config["tuning_f"]["selected"]
    if selected is None:
        if not dry:
            raise SystemExit(
                "tuning_f.selected is not set -- run and commit --stage tuning-f first"
            )
        return {(task, core): 1 for task in arms.TASKS for core in arms.NETWORKS}
    out = {}
    for key, entry in selected.items():
        task, core = key.split("/")
        out[(task, core)] = 1 if dry else int(entry["epochs_f"])
    return out


def _tuning_f(
    key: str, folder: Path, design_folder: str, interval_s: float, error: float, seed: int
) -> dict[str, Any]:
    del key, folder
    out, summary = _WORKER["data"]
    config = _WORKER["config"]
    dry = _WORKER["dry"]
    data = build_cell(out, summary, "PP", interval_s, error, seed)
    surfaces = plan_surfaces(Path(design_folder), summary, "PP")
    scale = product_scale(config, "PP", interval_s, error)
    n = int(config["tuning_f"]["n"])
    fit, errors_e = ef.arm_e(data, surfaces, n, scale)
    runs = (*data.plant_runs(n), *data.roles["test"])
    e_sizes, e_inline = ef.surface_values(surfaces, runs, fit.unit)
    residual = ef.residual_cell(data, e_sizes, e_inline)
    noisy = arms.perturbed(residual)
    results: dict[str, Any] = {}
    repeated: dict[str, Any] = {}
    for epochs in config["tuning_f"]["grid"]["epochs_f"]:
        for task in arms.TASKS:
            for core in arms.NETWORKS:
                name = f"{task}/F_{core}/e{epochs}"
                # the fit, and the same fit on the perturbed residual (reproduction noise)
                for cell, target in ((residual, results), (noisy, repeated)):
                    target[name] = ef.arm_f(
                        data,
                        cell,
                        e_sizes,
                        e_inline,
                        task,
                        core,
                        n,
                        1 if dry else int(epochs),
                        _WORKER["settings"],
                    )
    return {
        "cell": cell_key("PP", interval_s, error),
        "interval_s": interval_s,
        "error": error,
        "seed": seed,
        "n": n,
        "plant_runs": list(data.plant_runs(n)),
        "check_runs": list(data.roles["test"]),
        "yardsticks": arms.yardsticks(data),
        "product_scale": scale,
        "calibration": fit.record(),
        "arm_e": errors_e,
        "results": results,
        "repeated": repeated,
    }


def select_f(records: dict[str, dict[str, Any]], grid: dict[str, list[Any]]) -> dict[str, Any]:
    """Scores of arm F per number of epochs and the number selected per task and network.

    The rule of :func:`select`: the cheapest candidate (fewest epochs) whose score lies within
    the larger of the two reproduction noises of the lowest score.
    """
    labels = [f"e{epochs}" for epochs in sorted(int(e) for e in grid["epochs_f"])]
    table: dict[str, dict[str, float]] = {}
    noise: dict[str, dict[str, float]] = {}
    choice: dict[str, dict[str, Any]] = {}
    selected: dict[str, dict[str, Any]] = {}
    for task in arms.TASKS:
        for core in arms.NETWORKS:
            scores, noises = {}, {}
            for label in labels:
                name = f"{task}/F_{core}/{label}"
                scores[label] = aggregate_score(records, name, "results", task)
                noises[label] = abs(
                    aggregate_score(records, name, "repeated", task) - scores[label]
                )
            lowest = min(scores, key=lambda label: scores[label])
            within = [
                label
                for label in labels
                if scores[label] - scores[lowest] <= max(noises[label], noises[lowest])
            ]
            table[f"{task}/F_{core}"] = scores
            noise[f"{task}/F_{core}"] = noises
            choice[f"{task}/F_{core}"] = {
                "lowest": lowest,
                "within_noise_of_lowest": within,
                "selected": within[0],
            }
            selected[f"{task}/{core}"] = {"epochs_f": int(within[0][1:])}
    return {"scores": table, "score_noise": noise, "choice": choice, "selected": selected}


def _training_ef(
    key: str,
    folder: Path,
    design_folder: str,
    plant: str,
    interval_s: float,
    error: float,
    seed: int,
    variant: ef.Variant = ef.DESIGN,
) -> dict[str, Any]:
    del key, folder
    out, summary = _WORKER["data"]
    config = _WORKER["config"]
    data = build_cell(out, summary, plant, interval_s, error, seed)
    record = ef.evaluate_cell_ef(
        data,
        plan_surfaces(Path(design_folder), summary, plant),
        selected_epochs_f(config, _WORKER["dry"]),
        _WORKER["settings"],
        product_scale(config, plant, interval_s, error),
        sizes=_WORKER["sizes"],
        variant=variant,
    )
    return {"cell": cell_key(plant, interval_s, error), "plant": plant, **record}


def _training_efg(
    key: str,
    folder: Path,
    design_folder: str,
    plant: str,
    interval_s: float,
    error: float,
    seed: int,
) -> dict[str, Any]:
    """Arms E_g and F_g of a unit (addendum Phase C): the calibration on the sizes alone."""
    return _training_ef(
        key, folder, design_folder, plant, interval_s, error, seed, variant=ef.SIZES_ONLY
    )


# ------------------------------------------------------------------------------------------ units


def _init_worker(data_name: str, dry: bool) -> None:
    import torch

    torch.set_num_threads(1)
    config = load_config()
    _WORKER.clear()
    _WORKER["data"] = load_members(data_name)
    training = config["training"]
    _WORKER["settings"] = arms.TrainingSettings(
        max_epochs=1 if dry else training["max_epochs"], patience=training["patience"]
    )
    _WORKER["dry"] = dry
    _WORKER["config"] = config
    _WORKER["sizes"] = arms.N_GRID


def _write_unit(folder: Path, key: str, record: dict[str, Any]) -> None:
    target = folder / f"{key}.json"
    temporary = target.with_suffix(".tmp")
    temporary.write_text(json.dumps(record, default=_json_default), encoding="utf-8")
    temporary.replace(target)


def _run_unit(
    work: Callable[..., dict[str, Any]], key: str, folder: str, *args: Any
) -> tuple[str, bool, float, int | None]:
    start = time.perf_counter()
    try:
        record = work(key, Path(folder), *args)
        record["peak_bytes_worker"] = peak_working_set()
        record["pid"] = os.getpid()
    except Exception:  # one failing unit must not discard the others
        record = {"failure": traceback.format_exc()}
    record = {"key": key, **record, "wall_s": time.perf_counter() - start}
    _write_unit(Path(folder), key, record)
    return key, "failure" not in record, record["wall_s"], peak_working_set()


def run_units(
    work: Callable[..., dict[str, Any]],
    units: dict[str, tuple[Any, ...]],
    folder: Path,
    data_name: str,
    *,
    workers: int,
    resume: bool,
    dry: bool,
) -> dict[str, dict[str, Any]]:
    """Run the units that have no record yet; return every record of the stage."""
    folder.mkdir(parents=True, exist_ok=True)
    done = {p.stem for p in folder.glob("*.json")}
    if done and not resume:
        raise SystemExit(f"{folder} holds units -- use --resume or another --name")
    for key in sorted(done):  # a unit recorded as failed is run again on --resume
        if "failure" in read_json(folder / f"{key}.json"):
            (folder / f"{key}.json").unlink()
            done.discard(key)
    todo = [key for key in units if key not in done]
    print(f"{len(units)} units, {len(done)} done, {len(todo)} to do, {workers} workers", flush=True)
    start = time.perf_counter()
    with ProcessPoolExecutor(
        max_workers=workers, initializer=_init_worker, initargs=(data_name, dry)
    ) as pool:
        futures = [pool.submit(_run_unit, work, key, str(folder), *units[key]) for key in todo]
        for count, future in enumerate(as_completed(futures), start=1):
            key, ok, elapsed, peak = future.result()
            print(
                f"[{count}/{len(todo)}] {key}: {'ok' if ok else 'FAILED'}, {elapsed:.1f} s, "
                f"peak {(peak or 0) / 2**20:.0f} MB, elapsed {time.perf_counter() - start:.0f} s",
                flush=True,
            )
    return {key: read_json(folder / f"{key}.json") for key in units}


def stage_summary(records: dict[str, dict[str, Any]]) -> dict[str, Any]:
    peaks: dict[int, int] = {}
    for record in records.values():
        if record.get("pid") is not None and record.get("peak_bytes_worker"):
            peaks[record["pid"]] = max(peaks.get(record["pid"], 0), record["peak_bytes_worker"])
    return {
        "failed": sorted(key for key, record in records.items() if "failure" in record),
        "unit_wall_s_sum": sum(record["wall_s"] for record in records.values()),
        "unit_wall_s_max": max(record["wall_s"] for record in records.values()),
        "peak_bytes_worker_max": max(peaks.values()) if peaks else None,
    }


# --------------------------------------------------------------------------------------- pretrain


def pretrain_key(variant: str, task: str, core: str, seed: int) -> str:
    return f"{variant}_{task}_{core}_s{seed}"


def pretrain_units(seeds: Sequence[int] = STUDY_SEEDS) -> dict[str, tuple[Any, ...]]:
    tasks = [(size_task(i), arms.SIZES, i) for i in SAMPLE_INTERVALS_S] + [
        (inline_task(i), arms.INLINE, i) for i in SAMPLE_INTERVALS_S
    ]
    return {
        pretrain_key(variant, name, core, seed): (variant, task, interval, core, seed)
        for variant in VARIANTS
        for name, task, interval in tasks
        for core in arms.NETWORKS
        for seed in seeds
    }


def _pretrain(
    key: str, folder: Path, variant: str, task: str, interval_s: float, core: str, seed: int
) -> dict[str, Any]:
    out, summary = _WORKER["data"]
    # the pretraining uses the simulation pools only (exact view, so no sampling error); the
    # plant pools of the cell are not read
    data = build_cell(out, summary, "P-large", interval_s, SAMPLING_ERRORS[0], seed)
    if variant == "R":
        data = arms.perturbed(data)
    start = time.perf_counter()
    model = arms.pretrain(data, core, task, _WORKER["settings"])
    elapsed = time.perf_counter() - start
    model.save(folder / f"{key}.pt")
    diagnostics = model.training_diagnostics()
    return {
        "variant": variant,
        "task": task,
        "interval_s": interval_s,
        "core": core,
        "seed": seed,
        "elapsed_s": elapsed,
        "loss_steps": model.loss_steps,
        "epochs": {target: len(h) for target, h in model.training_history.items()},
        "best_epoch": {
            target: diagnostics.get(f"best_epoch/{target}") for target in model.training_history
        },
        "n_parameters": model.n_parameters,
    }


def load_pretrained(
    folder: Path, variant: str, interval_s: float, seed: int
) -> dict[tuple[str, str], TransferComposite]:
    """The pretrained networks of a cell: ``(task, core)`` -> composite."""
    out = {}
    for core in arms.NETWORKS:
        for task, name in (
            (arms.SIZES, size_task(interval_s)),
            (arms.INLINE, inline_task(interval_s)),
        ):
            out[(task, core)] = TransferComposite.load(
                folder / f"{pretrain_key(variant, name, core, seed)}.pt"
            )
    return out


# ----------------------------------------------------------------------------------------- tuning


def candidates(grid: dict[str, list[Any]]) -> dict[str, dict[str, arms.TuningSettings]]:
    """The entries of the grid: for arm C the epochs, for arm D epochs x learning rate x layers."""
    c = {
        f"e{epochs}": arms.TuningSettings(epochs_c=epochs, epochs_d=1, learning_rate_d=1.0)
        for epochs in grid["epochs_c"]
    }
    d = {
        f"e{epochs}_lr{rate:g}_{adapt}": arms.TuningSettings(
            epochs_c=1, epochs_d=epochs, learning_rate_d=rate, adapt_d=adapt
        )
        for epochs, rate, adapt in itertools.product(
            grid["epochs_d"], grid["learning_rate_d"], grid["adapt_d"]
        )
    }
    return {"C": c, "D": d}


ADAPT_COST = {"head": 0, "all": 1}
"""Arm D: adapting the output heads alone is cheaper than adapting every parameter."""


def by_cost(arm: str, entries: dict[str, arms.TuningSettings]) -> list[str]:
    """The candidates of an arm, the cheapest first.

    Cheaper: fewer epochs; for arm D at equal epochs the head only before all layers. The
    learning rate costs nothing: there the order of the grid stays.
    """
    if arm == "C":
        return sorted(entries, key=lambda label: entries[label].epochs_c)
    return sorted(
        entries, key=lambda label: (entries[label].epochs_d, ADAPT_COST[entries[label].adapt_d])
    )


def tuning_units(seeds: Sequence[int]) -> dict[str, tuple[Any, ...]]:
    return {
        file_key(f"{cell_key('PP', interval, error)}_s{seed}"): (interval, error, seed)
        for interval in SAMPLE_INTERVALS_S
        for error in SAMPLING_ERRORS
        for seed in seeds
    }


def _tuning(
    key: str, folder: Path, pretrain_folder: str, interval_s: float, error: float, seed: int
) -> dict[str, Any]:
    del key, folder
    out, summary = _WORKER["data"]
    config = _WORKER["config"]["tuning"]
    dry = _WORKER["dry"]
    data = build_cell(out, summary, "PP", interval_s, error, seed)
    noisy = arms.perturbed(data)
    pretrained = load_pretrained(Path(pretrain_folder), "plain", interval_s, seed)
    pretrained_r = load_pretrained(Path(pretrain_folder), "R", interval_s, seed)
    n = int(config["n"])
    results: dict[str, Any] = {}
    repeated: dict[str, Any] = {}
    for arm, entries in candidates(config["grid"]).items():
        for label, entry in entries.items():
            if dry:
                entry = arms.TuningSettings(1, 1, entry.learning_rate_d, entry.adapt_d)
            for task in arms.TASKS:
                for core in arms.NETWORKS:
                    name = f"{task}/{arm}_{core}/{label}"
                    # the fit, and the same fit on the data of arm R (reproduction noise)
                    for cell, networks, target in (
                        (data, pretrained, results),
                        (noisy, pretrained_r, repeated),
                    ):
                        target[name] = (
                            arms.arm_c(cell, task, core, n, entry.epochs_c, _WORKER["settings"])
                            if arm == "C"
                            else arms.arm_d(cell, task, networks[(task, core)], n, entry)
                        )
    return {
        "cell": cell_key("PP", interval_s, error),
        "interval_s": interval_s,
        "error": error,
        "seed": seed,
        "n": n,
        "plant_runs": list(data.plant_runs(n)),
        "check_runs": list(data.roles["test"]),
        "yardsticks": arms.yardsticks(data),
        "results": results,
        "repeated": repeated,
    }


def score(record: dict[str, Any], result: dict[str, Any], task: str) -> float:
    """Error of a candidate in one unit, relative to persistence on the same check runs.

    Sizes: the median of the bed predicted 2 h ahead against the true size. Inline targets: the
    mean of the three ratios (rollout against the true value). Medians over the check runs.
    """
    sticks = record["yardsticks"]
    if task == arms.SIZES:
        return result[READ_TARGET]["2h_true"]["median"] / float(
            np.median(sticks[READ_TARGET]["persistence"])
        )
    return float(
        np.mean(
            [
                result[name]["true"]["median"] / float(np.median(sticks[name]["persistence"]))
                for name in INLINE_TARGETS
            ]
        )
    )


def aggregate_score(records: dict[str, dict[str, Any]], name: str, which: str, task: str) -> float:
    """Score of a candidate: per cell the median over the seeds, then the mean over the cells."""
    per_cell: dict[str, list[float]] = {}
    for record in records.values():
        if name in record.get(which, {}):
            per_cell.setdefault(record["cell"], []).append(score(record, record[which][name], task))
    return float(np.mean([np.median(v) for v in per_cell.values()]))


def select(records: dict[str, dict[str, Any]], grid: dict[str, list[Any]]) -> dict[str, Any]:
    """Scores of every candidate and the settings selected per task and network.

    Score of a candidate: per cell of PP the median over the seeds of :func:`score`, then the
    mean over the cells. Its reproduction noise: the absolute difference to the same score of
    the repetition (the fits on the data of arm R). Selected is the **cheapest** candidate
    (:func:`by_cost`) whose score lies within the larger of the two noises of the lowest score
    (decision of the project lead of 2026-12-03; design, section 17, setting 25).
    """
    entries = candidates(grid)
    table: dict[str, dict[str, float]] = {}
    noise: dict[str, dict[str, float]] = {}
    choice: dict[str, dict[str, Any]] = {}
    selected: dict[str, dict[str, Any]] = {}

    def aggregate(name: str, which: str, task: str) -> float:
        return aggregate_score(records, name, which, task)

    for task in arms.TASKS:
        for core in arms.NETWORKS:
            chosen: dict[str, arms.TuningSettings] = {}
            for arm in ("C", "D"):
                scores, noises = {}, {}
                for label in entries[arm]:
                    name = f"{task}/{arm}_{core}/{label}"
                    scores[label] = aggregate(name, "results", task)
                    noises[label] = abs(aggregate(name, "repeated", task) - scores[label])
                lowest = min(scores, key=lambda label: scores[label])
                within = [
                    label
                    for label in by_cost(arm, entries[arm])
                    if scores[label] - scores[lowest] <= max(noises[label], noises[lowest])
                ]
                table[f"{task}/{arm}_{core}"] = scores
                noise[f"{task}/{arm}_{core}"] = noises
                choice[f"{task}/{arm}_{core}"] = {
                    "lowest": lowest,
                    "within_noise_of_lowest": within,
                    "selected": within[0],
                }
                chosen[arm] = entries[arm][within[0]]
            selected[f"{task}/{core}"] = {
                "epochs_c": chosen["C"].epochs_c,
                "epochs_d": chosen["D"].epochs_d,
                "learning_rate_d": chosen["D"].learning_rate_d,
                "adapt_d": chosen["D"].adapt_d,
            }
    return {"scores": table, "score_noise": noise, "choice": choice, "selected": selected}


# --------------------------------------------------------------------------------------- training


def training_units(seeds: Sequence[int] = STUDY_SEEDS) -> dict[str, tuple[Any, ...]]:
    return {
        file_key(f"{cell_key(plant, interval, error)}_s{seed}"): (plant, interval, error, seed)
        for plant in MAIN_PLANTS
        for interval in SAMPLE_INTERVALS_S
        for error in SAMPLING_ERRORS
        for seed in seeds
    }


def selected_tuning(
    config: dict[str, Any], dry: bool
) -> dict[tuple[str, str], arms.TuningSettings]:
    selected = config["tuning"]["selected"]
    if selected is None:
        if not dry:
            raise SystemExit("tuning.selected is not set -- run and commit the tuning stage first")
        return {
            (task, core): arms.TuningSettings(1, 1, 1.0e-3)
            for task in arms.TASKS
            for core in arms.NETWORKS
        }
    out = {}
    for key, entry in selected.items():
        task, core = key.split("/")
        if dry:
            entry = {**entry, "epochs_c": 1, "epochs_d": 1}
        out[(task, core)] = arms.TuningSettings(**entry)
    return out


def _training(
    key: str,
    folder: Path,
    pretrain_folder: str,
    plant: str,
    interval_s: float,
    error: float,
    seed: int,
) -> dict[str, Any]:
    del key, folder
    out, summary = _WORKER["data"]
    data = build_cell(out, summary, plant, interval_s, error, seed)
    record = arms.evaluate_cell(
        data,
        load_pretrained(Path(pretrain_folder), "plain", interval_s, seed),
        selected_tuning(_WORKER["config"], _WORKER["dry"]),
        _WORKER["settings"],
        sizes=_WORKER["sizes"],
        pretrained_r=load_pretrained(Path(pretrain_folder), "R", interval_s, seed),
    )
    return {"cell": cell_key(plant, interval_s, error), "plant": plant, **record}


# ------------------------------------------------------------------------------------------- main


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--stage",
        required=True,
        choices=("pretrain", "tuning", "training", "tuning-f", "training-ef", "training-efg"),
    )
    parser.add_argument("--name", required=True, help="output folder below the runs folder")
    parser.add_argument("--data-name", required=True, help="folder of the data stage")
    parser.add_argument("--pretrain-name", help="tuning, training: folder of the pretrain stage")
    parser.add_argument(
        "--design-name", help="tuning-f, training-ef, training-efg: folder of the design stage"
    )
    parser.add_argument("--artifact", help="every stage but pretrain: name of the artifact")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--probe", action="store_true")
    args = parser.parse_args()
    if args.workers > 8:
        raise SystemExit("at most as many workers as physical cores (8)")
    require_clean_tree()
    config = load_config()
    out_data, summary = load_members(args.data_name)
    folder = runs_dir() / args.name / "units"
    test_run = args.dry_run or args.probe
    with_surface = args.stage in ("tuning-f", "training-ef", "training-efg")
    design_folder = ""
    if with_surface:
        if not args.design_name:
            raise SystemExit(f"--design-name is required for --stage {args.stage}")
        plants = "pp" if args.stage == "tuning-f" else "main"
        design_folder = str(load_design(args.design_name, args.data_name, plants))
        if config["precheck"]["thresholds"] is None:
            raise SystemExit("precheck.thresholds is not set -- run and commit the pre-check first")
    if args.stage != "pretrain":
        if not with_surface and not args.pretrain_name:
            raise SystemExit(f"--pretrain-name is required for --stage {args.stage}")
        if not test_run and not args.artifact:
            raise SystemExit(f"--artifact is required for --stage {args.stage}")
        if not test_run and config["precheck"]["thresholds"] is None:
            raise SystemExit("precheck.thresholds is not set -- run and commit the pre-check first")
    pretrain_folder = str(runs_dir() / (args.pretrain_name or args.name) / "units")
    workers = 1 if args.probe else args.workers

    if args.stage == "pretrain":
        units = pretrain_units()
        if args.probe:  # the longest horizon with the most windows
            key = pretrain_key("plain", size_task(SAMPLE_INTERVALS_S[0]), "lstm", 1)
            units = {key: units[key]}
        work: Callable[..., dict[str, Any]] = _pretrain
    elif args.stage == "tuning":
        tuning_seeds = [int(seed) for seed in config["tuning"]["seeds"]]
        units = {k: (pretrain_folder, *v) for k, v in tuning_units(tuning_seeds).items()}
        if args.probe:
            key = file_key(f"{cell_key('PP', SAMPLE_INTERVALS_S[0], SAMPLING_ERRORS[0])}_s1")
            units = {key: units[key]}
        work = _tuning
    elif args.stage == "tuning-f":
        tuning_seeds = [int(seed) for seed in config["tuning_f"]["seeds"]]
        units = {k: (design_folder, *v) for k, v in tuning_units(tuning_seeds).items()}
        if args.probe:
            key = file_key(f"{cell_key('PP', SAMPLE_INTERVALS_S[0], SAMPLING_ERRORS[0])}_s1")
            units = {key: units[key]}
        work = _tuning_f
    elif args.stage in ("training-ef", "training-efg"):
        units = {k: (design_folder, *v) for k, v in training_units().items()}
        if args.probe:
            key = file_key(f"{cell_key('P-large', SAMPLE_INTERVALS_S[0], SAMPLING_ERRORS[1])}_s1")
            units = {key: units[key]}
        work = _training_ef if args.stage == "training-ef" else _training_efg
        selected_epochs_f(config, test_run)  # refuses early if the tuning of F is not entered
    else:
        units = {k: (pretrain_folder, *v) for k, v in training_units().items()}
        if args.probe:
            key = file_key(f"{cell_key('P-large', SAMPLE_INTERVALS_S[0], SAMPLING_ERRORS[1])}_s1")
            units = {key: units[key]}
        work = _training
        selected_tuning(config, test_run)  # refuses early if the tuning is not entered

    started = time.perf_counter()
    records = run_units(
        work,
        units,
        folder,
        args.data_name,
        workers=workers,
        resume=args.resume,
        dry=args.dry_run,
    )
    payload: dict[str, Any] = {
        "provenance": provenance(NO_HEAT_NETWORK),
        "stage": args.stage,
        "dry_run": args.dry_run,
        "probe": args.probe,
        "workers": workers,
        "data_folder": str(out_data),
        "data_settings": summary["settings"],
        "data_members": summary["members"],
        "pretrain_folder": None if args.stage == "pretrain" or with_surface else pretrain_folder,
        "design_folder": design_folder if with_surface else None,
        "design_replacements": (design_replacements(Path(design_folder)) if with_surface else None),
        "training": config["training"],
        "tuning": config["tuning"],
        "tuning_f": config["tuning_f"],
        "seeds": config["tuning"]["seeds"]
        if args.stage == "tuning"
        else config["tuning_f"]["seeds"]
        if args.stage == "tuning-f"
        else list(STUDY_SEEDS),
        "preset_exceptions": PRESET_EXCEPTIONS,
        "wall_s_this_invocation": time.perf_counter() - started,
        **stage_summary(records),
    }
    if args.stage == "tuning" and not payload["failed"]:
        payload.update(select(records, config["tuning"]["grid"]))
    if args.stage == "tuning-f" and not payload["failed"]:
        payload.update(select_f(records, config["tuning_f"]["grid"]))
    payload["units"] = records
    if args.stage == "pretrain" or test_run:
        write_json(
            runs_dir() / args.name / f"{args.stage}_summary_{int(time.time())}.json.gz", payload
        )
    else:
        suffix = ".json" if args.stage in ("tuning", "tuning-f") else ".json.gz"
        write_json(RUNS_DIR / f"{args.artifact}{suffix}", payload)
    print(
        f"units {len(records)}, failed {payload['failed']}, largest unit "
        f"{payload['unit_wall_s_max']:.1f} s, peak per worker "
        f"{(payload['peak_bytes_worker_max'] or 0) / 2**20:.0f} MB",
        flush=True,
    )
    if payload["failed"]:
        raise SystemExit(f"{len(payload['failed'])} units failed -- see their records; --resume")


if __name__ == "__main__":
    main()
