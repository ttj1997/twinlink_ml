"""Units of the run, their evaluation, the controls and the arrays of the artifact.

A unit is one chunk of one set in one circuit variant. Every point is evaluated with the
evaluator of Befund 121 (:class:`~twinlink_ml.case_ranking.evaluator.FlowsheetCaseEvaluator`,
circuit flows fixed) in its three modes, with the dry-air and circuit flows of the point
(:func:`~.design.constants_for`); the defaults of that evaluator are not touched.
"""

from __future__ import annotations

import time
import traceback
from collections.abc import Mapping
from typing import Any

import numpy as np

from twinlink_ml.case_ranking.evaluator import MODES, FlowsheetCaseEvaluator
from twinlink_ml.case_ranking.space import OperatingPoint, ambient_humidity_kg_per_kg
from twinlink_ml.case_ranking.workbook import WORKBOOK, WorkbookConstants

from .config import SET_NAMES, CaseSizeConfig
from .design import WORKBOOK_SIZE_RATIO, constants_for, size_ratio, sobol_points

__all__ = [
    "MODE_NAMES",
    "Task",
    "assemble",
    "capacity_rates",
    "controls",
    "evaluate_point",
    "run_task",
    "set_points",
    "task_key",
    "task_list",
    "task_points",
]

MODE_NAMES: tuple[str, ...] = tuple(MODES)
Task = tuple[str, str, int]
"""``(set, variant, chunk)``."""


def task_key(task: Task) -> str:
    """Key of a unit in the cache and in the results."""
    return f"{task[0]}/{task[1]}/{task[2]}"


def set_points(config: CaseSizeConfig, name: str) -> np.ndarray:
    """All points of a set, shape (n, 9)."""
    return sobol_points(
        config.ranking.box, config.size_ratio, config.points[name], config.set_seed(name)
    )


def task_list(config: CaseSizeConfig) -> list[Task]:
    """Every unit of the run (the dry run has the same units with fewer points)."""
    tasks: list[Task] = []
    for name in SET_NAMES:
        chunks = -(-config.points[name] // config.chunk_points)
        for variant in config.variants(name):
            tasks += [(name, variant, k) for k in range(chunks)]
    return tasks


def task_points(config: CaseSizeConfig, task: Task, dry_run: bool) -> np.ndarray:
    """Points of one unit, shape (m, 9)."""
    name, _, chunk = task
    x = set_points(config, name)
    x = x[chunk * config.chunk_points : (chunk + 1) * config.chunk_points]
    return x[: config.dry_run_points_per_chunk] if dry_run else x


def evaluate_point(
    row: np.ndarray, circuit_factor: float = 1.0, total_air_kg_per_h: float | None = None
) -> dict[str, dict[str, Any]]:
    """One point in all modes: per mode fuel of cases 0 to 6 and both exhaust states."""
    constants = constants_for(float(size_ratio(row)), circuit_factor, total_air_kg_per_h)
    point = OperatingPoint.from_array(np.asarray(row)[: len(OperatingPoint.__dataclass_fields__)])
    out: dict[str, dict[str, Any]] = {}
    for mode in MODE_NAMES:
        r = FlowsheetCaseEvaluator(MODES[mode], None, constants).evaluate(point)
        out[mode] = {
            "fuel": [c.fuel_kg_per_h for c in r.cases],
            "exh_T": list(r.exhaust_celsius),
            "exh_Y": list(r.exhaust_humidity_kg_per_kg),
            "exh_rh": list(r.exhaust_relative_humidity),
        }
    return out


def run_task(config: CaseSizeConfig, task: Task, dry_run: bool) -> dict[str, Any]:
    """Evaluate one unit; per point either the records of all modes or an ``error``."""
    t0 = time.perf_counter()
    x = task_points(config, task, dry_run)
    factor = config.factor(task[1])
    records: list[dict[str, Any]] = []
    errors = 0
    for row in x:
        try:
            records.append(evaluate_point(row, factor))
        except Exception:  # a failing point must not discard the others
            errors += 1
            records.append({"error": traceback.format_exc(limit=3)})
    return {
        "points": x.tolist(),
        "records": records,
        "point_errors": errors,
        "seconds": time.perf_counter() - t0,
    }


def capacity_rates(
    points: np.ndarray,
    exhaust_humidity: np.ndarray,
    circuit_factor: float = 1.0,
    base: WorkbookConstants = WORKBOOK,
) -> dict[str, np.ndarray]:
    """Capacity rates of exhausts, circuits and sinks in kW/K, each of shape (n, 2).

    Sink: dry air times its heat capacity plus the moisture of the fresh gas times that of
    vapour; exhaust: the same with the humidity of the exhaust; circuit: flow of the medium times
    its heat capacity. Properties of the workbook.
    """
    x = np.asarray(points, dtype=np.float64)
    material = base.material
    q = size_ratio(x)
    air = np.empty((len(x), 2))
    circuits = np.empty((len(x), 2))
    for i, ratio in enumerate(q):
        constants = constants_for(float(ratio), circuit_factor, base=base)
        air[i] = constants.air_kg_per_h
        circuits[i] = constants.htm_flow_kg_per_h
    humidity = np.array([ambient_humidity_kg_per_kg(t, rh) for t, rh in x[:, :2]])
    cp_g, cp_v = material.cp_gas_kj_per_kg_k, material.cp_vapour_kj_per_kg_k
    return {
        "sink": air / 3600.0 * (cp_g + humidity[:, None] * cp_v),
        "exhaust": air / 3600.0 * (cp_g + np.asarray(exhaust_humidity, dtype=np.float64) * cp_v),
        "medium": circuits / 3600.0 * material.cp_heating_medium_kj_per_kg_k,
    }


def controls(config: CaseSizeConfig) -> dict[str, Any]:
    """Controls (a) and (b) on the first points of the box.

    (a) At the size ratio of the workbook the evaluator of this study equals the evaluator of
    Befund 121 with its defaults. (b) Doubling every flow doubles every fuel.
    """
    x = set_points(config, "box")[: config.control_points].copy()
    worst_a = worst_b = 0.0
    for row in x:
        point = OperatingPoint.from_array(row[:8])
        at_workbook = row.copy()
        at_workbook[8] = np.log2(WORKBOOK_SIZE_RATIO)
        ours = evaluate_point(at_workbook)
        single = evaluate_point(row)
        double = evaluate_point(row, total_air_kg_per_h=2.0 * sum(WORKBOOK.air_kg_per_h))
        for mode in MODE_NAMES:
            reference = FlowsheetCaseEvaluator(MODES[mode]).evaluate(point).fuel()
            fuel = np.array(ours[mode]["fuel"])
            worst_a = max(worst_a, float(np.max(np.abs(fuel - reference) / np.abs(reference))))
            one, two = np.array(single[mode]["fuel"]), np.array(double[mode]["fuel"])
            worst_b = max(worst_b, float(np.max(np.abs(two - 2.0 * one) / np.abs(2.0 * one))))
    return {
        "points": len(x),
        "a_workbook_ratio": {
            "max_relative_difference": worst_a,
            "tolerance": config.rebuild_tolerance,
            "held": worst_a <= config.rebuild_tolerance,
        },
        "b_scale": {
            "max_relative_difference": worst_b,
            "tolerance": config.scale_tolerance,
            "held": worst_b <= config.scale_tolerance,
        },
    }


def assemble(
    config: CaseSizeConfig, results: Mapping[str, Mapping[str, Any]]
) -> dict[str, np.ndarray]:
    """Arrays of the artifact from the results of the units (keys :func:`task_key`).

    ``<set>/points`` (n, 9); per variant and mode ``<set>/<variant>/<mode>/fuel`` (n, 7),
    ``exh_T``, ``exh_Y``, ``exh_rh`` (n, 2) and ``error`` (n,); ``NaN`` where a point failed.
    """
    arrays: dict[str, np.ndarray] = {}
    for name in SET_NAMES:
        chunks = -(-config.points[name] // config.chunk_points)
        for variant in config.variants(name):
            parts = [results[task_key((name, variant, k))] for k in range(chunks)]
            points = np.array([p for part in parts for p in part["points"]], dtype=np.float64)
            arrays.setdefault(f"{name}/points", points)
            if not np.array_equal(arrays[f"{name}/points"], points):
                raise ValueError(f"the variants of {name} do not share their points")
            records = [r for part in parts for r in part["records"]]
            failed = np.array(["error" in r for r in records], dtype=bool)
            for mode in MODE_NAMES:
                for key, width, kind in (
                    ("fuel", 7, np.float64),
                    ("exh_T", 2, np.float64),
                    ("exh_Y", 2, np.float32),
                    ("exh_rh", 2, np.float32),
                ):
                    column = np.full((len(records), width), np.nan, dtype=kind)
                    for i, r in enumerate(records):
                        if "error" not in r:
                            column[i] = r[mode][key]
                    arrays[f"{name}/{variant}/{mode}/{key}"] = column
                arrays[f"{name}/{variant}/{mode}/error"] = failed
    return arrays
