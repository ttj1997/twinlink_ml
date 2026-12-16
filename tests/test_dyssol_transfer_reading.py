"""Transfer study: n* of a cell, gate and growth from a synthetic training artifact."""

from __future__ import annotations

import copy
import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest

from twinlink_ml.dyssol_dynamic import transfer_reading as reading
from twinlink_ml.dyssol_dynamic.transfer_plant import (
    E_NOT_RUN,
    INLINE_TARGETS,
    READING_FINE_TUNED,
    READING_SIMPLE,
    SIZE_TARGETS,
)

ROOT = Path(__file__).resolve().parents[1]
CELLS = [
    f"{plant}/{minutes}min/{percent}%"
    for plant in ("P-small", "P-large")
    for minutes in (15, 30, 60)
    for percent in (1, 2)
]
SEEDS = [1, 2, 3, 4, 5]
D50 = "bed_d50_m"


def script():
    name = "_under_test_analyze_dyssol_sprgran_transfer"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            name, ROOT / "scripts" / "analyze_dyssol_sprgran_transfer.py"
        )
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


# ------------------------------------------------------------------------------ the reading


def test_cells_and_their_comparisons() -> None:
    assert reading.cell_factors("P-large/30min/2%") == {
        "plant": "P-large",
        "interval": "30min",
        "error": "2%",
    }
    with pytest.raises(ValueError, match="not a cell"):
        reading.cell_factors("P-large/30min")
    pairs = reading.comparisons(CELLS)
    # plant: 6 pairs, interval (15 against 60 min): 4, error: 6
    assert [sum(factor == name for factor, _, _ in pairs) for name in reading.FACTORS] == [6, 4, 6]
    assert ("interval", "P-small/15min/2%", "P-small/60min/2%") in pairs
    assert all("30min" not in weak for factor, weak, _ in pairs if factor == "interval")
    assert reading.comparisons(["P-small/15min/1%"]) == []


def test_the_smallest_n_star_of_a_cell_per_end() -> None:
    assert reading.smallest([None, 4, 2]) == 2 and reading.smallest([None, None]) is None
    arms = {"arx": (None, None), "C_gru": (4, 8), "D_gru": (2, None)}
    assert reading.cell_n_star(arms) == (2, 8)


def test_the_codes_of_the_growth() -> None:
    flat = dict.fromkeys(CELLS, 2)
    assert reading.growth_code(flat)["code"] == "G0"
    grown = {**flat, "P-large/60min/2%": 4}
    result = reading.growth_code(grown)
    assert result["code"] == "G1"
    assert {entry["factor"] for entry in result["grown"]} == {"plant", "interval", "error"}  # type: ignore[union-attr]
    missing = {**grown, "P-large/60min/1%": None}
    result = reading.growth_code(missing)
    assert result["code"] == "G2" and result["cells_without_n_star"] == ["P-large/60min/1%"]
    # above 2 somewhere, but smaller at the stronger level of every factor
    assert reading.growth_code({**flat, "P-small/15min/1%": 4})["code"] == "flat"
    with pytest.raises(ValueError, match="no cells"):
        reading.growth_code({})

    ranges = dict.fromkeys(CELLS, (2, 2))
    assert reading.growth(ranges)["reading"] == "G0"
    ranges["P-large/60min/2%"] = (2, 4)
    result = reading.growth(ranges)
    assert result["reading"] == "undecided"
    assert result["with_lower_ends"]["code"] == "G0"  # type: ignore[index]
    assert result["with_upper_ends"]["code"] == "G1"  # type: ignore[index]


# ------------------------------------------------------------------------------- the script

CURVES = {
    "arx_small": {1: 0.5, 2: 0.5, 4: 0.5, 8: 0.5},
    "arx_large": {1: 2.0, 2: 2.0, 4: 2.0, 8: 2.0},
    "arx2": {1: 2.5, 2: 2.5, 4: 2.5, 8: 2.5},
    "C": {1: 1.5, 2: 1.4, 4: 1.2, 8: 0.9},
    "D_gru": {1: 1.5, 2: 0.9, 4: 0.8, 8: 0.7},
    "D_lstm": {1: 3.0, 2: 3.0, 4: 3.0, 8: 3.0},
}


def _entry(value: float | None, numbers: tuple[str, ...], only_first: bool = False) -> dict:
    return {
        number: {"median": value if position == 0 or not only_first else None}
        for position, number in enumerate(numbers)
    }


def artifact() -> tuple[dict[str, Any], dict[str, Any]]:
    """Twelve cells, five seeds: ARX meets at P-small, the fine-tuned GRU at n = 2 at P-large."""
    module = script()
    units: dict[str, Any] = {}
    for cell in CELLS:
        for seed in SEEDS:
            factor = 1.0 + 0.01 * seed
            results: dict[str, Any] = {}
            for task, targets in module.TARGETS.items():
                numbers = module.NUMBERS[task]
                for n in (1, 2, 4, 8):
                    arx = CURVES["arx_small" if cell.startswith("P-small") else "arx_large"][n]
                    results[f"{task}/arx/n{n}"] = {
                        target: _entry(arx * factor, numbers, only_first=task == "sizes")
                        for target in targets
                    }
                    if task == "sizes":
                        results[f"{task}/arx2/n{n}"] = {
                            target: _entry(CURVES["arx2"][n] * factor, numbers, only_first=True)
                            for target in targets
                        }
                    for core in ("gru", "lstm"):
                        for arm, value in (
                            ("C", CURVES["C"][n]),
                            ("D", CURVES[f"D_{core}"][n]),
                            ("R", CURVES[f"D_{core}"][n] + 1e-9),
                        ):
                            results[f"{task}/{arm}_{core}/n{n}"] = {
                                **{target: _entry(value * factor, numbers) for target in targets},
                                "training": {"elapsed_s": 2.0 * n},
                            }
                for core in ("gru", "lstm"):
                    results[f"{task}/B_{core}/n0"] = {
                        target: _entry(5.0 * factor, numbers) for target in targets
                    }
            units[f"{cell}_s{seed}"] = {"cell": cell, "seed": seed, "results": results}
    thresholds = {
        cell: {
            target: {"floor": 0.5, "persistence": 3.0, "threshold": 1.0, "read": True}
            for target in (*SIZE_TARGETS, *INLINE_TARGETS)
        }
        for cell in CELLS
    }
    return {"failed": [], "seeds": SEEDS, "units": units}, thresholds


def _set(training: dict[str, Any], cell: str, label: str, n: int, value: float) -> None:
    for unit in training["units"].values():
        if unit["cell"] == cell:
            unit["results"][f"sizes/{label}/n{n}"][D50]["2h_true"]["median"] = value


def test_the_gate_closes_and_marks_the_cells_only_the_fine_tuned_model_meets() -> None:
    module = script()
    training, thresholds = artifact()
    result = module.analyse(training, thresholds)
    stars = result["n_star"]["P-large/30min/2%"][D50]
    assert (stars["arx"]["lower"], stars["arx"]["upper"]) == (None, None)
    assert (stars["C_gru"]["lower"], stars["D_gru"]["upper"], stars["D_lstm"]["upper"]) == (
        8,
        2,
        None,
    )
    assert stars["B_gru"]["upper"] is None
    assert result["n_star"]["P-small/15min/1%"][D50]["arx"]["upper"] == 1
    assert result["n_star_of_cell"]["P-large/30min/2%"] == [2, 2]

    gate = result["gate"]
    assert gate["closed"] and not gate["arms_e_and_f_run"]
    small, large = gate["cells"]["P-small/60min/1%"], gate["cells"]["P-large/60min/1%"]
    assert small["reading"] == READING_SIMPLE and small["mark"] is None
    assert large["reading"] == READING_FINE_TUNED and large["mark"] == E_NOT_RUN
    assert large["met_by"] == ["D"] and large["network_of_D"] == "gru"
    assert large["n_star_upper"] == {"arx": None, "arx2": None, "D": 2}
    assert result["cells_not_read"] == []
    assert result["cells_not_read_statement"].startswith("d50 is not read in 0 of 12 cells")
    assert result["growth"]["reading"] == "G0"

    feasible = result["feasibility_seeds_at_or_below_threshold"]["P-large/15min/1%"][D50]
    # 0.9 * (1 + 0.01 seed) is at or below 1 for all seeds, 1.5 for none
    assert feasible["D_gru"] == {"1": 0, "2": 5, "4": 5, "8": 5}
    curve = result["curves"]["P-large/15min/1%"][D50]
    assert curve["2h_true"]["D_gru"]["2"]["median"] == pytest.approx(0.9 * 1.03)
    assert curve["2h_true"]["D_gru"]["2"]["min"] == pytest.approx(0.9 * 1.01)
    assert curve["next_true"]["arx"]["2"]["median"] is None
    assert curve["2h_true"]["B_gru"]["0"]["median"] == pytest.approx(5.0 * 1.03)
    assert result["training_elapsed_s_median"]["sizes/D_gru"] == {
        "1": 2.0,
        "2": 4.0,
        "4": 8.0,
        "8": 16.0,
    }
    assert set(result["families"]) == {
        f"{pair[0]}_vs_{pair[1]}"
        for core in ("gru", "lstm")
        for pair in (
            (f"D_{core}", f"C_{core}"),
            (f"D_{core}", "arx"),
            (f"C_{core}", "arx"),
            (f"D_{core}", "arx2"),
            (f"C_{core}", "arx2"),
        )
    }
    # arm A2 exists for the sizes only
    against_a2 = result["families"]["D_gru_vs_arx2"]["P-large/15min/1%"]
    assert set(against_a2) == set(SIZE_TARGETS)
    assert set(result["families"]["D_gru_vs_arx"]["P-large/15min/1%"]) == {
        *SIZE_TARGETS,
        *INLINE_TARGETS,
    }
    assert "arx2" in result["n_star"]["P-large/15min/1%"][D50]
    assert "arx2" not in result["n_star"]["P-large/15min/1%"][INLINE_TARGETS[0]]
    test = result["families"]["D_gru_vs_C_gru"]["P-large/15min/1%"][D50]["4"]
    assert test["n_pairs"] == 5 and test["verdict"] in ("better", "worse", "unresolved")
    assert set(result["n_star"]["P-large/15min/1%"]) == {*SIZE_TARGETS, *INLINE_TARGETS}


def test_one_cell_above_two_opens_the_gate_and_reads_growth() -> None:
    module = script()
    training, thresholds = artifact()
    _set(training, "P-large/60min/2%", "D_gru", 2, 1.2)
    _set(training, "P-large/60min/2%", "R_gru", 2, 1.2)
    result = module.analyse(training, thresholds)
    assert result["n_star"]["P-large/60min/2%"][D50]["D_gru"]["upper"] == 4
    gate = result["gate"]
    assert not gate["closed"] and gate["arms_e_and_f_run"]
    assert gate["cells"]["P-large/60min/2%"]["met_by"] == []
    assert gate["cells"]["P-small/15min/1%"]["reading"] is None
    assert result["growth"]["reading"] == "G1"
    # six pairs of the plant (1 against 2 or 4), one of the interval, one of the error
    assert len(result["growth"]["with_upper_ends"]["grown"]) == 8

    # the ARX with the measured signals (arm A2) meets that cell at n = 1: the gate closes
    for n in (1, 2, 4, 8):
        _set(training, "P-large/60min/2%", "arx2", n, 0.8)
    result = module.analyse(training, thresholds)
    gate = result["gate"]
    assert gate["closed"]
    entry = gate["cells"]["P-large/60min/2%"]
    assert entry["met_by"] == ["arx2"] and entry["reading"] == READING_SIMPLE
    assert entry["n_star_upper"] == {"arx": None, "arx2": 1, "D": 4}
    assert result["n_star_of_cell"]["P-large/60min/2%"] == [1, 1]
    assert result["growth"]["reading"] == "G0"


def test_a_median_within_the_reproduction_noise_gives_a_range_and_no_decision() -> None:
    module = script()
    training, thresholds = artifact()
    # median over the seeds (seed 3): 1.03 * value; D just above, R just below the threshold
    _set(training, "P-large/60min/2%", "D_gru", 2, (1.0 + 1e-7) / 1.03)
    _set(training, "P-large/60min/2%", "R_gru", 2, (1.0 - 1e-7) / 1.03)
    for unit in training["units"].values():
        if unit["cell"] == "P-large/60min/2%":
            for label in ("D_gru", "R_gru"):
                node = unit["results"][f"sizes/{label}/n2"][D50]["2h_true"]
                node["median"] *= 1.0 + 0.01 * unit["seed"]
    result = module.analyse(training, thresholds)
    stars = result["n_star"]["P-large/60min/2%"][D50]["D_gru"]
    assert (stars["lower"], stars["upper"]) == (2, 4)
    noise = result["reproduction_noise_of_median"]["P-large/60min/2%"][D50]["D_gru"]["2"]
    assert noise == pytest.approx(2e-7, rel=1e-3)
    assert not result["gate"]["closed"]  # the gate takes the upper end
    assert result["growth"]["reading"] == "undecided"


def test_cells_that_are_not_read_and_values_that_are_missing() -> None:
    module = script()
    training, thresholds = artifact()
    thresholds["P-large/60min/2%"][D50]["read"] = False
    _set(training, "P-large/15min/1%", "D_gru", 8, None)  # type: ignore[arg-type]
    result = module.analyse(training, thresholds)
    assert "P-large/60min/2%" not in result["cells_in_which_the_median_is_read"]
    assert result["cells_not_read"] == ["P-large/60min/2%"]
    assert result["cells_not_read_statement"].startswith("d50 is not read in 1 of 12 cells")
    assert "P-large/60min/2%" not in result["gate"]["cells"]
    assert result["n_star"]["P-large/60min/2%"][D50]["D_gru"] == {
        "read": False,
        "lower": None,
        "upper": None,
        "median_over_threshold": result["n_star"]["P-large/60min/2%"][D50]["D_gru"][
            "median_over_threshold"
        ],
    }
    # no finite value at n = 8: the arm is not at the threshold there, so it has no n*
    stars = result["n_star"]["P-large/15min/1%"][D50]["D_gru"]
    assert (stars["lower"], stars["upper"]) == (None, None)
    assert stars["median_over_threshold"]["8"] is None
    assert (
        result["feasibility_seeds_at_or_below_threshold"]["P-large/15min/1%"][D50]["D_gru"]["8"]
        == 0
    )
    assert result["n_star_of_cell"]["P-large/15min/1%"] == [8, 8]  # arm C
    assert not result["gate"]["closed"]
    assert result["growth"]["reading"] == "G1"  # 8 at P-large against 1 at P-small

    for cell in CELLS:
        thresholds[cell][D50]["read"] = False
    with pytest.raises(SystemExit, match="not read in any cell"):
        module.analyse(training, thresholds)


def test_failed_units_and_foreign_thresholds_are_refused() -> None:
    module = script()
    training, thresholds = artifact()
    with pytest.raises(SystemExit, match="failed units"):
        module.analyse({**training, "failed": ["x"]}, thresholds)
    fewer = copy.deepcopy(thresholds)
    del fewer["P-small/15min/1%"]
    with pytest.raises(SystemExit, match="cells of the thresholds"):
        module.analyse(training, fewer)
    units = copy.deepcopy(training["units"])
    del units["P-small/15min/1%_s5"]
    with pytest.raises(SystemExit, match="seeds"):
        module.analyse({**training, "units": units}, thresholds)


def test_a_target_dropped_for_a_run_is_read_over_the_other_runs() -> None:
    module = script()
    training, thresholds = artifact()
    flow, temperature = "product_solids_kg_per_s", "exhaust_temperature_kelvin"
    large = "P-large/30min/2%"
    runs = [f"p_large_test_{seed}" for seed in (6000, 6001, 6002)]
    for unit in training["units"].values():
        plant = "p_large" if unit["cell"].startswith("P-large") else "p_small"
        unit["test_runs"] = [f"{plant}_test_{seed}" for seed in (6000, 6001, 6002)]
        for key, record in unit["results"].items():
            if not key.startswith("inline/"):
                continue
            for target in (flow, temperature):
                for number in record[target].values():
                    # the second run is far off; the stored median is the middle of the three
                    middle = number["median"]
                    number["runs"] = [0.5 * middle, 9.0 * middle, middle]
    plain = module.analyse(training, thresholds)
    dropped = {runs[1]: [flow]}
    result = module.analyse(training, thresholds, dropped)
    assert result["dropped_targets"] == dropped and plain["dropped_targets"] == {}
    # the flow at P-large: the median of the two other runs (0.75 of the stored one)
    for label in ("arx", "C_gru", "D_lstm", "B_gru"):
        for n, entry in result["curves"][large][flow]["true"][label].items():
            before = plain["curves"][large][flow]["true"][label][n]
            assert entry["median"] == pytest.approx(0.75 * before["median"])
            assert entry["by_seed"]["3"] == pytest.approx(0.75 * before["by_seed"]["3"])
    assert result["n_star"][large][flow]["arx"]["median_over_threshold"]["1"] == pytest.approx(
        0.75 * plain["n_star"][large][flow]["arx"]["median_over_threshold"]["1"]
    )
    # every other target, the other plant, gate and growth are untouched
    assert result["curves"][large][temperature] == plain["curves"][large][temperature]
    assert result["curves"][large][D50] == plain["curves"][large][D50]
    assert result["curves"]["P-small/30min/2%"] == plain["curves"]["P-small/30min/2%"]
    assert result["gate"] == plain["gate"] and result["growth"] == plain["growth"]
    # the numbers with all runs stand next to them, with their own thresholds
    every = {
        cell: {flow: {"floor": 0.5, "persistence": 3.0, "threshold": 2.0, "read": True}}
        for cell in CELLS
        if cell.startswith("P-large")
    }
    beside = module.with_all_runs(training, thresholds, every)
    assert set(beside) == set(every) and set(beside[large]) == {flow}
    assert beside[large][flow]["thresholds"]["threshold"] == 2.0
    assert beside[large][flow]["curves"] == plain["curves"][large][flow]
    assert beside[large][flow]["n_star"]["arx"]["median_over_threshold"]["1"] == pytest.approx(
        0.5 * plain["n_star"][large][flow]["arx"]["median_over_threshold"]["1"]
    )
    assert module.with_all_runs(training, thresholds, {}) == {}
    # a run that is in no test pool, and values per run that do not match the runs, are refused
    with pytest.raises(SystemExit, match="of no test pool"):
        module.analyse(training, thresholds, {"p_large_test_6009": [flow]})
    for unit in training["units"].values():
        unit["test_runs"] = unit["test_runs"][:2]
    with pytest.raises(SystemExit, match="values per run"):
        module.analyse(training, thresholds, {runs[1]: [flow]})
