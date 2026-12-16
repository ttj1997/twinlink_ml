"""Transfer study: point 3 of the reading (which arm) and the analysis with arms E and F."""

from __future__ import annotations

import copy
from typing import Any

import pytest

from test_dyssol_transfer_reading import CELLS, D50, SEEDS, _entry, artifact, script
from twinlink_ml.dyssol_dynamic import transfer_reading as reading
from twinlink_ml.dyssol_dynamic.spray_transfer import PLANTS, STAR_BOX
from twinlink_ml.dyssol_dynamic.transfer_plant import INLINE_TARGETS, SIZE_TARGETS

ARMS = ("arx", "arx2", "C_gru", "C_lstm", "D_gru", "D_lstm", "E", "F_gru", "F_lstm")


def stars(**known: int) -> dict[str, int | None]:
    return {label: known.get(label) for label in ARMS}


def resolved(*wins: tuple[str, str, int]):
    """A stand-in for the family tests: the (candidate, reference, n) that are resolved better."""
    return lambda candidate, reference, n: (candidate, reference, n) in wins


def test_the_codes_of_point_three() -> None:
    never = resolved()
    assert reading.which_arm_codes(stars(), never)["codes"] == ["M-none"]
    # E has the smallest n* and no network is resolved better there
    physical = reading.which_arm_codes(stars(E=2, D_gru=4), never)
    assert physical["codes"] == ["M-phys"] and physical["arms_with_n_star"] == ["D_gru", "E"]
    # a tie with E counts as "E has the smallest" unless the other arm is resolved better
    tie = reading.which_arm_codes(stars(E=2, D_gru=2), resolved(("D_gru", "E", 2)))
    assert tie["codes"] == ["M-ml"]
    assert tie["detail"]["ml_arms_resolved_better_than_E_at_its_n_star"] == ["D_gru"]
    assert tie["detail"]["M-ml"] == {"D_gru": "resolved better than E at its n*"}
    # a network has an n* where E has none
    alone = reading.which_arm_codes(stars(C_lstm=8), never)
    assert alone["codes"] == ["M-ml"]
    assert alone["detail"]["M-ml"] == {"C_lstm": "has an n* where E has none"}
    # F is resolved better than both E and the fine-tuned network of the same core at its n*
    wins = resolved(("F_gru", "E", 2), ("F_gru", "D_gru", 2))
    assert reading.which_arm_codes(stars(E=4, F_gru=2), wins)["codes"] == ["M-hyb"]
    assert reading.which_arm_codes(stars(E=2, F_gru=2), wins)["codes"] == ["M-hyb"]
    # ... better than E alone is not enough
    half = reading.which_arm_codes(stars(E=4, F_gru=2), resolved(("F_gru", "E", 2)))
    assert half["codes"] == ["M-open"]
    # several arms, nothing resolved, E not the smallest
    assert reading.which_arm_codes(stars(E=4, D_gru=2, arx=2), never)["codes"] == ["M-open"]
    # the codes do not exclude each other: E first, a network better than E at its own n*
    both = reading.which_arm_codes(stars(E=2, D_lstm=8), resolved(("D_lstm", "E", 8)))
    assert both["codes"] == ["M-phys", "M-ml"]
    # one arm alone that is no network and not E: no code of the design
    single = reading.which_arm_codes(stars(arx=1), never)
    assert single["codes"] == [] and single["arms_with_n_star"] == ["arx"]
    with pytest.raises(ValueError, match="only where arm E ran"):
        reading.which_arm_codes({"arx": 1}, never)


def test_a_range_of_n_star_can_leave_point_three_undecided() -> None:
    never = resolved()
    ranges: dict[str, tuple[int | None, int | None]] = dict.fromkeys(ARMS, (None, None))
    ranges.update(E=(4, 4), D_gru=(2, 4))
    result = reading.which_arm(ranges, never)
    assert result["with_lower_ends"]["codes"] == ["M-open"]
    assert result["with_upper_ends"]["codes"] == ["M-phys"]
    assert result["reading"] == "undecided"
    ranges["D_gru"] = (4, 4)
    assert reading.which_arm(ranges, never)["reading"] == ["M-phys"]


# ------------------------------------------------------------------------------- the analysis

EF_CURVES = {
    "E": {1: 0.8, 2: 0.8, 4: 0.8, 8: 0.8},
    "E_free": {1: 1.6, 2: 1.6, 4: 1.6, 8: 1.6},
    "F_gru": {1: 1.5, 2: 1.4, 4: 1.3, 8: 1.2},
    "F_lstm": {1: 2.0, 2: 2.0, 4: 2.0, 8: 2.0},
}


def artifact_ef() -> dict[str, Any]:
    """Arms E and F for the units of ``artifact()``: E meets the threshold from n = 1 on."""
    module = script()
    units: dict[str, Any] = {}
    for cell in CELLS:
        true = PLANTS[cell.split("/")[0]]
        for seed in SEEDS:
            factor = 1.0 + 0.01 * seed
            results: dict[str, Any] = {}
            for task, targets in module.TARGETS.items():
                numbers = module.NUMBERS[task]
                labels = ("E", "E_free") if task == "sizes" else ("E",)
                for n in (1, 2, 4, 8):
                    for label in labels:
                        results[f"{task}/{label}/n{n}"] = {
                            target: _entry(EF_CURVES[label][n] * factor, numbers)
                            for target in targets
                        }
                    for core in ("gru", "lstm"):
                        value = EF_CURVES[f"F_{core}"][n] * factor
                        results[f"{task}/F_{core}/n{n}"] = {
                            **{target: _entry(value, numbers) for target in targets},
                            "training": {"elapsed_s": 3.0 * n},
                        }
                for label in ("E0", "E0_free") if task == "sizes" else ("E0",):
                    results[f"{task}/{label}/n0"] = {
                        target: _entry(4.0 * factor, numbers) for target in targets
                    }
            calibration = {
                str(n): {
                    "constants": {
                        name: getattr(true, name) * (1.0 + 0.1 * seed / n) for name in STAR_BOX
                    },
                    "unit": [0.1 * seed, 0.0, -0.1],
                    "at_bound": [seed == 5, False, False],
                    "cost": 4.0,
                    "cost_by_target": {
                        **dict.fromkeys(SIZE_TARGETS, 0.5),
                        **dict.fromkeys(INLINE_TARGETS[:2], 1.0),
                        INLINE_TARGETS[2]: 0.5,
                    },
                }
                for n in (1, 2, 4, 8)
            }
            units[f"{cell}_s{seed}"] = {
                "cell": cell,
                "seed": seed,
                "results": results,
                "calibration": calibration,
            }
    return {"failed": [], "seeds": SEEDS, "units": units}


def _set_ef(training: dict[str, Any], cell: str, label: str, value: float) -> None:
    for unit in training["units"].values():
        if unit["cell"] == cell:
            for n in (1, 2, 4, 8):
                key = f"sizes/{label}/n{n}"
                unit["results"][key][D50]["2h_true"]["median"] = value * (1 + 0.01 * unit["seed"])


def test_the_analysis_with_arms_e_and_f_reads_point_three_per_cell() -> None:
    module = script()
    training, thresholds = artifact()
    ef = artifact_ef()
    # in one cell F is far better than E and D, in another E never reaches the threshold
    _set_ef(ef, "P-large/15min/1%", "F_gru", 0.3)
    _set_ef(ef, "P-large/30min/2%", "E", 1.3)
    both = module.joined(training, ef)
    assert set(both["units"]["P-large/15min/1%_s1"]["results"]) > {"sizes/E/n1", "sizes/arx/n1"}
    result = module.analyse(both, thresholds, with_ef=True, not_evaluated=["60min"])
    assert result["arms_e_and_f"]

    star = result["n_star"]["P-large/15min/2%"][D50]
    assert (star["E"]["lower"], star["E"]["upper"]) == (1, 1)
    assert star["E_free"]["upper"] is None and star["E0"]["upper"] is None
    assert star["F_gru"]["upper"] is None and "E0_free" in star
    assert "E_free" not in result["n_star"]["P-large/15min/2%"][INLINE_TARGETS[0]]
    assert "E0" in result["n_star"]["P-large/15min/2%"][INLINE_TARGETS[0]]
    # n* of a cell with E; without E and F where the check of the surface failed
    assert result["n_star_of_cell"]["P-large/15min/2%"] == [1, 1]
    assert result["n_star_of_cell"]["P-large/60min/2%"] == [2, 2]
    assert result["n_star_of_cell"]["P-large/30min/2%"] == [2, 2]
    assert result["cells_in_which_e_is_not_evaluated"] == [
        cell for cell in sorted(CELLS) if "/60min/" in cell
    ]
    which = result["which_arm"]
    assert which["P-large/60min/1%"] == {"reading": "E not evaluated"}
    assert which["P-large/15min/2%"]["reading"] == ["M-phys"]
    assert which["P-large/15min/1%"]["reading"] == ["M-hyb"]
    assert which["P-large/15min/1%"]["with_upper_ends"]["detail"]["M-hyb"] == ["F_gru"]
    # E has no n*: the fine-tuned GRU has one where E has none
    assert which["P-large/30min/2%"]["reading"] == ["M-ml"]
    # the gate is that of arms A to D
    assert result["gate"]["closed"]

    families = result["families"]
    assert {"D_gru_vs_E", "C_lstm_vs_E", "F_gru_vs_E", "F_lstm_vs_D_lstm"} <= set(families)
    assert len(families) == 2 * 5 + 2 * 4
    test = families["F_gru_vs_E"]["P-large/15min/1%"][D50]["1"]
    assert test["verdict"] == "better" and test["n_pairs"] == 5
    assert families["D_gru_vs_E"]["P-large/15min/2%"][D50]["2"]["verdict"] == "worse"
    assert set(families["F_gru_vs_E"]["P-large/15min/1%"]) == {*SIZE_TARGETS, *INLINE_TARGETS}
    assert result["training_elapsed_s_median"]["sizes/F_lstm"]["4"] == 12.0
    curve = result["curves"]["P-small/15min/1%"][D50]["2h_true"]
    assert curve["E0"]["0"]["median"] == pytest.approx(4.0 * 1.03)
    assert curve["E_free"]["8"]["median"] == pytest.approx(1.6 * 1.03)

    constants = result["calibrated_constants"]["P-large/30min/1%"]
    assert set(constants) == {"1", "2", "4", "8"}
    overspray = constants["8"]["overspray"]
    assert overspray["true"] == PLANTS["P-large"].overspray
    assert overspray["median"] == pytest.approx(0.15 * (1 + 0.1 * 3 / 8))
    assert overspray["min"] < overspray["median"] < overspray["max"]
    assert overspray["seeds_at_a_bound"] == 1
    assert constants["8"]["elutriation_share_per_s"]["seeds_at_a_bound"] == 0
    assert constants["1"]["share_of_cost"]["exhaust_temperature_kelvin"] == pytest.approx(0.25)

    # without the check failing anywhere every cell is read
    full = module.analyse(both, thresholds, with_ef=True, not_evaluated=[])
    assert full["cells_in_which_e_is_not_evaluated"] == []
    assert full["which_arm"]["P-large/60min/1%"]["reading"] == ["M-phys"]
    # E meets the threshold at n = 1 in eleven cells, the fine-tuned GRU at n = 2 in the twelfth
    assert full["growth"]["reading"] == "G0"
    # arms A to D alone are read as before
    assert "which_arm" not in module.analyse(training, thresholds)


def test_the_two_training_artifacts_must_fit_and_the_check_must_be_theirs() -> None:
    module = script()
    training, _ = artifact()
    ef = artifact_ef()
    with pytest.raises(SystemExit, match="failed units"):
        module.joined(training, {**ef, "failed": ["x"]})
    fewer = copy.deepcopy(ef)
    fewer["units"].pop("P-large/15min/1%_s1")
    with pytest.raises(SystemExit, match="not those of arms A to D"):
        module.joined(training, fewer)
    with pytest.raises(SystemExit, match="seeds of arms E and F"):
        module.joined(training, {**ef, "seeds": [1, 2]})
    other = copy.deepcopy(ef)
    other["units"]["P-large/15min/1%_s1"]["test_runs"] = ["p_large_test_6000"]
    with pytest.raises(SystemExit, match="test_runs differs"):
        module.joined(training, other)
    with pytest.raises(SystemExit, match="share results"):
        module.joined(training, training)

    both = module.joined(training, ef)
    surface = {
        "plant": "P-large",
        "error": 0.02,
        "seed": 1,
        "n": 8,
        "calibrations": {
            label: {"unit": [0.1, 0.0, -0.1]} for label in ("15min", "30min", "60min")
        },
    }
    module.check_calibrations(both, surface)
    surface["calibrations"]["30min"]["unit"] = [0.1, 0.0, -0.2]
    with pytest.raises(SystemExit, match="30min: the calibration of the check"):
        module.check_calibrations(both, surface)
    with pytest.raises(SystemExit, match="not the one of the design"):
        module.check_calibrations(both, {**surface, "seed": 2})
    assert module.cells_not_evaluated(["P-small/15min/1%", "P-large/60min/2%"], ["60min"]) == [
        "P-large/60min/2%"
    ]
    assert module.pairs("inline", with_ef=True)[-1] == ("F_lstm", "D_lstm")
    assert module.plant_arms("sizes", with_ef=True)[-3:] == ("E", "F_gru", "F_lstm")


# ------------------------------------------------------------- addendum Phase C: E_g and F_g

ARMS_G = ("arx", "arx2", "C_gru", "C_lstm", "D_gru", "D_lstm", "E_g", "F_g_gru", "F_g_lstm")
G = {"physical": "E_g", "hybrid": "F_g"}
G_CURVES = {
    "E_g": {1: 1.2, 2: 0.85, 4: 0.85, 8: 0.85},
    "E_g_free": {1: 1.7, 2: 1.7, 4: 1.7, 8: 1.7},
    "F_g_gru": {1: 1.5, 2: 1.4, 4: 1.3, 8: 1.2},
    "F_g_lstm": {1: 2.0, 2: 2.0, 4: 2.0, 8: 2.0},
}


def stars_g(**known: int) -> dict[str, int | None]:
    return {label: known.get(label) for label in ARMS_G}


def test_point_three_with_the_calibration_on_the_sizes_alone() -> None:
    """Point 3': the same codes with E_g in the place of E and F_g in the place of F."""
    never = resolved()
    assert reading.which_arm_codes(stars_g(), never, **G)["codes"] == ["M-none"]
    physical = reading.which_arm_codes(stars_g(E_g=2, D_gru=4), never, **G)
    assert physical["codes"] == ["M-phys"] and physical["arms_with_n_star"] == ["D_gru", "E_g"]
    alone = reading.which_arm_codes(stars_g(C_lstm=8), never, **G)
    assert alone["detail"]["M-ml"] == {"C_lstm": "has an n* where E has none"}
    tie = reading.which_arm_codes(stars_g(E_g=2, D_gru=2), resolved(("D_gru", "E_g", 2)), **G)
    assert tie["codes"] == ["M-ml"]
    # the hybrid is F_g: better than E_g and than the fine-tuned network of its core
    wins = resolved(("F_g_gru", "E_g", 2), ("F_g_gru", "D_gru", 2))
    hybrid = reading.which_arm_codes(stars_g(E_g=4, F_g_gru=2), wins, **G)
    assert hybrid["codes"] == ["M-hyb"] and hybrid["detail"]["M-hyb"] == ["F_g_gru"]
    # ... better than E_g alone is not enough, but E_g is then not the arm with the smallest n*
    half = resolved(("F_g_lstm", "E_g", 2))
    assert reading.which_arm_codes(stars_g(E_g=2, F_g_lstm=2), half, **G)["codes"] == ["M-open"]
    # the arms of the design are not asked: a test of E or F is never looked up
    asked: list[tuple[str, str, int]] = []

    def record(candidate: str, reference: str, n: int) -> bool:
        asked.append((candidate, reference, n))
        return reference == "E_g"

    reading.which_arm_codes(stars_g(E_g=2, D_gru=2, F_g_gru=4, C_lstm=8), record, **G)
    assert {reference for _, reference, _ in asked} == {"E_g", "D_gru"}
    assert not {"E", "F_gru", "F_lstm"} & {name for pair in asked for name in pair[:2]}
    with pytest.raises(ValueError, match="only where arm E ran"):
        reading.which_arm_codes(stars(E=1), never, **G)
    ranges: dict[str, tuple[int | None, int | None]] = dict.fromkeys(ARMS_G, (None, None))
    ranges.update(E_g=(4, 4), D_gru=(2, 4))
    assert reading.which_arm(ranges, never, **G)["reading"] == "undecided"
    ranges["D_gru"] = (4, 4)
    assert reading.which_arm(ranges, never, **G)["reading"] == ["M-phys"]


def artifact_efg() -> dict[str, Any]:
    """Arms E_g and F_g for the units of ``artifact()``: E_g meets the threshold from n = 2 on."""
    module = script()
    units: dict[str, Any] = {}
    for cell in CELLS:
        true = PLANTS[cell.split("/")[0]]
        for seed in SEEDS:
            factor = 1.0 + 0.01 * seed
            results: dict[str, Any] = {}
            for task, targets in module.TARGETS.items():
                numbers = module.NUMBERS[task]
                for n in (1, 2, 4, 8):
                    for label in ("E_g", "E_g_free") if task == "sizes" else ("E_g",):
                        results[f"{task}/{label}/n{n}"] = {
                            target: _entry(G_CURVES[label][n] * factor, numbers)
                            for target in targets
                        }
                    for core in ("gru", "lstm"):
                        value = G_CURVES[f"F_g_{core}"][n] * factor
                        results[f"{task}/F_g_{core}/n{n}"] = {
                            **{target: _entry(value, numbers) for target in targets},
                            "training": {"elapsed_s": 5.0 * n},
                        }
            calibration = {
                str(n): {
                    "constants": {name: getattr(true, name) * 1.2 for name in STAR_BOX},
                    # 0.3 and 0.4 away from the constants of E of ``artifact_ef``
                    "unit": [0.1 * seed + 0.3, 0.4, -0.1],
                    "at_bound": [False, seed == 1, False],
                    "cost": 2.0,
                    "cost_by_target": {
                        SIZE_TARGETS[0]: 1.0,
                        SIZE_TARGETS[1]: 0.5,
                        SIZE_TARGETS[2]: 0.5,
                    },
                }
                for n in (1, 2, 4, 8)
            }
            units[f"{cell}_s{seed}"] = {
                "cell": cell,
                "seed": seed,
                "results": results,
                "calibration": calibration,
                "calibrated_on": list(SIZE_TARGETS),
            }
    return {"failed": [], "seeds": SEEDS, "units": units}


def _joined_with_g(module: Any, efg: dict[str, Any], ef: dict[str, Any] | None = None) -> Any:
    training, thresholds = artifact()
    both = module.joined(training, ef or artifact_ef())
    return (
        both,
        module.joined(both, efg, arms="arms E_g and F_g", calibration="calibration_g"),
        thresholds,
    )


def test_the_analysis_with_arms_e_g_and_f_g_reads_point_three_again() -> None:
    module = script()
    ef, efg = artifact_ef(), artifact_efg()
    # in one cell F_g is far better than E_g, D and F; in another E_g never reaches the threshold
    _set_ef(efg, "P-large/15min/1%", "F_g_gru", 0.3)
    _set_ef(efg, "P-large/30min/2%", "E_g", 1.3)
    # in one cell the uncalibrated simulation lies between the seeds of E_g at n = 1
    for unit in ef["units"].values():
        if unit["cell"] == "P-small/15min/1%":
            unit["results"]["sizes/E0/n0"][D50]["2h_true"]["median"] = 1.22
    both, with_g, thresholds = _joined_with_g(module, efg, ef)
    unit = with_g["units"]["P-large/15min/1%_s1"]
    assert set(unit["results"]) > {"sizes/E/n1", "sizes/E_g/n1", "inline/F_g_lstm/n8"}
    assert unit["calibration"]["8"]["unit"] == [0.1, 0.0, -0.1]
    assert unit["calibration_g"]["8"]["unit"] == pytest.approx([0.4, 0.4, -0.1])

    before = module.analyse(both, thresholds, with_ef=True, not_evaluated=[])
    result = module.analyse(with_g, thresholds, with_ef=True, not_evaluated=[], with_g=True)
    assert result["arms_e_g_and_f_g"] and "arms_e_g_and_f_g" not in before

    # what was read without E_g and F_g stays as it is
    for key in ("gate", "growth", "n_star_of_cell", "which_arm", "calibrated_constants"):
        assert result[key] == before[key]
    for key in ("curves", "n_star", "feasibility_seeds_at_or_below_threshold"):
        for cell in CELLS:
            for target, old in before[key][cell].items():
                new = result[key][cell][target]
                if key == "curves":
                    assert all(new[number].items() >= old[number].items() for number in old)
                else:
                    assert new.items() >= old.items()
    assert result["families"].items() >= before["families"].items()
    assert (
        result["training_elapsed_s_median"].items() >= before["training_elapsed_s_median"].items()
    )

    star = result["n_star"]["P-large/15min/2%"][D50]
    assert (star["E_g"]["lower"], star["E_g"]["upper"]) == (2, 2)
    assert star["E_g_free"]["upper"] is None and star["F_g_gru"]["upper"] is None
    assert star["E_g"]["median_over_threshold"]["1"] == pytest.approx(1.2 * 1.03)
    assert "E_g_free" not in result["n_star"]["P-large/15min/2%"][INLINE_TARGETS[0]]
    assert "E_g" in result["n_star"]["P-large/15min/2%"][INLINE_TARGETS[0]]
    feasible = result["feasibility_seeds_at_or_below_threshold"]["P-large/15min/2%"][D50]
    assert feasible["E_g"] == {"1": 0, "2": 5, "4": 5, "8": 5}

    which = result["which_arm_with_e_g"]
    # E_g and the fine-tuned GRU both at n = 2, the GRU resolved worse there
    assert which["P-large/15min/2%"]["reading"] == ["M-phys"]
    assert which["P-large/15min/2%"]["with_upper_ends"]["arms_with_n_star"] == [
        "C_gru",
        "C_lstm",
        "D_gru",
        "E_g",
    ]
    assert which["P-large/15min/1%"]["reading"] == ["M-hyb"]
    assert which["P-large/15min/1%"]["with_upper_ends"]["detail"]["M-hyb"] == ["F_g_gru"]
    assert which["P-large/30min/2%"]["reading"] == ["M-ml"]
    assert set(which["P-large/30min/2%"]["with_upper_ends"]["detail"]["M-ml"]) == {
        "C_gru",
        "C_lstm",
        "D_gru",
    }
    # ARX meets the threshold at n = 1 on P-small, E_g at n = 2, nothing is resolved for a code
    assert which["P-small/15min/1%"]["reading"] == ["M-open"]
    # the original point 3 names E (n* = 1 everywhere) and is not touched
    assert result["which_arm"]["P-large/30min/2%"]["reading"] == ["M-phys"]

    families = result["families"]
    assert len(families) == 2 * 5 + 2 * 4 + 2 * 5
    assert set(families) - set(before["families"]) == {
        f"{candidate}_vs_{reference}"
        for core in ("gru", "lstm")
        for candidate, reference in (
            (f"D_{core}", "E_g"),
            (f"C_{core}", "E_g"),
            (f"F_g_{core}", "E_g"),
            (f"F_g_{core}", f"D_{core}"),
            (f"F_g_{core}", f"F_{core}"),
        )
    }
    assert families["F_g_gru_vs_F_gru"]["P-large/15min/1%"][D50]["1"]["verdict"] == "better"
    assert families["D_gru_vs_E_g"]["P-large/15min/2%"][D50]["2"]["verdict"] == "worse"
    assert set(families["F_g_gru_vs_E_g"]["P-large/15min/1%"]) == {*SIZE_TARGETS, *INLINE_TARGETS}
    counted = result["families_on_the_read_target"]["F_g_lstm_vs_E_g"]
    assert counted["tests"] == 12 * 4 and counted["tested"] == 12 * 4
    assert counted["better"] + counted["worse"] + counted["unresolved"] == 12 * 4
    assert counted["worse"] >= 11 * 4  # 2.0 against at most 1.3

    cells = result["cells_with_n_star"]
    assert cells["E_g"] == {
        "cells": 12,
        "with_n_star": 11,
        "with_n_star_at_most_2": 11,
        "with_n_star_lower_end": 11,
        "with_n_star_at_most_2_lower_end": 11,
    }
    assert (cells["F_g_gru"]["with_n_star"], cells["F_g_lstm"]["with_n_star"]) == (1, 0)
    assert (cells["E"]["with_n_star"], cells["arx"]["with_n_star"]) == (12, 6)
    assert (cells["C_gru"]["with_n_star"], cells["C_gru"]["with_n_star_at_most_2"]) == (12, 0)

    one = result["one_plant_run_against_e0"]
    assert one["P-large/15min/2%"]["E0_median_over_threshold"] == pytest.approx(4.0 * 1.03)
    assert one["P-large/15min/2%"]["E_g"] == {
        "median_over_threshold_at_n1": pytest.approx(1.2 * 1.03),
        "seeds_above_E0": 0,
        "seeds": 5,
    }
    # E0 at 1.22: E_g at n = 1 (1.2 times 1.01 to 1.05) lies above it in four seeds, E in none
    assert one["P-small/15min/1%"]["E0_median_over_threshold"] == pytest.approx(1.22)
    assert one["P-small/15min/1%"]["E_g"]["seeds_above_E0"] == 4
    assert one["P-small/15min/1%"]["E"]["seeds_above_E0"] == 0
    assert one["P-small/15min/1%"]["E"]["median_over_threshold_at_n1"] == pytest.approx(0.8 * 1.03)

    constants = result["calibrated_constants_e_g"]["P-large/30min/1%"]["8"]
    assert constants["overspray"]["median"] == pytest.approx(0.15 * 1.2)
    assert constants["overspray"]["seeds_at_a_bound"] == 0
    assert constants["elutriation_share_per_s"]["seeds_at_a_bound"] == 1
    assert constants["share_of_cost"] == {
        SIZE_TARGETS[0]: 0.5,
        SIZE_TARGETS[1]: 0.25,
        SIZE_TARGETS[2]: 0.25,
    }
    distance = result["distance_of_e_g_from_e"]["P-small/60min/2%"]["4"]
    assert distance == {
        "median": pytest.approx(0.5),
        "min": pytest.approx(0.5),
        "max": pytest.approx(0.5),
    }
    assert result["training_elapsed_s_median"]["inline/F_g_lstm"]["4"] == 20.0
    # without a reading: the n* of a cell with E_g and F_g added, and the growth it would give
    with_them = result["without_a_reading_n_star_of_cell_with_e_g_and_f_g"]
    assert with_them["P-large/15min/1%"] == [1, 1] and result["n_star_of_cell"] == with_them
    assert result["without_a_reading_growth_with_e_g_and_f_g"]["reading"] == "G0"

    # where the check of the surface failed neither E nor E_g is read
    partly = module.analyse(with_g, thresholds, with_ef=True, not_evaluated=["60min"], with_g=True)
    assert partly["which_arm_with_e_g"]["P-large/60min/1%"] == {"reading": "E not evaluated"}
    assert partly["cells_with_n_star"]["E_g"]["cells"] == 8
    assert partly["cells_with_n_star"]["D_gru"]["cells"] == 12
    assert partly["without_a_reading_n_star_of_cell_with_e_g_and_f_g"]["P-large/60min/1%"] == [2, 2]
    with pytest.raises(SystemExit, match="together with arms E and F"):
        module.analyse(with_g, thresholds, with_g=True)


def test_the_artifact_of_e_g_must_fit_and_the_check_unit_is_reported() -> None:
    module = script()
    efg = artifact_efg()
    both, with_g, _ = _joined_with_g(module, efg)
    with pytest.raises(SystemExit, match="failed units"):
        module.joined(both, {**efg, "failed": ["x"]}, arms="arms E_g and F_g")
    with pytest.raises(SystemExit, match="seeds of arms E_g and F_g"):
        module.joined(both, {**efg, "seeds": [1]}, arms="arms E_g and F_g")
    with pytest.raises(SystemExit, match="share results"):
        module.joined(with_g, efg, arms="arms E_g and F_g", calibration="calibration_g")
    surface = {
        "calibrations": {label: {"unit": [0.1, 0.0, -0.1]} for label in ("15min", "30min")},
    }
    reported = module.check_unit_of_e_g(with_g, surface)
    assert set(reported) == {"15min", "30min"}
    entry = reported["30min"]
    assert (entry["cell"], entry["seed"], entry["n"]) == ("P-large/30min/2%", 1, 8)
    assert entry["unit_at_which_the_surface_was_checked"] == [0.1, 0.0, -0.1]
    assert entry["unit_of_E_g"] == pytest.approx([0.4, 0.4, -0.1])
    assert entry["E_g_at_bound"] == [False, True, False]
    assert entry["distance"] == pytest.approx(0.5)
    assert entry["largest_difference_in_one_constant"] == pytest.approx(0.4)
    assert module.pairs_g()[:5] == (
        ("D_gru", "E_g"),
        ("C_gru", "E_g"),
        ("F_g_gru", "E_g"),
        ("F_g_gru", "D_gru"),
        ("F_g_gru", "F_gru"),
    )
    assert module.G_ARMS == ("E_g", "F_g_gru", "F_g_lstm")
