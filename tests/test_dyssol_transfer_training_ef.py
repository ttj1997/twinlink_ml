"""Transfer study: the stages of arms E and F on synthetic runs (no Dyssol, one or two epochs)."""

from __future__ import annotations

import json

import numpy as np
import pytest

pytest.importorskip("torch")

from test_dyssol_transfer_surface import star_grid
from test_dyssol_transfer_training import MEMBERS, driver, study  # noqa: F401
from twinlink_ml.dyssol_dynamic.spray_transfer import star_points
from twinlink_ml.dyssol_dynamic.transfer_plant import INLINE_TARGETS, SIZE_TARGETS
from twinlink_ml.dyssol_dynamic.transfer_surface import to_unit

DESIGNS = {
    "design_v1": ("main", ("p_large_calibration", "p_large_test")),
    "design_pp_v1": ("pp", ("pp_tuning", "pp_check")),
}


def write_designs(tmp_path) -> None:
    """Folders of the two star designs; the plant of the fixture is the centre of the box."""
    for name, (plants, pools) in DESIGNS.items():
        folder = tmp_path / name
        folder.mkdir()
        for pool, role in zip(pools, ("calibration", "test"), strict=True):
            form = "training" if role == "calibration" else "slow"
            for seed in MEMBERS[pool]:
                for point, constants in star_points().items():
                    run = folder / f"star_{role}_{seed}_{point}"
                    run.mkdir()
                    np.savez_compressed(
                        run / "grid_1s.npz", **star_grid(seed, form, to_unit(constants))
                    )
        summary = {"dry_seconds": None, "failed": [], "plants": plants, "data_folder": "data_v1"}
        (folder / "design_members.json").write_text(json.dumps(summary), encoding="utf-8")


def test_tuning_and_training_of_arms_e_and_f_of_one_unit_each(study) -> None:  # noqa: F811
    module, tmp_path = study
    write_designs(tmp_path)
    assert module.load_design("design_v1", "data_v1", "main") == tmp_path / "design_v1"
    with pytest.raises(SystemExit, match="not the star design on the plans of 'pp'"):
        module.load_design("design_v1", "data_v1", "pp")
    with pytest.raises(SystemExit, match="belongs to the data folder"):
        module.load_design("design_pp_v1", "other", "pp")

    config = module._WORKER["config"]
    config["precheck"] = {
        "thresholds": {
            module.cell_key(plant, interval, error): {
                "product_solids_kg_per_s": {"threshold": 2.0e-6 if plant == "P-small" else 3.0e-6}
            }
            for plant in module.MAIN_PLANTS
            for interval in (900.0, 1800.0, 3600.0)
            for error in (0.01, 0.02)
        }
    }
    config["tuning_f"] = {"n": 2, "seeds": [1], "grid": {"epochs_f": [2, 1]}, "selected": None}
    assert module.product_scale(config, "P-large", 900.0, 0.01) == 3.0e-6
    assert module.product_scale(config, "P-small", 3600.0, 0.02) == 2.0e-6
    # the pilot plant has no thresholds: the median over the twelve cells
    assert module.product_scale(config, "PP", 900.0, 0.01) == pytest.approx(2.5e-6)

    summary = module._WORKER["data"][1]
    surfaces = module.plan_surfaces(tmp_path / "design_v1", summary, "P-large")
    assert set(surfaces) == {
        "p_large_calibration_5000",
        "p_large_calibration_5001",
        "p_large_test_6000",
        "p_large_test_6001",
    }
    # the two main plants share their plans and so their surfaces
    small = module.plan_surfaces(tmp_path / "design_v1", summary, "P-small")
    assert small["p_small_test_6001"] is surfaces["p_large_test_6001"]

    folder = tmp_path / "units"
    tuned = module._tuning_f("key", folder, str(tmp_path / "design_pp_v1"), 900.0, 0.01, 1)
    assert tuned["cell"] == "PP/15min/1%" and tuned["n"] == 2
    assert tuned["check_runs"] == ["pp_check_8000", "pp_check_8001"]
    assert tuned["product_scale"] == pytest.approx(2.5e-6)
    assert tuned["calibration"]["unit"] == pytest.approx([0.0, 0.0, 0.0], abs=0.05)
    assert set(tuned["arm_e"]) == {"sizes/E", "sizes/E_free", "inline/E"}
    assert set(tuned["results"]) == {
        f"{task}/F_{core}/e{epochs}"
        for task in ("sizes", "inline")
        for core in ("gru", "lstm")
        for epochs in (1, 2)
    }
    assert set(tuned["repeated"]) == set(tuned["results"])
    assert tuned["results"]["sizes/F_gru/e2"]["training"]["epochs"] == dict.fromkeys(
        SIZE_TARGETS, 2
    )
    chosen = module.select_f({"key": tuned}, config["tuning_f"]["grid"])
    assert set(chosen["selected"]) == {"sizes/gru", "sizes/lstm", "inline/gru", "inline/lstm"}
    assert set(chosen["scores"]["inline/F_lstm"]) == {"e1", "e2"}
    assert all(entry["epochs_f"] in (1, 2) for entry in chosen["selected"].values())

    # training: needs the selected epochs unless it is a dry run
    with pytest.raises(SystemExit, match=r"tuning_f\.selected"):
        module.selected_epochs_f(config, False)
    assert module.selected_epochs_f(config, True)[("sizes", "gru")] == 1
    config["tuning_f"]["selected"] = {key: {"epochs_f": 2} for key in chosen["selected"]}
    assert module.selected_epochs_f(config, False)[("inline", "lstm")] == 2
    assert module.selected_epochs_f(config, True)[("inline", "lstm")] == 1
    record = module._training_ef(
        "key", folder, str(tmp_path / "design_v1"), "P-large", 900.0, 0.01, 1
    )
    assert record["cell"] == "P-large/15min/1%" and record["plant"] == "P-large"
    assert record["test_runs"] == ["p_large_test_6000", "p_large_test_6001"]
    assert {key.split("/")[1] for key in record["results"]} == {
        "E",
        "E_free",
        "E0",
        "E0_free",
        "F_gru",
        "F_lstm",
    }
    assert {key.split("/")[2] for key in record["results"]} == {"n0", "n1"}
    assert record["calibration"]["1"]["unit"] == pytest.approx([0.0, 0.0, 0.0], abs=0.05)
    assert record["product_scale"] == 3.0e-6 and record["epochs_f"]["sizes/gru"] == 2
    d50 = record["results"]["sizes/F_lstm/n1"]["bed_d50_m"]["2h_true"]
    assert len(d50["runs"]) == 2 and d50["median"] > 0
    inline = record["results"]["inline/E/n1"]
    assert all(inline[name]["true"]["median"] >= 0 for name in INLINE_TARGETS)


def test_the_epochs_of_arm_f_are_the_cheapest_within_the_noise_of_the_lowest_score() -> None:
    module = driver()
    grid = {"epochs_f": [200, 50]}

    def record(e50: float, e200: float, r50: float | None = None) -> dict:
        def fits(a: float, b: float) -> dict:
            out = {}
            for core in ("gru", "lstm"):
                out[f"sizes/F_{core}/e50"] = {"bed_d50_m": {"2h_true": {"median": a}}}
                out[f"sizes/F_{core}/e200"] = {"bed_d50_m": {"2h_true": {"median": b}}}
                for label in ("e50", "e200"):
                    out[f"inline/F_{core}/{label}"] = {
                        name: {"true": {"median": 2.0}} for name in INLINE_TARGETS
                    }
            return out

        sticks = {"bed_d50_m": {"persistence": [10.0, 10.0]}}
        sticks.update({name: {"persistence": [4.0, 4.0]} for name in INLINE_TARGETS})
        return {
            "cell": "PP/15min/1%",
            "yardsticks": sticks,
            "results": fits(e50, e200),
            "repeated": fits(e50 if r50 is None else r50, e200),
        }

    better = module.select_f({"a": record(3.0, 2.0)}, grid)
    assert better["scores"]["sizes/F_gru"] == pytest.approx({"e50": 0.3, "e200": 0.2})
    assert better["selected"]["sizes/gru"] == {"epochs_f": 200}
    # equal scores: the cheaper one
    assert better["selected"]["inline/lstm"] == {"epochs_f": 50}
    assert better["choice"]["inline/F_lstm"]["within_noise_of_lowest"] == ["e50", "e200"]
    # a difference within the reproduction noise: the cheaper one
    equal = module.select_f({"a": record(3.0, 2.0, r50=1.9)}, grid)
    assert equal["score_noise"]["sizes/F_lstm"]["e50"] == pytest.approx(0.11)
    assert equal["selected"]["sizes/lstm"] == {"epochs_f": 50}


def test_a_replaced_run_of_the_star_design_gives_the_surface_of_its_plan(study) -> None:  # noqa: F811
    module, tmp_path = study
    write_designs(tmp_path)
    summary = module._WORKER["data"][1]
    nominal = module.plan_surfaces(tmp_path / "design_v1", summary, "P-large")
    # the same design, but the centre of one test plan failed twice and was computed beside it
    folder = tmp_path / "design_r"
    folder.mkdir()
    failed = "star_test_6000_centre"
    moved = (0.0, -0.02, 0.0)
    for pool, role in zip(DESIGNS["design_v1"][1], ("calibration", "test"), strict=True):
        form = "training" if role == "calibration" else "slow"
        for seed in MEMBERS[pool]:
            for point, constants in star_points().items():
                name = f"star_{role}_{seed}_{point}"
                unit = moved if name == failed else to_unit(constants)
                run = folder / (f"{name}_r4" if name == failed else name)
                run.mkdir()
                np.savez_compressed(run / "grid_1s.npz", **star_grid(seed, form, unit))
    members = {"dry_seconds": None, "failed": [failed], "plants": "main", "data_folder": "data_v1"}
    (folder / "design_members.json").write_text(json.dumps(members), encoding="utf-8")
    with pytest.raises(SystemExit, match="have no replacement"):
        module.load_design("design_r", "data_v1", "main")
    replaced = {failed: {"run": f"{failed}_r4", "unit": list(moved), "candidate": 4}}
    (folder / module.REPLACEMENTS_FILE).write_text(
        json.dumps({"replaced": replaced, "not_replaced": []}), encoding="utf-8"
    )
    assert module.load_design("design_r", "data_v1", "main") == folder
    assert module.design_replacements(folder) == replaced
    surfaces = module.plan_surfaces(folder, summary, "P-large")
    for run, surface in surfaces.items():
        for part, reference in (
            (surface.sizes, nominal[run].sizes),
            (surface.inline, nominal[run].inline),
        ):
            for x in ((0.0, 0.0, 0.0), (0.4, -0.3, 0.6)):
                assert part.at(x) == pytest.approx(reference.at(x), rel=1e-9)


def test_training_of_arms_e_g_and_f_g_of_one_unit(study) -> None:  # noqa: F811
    """Stage ``training-efg`` of the addendum Phase C: the unit of ``training-ef``, other arms."""
    module, tmp_path = study
    write_designs(tmp_path)
    config = module._WORKER["config"]
    config["precheck"] = {
        "thresholds": {
            module.cell_key(plant, interval, error): {
                "product_solids_kg_per_s": {"threshold": 3.0e-6}
            }
            for plant in module.MAIN_PLANTS
            for interval in (900.0, 1800.0, 3600.0)
            for error in (0.01, 0.02)
        }
    }
    selected = {
        f"{task}/{core}": {"epochs_f": 2}
        for task in ("sizes", "inline")
        for core in ("gru", "lstm")
    }
    config["tuning_f"] = {"n": 2, "seeds": [1], "grid": {"epochs_f": [2, 1]}, "selected": selected}
    folder = tmp_path / "units"
    arguments = (str(tmp_path / "design_v1"), "P-large", 900.0, 0.01, 1)
    record = module._training_efg("key", folder, *arguments)
    assert record["cell"] == "P-large/15min/1%" and record["plant"] == "P-large"
    assert record["test_runs"] == ["p_large_test_6000", "p_large_test_6001"]
    assert {key.split("/")[1] for key in record["results"]} == {
        "E_g",
        "E_g_free",
        "F_g_gru",
        "F_g_lstm",
    }
    assert {key.split("/")[2] for key in record["results"]} == {"n1"}
    assert record["calibrated_on"] == list(SIZE_TARGETS)
    assert set(record["calibration"]["1"]["cost_by_target"]) == set(SIZE_TARGETS)
    # the epochs are those of arm F
    assert record["epochs_f"] == dict.fromkeys(selected, 2)
    trained = record["results"]["inline/F_g_lstm/n1"]["training"]["epochs"]
    assert trained == dict.fromkeys(INLINE_TARGETS, 2)
    # the same unit of the stage of arms E and F: the same runs, the other calibration
    design = module._training_ef("key", folder, *arguments)
    assert design["plant_runs"] == record["plant_runs"] and design["seed"] == record["seed"]
    assert design["calibrated_on"] == [*SIZE_TARGETS, *INLINE_TARGETS]
    assert not set(design["results"]) & set(record["results"])
