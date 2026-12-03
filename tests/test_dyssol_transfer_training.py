"""Transfer study: units of the training stages on synthetic runs (no Dyssol, one epoch)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

pytest.importorskip("torch")

from test_dyssol_transfer_data import grid_1s
from twinlink_ml.dyssol_dynamic import transfer_arms as arms
from twinlink_ml.dyssol_dynamic.transfer_plant import INLINE_TARGETS, SIZE_TARGETS

ROOT = Path(__file__).resolve().parents[1]
MEMBERS = {
    "s_training": [1000, 1001],
    "s_validation": [4000],
    "p_small_calibration": [5000, 5001],
    "p_large_calibration": [5000, 5001],
    "p_small_test": [6000, 6001],
    "p_large_test": [6000, 6001],
    "pp_tuning": [7000, 7001],
    "pp_check": [8000, 8001],
}
SETTINGS = {
    "duration_s": 28800.0,
    "class_width_m": 2.5e-5,
    "test_form": "slow",
    "wall_limit_s": 3600.0,
}
GRID = {
    "epochs_c": [1, 2],
    "epochs_d": [1],
    "learning_rate_d": [1.0e-3],
    "adapt_d": ["all", "head"],
}


def driver():
    name = "_under_test_run_dyssol_sprgran_transfer_training"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            name, ROOT / "scripts" / "run_dyssol_sprgran_transfer_training.py"
        )
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


@pytest.fixture
def study(tmp_path, monkeypatch):
    """A data folder with synthetic grids and the worker state of a dry run."""
    module = driver()
    data = tmp_path / "data_v1"
    data.mkdir()
    for pool, seeds in MEMBERS.items():
        form = "slow" if pool.endswith(("test", "check")) else "training"
        for seed in seeds:
            folder = data / f"{pool}_{seed}"
            folder.mkdir()
            np.savez_compressed(folder / "grid_1s.npz", **grid_1s(seed, form))
    summary = {"settings": SETTINGS, "members": MEMBERS, "replaced": {}, "dry_seconds": None}
    (data / "data_members.json").write_text(json.dumps(summary), encoding="utf-8")
    monkeypatch.setattr(module, "runs_dir", lambda: tmp_path)
    module._WORKER.clear()
    module._WORKER.update(
        data=module.load_members("data_v1"),
        settings=arms.TrainingSettings(max_epochs=1, patience=1, device="cpu"),
        dry=False,
        config={"tuning": {"n": 2, "seeds": [1], "grid": GRID, "selected": None}},
        sizes=(1,),
    )
    yield module, tmp_path
    module._WORKER.clear()


def test_the_units_of_the_three_stages() -> None:
    module = driver()
    pretrain = module.pretrain_units()
    # 2 variants, the sizes and the inline targets at 3 intervals, 2 networks, 5 seeds
    assert len(pretrain) == 120
    assert pretrain["R_sizes1800_lstm_s3"] == ("R", "sizes", 1800.0, "lstm", 3)
    assert pretrain["plain_inline900_gru_s1"] == ("plain", "inline", 900.0, "gru", 1)
    seeds = yaml.safe_load(module.CONFIG.read_text(encoding="utf-8"))["tuning"]["seeds"]
    assert seeds == [1, 2, 3]
    tuning = module.tuning_units(seeds)
    assert len(tuning) == 18 and tuning["PP_60min_2pct_s3"] == (3600.0, 0.02, 3)
    training = module.training_units()
    assert len(training) == 60
    assert training["P-small_15min_1pct_s1"] == ("P-small", 900.0, 0.01, 1)
    assert module.cell_key("P-large", 1800.0, 0.02) == "P-large/30min/2%"
    entries = module.candidates(
        {"epochs_c": [50, 200], "epochs_d": [20, 100], "learning_rate_d": [1e-3, 1e-4],
         "adapt_d": ["all", "head"]}
    )  # fmt: skip
    assert list(entries["C"]) == ["e50", "e200"] and len(entries["D"]) == 8
    assert entries["D"]["e100_lr0.0001_head"] == arms.TuningSettings(1, 100, 1e-4, "head")
    # the cheapest first: fewer epochs, then the head only; the learning rate in grid order
    assert module.by_cost("C", {"e200": entries["C"]["e200"], "e50": entries["C"]["e50"]}) == [
        "e50",
        "e200",
    ]
    assert module.by_cost("D", entries["D"]) == [
        "e20_lr0.001_head",
        "e20_lr0.0001_head",
        "e20_lr0.001_all",
        "e20_lr0.0001_all",
        "e100_lr0.001_head",
        "e100_lr0.0001_head",
        "e100_lr0.001_all",
        "e100_lr0.0001_all",
    ]


def test_the_folder_of_a_dry_data_run_is_refused(study) -> None:
    module, tmp_path = study
    summary = json.loads((tmp_path / "data_v1" / "data_members.json").read_text(encoding="utf-8"))
    (tmp_path / "data_v1" / "data_members.json").write_text(
        json.dumps({**summary, "dry_seconds": 150.0}), encoding="utf-8"
    )
    with pytest.raises(SystemExit, match="dry run"):
        module.load_members("data_v1")


def test_pretraining_tuning_and_training_of_one_unit_each(study) -> None:
    module, tmp_path = study
    folder = tmp_path / "pretrain_v1" / "units"
    folder.mkdir(parents=True)
    for key, unit in module.pretrain_units(seeds=(1,)).items():
        if unit[2] == 900.0:
            record = module._pretrain(key, folder, *unit)
            assert (folder / f"{key}.pt").exists() and record["elapsed_s"] > 0
    assert record["task"] == "inline" and record["loss_steps"] is None
    assert record["variant"] == "R" and record["interval_s"] == 900.0
    sizes = module._pretrain("again", folder, "plain", "sizes", 900.0, "gru", 1)
    assert sizes["loss_steps"] == tuple(range(36, 289, 36))
    assert sizes["epochs"] == dict.fromkeys(SIZE_TARGETS, 1)

    # tuning: every candidate of the grid for both arms and both tasks, each with its repetition
    tuned = module._tuning("key", folder, str(folder), 900.0, 0.01, 1)
    assert tuned["cell"] == "PP/15min/1%" and tuned["n"] == 2
    assert tuned["check_runs"] == ["pp_check_8000", "pp_check_8001"]
    assert set(tuned["results"]) == {
        f"{task}/{arm}_{core}/{label}"
        for task in ("sizes", "inline")
        for core in ("gru", "lstm")
        for arm, labels in (("C", ("e1", "e2")), ("D", ("e1_lr0.001_all", "e1_lr0.001_head")))
        for label in labels
    }
    assert set(tuned["repeated"]) == set(tuned["results"])
    name = "sizes/D_gru/e1_lr0.001_all"
    first = tuned["results"][name]["bed_d50_m"]["2h_true"]["median"]
    assert tuned["repeated"][name]["bed_d50_m"]["2h_true"]["median"] == pytest.approx(
        first, rel=1e-3
    )
    chosen = module.select({"key": tuned}, GRID)
    assert set(chosen["selected"]) == {"sizes/gru", "sizes/lstm", "inline/gru", "inline/lstm"}
    assert set(chosen["scores"]["sizes/C_gru"]) == {"e1", "e2"}
    assert set(chosen["score_noise"]["sizes/D_lstm"]) == {"e1_lr0.001_all", "e1_lr0.001_head"}
    assert chosen["choice"]["sizes/C_gru"]["selected"] in ("e1", "e2")
    for entry in chosen["selected"].values():
        assert entry["epochs_c"] in (1, 2) and entry["adapt_d"] in ("all", "head")
        arms.TuningSettings(**entry)

    # training: needs the selected settings unless it is a dry run
    with pytest.raises(SystemExit, match="tuning.selected"):
        module.selected_tuning(module._WORKER["config"], False)
    module._WORKER["config"]["tuning"]["selected"] = chosen["selected"]
    assert module.selected_tuning(module._WORKER["config"], True)[("sizes", "gru")].epochs_c == 1
    record = module._training("key", folder, str(folder), "P-large", 900.0, 0.01, 1)
    assert record["cell"] == "P-large/15min/1%" and record["plant"] == "P-large"
    assert record["test_runs"] == ["p_large_test_6000", "p_large_test_6001"]
    labels = {key.split("/")[1] for key in record["results"]}
    assert labels == {
        "arx",
        "arx2",
        *(f"{arm}_{core}" for arm in "BCDR" for core in ("gru", "lstm")),
    }
    assert "inline/arx2/n1" not in record["results"] and "sizes/arx2/n1" in record["results"]
    assert {key.split("/")[2] for key in record["results"]} == {"n0", "n1"}
    d50 = record["results"]["sizes/D_gru/n1"]["bed_d50_m"]["2h_true"]
    assert len(d50["runs"]) == 2 and d50["median"] > 0
    assert set(record["yardsticks"]) == {*SIZE_TARGETS, *INLINE_TARGETS}


def test_the_selection_takes_the_cheapest_within_the_noise_of_the_lowest_score() -> None:
    module = driver()
    grid = {"epochs_c": [50, 200], "epochs_d": [20], "learning_rate_d": [1e-3], "adapt_d": ["all"]}

    def record(cell: str, c50: float, c200: float, r50: float | None = None) -> dict:
        def fits(e50: float, e200: float) -> dict:
            sizes = {"bed_d50_m": {"2h_true": {"median": 1.0}}}
            out = {}
            for core in ("gru", "lstm"):
                out[f"sizes/C_{core}/e50"] = {"bed_d50_m": {"2h_true": {"median": e50}}}
                out[f"sizes/C_{core}/e200"] = {"bed_d50_m": {"2h_true": {"median": e200}}}
                out[f"sizes/D_{core}/e20_lr0.001_all"] = sizes
                for label in ("C_{}/e50", "C_{}/e200", "D_{}/e20_lr0.001_all"):
                    out[f"inline/{label.format(core)}"] = {
                        name: {"true": {"median": 2.0}} for name in INLINE_TARGETS
                    }
            return out

        sticks = {"bed_d50_m": {"persistence": [10.0, 10.0]}}
        sticks.update({name: {"persistence": [4.0, 4.0]} for name in INLINE_TARGETS})
        return {
            "cell": cell,
            "yardsticks": sticks,
            "results": fits(c50, c200),
            "repeated": fits(c50 if r50 is None else r50, c200),
        }

    records = {
        "a1": record("PP/15min/1%", 2.0, 3.0),
        "a2": record("PP/15min/1%", 4.0, 3.0),
        "a3": record("PP/15min/1%", 6.0, 3.0),
        "b1": record("PP/30min/1%", 1.0, 3.0),
    }
    chosen = module.select(records, grid)
    # e50: mean of the medians 0.4 and 0.1; e200: 0.3 in both cells
    assert chosen["scores"]["sizes/C_gru"] == pytest.approx({"e50": 0.25, "e200": 0.3})
    assert chosen["score_noise"]["sizes/C_gru"] == {"e50": 0.0, "e200": 0.0}
    assert chosen["selected"]["sizes/gru"]["epochs_c"] == 50
    # equal scores of the inline candidates: the cheaper one
    assert chosen["scores"]["inline/C_lstm"] == pytest.approx({"e50": 0.5, "e200": 0.5})
    assert chosen["selected"]["inline/lstm"]["epochs_c"] == 50
    assert chosen["choice"]["inline/C_lstm"]["within_noise_of_lowest"] == ["e50", "e200"]

    # the longer training is better by 0.1 and reproduces exactly: it is taken
    better = module.select({"a": record("PP/15min/1%", 3.0, 2.0)}, grid)
    assert better["choice"]["sizes/C_gru"] == {
        "lowest": "e200",
        "within_noise_of_lowest": ["e200"],
        "selected": "e200",
    }
    assert better["selected"]["sizes/gru"]["epochs_c"] == 200
    # ... also if the cheaper one reproduces to 0.06 only
    still = module.select({"a": record("PP/15min/1%", 3.0, 2.0, r50=2.4)}, grid)
    assert still["score_noise"]["sizes/C_gru"]["e50"] == pytest.approx(0.06)
    assert still["selected"]["sizes/gru"]["epochs_c"] == 200
    # ... but not if the difference lies within the reproduction noise: the cheaper setting
    equal = module.select({"a": record("PP/15min/1%", 3.0, 2.0, r50=1.9)}, grid)
    assert equal["choice"]["sizes/C_gru"] == {
        "lowest": "e200",
        "within_noise_of_lowest": ["e50", "e200"],
        "selected": "e50",
    }
    assert equal["selected"]["sizes/lstm"]["epochs_c"] == 50
