"""The comparison of the reproduction check of Befund 136 (no fit, no data)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]


def script():
    name = "_under_test_check_dyssol_dynamic_lc_reproduction"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            name, ROOT / "scripts" / "verify" / "check_dyssol_dynamic_lc_reproduction.py"
        )
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def test_records_are_compared_leaf_by_leaf() -> None:
    module = script()
    old = {"metrics": {"excited": {"h36": [1.0, 2.0]}, "constant": {"h1": 0.5}}, "digest": "ab"}
    same = module.compare(old, {"digest": "ab", "metrics": old["metrics"]})
    assert same == {
        "leaves": 4,
        "not_compared": 0,
        "differing": 0,
        "first_differing": [],
        "largest_relative_deviation": 0.0,
        "identical": True,
    }
    new = {
        "metrics": {"excited": {"h36": [1.0, 2.0 + 2e-9]}, "constant": {"h1": 0.5}},
        "digest": "ab",
    }
    off = module.compare(new, old)
    assert not off["identical"] and off["differing"] == 1
    assert off["first_differing"] == ["metrics/excited/h36[1]"]
    assert off["largest_relative_deviation"] == pytest.approx(1e-9, rel=1e-3)
    # a leaf that is missing or not a number has no relative deviation
    gone = module.compare({"digest": "cd", "metrics": old["metrics"]}, old)
    assert gone["differing"] == 1 and gone["largest_relative_deviation"] is None


def test_stopwatch_readings_are_left_out_and_counted() -> None:
    module = script()
    old = {"metrics": {"excited": {"h1": 0.5, "inference_us_per_window": 3.4}}, "digest": "ab"}
    new = {"metrics": {"excited": {"h1": 0.5, "inference_us_per_window": 2.1}}, "digest": "ab"}
    assert not module.compare(new, old)["identical"]
    result = module.compare(new, old, skip=module.TIMINGS)
    assert result["identical"] and result["leaves"] == 2 and result["not_compared"] == 1
    # only the stopwatch reading is left out, not a number next to it
    new["metrics"]["excited"]["h1"] = 0.6
    result = module.compare(new, old, skip=module.TIMINGS)
    assert not result["identical"] and result["first_differing"] == ["metrics/excited/h1"]


def test_the_cells_of_the_check_exist_in_the_study() -> None:
    module = script()
    cell = module.parse_cell("lstm_V_n16_s1")
    assert (cell.model, cell.arm, cell.n_train, cell.seed) == ("lstm", "V", 16, 1)
    assert cell.key == "lstm_V_n16_s1"
    for key in module.DEFAULT_CELLS:
        assert module.parse_cell(key).key == key
    assert len(module.DEFAULT_CELLS) == 21
