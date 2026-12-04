"""Transfer study: the pre-check stage of the driver on synthetic grids (no Dyssol, no fit)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from twinlink_ml.dyssol_dynamic.transfer_plant import (
    INLINE_HORIZON_STEPS,
    INLINE_TARGETS,
    SIZE_TARGETS,
    inline_error,
    inline_origins,
)

ROOT = Path(__file__).resolve().parents[1]
HOURS = 6
MEMBERS = {"p_small_test": [6000, 6001], "p_large_test": [6000, 6001], "s_validation": [4000]}


def driver():
    name = "_under_test_run_dyssol_sprgran_transfer"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            name, ROOT / "scripts" / "run_dyssol_sprgran_transfer.py"
        )
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def write_run(
    out: Path, name: str, rate_um_per_h: float, phase: float, changed: dict | None = None
) -> None:
    """Grids of a run whose sizes grow linearly and whose inline signals move slowly."""
    time = np.arange(HOURS * 3600 + 1, dtype=float)
    growth = rate_um_per_h * 1e-6 / 3600.0 * time
    signals = {
        "bed_d10_m": 334e-6 + growth,
        "bed_d50_m": 400e-6 + growth,
        "bed_d90_m": 466e-6 + growth,
        "exhaust_temperature_kelvin": 330.0 + 5.0 * np.sin(time / 900.0 + phase),
        "exhaust_humidity_kg_per_kg": 0.02 + 0.004 * np.sin(time / 1500.0 + phase),
        "product_solids_kg_per_s": 1.0e-4 + 2.0e-5 * np.sin(time / 1200.0 + phase),
        "gas_temperature_kelvin": 350.0 + 0.0 * time,
        "gas_mass_flow_kg_per_s": 0.03 + 0.0 * time,
        "spray_rate_kg_per_s": 4.0e-4 + 0.0 * time,
    }
    signals.update(changed or {})
    folder = out / name
    folder.mkdir()
    np.savez_compressed(folder / "grid_1s.npz", time_s=time, **signals)
    np.savez_compressed(
        folder / "grid_25s.npz", time_s=time[::25], **{k: v[::25] for k, v in signals.items()}
    )


@pytest.fixture
def data_folder(tmp_path) -> Path:
    for pool, seeds in MEMBERS.items():
        rate = 30.0 if pool == "p_large_test" else 38.0
        for seed in seeds:
            write_run(tmp_path, f"{pool}_{seed}", rate, phase=0.001 * seed)
    return tmp_path


def test_the_precheck_gives_thresholds_for_the_twelve_cells(data_folder) -> None:
    module = driver()
    result = module.precheck(data_folder, MEMBERS)
    cells = result["thresholds"]
    assert len(cells) == 12
    assert set(cells) == {
        f"{plant}/{minutes}min/{error}%"
        for plant in ("P-small", "P-large")
        for minutes in (15, 30, 60)
        for error in (1, 2)
    }
    for targets in cells.values():
        assert set(targets) == {*SIZE_TARGETS, *INLINE_TARGETS}
    small, large = cells["P-small/30min/2%"]["bed_d50_m"], cells["P-large/30min/2%"]["bed_d50_m"]
    # growth of 38 and 30 um/h: 76 and 60 um over the horizon
    assert small["change_rms"] == pytest.approx(76e-6) and large["change_rms"] == pytest.approx(
        60e-6
    )
    assert small["floor"] < small["threshold"] < small["persistence"]
    # half the sampling error: half the floor, a lower threshold
    low = cells["P-small/30min/1%"]["bed_d50_m"]
    assert (
        low["floor"] == pytest.approx(0.5 * small["floor"])
        and low["threshold"] < small["threshold"]
    )
    # the inline targets do not depend on the sampling of the sizes
    for name in INLINE_TARGETS:
        assert cells["P-small/15min/1%"][name] == cells["P-small/60min/2%"][name]
    assert result["study_stops"] is False and len(result["cells_in_which_the_median_is_read"]) == 12
    change = result["size_change"]["P-small/60min"]["bed_d50_m"]
    assert change["between_samples_mean_m"] == pytest.approx(38e-6)
    assert change["over_2_h_mean_m"] == pytest.approx(76e-6)
    assert change["between_samples_sd_m"] == pytest.approx(0.0, abs=1e-12)
    spread = result["pool_spread"]
    assert set(spread) == set(MEMBERS)
    assert spread["s_validation"]["exhaust_temperature_kelvin"]["max"] == pytest.approx(
        335.0, abs=0.01
    )
    assert spread["p_small_test"]["bed_d50_m"]["min"] == pytest.approx(400e-6 + 38e-6 * 0.25)


def test_a_bed_that_does_not_grow_is_not_read_and_stops_the_study(tmp_path, monkeypatch) -> None:
    module = driver()
    for pool, seeds in MEMBERS.items():
        for seed in seeds:
            write_run(tmp_path, f"{pool}_{seed}", 0.5, phase=0.0)
    result = module.precheck(tmp_path, MEMBERS)
    assert result["study_stops"] is True and result["cells_in_which_the_median_is_read"] == []
    assert ["P-large/15min/2%", "bed_d50_m"] in result["not_read"]
    # the stage writes its artifact and then stops
    summary = {"settings": {}, "members": MEMBERS, "replaced": {}, "dry_seconds": None}
    (tmp_path / "data_members.json").write_text(json.dumps(summary), encoding="utf-8")
    written = {}
    monkeypatch.setattr(module.base, "output_dir", lambda _name: tmp_path)
    monkeypatch.setattr(module, "provenance", lambda *_a, **_k: {"git/commit": "x"})
    monkeypatch.setattr(
        module, "write_artifact", lambda name, payload: written.update({name: payload})
    )
    # the run named in the configuration is not among the runs of this test
    monkeypatch.setattr(module, "dropped_targets", dict)
    with pytest.raises(SystemExit, match="not read in any cell"):
        module.stage_precheck("data_v1", "precheck_v1")
    assert written["precheck_v1"]["seeds"] == [1, 2, 3, 4, 5]
    assert written["precheck_v1"]["study_stops"] is True
    # the folder of a dry run is refused
    (tmp_path / "data_members.json").write_text(
        json.dumps({**summary, "dry_seconds": 150.0}), encoding="utf-8"
    )
    with pytest.raises(SystemExit, match="dry run"):
        module.stage_precheck("data_v1", "precheck_v2")


def test_a_target_or_input_that_is_not_finite_stops_the_precheck(tmp_path) -> None:
    module = driver()
    time = np.arange(HOURS * 3600 + 1, dtype=float)
    spray = 4.0e-4 + 0.0 * time
    spray[5000] = np.nan
    for pool, seeds in MEMBERS.items():
        for seed in seeds:
            holed = {"spray_rate_kg_per_s": spray} if (pool, seed) == ("s_validation", 4000) else {}
            write_run(tmp_path, f"{pool}_{seed}", 38.0, 0.001 * seed, holed)
    with pytest.raises(SystemExit, match="not finite") as stop:
        module.precheck(tmp_path, MEMBERS)
    # the run, the grid and the signal are named; position 5000 is on both grids
    assert "s_validation_4000/1s/spray_rate_kg_per_s" in str(stop.value)
    assert "s_validation_4000/25s/spray_rate_kg_per_s" in str(stop.value)
    assert "p_small_test" not in str(stop.value)


def closed_outlet(tmp_path: Path) -> None:
    """The runs of the fixture, with the product flow of ``p_large_test_6001`` zero for 77 s."""
    time = np.arange(HOURS * 3600 + 1, dtype=float)
    for pool, seeds in MEMBERS.items():
        for seed in seeds:
            changed = {}
            if (pool, seed) == ("p_large_test", 6001):
                flow = 1.0e-4 + 2.0e-5 * np.sin(time / 1200.0 + 0.001 * seed)
                flow[11897:11974] = 0.0
                changed = {"product_solids_kg_per_s": flow}
            write_run(tmp_path, f"{pool}_{seed}", 38.0, 0.001 * seed, changed)


def test_a_closed_outlet_is_listed_and_the_product_flow_can_be_dropped_for_a_run(tmp_path) -> None:
    module = driver()
    closed_outlet(tmp_path)
    flow = "product_solids_kg_per_s"
    plain = module.precheck(tmp_path, MEMBERS)
    # zero flow is finite: the pre-check runs, and lists the run with its seconds
    assert plain["finite"]["all_finite"] is True and plain["finite"]["runs"] == 5
    assert plain["finite"]["seconds_without_product_flow_after_900_s"] == {"p_large_test_6001": 77}
    assert plain["dropped_targets"] == {}
    assert plain["thresholds_with_all_runs_of_dropped_targets"] == {}
    result = module.precheck(tmp_path, MEMBERS, {"p_large_test_6001": [flow]})
    alone = module.precheck(tmp_path, {**MEMBERS, "p_large_test": [6000]})
    assert result["dropped_targets"] == {"p_large_test_6001": [flow]}
    for cell, targets in result["thresholds"].items():
        for name, entry in targets.items():
            if cell.startswith("P-large") and name == flow:
                # the thresholds of this target come from the other run of the pool alone ...
                assert entry == alone["thresholds"][cell][name]
                assert entry != plain["thresholds"][cell][name]
                # ... and those with all runs stand next to them
                assert (
                    result["thresholds_with_all_runs_of_dropped_targets"][cell][name]
                    == plain["thresholds"][cell][name]
                )
            else:
                # every other target and the other plant keep all runs
                assert entry == plain["thresholds"][cell][name]
    assert set(result["thresholds_with_all_runs_of_dropped_targets"]) == {
        cell for cell in result["thresholds"] if cell.startswith("P-large")
    }
    assert result["size_change"] == plain["size_change"]
    assert result["pool_spread"] == plain["pool_spread"]


def test_only_the_product_flow_of_a_run_of_a_pool_can_be_dropped(tmp_path) -> None:
    module = driver()
    closed_outlet(tmp_path)
    with pytest.raises(SystemExit, match="of no pool"):
        module.precheck(tmp_path, MEMBERS, {"p_large_test_6007": ["product_solids_kg_per_s"]})
    with pytest.raises(SystemExit, match="of no pool"):
        module.precheck(tmp_path, MEMBERS, {"pp_check_8000": ["product_solids_kg_per_s"]})
    # a run whose sizes are affected is replaced, its size targets are not dropped
    with pytest.raises(SystemExit, match="only product_solids_kg_per_s"):
        module.precheck(tmp_path, MEMBERS, {"p_large_test_6001": ["bed_d50_m"]})


def test_the_configuration_drops_the_product_flow_of_one_run_only() -> None:
    assert driver().dropped_targets() == {"p_large_test_6003": ["product_solids_kg_per_s"]}


def test_the_error_of_an_inline_target_is_absolute_also_where_the_target_is_zero() -> None:
    truth = np.concatenate([np.zeros(400), 1.0e-4 * np.ones(400)])
    origins = inline_origins(truth.size)
    steps = np.arange(1, INLINE_HORIZON_STEPS + 1)
    target = truth[origins[:, None] + steps[None, :]]
    assert np.any(target == 0.0) and np.any(target > 0.0)
    # an offset of 2e-6 kg/s (0.002 g/s) is an error of 2e-6 kg/s, whatever the level of the flow
    assert inline_error(truth, target + 2.0e-6) == pytest.approx(2.0e-6)
    assert inline_error(truth + 5.0e-3, target + 5.0e-3 + 2.0e-6) == pytest.approx(2.0e-6)
    assert inline_error(truth, target) == 0.0
