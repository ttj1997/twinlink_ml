"""Transfer study: the pre-check stage of the driver on synthetic grids (no Dyssol, no fit)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from twinlink_ml.dyssol_dynamic.transfer_plant import INLINE_TARGETS, SIZE_TARGETS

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


def write_run(out: Path, name: str, rate_um_per_h: float, phase: float) -> None:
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
    }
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
