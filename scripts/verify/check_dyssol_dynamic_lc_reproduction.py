r"""Befund 136 again from its stored data: its training cells fitted once more, bit for bit.

Mandatory test (b) of the decision of the project lead of 2026-12-03 on the transfer study
(``docs/NN_dyssol_sprgran_transfer.md``, section 2.4): with the switch
``WindowConfig.history_input_names`` off, the pipeline reproduces the numbers of Befund 136. The
windowing (``data/windows.py``) is shared by every study; this script fits cells of the training
stage of Befund 136 once more with the code of this checkout, from the packed grid of its data
stage, and compares every number of their records (metrics on both test sets, scaler digest,
fingerprints, number of training windows) with the training artifact of Befund 136.

Not compared: the measured inference time per window (``inference_us_per_window``), a stopwatch
reading that differs from run to run. In the first run of this check
(``dyssol_sprgran_transfer_befund136_check_v1``, which compared it too) these four leaves were the
only ones that differed, in every cell. They are counted per cell as ``not_compared``.

No Dyssol run. One thread. The cells are small ones (a few plant runs) and those next to the N\*
of the reading; all with the full settings of the artifact.

    TWINLINK_RUNS_DIR=C:/twinlink_runs/dyssol-dynamic-lc tools/run_here.sh \
        scripts/verify/check_dyssol_dynamic_lc_reproduction.py --name <artifact>

Artifact: ``artifacts/runs/<name>.json``.
"""

from __future__ import annotations

import argparse
import gzip
import importlib.util
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "verify"))

from _common import (  # noqa: E402
    NO_HEAT_NETWORK,
    RUNS_DIR,
    _json_default,
    provenance,
    require_clean_tree,
    write_artifact,
)

from twinlink_ml.dyssol_dynamic import learning_curve as lc  # noqa: E402

TRAINING_ARTIFACT = "dyssol_dynamic_lc_v1_training"
DATA_ARTIFACT = "dyssol_dynamic_lc_data_v1"
COMPARED = ("metrics", "scaler/digest", "fingerprints", "n_train_windows", "train_runs", "n_val")
TIMINGS = ("inference_us_per_window",)
"""Leaves (last part of the path) that are stopwatch readings and are not compared."""
DEFAULT_CELLS = (
    *(f"arx_none_n{n:02d}_s1" for n in (1, 2, 4, 8, 16)),
    *(f"{core}_V_n{n:02d}_s1" for core in ("gru", "lstm") for n in (1, 2, 4, 8, 16)),
    *(f"{core}_F_n{n:02d}_s1" for core in ("gru", "lstm") for n in (1, 2)),
    *(f"{core}_R_n01_s1" for core in ("gru", "lstm")),
)


def flatten(value: Any, prefix: str = "") -> dict[str, Any]:
    """Nested dictionaries and lists as ``path -> leaf``."""
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for key in sorted(value):
            out.update(flatten(value[key], f"{prefix}/{key}" if prefix else str(key)))
        return out
    if isinstance(value, list | tuple):
        out = {}
        for index, item in enumerate(value):
            out.update(flatten(item, f"{prefix}[{index}]"))
        return out
    return {prefix: value}


def compare(new: Any, old: Any, skip: tuple[str, ...] = ()) -> dict[str, Any]:
    """Leaves that differ between two records, and the largest relative deviation of a number.

    Leaves whose last part of the path is in ``skip`` are left out and counted.
    """
    a, b = flatten(new), flatten(old)
    every = set(a) | set(b)
    skipped = {key for key in every if key.rsplit("/", 1)[-1] in skip}
    a = {key: value for key, value in a.items() if key not in skipped}
    b = {key: value for key, value in b.items() if key not in skipped}
    differing = sorted(
        key for key in set(a) | set(b) if a.get(key, "<missing>") != b.get(key, "<missing>")
    )
    largest = 0.0
    for key in differing:
        x, y = a.get(key), b.get(key)
        if isinstance(x, int | float) and isinstance(y, int | float) and not isinstance(x, bool):
            scale = max(abs(float(x)), abs(float(y)))
            if scale > 0.0 and math.isfinite(scale):
                largest = max(largest, abs(float(x) - float(y)) / scale)
        else:
            largest = math.inf
    return {
        "leaves": len(set(a) | set(b)),
        "not_compared": len(skipped),
        "differing": len(differing),
        "first_differing": differing[:5],
        "largest_relative_deviation": largest if math.isfinite(largest) else None,
        "identical": not differing,
    }


def parse_cell(key: str) -> lc.Cell:
    model, arm, n, seed = key.split("_")
    return lc.Cell(model=model, arm=arm, n_train=int(n[1:]), seed=int(seed[1:]))


def driver() -> Any:
    spec = importlib.util.spec_from_file_location(
        "_run_dyssol_dynamic_lc", ROOT / "scripts" / "run_dyssol_dynamic_lc.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--name", required=True)
    parser.add_argument("--cells", nargs="*", default=list(DEFAULT_CELLS))
    args = parser.parse_args()
    require_clean_tree()
    import torch

    torch.set_num_threads(1)
    with gzip.open(RUNS_DIR / f"{TRAINING_ARTIFACT}.json.gz", "rt", encoding="utf-8") as handle:
        reference = json.load(handle)
    module = driver()
    config = module.load_config()
    data, _ = module.load_data(DATA_ARTIFACT, config)
    settings = lc.TrainingSettings(
        max_epochs=reference["max_epochs"], patience=reference["patience"]
    )
    cells: dict[str, Any] = {}
    for key in args.cells:
        start = time.perf_counter()
        record = lc.evaluate_cell(data, parse_cell(key), settings)
        # the same path as a stored record: through JSON
        record = json.loads(json.dumps(record, default=_json_default))
        old = reference["cells"][key]
        result = compare(
            {name: record.get(name) for name in COMPARED},
            {name: old.get(name) for name in COMPARED},
            skip=TIMINGS,
        )
        cells[key] = {**result, "wall_s": time.perf_counter() - start, "wall_s_then": old["wall_s"]}
        print(
            f"{key}: {'identical' if result['identical'] else 'DIFFERS'}, "
            f"{result['differing']} of {result['leaves']} leaves, {cells[key]['wall_s']:.1f} s",
            flush=True,
        )
    payload = {
        "_provenance": provenance(NO_HEAT_NETWORK, ignore_paths=[RUNS_DIR / f"{args.name}.json"]),
        "reference_artifact": TRAINING_ARTIFACT,
        "reference_commit": reference["provenance"]["git/commit"],
        "reference_interpreter": reference["provenance"].get("code/interpreter"),
        "data_artifact": DATA_ARTIFACT,
        "max_epochs": reference["max_epochs"],
        "patience": reference["patience"],
        "compared": list(COMPARED),
        "not_compared": list(TIMINGS),
        "threads": 1,
        "cells": cells,
        "all_identical": all(cell["identical"] for cell in cells.values()),
        "cells_identical": sum(cell["identical"] for cell in cells.values()),
        "cells_compared": len(cells),
    }
    write_artifact(args.name, payload)
    print(
        json.dumps({k: payload[k] for k in ("all_identical", "cells_identical", "cells_compared")})
    )


if __name__ == "__main__":
    main()
