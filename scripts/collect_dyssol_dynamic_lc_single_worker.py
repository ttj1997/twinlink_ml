r"""Single-worker training times of the networks on the Dyssol dryer data, as one artifact.

Rule of the project lead of 2026-12-15 (``docs/NN_dyssol_dynamic_lc_arch.md``): compute times of
networks are compared only between measurements taken alone in one worker; times of a main run
under load are reported, not compared. The measurements are local probe records (``--probe`` of
``scripts/run_dyssol_dynamic_lc.py``: the cells N = 64, seed 1 with the full settings, one worker,
one thread), kept outside the repository. This script reads them, checks that they were taken
under the same conditions and writes ``artifacts/runs/<name>.json``. No training, no Dyssol run.

Fixed before GRU and LSTM were re-measured:

* The measurement of a network is its cell of **arm V**; cells of other arms in the records are
  listed as reported and enter no ratio.
* The number compared is the **fit time per epoch**: ``training/elapsed_s`` of the cell over the
  epochs run, summed over the four targets.
* The **ratio** of a network is that number over the mean of the measurements of the reference
  network (GRU). Every single measurement is kept next to the mean.

The records must agree in commit, interpreter, platform, data and settings, must be probe records
of one worker on a clean tree, and repeated measurements of one network must have run the same
epochs; otherwise the script stops without an artifact.

    tools/run_here.sh scripts/collect_dyssol_dynamic_lc_single_worker.py \
        --records-dir <folder of the records> --records <name>,<name>,... --name <n>
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import statistics
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "verify"))

from _common import (  # noqa: E402
    NO_HEAT_NETWORK,
    RUNS_DIR,
    provenance,
    require_clean_tree,
    write_artifact,
)

REFERENCE = "gru"
"""The network whose mean fit time per epoch is the denominator of every ratio."""
ARM = "V"
"""The arm whose cells are the measurements (the arm of the reading)."""
SAME_PROVENANCE = ("git/commit", "code/interpreter", "platform", "python")
SAME_SETTINGS = ("max_epochs", "patience", "sizes", "seeds", "thresholds")


def conditions(record: dict[str, Any]) -> dict[str, Any]:
    """What must be equal in every record for the times to be comparable."""
    return {
        **{key: record["provenance"][key] for key in SAME_PROVENANCE},
        **{key: record[key] for key in SAME_SETTINGS},
        "packed_grid_sha256": record["data"]["packed_grid_sha256"],
        "start_up_s": record["data"]["start_up_s"],
    }


def measurement(name: str, key: str, cell: dict[str, Any]) -> dict[str, Any]:
    """Times of one cell of a probe record."""
    training = cell["training"]
    epochs = {k.split("/", 1)[1]: v for k, v in training.items() if k.startswith("epochs_run/")}
    total = sum(epochs.values())
    return {
        "record": name,
        "cell": key,
        "network": cell["cell"]["model"],
        "arm": cell["cell"]["arm"],
        "model": cell["model"]["model"],
        "n_parameters": cell["model"]["n_parameters"],
        "n_train_windows": cell["n_train_windows"],
        "wall_s": cell["wall_s"],
        "fit_s": training["elapsed_s"],
        "epochs_run": epochs,
        "epochs_run_sum": total,
        "fit_s_per_epoch": training["elapsed_s"] / total,
        "peak_bytes_worker": cell["peak_bytes_worker"],
    }


def summarise(records: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Measurements, means and ratios from probe records (name -> record), in the given order."""
    if not records:
        raise SystemExit("no record given")
    same: dict[str, Any] | None = None
    measurements: list[dict[str, Any]] = []
    reported: list[dict[str, Any]] = []
    for name, record in records.items():
        if not record.get("probe") or record.get("dry_run") or record["workers"] != 1:
            raise SystemExit(f"{name} is not a probe record of one worker with the full settings")
        if record["provenance"]["git/dirty"] is not False or record["failed"]:
            raise SystemExit(f"{name} was written on a dirty tree or names failed cells")
        here = conditions(record)
        if same is None:
            same = here
        differing = sorted(key for key in here if here[key] != same[key])
        if differing:
            raise SystemExit(f"{name} differs from the first record in {', '.join(differing)}")
        largest = max(record["sizes"])
        for key, cell in record["cells"].items():
            if cell["cell"]["n_train"] != largest or cell["cell"]["seed"] != 1:
                raise SystemExit(f"{name}: {key} is not the cell of N = {largest}, seed 1")
            entry = measurement(name, key, cell)
            (measurements if entry["arm"] == ARM else reported).append(entry)
    assert same is not None
    by_network: dict[str, list[dict[str, Any]]] = {}
    for entry in measurements:
        by_network.setdefault(entry["network"], []).append(entry)
    if REFERENCE not in by_network:
        raise SystemExit(f"no measurement of the reference network ({REFERENCE}) in arm {ARM}")
    for network, entries in by_network.items():
        if any(entry["epochs_run"] != entries[0]["epochs_run"] for entry in entries):
            raise SystemExit(f"the measurements of {network} did not run the same epochs")
    reference = statistics.fmean(e["fit_s_per_epoch"] for e in by_network[REFERENCE])
    networks: dict[str, Any] = {}
    for network, entries in by_network.items():
        per_epoch = [entry["fit_s_per_epoch"] for entry in entries]
        networks[network] = {
            "n_measurements": len(entries),
            "model": entries[0]["model"],
            "n_parameters": entries[0]["n_parameters"],
            "epochs_run_sum": entries[0]["epochs_run_sum"],
            "wall_s": [entry["wall_s"] for entry in entries],
            "fit_s_per_epoch": per_epoch,
            "fit_s_per_epoch_mean": statistics.fmean(per_epoch),
            "relative_to_reference": [value / reference for value in per_epoch],
            "relative_to_reference_mean": statistics.fmean(per_epoch) / reference,
            # largest over smallest of the repeated measurements; None for a single measurement
            "repeat_spread": max(per_epoch) / min(per_epoch) if len(entries) > 1 else None,
        }
    twins = {(e["network"], e["record"]): e for e in measurements}
    for entry in reported:
        twin = twins.get((entry["network"], entry["record"]))
        same_fit = twin is not None and twin["epochs_run"] == entry["epochs_run"]
        entry["wall_s_over_arm_v_of_the_record"] = (
            entry["wall_s"] / twin["wall_s"] if twin is not None and same_fit else None
        )
    return {
        "rule": {
            "reference": REFERENCE,
            "arm": ARM,
            "number": "fit time per epoch: training/elapsed_s over the epochs run of the four targets",
            "ratio": "number of a network over the mean of the measurements of the reference",
        },
        "conditions": {
            **same,
            "workers": 1,
            "probe": True,
            "n_train": max(same["sizes"]),
            "seed": 1,
        },
        "networks": networks,
        "measurements": measurements,
        "reported_not_used": reported,
    }


def _read(path: Path) -> tuple[dict[str, Any], str]:
    raw = path.read_bytes()
    return json.loads(gzip.decompress(raw).decode("utf-8")), hashlib.sha256(raw).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--records-dir", required=True, help="folder that holds <name>/<name>.json.gz"
    )
    parser.add_argument("--records", required=True, help="names of the records, comma-separated")
    parser.add_argument("--name", required=True)
    args = parser.parse_args()
    require_clean_tree()
    folder = Path(args.records_dir)
    records: dict[str, dict[str, Any]] = {}
    digests: dict[str, str] = {}
    for name in args.records.split(","):
        records[name], digests[name] = _read(folder / name / f"{name}.json.gz")
    payload = {
        "_provenance": provenance(NO_HEAT_NETWORK, ignore_paths=[RUNS_DIR / f"{args.name}.json"]),
        "records": [{"name": name, "sha256": digests[name]} for name in records],
        "records_are_local": "probe records outside the repository; this artifact holds their times",
        **summarise(records),
    }
    write_artifact(args.name, payload)
    for network, node in payload["networks"].items():
        print(
            network,
            [round(value, 4) for value in node["fit_s_per_epoch"]],
            round(node["relative_to_reference_mean"], 3),
            flush=True,
        )


if __name__ == "__main__":
    main()
