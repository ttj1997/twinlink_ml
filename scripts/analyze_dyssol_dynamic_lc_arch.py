r"""Evaluation of the architecture extension of the learning curves on dynamic Dyssol data.

Design and pre-registered reading: ``docs/58_dyssol_dynamic_lc_arch.md``. Reads

* the training artifact of Befund 136 (``--base``): GRU and LSTM in the arms V and R and the
  baselines, as stored;
* the training artifact of the extension (``--extension``): xLSTM, Mamba and the Transformer in
  the arms V and R on the same data, cells and seeds, and the baselines once more;
* the pre-check and the analysis of Befund 136 (``--precheck``, ``--base-analysis``);

and writes ``artifacts/runs/<name>.json``. No training, no Dyssol run.

Fixed before any run of the extension:

* **Identity gate.** Persistence and ARX are deterministic. Every baseline cell of the extension
  must give the metrics of the same cell of Befund 136 with a relative deviation of at most
  ``GATE_TOLERANCE`` (timings excluded), with the same training runs, scaler digest and
  fingerprints. If the gate fails there is no reading: the new cells would not be on the data,
  the splits or the evaluator of the cells they are paired with.
* **Reproduction check.** The evaluation below, restricted to the methods of Befund 136, must
  give the N\*, the medians, the family verdicts and the codes of the stored analysis of Befund
  136. If it does not, there is no reading.
* **Numbers, thresholds, N\*, reproduction noise, feasibility, families:** those of Befund 136,
  computed by the same function (``analyse`` of ``scripts/analyze_dyssol_dynamic_lc.py``).
* **Families of the extension** (paired over the seeds, Holm over the seven N of a family): every
  new network against ARX, against persistence, against the GRU and against the LSTM of Befund
  136, and the three pairs of new networks.
* **Reading** (product moisture, arm V, excited test set, h = 36):
  ``learning_curve.extension_reading`` -- per new network its data need against 16 runs and its
  rank against GRU and LSTM; ``E+``, ``E0``, ``E0/E-`` or ``E-``. Next to it, per new network,
  the code of Befund 136 (``L0`` ... ``L2``, with the test against ARX).

Everything else is reported without a reading.

    tools/run_here.sh scripts/analyze_dyssol_dynamic_lc_arch.py --base <b> --extension <e> \
        --precheck <p> --base-analysis <a> --name <n>
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "verify"))

from _common import (  # noqa: E402
    NO_HEAT_NETWORK,
    RUNS_DIR,
    provenance,
    require_clean_tree,
    write_artifact,
)

from twinlink_ml.dyssol_dynamic import learning_curve as lc  # noqa: E402

GATE_TOLERANCE = 1e-9
"""Largest relative deviation of a baseline metric from its value in Befund 136."""
REPRODUCTION_TOLERANCE = 1e-12
"""Largest relative deviation of a recomputed median from the stored analysis of Befund 136."""
BASE_LABELS = ("persistence", "arx", "gru_V", "lstm_V")
BASE_KEPT = (*BASE_LABELS, "gru_R", "lstm_R")
"""Labels of Befund 136 that enter the merged evaluation (arm F is not part of the extension)."""
LABELS = (*BASE_LABELS, *(f"{network}_V" for network in lc.EXTENSION_NETWORKS))
BASE_PAIRS = (("gru_V", "arx"), ("lstm_V", "arx"), ("gru_V", "lstm_V"))
"""Families of Befund 136 that are recomputed for the reproduction check."""
PAIRS = (
    *BASE_PAIRS,
    *(
        (f"{network}_V", reference)
        for network in lc.EXTENSION_NETWORKS
        for reference in ("arx", "persistence", "gru_V", "lstm_V")
    ),
    ("xlstm_V", "mamba_V"),
    ("xlstm_V", "transformer_V"),
    ("mamba_V", "transformer_V"),
)
"""(candidate, reference) of the families."""
REFERENCES = ("gru", "lstm")
"""The networks of Befund 136 against which the rank of a new network is read."""
SAME_DATA = ("packed_grid_sha256", "source_fingerprint", "start_up_s", "n_steps", "spec")
SAME_SETTINGS = ("sizes", "seeds", "thresholds", "max_epochs", "patience")


def _base_script() -> Any:
    """The evaluation of Befund 136, loaded from its script (one function for both studies)."""
    path = ROOT / "scripts" / "analyze_dyssol_dynamic_lc.py"
    spec = importlib.util.spec_from_file_location("analyze_dyssol_dynamic_lc", path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _relative(a: float, b: float) -> float:
    if a == b:
        return 0.0
    return abs(a - b) / max(abs(a), abs(b))


def identity_gate(
    base_cells: dict[str, Any], extension_cells: dict[str, Any], tolerance: float = GATE_TOLERANCE
) -> dict[str, Any]:
    """Baseline cells of the extension against the same cells of Befund 136."""
    compared = values = 0
    largest = 0.0
    mismatches: list[str] = []
    for key, record in sorted(extension_cells.items()):
        if record["cell"]["model"] not in lc.BASELINES:
            continue
        compared += 1
        stored = base_cells.get(key)
        if stored is None:
            mismatches.append(f"{key}: not in the base artifact")
            continue
        for field in ("train_runs", "scaler/digest", "fingerprints", "n_train_windows"):
            if record[field] != stored[field]:
                mismatches.append(f"{key}: {field} differs")
        ours = {k: v for k, v in record["metrics"].items() if "inference" not in k}
        theirs = {k: v for k, v in stored["metrics"].items() if "inference" not in k}
        if set(ours) != set(theirs):
            mismatches.append(f"{key}: metric keys differ")
            continue
        for name, value in ours.items():
            values += 1
            other = theirs[name]
            if value is None or other is None:
                if value is not other:
                    mismatches.append(f"{key}: {name} is finite in one artifact only")
                continue
            deviation = _relative(float(value), float(other))
            largest = max(largest, deviation)
            if deviation > tolerance:
                mismatches.append(f"{key}: {name} deviates by a relative {deviation:.3g}")
    expected = sum(r["cell"]["model"] in lc.BASELINES for r in base_cells.values())
    if compared != expected:
        mismatches.append(f"{compared} baseline cells in the extension, {expected} in the base")
    return {
        "tolerance": tolerance,
        "cells_compared": compared,
        "values_compared": values,
        "largest_relative_deviation": largest,
        "mismatches": mismatches[:50],
        "n_mismatches": len(mismatches),
        "passed": not mismatches,
    }


def merged_training(base: dict[str, Any], extension: dict[str, Any]) -> dict[str, Any]:
    """One set of cells: the kept methods of Befund 136 and the new networks of the extension."""
    for artifact, name in ((base, "base"), (extension, "extension")):
        if artifact["dry_run"] or artifact["probe"]:
            raise SystemExit(f"the {name} artifact is a dry run or a probe")
        if artifact["failed"]:
            raise SystemExit(f"the {name} artifact has failed cells: {artifact['failed']}")
    for key in SAME_SETTINGS:
        if base[key] != extension[key]:
            raise SystemExit(f"{key} of the extension is not that of the base artifact")
    for key in SAME_DATA:
        if base["data"][key] != extension["data"][key]:
            raise SystemExit(f"data/{key} of the extension is not that of the base artifact")
    if tuple(extension.get("networks", ())) != lc.EXTENSION_NETWORKS:
        raise SystemExit(f"the extension artifact holds the networks {extension.get('networks')}")
    if tuple(extension.get("arms", ())) != lc.EXTENSION_ARMS:
        raise SystemExit(f"the extension artifact holds the arms {extension.get('arms')}")
    cells = {k: r for k, r in base["cells"].items() if r["label"] in BASE_KEPT}
    for key, record in extension["cells"].items():
        if record["cell"]["model"] in lc.EXTENSION_NETWORKS:
            if key in cells:
                raise SystemExit(f"cell {key} is in both artifacts")
            cells[key] = record
    return {
        "sizes": base["sizes"],
        "seeds": base["seeds"],
        "thresholds": base["thresholds"],
        "failed": [],
        "cells": cells,
        "dry_run": False,
        "probe": False,
    }


def _same(ours: Any, stored: Any, path: str, out: list[str]) -> None:
    """Compare two JSON-like values; floats to ``REPRODUCTION_TOLERANCE``, the rest exactly."""
    if isinstance(ours, dict) and isinstance(stored, dict):
        if set(ours) != set(stored):
            out.append(f"{path}: keys differ")
            return
        for key in ours:
            _same(ours[key], stored[key], f"{path}/{key}", out)
    elif isinstance(ours, list | tuple) and isinstance(stored, list | tuple):
        if len(ours) != len(stored):
            out.append(f"{path}: lengths differ")
            return
        for index, (a, b) in enumerate(zip(ours, stored, strict=True)):
            _same(a, b, f"{path}/{index}", out)
    elif (
        isinstance(ours, float)
        and isinstance(stored, int | float)
        and not isinstance(stored, bool)
        and math.isfinite(ours)
        and math.isfinite(stored)
    ):
        if _relative(ours, float(stored)) > REPRODUCTION_TOLERANCE:
            out.append(f"{path}: {ours!r} against {stored!r}")
    elif ours != stored:
        out.append(f"{path}: {ours!r} against {stored!r}")


def reproduction_check(result: dict[str, Any], stored: dict[str, Any]) -> dict[str, Any]:
    """The merged evaluation, restricted to the methods of Befund 136, against its analysis."""
    mismatches: list[str] = []
    for test in lc.TEST_SETS:
        for target, by_number in result["curves"][test].items():
            for number, by_label in by_number.items():
                for label in BASE_LABELS:
                    _same(
                        by_label[label],
                        stored["curves"][test][target][number][label],
                        f"curves/{test}/{target}/{number}/{label}",
                        mismatches,
                    )
            for section in (
                "n_star",
                "feasibility_seeds_at_or_below_threshold",
                "reproduction_noise_of_median",
            ):
                ours, theirs = result[section][test][target], stored[section][test][target]
                for label in BASE_LABELS:
                    if label in ours or label in theirs:
                        _same(
                            ours.get(label),
                            theirs.get(label),
                            f"{section}/{test}/{target}/{label}",
                            mismatches,
                        )
    for candidate, reference in BASE_PAIRS:
        family = f"{candidate}_vs_{reference}"
        _same(result["families"][family], stored["families"][family], family, mismatches)
    codes = {n: result["reading"]["per_network"][n] for n in lc.NETWORKS}
    _same(codes, stored["reading"]["per_network"], "reading/per_network", mismatches)
    return {
        "tolerance": REPRODUCTION_TOLERANCE,
        "mismatches": mismatches[:50],
        "n_mismatches": len(mismatches),
        "passed": not mismatches,
    }


def read_extension(result: dict[str, Any], rule: dict[str, Any]) -> dict[str, Any]:
    """The pre-registered reading of the extension from the merged evaluation."""
    target, test, arm = rule["target"], rule["test_set"], rule["arm"]
    number = f"h{rule['horizon']}"
    sizes = result["sizes"]
    ranges = {
        network: tuple(result["reading"]["n_star_ranges"][network])
        for network in lc.EXTENSION_NETWORKS
    }
    rank = {
        network: {
            reference: {
                n: result["families"][f"{network}_{arm}_vs_{reference}_{arm}"][test][target][
                    number
                ][str(n)]["verdict"]
                for n in sizes
            }
            for reference in REFERENCES
        }
        for network in lc.EXTENSION_NETWORKS
    }
    verdict = lc.extension_reading(ranges, rank, within=rule["early"])
    return {
        **verdict,
        "n_star_ranges": ranges,
        "rank_verdicts": rank,
        "code_of_befund_136": {
            network: result["reading"]["per_network"][network] for network in lc.EXTENSION_NETWORKS
        },
        "better_than_arx": {
            network: result["reading"]["better_than_arx"][network]
            for network in lc.EXTENSION_NETWORKS
        },
    }


def analyse_extension(
    base: dict[str, Any],
    extension: dict[str, Any],
    precheck: dict[str, Any],
    base_analysis: dict[str, Any],
    config: dict[str, Any],
) -> dict[str, Any]:
    """Gate, merged evaluation, reproduction check and reading; no reading if a check fails."""
    gate = identity_gate(base["cells"], extension["cells"])
    out: dict[str, Any] = {"identity_gate": gate}
    if not gate["passed"]:
        out["reading"] = None
        return out
    merged = merged_training(base, extension)
    result = _base_script().analyse(
        merged, precheck, config, labels=LABELS, pairs=PAIRS, networks=lc.ALL_NETWORKS
    )
    check = reproduction_check(result, base_analysis)
    out["reproduction_of_befund_136"] = check
    if not check["passed"]:
        out["reading"] = None
        return out
    by_rule_of_136 = result.pop("reading")
    out.update(result)
    out["codes_by_the_rule_of_befund_136"] = by_rule_of_136
    out["reading"] = read_extension({**result, "reading": by_rule_of_136}, config["reading"])
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base", required=True, help="training artifact of Befund 136")
    parser.add_argument("--extension", required=True, help="training artifact of the extension")
    parser.add_argument("--precheck", required=True, help="pre-check of Befund 136")
    parser.add_argument("--base-analysis", required=True, help="analysis of Befund 136")
    parser.add_argument("--name", required=True)
    args = parser.parse_args()
    require_clean_tree()
    script = _base_script()
    config = yaml.safe_load(script.CONFIG.read_text(encoding="utf-8"))
    base, extension = script.read(args.base), script.read(args.extension)
    precheck, base_analysis = script.read(args.precheck), script.read(args.base_analysis)
    for artifact, name in ((base, "base"), (extension, "extension"), (precheck, "pre-check")):
        if artifact["thresholds"] != config["reading"]["thresholds"]:
            raise SystemExit(f"the thresholds of the {name} artifact are not those of the YAML")
    if base_analysis["training_artifact"] != args.base:
        raise SystemExit("the base analysis does not belong to the base training artifact")
    payload = {
        "_provenance": provenance(NO_HEAT_NETWORK, ignore_paths=[RUNS_DIR / f"{args.name}.json"]),
        "base_training_artifact": args.base,
        "base_training_commit": base["provenance"]["git/commit"],
        "extension_training_artifact": args.extension,
        "extension_training_commit": extension["provenance"]["git/commit"],
        "precheck_artifact": args.precheck,
        "base_analysis_artifact": args.base_analysis,
        "networks": list(lc.EXTENSION_NETWORKS),
        "arms": list(lc.EXTENSION_ARMS),
        **analyse_extension(base, extension, precheck, base_analysis, config),
    }
    write_artifact(args.name, payload)
    for key in ("identity_gate", "reproduction_of_befund_136"):
        if key in payload:
            print(key, json.dumps({k: payload[key][k] for k in ("passed", "n_mismatches")}))
    print(json.dumps(payload["reading"], indent=1))
    if payload["reading"] is None:
        raise SystemExit("a check failed: no reading (see the artifact)")


if __name__ == "__main__":
    main()
