r"""Evaluation of the learning curves on dynamic Dyssol data (``docs/55_dyssol_dynamic_lc.md``).

Reads the training artifact and the pre-check of ``scripts/run_dyssol_dynamic_lc.py`` and writes
``artifacts/runs/<name>.json``. No training, no Dyssol run.

Fixed before the first training (pre-registered; the numbers of the thresholds come from the
pre-check and are committed in the YAML before any fit):

* **Number.** Per cell and test set the error of a target is ``rmse_run_median_physical``: per run
  the root mean square error over the rollout steps 1..h in physical units, median over the runs
  of the test set. h = 1 (one-step), h = 36 (the horizon of Befund 94, 900 s) on the windows of
  Befund 94, and the rollout over the whole run (one window per run). Per (method, N): median and
  range over the five seeds.
* **Threshold of a target:** ``reading.thresholds`` of the YAML (rule: a tenth of the median
  within-run standard deviation of the target on the excited test set).
* **N\*** of a method for a target: the smallest N of the grid from which on the median over the
  seeds of the number (excited test set, h = 36) is at or below the threshold at every larger N.
* **Reproduction noise** of a median: the absolute difference between the median of arm ``V`` and
  of arm ``R`` (same cells, targets perturbed by a relative 1e-12). A median within its
  reproduction noise of the threshold counts as met for the lower end of N\* and as not met for
  the upper end; N\* is then a range.
* **Feasibility first:** per method and N the number of seeds (of five) at or below the threshold.
* **Rank claims:** paired over the seeds (``evaluation/paired_resolution``; a seed shares the
  permutation of the pool), Holm per family; a family is one pair of methods, one target, one test
  set and one number over the seven N. A rank is claimed only where the uncorrected test is
  resolved and the Holm-adjusted p value is below 0.05. The test is on the mean of the paired
  differences; tables report medians.
  Next to it, descriptive: the same family on the logarithms of the errors (``verdict_log``),
  added after the dry run of the training stage showed rollouts of ARX that diverge at small N.
* **Reading** (product moisture, arm ``V``, excited test set, h = 36): a network (GRU or LSTM)
  *qualifies* when it has an N\* and is better than ARX at its N\* (upper end of a range) in the
  family above. ``L0``: a network qualifies with N\* <= 16. ``L1``: only with N\* > 16. ``L2``: no
  network reaches the threshold up to 64 runs. Added so that every outcome has a name: ``LA``
  (a network has an N\*, none is better than ARX there), ``L0/L1`` (the range of N\* spans 16 and
  32) and ``undecided`` (threshold met only within the reproduction noise).

Everything else in the artifact is reported without a reading: the other targets, the
constant-run test set, the one-step error and the rollout over the whole run, arm ``F``, the
comparisons against persistence and between GRU and LSTM, the inference time.

    tools/run_here.sh scripts/analyze_dyssol_dynamic_lc.py --training <t> --precheck <p> --name <n>
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import statistics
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
from twinlink_ml.dyssol_dynamic.datasource import TARGET_NAMES  # noqa: E402

CONFIG = ROOT / "conf" / "dyssol_dynamic" / "dyssol_dynamic_lc.yaml"
LABELS = ("persistence", "arx", "gru_V", "lstm_V", "gru_F", "lstm_F")
PAIRS = (
    ("gru_V", "arx"),
    ("lstm_V", "arx"),
    ("gru_V", "persistence"),
    ("lstm_V", "persistence"),
    ("arx", "persistence"),
    ("gru_V", "lstm_V"),
    ("gru_F", "arx"),
    ("lstm_F", "arx"),
    ("gru_F", "gru_V"),
    ("lstm_F", "lstm_V"),
)
"""(candidate, reference) of the families."""


def read(name: str) -> dict[str, Any]:
    for suffix in (".json.gz", ".json"):
        path = RUNS_DIR / f"{name}{suffix}"
        if path.exists():
            if suffix == ".json.gz":
                with gzip.open(path, "rt", encoding="utf-8") as handle:
                    return json.load(handle)
            return json.loads(path.read_text(encoding="utf-8"))
    raise SystemExit(f"no artifact {name}")


def finite(value: float) -> float | None:
    return value if math.isfinite(value) else None


def analyse(
    training: dict[str, Any],
    precheck: dict[str, Any],
    config: dict[str, Any],
    *,
    labels: tuple[str, ...] = LABELS,
    pairs: tuple[tuple[str, str], ...] = PAIRS,
    networks: tuple[str, ...] = lc.NETWORKS,
) -> dict:
    """The evaluation; ``labels``, ``pairs`` and ``networks`` default to those of Befund 136.

    The extension by the other architectures (``scripts/analyze_dyssol_dynamic_lc_arch.py``)
    passes its own methods, families and networks and reads the result by its own reading.
    """
    rule = config["reading"]
    sizes, seeds = training["sizes"], training["seeds"]
    thresholds = training["thresholds"]
    cells = training["cells"]
    if training["failed"]:
        raise SystemExit(f"the training artifact has failed cells: {training['failed']}")
    full_horizon = next(iter(cells.values()))["full_horizon"]
    horizons = {"h1": (1, False), f"h{rule['horizon']}": (rule["horizon"], False)}
    horizons["full_run"] = (full_horizon, True)

    def values(label: str, test: str, target: str, number: str) -> dict[int, dict[int, float]]:
        horizon, full = horizons[number]
        key = lc.metric_key(test, target, horizon, full=full)
        out: dict[int, dict[int, float]] = {n: {} for n in sizes}
        for record in cells.values():
            if record["label"] == label:
                value = record["metrics"][key]
                # a rollout that left the floats is recorded as null: it counts as infinite
                out[record["cell"]["n_train"]][record["cell"]["seed"]] = (
                    math.inf if value is None else value
                )
        for n in sizes:
            if sorted(out[n]) != sorted(seeds):
                raise SystemExit(f"{label}, N = {n}: seeds {sorted(out[n])}, expected {seeds}")
        return out

    def medians(per_n: dict[int, dict[int, float]]) -> dict[int, float]:
        return {n: statistics.median(per_n[n].values()) for n in sizes}

    curves: dict[str, Any] = {}
    for test in lc.TEST_SETS:
        for target in TARGET_NAMES:
            for number in horizons:
                node = curves.setdefault(test, {}).setdefault(target, {}).setdefault(number, {})
                for label in labels:
                    per_n = values(label, test, target, number)
                    node[label] = {
                        str(n): {
                            "median": finite(statistics.median(per_n[n].values())),
                            "min": finite(min(per_n[n].values())),
                            "max": finite(max(per_n[n].values())),
                            "by_seed": {str(s): finite(per_n[n][s]) for s in seeds},
                        }
                        for n in sizes
                    }

    number = f"h{rule['horizon']}"
    noise: dict[str, Any] = {}
    n_stars: dict[str, Any] = {}
    feasibility: dict[str, Any] = {}
    for test in lc.TEST_SETS:
        for target in TARGET_NAMES:
            threshold = thresholds[target]
            for label in labels:
                per_n = values(label, test, target, number)
                med = medians(per_n)
                cell_noise = dict.fromkeys(sizes, 0.0)
                if label.endswith("_V"):
                    repeated = medians(values(label[:-1] + "R", test, target, number))
                    cell_noise = {
                        n: abs(repeated[n] - med[n]) if math.isfinite(med[n]) else 0.0
                        for n in sizes
                    }
                    noise.setdefault(test, {}).setdefault(target, {})[label] = {
                        str(n): cell_noise[n] for n in sizes
                    }
                lower, upper = lc.n_star_range(med, threshold, cell_noise)
                n_stars.setdefault(test, {}).setdefault(target, {})[label] = {
                    "plain": lc.n_star(med, threshold),
                    "lower": lower,
                    "upper": upper,
                    "median_over_threshold": {str(n): finite(med[n] / threshold) for n in sizes},
                }
                feasibility.setdefault(test, {}).setdefault(target, {})[label] = {
                    str(n): sum(v <= threshold for v in per_n[n].values()) for n in sizes
                }

    families: dict[str, Any] = {}
    for candidate, reference in pairs:
        for test in lc.TEST_SETS:
            for target in TARGET_NAMES:
                for name in horizons:
                    tests = lc.family_tests(
                        values(candidate, test, target, name),
                        values(reference, test, target, name),
                        candidate_label=candidate,
                        reference_label=reference,
                        alpha=rule["alpha"],
                    )
                    node = families.setdefault(f"{candidate}_vs_{reference}", {})
                    node.setdefault(test, {}).setdefault(target, {})[name] = {
                        str(n): tests[n] for n in sizes
                    }

    target, test, arm = rule["target"], rule["test_set"], rule["arm"]
    ranges = {}
    better = {}
    for network in networks:
        label = f"{network}_{arm}"
        star = n_stars[test][target][label]
        ranges[network] = (star["lower"], star["upper"])
        family = families[f"{label}_vs_arx"][test][target][number]
        better[network] = {n: family[str(n)]["verdict"] == "better" for n in sizes}
    verdict = lc.reading(ranges, better, early=rule["early"])

    epochs: dict[str, Any] = {}
    elapsed: dict[str, Any] = {}
    inference: dict[str, Any] = {}
    for label in (*labels, *(f"{network}_{lc.ARM_REPRODUCTION}" for network in networks)):
        for n in sizes:
            records = [
                r for r in cells.values() if r["label"] == label and r["cell"]["n_train"] == n
            ]
            elapsed.setdefault(label, {})[str(n)] = statistics.median(
                r["training"]["elapsed_s"] for r in records
            )
            inference.setdefault(label, {})[str(n)] = statistics.median(
                r["metrics"]["excited/inference_us_per_window"] for r in records
            )
            for key in ("epochs_run", "best_epoch"):
                found = [
                    v
                    for r in records
                    for k, v in r["training"].items()
                    if k.startswith(f"{key}/") and v is not None
                ]
                if found:
                    epochs.setdefault(label, {}).setdefault(key, {})[str(n)] = {
                        "median": statistics.median(found),
                        "min": min(found),
                        "max": max(found),
                    }

    return {
        "reading_settings": rule,
        "thresholds": thresholds,
        "sizes": sizes,
        "seeds": seeds,
        "full_horizon_steps": full_horizon,
        "n_val_arm_v": max(r["n_val"] for r in cells.values()),
        "curves": curves,
        "feasibility_seeds_at_or_below_threshold": feasibility,
        "reproduction_noise_of_median": noise,
        "n_star": n_stars,
        "families": families,
        "reading": {**verdict, "n_star_ranges": ranges, "better_than_arx": better},
        "grid_loss_25s_against_1s": precheck["grid_loss_25s_against_1s"],
        "persistence_precheck": precheck["persistence"],
        "training_elapsed_s_median": elapsed,
        "training_epochs": epochs,
        "inference_us_per_window_under_load_median": inference,
        "cells": len(cells),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--training", required=True)
    parser.add_argument("--precheck", required=True)
    parser.add_argument("--name", required=True)
    args = parser.parse_args()
    require_clean_tree()
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    training, precheck = read(args.training), read(args.precheck)
    if training["dry_run"] or training["probe"]:
        raise SystemExit("the training artifact is a dry run or a probe")
    if training["thresholds"] != config["reading"]["thresholds"]:
        raise SystemExit("the thresholds of the training artifact are not those of the YAML")
    if precheck["thresholds"] != config["reading"]["thresholds"]:
        raise SystemExit("the thresholds of the YAML are not those of the pre-check")
    payload = {
        "_provenance": provenance(NO_HEAT_NETWORK, ignore_paths=[RUNS_DIR / f"{args.name}.json"]),
        "training_artifact": args.training,
        "training_commit": training["provenance"]["git/commit"],
        "precheck_artifact": args.precheck,
        **analyse(training, precheck, config),
    }
    write_artifact(args.name, payload)
    print(json.dumps(payload["reading"], indent=1))


if __name__ == "__main__":
    main()
