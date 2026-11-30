"""The pre-registered readings and the reported numbers of the case-size study.

Reading and predictions: docstring of ``scripts/analyze_case_size.py`` and
``docs/NN_case_size.md``. :func:`analyse` takes the arrays of the run artifact and returns the
record of the analysis; nothing is evaluated with the flowsheet here.
"""

from __future__ import annotations

from collections.abc import Mapping
from itertools import pairwise
from typing import Any

import numpy as np

from twinlink_ml.case_ranking.evaluator import MODES
from twinlink_ml.dyssol_steady.plant_cases import WORDED_RULE_THRESHOLD_K
from twinlink_ml.flowsheet.base import PhysicalParameters

from . import rules
from .config import MAIN_VARIANT, CaseSizeConfig
from .study import MODE_NAMES, capacity_rates

__all__ = ["PREDICTIONS", "TREE_FEATURES", "analyse", "exchanger_of", "tree_features"]

PREDICTIONS: dict[str, dict[str, str]] = {
    "G": dict.fromkeys(MODE_NAMES, "G1"),
    "E": dict.fromkeys(MODE_NAMES, "E0"),
}
"""Fixed with the design (docs/NN_case_size.md, section 8)."""
MAIN_MODE = "physical_unpressurised_95"
TREE_FEATURES: tuple[str, ...] = (
    "log2_size_ratio",
    "exhaust_1_minus_2_k",
    "usable_1_k",
    "usable_2_k",
    "usable_warmer_over_colder",
    "warmer_exhaust_on_larger_line",
)
_RATIO_CAP = 10.0


def exchanger_of(mode: str) -> tuple[rules.Exchanger, float]:
    """Exchanger of a mode and the approach of both exchangers of a circuit in K."""
    if MODES[mode].switches.exchanger == "physical":
        physical = PhysicalParameters()
        if physical.convention != "per_exchanger":
            raise ValueError("the estimate assumes the approach per exchanger")
        return "counter_current", 2.0 * physical.dt_min_k
    return "equal_outlet", 0.0


def _approach_of_the_physical_modes() -> float:
    return exchanger_of(MAIN_MODE)[1]


def _usable_ratio(usable: np.ndarray, exhaust: np.ndarray) -> np.ndarray:
    """Usable difference of the warmer exhaust over that of the colder; ``inf`` if not usable."""
    first_warmer = exhaust[:, 0] > exhaust[:, 1]
    warmer = np.where(first_warmer, usable[:, 0], usable[:, 1])
    colder = np.where(first_warmer, usable[:, 1], usable[:, 0])
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where((colder > 0.0) & (warmer > 0.0), warmer / colder, np.inf)


def tree_features(points: np.ndarray, exhaust: np.ndarray, sink_capacity: np.ndarray) -> np.ndarray:
    """Matrix of :data:`TREE_FEATURES` (scale-free explanatory quantities)."""
    usable = rules.usable_k(exhaust, points[:, 0], _approach_of_the_physical_modes())
    ratio = np.minimum(_usable_ratio(usable, exhaust), _RATIO_CAP)
    on_larger = (exhaust[:, 0] > exhaust[:, 1]) == (sink_capacity[:, 0] > sink_capacity[:, 1])
    return np.column_stack(
        [points[:, 8], exhaust[:, 0] - exhaust[:, 1], usable, ratio, on_larger.astype(float)]
    )


def _fit_tree(
    config: CaseSizeConfig,
    train: tuple[np.ndarray, np.ndarray],
    test: tuple[np.ndarray, np.ndarray],
) -> dict[str, Any]:
    from sklearn.tree import DecisionTreeClassifier, export_text

    (x_train, y_train), (x_test, y_test) = train, test
    if len(np.unique(y_train)) < 2 or not len(y_test):
        return {"fitted": False}
    tree = DecisionTreeClassifier(
        max_depth=config.ranking.rule_max_depth,
        min_samples_leaf=config.ranking.rule_min_samples_leaf,
        random_state=0,
    )
    tree.fit(x_train, y_train)
    return {
        "fitted": True,
        "text": export_text(tree, feature_names=list(TREE_FEATURES), decimals=3),
        "train_accuracy": float((tree.predict(x_train) == y_train).mean()),
        "test_accuracy": float((tree.predict(x_test) == y_test).mean()),
        "n_train": len(y_train),
        "n_test": len(y_test),
        "importances": {
            name: float(v)
            for name, v in zip(TREE_FEATURES, tree.feature_importances_, strict=True)
            if v > 0.0
        },
    }


class _View:
    """One set in one variant and mode: arrays, masks and the choices of the rules."""

    def __init__(
        self,
        arrays: Mapping[str, np.ndarray],
        config: CaseSizeConfig,
        name: str,
        variant: str,
        mode: str,
        admissible: np.ndarray,
    ) -> None:
        cfg = config.ranking
        self.points = np.asarray(arrays[f"{name}/points"], dtype=np.float64)
        prefix = f"{name}/{variant}/{mode}"
        self.fuel = np.asarray(arrays[f"{prefix}/fuel"], dtype=np.float64)
        self.exhaust = np.asarray(arrays[f"{prefix}/exh_T"], dtype=np.float64)
        humidity = np.asarray(arrays[f"{prefix}/exh_Y"], dtype=np.float64)
        self.admissible = admissible
        ok = np.where(admissible[:, None], self.fuel, 1.0)  # placeholders where not admissible
        self.decided = admissible & rules.decided(ok, cfg.tie_exact_kg_per_h)
        self.clear = admissible & rules.clear(
            ok, cfg.tie_exact_kg_per_h, cfg.tie_practical_fraction
        )
        self.actual = rules.better_of_pair(ok)
        self.cascade = admissible & rules.cascade_in_front(ok, cfg.tie_exact_kg_per_h)
        self.capacity = capacity_rates(
            self.points, np.where(admissible[:, None], humidity, 0.0), config.factor(variant)
        )
        exchanger, approach = exchanger_of(mode)
        ambient = self.points[:, 0]
        args = (
            exchanger,
            self.exhaust,
            ambient,
            self.capacity["exhaust"],
            self.capacity["medium"],
            self.capacity["sink"],
            approach,
        )
        cap = self.points[:, 2:4].copy()
        limit = MODES[mode].htm_max_celsius
        if limit is not None:
            cap = np.minimum(cap, limit - PhysicalParameters().dt_min_k)
        self.choices = {
            "generalised": rules.generalised_choice(self.exhaust, self.capacity["sink"]),
            "estimate": rules.estimate_choice(*rules.estimated_recovery(*args)),
            "estimate_with_caps": rules.estimate_choice(
                *rules.estimated_recovery(*args, sink_cap_celsius=cap)
            ),
            "worded": rules.worded_choice(self.exhaust, WORDED_RULE_THRESHOLD_K[f"W:{mode}"]),
        }
        self.usable = rules.usable_k(self.exhaust, ambient, _approach_of_the_physical_modes())

    def rates(self, mask: np.ndarray) -> dict[str, Any]:
        return {rule: rules.hit_rate(c, self.actual, mask) for rule, c in self.choices.items()}


def _admissible(
    arrays: Mapping[str, np.ndarray], name: str, variant: str, max_rh: float
) -> tuple[np.ndarray, dict[str, Any]]:
    per_mode = {}
    errors = None
    for mode in MODE_NAMES:
        rh = np.asarray(arrays[f"{name}/{variant}/{mode}/exh_rh"], dtype=np.float64)
        err = np.asarray(arrays[f"{name}/{variant}/{mode}/error"], dtype=bool)
        per_mode[mode] = (rh <= max_rh).all(axis=1) & ~err
        errors = err if errors is None else errors | err
    mask = np.logical_and.reduce(list(per_mode.values()))
    disagreements = sum(int((m != per_mode[MODE_NAMES[0]]).sum()) for m in per_mode.values())
    assert errors is not None
    return mask, {
        "points": len(mask),
        "admissible": int(mask.sum()),
        "points_with_errors": int(errors.sum()),
        "mode_disagreements": disagreements,
    }


def _by_size_class(view: _View, config: CaseSizeConfig) -> list[dict[str, Any]]:
    log2 = view.points[:, 8]
    edges = np.linspace(
        np.log2(config.size_ratio.low), np.log2(config.size_ratio.high), config.size_classes + 1
    )
    index = np.clip(np.digitize(log2, edges) - 1, 0, config.size_classes - 1)
    out = []
    for k in range(config.size_classes):
        here = index == k
        mask = view.decided & here
        admissible = view.admissible & here
        rates = view.rates(mask)
        out.append(
            {
                "size_ratio_low": float(2.0 ** edges[k]),
                "size_ratio_high": float(2.0 ** edges[k + 1]),
                "decided_points": int(mask.sum()),
                "case_1_better_share": float((view.actual[mask] == 1).mean())
                if mask.any()
                else None,
                **{rule: rates[rule]["rate"] for rule in rates},
                "cascade_in_front_share": float(view.cascade[admissible].mean())
                if admissible.any()
                else None,
            }
        )
    return out


def _where_generalised_crosses(view: _View, config: CaseSizeConfig) -> dict[str, Any]:
    crossing = view.decided & (view.choices["generalised"] == 2)
    ratio = _usable_ratio(view.usable, view.exhaust)
    edges = [*config.usable_ratio_edges, np.inf]
    classes = []
    for low, high in pairwise(edges):
        mask = crossing & (ratio >= low) & (ratio < high)
        label = f"{low:g} to {high:g}" if np.isfinite(high) else f"above {low:g}"
        classes.append(
            {
                "usable_ratio": label,
                **rules.hit_rate(view.choices["generalised"], view.actual, mask),
            }
        )
    mask = crossing & ~np.isfinite(ratio)
    classes.append(
        {
            "usable_ratio": "colder exhaust not usable",
            **rules.hit_rate(view.choices["generalised"], view.actual, mask),
        }
    )
    staying = view.decided & (view.choices["generalised"] == 1)
    return {
        "crossing": rules.hit_rate(view.choices["generalised"], view.actual, crossing),
        "not_crossing": rules.hit_rate(view.choices["generalised"], view.actual, staying),
        "crossing_by_usable_ratio": classes,
    }


def _cost(view: _View) -> dict[str, Any]:
    choices = {
        **view.choices,
        "always_case_1": np.ones(len(view.fuel), dtype=int),
        "always_case_2": np.full(len(view.fuel), 2),
    }
    fuel = np.where(view.admissible[:, None], view.fuel, 1.0)
    return {
        rule: rules.rule_cost(choice, fuel, view.admissible) for rule, choice in choices.items()
    }


def analyse(
    arrays: Mapping[str, np.ndarray], config: CaseSizeConfig, run_controls: Mapping[str, Any]
) -> dict[str, Any]:
    """Readings G and E per mode on the test stream, and everything reported without a reading.

    ``run_controls``: the controls of the run artifact (``a_workbook_ratio``, ``b_scale``,
    ``point_errors``, ``failed_units``). If control (a) or (b) failed, or a unit is missing,
    ``read`` is false and the codes must not be cited.
    """
    max_rh = config.ranking.max_exhaust_relative_humidity
    masks: dict[tuple[str, str], np.ndarray] = {}
    sets: dict[str, Any] = {}
    for name in ("box", "test"):
        for variant in config.variants(name):
            masks[name, variant], sets[f"{name}/{variant}"] = _admissible(
                arrays, name, variant, max_rh
            )

    modes: dict[str, Any] = {}
    found: dict[str, dict[str, str]] = {"G": {}, "E": {}}
    for mode in MODE_NAMES:
        test = _View(arrays, config, "test", MAIN_VARIANT, mode, masks["test", MAIN_VARIANT])
        box = _View(arrays, config, "box", MAIN_VARIANT, mode, masks["box", MAIN_VARIANT])
        rates = test.rates(test.decided)
        reading_g = rules.reading(rates["generalised"], config.hit_rate_reading, "G0", "G1")
        reading_e = rules.reading(rates["estimate"], config.hit_rate_reading, "E0", "E1")
        found["G"][mode], found["E"][mode] = reading_g["code"], reading_e["code"]
        variants = {}
        for variant in config.variants("test")[1:]:
            view = _View(arrays, config, "test", variant, mode, masks["test", variant])
            variants[variant] = {
                "admissible": int(view.admissible.sum()),
                "tied_share": float(1.0 - view.decided.sum() / max(view.admissible.sum(), 1)),
                **view.rates(view.decided),
            }
        modes[mode] = {
            "exchanger": exchanger_of(mode)[0],
            "reading_g": reading_g,
            "reading_e": reading_e,
            "decided": rates,
            "clear": test.rates(test.clear),
            "box_decided": box.rates(box.decided),
            "case_1_better_share": float((test.actual[test.decided] == 1).mean()),
            "tied_share": float(1.0 - test.decided.sum() / max(test.admissible.sum(), 1)),
            "by_size_class": _by_size_class(test, config),
            "generalised_rule": _where_generalised_crosses(test, config),
            "cost_percent_of_the_better_saving": _cost(test),
            "cascade_in_front_share": float(test.cascade[test.admissible].mean()),
            "tree": _fit_tree(
                config,
                (
                    tree_features(box.points, box.exhaust, box.capacity["sink"])[box.decided],
                    box.actual[box.decided] == 1,
                ),
                (
                    tree_features(test.points, test.exhaust, test.capacity["sink"])[test.decided],
                    test.actual[test.decided] == 1,
                ),
            ),
            "circuit_variants": variants,
        }

    read = bool(
        run_controls["a_workbook_ratio"]["held"]
        and run_controls["b_scale"]["held"]
        and not run_controls["failed_units"]
    )
    checks = {
        key: {
            mode: {
                "predicted": PREDICTIONS[key][mode],
                "found": found[key][mode],
                "confirmed": PREDICTIONS[key][mode] == found[key][mode],
            }
            for mode in MODE_NAMES
        }
        for key in ("G", "E")
    }
    return {
        "test_set": "own Sobol stream 'test', main circuit variant, decided admissible points",
        "main_mode": MAIN_MODE,
        "read": read,
        "controls": dict(run_controls),
        "sets": sets,
        "tree_features": list(TREE_FEATURES),
        "modes": modes,
        "predictions": checks,
    }
