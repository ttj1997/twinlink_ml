"""Case-size study: design, flows of a point, rules, units of the run, analysis.

No partner file and no plant value: the study uses the committed values of the workbook
(docs/11 section 13.1) only.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from twinlink_ml.case_ranking.evaluator import MODES, FlowsheetCaseEvaluator
from twinlink_ml.case_ranking.workbook import WORKBOOK, WORKBOOK_POINT
from twinlink_ml.case_size import analysis, rules, study
from twinlink_ml.case_size.config import MAIN_VARIANT, CaseSizeConfig, load_config, variant_name
from twinlink_ml.case_size.design import (
    INPUT_NAMES,
    WORKBOOK_SIZE_RATIO,
    constants_for,
    size_ratio,
    sobol_points,
)

RUNS = Path(__file__).resolve().parents[1] / "artifacts" / "runs"
EXACT, FRACTION = 1e-9, 0.01


@pytest.fixture(scope="module")
def config() -> CaseSizeConfig:
    return load_config()


@pytest.fixture(scope="module")
def small(config) -> CaseSizeConfig:
    """The study with a handful of points (same box, seeds and variants)."""
    return replace(config, points={"box": 64, "test": 32}, chunk_points=16, control_points=2)


# ----------------------------------------------------------------------------- configuration
def test_configuration(config) -> None:
    assert (config.size_ratio.low, config.size_ratio.high) == (0.5, 2.0)
    assert config.points == {"box": 16384, "test": 8192}
    assert config.hit_rate_reading == config.ranking.rule_accuracy_reading == 0.95
    assert config.variants("box") == (MAIN_VARIANT,)
    assert config.variants("test") == (MAIN_VARIANT, "circuits_x0.5", "circuits_x2")
    assert config.factor(MAIN_VARIANT) == 1.0
    assert config.factor(variant_name(0.5)) == 0.5
    assert config.set_seed("test") == config.set_seed("box") + 100
    assert len(config.fingerprint) == 16
    assert replace(config, raw={**config.raw, "version": 2}).fingerprint != config.fingerprint
    # what is taken over from Befund 121 is not repeated in the YAML of this study
    assert "box" not in config.raw
    assert "ties" not in config.raw


# ----------------------------------------------------------------------------- design
def test_design_has_nine_columns_in_the_box(config) -> None:
    assert len(INPUT_NAMES) == 9
    assert INPUT_NAMES[-1] == "log2_size_ratio"
    x = sobol_points(config.ranking.box, config.size_ratio, 256, 1)
    assert x.shape == (256, 9)
    assert np.all(x[:, :8] >= config.ranking.box.low)
    assert np.all(x[:, :8] <= config.ranking.box.high)
    q = size_ratio(x)
    assert q.min() >= 0.5
    assert q.max() <= 2.0
    assert abs(np.mean(np.log2(q))) < 0.02  # uniform in the logarithm, symmetric about 1
    assert np.array_equal(sobol_points(config.ranking.box, config.size_ratio, 64, 1), x[:64])
    assert not np.array_equal(sobol_points(config.ranking.box, config.size_ratio, 64, 2), x[:64])
    assert not np.array_equal(
        study.set_points(config, "box")[:8], study.set_points(config, "test")[:8]
    )


def test_flows_of_a_size_ratio() -> None:
    at_workbook = constants_for(WORKBOOK_SIZE_RATIO)
    assert at_workbook.air_kg_per_h == pytest.approx(WORKBOOK.air_kg_per_h, rel=1e-14)
    assert at_workbook.htm_flow_kg_per_h == pytest.approx(WORKBOOK.htm_flow_kg_per_h, rel=1e-14)
    assert at_workbook.material == WORKBOOK.material
    double = constants_for(2.0)
    assert sum(double.air_kg_per_h) == pytest.approx(sum(WORKBOOK.air_kg_per_h))
    assert double.air_kg_per_h[1] == pytest.approx(2.0 * double.air_kg_per_h[0])
    # each circuit keeps the flow per kg of dry air of its own line that the workbook has
    assert double.htm_flow_kg_per_h[0] / double.air_kg_per_h[0] == pytest.approx(40.0 / 120.0)
    assert double.htm_flow_kg_per_h[1] / double.air_kg_per_h[1] == pytest.approx(30.0 / 100.0)
    half = constants_for(2.0, circuit_factor=0.5)
    assert half.htm_flow_kg_per_h == pytest.approx(tuple(0.5 * v for v in double.htm_flow_kg_per_h))
    assert constants_for(2.0, total_air_kg_per_h=440.0).air_kg_per_h == pytest.approx(
        tuple(2.0 * v for v in double.air_kg_per_h)
    )
    with pytest.raises(ValueError):
        constants_for(0.0)


# ----------------------------------------------------------------------------- rules
def test_conductances() -> None:
    one = np.array([1.0])
    # medium with the largest capacity rate: both approaches bind
    assert rules.conductance_counter_current(one, 1.37 * one, one)[0] == pytest.approx(
        1.0 / (2.0 - 1.0 / 1.37)
    )
    # hot gas < medium < cold gas: the hot gas is used completely
    assert rules.conductance_counter_current(one, 1.37 * one, 1.5 * one)[0] == pytest.approx(1.0)
    # cold gas < medium < hot gas: the cold gas limits
    assert rules.conductance_counter_current(1.5 * one, 1.2 * one, one)[0] == pytest.approx(1.0)
    # medium with the smallest capacity rate limits
    assert rules.conductance_counter_current(one, 0.4 * one, 1.5 * one)[0] == pytest.approx(0.4)
    # continuous where the medium equals the larger gas
    assert rules.conductance_counter_current(one, 1.5 * one, 1.5 * one)[0] == pytest.approx(1.0)
    assert rules.conductance_equal_outlet(one, 2.0 * one, 4.0 * one)[0] == pytest.approx(1.0 / 1.75)


def test_estimate_shows_the_matching_bonus_of_the_own_pairing() -> None:
    """The hand estimate of the design: line 2 larger by 1.5, circuits growing with their lines."""
    capacity = np.array([[1.0, 1.5]])
    medium = np.array([[1.37, 1.23 * 1.5]])
    ambient = np.array([10.0])

    def recovery(t1: float, t2: float) -> tuple[float, float]:
        q1, q2 = rules.estimated_recovery(
            "counter_current", np.array([[t1, t2]]), ambient, capacity, medium, capacity, 20.0
        )
        return float(q1[0]), float(q2[0])

    own, crossed = recovery(130.0, 30.0)  # usable 100 K and 0 K: only exhaust 1 counts
    assert own == pytest.approx(100.0 / (2.0 - 1.0 / 1.37))
    assert crossed == pytest.approx(100.0)
    own, crossed = recovery(30.0, 130.0)  # only exhaust 2 counts
    assert own == pytest.approx(100.0 * 1.5 / (2.0 - 1.0 / 1.23))
    assert crossed == pytest.approx(100.0 / (1.0 + 1.0 / 1.5 - 1.0 / 1.845))
    # exhaust 1 warmer and line 2 larger: the generalised rule crosses ...
    exhaust = np.array([[90.0, 80.0]])
    assert rules.generalised_choice(exhaust, capacity)[0] == 2
    # ... but the own pairing recovers more until exhaust 1 is clearly warmer
    assert (
        rules.estimate_choice(
            *rules.estimated_recovery(
                "counter_current", exhaust, ambient, capacity, medium, capacity, 20.0
            )
        )[0]
        == 1
    )
    far = np.array([[150.0, 60.0]])  # usable 120 K against 30 K
    assert (
        rules.estimate_choice(
            *rules.estimated_recovery(
                "counter_current", far, ambient, capacity, medium, capacity, 20.0
            )
        )[0]
        == 2
    )


def test_estimate_of_the_partner_exchanger_and_caps() -> None:
    capacity = np.array([[1.0, 2.0]])
    medium = np.array([[1.0, 2.0]])
    exhaust = np.array([[110.0, 5.0]])
    ambient = np.array([10.0])
    q1, q2 = rules.estimated_recovery(
        "equal_outlet", exhaust, ambient, capacity, medium, capacity, 20.0
    )
    assert q1[0] == pytest.approx(100.0 / 3.0 - 5.0 / 1.5)  # a colder exhaust takes heat away
    assert q2[0] == pytest.approx(100.0 / 2.5 - 5.0 / 2.0)
    capped, _ = rules.estimated_recovery(
        "counter_current",
        np.array([[200.0, 200.0]]),
        ambient,
        capacity,
        10.0 * capacity,
        capacity,
        20.0,
        sink_cap_celsius=np.array([[60.0, 300.0]]),
    )
    uncapped, _ = rules.estimated_recovery(
        "counter_current",
        np.array([[200.0, 200.0]]),
        ambient,
        capacity,
        10.0 * capacity,
        capacity,
        20.0,
    )
    assert capped[0] == pytest.approx(1.0 * 50.0 + uncapped[0] * 2.0 / 3.0)
    with pytest.raises(ValueError):
        rules.estimated_recovery("direct", exhaust, ambient, capacity, medium, capacity, 20.0)  # type: ignore[arg-type]
    assert rules.usable_k(exhaust, ambient, 20.0).tolist() == [[80.0, -25.0]]


def test_choices_hit_rates_and_cost() -> None:
    fuel = np.array(
        [
            [10.0, 8.0, 9.0, 9.5, 9.5, 9.5, 9.5],  # case 1 better
            [10.0, 9.0, 8.0, 9.5, 9.5, 9.5, 9.5],  # case 2 better
            [10.0, 8.0, 8.0, 9.5, 9.5, 9.5, 9.5],  # exact tie
            [10.0, 8.0, 8.001, 7.0, 9.5, 9.5, 9.5],  # decided, practical tie, a cascade in front
        ]
    )
    assert rules.better_of_pair(fuel).tolist() == [1, 2, 2, 1]
    assert rules.decided(fuel, EXACT).tolist() == [True, True, False, True]
    assert rules.clear(fuel, EXACT, FRACTION).tolist() == [True, True, False, False]
    assert rules.cascade_in_front(fuel, EXACT).tolist() == [False, False, False, True]
    exhaust = np.array([[90.0, 60.0], [60.0, 90.0], [70.0, 70.5], [70.0, 60.0]])
    larger_1 = np.tile([12.0, 10.0], (4, 1))
    assert rules.generalised_choice(exhaust, larger_1).tolist() == [1, 2, 2, 1]
    assert rules.generalised_choice(exhaust, larger_1[:, ::-1]).tolist() == [2, 1, 1, 2]
    assert rules.worded_choice(exhaust, -0.54).tolist() == [1, 2, 1, 1]
    actual = rules.better_of_pair(fuel)
    mask = rules.decided(fuel, EXACT)
    rate = rules.hit_rate(rules.generalised_choice(exhaust, larger_1[:, ::-1]), actual, mask)
    assert (rate["n"], rate["hits"], rate["rate"]) == (3, 0, 0.0)
    assert rate["ci95"][0] == 0.0
    good = rules.hit_rate(rules.generalised_choice(exhaust, larger_1), actual, mask)
    assert rules.reading(good, 0.95, "G0", "G1")["code"] == "G0"
    assert rules.reading(good, 0.95, "G0", "G1")["at_threshold"]  # three points say little
    assert rules.reading(rate, 0.95, "G0", "G1")["code"] == "G1"
    with pytest.raises(ValueError):
        rules.reading(rules.hit_rate(actual, actual, np.zeros(4, dtype=bool)), 0.95, "G0", "G1")
    cost = rules.rule_cost(np.array([2, 2, 2, 2]), fuel, np.ones(4, dtype=bool))
    assert cost["n"] == 4
    assert cost["max"] == pytest.approx(50.0)  # point 1: 1 kg/h more of a saving of 2 kg/h
    assert cost["median"] == pytest.approx(0.025)
    assert rules.rule_cost(actual, fuel, np.ones(4, dtype=bool))["max"] == 0.0
    with pytest.raises(ValueError):
        rules.better_of_pair(fuel[:, :6])


# ----------------------------------------------------------------------------- units of the run
def test_point_at_the_workbook_ratio_is_the_point_of_befund_121() -> None:
    row = np.append(WORKBOOK_POINT.as_array(), np.log2(WORKBOOK_SIZE_RATIO))
    ours = study.evaluate_point(row)
    assert set(ours) == set(MODES)
    for mode in MODES:
        reference = FlowsheetCaseEvaluator(MODES[mode]).evaluate(WORKBOOK_POINT)
        assert ours[mode]["fuel"] == pytest.approx(reference.fuel(), rel=1e-12)
        assert ours[mode]["exh_T"] == pytest.approx(reference.exhaust_celsius, rel=1e-12)
    # the size of a line does not change its dryer exhaust
    larger = study.evaluate_point(np.append(WORKBOOK_POINT.as_array(), 1.0))
    assert larger["partner"]["exh_T"] == pytest.approx(ours["partner"]["exh_T"], rel=1e-12)
    assert larger["partner"]["fuel"] != pytest.approx(ours["partner"]["fuel"], rel=1e-6)


def test_units_controls_and_arrays(small) -> None:
    tasks = study.task_list(small)
    assert len(tasks) == 4 + 3 * 2
    assert tasks[0] == ("box", MAIN_VARIANT, 0)
    assert study.task_key(tasks[-1]) == "test/circuits_x2/1"
    assert study.task_points(small, tasks[0], dry_run=False).shape == (16, 9)
    assert study.task_points(small, tasks[0], dry_run=True).shape == (2, 9)
    assert np.array_equal(
        study.task_points(small, ("box", MAIN_VARIANT, 1), dry_run=False),
        study.set_points(small, "box")[16:32],
    )
    controls = study.controls(small)
    assert controls["points"] == 2
    assert controls["a_workbook_ratio"]["held"]
    assert controls["b_scale"]["held"]
    result = study.run_task(small, ("test", "circuits_x0.5", 0), dry_run=True)
    assert result["point_errors"] == 0
    assert len(result["records"]) == 2
    assert set(result["records"][0]) == set(MODES)
    json.dumps(result)  # a unit goes into the cache as JSON


@pytest.fixture(scope="module")
def arrays(small) -> dict[str, np.ndarray]:
    results = {
        study.task_key(t): study.run_task(small, t, dry_run=False) for t in study.task_list(small)
    }
    return study.assemble(small, results)


def test_arrays_of_the_artifact(small, arrays) -> None:
    assert arrays["box/points"].shape == (64, 9)
    assert arrays["test/points"].shape == (32, 9)
    for variant in small.variants("test"):
        for mode in MODES:
            prefix = f"test/{variant}/{mode}"
            assert arrays[f"{prefix}/fuel"].shape == (32, 7)
            assert arrays[f"{prefix}/exh_T"].shape == (32, 2)
            assert arrays[f"{prefix}/exh_Y"].dtype == np.float32
            assert not arrays[f"{prefix}/error"].any()
    # the circuits change the recovery, not the dryers
    main = arrays["test/main/partner/fuel"]
    half = arrays["test/circuits_x0.5/partner/fuel"]
    assert np.allclose(main[:, 0], half[:, 0])
    assert not np.allclose(main[:, 1], half[:, 1])
    assert np.array_equal(
        arrays["test/main/partner/exh_T"], arrays["test/circuits_x2/partner/exh_T"]
    )
    rates = study.capacity_rates(arrays["test/points"], arrays["test/main/partner/exh_Y"])
    q = size_ratio(arrays["test/points"])
    assert rates["sink"][:, 1] / rates["sink"][:, 0] == pytest.approx(q)
    assert np.all(rates["exhaust"] > rates["sink"])  # the exhaust carries the evaporated water
    assert np.all(rates["medium"][:, 0] / rates["sink"][:, 0] > 1.0)
    halved = study.capacity_rates(arrays["test/points"], arrays["test/main/partner/exh_Y"], 0.5)
    assert halved["medium"] == pytest.approx(0.5 * rates["medium"])


# ----------------------------------------------------------------------------- analysis
def test_exchangers_of_the_modes() -> None:
    assert analysis.exchanger_of("partner") == ("equal_outlet", 0.0)
    assert analysis.exchanger_of("physical_unpressurised_95") == ("counter_current", 20.0)
    assert analysis.exchanger_of("physical_pressurised") == ("counter_current", 20.0)
    assert analysis.PREDICTIONS["G"] == dict.fromkeys(MODES, "G1")
    assert analysis.PREDICTIONS["E"] == dict.fromkeys(MODES, "E0")


def test_analysis_on_a_small_run(small, arrays) -> None:
    held = {"held": True}
    controls = {"a_workbook_ratio": held, "b_scale": held, "failed_units": [], "point_errors": 0}
    result = analysis.analyse(arrays, small, controls)
    json.dumps(result)
    assert result["read"] is True
    assert result["main_mode"] == "physical_unpressurised_95"
    assert set(result["modes"]) == set(MODES)
    assert set(result["sets"]) == {
        "box/main",
        "test/main",
        "test/circuits_x0.5",
        "test/circuits_x2",
    }
    assert result["sets"]["test/main"]["points"] == 32
    for mode, entry in result["modes"].items():
        g, e = entry["reading_g"], entry["reading_e"]
        assert g["code"] in ("G0", "G1")
        assert e["code"] in ("E0", "E1")
        assert g["n"] == e["n"] <= result["sets"]["test/main"]["admissible"]
        assert g["threshold"] == 0.95
        assert set(entry["decided"]) == {"generalised", "estimate", "estimate_with_caps", "worded"}
        assert len(entry["by_size_class"]) == small.size_classes
        assert sum(row["decided_points"] for row in entry["by_size_class"]) == g["n"]
        crossing = entry["generalised_rule"]
        assert crossing["crossing"]["n"] + crossing["not_crossing"]["n"] == g["n"]
        assert (
            sum(c["n"] for c in crossing["crossing_by_usable_ratio"]) == crossing["crossing"]["n"]
        )
        cost = entry["cost_percent_of_the_better_saving"]
        assert cost["always_case_1"]["max"] >= 0.0
        assert set(entry["circuit_variants"]) == {"circuits_x0.5", "circuits_x2"}
        check = result["predictions"]["G"][mode]
        assert check["confirmed"] == (check["predicted"] == check["found"])
    failed = analysis.analyse(arrays, small, {**controls, "b_scale": {"held": False}})
    assert failed["read"] is False
    missing = analysis.analyse(
        arrays, small, {**controls, "failed_units": [{"task": ["box", "main", 0]}]}
    )
    assert missing["read"] is False


def test_tree_features(small, arrays) -> None:
    points = arrays["test/points"]
    exhaust = arrays["test/main/partner/exh_T"]
    rates = study.capacity_rates(points, arrays["test/main/partner/exh_Y"])
    x = analysis.tree_features(points, exhaust, rates["sink"])
    assert x.shape == (32, len(analysis.TREE_FEATURES))
    assert np.array_equal(x[:, 0], points[:, 8])
    assert np.all(x[:, 4] >= 1.0)
    assert set(np.unique(x[:, 5])) <= {0.0, 1.0}


# ----------------------------------------------------------------------------- the artifacts
def test_artifacts_hold_the_numbers_of_the_document_and_of_the_lab_book_entry() -> None:
    run = json.loads((RUNS / "case_size_v1.json").read_text(encoding="utf-8"))
    art = json.loads((RUNS / "case_size_v1_analysis.json").read_text(encoding="utf-8"))
    assert run["provenance"]["git/dirty"] is False
    assert art["provenance"]["git/dirty"] is False
    assert art["run_dirty"] is False
    assert art["read"] is True
    controls = art["controls"]
    assert f"{controls['a_workbook_ratio']['max_relative_difference']:.1e}" == "5.0e-16"
    assert controls["b_scale"]["max_relative_difference"] == 0.0
    assert (controls["units_done"], controls["units_total"]) == (160, 160)
    assert controls["failed_units"] == []
    assert controls["point_errors"] == 0
    sets = art["sets"]
    assert (sets["box/main"]["points"], sets["box/main"]["admissible"]) == (16384, 8398)
    for name in ("test/main", "test/circuits_x0.5", "test/circuits_x2"):
        assert (sets[name]["points"], sets[name]["admissible"]) == (8192, 4211)
    assert all(s["mode_disagreements"] == 0 and s["points_with_errors"] == 0 for s in sets.values())
    arrays = np.load(RUNS / "case_size_v1.npz", allow_pickle=False)
    assert arrays["test/points"].shape == (8192, 9)
    assert arrays["box/main/partner/fuel"].shape == (16384, 7)

    modes = art["modes"]
    main, pressurised, partner = (
        modes["physical_unpressurised_95"],
        modes["physical_pressurised"],
        modes["partner"],
    )
    assert art["main_mode"] == "physical_unpressurised_95"

    def row(reading: dict) -> tuple:
        low, high = reading["ci95"]
        return (
            reading["n"],
            round(reading["rate"], 3),
            round(low, 3),
            round(high, 3),
            reading["code"],
            reading["at_threshold"],
        )

    assert row(main["reading_g"]) == (3998, 0.802, 0.789, 0.814, "G1", False)
    assert row(pressurised["reading_g"]) == (4200, 0.791, 0.779, 0.803, "G1", False)
    assert row(partner["reading_g"]) == (4211, 0.793, 0.780, 0.805, "G1", False)
    assert row(main["reading_e"]) == (3998, 0.956, 0.949, 0.962, "E0", True)
    assert row(pressurised["reading_e"]) == (4200, 0.941, 0.933, 0.948, "E1", False)
    assert row(partner["reading_e"]) == (4211, 0.997, 0.995, 0.998, "E0", False)
    assert partner["reading_e"]["n"] - partner["reading_e"]["hits"] == 13
    checks = art["predictions"]
    assert all(c["confirmed"] for c in checks["G"].values())
    assert [checks["E"][m]["confirmed"] for m in modes] == [True, True, False]
    assert list(modes) == ["partner", "physical_unpressurised_95", "physical_pressurised"]

    def rates(key: str, rule: str) -> list[float]:
        return [round(m[key][rule]["rate"], 3) for m in (main, pressurised, partner)]

    assert rates("clear", "generalised") == [0.803, 0.792, 0.807]
    assert rates("box_decided", "generalised") == [0.803, 0.789, 0.788]
    assert rates("decided", "worded") == [0.498, 0.522, 0.557]
    assert rates("decided", "estimate_with_caps") == [0.937, 0.980, 1.0]
    assert partner["decided"]["estimate_with_caps"]["hits"] == 4211
    assert [round(m["case_1_better_share"], 3) for m in (main, pressurised, partner)] == [
        0.688,
        0.692,
        0.698,
    ]
    for mode, staying, crossing in (
        (main, 0.992, 0.613),
        (pressurised, 0.989, 0.598),
        (partner, 0.996, 0.594),
    ):
        rule = mode["generalised_rule"]
        assert round(rule["not_crossing"]["rate"], 3) == staying
        assert round(rule["crossing"]["rate"], 3) == crossing

    classes = main["by_size_class"]
    assert [round(c["size_ratio_low"], 2) for c in classes] == [
        0.5,
        0.59,
        0.71,
        0.84,
        1.0,
        1.19,
        1.41,
        1.68,
    ]
    assert [round(c["generalised"], 3) for c in classes] == [
        0.643,
        0.698,
        0.878,
        0.979,
        0.905,
        0.917,
        0.8,
        0.639,
    ]
    assert [round(c["estimate"], 3) for c in classes] == [
        0.99,
        0.977,
        0.949,
        0.983,
        0.916,
        0.93,
        0.931,
        0.964,
    ]
    assert [round(c["worded"], 3) for c in classes] == [
        0.649,
        0.7,
        0.878,
        0.981,
        0.095,
        0.081,
        0.202,
        0.361,
    ]
    assert [round(c["case_1_better_share"], 3) for c in classes] == [
        0.94,
        0.862,
        0.729,
        0.557,
        0.486,
        0.483,
        0.624,
        0.764,
    ]
    by_ratio = main["generalised_rule"]["crossing_by_usable_ratio"]
    assert [c["usable_ratio"] for c in by_ratio] == [
        "1 to 1.25",
        "1.25 to 1.5",
        "1.5 to 2",
        "2 to 3",
        "above 3",
        "colder exhaust not usable",
    ]
    assert [c["n"] for c in by_ratio] == [305, 248, 371, 368, 583, 136]
    assert [round(c["rate"], 3) for c in by_ratio] == [0.2, 0.419, 0.488, 0.666, 0.895, 0.882]

    def cost(mode: dict, rule: str) -> tuple[float, float, float]:
        c = mode["cost_percent_of_the_better_saving"][rule]
        return round(c["mean"], 2), round(c["p95"], 2), round(c["max"], 2)

    expected = {
        "estimate": ((0.17, 0.0, 38.6), (0.78, 0.58, 69.19), (0.05, 0.0, 40.39)),
        "generalised": ((1.65, 12.88, 38.6), (2.03, 13.67, 69.19), (0.63, 4.6, 40.39)),
        "always_case_1": ((2.05, 13.34, 27.4), (1.71, 10.64, 27.33), (0.66, 4.29, 14.76)),
        "worded": ((5.07, 22.93, 49.25), (4.68, 22.5, 55.91), (1.75, 9.36, 23.74)),
        "always_case_2": ((9.2, 33.11, 72.74), (10.75, 39.54, 86.2), (4.23, 15.11, 71.85)),
    }
    for rule, values in expected.items():
        assert tuple(cost(m, rule) for m in (main, pressurised, partner)) == values
        median = [
            m["cost_percent_of_the_better_saving"][rule]["median"]
            for m in (main, pressurised, partner)
        ]
        assert all(v == 0.0 for v in median) == (rule != "always_case_2")
    assert [round(m["tree"]["test_accuracy"], 3) for m in (main, pressurised, partner)] == [
        0.881,
        0.872,
        0.894,
    ]
    assert main["cascade_in_front_share"] == pressurised["cascade_in_front_share"] == 0.0
    assert round(partner["cascade_in_front_share"], 3) == 0.019
    outer = partner["by_size_class"]
    assert (
        round(outer[0]["cascade_in_front_share"], 3),
        round(outer[-1]["cascade_in_front_share"], 3),
    ) == (0.06, 0.083)

    def variant(mode: dict, name: str) -> tuple[float, float, float]:
        v = mode["circuit_variants"][name]
        return (
            round(v["tied_share"], 3),
            round(v["generalised"]["rate"], 3),
            round(v["estimate"]["rate"], 3),
        )

    assert variant(main, "circuits_x0.5") == (0.629, 0.536, 1.0)
    assert variant(pressurised, "circuits_x0.5") == (0.578, 0.553, 1.0)
    assert variant(partner, "circuits_x0.5") == (0.0, 0.772, 0.999)
    assert variant(main, "circuits_x2") == (0.02, 0.886, 0.953)
    assert variant(pressurised, "circuits_x2") == (0.003, 0.868, 0.954)
    assert variant(partner, "circuits_x2") == (0.0, 0.804, 0.993)
