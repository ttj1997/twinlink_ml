"""Tests of the pre-registered reading of the RL arm (``scripts/analyze_dynamic_headroom_rl.py``).

Synthetic artifacts with known energies: feasibility comes before cost, the cost class follows the
paired test against R1, K1 needs an admissible algorithm in class C+.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "analyze_dynamic_headroom_rl.py"
spec = importlib.util.spec_from_file_location("analyze_dynamic_headroom_rl", SCRIPT)
assert spec is not None
assert spec.loader is not None
analysis = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = analysis
spec.loader.exec_module(analysis)

NAMES = ["observed/ambient/00", "observed/ambient/01", "observed/throughput/00"]
KINDS = ["ambient", "ambient", "throughput"]
BEFUND_105 = {
    "observed": {
        "pooled": {"g13": {"median": 0.0055}, "g12": {"median": 0.0151}, "g10": {"median": 0.0893}}
    }
}


def _records(energies: list[float], *, violation: float = 0.0) -> list[dict[str, Any]]:
    return [
        {
            "scenario": name,
            "kind": kind,
            "energy_kwh": energy,
            "co2_kg": 0.2 * energy,
            "max_violation": violation,
            "max_bed_temperature": 45.0,
        }
        for name, kind, energy in zip(NAMES, KINDS, energies, strict=True)
    ]


def _agent(
    algorithm: str, seed: int, factor: float, *, converged: bool = True, margin: float = 0.004
) -> dict[str, Any]:
    energies = [factor * e for e in (10.0, 20.0, 30.0)]
    evaluations = [
        {"margin": 0.0, "feasible": False},
        {"margin": margin, "feasible": converged},
        {"margin": 0.05, "feasible": converged},
    ]
    return {
        "algorithm": algorithm,
        "seed": seed,
        "search": {"margin": margin if converged else 0.05, "converged": converged},
        "evaluations": evaluations,
        "records": _records(energies),
        "learning_curve": [
            {"energy_kwh_total": 61.0, "n_violating": 2},
            {"energy_kwh_total": 60.0, "n_violating": 0},
        ],
        "final_commands": {"inlet_std": 4.0, "gas_velocity_std": 0.1},
    }


def _artifact(factors: dict[str, list[float]], **kwargs: Any) -> dict[str, Any]:
    rl = {
        f"rl|{algorithm}|{seed}": _agent(algorithm, seed, factor, **kwargs)
        for algorithm, values in factors.items()
        for seed, factor in enumerate(values)
    }
    return {
        "test_set": {"scenarios": NAMES},
        "algorithms": list(factors),
        "seeds": [0, 1, 2],
        "cuts": {"seeds_cut": False, "rounds_cut": False},
        "errors": [],
        "reference": {
            "steady_cold_starts": 8,
            "margins": {"R0": 0.04, "R1": 0.006},
            "records": {"R0": _records([11.0, 22.0, 33.0]), "R1": _records([10.0, 20.0, 30.0])},
        },
        "rl": rl,
        "decomposition": {key: {"R1_at_agent_margin": _records([9.95, 19.9, 29.85])} for key in rl},
    }


def test_agents_behind_r1_give_c_minus_and_k0() -> None:
    data = _artifact({"SAC": [1.02, 1.03, 1.025], "TD3": [1.05, 1.07, 1.06]})
    result = analysis.analyse(data, BEFUND_105)
    assert result["algorithms"]["SAC"]["admissible"]
    assert result["algorithms"]["SAC"]["cost_class"] == "C-"
    assert result["algorithms"]["TD3"]["cost_class"] == "C-"
    assert result["reading"]["class"] == "K0"
    agent = result["agents"]["rl|SAC|0"]
    assert agent["gap_to_r1"]["median"] == pytest.approx(-0.02)
    # margin share + policy share = gap (per scenario; the factors are uniform here)
    assert agent["margin_share"]["median"] + agent["policy_share"]["median"] == pytest.approx(-0.02)
    assert agent["share_of_setpoint_saving"] == pytest.approx((66.0 - 61.2) / 6.0)
    assert result["sac_against_td3"]["resolved"]
    assert result["reading"]["tests"] == 3


def test_agents_ahead_of_r1_give_c_plus_and_k1() -> None:
    data = _artifact({"SAC": [0.995, 0.994, 0.996], "TD3": [1.05, 1.07, 1.06]})
    result = analysis.analyse(data, BEFUND_105)
    assert result["algorithms"]["SAC"]["cost_class"] == "C+"
    assert result["reading"]["class"] == "K1"
    assert result["reading"]["algorithms_in_c_plus"] == ["SAC"]
    assert not result["algorithms"]["SAC"]["above_preview_bound_to_be_checked"]


def test_a_gain_above_the_preview_bound_is_flagged() -> None:
    data = _artifact({"SAC": [0.97, 0.971, 0.969], "TD3": [1.0, 1.01, 1.02]})
    result = analysis.analyse(data, BEFUND_105)
    assert result["algorithms"]["SAC"]["above_preview_bound_to_be_checked"]


def test_feasibility_comes_before_cost() -> None:
    """One infeasible seed: not admissible, K0 even though the feasible seeds are ahead of R1."""
    data = _artifact({"SAC": [0.99, 0.991, 0.992], "TD3": [0.99, 0.991, 0.992]})
    for algorithm in ("SAC", "TD3"):
        data["rl"][f"rl|{algorithm}|2"] = _agent(algorithm, 2, 0.99, converged=False)
        del data["decomposition"][f"rl|{algorithm}|2"]
    result = analysis.analyse(data, BEFUND_105)
    row = result["algorithms"]["SAC"]
    assert row["seeds_feasible"] == 2
    assert not row["admissible"]
    assert "test_against_r1" not in row  # fewer than three feasible seeds
    assert result["reading"]["class"] == "K0"
    assert result["sac_against_td3"] is None


def test_a_failed_unit_makes_the_algorithm_inadmissible() -> None:
    data = _artifact({"SAC": [0.99, 0.991, 0.992], "TD3": [0.99, 0.991, 0.992]})
    del data["rl"]["rl|TD3|1"]
    data["errors"] = [{"key": "rl|TD3|1", "error": "boom"}]
    result = analysis.analyse(data, BEFUND_105)
    assert result["algorithms"]["TD3"]["failed_units"] == ["rl|TD3|1"]
    assert not result["algorithms"]["TD3"]["admissible"]
    assert result["algorithms"]["SAC"]["admissible"]
    assert result["reading"]["class"] == "K1"


def test_feasible_margin_below_an_infeasible_one_is_counted() -> None:
    evaluations = [
        {"margin": 0.0, "feasible": False},
        {"margin": 0.01, "feasible": True},
        {"margin": 0.02, "feasible": False},
        {"margin": 0.03, "feasible": True},
    ]
    assert analysis._non_monotone(evaluations) == 1
    assert analysis._non_monotone(evaluations[:2]) == 0
