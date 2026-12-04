"""Analysis of the RL arm of the dynamic headroom problem -- with the reading fixed BEFORE the first run.

Input: ``artifacts/runs/<name>.json.gz`` of ``scripts/run_dynamic_headroom_rl.py`` (``--dry``: the
dry-run artifact, to exercise this script on all units before the main run; a dry-run analysis is
no result). Output: ``artifacts/runs/<name>[_dryrun]_analysis.json`` and a Markdown report on
stdout. Study document: ``docs/NN_dynamic_headroom_rl.md``.

Test set (always named): the 105 scenarios of the family "observed" of Befund 105 (24 h each,
``scenarios.seed`` of ``conf/headroom/dynamic_headroom.yaml``); the agents were trained on other
draws of the same generators.

Quantities (truth model, whole scenario ``s``)
-----------------------------------------------
``E_R1(s)``, ``E_R0(s)``
    Energy of R1 / R0 at their family-wide margins, with the cold multi-start of the steady
    optimiser (kWh, model total power as in Befund 105).
``m_ai``, ``E_ai(s)``
    Agent of algorithm ``a`` and seed ``i``: the smallest margin in the trained bracket at which
    its final policy keeps the path condition (and the bed-temperature limit) in all 105
    scenarios, and its energy at that margin.
``g_ai(s) = (E_R1(s) - E_ai(s)) / E_R1(s)``
    Positive: the agent needs less energy than the quasi-stationary set-point optimisation. Per
    agent the median over the scenarios, ``G_ai``; per algorithm the median and range of ``G_ai``
    over the seeds.
Decomposition of ``g_ai`` (as ``g13`` in Befund 105)
    margin share ``(E_R1(m_R1) - E_R1(m_ai)) / E_R1(m_R1)``, policy share ``(E_R1(m_ai) - E_ai) /
    E_R1(m_R1)``; the two add up to ``g_ai``. ``R1(m_ai)`` is only a point of the decomposition.
``share of the set-point saving``
    ``(sum E_R0 - sum E_ai) / (sum E_R0 - sum E_R1)`` over the 105 scenarios: 1 = as good as R1.

Pre-registered reading (fixed in this docstring before the first run)
--------------------------------------------------------------------
Per algorithm, in this order (CLAUDE.md: feasibility first, cost at the held constraint second):

1. **Feasibility.** An agent is feasible iff its margin search converged (a margin in
   ``[0, margin_range upper end]`` holds on all 105 scenarios). An algorithm is **admissible** iff
   every trained seed is feasible and no unit failed. The feasible shares of SAC and TD3 are
   compared before any cost.
2. **Cost at the held constraint**, on the feasible seeds: paired test over the seeds
   (``evaluation/paired_resolution.py``, two-sided, 95 %) of the total energy over the 105
   scenarios, agent against R1 (R1 is the same for every seed). With fewer than three feasible
   seeds no test is made.

   * **C-** -- resolved, the agents need MORE energy than R1: RL is behind the quasi-stationary
     set-point optimisation.
   * **C0** -- not resolved.
   * **C+** -- resolved, the agents need LESS energy than R1.

   The number reported with the class is the median (range) over the seeds of ``G_ai``.
3. **Reading of the study.** **K1** iff at least one algorithm is admissible AND in class C+;
   otherwise **K0**: in continuous operation of the laboratory line RL adds nothing over the
   quasi-stationary set-point optimisation, and decision (1) of Befund 105 (RL line for the
   granulator in continuous operation closed) stands. With K1 that decision is put before the
   project lead again.

Further fixed rules. The final policy is the one evaluated; the learning curve is reported and
used for no choice. The figures of R3 (``g13``) and R2 (``g12``) are read from the analysis
artifact of Befund 105 and stand next to the result as a description only: they were computed with
the warm-started steady optimiser (other initial states and R1 margin), so no test is made against
them; a median ``G`` of an algorithm above ``g12`` (the perfect-preview bound) is flagged "to be
checked". SAC against TD3: paired over the seeds (the two share the training families of a seed)
on the total energy, only if both are admissible. Reported per agent and named, without changing
the reading: a collapsed policy (standard deviation of the commands over all scenarios and
intervals below 0.1 K and 0.005 m/s), a learning curve that still moves (relative change of the
test energy between the last two curve points above 0.5 %), feasible margins below an infeasible
one in the search (the bisection assumes monotonicity), and every cut of the budget rule. Three
tests at most (two against R1, one between the algorithms), no multiplicity correction. CO2 is
reported alongside, not used for the reading.
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS / "verify"))

from _common import RUNS_DIR, provenance  # noqa: E402

from twinlink_ml.evaluation.paired_resolution import paired_comparison  # noqa: E402

BEFUND_105_ANALYSIS = "dynamic_headroom_v2_analysis.json"
CONFIDENCE = 0.95
MIN_SEEDS_FOR_TEST = 3
COLLAPSE_INLET_STD_K = 0.1
COLLAPSE_GAS_STD_M_PER_S = 0.005
CURVE_MOVING_RELATIVE = 0.005


def stats(values: Any) -> dict[str, float]:
    """Median, range and mean."""
    values = np.asarray(values, dtype=float)
    return {
        "median": float(np.median(values)),
        "min": float(values.min()),
        "max": float(values.max()),
        "mean": float(values.mean()),
        "n": int(values.size),
    }


def cost_class(comparison: Any) -> str:
    """C- / C0 / C+ from the paired comparison (reference R1, candidate the agents)."""
    if comparison is None or not comparison.is_resolved:
        return "C0"
    return "C+" if comparison.mean_difference > 0.0 else "C-"


def _energy(records: list[dict[str, Any]], names: list[str], field: str = "energy_kwh") -> Any:
    by_name = {r["scenario"]: r for r in records}
    return np.array([by_name[n][field] for n in names])


def _non_monotone(evaluations: list[dict[str, Any]]) -> int:
    """Feasible margins that lie below an infeasible one."""
    ordered = sorted(evaluations, key=lambda e: e["margin"])
    infeasible = [e["margin"] for e in ordered if not e["feasible"]]
    if not infeasible:
        return 0
    return sum(1 for e in ordered if e["feasible"] and e["margin"] < max(infeasible))


def agent_analysis(
    result: dict[str, Any],
    names: list[str],
    kinds: list[str],
    e_r0: Any,
    e_r1: Any,
    co2_r1: Any,
    decomposition: dict[str, Any] | None,
) -> dict[str, Any]:
    """Everything reported for one agent."""
    search = result["search"]
    energy = _energy(result["records"], names)
    co2 = _energy(result["records"], names, "co2_kg")
    gap = (e_r1 - energy) / e_r1
    curve = [float(point["energy_kwh_total"]) for point in result["learning_curve"]]
    moving = (
        abs(curve[-1] - curve[-2]) / abs(curve[-2]) > CURVE_MOVING_RELATIVE
        if len(curve) >= 2
        else None
    )
    commands = result["final_commands"]
    out: dict[str, Any] = {
        "algorithm": result["algorithm"],
        "seed": result["seed"],
        "feasible": bool(search["converged"]),
        "margin": float(search["margin"]),
        "evaluations": len(result["evaluations"]),
        "non_monotone_evaluations": _non_monotone(result["evaluations"]),
        "energy_kwh_total": float(energy.sum()),
        "gap_to_r1": stats(gap),
        "gap_to_r1_by_type": {
            kind: stats(gap[np.array([k == kind for k in kinds])]) for kind in sorted(set(kinds))
        },
        "gap_to_r1_co2": stats((co2_r1 - co2) / co2_r1),
        "share_of_setpoint_saving": float((e_r0.sum() - energy.sum()) / (e_r0.sum() - e_r1.sum())),
        "max_violation": float(max(r["max_violation"] for r in result["records"])),
        "max_bed_temperature": float(max(r["max_bed_temperature"] for r in result["records"])),
        "collapsed": bool(
            commands["inlet_std"] < COLLAPSE_INLET_STD_K
            and commands["gas_velocity_std"] < COLLAPSE_GAS_STD_M_PER_S
        ),
        "final_commands": commands,
        "learning_curve_energy_kwh_total": curve,
        "learning_curve_violating": [int(p["n_violating"]) for p in result["learning_curve"]],
        "learning_curve_still_moving": moving,
        "per_scenario_gap": [float(v) for v in gap],
    }
    if decomposition is not None:
        e_r1_at = _energy(decomposition["R1_at_agent_margin"], names)
        out["margin_share"] = stats((e_r1 - e_r1_at) / e_r1)
        out["policy_share"] = stats((e_r1_at - energy) / e_r1)
    return out


def algorithm_analysis(
    algorithm: str,
    agents: list[dict[str, Any]],
    seeds: list[int],
    failed: list[str],
    e_r1_total: float,
) -> dict[str, Any]:
    """Feasibility and cost class of one algorithm."""
    feasible = [a for a in agents if a["feasible"]]
    admissible = len(feasible) == len(seeds) and not failed
    out: dict[str, Any] = {
        "seeds_trained": len(seeds),
        "seeds_feasible": len(feasible),
        "feasible_share": len(feasible) / len(seeds),
        "failed_units": failed,
        "admissible": admissible,
        "margins": {str(a["seed"]): a["margin"] for a in agents},
        "collapsed_seeds": [a["seed"] for a in agents if a["collapsed"]],
        "seeds_with_moving_curve": [a["seed"] for a in agents if a["learning_curve_still_moving"]],
        "non_monotone_evaluations": int(sum(a["non_monotone_evaluations"] for a in agents)),
    }
    comparison = None
    if feasible:
        out["median_gap_to_r1"] = stats([a["gap_to_r1"]["median"] for a in feasible])
        out["share_of_setpoint_saving"] = stats([a["share_of_setpoint_saving"] for a in feasible])
        if all("margin_share" in a for a in feasible):
            out["margin_share"] = stats([a["margin_share"]["median"] for a in feasible])
            out["policy_share"] = stats([a["policy_share"]["median"] for a in feasible])
    if len(feasible) >= MIN_SEEDS_FOR_TEST:
        comparison = paired_comparison(
            {a["seed"]: a["energy_kwh_total"] for a in feasible},
            {a["seed"]: e_r1_total for a in feasible},
            candidate_label=algorithm,
            reference_label="R1",
            confidence=CONFIDENCE,
        )
        out["test_against_r1"] = {
            "metric": "total energy over the 105 test scenarios, kWh",
            "statement": comparison.statement,
            "mean_difference_kwh": comparison.mean_difference,
            "threshold_kwh": comparison.threshold,
            "p_value": comparison.p_value,
            "resolved": comparison.is_resolved,
            "n_pairs": comparison.n_pairs,
        }
    out["cost_class"] = cost_class(comparison) if feasible else None
    return out


def analyse(data: dict[str, Any], befund_105: dict[str, Any]) -> dict[str, Any]:
    """The whole analysis of one artifact."""
    names = data["test_set"]["scenarios"]
    reference = data["reference"]
    kinds = [r["kind"] for r in reference["records"]["R1"]]
    e_r0 = _energy(reference["records"]["R0"], names)
    e_r1 = _energy(reference["records"]["R1"], names)
    co2_r1 = _energy(reference["records"]["R1"], names, "co2_kg")
    failed_keys = [e["key"] for e in data["errors"]]
    agents: dict[str, dict[str, Any]] = {}
    for key, result in data["rl"].items():
        agents[key] = agent_analysis(
            result, names, kinds, e_r0, e_r1, co2_r1, data.get("decomposition", {}).get(key)
        )
    algorithms: dict[str, Any] = {}
    for algorithm in data["algorithms"]:
        mine = [a for a in agents.values() if a["algorithm"] == algorithm]
        failed = [k for k in failed_keys if k.split("|")[1] == algorithm]
        algorithms[algorithm] = algorithm_analysis(
            algorithm, mine, data["seeds"], failed, float(e_r1.sum())
        )
    pooled_105 = befund_105["observed"]["pooled"]
    g13, g12 = float(pooled_105["g13"]["median"]), float(pooled_105["g12"]["median"])
    for row in algorithms.values():
        median = row.get("median_gap_to_r1", {}).get("median")
        row["above_preview_bound_to_be_checked"] = bool(median is not None and median > g12)
    between = None
    admissible = [a for a, row in algorithms.items() if row["admissible"]]
    if set(admissible) >= {"SAC", "TD3"} and len(data["seeds"]) >= MIN_SEEDS_FOR_TEST:
        comparison = paired_comparison(
            {a["seed"]: a["energy_kwh_total"] for a in agents.values() if a["algorithm"] == "TD3"},
            {a["seed"]: a["energy_kwh_total"] for a in agents.values() if a["algorithm"] == "SAC"},
            candidate_label="TD3",
            reference_label="SAC",
            confidence=CONFIDENCE,
        )
        between = {"statement": comparison.statement, "resolved": comparison.is_resolved}
    k1 = [a for a in admissible if algorithms[a]["cost_class"] == "C+"]
    return {
        "test_set": "105 scenarios of the family observed of Befund 105 (24 h each)",
        "reference": {
            "steady_cold_starts": reference["steady_cold_starts"],
            "margins": reference["margins"],
            "energy_kwh_total": {"R0": float(e_r0.sum()), "R1": float(e_r1.sum())},
            "g10": stats((e_r0 - e_r1) / e_r0),
        },
        "befund_105": {
            "artifact": BEFUND_105_ANALYSIS,
            "g13_median": g13,
            "g12_median": g12,
            "g10_median": float(pooled_105["g10"]["median"]),
            "note": "warm-started steady optimiser; description only, no test against it",
        },
        "agents": agents,
        "algorithms": algorithms,
        "sac_against_td3": between,
        "reading": {
            "class": "K1" if k1 else "K0",
            "algorithms_admissible": admissible,
            "algorithms_in_c_plus": k1,
            "cuts": data["cuts"],
            "tests": sum("test_against_r1" in r for r in algorithms.values())
            + (between is not None),
        },
    }


def _pct(value: float) -> str:
    return f"{100.0 * value:+.2f} %"


def report(result: dict[str, Any], *, dry: bool) -> str:
    """Markdown report."""
    lines = []
    if dry:
        lines.append("DRY RUN (scenarios of 2 h, 2 rounds): exercises the analysis, NO result.\n")
    ref = result["reference"]
    lines.append(f"test set: {result['test_set']}")
    lines.append(
        f"reference (cold multi-start {ref['steady_cold_starts']}): margins R0 "
        f"{ref['margins']['R0']:.6f}, R1 {ref['margins']['R1']:.6f}; g10 median "
        f"{_pct(ref['g10']['median'])}"
    )
    b = result["befund_105"]
    lines.append(
        f"Befund 105 (description): R1 -> R3 {_pct(b['g13_median'])}, R1 -> R2 "
        f"{_pct(b['g12_median'])}, R0 -> R1 {_pct(b['g10_median'])}\n"
    )
    lines.append(
        "| agent | feasible | margin | G (median over scenarios) | range | share of R0->R1 | collapsed |"
    )
    lines.append("|---|---|---|---|---|---|---|")
    for key, a in result["agents"].items():
        g = a["gap_to_r1"]
        lines.append(
            f"| {key} | {a['feasible']} | {a['margin']:.6f} | {_pct(g['median'])} | "
            f"{_pct(g['min'])} .. {_pct(g['max'])} | {a['share_of_setpoint_saving']:.3f} | "
            f"{a['collapsed']} |"
        )
    lines.append("")
    for name, row in result["algorithms"].items():
        gap = row.get("median_gap_to_r1")
        text = (
            "no feasible seed"
            if gap is None
            else (
                f"G median over seeds {_pct(gap['median'])} ({_pct(gap['min'])} .. {_pct(gap['max'])})"
            )
        )
        test = row.get("test_against_r1", {}).get(
            "statement", "no test (fewer than 3 feasible seeds)"
        )
        lines.append(
            f"{name}: feasible {row['seeds_feasible']} of {row['seeds_trained']} (admissible "
            f"{row['admissible']}), class {row['cost_class']}, {text}; {test}"
        )
    if result["sac_against_td3"]:
        lines.append(f"SAC against TD3: {result['sac_against_td3']['statement']}")
    reading = result["reading"]
    lines.append(
        f"\nreading: {reading['class']} (admissible {reading['algorithms_admissible']}, C+ "
        f"{reading['algorithms_in_c_plus']}, tests {reading['tests']}, cuts {reading['cuts']})"
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--name", required=True)
    parser.add_argument("--dry", action="store_true", help="analyse the dry-run artifact")
    args = parser.parse_args()
    stem = f"{args.name}_dryrun" if args.dry else args.name
    source = RUNS_DIR / f"{stem}.json.gz"
    output = RUNS_DIR / f"{stem}_analysis.json"
    if output.exists():
        raise SystemExit(f"{output} exists -- artifacts are never overwritten; use a new name")
    with gzip.open(source, "rt", encoding="utf-8") as handle:
        data = json.load(handle)
    befund_105 = json.loads((RUNS_DIR / BEFUND_105_ANALYSIS).read_text(encoding="utf-8"))
    result = analyse(data, befund_105)
    result = {
        "provenance": provenance("not used", ignore_paths=[output]),
        "artifact": source.name,
        "source_provenance": data["provenance"],
        "dry_run": bool(args.dry),
        **result,
    }
    output.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(report(result, dry=args.dry))
    print(f"\nwrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
