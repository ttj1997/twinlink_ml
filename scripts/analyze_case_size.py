r"""Analysis of the case-size study: whether a rule makes the choice between cases 1 and 2.

Design: ``docs/NN_case_size.md``. Lab book: Befund NN (number open).

**Question.** Befund 121 found the rule "case 1 if exhaust 1 is at least as warm as exhaust 2"
with the dry-air flows of the workbook, in which line 1 is the larger line at every point.
Befund 133 reported a generalised rule as a post-hoc hypothesis: "the warmer exhaust preheats
the sink with the larger heat-capacity rate". (1) Does the generalised rule describe the choice
between cases 1 and 2 when the size ratio of the lines varies? (2) If not, does a closed-form
estimate of the recovered heat make the choice? (3) What does following each rule cost in fuel?

**Data.** The arrays of ``scripts/run_case_size.py``: the eight inputs of Befund 121 (its box) and
the size ratio of the lines (dry-air flow of line 2 over line 1, 0.5 to 2, uniform in its
logarithm); circuits that grow with their lines (the flow per kg of dry air of the workbook);
the workbook rebuild in its three modes. **Test set: the own Sobol stream ``test``; every
reading is read there.** Admissible points as Befund 121 (both exhausts at or below 90 % relative
humidity in every mode, no failure). Target: the better of cases 1 and 2 by total fuel, on the
*decided* points (the two fuels differ by at least the exact tie of Befund 121).

**The rules.** Generalised rule: case 1 if the warmer exhaust belongs to the line with the larger
sink, else case 2. Closed-form estimate: per case the recovered heat of both circuits from the
capacity rates of exhaust, medium and fresh gas and the inlet temperatures alone, sensible heat
only (physical modes: two ideal counter-current exchangers with the approach of docs/11 section
13.6; partner mode: equations 4.1 / 4.2); the case with the larger sum is chosen; no fitted
number, no condensation, no saturation limit, no medium limit, no set point. Worded rule of
Befund 121: its first split (docs/38 section 6.4), for comparison.

**Reading, fixed in this docstring before the first run of the driver and of this script.**

* **Step 0, controls.** (a) At the size ratio of the workbook the evaluator of this study equals
  the evaluator of Befund 121 at 64 points of the box (relative 1e-12, all three modes). (b)
  Doubling every flow doubles every fuel at 64 points (relative 1e-9). (c) No unit failed; point
  failures and disagreements of the admissible sets between the modes are counted and reported.
  If (a) or (b) fails or a unit is missing, nothing is read (``read`` is false).
* **Reading G, the generalised rule** (per mode): its hit rate on the decided points of the test
  stream. **G0** at least 0.95 (the threshold at which a rule "describes the boundary" in
  Befund 121); **G1** below.
* **Reading E, the closed-form estimate** (per mode, same points): **E0** at least 0.95; **E1**
  below.

Both with the exact 95 % interval of the share; "at the threshold" if the interval contains
0.95. Main mode: physical unpressurised (Befund 121, decision F2).

**Predictions, fixed with the reading** (from a counter-current balance by hand at two size
ratios, disclosed in the document): controls hold; **G1 in all three modes; E0 in all three
modes.** Expected in addition, not part of the check: the hit rate of the generalised rule lies
between 0.80 and 0.90 in the physical modes; its misses lie where it crosses although the two
exhausts are close in temperature, and grow with the distance of the size ratio from 1.

**Reported without a reading:** hit rates on the clear points and on the box; over eight classes
of the size ratio; for the points at which the generalised rule crosses, over classes of the
ratio of the usable temperature differences (exhaust minus fresh gas minus the approach of the
physical modes); the cost of each rule and of "always case 1" / "always case 2" (extra fuel in %
of the saving of the better case); the share of points at which a cascade is in front; a tree
of depth 3 with the settings of Befund 121; the circuit variants; and a second estimate that
also knows two caps (the set point of the sink, and the medium limit in the unpressurised mode),
added while the code was written and before any run.

Run from a clean working tree after the driver:
``tools/run_here.sh scripts/analyze_case_size.py --name case_size_v1``. The record goes to
``artifacts/runs/<name>_analysis.json``; artifacts are never overwritten.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS / "verify"))

from _common import (  # noqa: E402
    NO_HEAT_NETWORK,
    RUNS_DIR,
    provenance,
    require_clean_tree,
    write_artifact,
)

from twinlink_ml.case_size import analysis  # noqa: E402
from twinlink_ml.case_size.config import load_config  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", maxsplit=1)[0])
    parser.add_argument("--name", required=True, help="name of the run artifact")
    args = parser.parse_args()
    run_path = RUNS_DIR / f"{args.name}.json"
    arrays_path = RUNS_DIR / f"{args.name}.npz"
    for path in (run_path, arrays_path):
        if not path.exists():
            raise SystemExit(f"missing run artifact: {path}")
    require_clean_tree()
    record = provenance(NO_HEAT_NETWORK)
    config = load_config()
    run = json.loads(run_path.read_text(encoding="utf-8"))
    if run["config_fingerprint"] != config.fingerprint:
        raise SystemExit("the run was made with another configuration")
    arrays = np.load(arrays_path, allow_pickle=False)
    result = analysis.analyse(arrays, config, run["controls"])
    payload: dict[str, Any] = {
        "_provenance": record,
        "name": f"{args.name}_analysis",
        "run": run_path.name,
        "run_commit": run["provenance"]["git/commit"],
        "run_dirty": run["provenance"]["git/dirty"],
        "config_fingerprint": config.fingerprint,
        **result,
    }
    print(f"read: {result['read']}; controls: {result['controls']}")
    print(f"sets: {result['sets']}")
    for mode, entry in result["modes"].items():
        print(f"== {mode} ({entry['exchanger']})")
        print(f"   reading G: {entry['reading_g']}")
        print(f"   reading E: {entry['reading_e']}")
        print(f"   decided: { {k: v['rate'] for k, v in entry['decided'].items()} }")
        print(f"   clear:   { {k: v['rate'] for k, v in entry['clear'].items()} }")
        print(f"   box:     { {k: v['rate'] for k, v in entry['box_decided'].items()} }")
        print(
            f"   tied {entry['tied_share']:.3f}, case 1 better {entry['case_1_better_share']:.3f}"
        )
        print(f"   cascade in front {entry['cascade_in_front_share']:.3f}")
        for row in entry["by_size_class"]:
            print(f"   size {row['size_ratio_low']:.2f}-{row['size_ratio_high']:.2f}: {row}")
        print(f"   generalised rule: {entry['generalised_rule']}")
        print(f"   cost: {entry['cost_percent_of_the_better_saving']}")
        tree = entry["tree"]
        print(f"   tree: {tree.get('test_accuracy')} {tree.get('importances')}")
        print(tree.get("text", ""))
        print(f"   circuit variants: {entry['circuit_variants']}")
    print(f"predictions: {result['predictions']}")
    write_artifact(f"{args.name}_analysis", payload)


if __name__ == "__main__":
    main()
