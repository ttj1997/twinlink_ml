# NN -- Cases 1 and 2 over the size ratio of the two lines: does "the warmer exhaust to the larger sink" describe the choice, or does matching the sizes win?

Status: **design, pre-registered reading and code; no run yet.** Sections 1 to 14 are committed
before the first run of the driver and of the analysis. Branch `case-size` (from `master`
2f311f3), worktree `C:/twinlink_work/casesize`. Document and finding number are assigned by the
managing session at the merge. Code `src/twinlink_ml/case_size/`, configuration
`conf/case_size/case_size.yaml`, driver `scripts/run_case_size.py`, analysis
`scripts/analyze_case_size.py` (the reading is in its docstring), tests `tests/test_case_size.py`.

## 1. Occasion and questions

Befund 121 found the rule "case 1 if exhaust 1 is at least as warm as exhaust 2" with the dry-air
flows of the workbook, in which line 1 is the larger line at every point. Befund 133 found case 2
the best case at nine plant-near points, where line 2 is the larger one, and reported a
generalised rule as a **post-hoc hypothesis**: "the warmer exhaust preheats the sink with the
larger heat-capacity rate". It hit 10 of 10 there and was as good as the rule of Befund 121 at
that finding's own points in the physical modes. The scope note to Befund 121 of 2026-11-25 cites
it as a hypothesis, not as a rule.

Its ten points lie far from any boundary, and only two size ratios exist (the workbook's and the
plant's). Caveat 6 of Befund 133 names the untested region: a slightly warmer exhaust and a much
larger sink. An estimate by hand made for this draft (section 11) says that the hypothesis fails
there: with lines of different size the own pairing (case 1) matches the capacity rates of exhaust
and sink, and crossing pays only when the warmer exhaust is warmer by a clear margin.

1. **Does the generalised rule describe the choice between cases 1 and 2 when the size ratio of
   the lines varies?**
2. **If not: does a closed-form estimate of the recovered heat (sensible heat only, the exchanger
   of the mode) make the choice?**
3. **What does following each rule cost in fuel?**

## 2. Task of the project lead (2026-11-25)

"Test E" of the session's list of 2026-11-25. The draft of this document (written in
`local/reports/` before any code) was released for direct implementation with all nine proposals
of section 12 accepted. Then as for Befund 132 and 133: branch, worktree, code and reading
committed before the run, dry run, full suite, run and analysis on the clean tree, artifacts,
lab-book entry "Befund NN (number open)". No merge, no push.

## 3. Placing

* **Model against model, the workbook rebuild** (`flowsheet`, as Befund 110 and 121) in its three
  modes; no plant data, no Dyssol run. The delivered units have the exchanger of the partner mode
  (Befund 133 found the same order and nearly the same gaps in both) and are not run again.
* **Extension of Befund 121 by one input,** not a re-run: none of its numbers changes. Its box,
  admissibility rule, ties and reading threshold are taken over unchanged.
* **A verdict G1 (section 7) would call for a further dated addendum to Befund 121** ("the
  generalised rule does not hold across size ratios"); that is a decision of the project lead.
  The scope note of 2026-11-25 stays correct as worded either way: it calls the rule a post-hoc
  hypothesis and states what was observed.
* Deterministic; `paired_resolution` does not apply. The only uncertainty is the sample of the
  space (binomial intervals), as in Befund 121.

## 4. Inputs and design

**Nine inputs:** the eight of Befund 121 with its box (docs/38, section 2, decision F3; unchanged)
and the **size ratio q = dry-air flow of line 2 over dry-air flow of line 1**, from 0.5 to 2,
sampled uniformly in its logarithm. The spray of a line is given as a spray load per kg of dry
air (as Befund 121), so a line changes its size without changing its specific operating point:
both dryer exhausts are independent of q. The total dry-air flow is the workbook's; the model is
homogeneous in the flows, so only ratios matter (control (b)).

**Circuit flows.** Main variant: each circuit carries the workbook's flow per kg of dry air of its
own line (circuit *i* with exhaust *i*), so the circuits grow and shrink with their lines and the
workbook point lies in the design at the workbook's q. Descriptive variants on the test stream:
both circuits at half and at twice that flow.

**Sets** (scrambled Sobol streams in nine dimensions, own seeds): the box, 16 384 points; **the
test stream, 8 192 points, on which every reading is read.** Admissible points as Befund 121:
both exhausts at or below 90 % relative humidity in every mode, no failure.

**Target.** The better of cases 1 and 2 by total fuel. *Decided* points: the two fuels differ by
at least the exact tie of Befund 121 (1e-9 kg/h). *Clear* points: they differ by at least 1 % of
the saving of the better one against case 0 (the practical tie of Befund 121, F4).

## 5. The rules

* **Generalised rule (hypothesis of Befund 133):** case 1 if the warmer exhaust belongs to the
  line with the larger sink, else case 2. Capacity rate of a sink: dry air times its heat capacity
  plus the moisture of the fresh gas times that of vapour.
* **Closed-form estimate:** for each of the two cases the recovered heat of both circuits from
  the capacity rates of exhaust, medium and fresh gas and the two inlet temperatures alone,
  sensible heat only: in the physical modes an ideal counter-current pair with the approach of
  docs/11, section 13.6, in the partner mode equations 4.1 / 4.2. The case with the larger sum is
  chosen. No fitted number; no condensation, no saturation limit, no medium limit.
* **Worded rule of Befund 121** (first split, thresholds of docs/38, section 6.4), for comparison.

## 6. Evaluated quantities

Per admissible point of both sets and per mode: fuel of case 0 and of the six cases, both exhaust
states, the capacity rates, the choice of each rule. The existing evaluator of Befund 121 is used
with the dry-air flows and circuit flows of the point; its defaults stay untouched.

## 7. Pre-registered reading

Fixed in the docstring of `scripts/analyze_case_size.py` before the first run of the driver.

**Step 0, controls.**

* (a) At q equal to the workbook's ratio the evaluator of this study equals the evaluator of
  Befund 121 at 64 points of the box (relative 1e-12, all three modes).
* (b) Doubling every flow doubles every fuel at 64 points (relative 1e-9).
* (c) No unit of the run failed; failed points and disagreements of the admissible sets between
  the modes are counted and reported.

If (a) or (b) fails or a unit is missing, nothing is read.

**Reading G, the generalised rule** (test stream, decided points, per mode; main mode physical
unpressurised, as Befund 121, F2): its hit rate for the choice between cases 1 and 2.

* **G0** -- at least 0.95 (the threshold at which a rule "describes the boundary" in Befund 121).
* **G1** -- below 0.95.

**Reading E, the closed-form estimate** (same points, per mode): its hit rate.

* **E0** -- at least 0.95.
* **E1** -- below 0.95.

Both with the exact 95 % interval of the share; "at the threshold" if the interval contains 0.95.
G and E are read in each mode separately; the headline is the main mode.

## 8. Predictions (fixed with this design)

From a counter-current balance by hand at two size ratios (section 11; local appendix):

**Controls hold; G1 in all three modes; E0 in all three modes.** Each is reported as "confirmed"
or "not confirmed". Expected in addition, not part of the check: the hit rate of the generalised
rule lies between 0.80 and 0.90 in the physical modes; its misses lie where it crosses (the
warmer exhaust belongs to the smaller line) although the two exhausts are close in temperature,
and case 1 is better there; the misses grow with the distance of q from 1; near q = 1 and at the
workbook's ratio the rule holds.

The prediction G1 contradicts the hypothesis this session reported in Befund 133. It rests on an
estimate without a model run and may be wrong.

## 9. Reported without a reading

* Hit rate of all three rules over eight classes of q and over the ratio of the usable
  temperature differences of the two exhausts; on the clear points; on the box.
* **Cost of a rule:** extra fuel of the case a rule chooses over the better of cases 1 and 2, in %
  of the saving of the better one (median, 95th percentile, maximum), for the three rules and for
  "always case 1" and "always case 2".
* Share of admissible points at which a cascade (cases 3 to 6) is the best of the six, over q.
* A tree of depth 3 as in Befund 121 (its method and settings), with q and the usable temperature
  differences among the explanatory quantities: test accuracy and leaves, as a candidate for a
  rule of thumb. Not a reading.
* The circuit variants (half and twice the flow): the hit rates of reading G and E.

## 10. Stages and compute

Code and this document committed before the run -> dry run (two points of every chunk of both
sets and all variants; no reading is printed) -> full suite -> main run on the clean tree ->
analysis on the clean tree -> artifacts committed after `tests/test_denylist.py`. 40 960
evaluations of three modes (16 384 and 8 192 points and two circuit variants of the test stream);
minutes with four workers. Results are saved per chunk and the run is resumable,
as the driver of Befund 121. A branch is delivered; no merge, no push.

## 11. Seen before the run (disclosure)

* Befund 110, 121 and 133 with their artifacts; the hit rates of the generalised rule at the
  points of Befund 121 and at the ten points of Befund 133.
* Arithmetic by hand in the session that drafted this (2026-11-25): an ideal counter-current
  balance with the approach of docs/11 for the own and the crossed pairing at the size ratio of
  the workbook and at one larger ratio, with circuits that grow with their line. Result: at the
  workbook's ratio the boundary lies near equal temperatures; at the larger ratio crossing pays
  only when the usable temperature difference of the warmer exhaust is clearly larger than that
  of the other. The predictions of section 8 come from it.
* No run of the rebuild at a size ratio other than the workbook's and the two of Befund 133 was
  looked at. The tests of this branch evaluate 64 points of the box and 32 of the test stream to
  exercise the code; they check shapes and counts, print no hit rate, and none was looked at.

## 12. Decisions of the project lead (2026-11-25): the nine proposals of the draft, all accepted

1. **Size ratio from 0.5 to 2, uniform in its logarithm** (placeholder; symmetric about equal
   sizes, covers the workbook's ratio and that of the plant inputs).
2. **Circuits grow with their lines** (workbook's flow per kg of dry air) in the main variant;
   half and twice that flow descriptively.
3. **Target: the choice between cases 1 and 2,** not "case 1 strictly best among six"; the share
   of points with a cascade in front is reported.
4. **Readings on the decided points of the test stream,** threshold 0.95 of Befund 121; clear
   points reported next to it.
5. **Three modes, main mode physical unpressurised** (Befund 121, F2); the delivered units are not
   run.
6. **The closed-form estimate as a second rule** with its own reading.
7. **Box, admissibility, ties and tree settings of Befund 121 unchanged;** 16 384 and 8 192
   points; own seeds.
8. **`DataSpec.new_study` does not apply** (static, no process simulator; as Befund 121).
9. **Everything may be committed:** the study uses the workbook's committed values only (docs/11,
   section 13.1); no partner file is read.

Taken while writing the code, before any run, to be confirmed with the result:

* **A second estimate with two caps, descriptive.** The estimate of reading E knows capacity rates
  and inlet temperatures only, as the draft says. The model also stops a stage at the set point of
  its sink and, in the unpressurised mode, at the medium limit. A second estimate that knows these
  two caps is reported next to it, without a reading.
* **Classes of the usable temperature differences.** "Usable" is exhaust minus fresh gas minus
  the approach of both exchangers of the physical modes, in every mode. The classes of the ratio
  (warmer over colder exhaust) are reported for the points at which the generalised rule crosses;
  a colder exhaust without a usable difference is a class of its own.
* **The dry run does not show readings.** It runs the analysis once on its sample to exercise the
  code and prints counts only.
* **The driver and the analysis are two scripts** (as Befund 121); the reading stands in the
  docstring of the analysis and is committed before either runs. The capacity rates are those of
  the workbook's properties; where both sinks draw the same outside air, the larger sink is the
  one of the larger line.

## 13. Caveats known beforehand

* Model against model; ideal exchangers of unlimited area (docs/12, item 41). With a finite area
  the boundary will lie elsewhere.
* The box is the placeholder box of Befund 121; hit rates are shares of its admissible part, of
  which about half is inadmissible through dryer 1.
* A hit rate weighs every admissible point alike; the cost of a rule (section 9) says what a miss
  is worth.
* The circuit flows are a convention of this study; Befund 133 showed that with small circuits
  the cases tie.
* The prediction is not blind to Befund 133, but no model run at another size ratio was seen.

## 14. Code and artifacts

`src/twinlink_ml/case_size/` (`design`: the nine-dimensional design and the flows of a point;
`study`: the units with the evaluator of Befund 121, the controls, the arrays; `rules`: the three
rules, hit rates and cost; `analysis`: readings and reported numbers; `config`),
`conf/case_size/case_size.yaml`, `scripts/run_case_size.py`, `scripts/analyze_case_size.py`
(reading in its docstring), `tests/test_case_size.py`; artifacts
`artifacts/runs/case_size_v1.json` / `.npz` and `case_size_v1_analysis.json`; the cache of the
run in `C:/twinlink_runs/case-size/`; German report in `local/reports/` of the main checkout (not
versioned).
