# 53 -- Cases 1 and 2 over the size ratio of the two lines: does "the warmer exhaust to the larger sink" describe the choice, or does matching the sizes win?

Status: **complete. The controls held; pre-registered readings G1 in all three modes (the
generalised rule of Befund 133 makes the right choice between cases 1 and 2 at 0.79 to 0.80 of the
points, 0.61 where it crosses) and, for the closed-form estimate, E0 in the partner mode, E0 at the
threshold in the main mode and E1 in the pressurised mode; prediction G confirmed, prediction E
not confirmed in the pressurised mode (sections 15 to 17). The hit rates depend on the circuit
flows, which are a convention of this study (section 15.5). The practical recommendation is to
compute both cases with the balance (following the closed-form estimate costs on average 0.17 % of
the saving of the better case in the main mode); without a calculation case 1 is the better
default (section 20).** Accepted by the project lead on 2026-11-30 (section 20). Sections 1 to 14
are the design, committed before the first run of the driver and
of the analysis (a986d53) and unchanged since except this paragraph; the results below them take
their numbers only from the artifacts named there. Branch `case-size` (from `master`
2f311f3), worktree `C:/twinlink_work/casesize`. Document number 53 and finding number 134 (lab book); merged into
`master` on 2026-11-30. Code `src/twinlink_ml/case_size/`, configuration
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

## 15. Results

All numbers from `artifacts/runs/case_size_v1_analysis.json` (written at 1e89971, `git/dirty`
False) and, for the run, from `artifacts/runs/case_size_v1.json` (written at a986d53, `git/dirty`
False). Hit rates are shares of the decided admissible points of the test stream unless said
otherwise; intervals are exact 95 % intervals of the share.

### 15.1 Step 0: the controls held

* **(a)** At the size ratio of the workbook the evaluator of this study equals the evaluator of
  Befund 121 at 64 points of the box (largest relative difference 5.0e-16).
* **(b)** Doubling every flow doubles every fuel at the same points (difference 0.0).
* **(c)** 160 of 160 units, none failed, no point failed. The admissible sets of the three modes
  are identical (0 disagreements): 8 398 of 16 384 points of the box and 4 211 of 8 192 points of
  the test stream are admissible, in every circuit variant.

The readings are read.

### 15.2 Reading G: G1 in all three modes

| Mode | Decided points | Hit rate of the generalised rule | 95 % interval | Code |
|---|---|---|---|---|
| physical unpressurised (main) | 3 998 | 0.802 | 0.789 to 0.814 | G1 |
| physical pressurised | 4 200 | 0.791 | 0.779 to 0.803 | G1 |
| partner | 4 211 | 0.793 | 0.780 to 0.805 | G1 |

**"The warmer exhaust preheats the sink with the larger heat-capacity rate" does not describe the
choice between cases 1 and 2 when the size ratio of the lines varies.** No interval contains 0.95.
On the clear points the rates are 0.803, 0.792 and 0.807, on the box 0.803, 0.789 and 0.788.

Where the rule says "own pairing" (case 1) it is right at 0.992, 0.989 and 0.996 of the points;
where it says "cross" it is right at 0.613, 0.598 and 0.594. Its misses are crossings.

### 15.3 Reading E: E0 in the partner mode, E0 at the threshold in the main mode, E1 in the pressurised mode

| Mode | Decided points | Hit rate of the closed-form estimate | 95 % interval | Code |
|---|---|---|---|---|
| physical unpressurised (main) | 3 998 | 0.956 | 0.949 to 0.962 | E0, **at the threshold** |
| physical pressurised | 4 200 | 0.941 | 0.933 to 0.948 | E1 |
| partner | 4 211 | 0.997 | 0.995 to 0.998 | E0 |

In the main mode the interval contains 0.95: the estimate reaches the threshold, and the sample
does not separate it from it. In the pressurised mode it stays below. In the partner mode, whose
exchanger the estimate copies exactly, it makes the choice at all but 13 points.

### 15.4 Predictions

**G1 in all three modes: confirmed. E0 in all three modes: confirmed in the partner mode and (at
the threshold) in the main mode, not confirmed in the pressurised mode.** Expected in addition:
the hit rate of the generalised rule between 0.80 and 0.90 in the physical modes (found 0.802 and
0.791, the second just below); its misses where it crosses (found, section 15.2); growing with the
distance of the size ratio from 1 (found, section 15.5). The prediction G1 came from an estimate
by hand (section 11), not from a model run.

### 15.5 Without a reading

**Over the size ratio** (eight classes of equal width in its logarithm, from 0.5 to 2; hit rates
in the main mode):

| Size ratio | 0.50-0.59 | 0.59-0.71 | 0.71-0.84 | 0.84-1.00 | 1.00-1.19 | 1.19-1.41 | 1.41-1.68 | 1.68-2.00 |
|---|---|---|---|---|---|---|---|---|
| generalised rule | 0.643 | 0.698 | 0.878 | 0.979 | 0.905 | 0.917 | 0.800 | 0.639 |
| closed-form estimate | 0.990 | 0.977 | 0.949 | 0.983 | 0.916 | 0.930 | 0.931 | 0.964 |
| worded rule of Befund 121 | 0.649 | 0.700 | 0.878 | 0.981 | 0.095 | 0.081 | 0.202 | 0.361 |
| share with case 1 better | 0.940 | 0.862 | 0.729 | 0.557 | 0.486 | 0.483 | 0.624 | 0.764 |

The generalised rule holds near equal sizes (0.979 and 0.905 in the two classes next to 1) and
falls to 0.64 at both ends. The worded rule of Befund 121 is the generalised rule as long as line
1 is the larger one and fails once line 2 is (0.08 to 0.36); over the whole range it hits 0.498
(0.522 pressurised, 0.557 partner). **Case 1 is the better case at 0.688 of the decided points**
(0.692, 0.698), and the more so the more the sizes differ, in either direction.

**Where the generalised rule crosses** (main mode; ratio of the usable temperature differences,
warmer over colder exhaust):

| Usable ratio | 1 to 1.25 | 1.25 to 1.5 | 1.5 to 2 | 2 to 3 | above 3 | colder exhaust not usable |
|---|---|---|---|---|---|---|
| points | 305 | 248 | 371 | 368 | 583 | 136 |
| hit rate | 0.200 | 0.419 | 0.488 | 0.666 | 0.895 | 0.882 |

Crossing is right only when the warmer exhaust is warmer by a clear margin; with similar usable
differences the own pairing wins at four of five points. This is the matching bonus of the
estimate by hand: in the own pairing exhaust and sink of a line have the same size.

**Cost of a rule** (extra fuel of the chosen case over the better of the two, in % of the saving
of the better one; mean / 95th percentile / maximum over the admissible points of the test stream
with a saving):

| Rule | physical unpressurised | physical pressurised | partner |
|---|---|---|---|
| closed-form estimate | 0.17 / 0.00 / 38.60 | 0.78 / 0.58 / 69.19 | 0.05 / 0.00 / 40.39 |
| generalised rule | 1.65 / 12.88 / 38.60 | 2.03 / 13.67 / 69.19 | 0.63 / 4.60 / 40.39 |
| always case 1 | 2.05 / 13.34 / 27.40 | 1.71 / 10.64 / 27.33 | 0.66 / 4.29 / 14.76 |
| worded rule of Befund 121 | 5.07 / 22.93 / 49.25 | 4.68 / 22.50 / 55.91 | 1.75 / 9.36 / 23.74 |
| always case 2 | 9.20 / 33.11 / 72.74 | 10.75 / 39.54 / 86.20 | 4.23 / 15.11 / 71.85 |

The median is 0 for every rule but "always case 2". **In cost the generalised rule is no better
than always choosing the own pairing:** its mean is a little lower in the main mode and higher in
the pressurised mode, and its worst point is worse in every mode.

**The estimate with the two caps** (set point of the sink; medium limit in the unpressurised
mode): 1.000 in the partner mode (4 211 of 4 211 points), 0.980 in the pressurised mode, 0.937 in
the unpressurised mode, where it is worse than the estimate without caps. The cap written for the
medium limit is not the one the model applies; this was not pursued.

**A tree of depth 3** with the settings of Befund 121 (size ratio, exhaust difference, the two
usable differences, their ratio, and whether the warmer exhaust belongs to the larger line) has a
test accuracy of 0.881 (0.872 pressurised, 0.894 partner). No rule of thumb of that size reaches
0.95.

**Cascades.** In the physical modes no cascade is in front of both cases 1 and 2 at any admissible
point of the test stream. In the partner mode one is at 0.019 of the points, 0.060 and 0.083 in
the two outermost classes of the size ratio.

**Circuit variants** (both circuits at half and at twice the flow):

| Mode | Half: share of ties | generalised | estimate | Twice: share of ties | generalised | estimate |
|---|---|---|---|---|---|---|
| physical unpressurised | 0.629 | 0.536 | 1.000 | 0.020 | 0.886 | 0.953 |
| physical pressurised | 0.578 | 0.553 | 1.000 | 0.003 | 0.868 | 0.954 |
| partner | 0.000 | 0.772 | 0.999 | 0.000 | 0.804 | 0.993 |

With half the flow the circuits limit the recovery and the two cases tie at more than half of the
points in the physical modes (as Befund 133 found at the plant inputs); where they differ, the
generalised rule is near a coin flip. With twice the flow it improves to 0.87 to 0.89 and still
does not reach 0.95.

## 16. Answers and caveats

**Question 1.** No. Over size ratios from 0.5 to 2 the generalised rule makes the right choice at
0.79 to 0.80 of the points. It is reliable when it keeps the own pairing and unreliable when it
crosses. The hypothesis of Befund 133 is not a general rule.

**Question 2.** Partly. The closed-form estimate makes the choice in the partner mode (0.997). In
the main mode it lies at the threshold (0.956, interval 0.949 to 0.962), in the pressurised mode
below it (0.941). It is the better rule throughout, but it is a small calculation, not a rule of
thumb.

**Question 3.** Following the generalised rule costs on average 1.65 % of the better saving in the
main mode, up to 38.6 % at the worst point; always choosing the own pairing costs 2.05 % and at
most 27.4 %. The estimate costs 0.17 % on average.

**Caveats.**

1. Model against model, ideal exchangers of unlimited area (docs/12, item 41). The matching bonus
   follows from the capacity rates; with a finite area its size will differ.
2. **The circuit flows are a convention of this study.** With twice the flow the generalised rule
   is better (0.87 to 0.89), with half the flow more than half of the points tie in the physical
   modes.
3. The box is the placeholder box of Befund 121, and about half of it is inadmissible through
   dryer 1 (4 211 of 8 192 test points admissible). Hit rates are shares of that admissible part
   and depend on how the two exhaust temperatures are distributed in it.
4. The range of the size ratio is a placeholder; the verdict G1 comes from the outer classes.
5. The prediction G1 rested on an estimate by hand made in the same session; E0 was predicted for
   all modes and is not confirmed in one.
6. The estimate with caps and the tree are descriptive; the cap for the medium limit was not made
   to match the model.
7. Deterministic computation; the intervals cover the sample of the space only.

**Relation to existing findings (reported, nothing changed).** No number of Befund 110, 121 or 133
changes. Befund 133 stands: at its nine plant-near points case 2 is best. Its hypothesis on the
reason, cited in the scope note to Befund 121 of 2026-11-25 as a post-hoc hypothesis, does not
hold in general. At the points of Befund 133 it held because the exhaust of line 2 carries
little usable heat there (a large usable ratio), not because of the sizes alone.

## 17. Open for the project lead

1. Acceptance of G1 (three modes), of E0 in the partner mode, E0 at the threshold in the main
   mode and E1 in the pressurised mode, and of "prediction G confirmed, prediction E not confirmed
   in the pressurised mode".
2. **A further dated addendum to Befund 121 and to Befund 133** at the merge. Proposal: "The
   generalised rule 'the warmer exhaust preheats the sink with the larger heat-capacity rate' does
   not hold across the size ratio of the lines: on an own test stream with the size ratio from 0.5
   to 2 it makes the right choice between cases 1 and 2 at 0.802 of the points in the physical
   unpressurised mode (0.791 pressurised, 0.793 partner), at 0.61 where it crosses. With lines of
   different size the own pairing (case 1) is the better case unless the warmer exhaust is warmer
   by a clear margin; case 1 is better at 0.69 of the points. At the nine points of Befund 133 the
   rule held because the exhaust of line 2 carries little usable heat there (finding case-size)."
3. The decisions taken while writing the code (section 12, last part).
4. Whether the hint for the sender of Befund 133 gets a qualifying sentence, if it has not gone
   out yet: its reason ("the size of the two lines") is right for the delivered point and is not
   a general rule.
5. Document and finding number, the row of `docs/12`, the README sentence: the managing session
   at the merge.

## 18. Course of the run (2026-11-25)

The branch was created after the managing session had pushed the merge of Befund 133. Design,
reading, code and tests committed at a986d53 before any run. Dry run on that commit: 160 units
with two points each, controls held, no failure, 118 MB per worker; the analysis ran once on the
sample and printed counts only. Full suite on a986d53: 1837 passed, 36 skipped (the worktree
holds only the denylist and the price file of `local/`). Main run on the clean tree at a986d53:
40 960 points in three modes, four workers, 269 s; run artifact committed at 1e89971. Analysis on
the clean tree at 1e89971; its artifact committed at e07b8c2.

## 19. Artifacts

`artifacts/runs/case_size_v1.json` and `.npz` (points, fuel of cases 0 to 6, exhaust states per
mode and circuit variant), `artifacts/runs/case_size_v1_analysis.json` (controls, readings, hit
rates, cost, tree, variants);
`tests/test_case_size.py::test_artifacts_hold_the_numbers_of_the_document_and_of_the_lab_book_entry`
checks the numbers of sections 15 to 17 and of the lab-book entry against them. The cache of the
run is in `C:/twinlink_runs/case-size/`; German report `local/reports/case_size_bericht.md` of the
main checkout (not versioned).

## 20. Decisions of the project lead (2026-11-30; added after the fact, sections 1 to 19 are unchanged)

1. **G1 is accepted in all three modes; for the closed-form estimate E0 in the partner mode, E0
   at the threshold in the main mode (the 95 % interval, 0.949 to 0.962, contains 0.95) and E1 in
   the pressurised mode** (section 17, item 1). The statement on the predictions follows from
   these readings and stands as reported: prediction G confirmed, prediction E not confirmed in
   the pressurised mode.
2. **The four decisions taken while writing the code are confirmed** (section 12, last part: the
   second estimate with two caps as descriptive, the classes of the usable temperature
   differences, the dry run without readings, driver and analysis as two scripts).
3. **Befund 121 and Befund 133 get a further dated addendum** in the wording of section 17, item
   2: append-only, entered by the managing session at the merge, not on this branch.
4. **The practical recommendation belongs in the summary of this document:** compute both cases
   with the balance, that is with the closed-form estimate of section 5 (following it costs on
   average 0.17 % of the saving of the better case in the main mode; 0.78 % pressurised, 0.05 %
   partner; section 15.5); without a calculation case 1 is the better default (always case 1
   costs 2.05 % on average and at most 27.40 %, always case 2 9.20 % and at most 72.74 %, main
   mode). It now stands in the status paragraph at the top.

Not decided: section 17, item 4 (a qualifying sentence in the hint for the sender of Befund 133).
It stays with the project lead, outside the repository.

Full suite on the commit with the results and the test of the artifacts (a630fa2): 1838 passed,
36 skipped (the worktree holds only the denylist and the price file of `local/`). This section,
the status paragraph and the addendum to the lab-book entry are documentation only.

With these decisions the study is closed on this branch. Open at the merge (managing session):
document and finding number, the addendum to Befund 121 and Befund 133 (item 3), the row of
`docs/12`, the README sentence.
