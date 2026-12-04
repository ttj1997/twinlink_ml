# NN -- RL arm of the dynamic headroom problem (SAC and TD3 in continuous operation)

Status: **run and evaluated (2026-12-04); pre-registered reading K0** -- SAC and TD3 keep the
moisture limit in all seeds and use more energy than the quasi-stationary set-point optimisation
R1 (median over the seeds -1.69 % and -2.44 %, both resolved; test set: the 105 scenarios
"observed" of Befund 105). **K0 accepted and the decisions of section 8 confirmed by the project
lead on 2026-12-04 (section 12); the RL line stays closed, no follow-up study, no further runs.**
Sections 1 to 9 were written before the first run and are unchanged; sections 10 and 11 were
added after the evaluation, section 12 after the decisions. Branch `dynamic-headroom-rl`
(worktree `C:/twinlink_work/dynhead-rl`), released for the merge by the managing session, not
merged and not pushed by the branch. The document number and the
finding number are assigned by the managing session at the merge.

## 1. Question and occasion

Befund 105 (`docs/24_dynamic_headroom.md`) compared four controllers in continuous operation of
the laboratory line: R0 fixed operating point, R1 quasi-stationary set-point optimisation, R2
dynamic optimum with perfect preview, R3 MPC without disturbance preview. It contains **no learned
controller**: the study was the headroom test before any further RL work, its reading was L0, and
by the rule fixed beforehand the RL line for the granulator in continuous operation was closed
(decision (1) of the project lead, 2026-10-22). Both RL variants of the project, SAC and TD3, were
therefore tested on the one-step (stationary) problem only (Befunde 68, 93, 96, 113).

**Question: where do SAC and TD3 land on the problem of Befund 105 itself** -- same truth model,
same 105 scenarios, same commands every 5 min, same path condition, each with the smallest
family-wide moisture margin that keeps it -- **against the quasi-stationary set-point
optimisation R1?**

**Decision of the project lead (2026-12-03, statement in the working session).** The question
arose from the slide on control for the half-year meeting, which shows the energy figures of
Befund 105 next to the RL result of the stationary problem. The project lead decided to set the RL
arm up on the dynamic problem although the line is closed, as analogously to Befund 105 as
possible, and to start it without a further confirmation step. Decision (1) of Befund 105 is not
withdrawn by this; the reading of section 7 says what follows for it.

What is known beforehand (Befund 105, artifact `dynamic_headroom_v2_analysis.json`): against R1
the MPC without preview saves 0.55 % in the median and the optimum with perfect preview 1.51 %.
A learned controller with the information of R3 can therefore be expected to gain at most about
the latter over R1; the open point is whether it reaches R1 at all at a held constraint.

## 2. What is unchanged (the problem of docs/24)

Read from `conf/headroom/dynamic_headroom.yaml`, nothing copied: the laboratory line and its
placeholders (quality limit 0.15 kg/kg as a path condition at every 5 s truth sample, violation
tolerance 1e-4 kg/kg, minimum gas velocity 0.80 m/s, bed temperature at most 80 degC, nozzle
pressure at the fixed point of Befund 52, start margin 0.01), the truth model (unchanged grey-box
model on `headroom.truth.TruthPlant`, rate limits applied sample by sample), the control grid
(inlet temperature and gas velocity, piecewise constant over 5 min), the common initial state
(steady optimum at the first disturbance sample with the bound `limit - 0.01`), the energy
(model total power) and the scenarios. **Test set: the 105 scenarios of the family "observed" of
Befund 105, 24 h each (seed of the study YAML).** The families "stress" and "product change" and
the robustness variant are not part of this study.

## 3. The learned controller

Code: `src/twinlink_ml/headroom/rl.py`; settings: `conf/headroom/dynamic_headroom_rl.yaml`.

* **Information: that of R3**, no disturbance preview. Observation (12 entries, scaled): product
  moisture, the moisture bound `limit - m`, their difference, bed temperature, solid mass, the
  realised (rate-limited) command, the five disturbance channels at the interval start (ambient
  temperature and humidity, solid fraction, spray rate, inlet-temperature offset). As for R1 and
  R3 the state and the current disturbance are known exactly (no estimator, no noise).
* **The margin is an input of the policy.** R0 to R3 take a margin `m` and plan for
  `X <= limit - m`; the study then searches the smallest margin that holds. To keep that
  procedure, the agent sees the bound `limit - m`, is trained with `m` drawn uniformly from the
  bisection bracket of the study (0 to 0.05 kg/kg) per episode, and can afterwards be asked for
  any margin in that bracket. A retraining per margin is not needed.
* **Action.** Output `delta` in `[-1, 1]^2`; executed normalised command
  `clip(anchor + 2 * delta, -1, 1)`, anchor = the fixed operating point (steady optimum at the
  nominal disturbance with the start margin). The factor 2 makes the whole action box reachable
  from any anchor; a bound of the box is reached at a finite output by the clip (as in
  `rl/residual.py`, where the optimum sits on the lower gas-velocity bound). The output layer of
  the actor starts at zero: the untrained deterministic policy is the fixed point (test).
* **Reward per control interval:** `(E_ref - E - w * n_nodes * mean(max(X - bound, 0))) / E_ref`,
  `E` the energy of the interval on the truth model, `w = 10 kWh` per node and kg/kg and
  `n_nodes = 10` -- the L1 penalty of the R3 optimiser of docs/24 (its weight per 30 s node),
  taken over the truth samples of the interval -- and `E_ref` the interval energy at the anchor.
  No step and no sentinel value (the 50 kW step of the stationary environment was what the critic
  smeared in Befund 68). No bed-temperature term: the limit is far from the operating range (it is
  checked in the evaluation, see section 5).
* **Algorithms:** SAC and TD3 of stable-baselines3 with the library defaults (as in Befunde 68 to
  113), TD3 with Gaussian exploration noise 0.1 (Befund 68 S0.8, Befund 113), 5000 steps of
  uniformly random actions at the start (as docs/32), one gradient step per collected environment
  step. **Not tuned**; nothing is changed after a run.

## 4. Training and the split

One training round is one freshly drawn family "observed": the generators of docs/24 with another
seed (`training_seed_base + 1000 * agent seed + round`), i.e. 105 scenarios of 24 h in the same
type mix as the test family. All scenarios of a round run in lockstep as one vectorised
environment; an episode is one scenario from its common initial state, truncated at its end (time
limit, the agents bootstrap). 20 rounds = 604 800 environment steps per agent. Seeds 0 to 4 per
algorithm; SAC and TD3 of the same seed see the same training families (paired).

**Run-level split:** the test family is never drawn in training (the environment aborts if a
training seed equals the test seed; test). What training and test share by construction: the
generators and their amplitudes, and for the type `ambient` the 25 centres of the weather grid
(the day profiles around them are other draws). The test is therefore one of other realisations of
the same disturbance statistics, not of unseen statistics -- the counterpart of R1 and R3 knowing
the model exactly.

Why lockstep (measured before the study in a scratch probe, not an artifact): one control interval
of the truth model costs about 0.5 s whether 1 or 105 scenarios are simulated, so a
single-environment training of this size would take days per agent.

## 5. Evaluation, as for R0 to R3

* **Selection rule:** the policy after the last round is the one evaluated. A learning curve
  (deterministic policy on the test family at R1's margin, every 2 rounds) is recorded and used
  for no choice.
* **Margin search:** bisection on the planning margin over all 105 test scenarios
  (`margin.bisect_margin`, tolerance 2.5e-4 kg/kg as in docs/24), in the trained bracket
  0 to 0.05 kg/kg and **without enlarging it**. An agent with no feasible margin in the bracket is
  infeasible. Feasible means: the moisture path condition holds in every scenario and the bed
  temperature stays at or below 80 degC. The bisection assumes that a larger margin plans drier;
  for a learned policy this is not guaranteed, so every evaluation is stored and feasible margins
  below an infeasible one are counted.
* **References:** R1 and R0 are re-run with the cold multi-start of the steady optimiser
  (`steady_cold_starts = 8`, the rule for new studies since Befund 129), margins by the search of
  docs/24. With it Befund 129 found the R1 margin 0.005859 instead of 0.006641 and a median saving
  against R0 of 9.10 % instead of 8.93 %. **R2 and R3 are not re-run**; their figures (1.51 % and
  0.55 % against R1) are read from the analysis artifact of Befund 105 and stand next to the
  result as a description only.
* **Decomposition** as in Befund 105: R1 at the agent's margin separates the margin share from
  the policy share of the gap to R1.

## 6. Driver, units, long-run rules

`scripts/run_dynamic_headroom_rl.py`, stages `reference` (R1, R0), `rl` (one unit per algorithm
and seed), `decomposition`; every finished unit goes to a resumable cache at once, a unit that
raises is logged and does not discard the others. Modes: `dry` (ALL units, scenarios of 2 h, 2
rounds, coarse searches, full-size batches; gate: no errored unit, workers x peak memory below
80 % of the RAM), `probe` (full-length units for the time and memory estimate, applies the budget
rule), `main`. The chain `C:/twinlink_work/dynhead_rl_chain.sh` runs detached from the session:
full suite, dry run and its analysis, probe, main run, analysis; stage outputs are committed on
the branch between the stages. 4 workers (8 physical cores; other studies run on the machine).

**Budget rule (wall-clock time, fixed before the probe):** 30 h. If the estimate of the probe is
above it, the seeds are cut to 0 to 2 first, then the rounds to 12; cuts are recorded in the
artifact and named in the result. A running main run that exceeds the budget continues.

## 7. Pre-registered reading

Fixed in the docstring of `scripts/analyze_dynamic_headroom_rl.py`, committed before the first
run. Per algorithm, in this order:

1. **Feasibility.** An agent is feasible iff its margin search converged. An algorithm is
   admissible iff every trained seed is feasible and no unit failed. The feasible shares of SAC
   and TD3 are compared before any cost.
2. **Cost at the held constraint**, on the feasible seeds: paired test over the seeds
   (`evaluation/paired_resolution.py`, 95 %) of the total energy over the 105 test scenarios,
   agent against R1. **C-**: resolved, more energy than R1. **C0**: not resolved. **C+**:
   resolved, less energy than R1. Reported with the class: median and range over the seeds of
   `G`, the per-agent median over the scenarios of `(E_R1 - E_agent) / E_R1`. Fewer than three
   feasible seeds: no test.
3. **Reading of the study. K1** iff at least one algorithm is admissible and in class C+;
   otherwise **K0**: in continuous operation of the laboratory line RL adds nothing over the
   quasi-stationary set-point optimisation, and decision (1) of Befund 105 stands. With K1 that
   decision is put before the project lead again.

Fixed alongside: no test against the figures of R2 and R3 (other steady start); a median `G`
above the perfect-preview figure of Befund 105 is flagged "to be checked"; SAC against TD3 paired
over the seeds, only if both are admissible; a collapsed policy, a learning curve that still
moves, non-monotone margin evaluations and every budget cut are named per agent without changing
the reading; three tests at most, no multiplicity correction; CO2 alongside, not in the reading.

## 8. Decisions taken without asking (to be confirmed by the project lead)

The project lead asked for a start without further questions; these choices were made alone.

1. The agents get the information of R3 (true state, current disturbance, no preview), not that of
   the stationary RL studies (ambient temperature and humidity only).
2. The margin as an input of the policy and the search inside the trained bracket 0 to 0.05
   (section 3, section 5), instead of one training per margin as in Befund 96.
3. Reward: the L1 penalty and weight of the R3 optimiser, no Lagrange multiplier, no
   bed-temperature term (section 3).
4. Action around the fixed point with the factor 2 and a zero start of the actor output; no
   residual around R1 (it would need a steady optimisation per training step).
5. Training on other draws of the generators of docs/24, 20 rounds, 5 seeds, library defaults,
   5000 random steps, one gradient step per environment step, lockstep batches of 105.
6. References R0 and R1 re-run with the cold multi-start; R2 and R3 cited from Befund 105.
7. Only the family "observed"; stress, product change and robustness not run.
8. Budget 30 h wall clock and its cuts (section 6); 4 workers.
9. Reading K0 / K1 and the classes C-, C0, C+ (section 7).
10. One public read-only property added to existing code (`TruthPlant.energy_kwh_so_far`); no
    default, weight, tolerance or config of an existing study was changed.

## 9. Caveats known before the run

One laboratory line with placeholder parameters, model against model; the controllers see the true
state; the test family shares its statistics with the training families; hyperparameters are the
library defaults and were not tuned, so a negative result says "not with this set-up", not "RL
cannot"; the comparison with R2 and R3 is across two steady-start conventions; TD3 collapsed to a
context-independent action in single seeds of the stationary studies (Befunde 68, 113), which
would count against its feasibility or cost here as it falls.

## 10. Results

Main run `dynamic_headroom_rl_v1` (driver 81ddf0a, `git/dirty` False), analysis
`dynamic_headroom_rl_v1_analysis` (on ae73459, `git/dirty` False). **Test set throughout: the 105
scenarios of the family "observed" of Befund 105, 24 h each.** Sections 1 to 9 are unchanged since
the commit before the first run (528b89d).

Note on the commit named as the driver: the artifact records 81ddf0a (the commit the main run ran
on); the message of the commit ae73459 names cd873ed, the commit at the start of the chain. The
two differ by the probe artifact only; code, tests and config are the same.

### 10.1 What ran

* Dry run over all units (`dynamic_headroom_rl_v1_dryrun`, 528b89d): 54 units, no errored unit,
  10.3 min, peak 475 MB per worker; its analysis ran through (`_dryrun_analysis`).
* Full suite on cd873ed (code, tests and config as run; the later commits add artifacts and this
  documentation only): 1938 passed, 6 skipped, 1 deselected (the one test that starts `DyssolC`,
  rule of the project lead of 2026-12-02). Log `C:/twinlink_work/dynhead_rl_suite_1.log` (local).
* Probe (`dynamic_headroom_rl_v1_probe`, cd873ed): full-length units, peak 906 MB per worker,
  estimate 11.6 h wall clock for the full programme (8.1 h and 5.8 h for the two cuts). Budget
  30 h: full programme, **no cut**.
* Main run: 130 units on 4 workers, 8.93 h wall clock (reference 1.0 h, training and margin search
  7.5 h, decomposition 0.43 h), peak 1017 MB per worker, **no errored unit**. 604 800 environment
  steps per agent, 10 margin evaluations per search.
* Final policies (10 files, gitignored in the worktree) copied to
  `C:/twinlink_runs/dynamic-headroom-rl/checkpoints/dynamic_headroom_rl_v1` (count and size match).

### 10.2 References (cold multi-start 8)

R1 keeps the path condition with the margin 0.005859 kg/kg, R0 with 0.043555 kg/kg (the values
of Befund 129). Total energy over the 105 scenarios: R0 3067.80 kWh, R1 2761.09 kWh; median saving
of R1 against R0 9.10 % (range 0.86 to 25.44 %). Description from Befund 105 (warm-started steady
optimiser, no test against it): R1 to R3 0.55 %, R1 to R2 1.51 %, R0 to R1 8.93 %.

### 10.3 Step 1 of the reading: feasibility

**SAC 5 of 5 seeds feasible, TD3 5 of 5 seeds feasible; no failed unit. Both algorithms are
admissible.** Every agent keeps the path condition in all 105 scenarios with a margin inside the
trained bracket, and with a **smaller** margin than R1 (0.000195 to 0.003320 kg/kg against
0.005859). Largest violation at the found margins 6.3e-05 kg/kg (tolerance 1e-4); highest bed
temperature 62.3 degC (limit 80). No feasible margin below an infeasible one in any search (0
non-monotone evaluations in 10 searches).

### 10.4 Step 2 of the reading: cost at the held constraint

`G`: median over the 105 scenarios of `(E_R1 - E_agent) / E_R1`, negative = the agent uses more
energy than R1; range over the scenarios in brackets. Margin share and policy share: decomposition
with R1 at the agent's margin (medians; they add up to the gap per scenario). Last column: share of
the saving of R1 against R0 that the agent reaches, on the total energies.

| agent | margin, kg/kg | total energy, kWh | `G` | margin share | policy share | share of R0 to R1 |
|---|---|---|---|---|---|---|
| SAC seed 0 | 0.003320 | 2825.7 | -1.87 % (-6.54 .. -0.49) | +0.59 % | -2.48 % | 0.789 |
| SAC seed 1 | 0.002344 | 2819.1 | -1.92 % (-7.90 .. -0.67) | +0.82 % | -2.66 % | 0.811 |
| SAC seed 2 | 0.000391 | 2820.9 | -1.34 % (-10.89 .. +0.06) | +1.26 % | -2.59 % | 0.805 |
| SAC seed 3 | 0.000195 | 2833.3 | -1.69 % (-9.20 .. +0.00) | +1.30 % | -2.94 % | 0.765 |
| SAC seed 4 | 0.000977 | 2818.4 | -1.24 % (-9.83 .. -0.17) | +1.13 % | -2.32 % | 0.813 |
| TD3 seed 0 | 0.002930 | 2909.1 | -5.33 % (-10.08 .. -1.62) | +0.68 % | -5.99 % | 0.518 |
| TD3 seed 1 | 0.000391 | 2859.6 | -2.44 % (-19.36 .. -0.48) | +1.26 % | -3.66 % | 0.679 |
| TD3 seed 2 | 0.001172 | 2845.8 | -2.31 % (-9.05 .. +0.17) | +1.08 % | -3.40 % | 0.724 |
| TD3 seed 3 | 0.001953 | 2827.7 | -1.13 % (-11.49 .. -0.15) | +0.91 % | -2.01 % | 0.783 |
| TD3 seed 4 | 0.001172 | 2928.2 | -5.59 % (-13.11 .. -1.92) | +1.08 % | -6.77 % | 0.455 |
| R1 | 0.005859 | 2761.09 | 0 | | | 1 |

Paired test over the 5 seeds, total energy of R1 minus total energy of the agent (95 %):

* **SAC: class C-.** Mean difference -62.38 kWh, threshold 7.68 kWh, p = 2.3e-05: resolved, more
  energy than R1 (2.26 % of R1's total). `G` over the seeds: median -1.69 %, range -1.92 to
  -1.24 %.
* **TD3: class C-.** Mean difference -112.99 kWh, threshold 53.12 kWh, p = 0.0041: resolved, more
  energy than R1 (4.09 % of R1's total). `G` over the seeds: median -2.44 %, range -5.59 to
  -1.13 %.
* SAC against TD3 (both admissible, paired over the seeds): mean difference -50.61 kWh in favour
  of SAC, threshold 57.23 kWh, p = 0.070: **not resolved**. No rank claim between the two.

### 10.5 Step 3: reading of the study

**K0.** Both algorithms are admissible, none is in class C+ (3 tests, no budget cut): in
continuous operation of the laboratory line RL as set up here adds nothing over the
quasi-stationary set-point optimisation; **decision (1) of Befund 105 stands.**

In the words of the chart of Befund 105: of the saving of the set-point optimisation against the
fixed operating point, the SAC agents reach 0.765 to 0.813 (median 0.805) and the TD3 agents 0.455
to 0.783 (median 0.679); R1 itself is 1, R3 and R2 lie above it by 0.55 % and 1.51 % of R1's
energy (Befund 105, other steady start, description only).

### 10.6 Named alongside (fixed beforehand, without effect on the reading)

* **Decomposition.** The agents hold the limit with less margin than R1; that alone would be
  worth 0.59 to 1.30 % (R1 at the agent's margin). The loss lies in the policy at equal margin:
  -2.94 to -2.32 % for SAC (median -2.59 %), -6.77 to -2.01 % for TD3 (median -3.66 %).
* **Learning curves** (deterministic policy at R1's margin, every 2 rounds, total energy over the
  test family; used for no choice). SAC: all five fall, from 2871 to 2903 kWh after round 2 to
  2841 to 2853 kWh after round 20; none flagged as still moving. TD3: seeds 0, 1 and 4 flagged as
  still moving, and not downwards -- their last evaluations lie above their earlier ones (seed 0:
  2875 kWh after round 4, 3030 after round 18, 2928 after round 20). **No recorded evaluation of
  any agent is at or below R1 at R1's margin** (lowest 2840 kWh, SAC seed 1; R1 2761.09 kWh), so
  another selection rule on these curves would not change the class.
* **Collapse:** no agent collapsed to a context-independent action.
* **Preview bound:** no `G` above the perfect-preview figure; nothing to be checked.
* **Scenario types:** the gap is similar in all five types (SAC seed 0: -1.91 to -1.84 %); no
  type in which an agent is ahead in the median.
* **CO2** (alongside): medians -1.81 to -1.18 % for SAC, -5.44 to -1.07 % for TD3.

### 10.7 Description of the learned commands

Computed for this section from the per-interval commands stored in the records of the main
artifact (105 scenarios x 288 intervals); **these figures are not stored in the analysis artifact**
except where named, and are a description without a test.

* R1: inlet temperature 80.4 degC in the mean, mean absolute change from one interval to the next
  0.33 K; gas velocity 0.943 m/s in the mean, at the lower bound 0.80 m/s in 74.4 % of the
  intervals.
* Agents: inlet temperature 81.4 to 87.1 degC in the mean, **mean absolute change from one
  interval to the next 32.9 to 45.7 K**, the whole command range 60 to 120 degC in use (analysis
  artifact: 17.7 to 52.3 % of the intervals at the lower inlet bound, 12.2 to 42.7 % at the upper
  one); gas velocity 0.833 to 0.992 m/s in the mean, at the lower bound in 60.2 to 90.0 % of the
  intervals.

The learned policies thus alternate the commanded inlet temperature between low and high values
from interval to interval (the truth applies the rate limits), where R1 moves it slowly. Whether
this switching is what costs the energy at equal margin was **not examined**; the reward has no
term on command changes (section 3), and none was added after the run.

### 10.8 What the result says and what it does not

* It answers the question of section 1: on the problem of Befund 105 itself both RL variants keep
  the constraint in every seed and end 1.2 to 1.9 % (SAC) and 1.1 to 5.6 % (TD3) behind the
  quasi-stationary set-point optimisation in the median, resolved over the seeds.
* It is "not with this set-up", not "RL cannot" (section 9): library defaults, no tuning, one
  reward, 20 rounds, final policy. The curves of SAC still fall slowly at the end without being
  flagged; the distance to R1 after round 20 (80 to 92 kWh at R1's margin) is several times the
  fall over the last 10 rounds (7 to 25 kWh).
* Model against model with the true state, one laboratory line with placeholders; the test family
  shares its statistics with the training families.
* SAC and TD3 are not ranked (not resolved); TD3 scatters more over the seeds (range of `G` 4.5
  points against 0.7).
* The figures of the stationary RL studies (Befunde 68, 96, 113) are on another problem and
  another reference and are not comparable with the figures here.

## 11. Open for the project lead and for the merge

1. The ten decisions of section 8 were taken without asking and are **not yet confirmed**.
2. Acceptance of the reading K0.
3. Number of the document and of the finding (lab-book entry "Befund NN" of 2026-12-04), the row in
   docs/12 and the README sentence: by the managing session at the merge. The branch is not merged
   and not pushed.
4. No open item is proposed for docs/12: by K0 the RL line for the granulator in continuous
   operation stays closed. A repetition with a term on command changes or with tuning would be a
   new decision of the project lead, not a continuation of this study.

Items 1 and 2 are settled by section 12.

## 12. Decisions of the project lead (2026-12-04)

Statement of the project lead in the working session, after the report of the result. Sections 1
to 11 are unchanged by it, apart from the status line and the pointer above.

**K0 is accepted; the closing of the RL line by decision (1) of Befund 105 stays. The ten
decisions of section 8 are confirmed after the fact. No further runs. After this documentation
commit the branch is released for the merge by the managing session.**

### 12.1 The upper bound as the reason for the reading, and why no follow-up study

Against R1 the optimum with perfect preview gains 1.51 % and the MPC without preview 0.55 %
(Befund 105, `dynamic_headroom_v2_analysis.json`; warm-started steady optimiser, description
only). An agent without preview can realistically reach the range of the MPC at most. **For this
reason no follow-up study is set up** -- no tuning, no residual around R1, no penalty term on
command changes -- **although the restriction "library defaults, no tuning" of sections 9 and
10.8 remains**: the result still says "not with this set-up", but what a better set-up could gain
over R1 is, in this judgement, about half a percent (the hard bound is the 1.51 % of the perfect
preview).

### 12.2 Restriction: the switching of the inlet temperature

The agents change the commanded inlet temperature by 32.9 to 45.7 K from one 5 min interval to
the next in the mean, R1 by 0.33 K (section 10.7). Statement of the project lead: at the plant
this cannot be driven, because of the heater dynamics and the limited rates of change.

Checked in the code, as asked ("check and name it as it is"): **the truth model does limit the
rates.** `headroom/truth.py` applies `ActionBound.max_rate_per_s` at every 5 s sample: 0.5 K/s for
the inlet temperature and 0.05 m/s per s for the gas velocity (docs/24, section on the truth
model). A commanded change of 32.9 to 45.7 K is therefore realised as a ramp of about 66 to 91 s
of the 300 s interval (120 s from bound to bound, 60 K), not as a step; the energies and margins
of section 10 are those of the ramped commands. What the truth model does **not** have:

* **heater dynamics** -- the grey-box model has none; the rate limit is the only place where the
  actuator is represented (module docstring of `simulation/excitation.py`, design step 2);
* **a confirmed rate** -- 0.5 K/s is the placeholder `PLH` of docs/02 (table of the actions), the
  rate of the laboratory line is open there (`TODO`).

The restriction as it stands: the learned commands were feasible in the simulation only under a
placeholder rate of 0.5 K/s and without a heater model. Whether the plant can follow them is not
shown; with a slower real heater the realised inlet temperature of the agents would differ from
the simulated one, and their margins and energies of section 10 would not hold as computed. R1,
which moves the inlet temperature slowly, is hardly touched by this. The feasibility of SAC and
TD3 (section 10.3) is therefore a statement about the model with its placeholder rate.

### 12.3 Wording for slides

German, as fixed by the project lead: "SAC und TD3 halten die Feuchtegrenze in allen Seeds,
erreichen aber nur 46 bis 81 % der Einsparung der quasistationären Sollwertoptimierung."

Source of the figures: share of the saving of R1 against R0 on the total energies of the 105
scenarios, lowest 0.455 (TD3 seed 4), highest 0.813 (SAC seed 4) (section 10.4, analysis
artifact). The share refers to totals with the cold multi-start; the 8.93 % of Befund 105 are a
median over the scenarios with the warm start, so the two are not to be multiplied.

**The 6.9 % additional energy on the slide hold for SAC in the stationary problem only (Befund
96), not for TD3 and not for continuous operation.**

### 12.4 Note on the wall-clock time

The 8.93 h of the main run (section 10.1) are possibly lengthened by a Dyssol run of another
session on the same machine (statement of the project lead; not examined, no measurement of the
foreign load exists). The artifact carries the general note "measured under parallel load". The
figure is a time under shared load, not a cost of the method.
