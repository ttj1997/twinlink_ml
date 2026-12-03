# NN -- RL arm of the dynamic headroom problem (SAC and TD3 in continuous operation)

Status: **designed, reading fixed, not run.** Sections 1 to 9 were written before the first run;
section 10 (results) is empty until the main run is evaluated. Branch `dynamic-headroom-rl`
(worktree `C:/twinlink_work/dynhead-rl`), not merged, not pushed. The document number and the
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

Not run yet.
