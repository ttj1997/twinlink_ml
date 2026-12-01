# NN -- Learning curves on dynamic Dyssol data (stock unit "Fluidized bed dryer")

Status: **design and reading committed; no run yet.** Sections 1 to 9 are the design and the
pre-registered reading. They are committed BEFORE any Dyssol run of this study; the two numbers
the design leaves open (length of the start-up, thresholds) are fixed by rules stated here and
entered by own commits before the stage that uses them (section 9). Results follow below
section 9 and take their numbers only from the artifacts named there. Branch `dyssol-dynamic-lc`
(from `master` 778bbdc), worktree `C:/twinlink_work/dynlc`. Document number and finding number
are assigned at the merge (lab book: "Befund NN (number open)"). Code
`src/twinlink_ml/dyssol_dynamic/` (`datasource.py`, `learning_curve.py`; chain and flowsheet of
Befund 135 unchanged), settings `conf/dyssol_dynamic/dyssol_dynamic_lc.yaml`, drivers
`scripts/run_dyssol_dynamic_lc.py` and `scripts/analyze_dyssol_dynamic_lc.py`, tests
`tests/test_dyssol_dynamic_lc.py`. Task of the project lead: 2026-12-01.

## 1. Occasion and scope

The methodology of AP 1 (run-level splits, baselines first, learning curves over seeds, named
test sets, pre-registered reading, paired resolution) is applied once in full to Dyssol data
before the granulation model of TUHH-A is available. **Every statement below holds for the tool
chain and for the amount of data, not for a real process:** the dryer is an invented design, the
material properties are those of the example database shipped with Dyssol, and the equilibrium
moisture `X_eq` is one constant without a source, a placeholder for a sorption isotherm
(docs/54, sections 6.3 and 11). Liquid enters with the wet solids, not through a spray
(docs/54, section 15, decision 1).

## 2. Data

Chain and flowsheet of the probe (Befund 135, docs/54), unchanged: two inlets, the stock unit
"Fluidized bed dryer", two outlets; `DryerSetup()` as in the probe; three excited inputs (gas
temperature 333.15 to 373.15 K, gas mass flow 0.15 to 0.25 kg/s, liquid with the solids feed
0.001 to 0.004 kg/s), holds of 120 to 600 s, levels uniform, own schedule per channel.

* **Runs of 2 h** of process time (7200 s). **Ramps of 5 s** (every level changes linearly into
  the next during the last 5 s of its hold). No `SAVE_TIME_STEP_HINT`. The result file is deleted
  after the export; script, Dyssol log, export and the 1-s grid of every run stay under
  `C:/twinlink_runs/dyssol-dynamic-lc/`.
* **Pools, each with seeds of its own** (the seed is the seed of the excitation plan):

  | Pool | Runs | Seeds | Inputs |
  |---|---|---|---|
  | training pool | 64 | 1000 to 1063 | excited |
  | validation pool | 16 | 4000 to 4015 | excited |
  | **excited test set** | 16 | 2000 to 2015 | excited |
  | **constant-run test set** | 8 | 3000 to 3007 | one level per input for the whole run, drawn in the central 60 % of the range of each input |

  The validation pool is not in the task as written; it follows from the decision on the arms
  (section 4).
* **Grids.** The export is put on a 1-s grid (linear interpolation of Dyssol's time points; kept).
  The **model grid is 25 s** as in Befund 94 and is every 25th sample of the 1-s grid.
* **Start-up.** The first part of every run is discarded; its length is fixed by the rule of
  section 3 before the data runs.
* **Splits by run.** A run belongs to exactly one pool; windows never cross runs.
* **Targets:** product moisture [kg/kg dry], product temperature [K], exhaust temperature [K],
  exhaust humidity [kg vapour / kg dry air]. All four are treated as measured inline (they appear
  in the history of a window). No sensor noise is added.

### 2.1 The data source behind the `DataSpec` interface

`twinlink_ml.dyssol_dynamic.datasource` delivers what the training code of AP 1 consumes: a
`Trajectory`, run-level splits (`RunSplit`) and a spec built with `DataSpec.new_study(...)`
(preset version 2 in records and fingerprints). The windows are `TrajectoryWindowDataset`, the
models and the evaluator are those of Befund 94, unchanged.

Carried over:

* **Planned future set points.** `Trajectory.requested_actions` holds the levels of the
  excitation plan, `Trajectory.actions` the inputs as Dyssol applied them (from the export). The
  future part of a window sees the plan (`future_actions="planned"`), the history the applied
  inputs.
* **The counted guard.** Per run the number of grid steps at which an applied input differs from
  its planned level is counted and reported per pool (`n_projected_steps`). The flowsheet has no
  limiter; the expected cause is a grid point inside a ramp.

Not transferable, as reasoned exceptions:

| Option of the preset / of Befund 94 | Here | Reason |
|---|---|---|
| `solid_fraction_process="independent"` | no effect | the flowsheet has no disturbance channel; dry solids flow and feed state are constant |
| `gas_velocity_cap="initial_diameter"` | no effect | the stock unit has no growth and no fluidisation window, hence no terminal velocity to cap at and no projection |
| sensor model | measurements equal outputs | no noise model for quantities of an invented design |
| one master seed draws a new pool | fixed pool | the Dyssol runs are the cost; a seed permutes the pool and initialises the network, as in docs/45 |
| 8 h runs, 32 validation and 32 test runs | 2 h runs, 16 and 16 (+ 8 constant) | sizes of the task |

## 3. Rule for the length of the start-up (fixed before any run)

All runs start from the same bed (36 kg, 313.15 K, 5 % liquid), which is not in balance with the
gas (docs/54, section 7.3). The kept 1-s grids of the probe show that 10 min do not suffice
everywhere: the product moisture starts at 0.0527 kg/kg and is at 0.0103, 0.0107 and 0.0273
kg/kg after 600 s in the three runs looked at (0.0104 to 0.0121 kg/kg after 1200 s; read from
the kept grids of `probe_v3` runs 0 and 1 and of `probe_v3_ramp5`, not in an artifact). The
length is therefore measured, not set:

* The same inputs are run from **two initial states of the bed**: the state of the probe and a
  second one (333.15 K, 1 % liquid; same bed mass, which is close to the hold-up of the weir).
* Plans: eight excited plans (seeds 9001 to 9008) and four constant plans drawn like the
  constant-run test set (seeds 9101 to 9104); none of these seeds is in a pool.
* The start-up of a plan ends at the last time at which the two trajectories of a target differ
  by more than the tolerance. Tolerance of a target: 1 % of the smallest range the target covers
  in the second hour of the eight excited runs from the first state.
* **Start-up of the study:** the largest such time over the four targets and the twelve plans,
  rounded up to a multiple of 300 s.
* **If it exceeds 1800 s, the study stops and reports** (a quarter of the run would be discarded,
  and the memory of the initial state would be of the order of the run).

Stage `startup`, artifact `artifacts/runs/dyssol_dynamic_lc_startup_v1.json`; the result is
entered as `startup.selected_s` in the YAML by an own commit before the data stage.

**Correction of the second state (2026-12-01, after the measurement v1 and before any data run;
decision of the project lead).** The measurement v1 (`dyssol_dynamic_lc_startup_v1`, written at
12a37fb) gave 7200 s by the rule, above the limit, and the study stopped and reported as fixed
above. Cause: "same bed mass" was the total mass (36 kg); with 1 % instead of 5 % liquid the
second state held 35.60 instead of 34.16 kg of solids, and this difference of the solids hold-up
decays over hours (read from the kept exports of plan 9002: 35.604 -> 33.958 kg against
34.164 -> 33.734 kg over the run; not in the artifact). The parts the rule is about were gone
earlier: the constant plans gave 1027 to 1389 s (artifact v1). The project lead decided to
repeat the measurement with a second state of **the same solids mass** as the first (bed mass
36 kg x 0.949 / 0.989 = 34.544 kg at 1 % liquid, 333.15 K); rule, tolerance, plans and limit are
unchanged. Artifact `artifacts/runs/dyssol_dynamic_lc_startup_v2.json`; v1 stays in the
repository as the disclosed first attempt.

**Result of v2 and decision (2026-12-01, before any data run).** `dyssol_dynamic_lc_startup_v2`
(written at 905abe3; all 24 runs without an error): tolerances 2.02e-05 kg/kg (product moisture),
0.206 K (both temperatures), 1.07e-04 kg/kg (exhaust humidity). Start-up per plan by the rule:
constant plans 1026, 1178, 1371, 1388 s; excited plans 991, 1387, 1458, 1632, 1740, 2268, 3894,
4883 s. The three long ones are late crossings of the tolerance of the product moisture alone
(the other three targets end at 1677 s at the latest). **By the rule: 5100 s, above the limit;
the study stopped and reported a second time.** What is left
(`dyssol_dynamic_lc_startup_v2_residual`; largest difference of the two trajectories from a cut
time on, relative to the standard deviation of the target in the run from 1800 s on, worst of the
eight excited plans):

| Cut | Product moisture | Product temperature | Exhaust temperature | Exhaust humidity |
|---|---|---|---|---|
| from 1500 s | 0.139 | 0.087 | 0.087 | 0.022 |
| from 1800 s | 0.029 | 0.014 | 0.014 | 0.015 |

From 1500 s on, seven of the eight plans stay at or below 0.052 for the product moisture. The
start-up itself leaves a difference in the solids hold-up of the bed that decays over hours (plan
9002: 34.164 kg in both states at the start, 33.854 against 34.100 kg at 600 s, 33.734 against
33.775 kg at 7200 s; in v1 35.604 against 34.164 kg at the start,
`dyssol_dynamic_lc_startup_v1_residual`). The hold-up is neither an input nor a target of the
models: a slow state they do not see, in every run.

**Decision of the project lead: the start-up is 1800 s** (the limit of the rule), a deviation
from the rule as fixed above. 5400 s of every run remain (217 steps of 25 s; 19 windows of
Befund 94 per run; rollout over the whole run 185 steps). The residual influence of the initial
state from 1800 s on, at most 2.9 % of the within-run spread of the product moisture, is below a
third of the threshold rule of section 7 (10 %). `startup.selected_s: 1800`.

## 4. Models, arms, seeds

Configuration of Befund 94 (`scripts/run_arch_learning_curve_worker.py`): history 32 steps
(800 s), horizon 36 steps (900 s), stride 8; persistence; ARX(4, 2) with ridge 1e-4; composite
GRU and LSTM (one network per target, hidden size 64, one layer, AdamW 1e-3, weight decay 1e-4,
batch 256, gradient clip 1, rollout loss over the 36 steps without teacher forcing, at most 200
epochs). Baselines are fitted and reported before the networks.

**Arms (decision of the project lead, 2026-12-01):**

* **V** -- early stopping (patience 20) on the fixed validation pool of 16 runs, as in Befund 94
  (there 32 runs). **The reading is defined on this arm.** Every point uses N training runs plus
  the 16 validation runs (`n_budget = N + 16`, recorded).
* **F** -- no validation pool, fixed budget of 200 epochs. Reported descriptively: the number that
  counts every Dyssol run used.
* **R** -- arm V repeated with every target multiplied by `1 + 1e-12 u` (`u` uniform in [-1, 1]):
  measures the reproduction noise of the medians (CLAUDE.md, Befund 131). Not a result of its own.

**Learning curve:** N = 1, 2, 4, 8, 16, 32, 64 runs, nested. **Seeds 1 to 5 (decision of the
project lead, 2026-12-01):** a seed permutes the training pool once; the training set of size N
is the first N runs of that permutation (nested over N, different between seeds); the same seed
initialises the networks. At N = 64 only the network differs between seeds. Persistence and ARX
have no arm; ARX varies over seeds through the training subset. Scalers come from the training
runs of the cell. 70 baseline cells and 3 x 70 network cells.

## 5. Numbers

Per cell and test set, per target, in physical units: per run the root mean square error over the
rollout steps 1..h, median over the runs of the test set (`rmse_run_median_physical`, the primary
number of Befund 94).

* **h = 1** (one-step error) and **h = 36** (horizon of Befund 94) on the windows of Befund 94;
* **whole run:** one window per run, history of 32 steps, rollout to the end of the run;
* **both test sets separately**, always named;
* per (method, N): **median and range over the five seeds**;
* **inference time:** per cell as measured by the evaluator (under the load of the run), and a
  separate measurement on the idle machine with one thread (stage `timing`, as in Befund 97);
* **loss of the 25-s grid** per target (the 1-s grid sampled every 25 s, interpolated back,
  compared; largest absolute value and root mean square per run) **as a lower bound next to the
  model errors** (decision in the addendum to Befund 135).

Normalised errors are in the records but not reported as results: on constant runs the
within-run spread of a target is near zero (CLAUDE.md, pitfalls).

## 6. Pre-check (before the reading gets its numbers)

Stage `precheck`, artifact `artifacts/runs/dyssol_dynamic_lc_precheck_v1.json`, after the data
stage and before any fit:

1. spread of the targets over the runs, per pool (run means, within-run standard deviation and
   range, pooled standard deviation);
2. error of persistence on both test sets (h = 1, h = 36, whole run);
3. loss of the 25-s grid per target and pool;
4. the guard of section 2.1 per pool;
5. the thresholds by the rule of section 7.

**If the task is trivial for the product moisture -- persistence within the threshold on the
excited test set at h = 36 -- the study stops and reports** (no training).

## 7. Thresholds and N\*

**Threshold of a target: 10 % of the median, over the 16 runs of the excited test set, of the
standard deviation of the target within a run** (model grid, start-up discarded). Reason: the
threshold is tied to what the excitation moves in a run; an error of a tenth of that spread over
a rollout of 15 min leaves 1 % of the variance of the target unexplained. The 10 % have no
measured source and are a setting (as the 1 % on the fuel in docs/45); the choice of the
within-run spread instead of the pooled one follows the evaluator of AP 1. The threshold is not
attainable in a meaningful way where it lies below the loss of the 25-s grid; the pre-check
reports the ratio of threshold to grid loss (root mean square) per target, and a target with a
ratio below 1 is not read.

A method **meets the threshold at N** if the median over the five seeds of the number (excited
test set, h = 36) is at or below the threshold. **N\*** of a method: the smallest N of the grid
from which on it meets the threshold at every larger N of the grid as well.

**Reproduction noise.** Per network and N the absolute difference between the median of arm V
and the median of arm R. A median within its reproduction noise of the threshold counts as met
for the lower end of N\* and as not met for the upper end; if the ends differ, N\* is reported
as that range.

## 8. Pre-registered reading

On the **product moisture, arm V, excited test set, h = 36**.

0. **Feasibility first:** per method and N the number of seeds (of five) at or below the
   threshold.
1. **Rank claims:** paired t test over the seeds (`evaluation/paired_resolution.py`; a seed shares
   the permutation of the pool), Holm per family; a family is one pair of methods, one target, one
   test set and one number over the seven N. A rank is claimed only where the uncorrected test is
   resolved and the Holm-adjusted p value is below 0.05. The test is on the mean of the paired
   differences; tables report medians.
2. A network (GRU or LSTM) **qualifies** when it has an N\* and is better than ARX at its N\*
   (for a range: at its upper end) in the family (network, ARX) of the reading.
   * **L0** -- a network qualifies with N\* <= 16.
   * **L1** -- a network qualifies only with N\* > 16.
   * **L2** -- no network reaches the threshold up to 64 runs.

   Added so that every outcome has a name (not in the task as written): **LA** -- a network has
   an N\*, none is better than ARX there (threshold met, advantage over ARX not resolved);
   **L0/L1** -- the range of N\* of the qualifying network spans 16 and 32; **undecided** -- the
   threshold is met only within the reproduction noise.

Every N of arm V is N training runs plus 16 validation runs.

**Reported without a reading:** the other three targets (thresholds and N\* by the same rules),
the constant-run test set, h = 1 and the whole run, arm F, the families against persistence,
GRU against LSTM and F against V, training time, epochs, inference time.

## 9. Stages and compute rules

`startup` -> commit of `startup.selected_s` -> `data --dry-run` -> `data` -> `precheck` -> commit
of `reading.thresholds` -> `training --dry-run` -> `training --probe` -> full suite -> `training`
-> `timing` -> `analyze`.

* Before any Dyssol or training run the machine is checked for compute processes of other
  sessions; a run starts only when none computes.
* Units of the data stage are the runs, units of the training stage the cells. A finished unit is
  written at once; `--resume` continues; a failing unit is recorded and does not stop the others.
* **Dry run of the data stage:** every run is started with its own script for 60 s of process
  time (scripts of all units, time and peak memory per process). **Dry run of the training
  stage:** every cell with one epoch. **Probe:** the largest cells (N = 64, seed 1) of every
  network and arm with the full settings in one worker: time and peak memory per worker.
* At most 8 workers (physical cores); workers x peak below 80 % of the memory.
* The main runs are started detached from the session; stage outputs are `.json.gz`.
* Scripts are committed before they run; clean tree for every run that writes an artifact;
  artifacts are never overwritten.

## 10. Data stage and pre-check (results; before any training)

**Data stage** (`artifacts/runs/dyssol_dynamic_lc_data_v1.json.gz`, written at b729e66,
`git/dirty` False; Dyssol 1.6.0). Dry run first: all 104 runs with their own script for 60 s of
process time, none failed (record local, `C:/twinlink_runs/dyssol-dynamic-lc/`). Main run: 104 of
104 runs without an error or warning line, all values finite, 2955 s of wall time with eight
processes at once (log of the run; per run 100 to 873 s, median
170 s); largest peak working set of a process 412 MB; largest result
file 767 MB (deleted after the export), exports 1.66 GB in total (kept). The
packed 1-s grids (`grid_1s.npz`, 50.9 MB) are identified by their SHA-256 in the artifact;
the training stage refuses another file.

**Pre-check** (`artifacts/runs/dyssol_dynamic_lc_precheck_v1.json`, written at 7cf422c). Model
grid of 25 s, start-up of 1800 s discarded: 217 steps per run.

*Spread of the targets over the runs:*

| Pool | Target | Run means | Std of the run means | Within-run std, median (range) | Pooled std |
|---|---|---|---|---|---|
| training pool | product moisture [kg/kg] | 0.0102 to 0.0148 | 0.000971 | 0.00146 (0.000147 to 0.00654) | 0.00231 |
| training pool | product temperature [K] | 311 to 337 | 4.67 | 9.65 (5.24 to 14.1) | 11 |
| training pool | exhaust temperature [K] | 311 to 337 | 4.66 | 9.63 (5.24 to 14) | 10.9 |
| training pool | exhaust humidity [kg/kg] | 0.0176 to 0.0247 | 0.00132 | 0.00385 (0.00242 to 0.00531) | 0.00408 |
| validation pool | product moisture [kg/kg] | 0.0109 to 0.013 | 0.000628 | 0.00145 (0.000704 to 0.0035) | 0.00203 |
| validation pool | product temperature [K] | 318 to 327 | 3.11 | 10.4 (7.24 to 13.7) | 11.1 |
| validation pool | exhaust temperature [K] | 318 to 327 | 3.11 | 10.4 (7.23 to 13.7) | 11.1 |
| validation pool | exhaust humidity [kg/kg] | 0.0206 to 0.0236 | 0.00079 | 0.00413 (0.00284 to 0.00507) | 0.00425 |
| excited test set | product moisture [kg/kg] | 0.0107 to 0.0125 | 0.000461 | 0.00136 (0.000479 to 0.00289) | 0.00178 |
| excited test set | product temperature [K] | 320 to 330 | 2.55 | 10.2 (5.54 to 12.6) | 10.6 |
| excited test set | exhaust temperature [K] | 321 to 330 | 2.55 | 10.2 (5.52 to 12.6) | 10.5 |
| excited test set | exhaust humidity [kg/kg] | 0.0197 to 0.0238 | 0.00111 | 0.00399 (0.00317 to 0.00504) | 0.0042 |
| constant-run test set | product moisture [kg/kg] | 0.0102 to 0.0172 | 0.00264 | 6.2e-07 (1.16e-07 to 0.00191) | 0.00278 |
| constant-run test set | product temperature [K] | 308 to 340 | 11.3 | 0.0113 (0.000217 to 0.372) | 11.3 |
| constant-run test set | exhaust temperature [K] | 308 to 340 | 11.3 | 0.0113 (0.000239 to 0.37) | 11.3 |
| constant-run test set | exhaust humidity [kg/kg] | 0.018 to 0.0258 | 0.00306 | 6.64e-07 (7.76e-09 to 0.00017) | 0.00306 |

*Excited test set: thresholds (rule of section 7), loss of the 25-s grid, persistence:*

| Target | Within-run std, median | Threshold | Grid loss: rms, median over runs (largest absolute value) | Threshold / grid rms | Persistence h = 1 | Persistence h = 36 | Persistence, whole run (185 steps) | Persistence h = 36 / threshold |
|---|---|---|---|---|---|---|---|---|
| product moisture [kg/kg] | 0.00136 | **0.000136** | 1.82e-05 (0.000357) | 7.5 | 0.000188 | 0.00125 | 0.00172 | 9.2 |
| product temperature [K] | 10.2 | **1.02** | 0.0759 (6.59) | 13.5 | 1.31 | 11.6 | 14 | 11.4 |
| exhaust temperature [K] | 10.2 | **1.02** | 0.0768 (6.62) | 13.3 | 1.31 | 11.6 | 14 | 11.3 |
| exhaust humidity [kg/kg] | 0.00399 | **0.000399** | 0.000327 (0.00692) | 1.2 | 0.00127 | 0.00491 | 0.00529 | 12.3 |

*Constant-run test set: persistence and grid loss:*

| Target | Persistence h = 1 | Persistence h = 36 | Persistence, whole run | Grid loss: rms, median (largest absolute value) |
|---|---|---|---|---|
| product moisture [kg/kg] | 2.54e-09 | 4.9e-08 | 2.67e-07 | 1.3e-09 (1.51e-06) |
| product temperature [K] | 2.8e-05 | 0.000179 | 0.000843 | 1.49e-05 (0.0011) |
| exhaust temperature [K] | 2.79e-05 | 0.000179 | 0.000848 | 1.48e-05 (0.0011) |
| exhaust humidity [kg/kg] | 1.65e-09 | 1.07e-08 | 5.23e-08 | 1.38e-09 (4.94e-07) |

* **The task is not trivial for the product moisture:** on the excited test set persistence has
  0.00125 kg/kg at h = 36, 9.2 times the threshold; the study goes on. At h = 1
  persistence is at 1.38 times the threshold: **the one-step error says little here.**
* **The constant-run test set is at rest.** After the start-up the targets of a constant run
  hardly move (within-run standard deviation of the product moisture: median 6.2e-07 kg/kg,
  largest 0.00191 kg/kg), so persistence is all but exact there. On this test set a learned
  model can only show that it holds a steady state; **factors against persistence are
  meaningless on it.**
* **All thresholds lie above the loss of the 25-s grid**, the exhaust humidity only just (ratio
  1.2): the quantities on the gas side follow the inputs at once, and a ramp of 5 s
  falls between two grid points. By the rule of section 7 all four targets are read.
* Product temperature and exhaust temperature are the same signal to within 0.1 K (medians
  of the run means on the excited test set); they are two targets in name.
* **Guard:** an applied input differs from its planned level at 458 of
  13888 grid steps of the training pool (113 of 3472 validation,
  108 of 3472 excited test set, 0 of 1736 constant-run test set), in every
  excited run: grid points inside a ramp, as expected.

`reading.thresholds` of the YAML holds the four thresholds of the table (full precision), entered
by the commit that adds this section, before any fit.

## 11. Dry run of the training stage (before the main run)

All 280 cells with one epoch, eight workers: none failed, 95 s of wall time, largest peak working
set of a worker 501 MB (local record under `C:/twinlink_runs/dyssol-dynamic-lc/`, not an
artifact). The dry run surfaced one edge case:

* **Rollouts of ARX diverge at small N in single seeds** (largest errors of the product moisture
  over the whole run at N = 1: 2.0e+112 kg/kg in seed 3, 9.1e+06 in seed 4; at N = 2: 3.8e+06 in
  seed 2; at N = 4: 20.8 in seed 5; none at N = 8). With stride 8 a run of 217 steps gives 19
  windows, and ARX(4, 2) on four targets and three inputs has 26 coefficients per target.
* ARX and persistence have no epochs: **their numbers in the dry run are their final numbers.**
  They were seen before any network was trained with the full settings. Networks were seen with
  one epoch only.

Changed in the evaluation after this dry run and before the main run (commit of this section):
an error that is not finite counts as infinite in medians and leaves its N without a test; and
every family is tested a second time on the logarithms of the errors (`verdict_log`),
**descriptive only**, because one diverged rollout dominates the mean of the raw differences.
The reading of section 8 stays on the test as fixed there.
