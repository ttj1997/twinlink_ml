# NN -- Calibration and transfer on the stock spray granulator: how many "plant" runs?

Status: **design for approval; nothing has run.** Sections 1 to 13 are the design and the
pre-registered reading; they are committed before any Dyssol run of this study. Section 14 lists
what the design leaves open and has to be decided by the project lead before the first stage;
two of these points change the design as ordered (targets, deviations that reach the size). The
numbers the design leaves open by rule (cost, grid, thresholds, tuning settings) are fixed by the
rules stated here and entered by own commits before the stage that uses them. Branch
`dyssol-sprgran-transfer`, worktree `C:/twinlink_work/sprgran-transfer`, from `master` 417845e
(the merge of the probe of Befund 137; `origin/master` f73fc04 does not hold the spray
granulator yet). Document number and finding number open. Task and specifications of the project
lead: 2026-12-02 (section 2).

Everything below is a rehearsal on a placeholder: the stock unit "Fluidized bed spray
granulator" of Dyssol with the design of Befund 137 (docs/56) stands in for the simulation, the
same unit with deliberate deviations for the plant. **No statement of this study holds for a real
granulator; the number of plant runs it gives is a lower bound for the laboratory** (section 10).

## 1. Occasion

The next work package (TUHH-B-AP 2, experimental validation of the ML models) plans laboratory
runs of fluidized bed spray granulation with varying manipulated variables (inlet air
temperature, gas velocity, spray rate) and several material systems. The data are to calibrate
the ML models and to carry data-driven transfer models from simulated to real data. Two numbers
are needed for the planning of those runs and cannot be read from AP 1: how many plant runs a
calibration needs, and how that number grows with the distance between simulation and plant and
with the interval at which the particle size is sampled. This study measures both on the one
object in the repository that has a spray rate and a particle size: the stock spray granulator
(Befund 137).

Precedents in the repository, on the grey-box model: plant variants with separable deviations
(`simulation/plant_variants.py`, docs/17), the hybrid of physical model and residual network
against refit and pure network (Befunde 122, 124, 125; docs/39, 41, 42), pretraining plus
fine-tuning on a static balance (Befund 120, docs/37). The learning-curve method on Dyssol data
is that of Befund 136 (docs/55).

## 2. Specifications of the project lead (2026-12-02)

Spray granulator, continuous ("const holdup"): the laboratory runs of AP 2 are continuous, not
batches (appendix A proposes a note for docs/02). Design for approval, no runs.

1. Targets: d10, d50, d90 and the bed mass; exhaust temperature and exhaust humidity as secondary
   targets; the moisture is excluded.
2. "Plant" = parameter deviation plus deviation outside the model class: (a) overspray,
   elutriation share and heat loss in two strengths (small, large); (b) an unmeasured disturbance
   (inlet air humidity or ambient temperature, drifting, not given to the model as an input);
   (c) a sensor model: noise and lag on exhaust temperature and humidity; (d) sizes only as
   sparse samples (fixed interval, sampling error), the interval as a factor (e.g. 15, 30,
   60 min).
3. Arms: A persistence and ARX with the cumulated spray mass (plant only); B ML on the
   simulation, uncalibrated; C ML on the plant only; D ML on the simulation plus fine-tuning;
   E Dyssol with calibrated parameters (calibrated on the same plant runs); F E plus a learned
   residual model. E is obligatory.
4. Learning curve over 1, 2, 4, 8 plant runs (16 if affordable), 3 to 5 seeds, median and range,
   run-level splits. Test: plant runs with another form of excitation than in the training.
5. Run length at least 1 to 2 residence times (6 to 8 h); before it a probe with the full batch
   size on cost and solver stability at the changed parameters. Constant runs stay out.
6. Reading fixed beforehand: the number of plant runs needed is a lower bound for the laboratory
   (placeholder unit, sand, synthetic deviation). Measured is how it grows with the strength of
   the deviation and with the sampling interval.
7. The conversion between mass flow and volume flow of the gas is documented with its
   temperature dependence, as a template for the experiment plan.

The dryer of Befund 136 is the fallback. Long-run rules of `CLAUDE.md`; before every start a
check for the licence dialog.

## 3. Simulation and plant

### 3.1 Simulation S

`SprayGranulatorSetup()` of Befund 137, unchanged: chamber 0.15 m, 2.0 kg bed, start bed 400 um,
nuclei 150 um at a share of 0.008 following the suspension, suspension with 30 % solids, const
holdup, bottom spray (confirmed deviation from docs/02), tolerances of the unit's solver 1e-5 and
1e-8, the supplemented copy of the materials database. Changed for runs of 8 h: the size grid
(section 4).

### 3.2 Plant P

The same flowsheet with four kinds of deviation. Two plants, **P-small** and **P-large**, differ
in (a) only; (b), (c) and (d) are the same in both. A third plant **PP** (pilot, its own values
between the two) serves to fix tuning settings and is not part of the reading (as the pilot
plants of docs/17).

**(a) Parameters of the unit** (all three are constants of the unit; E calibrates exactly these):

| Parameter | S | P-small | PP | P-large | Remark |
|---|---|---|---|---|---|
| `K_os`, overspray [-] | 0 | 0.05 | 0.08 | 0.15 | share of the suspension that bypasses the bed to the dust |
| `a_elu`, share of the bed considered for elutriation [1/s] | 1e-05 | 1.5e-05 | 2e-05 | 3e-05 | Befund 137: all of it leaves as dust |
| `alpha_conv_loss_gasph`, heat loss of the gas phase [W/(m2 K)] | 0 | 3 | 5 | 9 | wall area 0.318 m2: 1.0, 1.6 and 2.9 W/K; docs/02 has 2.0 W/K as a placeholder |

All values are **PLACEHOLDERS** chosen for the study. `alpha_conv_loss_solph` stays 0 (the unit
multiplies it with the surface of the particles, not of the wall).

**(b) Unmeasured disturbance.** The vapour mass fraction of the fluidization gas drifts within a
run: a piecewise linear course on time points 600 s apart, drawn per run as a mean-reverting
random walk around 0.010 within 0.004 to 0.016 (S: constant 0.010). It is not an input of any
model and not a parameter of E. The ambient temperature `T_env` is a constant parameter of the
unit and cannot drift within a run; it is drawn once per plant run in 288 to 303 K (S: 293 K) and
acts through the heat loss only. Both are placeholders. Whether Dyssol takes a time series of the
compound fractions of a feed without trouble is checked in the probe (section 11).

**(c) Sensor model**, applied to the exported exhaust temperature and exhaust humidity on the 1 s
grid before the model grid is taken, in the order of the sensor path of docs/17: first-order lag,
then noise. Placeholders: lag 30 s (temperature) and 60 s (humidity); Gaussian noise with a
standard deviation of 0.2 K and 2e-04 kg/kg. Models see the measured values; the errors are
reported against the true values (section 8).

**(d) Sparse size samples.** d10, d50 and d90 of the bed are available at fixed intervals only:
**15, 30 and 60 min** (a factor of the study, applied to the same Dyssol runs). A sample carries a
relative sampling error, independent per quantile and sample, Gaussian with a standard deviation
of 2 % (placeholder). The first sample is taken at the start of the run (the start bed is known
with the same error).

**What the deviations reach.** In this unit the growth does not depend on moisture or
temperature. (b), (c) and the heat loss therefore act on the secondary targets only; the size is
reached by the overspray (a factor on the growth), marginally by the elutriation share, and by
the sampling (d). As specified, the size task differs from the simulation by little more than a
slope. Section 14, point 2, proposes a deviation outside the model class that reaches the size.

## 4. Runs, excitation, grids

* **Run length 28800 s (8 h)**, 1.8 residence times of the solids at the nominal point (2 kg over
  1.26e-04 kg/s = 4.4 h; from the design). Start from state A of Befund 137 in every run.
* **Inputs**: gas temperature 343.15 to 373.15 K, gas mass flow 0.026 to 0.040 kg/s, spray rate
  0.9 to 1.8 kg/h (bounds of Befund 137, unchanged).
* **Training form**: holds of 120 to 600 s per channel, levels uniform, ramps of 5 s (the form of
  Befund 137, the only one whose runs all finished). **Test form**: holds of 300 to 900 s with
  ramps of 240 s, i.e. the inputs move most of the time. No run has constant inputs: in Befund
  137 runs with constant inputs were several times as slow and partly stuck.
* **Size grid**: classes of 25 um from 100 um to an upper end fixed by the probe (start value
  1600 um, 60 classes). Rule: the smallest upper end, in steps of 250 um, for which the top class
  holds less than 0.1 % of the bed mass at the end of every probe run. Reason for the start
  value: in Befund 137 the median grew by 31 to 33 um/h with const holdup; whether that rate
  holds over 8 h is not known.
* **Grids in time**: 1 s grid kept, model grid 25 s (Befund 94). The first 900 s of a run are not
  evaluated for the secondary targets (thermal start-up in Befund 137: at most 431 s).
* **Stuck runs.** A run that does not get past a time point (rule of Befund 137: the last process
  time printed more than 20 times) or exceeds its wall-time limit is recorded and replaced by the
  next reserve seed of its pool; the number of replacements is reported per pool. If more than a
  quarter of the runs of a pool have to be replaced, the study stops and reports (section 12).

## 5. Pools

Seeds are those of the excitation plans. P-small and P-large use the **same plans and the same
draws of (b)**, so that the two strengths are paired run by run and the design runs of arm E
serve both.

| Pool | Runs | Form | Use |
|---|---|---|---|
| S training | 32 | training | B, pretraining of D |
| S validation | 8 | training | early stopping of B |
| P calibration (per plant) | 16 (8 if 16 is not affordable, section 12) | training | the n runs of the learning curve, nested |
| **P test (per plant)** | 8 | **test** | **the test set of the reading: plant runs with the other form of excitation** |
| PP tuning | 8 | training | tuning settings of C, D and F |
| PP check | 4 | test | tuning settings |
| reserve | 4 per pool | as the pool | replacement of stuck runs |

A run belongs to exactly one pool; windows and samples never cross runs. There is no validation
pool on the plant: every plant run used for stopping would be a plant run that the count of
section 7 has to include. C, D and F therefore train with fixed budgets (section 6).

## 6. Models and arms

**What a model sees.** On the model grid: the three inputs (applied in the history, planned in
the future, as in docs/55), the measured exhaust temperature and humidity, and the last size
sample held, with its age in seconds as a channel. **What it predicts**: exhaust temperature and
humidity over the next 36 steps (900 s, the horizon of Befund 94), and d10, d50, d90 at the next
sample time (36, 72 or 144 steps ahead, by the sampling interval). The loss of the sizes is taken
at the sample times only. The pipeline of Befund 94 has no loss on sparse targets; it is added
behind a switch, with a regression test that the switch off reproduces the numbers of Befund 136.

The simulation data pass through the same sampling path (same interval, no sampling error, no
sensor model), so that B and D are trained per sampling interval for the task they are tested on.

| Arm | Built from | Plant runs used |
|---|---|---|
| **A** | persistence (sizes: the last sample; exhaust: the last value) and **ARX with the cumulated spray mass** (sizes: change since the last sample regressed on the suspension mass sprayed since then; exhaust: ARX(4, 2) of Befund 94) | n |
| **B** | composite GRU and LSTM of Befund 94, trained on S, early stopping on S validation | 0 |
| **C** | the same networks trained on the plant runs only, fixed number of epochs | n |
| **D** | B, then fine-tuning on the plant runs, fixed number of epochs and learning rate | n |
| **E** | Dyssol with `K_os`, `a_elu` and the heat loss calibrated on the plant runs | n |
| **F** | E plus a GRU or LSTM on the residual (plant minus E), trained on the plant runs | n |

Reference lines without plant runs: B, and **E0**, the uncalibrated simulation S run on the test
plans.

**Tuning settings** (epochs of C, D and F; learning rate of D; which layers D adapts) are chosen
on the pilot plant PP by the error on the PP check runs at n = 4, from a small grid stated in
the YAML before the PP runs, and entered by an own commit before any run of the main plants.

**Arm E in detail.** Calibrating by a direct search would need of the order of 40 Dyssol runs of
8 h per parameter set tried and per cell; that is not affordable. E is therefore calibrated on a
response surface:

1. For every calibration plan and every test plan, S is run at the 15 points of a central
   composite design in the three parameters (box: `K_os` 0 to 0.25, `a_elu` 5e-06 to 4e-05, heat
   loss 0 to 12 W/(m2 K)). These runs carry neither (b) nor (c).
2. Per plan, output and time point a quadratic surface in the parameters is fitted to the 15
   runs.
3. Calibration of a cell: least squares of the surface against the plant observations of its n
   runs (size samples and measured exhaust temperature and humidity, each scaled with its
   placeholder error), over the three parameters within the box.
4. Prediction on a test plan: the surface at the calibrated parameters.
5. **Check of the surface**: for the cells of the reading at the largest n (2 plants, 3
   intervals, seed 1) Dyssol is run directly at the calibrated parameters on the 8 test plans;
   the difference between surface and direct run is reported per target. Where it exceeds a third
   of the threshold of section 9, E of that plant and interval is recomputed with direct runs for
   all its cells, or reported as not evaluated if that exceeds the budget.

E predicts a whole run from its start. For the comparison with the other arms its size prediction
is **anchored** like theirs: the last sample plus the change E predicts since then. Both variants
are reported; the reading uses the anchored one.

## 7. Learning curve and seeds

n = 1, 2, 4, 8 plant runs, and 16 if the rule of section 12 allows. **Seeds 1 to 5**: a seed
permutes the calibration pool once; the n runs of a cell are the first n of that permutation
(nested over n, different between seeds, the same for both plants); the same seed initialises the
networks and draws the sampling errors and the sensor noise. Median and range over the seeds.
Scalers come from the training data of the cell (S for B and D, the plant runs for C). Cells:
2 plants x 3 intervals x 4 (or 5) n x 5 seeds for each of the arms with plant runs.

Arm D is repeated once with every target multiplied by `1 + 1e-12 u` (arm R of docs/55) to
measure the reproduction noise of its medians.

## 8. Numbers

On the **test pool of the plant** (test form), always named, in physical units:

* **Sizes**: per run the root mean square, over the sample times of the run, of prediction minus
  **true** size (um), median over the 8 runs. The same against the noisy samples is in the
  records. The prediction is made from the noisy last sample.
* **Exhaust temperature and humidity**: per run the root mean square error over the rollout
  steps 1 to 36 against the true value (and against the measured value, in the records), median
  over the runs.
* Per (arm, plant, interval, n): median and range over the seeds.
* The floor: the error of the anchoring alone, i.e. what the sampling error of the last sample
  leaves (per quantile and interval); the loss of the 25 s grid for the secondary targets.
* For E: the calibrated parameters against the true ones, per cell.
* Bed mass: see section 14, point 1.

## 9. Pre-check, thresholds, n\*

**Pre-check** (after the data stage, before any fit; own artifact):

1. spread of the targets over the runs per pool; the change of each size quantile between two
   samples per interval;
2. the error of E0 and of persistence on the test pool of each plant;
3. the floor of section 8;
4. the thresholds by the rule below.

**Threshold of a size quantile, per sampling interval: 10 % of the median, over the 8 test runs
of P-large, of the standard deviation of the change of the quantile from one sample to the
next** (true values). Reason: with an integrating target the spread within a run is the growth
itself and would make a threshold that any straight line meets; the change between samples is
what a model has to predict. The 10 % are a setting, as in docs/55. Thresholds of the secondary
targets by the rule of docs/55, section 7 (10 % of the median within-run standard deviation, test
pool of P-large). A target whose threshold lies below its floor is not read.

**Stop rules of the pre-check.** If E0 meets the threshold of d50 on P-large at all three
intervals, the plant does not differ from the simulation in what is measured: the study stops
and reports (no training). If persistence does, the task is trivial: the same.

An arm **meets the threshold at n** if the median over the seeds is at or below it. **n\*** of an
arm in a cell (plant, interval): the smallest n of the grid from which on it meets the threshold
at every larger n as well; 0 for B and E0 if they meet it. A median within the reproduction noise
of the threshold makes n\* a range of the adjacent grid steps (`CLAUDE.md`, Befund 131).

## 10. Pre-registered reading

On **d50, test pool of the plant, anchored prediction against the true size**.

0. **Feasibility first**: per arm, plant, interval and n the number of seeds at or below the
   threshold.
1. **The table of n\***: arms A (ARX), C, D, E, F by plant (small, large) and interval (15, 30,
   60 min), with B and E0 as the lines without plant runs.
2. **Growth.** With n\*(s, i) the smallest n\* over the arms C, D, E and F in the cell:
   * **G0** -- n\* <= 2 in all six cells: at this distance a calibration is cheap, whatever the
     strength and the interval;
   * **G1** -- n\* exists in all six cells and is larger at P-large than at P-small or at 60 min
     than at 15 min in at least one comparison: the number grows, and the table says by how much;
   * **G2** -- in at least one cell no arm reaches the threshold up to the largest n;
   * **undecided** -- the outcome hangs on medians within the reproduction noise.
3. **Which arm.** Paired tests over the seeds (`evaluation/paired_resolution.py`; a seed shares
   the permutation of the pool), Holm per family; a family is one pair of arms, one target, one
   plant and one interval over the grid of n. A rank is claimed only where the uncorrected test
   is resolved and the Holm-adjusted p value is below 0.05. Families of the reading: D against C
   (does the simulation help?), D against E, F against E, F against D. Per cell:
   * **M-phys** -- E has the smallest n\* and no ML arm (C, D, F) is resolved better than E at
     E's n\*;
   * **M-ml** -- D or C has an n\* and is resolved better than E there, or has one where E has
     none;
   * **M-hyb** -- F has an n\* and is resolved better than both E and D at its n\*;
   * **M-none** -- no arm has an n\*; **M-open** -- several arms have one, no rank is resolved.
4. **Wording fixed beforehand**: whatever the outcome, the number of plant runs is reported as a
   **lower bound for the laboratory**: the plant is the simulation's own unit with changed
   constants, sand, synthetic disturbance and noise, and the start bed is known. What is carried
   to the experiment plan is how the number grows with the strength and with the sampling
   interval, not the number itself.

**Reported without a reading**: d10 and d90, the secondary targets, E not anchored, the errors
against the measured values, the calibrated parameters of E, C against A, training times.

## 11. Conversion between mass flow and volume flow of the gas (template for the experiment plan)

The simulation takes the gas as a **mass flow**; the laboratory plant controls a **volume flow**
(docs/02), and the velocity in the bed is a third quantity. With the gas as an ideal gas,

    m = rho(T, p, y) * V,    rho = p * M / (R * T),    1 / M = (1 - y) / M_air + y / M_vapour,

where `T` is the temperature **at the place where the volume flow is measured**, `y` the vapour
mass fraction there, `M_air` = 0.028951 kg/mol and `M_vapour` = 0.0180154 kg/mol (the values of
the materials database and of Dyssol's default). The superficial velocity in the bed is
`u = m / (rho(T_bed, p, y_bed) * A)` with the cross-section `A`.

Computed from these formulas at 101325 Pa and y = 0.01 (not from an artifact):

| Density [kg/m3] at | 20 degC | 60 degC | 70 degC | 90 degC | 100 degC |
|---|---|---|---|---|---|
| y = 0.01 | 1.196 | 1.053 | 1.022 | 0.966 | 0.940 |

| Volume flow, measured at | 20 degC | 70 degC | 90 degC | 100 degC |
|---|---|---|---|---|
| 80 m3/h is a mass flow of [kg/s] | 0.0266 | 0.0227 | 0.0215 | 0.0209 |
| 100 m3/h | 0.0332 | 0.0284 | 0.0268 | 0.0261 |
| 120 m3/h | 0.0399 | 0.0341 | 0.0322 | 0.0313 |

| Mass flow [kg/s] | is a volume flow [m3/h] at 20 degC | at 70 degC | at 90 degC | at 100 degC | velocity in the bed at 60 degC, y = 0.02, 0.15 m chamber [m/s] |
|---|---|---|---|---|---|
| 0.026 | 78.2 | 91.6 | 96.9 | 99.6 | 1.41 |
| 0.031 | 93.3 | 109.2 | 115.6 | 118.7 | 1.68 |
| 0.040 | 120.4 | 140.9 | 149.1 | 153.2 | 2.16 |

Consequences for the plan: (1) the same volume flow is 21 % less mass at 100 degC than at 20 degC,
so it has to be recorded where and at which temperature the flow is measured; (2) at a constant
volume flow set point, a change of the inlet temperature changes the mass flow, i.e. the two
manipulated variables are coupled unless the controller is on the mass flow; (3) the vapour
content changes the density by 0.6 % per 0.01 of mass fraction; (4) in this study the models get
the mass flow as applied by Dyssol.

## 12. Stages, cost, compute rules

`probe` -> commit of grid, wall limits and pool sizes -> `data --dry-run` -> `data` (S, P-small,
P-large, PP) -> `design` (runs of arm E) -> `precheck` -> commit of the thresholds ->
`tuning` (PP) -> commit of the tuning settings -> `training --dry-run` -> `training --probe` ->
full suite -> `training` -> `analyze`.

**Probe (before anything else; decides whether the study runs on this unit).** Four runs of 8 h
at once, with the full size grid: S, P-small and P-large in the training form and P-large in the
test form, each with (b). Then the same four alone, one after another, for the two that took
longest. Reported: simulation and wall time, saved time points, peak memory per process, size of
result file and export, the top-class share, whether a run stuck, whether Dyssol took the time
series of the gas humidity. A second batch of four at the corners of the box of arm E.

**Estimate, to be replaced by the probe** (from Befund 137: 47 s of simulation for an excited run
of 2 h alone with 30 classes; about twice that with 60 classes in the dry run): an 8 h run of the
order of 5 to 10 min in a batch of four.

| Block | Dyssol runs of 8 h |
|---|---|
| S training and validation | 40 |
| P-small and P-large, calibration and test | 2 x 24 |
| PP | 12 |
| arm E: 15 design points x (16 calibration + 8 test plans) | 360 |
| arm E: check of the surface | 48 |
| **Sum** | **508** (372 with calibration pools of 8) |

That is 127 batches of four, i.e. of the order of 10 to 20 h of wall time for the Dyssol part,
and about 500 starts of `DyssolC`. The training is small beside it (networks of Befund 94 on at
most 32 runs).

**Budget rule (cuts decided before the main run, in this order)**, against a wall-time budget of
the Dyssol part to be set by the project lead (section 14, point 4): calibration pools of 8
instead of 16 (n up to 8); seeds 3 instead of 5 for E and F; test pools of 6 instead of 8. If the
projection still exceeds the budget, the study is put before the project lead again.

**Compute rules.** Long-run rules of `CLAUDE.md`: a dry run over all units (every run cut to
150 s) before each main stage; the probe with full-size batches is the basis of the worker
count; at most four `DyssolC` processes; units are the runs (data) and the cells (training),
written at once, resumable, a failing unit recorded without stopping the others; main runs
started detached; stage outputs as `.json.gz`; result files deleted after the export. Scripts
are committed before they run; clean tree for every run that writes an artifact. **Licence
dialog**: before every stage one `DyssolC --version`; a start that has not begun its job after
2 min is stopped, nothing more is started, and it is reported (rule of the project lead of
2026-12-02, `runner.run_script(start_timeout_s=...)`). No Python file in a run folder. The full
suite of the branch only while no other suite runs.

## 13. What is reused and what has to be written

Reused unchanged: `dyssol_dynamic.spray_granulator` (flowsheet, setup, plans), `runner`,
`export` (distributions, quantiles), `installation`; the models and the evaluator of Befund 94;
`learning_curve` (n\*, Holm, paired tests); `evaluation/paired_resolution.py`.

To be written, in the package `dyssol_dynamic` with frozen dataclasses and tests on synthetic
exports: the unit parameters of (a) and a time series of the gas humidity in the script; the
plant path (sensor model, sparse samples with error); a data source for the spray granulator
behind the `DataSpec` interface (as `datasource.py` for the dryer; `DataSpec.new_study(...)`,
exceptions listed as in docs/55, section 2.1); the loss on sparse targets; the response surface
and the calibration of arm E; the residual model of arm F; the ARX with the cumulated spray mass;
driver, analysis script with the reading in its docstring, YAML.

**Fallback: the dryer of Befund 136.** If the probe shows that runs of 8 h on the spray
granulator are not obtainable (stop rule of section 4, or a cost beyond the budget after all
cuts), the study is not carried out on this unit. A version on the dryer (models and chain exist;
no size, liquid with the solids feed) would be a different design and is put before the project
lead as such; it is not started without approval.

## 14. Open for the project lead before the first stage

1. **The bed mass is not a target in the mode specified.** With "const holdup" the unit holds
   the solids mass at 2.000 kg to 4e-08 kg (Befund 137), also with overspray and another
   elutriation share. Proposal: replace it by the **solids mass flow of the product** (what a
   laboratory would weigh at the discharge), as a secondary target on the model grid. The dust
   flow is `a_elu` times a constant mass and would be a constant per plant.
2. **None of the deviations outside the model class reaches the size** (section 3.2). As
   specified, the size of the plant differs from the simulation by the overspray, which E
   calibrates exactly, and by the sampling error. The expected outcome is then n\* = 1 for E on
   the size at every strength, which answers little. Proposal: add **(b2), an unmeasured drift of
   the solid fraction of the suspension** (docs/02 lists it as a disturbance: 0.20 to 0.40 around
   0.30; here a slow drift within 0.26 to 0.34), which changes the growth within a run and is
   neither an input of the models nor a parameter of E. Optionally, as a structural deviation,
   the growth moment `k` = 3 on the plant (size-dependent growth; changes the width of the
   distribution).
3. **Arm E on a response surface** instead of a direct search (section 6), with the check by
   direct runs. The alternative, a direct search, multiplies the Dyssol runs by an order of
   magnitude.
4. **Budget of the Dyssol part** in wall time, and with it whether n = 16 is run (section 12).
   Proposal: 16 h, n = 16 only if the probe projects the full programme within it.
5. **The placeholders of section 3.2**: the two strengths of (a), the range of the drift, lag
   and noise of the sensors, the sampling error of 2 %. If the laboratory has numbers for its
   sampling and its sensors, they belong here.
6. **The threshold rule for the sizes** (section 9) is new: 10 % of the spread of the change
   between two samples.
7. **Base of the branch**: `master` 417845e, which is ahead of `origin/master`. If the merge of
   the probe changes before it is pushed, the branch is rebased before the first code commit.

## 15. Pre-probe of 2026-12-02 (trial runs in a scratch folder; seen in the session, in no artifact)

Run while the project lead was at the machine, because every start of `DyssolC` can wait for the
licence dialog: one process with three jobs, then four runs of 8 h at once (60 size classes to
1.6 mm, the supplemented database, wall-time limit 25 min). They are not the probe of section 12
and replace nothing of it; the plant here is the simulation with an overspray of 0.15 only.

| Run of 8 h | Outcome | Simulation / wall | Saved points | Export, result file |
|---|---|---|---|---|
| S, test form | finished | 289 s / 344 s | 6650 | 62 MB, 769 MB |
| overspray 0.15, test form | finished | job 1236 s | 11342 | 106 MB, 1273 MB |
| S, training form | stopped at the limit at 28348 s of 28800 s | more than 1500 s | - | - |
| overspray 0.15, training form | stopped at the limit at 21163 s | more than 1500 s | - | - |

* No run stuck (all logged times differ); the two that were stopped were advancing in small
  steps. The working set of a process reached about 1.1 GB.
* **The estimate of section 12 is too low.** An 8 h run cost between 6 min and more than 25 min in
  a batch of four, not 5 to 10 min. The training form (holds with ramps of 5 s) is the expensive
  one, the test form (inputs moving most of the time) the cheap one. With 508 runs the Dyssol
  part would be of the order of 25 to 50 h, not 10 to 20 h.
* The size grid to 1.6 mm suffices: the median went from 400 to 703 um in 8 h in S (648 um with
  the overspray), d90 to 850 um, and the top class held less than 1e-10 of the bed mass. The
  balances of the two finished runs close to 1.1e-06 (mass) and 1.5e-05 (heat).
* The overspray acts as expected: the growth of the median over 8 h is 248 um against 303 um, and
  the solids in the exhaust rise from 0.020 to about 0.04 g/s.
* **Several jobs in one script do not save licence checks.** One process ran three jobs without
  trouble, but the CodeMeter log showed 43 licence accesses for the three jobs against 17 for a
  single start: the licence is checked per job. Fewer starts are to be had only through fewer
  runs.

**Ways to fewer and cheaper Dyssol runs, for the decision of section 14** (each run is one licence
check; none of this is decided):

| Variant | Dyssol runs |
|---|---|
| as designed (calibration pools of 16, 15 design points for arm E) | 508 |
| calibration pools of 8 | 372 |
| in addition a star design of 7 points for arm E (centre and two points per parameter; no interaction terms in the surface) | 244 |
| in addition the check of the surface for one plant only | 220 |

Cheaper runs, each to be confirmed by the probe of section 12: an excitation that keeps the
inputs moving in the training pools as well (the training and the test form would then differ in
hold and ramp lengths, not in kind); 30 size classes of 50 um instead of 60 of 25 um; runs of 6 h
instead of 8 h (1.4 residence times).

## Appendix A. Proposed note for docs/02 (not entered; for the managing session)

docs/02 records the laboratory as a batch operation in three places: the legend of the status
`LAB` (measured "on the dryer and with MCC pellets, not on the granulation"), the table "Plant
geometry" (row "Operating mode": "lab **batch**"), and the paragraph below it ("For AP 2 the level
control is to be switched off or parametrized as batch operation"). Proposed dated note, to be
placed below that paragraph, the existing text unchanged:

> **Note (2026-12-02, statement of the project lead).** The laboratory runs of the next work
> package (TUHH-B-AP 2) are **continuous** spray granulation runs, not batches. The batch
> operation recorded in this document with the status `LAB` comes from the previous project
> TwinGuide (dryer, inert material) and does not describe those runs. The sentence above, that
> the level control is to be switched off or parametrized as batch operation for AP 2, no longer
> holds: a continuous discharge belongs to the validation experiment. The `LAB` ranges of this
> document (temperatures, volume flow, spray rate, moisture) remain what they are: values of the
> dryer runs with inert material, without growth.
