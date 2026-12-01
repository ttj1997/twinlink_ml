# 54 -- Dynamic Dyssol runs as a data source: probe of the tool chain

Status: **descriptive; no pre-registered reading, no training, no study.** A probe of the chain
excitation plan -> Dyssol script -> run -> export -> fixed time grid -> checks, on units and data
shipped with Dyssol. Branch `dyssol-dynamic-probe` (from `master` 68610f6), worktree
`C:/twinlink_work/dyndyn`. Document number 54, finding number 135 (lab book: "Befund 135"); merged into `master` on 2026-12-01.
Code `src/twinlink_ml/dyssol_dynamic/`, driver `scripts/run_dyssol_dynamic_probe.py`, tests
`tests/test_dyssol_dynamic.py`. Every number below is in
`artifacts/runs/dyssol_dynamic_probe_v1.json` (written at 13a7cee, `git/dirty` False) unless the
sentence says otherwise. Task and decisions of the project lead: 2026-12-01 (sections 2 and 15).

Sizes: MB = 2^20 bytes, GB = 2^30 bytes.

## 1. Occasion

A6 of the work plan asks for training on data of existing Dyssol models; the stationary part is
done (Befund 128, docs/45), the dynamic part waits for the granulation model of TUHH-A
(docs/48). This probe answers a narrower question first: **does the chain for dynamic Dyssol
data work on this machine, and what does a run cost?** It says nothing about spray granulation
and nothing about learnability.

## 2. Task (project lead, 2026-12-01)

Own worktree, no merge, no push; wall-clock budget about 2 h. Stage a: the granulator example
unchanged, export, fixed grid, mass balance. Stage b: the unit "Fluidized bed dryer" in a small
flowsheet, inputs from an excitation plan (gas temperature, gas flow, spray feed), 3 runs of 1 h
process time. Material properties with their source; the sorption isotherm named as a
placeholder. Measured: compute time per process second, behaviour at steps, error of the fixed
grid; projection for 16 and 64 runs of 2 h each. No training.

## 3. What the installation holds

Dyssol 1.6.0 (`C:/Program Files/Dyssol`). Seen in the session, not in the artifact: `DyssolC -m`
with the units folder lists thirteen dynamic units besides the inlet and outlet -- Agglomerator,
Calcination rotary kiln, Crusher PBM TM, Decanter centrifuge, Filter gas, Fluidized bed dryer,
Fluidized bed spray granulator, Granulator, Granulator simple batch, Roller compactor dynamic,
Solids bunker, Solids bunker non-mixing, Time delay. The libraries of "Fluidized bed dryer" and
"Fluidized bed spray granulator" are copy-protected and ship without source, unlike the units
of the university group that come with their source (Granulator, Agglomerator, Bunker); their
equations can be checked against the help only. The licence terms of these two units have not
been checked.

The help of the dryer names neither its ports nor its parameters. The artifact holds both as
Dyssol saved them in a result file (`dryer_unit_as_saved_by_dyssol`): four ports ("External
nuclei", "Fluidization gas", "Dust", "Product") and 33 parameters, all constants.

## 4. Tool chain

* `excitation.ExcitationPlan`: per channel own hold times (whole seconds) and own levels, seeded
  by the plan's seed and the channel's position. Dyssol interpolates linearly between the time
  points it is given; a step is two time points `edge_s` apart (1 ms), a larger `edge_s` is a
  ramp that ends at the step time.
* `flowsheets`: the script of the stock granulator example (result path replaced, export keys
  appended) and the script of the dryer flowsheet.
* `runner`: one `DyssolC` process per script; wall time, Dyssol's own simulation and job time,
  peak working set, error and warning lines.
* `export`: parser of the text export, linear interpolation onto a fixed grid, and the error of
  a fixed grid (the series is sampled on the grid, interpolated back to Dyssol's time points and
  compared with the saved values; largest absolute difference and time-weighted root mean
  square).
* `installation`: lines of compounds in the materials database; parameters and ports of a unit
  from a result file.

Dyssol saves on the time points of its solvers. The grid is not uniform and differs from run to
run.

## 5. Stage a: the stock granulator example

`Example Scripts/Units/Granulator.txt`, unchanged except for the result path and the export keys
(record `stage_a`, written at 9346524).

* Wall time 7.8 s, simulation 0.21 s, job 5.79 s, peak working set 241 MB.
* 507 saved time points over 60 s, steps from 8.6e-11 s to 17.3 s (median 0.0103 s; 37 steps
  below 1 ms). Fixed grid of 1 s: 61 points.
* Mass balance over 60 s: total 1140 kg in and out, solids 600 kg, liquid plus gas 540 kg, change
  of the holdup 0, residual 0, on Dyssol's time points and on the grid. All flows of the example
  are constant, so this checks the export and the parser, not the dynamics.
* Total surface 21710.8 -> 17021.7 m2, growth rate 2.094e-07 -> 2.670e-07 m/s, mass-mean diameter
  1.015e-06 -> 1.302e-06 m; within 1 % of the final value after 4.7 to 5.0 s.
* Error of the 1 s grid: 6.15 % (surface), 3.7 % (growth rate), 2.96 % (diameter) of the range;
  of a 0.1 s grid: 0.085 %, 0.038 %, 0.036 %.

The example has no excitation and settles within about 5 s.

## 6. Stage b: flowsheet, excitation, material properties

### 6.1 Flowsheet

Two "Inlet flow" units (wet solids, gas), the unit "Fluidized bed dryer", two "Outlet flow"
units (product; exhaust with dust). **The unit has no spray inlet: liquid enters with the wet
solids only, and none of its parameters takes a time series.** The three excited inputs are
therefore time-dependent feeds: temperature and mass flow of the gas, and the liquid mass flow
carried by the solids feed (dry solids flow constant). This is not spraying onto the bed.

Dyssol wants every property of a feed at every time point of that feed. The first attempt of
stage b gave the fractions at time 0 only; all three runs stopped at initialisation (records
`stage_b_first_attempt`, written at 9346524; corrected in d275402).

Dimensions and initial state are chosen for the probe and come from no plant (`DryerSetup`):
diameter 0.5 m, height 1.5 m, weir 0.2 m; dry solids 0.02 kg/s at 293.15 K; vapour fraction of
the inlet gas 0.01; initial bed 36 kg at 313.15 K with 5 % liquid; ten size classes from 0 to
2 mm, feed and bed between 0.2 and 1.2 mm; 101325 Pa. Assumed, not checked: "Geometry" 0 is the
cylinder and "Outflow type" 0 the weir (order in the help); the sides of the rectangular variant
are set so that the cross-section is the same in both. All other parameters are the unit's
defaults, among them `epsilon` 0.6, `D_a1` 2.11e-05, `D_a2` 1.94, both heat-loss coefficients 0,
`T_env` 293 K, `T0` 298.15 K, both tolerances 1e-07.

### 6.2 Excitation

Holds of 120 to 600 s, levels uniform within: gas temperature 333.15 to 373.15 K, gas mass flow
0.15 to 0.25 kg/s, liquid with the solids feed 0.001 to 0.004 kg/s. Seeds 0, 1, 2; 3600 s of
process time; 29, 26 and 30 steps per run.

### 6.3 Material properties

Source of every property: the materials database shipped with Dyssol 1.6.0, unchanged (SHA-256
`30188fb7...`, full digest and the lines of the four compounds in the artifact,
`materials_database`). The database names its own sources in description lines: heat capacities
of H2O and H2O_gas "At 20degC from VDI", vapour pressure of water from the NIST Chemistry
WebBook (Antoine parameters), enthalpy of Sand from the NIST JANAF tables with an adjusted
polynomial.

| Compound (role) | Entries |
|---|---|
| Air (gas) | molar mass 0.028951 kg/mol; heat capacity 1006 J/(kg K), constant; density: ideal gas; viscosity: table 253.15 to 373.15 K (1.63e-05 to 2.17e-05 Pa s); thermal conductivity: table over T |
| H2O (liquid) | heat of vaporization 40660.5 J/mol; heat capacity 4185 J/(kg K), constant; density, viscosity, thermal conductivity: tables 273 to 373 K; vapour pressure: exponential form with 4.6543, -1435.26, -64.848 for 255.9 to 373 K; no molar mass |
| H2O_gas (vapour) | heat of vaporization 40660.5 J/mol; heat capacity 1906 J/(kg K), constant; density and thermal conductivity: tables over T; viscosity 9.6e-08 Pa s, constant; vapour pressure as for H2O; no molar mass |
| Sand (solid) | molar mass 0.06008 kg/mol; heat capacity 830 J/(kg K); density 2200 kg/m3; thermal conductivity 0.335 W/(m K) |

**Sorption isotherm: placeholder.** The unit has no isotherm. Its equilibrium moisture content
`X_eq` is one constant, independent of temperature and of the humidity of the gas. The value used
is the unit's default, 0.01 kg/kg, without a source, together with the defaults `X_crit` 0.2 and
`n_phi` 1.2. The product moisture of all runs comes down to 0.0102 kg/kg, i.e. to `X_eq`. In the
predecessor project the prediction of the moisture failed at the isotherm; nothing in these data
bears on that.

## 7. Stage b: the three runs

Records `stage_b/0`, `/1`, `/2` (written at f173fcd). All three returned without an error or a
warning line; all values finite, the moisture never negative.

### 7.1 Time and size

| Run | Steps | Wall [s] | Simulation [s] | Wall per process second [ms] | Simulation per process second [ms] | Peak working set [MB] | Result file [MB] | Export [MB] | Saved time points |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 29 | 40.9 | 9.84 | 11.4 | 2.73 | 336 | 328 | 11.9 | 12391 |
| 1 | 26 | 38.2 | 8.34 | 10.6 | 2.32 | 316 | 289 | 10.7 | 11110 |
| 2 | 30 | 26.9 | 5.45 | 7.46 | 1.51 | 305 | 209 | 8.73 | 9106 |

The simulation is 20 to 24 % of the wall time; the rest is loading, saving and exporting. The
result file (`.dflw`) holds 209 to 328 MB per hour of process time, the text export 9 to 12 MB.

### 7.2 Dyssol's time points and the plan

Steps between saved time points: smallest 9.4e-08 to 2.9e-07 s, median 0.0665 to 0.106 s,
largest 6.95 to 12.8 s; 2381 to 2896 steps below 1 ms per run; 9 to 468 saved points in the first
second after a step. On the 1 s grid the exported gas temperature differs from the plan by at
most 5e-10 K, gas flow and liquid feed by at most 4.8e-13 and 8.5e-15 kg/s.

### 7.3 At the steps

Excursion: largest distance of an output from the band between its value before a step and its
value 2 s after it; in brackets the same within the last second of that window.

| Run | Output | Step of gas temperature | Step of gas flow | Step of liquid feed |
|---|---|---|---|---|
| 0 | product moisture [kg/kg] | 0 (0) | 0 (0) | 1.9e-07 (0) |
| 0 | product temperature [K] | 0.0009 (0) | 0.16 (0.076) | 0.00026 (0.00026) |
| 0 | exhaust temperature [K] | 0.00069 (0) | 25.5 (0.056) | 0.0093 (6.5e-05) |
| 0 | exhaust humidity [kg/kg] | 3.5e-07 (0) | 0.00097 (9.9e-07) | 1.1e-07 (0) |
| 1 | product moisture [kg/kg] | 4.9e-08 (4.9e-08) | 7.3e-08 (0) | 1.4e-07 (0) |
| 1 | product temperature [K] | 0.11 (0) | 0.11 (0.023) | 6.2e-05 (0) |
| 1 | exhaust temperature [K] | 9.3 (0) | 10.6 (0.023) | 0.00085 (0) |
| 1 | exhaust humidity [kg/kg] | 1.9e-08 (0) | 0.00045 (1e-05) | 2.3e-07 (0) |
| 2 | product moisture [kg/kg] | 1.2e-07 (8.1e-08) | 1.9e-07 (0) | 2.5e-08 (0) |
| 2 | product temperature [K] | 0.0011 (0) | 0.065 (0.029) | 0.00019 (0) |
| 2 | exhaust temperature [K] | 0.028 (0.013) | 16.4 (0.019) | 0.003 (0) |
| 2 | exhaust humidity [kg/kg] | 3.8e-08 (0) | 0.0011 (9.8e-06) | 1.1e-07 (0) |

* At steps of the gas flow the exhaust temperature leaves the band by 10.6 to 25.5 K. The
  excursion builds up during the 1 ms edge and is gone after a second (at most 0.056 K in the
  last second of the window). In run 1 the 9.3 K under "gas temperature" belong to 1773 s, where
  the plan steps gas temperature and gas flow at the same time.
* Product temperature and product moisture stay smooth (at most 0.16 K and 1.9e-07 kg/kg).
* Step times and grid points coincide (whole seconds), and the excursion is largest at the step
  time. The minimum of the exhaust temperature on the 1 s grid is therefore the excursion itself
  (297.52, 306.68, 292.25 K), against 307.79, 308.15 and 305.23 K away from the start-up and from
  the steps. In run 2 it lies below the temperature of the solids feed (293.15 K).
* Start-up: within the first second the exhaust humidity goes from its initial 0.0101 to about
  0.0377 kg/kg; the initial state of the bed is not in balance with the gas.

The cause of the excursions has not been examined. The help describes the gas phase of the unit
as quasi-stationary.

### 7.4 Mass balance

Residual (inflow minus outflow minus change in the bed) relative to the inflow, over 3600 s; the
bed content is the sum of the unit's state variables.

| Run | Water, Dyssol's time points | Water, 1 s grid | Solids, Dyssol's time points | Solids, 1 s grid |
|---|---|---|---|---|
| 0 | -1.4e-06 | 0.00015 | -2e-08 | -9.5e-08 |
| 1 | -3.8e-07 | 0.00014 | -1.3e-08 | -9.7e-08 |
| 2 | -8.1e-07 | 0.0001 | -1.7e-08 | -6e-08 |

Product moisture and bed moisture agree to 1.1e-07 kg/kg.

### 7.5 Error of a fixed grid

Largest absolute difference; in brackets the time-weighted root mean square. Whole run:

| Run | Output | 1 s | 5 s | 10 s | 30 s | 60 s |
|---|---|---|---|---|---|---|
| 0 | product moisture [kg/kg] | 4.3e-06 (7.1e-08) | 6.3e-05 (2.2e-06) | 0.00014 (6.7e-06) | 0.00022 (2.8e-05) | 0.00044 (7.2e-05) |
| 0 | product temperature [K] | 0.22 (0.0037) | 0.28 (0.014) | 0.56 (0.034) | 1.1 (0.12) | 3.1 (0.47) |
| 0 | exhaust temperature [K] | 25 (0.65) | 25 (0.56) | 25 (0.047) | 26 (0.12) | 26 (0.47) |
| 0 | exhaust humidity [kg/kg] | 0.021 (0.00025) | 0.025 (0.00059) | 0.026 (0.00085) | 0.027 (0.0015) | 0.027 (0.0022) |
| 1 | product moisture [kg/kg] | 3.5e-06 (6.4e-08) | 5.8e-05 (2.2e-06) | 9.5e-05 (5.1e-06) | 0.00017 (2e-05) | 0.00033 (5.9e-05) |
| 1 | product temperature [K] | 0.2 (0.0028) | 0.23 (0.0097) | 0.41 (0.023) | 1.2 (0.12) | 2.4 (0.31) |
| 1 | exhaust temperature [K] | 11 (0.28) | 11 (0.023) | 11 (0.03) | 11 (0.12) | 12 (0.32) |
| 1 | exhaust humidity [kg/kg] | 0.022 (0.00024) | 0.025 (0.00059) | 0.026 (0.00085) | 0.027 (0.0015) | 0.027 (0.0021) |
| 2 | product moisture [kg/kg] | 3.6e-06 (6.6e-08) | 5.6e-05 (2.1e-06) | 0.00015 (6.8e-06) | 0.00018 (2.2e-05) | 0.00039 (7e-05) |
| 2 | product temperature [K] | 0.2 (0.0034) | 0.24 (0.0094) | 0.25 (0.018) | 0.8 (0.098) | 1.6 (0.25) |
| 2 | exhaust temperature [K] | 16 (0.48) | 16 (0.66) | 17 (0.68) | 17 (0.1) | 17 (0.25) |
| 2 | exhaust humidity [kg/kg] | 0.022 (0.00024) | 0.025 (0.00059) | 0.026 (0.00085) | 0.027 (0.0015) | 0.027 (0.002) |

Without the start-up (first 5 s) and without the windows of the steps (up to 2 s after a step):

| Run | Output | 1 s | 5 s | 10 s | 30 s | 60 s |
|---|---|---|---|---|---|---|
| 0 | product moisture [kg/kg] | 7.5e-07 (4.3e-08) | 6.3e-05 (1.7e-06) | 0.00014 (5.8e-06) | 0.00022 (2.7e-05) | 0.00044 (7.1e-05) |
| 0 | product temperature [K] | 0.028 (0.00062) | 0.28 (0.008) | 0.56 (0.026) | 1.1 (0.11) | 3.1 (0.46) |
| 0 | exhaust temperature [K] | 25 (0.54) | 18 (0.46) | 0.63 (0.028) | 1.1 (0.11) | 3.2 (0.46) |
| 0 | exhaust humidity [kg/kg] | 0.0036 (8.3e-05) | 0.0035 (0.0001) | 0.012 (0.00032) | 0.022 (0.0012) | 0.025 (0.0019) |
| 1 | product moisture [kg/kg] | 9.9e-07 (3.7e-08) | 5.8e-05 (1.8e-06) | 9.5e-05 (4.4e-06) | 0.00017 (1.9e-05) | 0.00033 (5.8e-05) |
| 1 | product temperature [K] | 0.012 (0.00028) | 0.14 (0.0059) | 0.3 (0.017) | 1.2 (0.11) | 2.3 (0.31) |
| 1 | exhaust temperature [K] | 11 (0.21) | 0.21 (0.0076) | 0.32 (0.019) | 1.2 (0.11) | 2.3 (0.31) |
| 1 | exhaust humidity [kg/kg] | 0.0019 (3.6e-05) | 0.002 (6.1e-05) | 0.014 (0.00035) | 0.023 (0.0012) | 0.025 (0.0019) |
| 2 | product moisture [kg/kg] | 8.8e-07 (4e-08) | 5.6e-05 (1.7e-06) | 0.00015 (5.5e-06) | 0.00018 (2.1e-05) | 0.00039 (6.8e-05) |
| 2 | product temperature [K] | 0.02 (0.0004) | 0.13 (0.0049) | 0.17 (0.012) | 0.8 (0.09) | 1.6 (0.24) |
| 2 | exhaust temperature [K] | 16 (0.36) | 16 (0.52) | 16 (0.6) | 0.81 (0.09) | 1.6 (0.24) |
| 2 | exhaust humidity [kg/kg] | 0.0026 (4.9e-05) | 0.0026 (8.3e-05) | 0.013 (0.00033) | 0.023 (0.0011) | 0.025 (0.0018) |

What the measure counts, stated so that the tables are not over-read:

* The measure interpolates linearly. The outputs on the gas side change with the inputs at once,
  and the measure counts such a change over one grid interval as an error.
* A grid point that sits on an excursion also distorts the reconstruction of its neighbours;
  this is why the second table still shows 11 to 25 K for the exhaust temperature at 1 s.
* Located on the kept exports (the times are not in the artifact): the largest errors of the
  product temperature at 1 s and of the exhaust humidity lie in the first second of a run; those
  of the exhaust temperature lie at steps of the gas flow.

## 8. Variants (one run each, seed 2)

**Ramp of 5 s** (`variant_ramp_5s`): every level changes linearly into the next during the last
5 s of its hold.

* Excursions: exhaust temperature at most 0.067 K (step: 16.4 K), product temperature at most
  0.055 K.
* Error of the 1 s grid away from the start-up and the ramps: 0.00099 K for exhaust and product
  temperature, 1.9e-05 kg/kg for the exhaust humidity, 4.5e-07 kg/kg for the product moisture.
  Over the whole run the exhaust temperature keeps a largest error of 6.1 K (located at the
  start of the run).
* 7531 saved time points instead of 9106, 393 instead of 2896 of them with a step below 1 ms;
  simulation 4.97 s instead of 5.45 s.
* Within the ramps the liquid feed differs from the plan by up to 4.1e-05 kg/s: Dyssol
  interpolates the mass flow and the phase fractions separately.

**Save step hint of 1 s** (`variant_save_hint_1s`, `SAVE_TIME_STEP_HINT 1`):

* 2042 saved time points instead of 9106; result file 201 instead of 209 MB, wall 28.2 instead
  of 26.9 s, simulation 7.5 instead of 5.45 s.
* The export no longer shows the inputs as applied: on the 1 s grid the exported gas temperature
  differs from the plan by up to 16 K.
* The residual of the mass balance rises to 0.6 % (water) and 0.038 % (solids).

## 9. Timing and projection

Record `timing` (written at f173fcd): runs of 7200 s of process time, plan as in stage b, seed
100 alone, seeds 101 to 108 at the same time. Machine: 8 cores (16 logical processors). The
result files of this stage were deleted after their size was recorded.

| Measurement | Value |
|---|---|
| one run alone: wall, simulation, job | 91.5 s, 38.8 s, 87.9 s |
| per process second: wall, simulation | 12.7 ms, 5.38 ms |
| result file, export | 651 MB, 24.1 MB |
| eight runs at once: wall of the batch | 229.4 s |
| eight runs at once: wall per run | 104.3 to 229.4 s |
| eight runs at once: simulation per run | 45.6 to 149.6 s |
| eight runs at once: result file per run | 425 to 671 MB |
| largest peak working set of a process | 405 MB |
| all nine runs without an error | yes |

Projection for runs of 2 h each:

| Runs | One after another | Eight at once | Result files | Export files |
|---|---|---|---|---|
| 16 | 1465 s (24.4 min) | 459 s (7.6 min) | 10.2 GB | 0.38 GB |
| 64 | 5858 s (97.6 min) | 1835 s (30.6 min) | 40.7 GB | 1.51 GB |

"One after another" is the number of runs times 91.5 s, "eight at once" the number of batches
times 229.4 s, the sizes those of the run alone times the number of runs.

* The cost does not grow in proportion to the process time: 1.51 to 2.73 ms of simulation per
  process second in the runs of 1 h, 5.38 ms in the run of 2 h alone. Whether this is the other
  seed or a slowdown with the number of saved time points has not been examined; the projection
  therefore rests on the runs of 2 h only.
* "One after another" rests on one run, "eight at once" on one batch. Among the eight the
  simulation time differs by a factor of 3.3.
* Not included: start of the interpreter, provenance checks, parsing and analysis.

## 10. The model grid of 25 s

Computed in the stage `pack` from the kept exports, without a Dyssol run (`model_grid_error`).
Largest absolute difference, root mean square in brackets.

| Run | Product moisture [kg/kg] | Product temperature [K] | Exhaust temperature, whole run [K] | Exhaust temperature, away from start-up and steps [K] |
|---|---|---|---|---|
| 0 | 0.000167 (2e-05) | 1.37 (0.11) | 25.7 (0.11) | 1.42 (0.1) |
| 1 | 0.000178 (1.5e-05) | 0.938 (0.087) | 10.6 (0.089) | 0.966 (0.079) |
| 2 | 0.000185 (2e-05) | 0.45 (0.07) | 16.6 (0.075) | 0.463 (0.064) |
| 2, ramp of 5 s | 0.000152 (1.9e-05) | 0.543 (0.072) | 6.08 (0.072) | 0.497 (0.055) |

The product moisture ranges over 0.0425 kg/kg, the product temperature over 27.4 to 34.3 K. The
exhaust humidity has a largest difference of 0.0268 to 0.0269 kg/kg in every run, located in the
first second (the first sample of the grid is the initial state).

## 11. Open points on the material properties

1. **Molar mass of H2O and H2O_gas.** Neither compound has the entry. Dyssol then uses a default
   (kept in the repository as `DEFAULT_MOLAR_MASS = 0.0180154`, `dyssol_steady/materials.py`).
2. **Viscosity of the vapour.** 9.6e-08 Pa s, constant, is conspicuously small for water vapour.
   The value was not changed; whether the unit uses it has not been checked.
3. **Factor 0.8 of the saturation pressure.** The help of the unit writes the saturation pressure
   with a factor 0.8 in front of the Antoine expression. It cannot be checked against the code.
4. **`X_eq`.** A constant without a source (section 6.3).

## 12. Recommendations for data runs

1. Ramps instead of steps (examined here: 5 s). With steps of 1 ms the excursions of the exhaust
   temperature are written into the data set as single samples.
2. Discard the start-up of every run; the initial state of the bed is not in balance with the
   gas.
3. Delete the result files after the export and keep script, log and export: 425 to 671 MB
   against 24 MB per run of 2 h.
4. No `SAVE_TIME_STEP_HINT`: it saves neither time nor space here, the export no longer shows
   the inputs as applied, and the balance no longer closes as well. Export every time point and
   put the data on the grid afterwards.
5. Write every property of a feed on the time points of that feed.
6. Up to eight processes at once on this machine: eight times the largest peak working set is
   3.2 GB of 31.2 GB (the size of the memory is not in the artifact).

## 13. Disclosure

* Stage b ran three times: `probe_v1` (stopped at initialisation, section 6.1), `probe_v2`
  (after the correction, with the first analysis), `probe_v3` (analysis extended by the
  excursions at steps and by the error away from the steps; reported here). The records of
  `probe_v2` are local only.
* Beyond the task: the two variants and the timing stage with one plus eight runs of 2 h.
* Port, parameter and holdup names were found by trial runs in a scratch folder of the session
  before the worktree existed; no number of this document comes from them.
* Per run the folder `C:/twinlink_runs/dyssol-dynamic-probe/<name>/` keeps script, Dyssol log,
  export and the 1 s grid; sizes and digests are in the artifact (`kept_files`).

## 14. What the probe does not show

* Nothing about fluidized bed spray granulation: no growth, no spraying, and the model of TUHH-A
  is another model.
* Nothing about learnability.
* The values of moisture and temperature belong to an invented design with the properties of an
  example database and a placeholder for the equilibrium moisture.
* No flowsheet with a recycle (screen, mill) was run; the iteration over tear streams can cost
  much more.
* The unit "Fluidized bed spray granulator" was not run.

## 15. Decisions of the project lead (2026-12-01)

1. Liquid with the solids feed is acceptable for the learning-curve study (it tests the method
   on Dyssol data, not the process). In addition, later, a short probe of its own for the unit
   "Fluidized bed spray granulator".
2. Ramps of 5 s; model grid of 25 s as in Befund 94, the 1 s grid stored in addition.
   `SAVE_TIME_STEP_HINT` is not used.
3. `DataSpec.new_study` in spirit: an own data source for Dyssol behind the same interface (the
   excitation plan as planned set points); what does not carry over is documented as a reasoned
   exception. This is part of the learning-curve study, not of this branch.
4. This document and the lab-book entry "Befund NN (number open)", descriptive, without a
   reading; with the open points on the material properties (section 11) and the recommendations
   for data runs (section 12).
5. After a green suite on the final state the branch is released for the merge by the managing
   session. The run folders stay under `C:/twinlink_runs/`; the result files of the probe may be
   deleted once the exports are secured.

No further Dyssol runs until the main run of `observer-loop` has ended.
