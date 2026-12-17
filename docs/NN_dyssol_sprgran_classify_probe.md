# NN -- Classifying discharge of the stock spray granulator: does a steady size distribution set in?

Status: **design, committed before the first Dyssol run of this probe (2026-12-17).
Descriptive probe: no training, no pre-registered reading.** Sections 1 to 9 are the design;
the outcome is appended in its own sections. Branch `dyssol-sprgran-classify-probe` from
`origin/master` 11716a8, worktree `C:/twinlink_work/sprgran-classify`. Document number and
finding number "NN" are assigned by the managing session at the merge. Code:
`src/twinlink_ml/dyssol_dynamic/spray_classify.py` (runs and rules), driver
`scripts/run_dyssol_sprgran_classify_probe.py` (stages), tests
`tests/test_dyssol_sprgran_classify.py`, config `conf/dyssol_dynamic/dyssol_sprgran_classify_probe.yaml`.

Everything here is a placeholder study on the stock unit "Fluidized bed spray granulator" of
Dyssol 1.6.0 with the design of Befund 137/140. **No statement holds for a real granulator.**

## 1. Task (2026-12-17)

Question: with a classifying product discharge, does a steady size distribution set in, how fast,
and is d50 then more than an integrator of the spray rate? Background: in Befund 137 the
classifying modes discharged almost nothing, because the start bed (400 um) lay far below the cut
(docs/56, section 10).

Cut of the task:

* Design as Befund 137/140 (2.0 kg bed, sand, bottom spray, tolerances 1e-5/1e-8, size grid of
  Befund 140), but a classifying discharge instead of "Const holdup". Which of the two
  classifying modes and which parameters the unit has for it, from source or help; cut size
  750 um (target grain of docs/56), if it can be chosen.
* Two start beds of the same mass: 400 um (state A) and one near the cut (mean about 700 um).
* No really constant inputs (they stuck in Befund 137): three spray levels (0.9 / 1.35 / 1.8
  kg/h) with a small excitation around the level (+-5 %, moving form like the test form "fast");
  gas constant.
* Runs: dry run over all; probe 2 runs x 2 h (cost); main run 6 runs (2 start beds x 3 levels)
  with 16 h of process time (about 3.5 residence times). Cut rule committed before the main run:
  if the projection does not fit into the budget, cut the process time and report.
* Budget 6 h of Dyssol wall time, at most 4 `DyssolC` processes, long-run rules, licence-dialog
  rule (if a start hangs: start nothing new, report), no `.py` under `C:/twinlink_runs`.
* Measures: bed mass, product flow and product size distribution over time; d10/d50/d90 of bed
  and product; time to the steady state (criterion fixed beforehand) or oscillation; share of the
  variance of the rate of change of d50 that the spray rate alone explains (as docs/56); mass
  balance; compute time per process second.
* Design committed before the first run; then run through alone, settings with their reasons in
  this document. Result: this document and a lab-book entry "Befund NN", descriptive; a report in
  German in `local/reports/`. Branch pushed to origin, not merged.

## 2. The two classifying modes of the unit

The library of the unit is copy-protected and ships without source (docs/56, section 3.1). The
source here is the help page of the unit
(`C:/Program Files/Dyssol/Help/003_models/unit_fluidizedbedspraygranulator.html`, section
"Separation functions" and the list of assumptions), read on 2026-12-17, and the parameter names
found in Befund 137 (docs/56, section 3.3).

| | "Target bed height" (`Granules output` 0) | "Zig-zag" (`Granules output` 2) |
|---|---|---|
| Mass flow of solids to the separator | `2 h_bed / (h_bed,set + h_bed)` times the "expected" flow, i.e. the solids fed (nuclei and suspension, less the overspray) divided by the total separation efficiency of the zone; limited from above by 20 times the solids fed "for stability reasons" | from the settling velocities against the gas velocity in the channel: `sum_i (v_s,i - v_zz) / h_bed (A_zz,op / A_gran,side)^2 m_sol` |
| Grade efficiency of a size class | `1 / (1 + (rho_sol / (mu rho_gas,cls))^((1 - (d_i / d_cut)^0.5) z))`, the base limited from below by 1.1; `mu` = solids to the separator over the classification gas flow | the same form with `d_cut,zz` in the place of `d_cut` |
| Cut size | **`d_cut ` (a parameter, the name ends with a blank)** | **computed**: `d_cut,zz = 3/4 rho_gas,cls / rho_sol Re_sep / (g v_zz^2)` from the classification gas flow and the channel |
| Parameters | `h_bed_set`, `d_cut `, `z` (number of stages; default 5) | `b_zz`, `d_zz` (width and depth of the channel), `z`, the classification gas inlet |
| Bed height | `h_bed = V_solph / ((1 - eps) A_cross)`, porosity from a correlation in Reynolds and Archimedes numbers (both modes) | |

**Setting 1: the mode "Target bed height".** Only in this mode the cut size is a parameter, so
the target grain of 750 um can be set as it is. In the zig-zag mode it follows from the flow of
the classification gas (Befund 137 needed a flow of 1.34e-4 kg/s, chosen by the cube law of the
velocity, to bring it to the order of 750 um), and its mass flow law holds no bed mass or height.
In Befund 137 the zig-zag runs also had no product flow at first (product temperature 0 K) and
its constant runs did not finish within a quarter of an hour.

What the equations let one expect, **derived from the help, not measured**: as long as the share
of the bed above the cut is small, the "expected" flow (feed over efficiency) exceeds the limit of
20 times the feed, the separator takes 20 times the feed, and the product is that times the
efficiency, below the feed: the bed fills (Befund 137, bed height mode: 2.0 -> 2.72 kg in 2 h).
Once the efficiency exceeds about a twentieth, the product follows the feed with the factor
`2 h_bed / (h_bed,set + h_bed)`, a proportional law that pulls the bed height to `h_bed,set`. The
classification gas enters the sharpness of the separation through the mass load `mu`.

## 3. Setup

The simulation S of Befund 140 (`TransferRun(..., plant="S").setup()`: the setup of Befund 137,
`SprayGranulatorSetup()`, on the size grid of Befund 140) with the discharge changed:

| Quantity | Value | Source |
|---|---|---|
| Chamber, bed, spray, materials, tolerances | as Befund 137/140: cylinder 0.15 m x 0.6 m, 2.0 kg of sand, bottom spray, suspension with 30 % solids at 293.15 K, nuclei 150 um at 0.008 of the solids leaving (following the suspension), supplemented materials database, tolerances 1e-5 and 1e-8 | docs/56, section 4.2; docs/59, section 3.1 |
| Constants of the unit | `K_os` 0, `a_elu` 1e-05, `alpha_conv_loss_gasph` 0, `T_env` 293 K (written out as in S) | docs/59, section 3.2 |
| Size grid | 60 classes of 25 um from 100 um to 1.6 mm | docs/59, section 4 |
| Discharge | **Target bed height**, `d_cut ` 750 um, `z` 5, `h_bed_set` 0.25 m | setting 1; 750 um docs/02 (target grain); `z` unit default; `h_bed_set` Befund 137 (the bed height the unit reported for the start bed at the nominal gas flow) |
| Classification gas | 0.003 kg/s at 293.15 K | Befund 137 base (setting 2) |
| Gas | constant at the nominal point, 363.15 K and 0.031 kg/s | docs/56, `SPRAY_NOMINAL` (setting 5) |

**Start beds** (same solids mass 2.0 kg, 313.15 K, 5 % liquid, 0.5 % gas, normal distribution
over the diameter with a standard deviation of 50 um):

* **A**: mean 400 um (state A of Befund 137).
* **N** ("near the cut"): mean 700 um (setting 3: 50 um below the cut, the shape and everything
  else as A, so that the two differ in the size only).

**Setting 2: classification gas 0.003 kg/s**, the value of the base of Befund 137 in this mode. It
enters the grade efficiency through the mass load; it is not varied.

## 4. Inputs

* Three spray levels: 0.9, 1.35, 1.8 kg/h of suspension (solids fed with the nuclei: 0.0756,
  0.1134, 0.1512 g/s).
* Around each level the spray rate moves within +-5 % (levels uniform in `[0.95 L, 1.05 L]`) in
  the form "fast" of Befund 140: holds of 100 to 300 s, ramps of 80 s
  (`spray_transfer.TRANSFER_FORMS["fast"]`).
* Gas temperature and gas flow constant (setting 5). The gas channels are written as channels with
  equal bounds.
* **Setting 4: one seed, 7101, for all runs.** The plans of the six main runs differ only in the
  level: the relative pattern of the spray rate is the same, and the two start beds at a level see
  the identical input. (The 2 h plans of the probe and the 600 s plans of the dry run draw their
  levels after fewer holds and are not the beginning of the 16 h plan.)
* **Setting 6: the upper end at 1.8 kg/h is 1.89 kg/h**, above the upper end of the band of
  Befund 137 (1.8 kg/h). That end was set for the worst corner of the gas (343.15 K, 0.026 kg/s);
  here the gas is at the nominal 363.15 K and 0.031 kg/s, i.e. a larger drying capacity
  (rough estimate, as in `SPRAY_BOUNDS`: well above the 3.7e-4 kg/s of water at 1.89 kg/h).

Residence time of the solids from the design (2.0 kg over the solids fed): 7.35 h at 0.9 kg/h,
4.90 h at 1.35 kg/h, 3.67 h at 1.8 kg/h; 16 h are 2.2, 3.3 and 4.4 of them. (The bed mass is not
held in this mode, so the residence time of a run can differ.)

## 5. Runs

| Set | Runs | Process time | At once | Wall-time limit per run |
|---|---|---|---|---|
| dry | all six of the main run (`dry_<bed>_<level>`) | 600 s | 4 | 1320 s (2 s per process second + 2 min) |
| probe | `probe_A_090` and `probe_N_180` | 7200 s | 2 | 1800 s |
| main | `cls_A_090`, `cls_A_135`, `cls_A_180`, `cls_N_090`, `cls_N_135`, `cls_N_180` | 57600 s, or what the cut rule leaves | 4 (memory rule) | from the cut rule |
| repeat | a main run that stuck or hit its limit, once, with seed 7102 | as main | up to 4 | as main |

**Setting 7: the probe runs are A at 0.9 kg/h and N at 1.8 kg/h**: both start beds and the two
ends of the band. A at the low level is the case Befund 137 found slow (the runs at 1.2 kg/h with
constant inputs were stopped while advancing), N at the high level the one with the most
discharge from the start.

**Setting 8: dry run of 600 s per run**: long enough to pass the first holds and ramps of the
excitation (100 to 300 s) and for the bed N to reach the separator; short enough to cost
minutes.

**Rules for every run** (those of Befund 137/140, the code imported): one `DyssolC --version`
before a set; a start that has not begun its job within 2 min is stopped and the set starts
nothing more (licence dialog; reported, nothing new started); a run whose last process time is
printed more than 60 times is stopped while it runs (setting 52 of Befund 140); a run whose last
process time was printed more than 20 times counts as stuck (rule of Befund 137); the result file
is deleted after the export; script, log, gzipped export and the 1 s and 25 s grids are kept in
`C:/twinlink_runs/dyssol-sprgran-classify-probe/<set folder>/<run>/`; no Python file lies in a
run folder.

**Setting 15: repetition.** A main run that stuck or was stopped at its wall-time limit is
repeated once with the seed 7102 (same level, same start bed), if the budget left covers its
wall-time limit. Both attempts are reported; nothing else is replaced.

## 6. Projection and cut rule (fixed before the main run)

`spray_classify.main_duration`, from the records of dry run and probe:

* `c` = the largest wall time per process second of the two probe runs (they run two at once).
* The main run is projected as `W(T) = 2 x 1.6 x c x T`: two rounds (six runs, four processes),
  and the factor 1.6 of Befund 137 for four processes against one (122.8 s against 76.5 s,
  docs/56, section 12), applied in full although the probe ran two at once (setting 13).
* Budget left: `R = 6 h - (wall time of the sets dry and probe) - 30 min` (the 30 min are kept
  for a repetition).
* If `W(57600 s) <= R`: 16 h. Else the largest whole number of hours `T` with `W(T) <= R`; if
  that is less than the 2 h of the probe, the main run does not start and the probe reports.
* Wall-time limit of a main run (setting 14): `3 x 1.6 x c x T`, at least 30 min, at most `R / 2`
  (the cost per process second can change once a bed reaches the cut, which the probe of 2 h may
  not show).
* Processes: four, unless four times the largest peak working set of dry run and probe exceeds
  80 % of the memory of the machine (then fewer).

The stage `cut` writes the decision to `cut.json` in the probe folder; the entries go into the
YAML by an own commit before the main run. The main run is started detached (WMI process
creation, output to a log file under `C:/twinlink_work/`).

## 7. Measures

All on the grid of 25 s of a run unless named otherwise.

1. **Over time**: d10, d50, d90 of bed and product; solids mass and height of the bed; product
   and dust flow of solids; their window means per hour (section 7.2), the product and dust flow
   also over the solids fed; the mass fractions of all size classes of bed and product at every
   full hour (from the export).
2. **Stationarity (setting 9)**: window means over whole hours `[k h, (k + 1) h)`. A quantity is
   stationary from the first window `k` from which every change of the window mean against the one
   before lies within **0.5 % of the one before**, to the end of the run, and at least three
   windows (two changes) lie in that part (so `k` is at the latest 3 h before the end). Quantities
   of the criterion: d10, d50 and d90 of the bed, the solids mass of the bed, d50 of the product.
   **The run is stationary from the latest of their `k`**; the time is given in hours and in
   residence times from the design (section 4). A run in which one quantity never meets the
   criterion is "not stationary within the run"; its last hourly change is reported. Reason for
   the tolerance: an hour holds about 18 holds of the excitation, so its mean carries a spray rate
   within about 0.7 % of the level (5 % / sqrt(3) / sqrt(18)), which moves the mean of d50 by far
   less than 0.5 %; 0.5 % of 750 um are 3.75 um per hour, a tenth of the growth of Befund 137
   (31 um/h at 1.5 kg/h).
3. **Oscillation (setting 10)**: a quantity oscillates if its hourly changes beyond the tolerance
   change their sign at least twice. Faster oscillations are averaged out by the windows; the
   hourly table and the grids show them.
4. **d50 and the spray rate (setting 11)**: the method of Befund 137 (docs/56, section 10): rate
   of change of a quantity over windows of 300 s (12 steps of the grid), least squares on the
   window mean of the spray rate with an intercept, after the first 1800 s; reported: R2 with the
   spray rate alone, slope, mean rate. For bed d50 (the measure of the task), bed d10, bed d90
   and product d50; over the whole run after 1800 s, and, if the run is stationary, separately
   before and after its time of stationarity. Read together with the mean rate: an integrator has
   a mean rate that follows the level and a high R2; a stationary quantity has a mean rate near
   zero.
5. **Memory of the start bed (setting 12)**: per level, the relative gap between the window means
   of the runs from A and from N for each quantity of the criterion, and the first hour from which
   it stays within 0.5 %.
6. **Mass balance**: solids, water, dry gas and heat on Dyssol's time points (as Befund 137/140).
7. **Cost**: wall time, simulation time and job time per run and per process second, peak working
   set, number of saved time points, size of the export; the wall time of each set.

## 8. Budget and order of work

Order: this design and the code by an own commit; dry run; probe; the stage `cut` and the YAML by
an own commit (the cut rule of section 6 is part of this commit); main run detached; repetitions
if any; the stage `pack` into `artifacts/runs/dyssol_sprgran_classify_probe_v1.json`; result
sections, lab-book entry, report. Budget: 6 h of Dyssol wall time counted as the sum of the wall
times of the sets (each from the start of its first `DyssolC` process to the end of its last).
A main run that exceeds the budget while it demonstrably progresses continues; the overrun is
documented for a decision of the project lead.

## 9. Settings made alone (with this design)

| No. | Setting | Reason | Section |
|---|---|---|---|
| 1 | Mode "Target bed height" | the only classifying mode with the cut size as a parameter | 2 |
| 2 | Classification gas 0.003 kg/s | base of Befund 137 in this mode; enters the sharpness | 3 |
| 3 | Start bed N: mean 700 um, sd 50 um, otherwise as A | "about 700 um"; differs from A in the size only | 3 |
| 4 | One seed (7101) for all runs | runs differ in level and start bed only | 4 |
| 5 | Gas at the nominal 363.15 K, 0.031 kg/s | operating point of Befund 137 | 3, 4 |
| 6 | +5 % at 1.8 kg/h gives 1.89 kg/h, above the band of Befund 137 | the band's end was set for the worst gas corner, not the nominal gas | 4 |
| 7 | Probe runs A at 0.9 and N at 1.8 kg/h | both beds, both ends; the slow case of Befund 137 and the most discharge | 5 |
| 8 | Dry run 600 s, limit 1320 s | covers the first holds and the first discharge at minutes of cost | 5 |
| 9 | Stationarity: hourly means, 0.5 % per hour, at least 3 windows; d10/d50/d90 and mass of the bed, d50 of the product | section 7, point 2 | 7 |
| 10 | Oscillation: two sign changes of the hourly changes beyond the tolerance | | 7 |
| 11 | Regression as Befund 137, also split at the time of stationarity | | 7 |
| 12 | Memory of the start bed: gap of the hourly means within 0.5 % | | 7 |
| 13 | Projection with the factor 1.6 of Befund 137, two rounds, 30 min kept back | | 6 |
| 14 | Wall-time limit 3 times the projection, 30 min to `R / 2` | | 6 |
| 15 | One repetition with seed 7102 for a run that stuck or hit its limit | | 5 |

## 10. Dry run and the diagnosis it calls for (2026-12-17, before the probe)

Dry run `dry_v1` at 6c6d06a (records in `C:/twinlink_runs/dyssol-sprgran-classify-probe/dry_v1/`),
six runs of 600 s, four processes, 398.9 s for the set:

| Run | Outcome | Wall [s] | Last process time printed [s] (times) | Peak [MiB] |
|---|---|---|---|---|
| `dry_A_090`, `dry_A_135`, `dry_A_180` | finished, no message; bed d50 400.0 -> 403.3 / 404.9 / 406.5 um, bed solids 2.000 -> 2.033 / 2.056 / 2.078 kg | 28.2 to 28.8 | -- | 274 to 275 |
| `dry_N_090` | **stood still**, stopped by the live rule | 335.4 | 382.94 (61) | 263 |
| `dry_N_135` | **stood still** | 370.4 | 370.56 (61) | 277 |
| `dry_N_180` | **stood still** | 350.4 | 291.62 (61) | 268 |

All three runs from the bed near the cut stopped advancing between 292 and 383 s of process time;
none wrote an export (Dyssol writes it at the end of a job). This repeats what Befund 137 saw for
state C (as A with a mean of 450 um, constant inputs): stuck within 601 s in all three discharge
modes, const holdup included (docs/56, section 7). Every finished run of Befund 137 and Befund 140
started from the size distribution of state A.

The probe of section 5 contains `probe_N_180`, which would stick. **Setting 16: before the probe,
four diagnostic runs at 1.35 kg/h** (`spray_classify.diagnostic_runs`, set `diag`, four at once,
600 s, limit 1320 s), each changing one thing against `dry_N_135`:

| Run | Change | Question |
|---|---|---|
| `diag_N_ch_135` | discharge const holdup | does N stick without the classifying discharge? |
| `diag_C_bh_135` | start bed C of Befund 137 (450 um) | does a bed other than A stick in this mode with this excitation? |
| `diag_NB_bh_135` | N at 333.15 K with 1 % liquid (temperature and liquid of state B) | does the drying of the start bed matter? |
| `diag_N_bh_135_250s` | process time 250 s | an export of N shortly before the time it stuck (370.6 s) |

What follows from them for the start bed N is decided after they ran and entered as a setting
here, before the probe; the start bed A, the levels, the excitation, the discharge and the
tolerances of the task stay unchanged unless the diagnosis leaves no other way, in which case the
change is a setting with its reason and goes into the report.

### 10.1 Outcome of the diagnosis (set `diag_v1` at 874df17, 515.8 s for the set)

| Run | Outcome | Last process time printed [s] (times) |
|---|---|---|
| `diag_N_ch_135` (N, const holdup) | **stood still**, stopped by the live rule after 515.8 s of wall time | 310.92 (61) |
| `diag_C_bh_135` (state C, 450 um) | **stood still** | 337.50 (61) |
| `diag_NB_bh_135` (N, 333.15 K, 1 % liquid) | **stood still** | 377.77 (61) |
| `diag_N_bh_135_250s` (N, 250 s) | finished in 22.8 s, no message | -- |

So the stall is not the classifying discharge (N sticks with const holdup), not the start
moisture (NB starts at 1 % liquid and sticks), and not the nearness to the cut (C at 450 um
sticks). In the 250 s export of N nothing approaches a bound: bed height 0.287 m at the start,
0.160 m after 30 s (below `h_bed_set`, the coarse bed expands less), product 0.069 g/s against
0.113 g/s fed, bed moisture 0.0529 -> 0.0115 kg/kg, exhaust temperature 307 -> 332 K, the bed
d50 700.0 -> 703.1 um. The stalls (292 to 383 s in seven runs) come at the end of the thermal
start-up and the drying of the bed to just above `X_eq`. Every start bed tried other than the
distribution of state A stalls there, with the tolerances of the task; the unit ships without
source, so the cause cannot be looked up (question to the supplier of the unit, docs/56, section 16).

### 10.2 Variants of the bed N and the rule that picks one (setting 17, before they run)

One batch of four runs, N at 1.35 kg/h for 600 s, one change each (`spray_classify.VARIANTS`, set
`variants`):

| Run | Change |
|---|---|
| `var_N_sd100_135` | standard deviation of the start bed 100 um instead of 50 um |
| `var_N_minliq1e5_135` | `Min liquid mass` 1e-5 kg instead of the unit default 1e-4 kg |
| `var_N_abs1e9_135` | absolute tolerance 1e-9 instead of 1e-8 |
| `var_N_rel1e4_135` | relative tolerance 1e-4 instead of 1e-5 |

Rule, fixed before the batch: the first variant in this order that finishes is taken. The width
changes the bed N only and keeps its mean at 700 um; it is taken for N alone. Any of the other
three changes the unit or its solver; it would be taken for all six runs, so that A and N stay
comparable, and the dry run of A is repeated with it before the probe; it is a deviation from the
task (tolerances 1e-5/1e-8) and is named as such in the summary and the report. If none finishes,
the main run is made with the bed A alone at the three levels (three runs, one round, the cut
rule with one round), the start bed N is reported as not computable with this unit, and the
question of the memory of the start bed stays open.

### 10.3 Outcome of the variants and what follows (settings 18 and 19, before the probe)

Set `variants_v1` at 1335a43, 385.6 s for the set. **All four variants stood still**, each
stopped by the live rule after its last process time had been printed 61 times:

| Run | Last process time printed [s] | Wall [s] |
|---|---|---|
| `var_N_sd100_135` (sd 100 um) | 282.08 | 385.6 |
| `var_N_minliq1e5_135` (`Min liquid mass` 1e-5 kg) | 281.91 | 335.5 |
| `var_N_abs1e9_135` (absolute tolerance 1e-9) | 141.52 | 345.5 |
| `var_N_rel1e4_135` (relative tolerance 1e-4) | 477.73 | 345.5 |

By the rule of section 10.2: **the main run is made with the start bed A alone at the three
levels; the start bed N is not computable with this unit** in any of the eight runs tried
(three levels, const holdup, a dry start, four single changes), nor was state C (Befund 137 and
`diag_C_bh_135`). The question of the memory of the start bed (task: two start beds) stays open.

**Setting 18: probe runs A at 0.9 and A at 1.8 kg/h** (`PROBE_RUNS`) instead of A at 0.9 and N at
1.8: the bed of the main run at both ends of the band.

**Setting 19: the cut rule with the number of rounds from the number of runs.** Three main runs
with at most four processes are one round (`main_duration(..., runs=3)`: three processes, one
round; the factor 1.6 of four processes is kept as it is, conservative). The wall time of the
sets `diag_v1` and `variants_v1` (515.8 s and 385.6 s) counts as used, with that of the dry run
(398.9 s) and the probe.

Dyssol wall time used before the probe: 398.9 + 515.8 + 385.6 = 1300.3 s (21.7 min) of the 6 h.

## 11. Probe and the cut (2026-12-17, before the main run)

Set `probe_v1` at a139554, two runs of 7200 s at once, 774.4 s for the set:

| Run | Wall [s] | Simulation [s] | Wall per process second [s] | Saved time points | Peak [MiB] | Bed d50 [um] | Bed solids [kg] | Product solids at the end [g/s] | Solids balance (residual / inflow) |
|---|---|---|---|---|---|---|---|---|---|
| `probe_A_090` | 772.1 | 737.9 | 0.107 | 4549 | 535 | 400.0 -> 437.2 | 2.000 -> 2.386 | 0.001 | 3.6e-05 |
| `probe_A_180` | 514.4 | 479.5 | 0.071 | 3043 | 445 | 400.0 -> 468.6 | 2.000 -> 2.893 | 0.009 | 5.8e-06 |

No message, no stall. As in Befund 137, the bed of 400 um fills over two hours and discharges
almost nothing. The excited runs of this probe cost 5 to 8 times what the test form "fast" cost
in Befund 140 per process second (411 s for 8 h; there the gas moved as well), and the lower
spray rate costs more than the higher one.

**Cut** (`probe_v1/cut.json`, stage `cut` with the sets `diag_v1` and `variants_v1` counted):
used 2074.7 s (dry 398.9, diagnosis 515.8, variants 385.6, probe 774.4), budget left after the
reserve 17725.3 s; three runs with three processes are one round; projection of the main run
1.6 x 0.107 s x 57600 s = 9882 s (2.7 h). **The 16 h fit; the process time is not cut.** Wall-time
limit per run: three times the projection (29650 s) capped at the budget left, 17725 s (4.9 h).
Processes: three (3 x 535 MiB against 80 % of 31.2 GiB). Entered in the YAML with this commit.

The main run is started detached by `C:/twinlink_work/sprgran_classify_chain.sh main main_v1`
(WMI process creation; log `C:/twinlink_work/sprgran_classify_main_v1.log`).

### 11.1 Setting 20: a pooled regression per hour (2026-12-17, while the main run computes, before any of its data)

Trying the stage `pack` on the two probe runs showed that the measure of section 7, point 4, has
little resolution with this excitation: over 1800 to 7200 s the spray rate alone explains 36 %
(`probe_A_090`) and 0.6 % (`probe_A_180`) of the variance of the rate of change of the bed d50,
while the mean rates of the two runs, 18.3 and 33.1 um/h, are nearly in proportion to the levels
(0.9 and 1.8 kg/h). Within a run the spray rate moves by +-5 % only; in Befund 137 it moved over a
factor of two (0.9 to 1.8 kg/h), so the R2 of the two probes are not comparable with the 90 to
97 % of Befund 137.

**Setting 20**: in addition, without replacing the measure of section 7, the same regression
pooled over the three runs of the main run, per hour of process time (the first hour from 1800 s
on; 12 windows of 300 s per run and hour, 36 per hour), for bed d50, d10, d90 and product d50
(`spray_classify.pooled_rate_regression`, `pooled_rate_regression_by_hour` of the artifact).
Pooled, the spray rate spans 0.855 to 1.89 kg/h, the span of Befund 137. Read with the mean
rate: while d50 integrates the spray rate the pooled R2 is high and the intercept small; once it is
stationary the mean rate goes to zero whatever the level. On the probe the pooled R2 was 0.994
(first hour, 12 windows) and 0.982 (second hour, 24 windows; two runs only). The R2 within a run
stays in the artifact and is reported, with this caveat.

## 12. Main run: a stall and the repetition (settings 21 and 22)

The main run `main_v1` started detached at 12:20:03 on c21f71a (three processes). At 12:31
`cls_A_135` stood still at **6327.76 s** of process time (1.76 h; the time printed 61 times) and
was stopped by the live rule after 671.1 s of wall time; it left no export. `cls_A_090` and
`cls_A_180` kept computing.

**Setting 21: the repetition of setting 15 runs at once, beside the main run, as a fourth
process.** Counted as the sum of the sets (section 8), the wall-time limit of 17725 s would not
fit after the main run. But the task's budget is wall time and the sets may overlap: counted from
the first start of `DyssolC` of this probe (11:38:48, the dry run), the 6 h end at 17:38:48; the
repetition, started at about 12:40 with the limit of the main run (17725 s), ends by 17:36 at the
latest. From here on **the budget is counted as elapsed time from 11:38:48**, which counts no
overlap twice; nothing is started that could end after 17:38:48. A fourth process is within the
limit of four; it can raise the wall time per process second of the other two runs a little.

**Setting 22: the stage `runs --set repeat` takes only the runs of the main run that have
ended and failed** (the main run may still compute the others), skips a repetition that exists,
and runs on one process unless `--workers` says otherwise. A repetition that finishes stands in
for its main run in the pooled regression of setting 20 and is packed with the same measures
(`repeat` of the artifact). Started by
`C:/twinlink_work/sprgran_classify_chain.sh repeat repeat_v1 --main-name main_v1`.

**A second stall.** At 12:56 `cls_A_090` stood still at **10522.17 s** of process time (2.92 h)
and was stopped by the live rule after 2188.6 s of wall time (no export). Its repetition with seed
7102 follows setting 15.

**Setting 23: the wall-time limit of a repetition is capped so that it ends before the budget
does** (`--wall-limit`, 16500 s for the repetition of `cls_A_090`, started at about 13:00, so
it ends by 17:35 at the latest against 17:38:48). The stage also skips a run whose repetition
exists in any folder `repeat_*` (the repetition of `cls_A_135` computes in `repeat_v1`); this
one goes to `repeat_v2` (`sprgran_classify_chain.sh repeat repeat_v2 --main-name main_v1
--wall-limit 16500`). The pack takes several folders of repetitions.

**The repetition of `cls_A_090` stalled as well.** `cls_A_090_seed7102` (set `repeat_v2`, started
12:57:46 on f2fd14f) stood still at **8306.14 s** of process time (2.31 h; the time printed 61
times) and was stopped by the live rule after 1271.9 s of wall time (no export). Setting 15 allows
one repetition; the level 0.9 kg/h has no run beyond 2 h of process time but the probe.

**A third stall.** At 13:37 `cls_A_180` stood still at **39949.73 s** of process time (11.10 h;
903 logged times, the last printed 61 times) and was stopped by the live rule after 4657.5 s of
wall time (0.117 s of wall time per process second up to the stall, three to four processes; peak
1.70 GB; no export). The main run ended at 13:37:45 with none of its three runs finished. Its
repetition with seed 7102 follows setting 15 in `repeat_v3`, started at about 13:42 with the
wall-time limit capped by setting 23 to 13500 s (ends by 17:27 at the latest against 17:38:48).
