# NN -- Stock unit "Fluidized bed spray granulator" of Dyssol as a data source: probe

Status: **descriptive; no pre-registered reading, no training, no study. The programme of runs
is not complete** (29 of 51 runs were started, 20 are analysed; section 7). A probe of the stock
unit "Fluidized bed spray granulator" of Dyssol 1.6.0 in a small flowsheet at laboratory scale:
does it run stably, what does it cost, and which quantities does it deliver for a later training
(the particle size in particular). Branch `dyssol-sprgran-probe` (from `origin/master` 778bbdc,
which holds the probe of Befund 135), worktree `C:/twinlink_work/sprgran`; document number and
finding number open ("Befund NN (number open)" in the lab book); not merged, not pushed;
released for the merge by the project lead on 2026-12-02 (section 17). Code
`src/twinlink_ml/dyssol_dynamic/` (new module `spray_granulator`, extensions of `export`,
`installation` and `runner`), driver `scripts/run_dyssol_sprgran_probe.py`, tests
`tests/test_dyssol_sprgran.py`. Every number below is in
`artifacts/runs/dyssol_sprgran_probe_v1.json` (written at bb16fa2; its records, the inventory and
the database record at 78fbf79; `git/dirty` False throughout) unless the sentence says otherwise.
Task, instructions and decisions of the project lead: 2026-12-02 (sections 2, 15 and 17).

Sizes: MB = 2^20 bytes, GB = 2^30 bytes. "Simulation" and "job" are the times Dyssol prints for
itself; "wall" is the time of the `DyssolC` process as the driver measured it. Three kinds of
source are kept apart: the **main run** (`runs` of the artifact, runs of 2 h), the **dry run**
(`dry_run` of the artifact: every run of the programme cut to 150 s of process time, written at
78fbf79), and what was **seen in the session** (trial runs in a scratch folder, in no artifact).

## Summary

As decided by the project lead on 2026-12-02 (section 17); the numbers are those of the sections
named.

1. **The chain works for the unit.** Excitation plan, script, run, export with the size
   distributions, fixed grid and balances carry over from Befund 135. All nine excited runs of
   2 h (three plans, three discharge modes) finished without an error or a warning line; the
   balances close to 1.8e-06 (solids), 4.9e-06 (water), 2.1e-08 (dry gas) and 2.6e-05 (heat) of
   the inflow on Dyssol's time points; an excited run of 2 h costs 76.5 s alone and 122.8 s for
   four at once (sections 9 and 12).
2. **The solver of the unit is stable only in a narrow window of its tolerances, and runs with
   constant inputs partly stick.** With the unit's default it crawls, with a relative tolerance
   of 1e-4 an excited run did not get past 1593.8 s, and with the 1e-5 of the probe four runs
   with constant inputs stuck and four more did not finish within a quarter of an hour (sections
   6 and 7). **Question to the supplier of the unit.**
3. **Over 2 h the particle size is an integrator of the spray rate.** The median diameter of the
   bed grows by 52 to 63 um; the spray rate alone explains 90 to 97 % of the variance of its rate
   of change; gas flow and gas temperature do not move it; at the same solids fed it is the same
   to 0.6 um for 1.5 and 1.8 kg/h (sections 10 and 11).
4. **The moisture is unsuitable as a learning target as long as `X_eq` is a constant.** The bed
   dries to 0.0109 to 0.0118 kg/kg, just above the constant 0.01 kg/kg (section 8). **Question to
   TUHH-A: is there a sorption isotherm in the granulation model?**
5. **Long runs and the dependence of the steady state on the throughput are open**, to be checked
   on the model of TUHH-A. The runs to the steady state and the variants did not run (sections 7
   and 11; proposed as open items for docs/12 in section 18).

## 1. Occasion

Decision 1 of the project lead on Befund 135 (docs/54, section 15): the learning-curve study on
dynamic Dyssol data uses the stock dryer, and the unit "Fluidized bed spray granulator" gets a
short probe of its own later. This is that probe. The dryer has no spray inlet and no growth; the
spray granulator has both, and it tracks a size distribution, which the grey-box model of AP1
cannot address (docs/02: two moments only).

## 2. Task (project lead, 2026-12-02)

Own worktree from the current `origin/master`, no merge, no push; at most four `DyssolC`
processes at once (the managing session merges a branch in parallel), the full suite of this
branch only while no other suite runs; about 3 h of compute time in total. Reuse and extend the
chain of `dyssol_dynamic` (script, export, grid, balance), do not copy it.

1. Exploration of the unit: ports, parameters, holdups, modes (help, error messages, saved
   result files), the three modes of the product discharge and the zones in particular; as a
   table.
2. Flowsheet: gas inlet, suspension inlet, nuclei if needed, granulator, product and exhaust
   outlet. Design as a placeholder at laboratory scale (reference docs/02, no partner values).
   Material properties from the example database; missing temperature-dependent values
   supplemented with a reason and marked as placeholders; deviations from the database
   documented.
3. Runs: constant first (settling; start-up measured as in the learning-curve study: same
   inputs, two initial states of the same solids mass); then three excited runs of 2 h with ramps
   of 5 s on gas temperature, gas flow and spray rate; at least two discharge modes.
4. Measure and report: compute time per process second and per run (alone and with four
   processes), stability at ramps, mass and heat balance, size of the exports; the size
   distribution (d10, d50, d90) over time and its response to spray rate and gas flow; course of
   moisture and temperature; error of the 25 s grid per quantity. Projection for 32 and 64 runs
   of 2 h.
5. Check explicitly: does the particle size depend on the throughput? (In the grey-box model it
   does not; reference Befund 126, wide throughput band.)

Code in the package `dyssol_dynamic` (flowsheet variant, export of the distributions), config as
a frozen dataclass, tests with synthetic exports. No training. Result files deleted after the
export.

## 3. The unit

### 3.1 Sources

The library of the unit is copy-protected and ships without source (docs/54, section 3); its
strings are not readable. What is known comes from three places: the help page of the unit
(`Help/003_models/unit_fluidizedbedspraygranulator.html`: equations and assumptions, but neither
the names of the ports nor those of the parameters), the error messages of `DyssolC` (a script
with the unit alone names the first unconnected port; connecting it names the next), and the
result file Dyssol saves after a run (`installation.unit_parameters` and, new,
`installation.unit_inventory`; record `inventory` of the artifact).

### 3.2 What the help says

Two zones, spraying and drying; particles grow in the spraying zone only. Each zone has an
ideally mixed solid phase (solids and liquid) and an ideally mixed gas phase (gas and vapour).
The size distribution and the liquid mass are tracked per size class and zone; the solids of the
two zones exchange with a residence time in the spraying zone (`tau_spz`), the shares of the
zones follow from the volume share of the spraying zone (`psi_hld`). One compound each for solid,
liquid, gas and vapour. Constant heat capacities, enthalpies against `T0` = 298.15 K, pressure
101325 Pa.

* **Growth** by the solids of the suspension, distributed over the size classes by a moment `k`
  of the number distribution (`k` = 2: the same growth rate for every size; the default). A share
  `K_os` of the suspension can bypass the bed to the dust outlet (overspray; default 0).
* **Drying** per size class and zone with a normalised drying curve: constant rate above
  `X_crit`, `((X - X_eq) / (X_crit - X_eq)) ^ n_phi` between `X_eq` and `X_crit`, zero below
  `X_eq`. `X_eq` is one constant, as in the dryer (docs/54, section 6.3): no sorption isotherm.
  Below a liquid mass `Min liquid mass` in a class the rate is scaled down "for stability
  reasons".
* **Elutriation**: a share `a_elu` of the bed per second is "considered" and separated by its
  settling velocity against the gas velocity (`alpha_elu`); what is not held back leaves through
  the dust outlet together with the gas.
* **Spray configuration**: with the bottom spray the fluidization gas passes both zones; with
  the top spray all fluidization gas goes to the drying zone.
* **Three modes of the product discharge** ("Granules output"):

| Mode | Mass flow of the product | Separation at the outlet |
|---|---|---|
| Target bed height | "A simple controller" drives the flow so that the bed height stays at `h_bed_set`; limited to 20 times the solids fed | by size, with the cut size `d_cut` given by the user and `z` stages |
| Const holdup | the flow that keeps the mass of solids in the bed constant | none: the product has the size distribution of the bed |
| Zig-zag | from the settling velocities of the particles and the geometry of the sifter (`b_zz`, `d_zz`) | by size, with a cut size the unit computes from the velocity of the classification gas |

The bed height in all modes follows from the solids volume and a porosity correlation in the
Reynolds and Archimedes numbers, i.e. it moves with the gas flow.

### 3.3 What the result file and the error messages say

| What | Finding |
|---|---|
| Ports | six, and all must be connected: inlets "Suspension", "External nuclei", "Fluidization gas", "Classification gas"; outlets "Product" and "Dust" (the exhaust: gas, vapour and elutriated solids) |
| Holdups | five: "Holdup" (the initial state; the export holds it at time 0 only) and, per zone, "holdup solph spz/drz" and "holdup gasph spz/drz" |
| Internal streams | six: solid phase of each zone to the granules outlet and to the elutriation, gas phase of each zone to the elutriation |
| Parameters | 37, all constants (none takes a time series): `Geometry`, `a_gran`, `b_gran`, `d_gran`, `H_gran`, `Spray type`, `psi_hld`, `psi_elu`, `psi_grn`, `psi_nuc`, `psi_flu`, `tau_spz`, `k`, `K_os`, `Granules output`, `h_bed_set`, `d_cut ` (the name ends with a blank), `z`, `b_zz`, `d_zz`, `alpha_elu`, `a_elu`, `alpha_conv_loss_gasph`, `alpha_conv_loss_solph`, `T_env`, `n_phi`, `X_crit`, `X_eq`, `D_a1`, `D_a2`, `cmp_liq`, `cmp_vap`, `T0`, `Plot time step`, `Relative tolerance`, `Absolute tolerance`, `Min liquid mass` |
| State variables | 193 with 30 size classes: per zone and class the mass density of the size distribution (`i_q3_spz_i0` ...), the liquid mass (`m_liq_spz0` ...) and the evaporation flow (`mdot_evp_spz0` ...); per zone the solids mass (`i_m_sol_*`), the gas and the vapour mass, the enthalpy of the solid and of the gas phase; `mdot_sol_sep`; two bookkeeping variables |
| Plots | 52: masses, mass flows of solid, liquid, gas and vapour, temperatures, heat flows, residence times, bed porosity, bed height, separation efficiencies, moisture concentration, saturation pressure, gas velocity and cut size of the zig-zag sifter, and distributed quantities per size class |
| `Granules output` | an index: 0 target bed height, 1 const holdup, 2 zig-zag (the order of the help; confirmed by behaviour: with 1 the solids mass stays at 2.000 kg and the product has the bed's distribution, with 0 and 2 the product is coarser than the bed) |
| `Spray type` | an index: **0 is the top spray, 1 the bottom spray, against the order of the help** (seen in the session: with 0 the plot curve "flu -> spz" of "Mass flows gas" is zero, with 1 it is the share `psi_hld` of the gas) |
| `psi_elu`, `psi_grn`, `psi_nuc`, `psi_flu` | default -1; the unit sets them from the spray type |

The bed's size distribution has to be taken from the state variables `i_q3_*` (density times
class width, the zones weighted with their solids mass), because the holdup "Holdup" is not
written after time 0. Plot curves can be exported (`EXPORT_UNIT_PLOT`); the probe exports the
temperatures of the zones, the bed height, the porosity, the residence time and the cut size of
the sifter.

## 4. Flowsheet and design

### 4.1 Flowsheet

Four "Inlet flow" units (suspension, external nuclei, fluidization gas, classification gas), the
granulator, two "Outlet flow" units (product; exhaust). The three excited inputs are
time-dependent feeds, as in Befund 135: temperature and mass flow of the fluidization gas and the
mass flow of the suspension (solid fraction constant). The nuclei feed follows the solids of the
suspension at a fixed ratio. Every property of a feed is written on all time points of that feed
(Befund 135).

### 4.2 Design: placeholders at laboratory scale

`SprayGranulatorSetup` (frozen dataclass) names the source of every field. "docs/02" is a value
of the placeholder columns of `docs/02_prozess_setup.md`; no value comes from a partner.

| Quantity | Value | Source |
|---|---|---|
| Chamber | cylinder, diameter 0.15 m (0.0177 m2), height 0.6 m | docs/02 (cross-section); height chosen |
| Bed | 2.0 kg of dry solids, 313.15 K, 5 % liquid, 0.5 % gas | docs/02 (mass); rest chosen |
| Start bed | normal distribution over the diameter, mean 400 um, standard deviation 50 um | docs/02 (400 um); width chosen |
| Nuclei | 150 um, 0.008 of the solids leaving; 293.15 K | docs/02 |
| Suspension | solid fraction 0.30, 293.15 K; nominal 1.5 kg/h | docs/02 |
| Fluidization gas | nominal 363.15 K, 0.031 kg/s (about 1.6 m/s at bed conditions), vapour fraction 0.01 | docs/02; vapour fraction as in Befund 135 |
| Classification gas | 0.003 kg/s at 293.15 K (zig-zag mode: 1.34e-4 kg/s) | chosen |
| Spray | **bottom spray** | chosen **against** docs/02 (top spray), section 6 |
| Discharge | const holdup; target bed height with `h_bed_set` 0.25 m and `d_cut` 750 um; zig-zag with a channel of 0.03 m by 0.03 m | `d_cut`: docs/02 (target grain); `h_bed_set`: the bed height the unit reported for the start bed at the nominal gas flow in a trial run; channel chosen |
| Size grid | 30 classes of 25 um from 100 to 850 um | chosen |
| Solver of the unit | relative tolerance 1e-5, absolute tolerance 1e-8 | chosen, section 6 |
| All other parameters | the unit's defaults, among them `psi_hld` 0.05, `tau_spz` 10 s, `k` 2, `K_os` 0, `X_eq` 0.01, `X_crit` 0.2, `n_phi` 1.2, `a_elu` 1e-05, `alpha_elu` 8, both heat-loss coefficients 0, `Min liquid mass` 1e-04 kg | unit |

Three initial states of the bed with the same solids mass: A (313.15 K, 5 % liquid, mean 400 um),
B (333.15 K, 1 % liquid, mean 400 um; the two states of docs/55, section 3) and C (as A with a
mean of 450 um).

The zig-zag sifter needs its own classification gas flow: with 0.003 kg/s the unit reported a cut
size of 8.4 m in a trial run (seen in the session). The unit's cut size goes with the third power
of the gas velocity in the channel; 1.34e-4 kg/s was chosen to bring it to the order of the
target grain.

### 4.3 Excitation

Holds of 120 to 600 s per channel, independent between the channels, levels uniform within the
bounds, every level changed into the next by a ramp of 5 s (decision 2 on Befund 135):

| Input | Bounds | docs/02 |
|---|---|---|
| Gas temperature | 343.15 to 373.15 K | 60 to 120 degC; operating point 90 degC |
| Gas mass flow | 0.026 to 0.040 kg/s (about 1.3 to 2.1 m/s at bed conditions) | 0.8 to 2.5 m/s; laboratory 1.26 to 1.88 m/s |
| Spray rate | 0.9 to 1.8 kg/h | 0.4 to 3.0 kg/h; main band of Befund 126: 1.2 to 1.8 kg/h |

The upper end of the gas temperature is the last temperature of the air viscosity table of the
materials database. The lower ends of gas temperature and gas flow and the upper end of the spray
rate keep the sprayed water below the adiabatic drying capacity of the gas in the worst corner
(rough estimate in the docstring of `SPRAY_BOUNDS`): a trial run beyond it, at the unit's default
tolerances, reached 48 s of process time in 7 min (seen in the session). Three plans (seeds 1, 2,
3) of 7200 s with 59, 59 and 63 ramps.

## 5. Material properties

Compounds as in Befund 135: Air (gas), Sand (solid), H2O (liquid), H2O_gas (vapour) of the
materials database shipped with Dyssol 1.6.0. Their entries are quoted in the artifact
(`materials_database_entries`) and described in docs/54, section 6.3. Sand, 2200 kg/m3, is not
the bed material of the laboratory (docs/02: placeholder density 1500 kg/m3); it is the solid of
the database whose entries are complete and sourced.

The unit asks for more than the dryer did (help: "Required material properties"):

| Required | State in the shipped database | What the probe does |
|---|---|---|
| Molar mass | H2O and H2O_gas have none | nothing: Dyssol's default applies (0.0180154 kg/mol, `dyssol_steady/materials.py`) |
| Density (temperature-dependent) | Air: ideal gas; H2O, H2O_gas: tables; Sand: constant | nothing |
| Heat capacity | constants for all four | nothing |
| Heat of vaporization | 40660.5 J/mol for H2O and H2O_gas | nothing |
| Viscosity (temperature-dependent, gas compounds) | Air: table 253.15 to 373.15 K; **H2O_gas: one constant, 9.6e-08 Pa s** | **supplemented** (below) |
| Thermal conductivity (temperature-dependent, gas compounds) | tables for both | nothing |
| Vapour pressure (temperature-dependent) | exponential form, 255.9 to 573 K | nothing |

**The one deviation from the shipped database.** The viscosity of the vapour, a constant two
orders of magnitude below that of water vapour (open point 2 of docs/54, section 11), is replaced
in a copy of the database by a table over the temperature: 9.22e-06 Pa s at 273.15 K, 9.87e-06 at
298.15 K, 1.062e-05 at 323.15 K, 1.139e-05 at 348.15 K, 1.227e-05 at 373.15 K, 1.418e-05 at
423.15 K, 1.618e-05 at 473.15 K. **PLACEHOLDER:** the values are of the size found in steam
tables and were written down without a source at hand. The copy differs from the shipped file in
this one line (`installation.replace_dependent_property`; record `database` of the artifact with
both digests, the removed and the added line). The installed file is not written. All runs use
the copy except the variant `var_stock_db`, which ran in the dry run only: after 150 s at constant
nominal inputs the two databases differ by 6.2e-06 kg/kg in the bed moisture, 0.008 K in the
exhaust temperature and less than 0.001 um in the size quantiles. What the supplement does over a
longer run was not measured.

Placeholders that stay: `X_eq` (a constant without a source, and the moisture of the bed ends up
just above it, section 8), `X_crit`, `n_phi`, the diffusion coefficients `D_a1`, `D_a2`, the
elutriation constants. The factor 0.8 of the dryer's saturation pressure (open point 3 of
docs/54) does not appear in the help of this unit.

## 6. What makes a run cheap, slow or stuck

The unit integrates its equations with its own solver, and how a run goes depends on two
tolerances of that solver far more than on anything physical. This took most of the probe.

**Tolerances.** The unit's default is 0 for both; a trial run with 1e-3 and 1e-6 gave the same
saved time points as the default (seen in the session). With the default a bed at the equilibrium
moisture is solved in steps of about 0.1 s without end, whatever the inputs do. Tighter tolerances
are faster, not slower, but only in a narrow window:

| Relative, absolute | What was seen | Source |
|---|---|---|
| default (0, 0) | from state B, constant inputs: stopped at the limit of 420 s having reached 121.4 s of process time, the last time point printed 60 times | dry run, `var_default_tolerance` |
| 1e-2, 1e-5 | 150 s from state B: 55 s of simulation | session |
| 1e-4, 1e-8 | 150 s from state B: 1.3 s; constant runs ended with steps of 20 s; **but the excited plan 1 did not get past 1593.8 s** (the same time point printed without end) | session |
| 1e-5, 1e-8 (the probe) | all nine excited runs of 2 h finish (section 9); constant runs are slow, and several stick (section 7) | main run |
| 1e-6, 1e-9 | two excited runs crawled (about 90 s of process time in 4 min) | session |

"Stuck" means: Dyssol prints the same process time again and again and the process uses a full
core; the run never ends by itself. The driver stops a run at a wall-time limit and reads from
the kept log which of the two it was (`stopped_runs` of the artifact).

**Spray type.** With the unit's top spray the run is slow at this scale: in the dry run the
variant `var_top_spray` reached 126.4 s of process time in 420 s (still advancing), against 4.6 s
of simulation for the whole 150 s with the bottom spray (`con_ch_A` of the dry run). The base
therefore uses the bottom spray, against docs/02.

**Number of size classes** (dry run, 150 s at constant nominal inputs): 2.3 s of simulation with
10 classes, 2.8 s with 15, 4.6 s with 30 (the base), 8.7 s with 60. With the unit's default
tolerances the dependence was much steeper (seen in the session: 30 classes about five times 15).
Against the base the median diameter of the bed after 150 s differs by 0.56 um (10 classes),
0.26 um (15) and -0.11 um (60), d10 and d90 by up to 6.9 um for the coarse grids.

**Other variants of the dry run** (150 s, against `con_ch_A` of the dry run): spraying zone share
0.2 instead of 0.05: 0.28 K in the exhaust temperature, 0.001 um in the median diameter; drying
exponent 1.0 instead of 1.2: 1.1 K and 7.5e-04 kg/kg in the bed moisture; a start with 0.1 %
instead of 0.5 % gas in the bed: 25 s of process time in 4.4 s of simulation; inputs beyond the
drying capacity (333.15 K, 2.4 kg/h): 150 s in 3.8 s. With the unit's default tolerances the last
two had been slow by orders of magnitude (seen in the session), which is why the bed starts with
0.5 % gas and the bounds of section 4.3 are what they are. None of these variants ran in the
main run.

**Fixed cost.** Loading, saving and exporting cost more than the simulation in short runs: in
the dry run the job took 6.1 to 24.3 s for 1.5 to 9.8 s of simulation (49 runs).

## 7. Programme and what ran

`PROGRAMME` of the driver has 51 runs in six groups. A dry run over all of them (150 s each)
preceded the main run; the main run was a detached chain of stages, one `DyssolC` process per
run, at most four at once, the result file deleted after the export.

| Group | Runs | State |
|---|---|---|
| `alone` | plan 1, const holdup, 2 h, by itself | ran |
| `timing4` | the same run four times at once | ran |
| `excited` | plans 1, 2, 3 in each of the three discharge modes, 2 h | all nine ran |
| `constant` | nominal inputs from states A, B, C in each mode, 2 h | A and B ran for const holdup and bed height; the rest stopped (below) |
| `throughput` | 1.2 kg/h for 7200 s and 1.8 kg/h for 4800 s in each mode | 1.8 kg/h ran for const holdup and bed height; the rest stopped or not started |
| `variants` | eleven short and long variants (section 6) | **not run** in the main run (dry run only) |
| `steady` | eleven runs of 100000 s on a wide size grid, three spray rates per mode, two with the nuclei feed held constant | **not run** |

The chain ended in its third stage, when a start of `DyssolC` hung (section 15); the variants
and the runs to the steady state were not started after that, and the nine runs that had been
stopped were not repeated.

The nine runs of the main run that did not finish:

| Run | Process time asked [s] | Wall [s] | Last process time printed [s] | Times it was printed | Peak [MB] | What it was |
|---|---|---|---|---|---|---|
| `con_ch_C` | 7200 | 900 | 277.544 | 173 of 175 lines | 246 | stuck |
| `con_bh_C` | 7200 | 900 | 601.047 | 173 of 176 | 257 | stuck |
| `con_zz_C` | 7200 | 900 | 550.584 | 168 of 170 | 256 | stuck |
| `thr_zz_12` | 7200 | 900 | 4533.66 | 28 of 171 | 471 | stuck |
| `thr_ch_12` | 7200 | 900 | 7018.76 | 1 of 176 | 524 | still advancing, stopped at the limit |
| `thr_bh_12` | 7200 | 900 | 4835.05 | 1 of 175 | 531 | still advancing |
| `con_zz_A` | 7200 | 900 | 6620.36 | 1 of 175 | 462 | still advancing |
| `con_zz_B` | 7200 | 900 | 6287.3 | 1 of 175 | 522 | still advancing |
| `thr_zz_18` | 4800 | 120 | none | - | 27 | never started (section 15) |

All three runs from state C stuck within the first 601 s. The wall-time limit of a run was a
quarter of an hour in these stages; it was raised to half an hour for the stages that then did
not run.

## 8. Constant inputs: settling and start-up

Four constant runs of 2 h at the nominal point finished: states A and B in the const-holdup and
in the bed-height mode.

| Run | Bed moisture [kg/kg] | Product temperature [K] | Exhaust temperature at the end [K] | Exhaust humidity at the end [kg/kg] | Bed solids at the end [kg] | Within 1 % of the final value after [s]: product moisture, product temperature, exhaust temperature, exhaust humidity |
|---|---|---|---|---|---|---|
| `con_ch_A` | 0.05291 -> 0.0113 | 313.15 -> 336.86 | 337.05 | 0.01872 | 2.0000 | 212.9, 423.8, 434.4, 300.6 |
| `con_ch_B` | 0.01015 -> 0.0113 | 333.15 -> 336.86 | 337.05 | 0.01872 | 2.0000 | 5654, 141.5, 83.5, 47.31 |
| `con_bh_A` | 0.05291 -> 0.0109 | 313.15 -> 336.87 | 337.04 | 0.01873 | 2.7238 | 5214, 462.4, 438.2, 306.3 |
| `con_bh_B` | 0.01015 -> 0.0109 | 333.15 -> 336.87 | 337.04 | 0.01873 | 2.7238 | 7059, 3701, 90.7, 49.44 |

* **The bed dries to just above `X_eq`** (0.01 kg/kg): 0.0109 to 0.0113 kg/kg at the nominal
  point, 0.0113 to 0.0118 kg/kg with 1.8 kg/h; in the excited runs the bed moisture never falls
  below 0.0102 kg/kg. As in the dryer, the moisture of the product says little more than the
  constant.
* Temperatures and humidity settle within about 7 min from state A. The long times of the
  moisture from state B and in the bed-height mode are small late changes relative to a small
  total change (the measure is relative to the total change of the run).
* In the bed-height mode the solids mass does not settle: 2.000 -> 2.724 kg in 2 h, 0.352 kg of
  it in the last hour (section 10).

**Start-up by the rule of docs/55, section 3.** Tolerance of a target: 1 % of the smallest range
it covers in the second hour of the three excited runs of the mode; the start-up ends at the last
time at which the runs from A and B differ by more than the tolerance (1 s grid).

| Target | Const holdup: tolerance | start-up [s] | Bed height: tolerance | start-up [s] |
|---|---|---|---|---|
| Product moisture [kg/kg] | 9.96e-06 | 410 | 1.15e-05 | 6589 |
| Product temperature [K] | 0.257 | 424 | 0.248 | 431 |
| Exhaust temperature [K] | 0.256 | 424 | 0.248 | 431 |
| Exhaust humidity [kg/kg] | 5.63e-05 | 323 | 5.64e-05 | 325 |
| Bed solids [kg] | 1.25e-10 | 2786 | 0.00286 | 0 |
| Median diameter of the bed [um] | 0.303 | 0 | 0.237 | 0 |

* The thermal start-up is about 7 min in both modes.
* Two entries are not what the rule is about. In the const-holdup mode the solids mass is
  constant to 4e-08 kg, so its tolerance is numerical noise. In the bed-height mode the product
  moisture is that of a product stream of 0.0003 to 0.005 g/s; the two runs differ by 3.7e-06
  kg/kg at 1800 s and cross the tolerance once more late in the run.
* **States A and B have the same size distribution, so this start-up says nothing about the
  size.** The runs from state C, which were to measure how long another distribution is
  remembered, stuck (section 7). What the finished runs show instead: at constant inputs the
  median diameter of the bed still grows by 36 um in the second hour (const holdup) and by 28 um
  (bed height). The nominal solids feed of 1.26e-04 kg/s into 2 kg gives a residence time of
  4.4 h (from the design, not measured): a run of 2 h is the beginning of the growth, and there
  is no start-up of the size that decays within it.

## 9. Excited runs: stability, balances, grid

All nine excited runs of 2 h returned without an error or a warning line. On the 1 s grid the
exported inputs differ from the plan by at most 4.9e-10 K, 5e-14 kg/s (gas flow) and 5e-16 kg/s
(spray rate).

| Run | Ramps | Bed moisture, min to max [kg/kg] | Product temperature, second hour [K] | Exhaust temperature, second hour [K] | Exhaust humidity, second hour [kg/kg] | Bed solids, start -> end [kg] | Bed height after the first minute [m] |
|---|---|---|---|---|---|---|---|
| `exc_ch_s1` | 59 | 0.01036 to 0.05291 | 321.5 to 352.7 | 321.7 to 352.8 | 0.015 to 0.0208 | 2.000 -> 2.000 | 0.204 to 0.336 |
| `exc_ch_s2` | 59 | 0.01042 to 0.05291 | 326.0 to 351.8 | 326.2 to 351.8 | 0.0144 to 0.0201 | 2.000 -> 2.000 | 0.197 to 0.380 |
| `exc_ch_s3` | 63 | 0.01048 to 0.05291 | 315.9 to 348.3 | 316.1 to 348.4 | 0.0154 to 0.0216 | 2.000 -> 2.000 | 0.198 to 0.370 |
| `exc_bh_s1` | 59 | 0.01024 to 0.05291 | 321.8 to 352.6 | 321.9 to 352.7 | 0.015 to 0.0208 | 2.000 -> 2.650 | 0.226 to 0.384 |
| `exc_bh_s2` | 59 | 0.0103 to 0.05291 | 326.6 to 351.4 | 326.7 to 351.5 | 0.0144 to 0.0201 | 2.000 -> 2.643 | 0.227 to 0.418 |
| `exc_bh_s3` | 63 | 0.01042 to 0.05291 | 316.1 to 348.2 | 316.3 to 348.3 | 0.0154 to 0.0214 | 2.000 -> 2.624 | 0.236 to 0.411 |
| `exc_zz_s1` | 59 | 0.0102 to 0.05291 | 324.8 to 357.4 | 325.0 to 357.4 | 0.0154 to 0.0219 | 2.000 -> 2.659 | 0.210 to 0.349 |
| `exc_zz_s2` | 59 | 0.01025 to 0.05291 | 330.3 to 356.1 | 330.4 to 356.1 | 0.0147 to 0.0211 | 2.000 -> 2.652 | 0.209 to 0.377 |
| `exc_zz_s3` | 63 | 0.01037 to 0.05291 | 318.4 to 353.0 | 318.6 to 353.0 | 0.0158 to 0.0225 | 2.000 -> 2.633 | 0.219 to 0.374 |

**At the ramps.** Largest distance of an output from the band between its value before a ramp and
its value 2 s after it, over the nine runs (measure of docs/54, section 7.3): 0.099 K for the
product temperature, 0.092 K for the exhaust temperature, 5.0e-04 kg/kg for the exhaust humidity,
1.2e-04 kg/kg for the product moisture. With ramps of 5 s there is nothing like the excursions of
11 to 25 K that steps produced in the dryer.

**Saved time points.** 3792 to 4557 per excited run of 2 h (3153 to 8141 in the constant runs),
steps from 1.6e-07 s to 77.6 s, 20 to 143 of them below 1 ms per run.

**Balances** (residual relative to the inflow, largest magnitude over the nine excited runs; the
heat balance with the enthalpies as the help defines them, against the four enthalpy states of
the unit):

| | Solids | Water | Dry gas | Heat |
|---|---|---|---|---|
| On Dyssol's time points | 1.8e-06 | 4.9e-06 | 2.1e-08 | 2.6e-05 |
| On the 25 s grid | 0.0017 | 0.0024 | 0.0028 | 0.0017 |

The constant runs close to 1.3e-06, 5.4e-07, 1.7e-08 and 1.6e-05 on Dyssol's time points. The
grid's residual of gas and water comes from the first seconds of a run, in which the gas phase of
the unit fills.

**Error of the model grid of 25 s** (linear interpolation; largest absolute difference with the
time-weighted root mean square in brackets, smallest to largest of the runs that have the
quantity):

| Quantity | Whole run | After the first quarter, away from the ramps | Range of the quantity in a run |
|---|---|---|---|
| Product moisture [kg/kg], six runs | 3.8e-04 to 9.2e-04 (2.9e-05 to 4.8e-05) | 1.2e-04 to 2.6e-04 (1.2e-05 to 2.1e-05) | 0.0319 to 0.0426 |
| Bed moisture [kg/kg] | 6.5e-04 to 9.2e-04 (3.6e-05 to 4.8e-05) | 1.5e-04 to 2.7e-04 (1.3e-05 to 2.1e-05) | 0.0424 to 0.0427 |
| Exhaust temperature [K] | 1.46 to 4.44 (0.129 to 0.221) | 0.905 to 2.69 (0.0824 to 0.136) | 42.7 to 51.5 |
| Exhaust humidity [kg/kg] | 0.0377 to 0.0379 (0.0011 to 0.00117) | 8.1e-04 to 1.5e-03 (8.5e-05 to 1.4e-04) | 0.0377 to 0.038 |
| Bed solids [kg] | 5.7e-11 to 3.0e-04 | 5.7e-11 to 2.7e-04 | 4.0e-08 to 0.659 |
| d10, d50, d90 of the bed [um] | below 0.05 | below 0.05 | 39.7 to 85.1 |
| d10, d50, d90 of the product [um], six runs | up to 7.0 (0.4) | up to 7.0 (0.4) | 45.2 to 129.5 |

* The largest difference of the exhaust humidity is the first sample of a run (the initial state
  against the state a few seconds later), as in the dryer.
* The product temperature is left out of the table: in the zig-zag runs the product stream has
  no flow at first and its exported temperature is 0 K then (largest difference up to 313 K);
  in the other six runs the product temperature behaves like the exhaust temperature.
* The size of the bed is smooth on any grid. The size of the product in the classifying modes
  jumps by up to 7 um between grid points; the product stream there is the coarse tail of the
  bed at a very small flow.

## 10. Size distribution over time and its response to the inputs

Diameters in um, start -> end of the run; the mass flows are those of the solids.

| Run | Product d10 | Product d50 | Product d90 | Bed d10 | Bed d50 | Bed d90 | Product [g/s] | Dust [g/s] |
|---|---|---|---|---|---|---|---|---|
| `exc_ch_s1` | 334.0 -> 380.7 | 400.0 -> 463.4 | 466.0 -> 551.0 | as the product | | | 0.123 -> 0.0791 | 0.02 -> 0.02 |
| `exc_ch_s2` | 334.0 -> 380.4 | 400.0 -> 462.9 | 466.0 -> 550.2 | as the product | | | 0.127 -> 0.102 | 0.02 -> 0.02 |
| `exc_ch_s3` | 334.0 -> 379.3 | 400.0 -> 461.1 | 466.0 -> 548.1 | as the product | | | 0.0775 -> 0.06 | 0.02 -> 0.02 |
| `con_ch_A` | 334.0 -> 385.0 | 400.0 -> 469.9 | 466.0 -> 561.0 | as the product | | | 0.106 -> 0.106 | 0.02 -> 0.02 |
| `exc_bh_s1` | 417.5 -> 504.7 | 480.5 -> 588.8 | 543.6 -> 670.8 | 334.0 -> 375.1 | 400.0 -> 454.0 | 466.0 -> 539.0 | 0.000408 -> 0.00263 | 0.02 -> 0.0265 |
| `exc_bh_s2` | 417.1 -> 501.4 | 480.3 -> 584.8 | 543.3 -> 667.6 | 334.0 -> 374.8 | 400.0 -> 453.6 | 466.0 -> 538.5 | 0.000433 -> 0.00357 | 0.02 -> 0.0264 |
| `exc_bh_s3` | 422.3 -> 505.8 | 484.2 -> 589.6 | 546.6 -> 671.3 | 334.0 -> 373.7 | 400.0 -> 452.4 | 466.0 -> 536.9 | 0.000191 -> 0.00175 | 0.02 -> 0.0262 |
| `con_bh_A` | 419.0 -> 506.6 | 481.8 -> 591.5 | 544.6 -> 673.1 | 334.0 -> 377.8 | 400.0 -> 458.5 | 466.0 -> 544.5 | 0.000318 -> 0.00458 | 0.02 -> 0.0272 |
| `exc_zz_s1` | - -> 570.9 | - -> 656.7 | - -> 732.4 | 334.0 -> 375.2 | 400.0 -> 454.2 | 466.0 -> 539.8 | 0 -> 8.01e-07 | 0.02 -> 0.0266 |
| `exc_zz_s2` | - -> 572.9 | - -> 658.1 | - -> 733.4 | 334.0 -> 374.9 | 400.0 -> 453.8 | 466.0 -> 539.3 | 0 -> 6.46e-07 | 0.02 -> 0.0265 |
| `exc_zz_s3` | - -> 564.6 | - -> 651.3 | - -> 727.4 | 334.0 -> 373.9 | 400.0 -> 452.6 | 466.0 -> 537.7 | 0 -> 8.79e-07 | 0.02 -> 0.0263 |

* **The bed grows by 52 to 63 um in the median within 2 h** (61 to 63 um with const holdup, 52
  to 54 um in the classifying modes, where the bed also gains mass), and the distribution widens:
  d90 minus d10 goes from 132 um to 163 to 170 um. How much of the widening is the numerical
  scheme of the unit on a grid of 25 um was not separated (section 6: the coarser grids of the
  dry run move d10 and d90 by several um within 150 s).
* **Const holdup** holds the solids mass at 2.000 kg and discharges the bed's distribution; the
  product flow follows the feed.
* **Target bed height and zig-zag discharge almost nothing** with a cut size of 750 um above a
  bed of 400 to 540 um: 0.0002 to 0.005 g/s (bed height) and less than 1e-06 g/s (zig-zag)
  against a solids feed of about 0.1 g/s. The bed gains 0.62 to 0.66 kg in 2 h (0.72 kg at
  constant nominal inputs) and its height moves between 0.21 and 0.42 m around the set point of
  0.25 m: in these runs the "controller" of the bed height controls nothing, the mode is a batch
  that fills. Less than 0.1 % of the mass is in the top size class at the end of any run.
* **Dust.** The solids leaving with the exhaust are 0.02 g/s per 2 kg of bed in every run and at
  every gas flow: the share `a_elu` of the bed per second, all of which the unit's separation
  lets pass at these settings. That is 13 to 26 % of the solids fed at 1.8 to 0.9 kg/h (ratio
  computed from the design). The dust has no size dependence here that the probe could see, and
  the gas flow does not change it.

**Response to the inputs.** Rate of change of a quantile over windows of 300 s (25 s grid, after
the first 1800 s, 18 windows per run), regressed on the window means of spray rate, gas flow and
gas temperature:

| Quantity | Change over the run [um] | Mean rate [um/h] | R2 with the three inputs | R2 with the spray rate alone | Slope on the spray rate [um/h per kg/h] | Slope on the gas flow [um/h per g/s] | Slope on the gas temperature [um/h per K] |
|---|---|---|---|---|---|---|---|
| Bed d50, const holdup (3 runs) | 61.1 to 63.4 | 31.1 to 33.1 | 0.952 to 0.973 | 0.947 to 0.967 | 21.9 to 24.2 | -0.12 to 0.10 | -0.014 to 0.014 |
| Bed d50, bed height (3) | 52.4 to 54.0 | 25.4 to 27.2 | 0.924 to 0.979 | 0.904 to 0.968 | 16.7 to 23.0 | -0.13 to 0.08 | -0.068 to 0.032 |
| Bed d50, zig-zag (3) | 52.6 to 54.2 | 25.5 to 27.3 | 0.935 to 0.981 | 0.917 to 0.971 | 17.0 to 23.0 | -0.13 to 0.07 | -0.067 to 0.031 |
| Bed d10, all nine | 39.7 to 46.6 | 19.1 to 24.0 | 0.272 to 0.750 | 0.261 to 0.635 | 7.1 to 26.1 | -0.43 to 0.24 | -0.034 to 0.454 |
| Bed d90, all nine | 70.9 to 85.1 | 33.6 to 43.8 | 0.551 to 0.842 | 0.258 to 0.672 | 15.2 to 37.1 | -1.00 to 0.43 | -0.182 to 0.493 |
| Product d50, bed height (3) | 104.6 to 108.2 | 45.5 to 51.2 | 0.005 to 0.170 | 0.000 to 0.050 | -43.7 to 15.2 | 0.04 to 1.62 | -1.802 to 0.186 |

* **The median of the bed is an integrator of the spray rate**: the spray rate alone explains 90
  to 97 % of the variance of its rate of change, with 17 to 24 um/h per kg/h; gas flow and gas
  temperature add at most 2 points of R2.
* d10 and d90 of the bed follow the spray rate less closely (26 to 67 % explained). Part of this
  is the measure: a quantile that is interpolated within classes of 25 um moves unevenly as the
  distribution passes the class edges.
* **Neither the gas flow nor the gas temperature moves the size of the bed** in these runs. The
  gas acts on the size through the elutriation and the classification only, and with the unit's
  defaults the elutriation does not depend on it.
* The size of the product in the classifying modes is not explained by the inputs (R2 at most
  0.17 in the bed-height mode); it is the coarse tail at a very small flow.

## 11. Does the particle size depend on the throughput?

In the grey-box model the steady diameter follows from the nuclei share alone (docs/02), so the
throughput does not enter. Here two things could make it enter: the dust leaves per time, not per
mass fed, and the classifying modes separate by a function of the loading.

**What was measured: constant runs at 1.5 and 1.8 kg/h, compared at the same mass of solids fed**
(0.7258 kg of suspension solids and nuclei: 1.5 kg/h read at 5760 s, 1.8 kg/h at 4800 s; the
nuclei follow the suspension):

| Mode | Run | Bed d10 / d50 / d90 [um] | Product d10 / d50 / d90 [um] | Bed solids [kg] | Product so far [kg] | Dust so far [kg] |
|---|---|---|---|---|---|---|
| Const holdup | 1.5 kg/h | 375.6 / 455.2 / 541.6 | as the bed | 2.000 | 0.6106 | 0.1152 |
| Const holdup | 1.8 kg/h | 375.5 / 455.3 / 542.1 | as the bed | 2.000 | 0.6298 | 0.096 |
| Bed height | 1.5 kg/h | 369.4 / 447.6 / 530.5 | 492.3 / 575.8 / 659.5 | 2.586 | 0.0075 | 0.1323 |
| Bed height | 1.8 kg/h | 369.0 / 447.4 / 530.7 | 489.6 / 573.8 / 658.3 | 2.606 | 0.0087 | 0.1107 |

* **At the same solids fed the size of the bed is the same to 0.6 um** (const holdup: 0.1, 0.0
  and 0.6 um in d10, d50, d90, against a growth of 42 to 76 um; bed height: 0.4, 0.2, 0.1 um).
  Within two hours, and between 1.5 and 1.8 kg/h, the size depends on how much was sprayed, not
  on how fast. In time, of course, the faster run is ahead.
* What does depend on the throughput already here: the dust (0.115 against 0.096 kg, because it
  goes with time), with it the bed mass in the bed-height mode (2.586 against 2.606 kg), and the
  product of the bed-height mode by 1.2 to 2.6 um.
* **The question for the steady state is open.** The runs that were to answer it (100000 s on a
  wide grid, three spray rates per mode, and two with the nuclei feed held constant) did not run,
  the comparison has two spray rates instead of three (the runs at 1.2 kg/h were stopped), and
  the zig-zag mode has none. With a residence time of 4.4 h, two hours say nothing about the
  steady state. What the structure of the unit suggests, not measured: a dust loss per time of 13
  to 26 % of the feed changes the balance of nuclei and growth with the throughput, and a nuclei
  feed that does not follow the suspension would make the size depend on the spray rate directly
  (the nuclei are an inlet of their own here, not a share as in the grey-box model).

## 12. Cost

**One excited run of 2 h** (plan 1, const holdup), by itself and four times at once:

| Measurement | Value |
|---|---|
| alone: wall, simulation, job | 76.5 s, 47.3 s, 73.2 s |
| alone, per process second: wall, simulation | 10.6 ms, 6.6 ms |
| four at once: wall of the batch | 122.8 s |
| four at once: wall per run | 108.4 to 120.6 s |
| four at once: simulation per run | 62.8 to 74.0 s |
| export, export gzipped, result file | 20.4 MB, 8.5 MB, 368 MB |
| largest peak working set of a process | 386 MB |
| the five exports identical | yes |

Projection for excited runs of 2 h ("one after another": the number of runs times 76.5 s; "four
at once": the number of batches times 122.8 s; sizes those of the run times the number of runs):

| Runs | One after another | Four at once | Exports | Exports gzipped | Result files, if kept |
|---|---|---|---|---|---|
| 32 | 2448 s (40.8 min) | 983 s (16.4 min) | 652 MB | 273 MB | 11.5 GB |
| 64 | 4896 s (81.6 min) | 1966 s (32.8 min) | 1.27 GB | 546 MB | 23.0 GB |

What the projection does not carry:

* **It rests on one plan.** Over the nine excited runs (in batches of four) the simulation took
  68.9 to 144.2 s, i.e. 9.6 to 20 ms per process second.
* **Constant inputs cost more than excited ones**: 288.9 to 826.7 s of simulation for the four
  constant runs of 2 h that finished (40 to 115 ms per process second), and nine of the fifteen
  runs with constant inputs that were started did not finish within a quarter of an hour (section
  7). A data set with a constant-run test set, as in docs/55, would cost a multiple of this
  projection for those runs.
* **Runs can stick** (sections 6 and 7); a data run needs a wall-time limit per run and a rule
  for what a stuck run means for the data set.
* **Every start checks a licence** (section 15); a start that waits is not in these numbers.
* Not included: the analysis (1.5 to 2.7 s per run), start of the interpreter, provenance.

Four processes at once use 4 x 386 MB = 1.5 GB at their peaks.

## 13. Quantities the unit delivers for a training

| Quantity | From | Remark |
|---|---|---|
| d10, d50, d90, Sauter diameter of the bed | state variables `i_q3_*` (per zone) | smooth; an integrator of the spray rate over 2 h; the one quantity the dryer and the grey-box model do not have |
| The same for the product | `STREAM_PSD` of the product | equal to the bed with const holdup; the coarse tail at a tiny flow in the classifying modes, jumpy |
| Bed solids, bed height | state variables, plot "Bed height" | constant with const holdup; fills in the classifying modes; the height moves with the gas flow |
| Product and dust flow | stream masses and fractions | product follows the feed (const holdup); dust is `a_elu` times the bed mass |
| Bed and product moisture | `m_liq_*`, product phases | sits 0.001 to 0.002 kg/kg above the constant `X_eq` |
| Product, exhaust and zone temperatures | streams, plot "Temperatures" | as in the dryer; settle in minutes |
| Exhaust humidity | compounds of the exhaust | as in the dryer |
| Size distribution itself (30 classes, per zone) | `i_q3_*`, `STREAM_PSD` | available at every saved time point |

## 14. What the probe does not show

* Nothing about a real granulator. Design, material and every kinetic constant are placeholders;
  the solid is the sand of an example database; the spray is the unit's bottom spray, not the top
  spray of the laboratory plant.
* No steady state of the size distribution, and so no answer to the throughput question beyond
  two hours.
* How long an initial size distribution is remembered (the runs from state C stuck).
* The effect of the supplemented vapour viscosity, of the number of size classes and of the other
  variants over more than 150 s.
* Whether the classifying modes control the bed once the bed has grown to the cut size.
* Why the unit's solver sticks, and whether there is a tolerance at which neither constant nor
  excited runs do. The cause cannot be looked up: the unit ships without source.
* Nothing about learnability.

## 15. Course of the probe and disclosure

**Interruption from outside (11:14 to 12:14, and again from 13:50).** Dyssol on this machine is
licence-protected; every start of `DyssolC`, `--version` included, checks the licence through a
local service. From 11:14 on every start waited at that check: a dialog window with the licence
warning (expiry in 29 days) was waiting for a click (statement of the project lead of 2026-12-02;
the window was not visible from the session). The waiting processes sat at 24 to 28 MB with 0.3 s
of CPU time. It hit this probe (four runs of an earlier dry run never started; the first start of
the main run at 11:31 failed at `DyssolC --version`) and the full suite of the managing session,
whose Dyssol test waited at the same place from 11:36:50. The session first took its own number
of starts for the likely cause (about 2800 licence accesses since 09:17) and wrote so in an
interim report; that reading was wrong. After the click a single `--version` answered in 3 s
(12:24), and the driver got the rule of the project lead: a start that has not begun its job
after 2 min is stopped, nothing more is started, and the stage ends with an error
(`START_LIMIT_S`, `runner.run_script(start_timeout_s=...)`). At 13:50:32 that rule applied: the
start of `thr_zz_18` did not begin its job within 120 s (27 MB, empty log), the third stage ended,
and no `DyssolC` process was started after it: neither the variants nor the runs to the steady
state. Whether the warning had appeared again was not established from the session.

**Full suite.** Run on 9669786 (the commit of the artifact, this document and the lab-book
entry) while no other suite was running: 1905 passed, 6 skipped, 1 deselected. The deselected
test is `test_dyssol_run_at_the_stored_inputs_reproduces_the_stored_results`
(`tests/test_dyssol_steady.py`), the only one that starts `DyssolC`; it was left out because of
the rule above and is to be run once Dyssol starts again.

**Order of events.** The base setup changed five times before the main run, each time after a
dry run or a trial run showed the previous one to be too slow or stuck: 15 size classes at the
unit's default tolerances (`probe_v1_dry`), 10 classes (`probe_v2_dry`), tolerances 1e-4 and 1e-8
with top spray (`probe_v3_dry`, stopped by the session), bottom spray (`probe_v4_dry`; a first
main run on it was stopped by the session when its first run did not get past 1593.8 s), relative
tolerance 1e-5 (`probe_v5_dry`, the dry run in the artifact, and the main run `probe_v5`). The
records of all dry runs are in `C:/twinlink_runs/dyssol-sprgran-probe/`.

**Changes while the main run was running.** Two commits were made while the third stage was in
progress, both for stages that then never began: 756ba0b (runs to the steady state with a
relative tolerance of 1e-4 and a longer wall-time limit) and 563206d (wall-time limit of half an
hour instead of a quarter, repetition of runs stopped at the limit). All records of the artifact
are from the commit the chain started on (78fbf79).

**Processes stopped by the session.** Only its own: 77 `DyssolC` processes of a scratch helper
that had started itself recursively at 09:18 (Dyssol loads models from the folder of the script
it runs and imports every `.py` file there; the helper lay in that folder; the driver now refuses
a run folder that holds a Python file), trial runs at their time limits, the third dry run, and
the chain of the main run twice (11:41, during the interruption; 12:33, see above).

**Trial runs.** Port, parameter, option and tolerance behaviour was found by trial runs in a
scratch folder (of the order of a hundred short runs). No number of this document comes from
them unless the sentence says "seen in the session".

**Budget.** The task named about 3 h of compute time. Dyssol processes of this probe ran, with
interruptions, from 09:17 to 13:52. Most of it went into finding out what makes the unit slow or
stuck. Cuts decided before a first main run (fewer size classes, one mode) were taken back when
the tolerances made the excited runs cheap; the overrun was not put before the project lead in
advance.

**Start-up rule.** The rule of docs/55, section 3, is implemented in the driver (`start_up`), not
imported: the branch starts from `origin/master` 778bbdc, which does not hold
`dyssol_dynamic/learning_curve.py`. To be unified at the merge.

**Shared code.** `flowsheets.py` and `excitation.py` are unchanged (the dryer scripts stay byte
for byte). `runner.run_script` has three new optional parameters (`timeout_s`,
`start_timeout_s`, `poll_s`); without the first two it behaves as before. `export.parse_export`
knows the key `UNIT_PLOT`; `export` has the quantiles and the Sauter diameter of a distribution;
`installation` has `unit_inventory` and `replace_dependent_property`. The driver's options
`--retry-stopped` and `--wall-limit` were written for a repetition that did not take place; they
are tested by no run.

**Kept files.** Per run the folder `C:/twinlink_runs/dyssol-sprgran-probe/probe_v5/<run>/` keeps
script, Dyssol log, gzipped export and the 1 s and 25 s grids; sizes and digests are in the
artifact (`kept_files`). The result files were deleted after the export.

## 16. Open points put before the project lead

1. Whether the rest of the programme is to run once Dyssol starts again: the variants (11 runs),
   the runs to the steady state (11 runs of 100000 s; their cost is unknown, constant runs being
   the expensive ones) and a repetition of the four runs that were stopped while advancing.
2. The solver: no tolerance was found at which both excited and constant runs finish reliably.
   A question to the supplier of the unit rather than something to tune further here.
3. Which discharge mode a study would use. Const holdup is the only one that behaves as a
   continuous process from the start bed chosen here.
4. The elutriation constant `a_elu`: the unit's default takes 13 to 26 % of the feed as dust.
5. Top spray (docs/02) is not usable at this scale with what was tried.

## 17. Decisions of the project lead (2026-12-02)

1. The rest of the programme (variants, runs to the steady state, repetition of the stopped
   runs) is not run for the time being.
2. The bottom spray is confirmed as a documented deviation from docs/02.
3. The overrun of the compute budget is noted openly in this document (section 15); that
   suffices.
4. The summary of this document states: the chain works for the unit; the solver is stable only
   in a narrow window of tolerances and constant runs partly stick (question to the supplier of
   the unit); over 2 h the particle size is an integrator of the spray rate; the moisture is
   unsuitable as a learning target as long as `X_eq` is a constant (question to TUHH-A: sorption
   isotherm in the granulation model?); long runs and the dependence of the steady state on the
   throughput are open and are to be checked on the model of TUHH-A.
5. The parts that did not run are proposed as open items for docs/12 (section 18).
6. After the documentation commit the branch is released for the merge by the managing session.
   The deselected test that starts `DyssolC` runs in the suite of the managing session.

## 18. Proposed open items for docs/12 (to be entered at the merge; list only, nothing started)

Numbers are assigned by the managing session.

| Proposed item | What is open | Reference |
|---|---|---|
| Steady state of the size distribution and its dependence on the throughput | The eleven runs of 100000 s (three spray rates per discharge mode on a wide size grid, two with the nuclei feed held constant) did not run; within 2 h the size does not depend on the throughput at the same solids fed, and the residence time of the solids is 4.4 h. By decision 4 this is to be checked on the model of TUHH-A, not necessarily on the stock unit. | sections 7, 11 |
| Question to the supplier of the unit "Fluidized bed spray granulator" | Why the unit's solver does not get past single time points (the same process time printed without end) and crawls at its default tolerances; whether there is a setting at which excited and constant runs both finish. | sections 6, 7 |
| Question to TUHH-A on the moisture | Whether the granulation model has a sorption isotherm. In the stock unit `X_eq` is one constant and the bed moisture sits just above it; as long as that is so, the moisture is no learning target. | section 8 |
| Variants of the probe over full runs | Eleven variants ran over 150 s in the dry run only: the shipped database against the supplemented vapour viscosity, 10, 15 and 60 size classes, top spray, spraying zone share, drying exponent, default tolerances, initial gas content, inputs beyond the drying capacity, the excited run that stuck at a relative tolerance of 1e-4. | sections 5, 6 |
| Memory of the initial size distribution; stopped runs | The three runs from the initial state with a start bed of 450 um stuck within 601 s; four runs (1.2 kg/h in two modes, the constant zig-zag runs) were stopped at the wall-time limit while advancing and were not repeated. | sections 7, 8 |
| Source for the vapour viscosity | The table that replaces the constant of the shipped database is a placeholder without a source. | section 5 |
| Start-up rule in one place | The rule of docs/55, section 3, is implemented in the driver of this probe and in `dyssol_dynamic/learning_curve.py`; to be unified. | section 15 |
