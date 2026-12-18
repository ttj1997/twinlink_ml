# twinlink-ml

Machine-learning and control part of **TwinLink AP1**, a BMWE-funded research project on a
digital twin for fluidized-bed spray granulation (subproject TUHH-B, TU Hamburg).

The project compares **reinforcement learning** and **recurrent / attention-based sequence
models** (GRU, LSTM, xLSTM, Mamba, Transformer) for controlling a fluidized-bed spray
granulation process. At the core is a **grey-box simulator** of that process. It generates
training data and is used to evaluate control strategies before anything touches a real plant.

> Status (October 2026): research code under active development. Results live in the lab book
> ([`docs/04_stand_ap1.md`](docs/04_stand_ap1.md), numbered *Befunde*) and are summarised
> below. Absolute numbers rest on placeholder parameters (see [Caveats](#caveats)); the
> comparisons between methods are the point.

## What is in here

| Area | Where | What |
|---|---|---|
| Process simulator | `src/twinlink_ml/simulation/` | Grey-box model of the bed (solids, water, particle count, bed temperature), steady-state solver, excitation design, plant variants for transfer studies |
| Data and evaluation | `src/twinlink_ml/data/`, `evaluation/` | Run-level splits, learning curves, paired resolution over seeds, test-set handling |
| Models | `src/twinlink_ml/models/` | Persistence, static regression, ARX, GRU/LSTM, xLSTM, Mamba, Transformer, hybrid (simulator in the loop), transfer (pretrain + fine-tune) |
| Control | `src/twinlink_ml/rl/` | Bandit/RL environment on the steady-state model, Lagrangian and shield variants |
| Heat recovery | `src/twinlink_ml/heatnetwork/` | Cascaded exhaust-to-process-air heat recovery with minimum approach checked along the exchanger, pinch target |
| Partner model | `src/twinlink_ml/partner_v4/`, `partner_v4_1/` | One-to-one rebuilds of an application partner's Excel balance model, used to check and give feedback |
| Module interface | `src/twinlink_ml/api/` | Framework-independent services (forecast, set point, calibration, heat distribution, recovery case) behind one ABC, versioned request and response schemas (`docs/api/`), model-bundle format; every answer names its plant and model; see `docs/47_module_api.md` |
| Real plant data | `src/twinlink_ml/plant_data/` | Reader for plant exports. **Raw plant data is never in this repository.** |
| Documentation | `docs/` | Lab book, process set-up, work plan, syntheses, design drafts (mostly English; early lab-book entries are German) |

## Main results so far

Every number below is stated in a lab-book entry and backed by an artifact in
`artifacts/runs/`; follow the *Befund* number for the test set, the seeds and the caveats.

**Architecture comparison (Befunde 51, 55, 58, 83, 94).** Eight methods (persistence, static
regression, ARX, GRU, LSTM, Transformer, xLSTM, Mamba). **Every statement below holds for the tested,
untuned configuration** (one fixed protocol for all networks, no hyperparameter tuning; at most 200
epochs with early stopping), not for the architectures in general. The networks differ in size: LSTM
57,027 parameters, GRU 42,819, Transformer 23,523, xLSTM 8,649 (the mLSTM-only variant), Mamba 8,139
(`docs/08`, section 3, Befund 67); at equal capacity (Befund 67, old data) the sLSTM and the
mixed variant largely close the gap to the LSTM on energy and bed temperature but not on the moisture,
no capacity-matched variant is better than GRU or LSTM, and a larger Mamba stays behind. The fixed
training budget (200 epochs) is reached by part of the heads of every network (addendum to Befund 94). A convergence check with 600 instead of 200 epochs (Befund 104; GRU, LSTM and Transformer at 16
and 64 runs) lets every head stop regularly and leaves the order and the effect sizes unchanged; two
Holm verdicts at the threshold change (Transformer against LSTM at 16 runs). Verdicts are paired over five seeds
(Befund 83, 94), per cell and not corrected for multiplicity: after Holm only about a quarter of
the rank cells remain (old data 82 of 336, new data 70 of 336, Befund 94). The re-run on the
corrected data basis (preset version 2, Befund 94, gate passed) reproduces the ends of the order:
- **GRU against LSTM:** not distinguishable on moisture (15 of 16 cells unresolved, one with the
  GRU worse); on energy and bed temperature the GRU is resolvably better in part of the cells
  (5 and 9 of 16, uncorrected). *Precision (2026-10-16, Befund 98, addendum to Befund 94): after Holm
  correction no GRU-against-LSTM cell is resolved in any channel; the GRU is recommended as the
  default on practical grounds (never resolved worse, fewer parameters, lower single-window
  latency), not as a ranked winner.*
- **Transformer, xLSTM, Mamba, ARX, static regression, persistence** are resolvably worse than
  the LSTM in the large majority of cells (uncorrected); xLSTM on moisture stays unresolved in 7 of
  16 cells. *After Holm (2026-10-16): Mamba and the baselines are resolved behind the LSTM in part of the cells. The xLSTM deficit
  is large and consistent across all seeds (median ratio 3.3; 40 of 48 cells individually at least
  1.5; all seeds worse in all 48 cells), not resolved under Holm with five seeds and a family of
  336 tests (the Transformer deficit on moisture likewise); only small or inconsistent cells are called
  an uncorrected tendency (Befund 98, `docs/08` version 5b).*
- **The middle of the order** (Transformer, xLSTM) changes between "unresolved" and "worse" from
  cell to cell: not supported by five seeds.
- Plant operating data without excitation do not suffice in the tested budget range (Befund 55):
  an excited experiment is needed.
- The old numbers rest on the old data (`DataSpec()` defaults); 85 rank verdicts differ from them
  in the re-run. Each number needs its arm and test set named (Befund 94).

**Value of a simulator for a data-poor model (Befund 88).** Pretraining an LSTM on simulator
data and fine-tuning on plant runs beats training from scratch at small N on every tested plant
variant. The ratio of RMSEs falls from about 12.7 (identical plant) and 10.3 (changed
parameters) at N = 2 runs to about 1.3 at N = 64. Pretraining + fine-tuning was never worse than
from scratch. The simulator-in-the-loop hybrid was never better than pretraining + fine-tuning.

**Model-based energy optimisation (Befunde 52, 64, 69, 80).** The energy-optimal operating point
shifts with ambient conditions. After the solver correction (Befund 79/80), at a gas-velocity
lower bound of 1.26 m/s the regret of a fixed operating point is 16.5 % (median); a safety margin
at the moisture limit costs about 1.5 % and keeps 94 % of the control benefit (85 % at 0.80 m/s).

**Coupling of two dryer lines through shared heat recovery (Befunde 73-81).** A large coupling
gain reported earlier does not survive the corrected cascade (minimum approach checked along the
whole exchanger): 0 of 6 test scenarios at `dT_min` = 20 K (Befund 81).

**Partner model checks (Befunde 72, 74, 75).** One-to-one rebuilds of the application partner's
balance model reproduce all finished cells; the gas rows of v4.1 are 108.91 times too high, and
`cp_gas` = 1.2 instead of about 1.0 kJ/(kg K) raises the heating power by 19.1 % (Befund 75).
Feedback goes to the partner through `docs/11_partner_model_v4.md`.

**Heat recovery in the partner model (Befunde 90, 95; Befund 90 corrected 2026-10-15).** At the sheet's flows the
partner model v4.1 recovers 60-88 % of what an independent counter-current calculation recovers
(a first version said 46-65 %: it mixed two gas-property sets; see the addendum to Befund 90). The
largest single assumption is equal outlet temperatures (parallel flow), followed by `cp_gas`; the
best medium flow is about 25 kg/h with counter-current exchangers, while the partner model always
prefers the highest flow. The six scenarios keep their order (1/2 before 5/6 before 3/4) when the
assumptions of the partner model are replaced one by one (Befund 95). For this the units of the
model are rebuilt as a flowsheet (`src/twinlink_ml/flowsheet/`) with seven switches, one per
assumption; with all switches on `partner` it reproduces all 230 checked cells of the sheet
(largest relative difference 2.0e-15). Model against model, no plant data.

**Delivery 4.1_2 of the partner model (Befund 106; model against model).** The reproduction of 4.1_1 carries over with one switch (all 230 cells of the sheet); five data sets are reproduced within rounding except one case in which the partner's own Excel is not consistent with itself; the validators find the expected violations (one dryer above saturation, a Dyssol product below the solid feed, a medium above the boiling point in two combined data sets) and one more (Heat recovery 5); with counter-current exchangers the 95 degC medium limit binds on the gas side.

**Storage of plant A (Befunde 91, 92).** The storage model (S1) bounds the volume only (about
30 m3 at most) and leaves the compressor heat unmeasured; it serves as a scenario band, not as a
predictor. The pre-registered gate of the shifting potential (S2) reads L1 by the letter; a
post-hoc, marked reading with a plain rule gives L2. The saving comes entirely from using
discarded heat (a placeholder without a measured source); pure shifting in time saves about
nothing. The storage capacity corresponds to about one hour of heating demand. Decision: no S3.

**Storage test, time-slice pinch (Befund 99; scenario band, not a plant statement).** An ideal
storage is compared with using heat only when it occurs. The pre-registered gate reads **L2**: a
rule without foresight reaches the ideal storage (largest gap 3.9e-15). A greedy rule equals the
programme by structure, so L1 (RL or MPC justified) cannot occur in this model; this says nothing
about other limits. A saving above 5 % exists only through an assumed compressor load profile (a
placeholder; with constant operation there is nothing to shift), in 339 of 2240 scenarios, all on
the product-2 day. In the full network of the two pre-registered references the saving is 0: the
process air absorbs the compressor heat directly, the network replaces the storage. Every number
carries its scenario; none is a statement about the plant.

**Storage test, re-check with an admissible solid fraction (addendum to Befund 99).** The solid
fraction 0.3 of Befund 99 is inadmissible by the dryer energy balance of the two measured days
(operating-point study, Befund 103). Repeated at 0.60, 0.634 and 0.70 (band 0.60-0.70, common value
0.634; placeholders; product-specific minima kept locally): the gate still reads L2, 339 of 2240
main-grid scenarios still have a cell above 5 %, all on the product-2 day; the caveat that the
product-2 exhaust was capped at saturation in every step no longer applies. Two sensitivity
numbers move (exhaust of plant C by annual figure +398 -> +84 to +175 kWh/d; `dT_min` 10 K +247 ->
+51 to +114 kWh/d); no reading changes.

**Site pinch (Befund 100; scenario grid on placeholders, not a plant statement).** Largest usable
waste heat of the site: in the reference scenario R1 the minimum fossil heat is 655 kW against 1092
kW today, a saving of 436 kW (3821 MWh/a, 853 t CO2/a, 7.4 % of the site's 11 500 t/a); over the
grid 62-3564 kW (median 993 kW). The pinch lies at the inlet of the warmest waste-heat stream; a
network at 70/40 degC reaches a median 0.97 of the target saving. The solid fraction does not move
the site result (change of the saving -15 to +36 kW between 0.3 and 0.634).

**Heat pump on low-temperature waste heat (Befund 101; scenario band on placeholders).** Stage A:
every scenario of the main grid saves, by CO2 and by cost, as a booster across the pinch on top of
direct recovery (median 244 t CO2/a at 1000 kW with the solid fraction 0.634, 265 t/a with 0.3).
Stage B (heat pump plus storage under a time-varying signal): the gate reads **L1 formally** (114 of
4480 realistic cells with a gap of at least 2 points between the programme with foresight and the
best rule without, largest 9.2 points). A constant value of stored heat tuned per cell in hindsight
(declared post hoc) closes most of it: 18 of the 114 cells remain, all in the assumed shift mode
(largest gap 2.7 points). L1 says that foresight beats these three rules somewhere, **not that RL is
needed**: a tuned or schedule-aware rule or a day-ahead MPC closes most of it, and the surviving
cells rest on the assumed compressor night profile.

**Exhaust recirculation of one line (Befund 102; laboratory line with placeholder physics).** At
unchanged set points there is no headroom (admissible recirculation 0.002 at 17 of 25 contexts). With
re-optimised set points the moisture limit is paid for with inlet temperature: the best recirculation
per context (envelope, declared post hoc) saves 17.0 % CO2 in the median (maximum 29.1 %), and
recirculation makes the line's own heat recovery possible instead of competing with it (12.6 kW
median). The placeholder kinetics are the top of the sensitivity ranking; no plant statement.

**Operating point of plant A (Befund 103; upper bound under placeholders and proxy constraints, no
operating recommendation).** Another process-air flow and supply temperature would save at most 758 kg
CO2/d (14.6 %) on product 1 and 90 kg CO2/d (2.8 %) on product 2 at the reference placeholders. The
result is decided by the minimum air flow, the fan law and the waste-heat side; the proxies do not
replace a product-moisture measurement.

**Dynamic headroom of the laboratory line (Befund 105; placeholders, full knowledge of the state).** Tracking the operating point is worth about 9 % energy in the median (fixed point against a quasi-stationary optimiser, 8.9 %); the dynamics add under 1 % (MPC without disturbance preview 0.55 %, perfect preview 1.51 %, almost entirely through a smaller margin). Reading L0: dynamic control does not pay in continuous operation, the RL line for the granulator in continuous operation is closed. Partial observability was not tested.

**Surrogate-based steady RTO with few true evaluations (Befund 107; models of the lab line and of a heat-recovery line, placeholders).** Only a Gaussian process with adaptive design passes the pre-registered gate: from 64 true evaluations on the line model and from 256 on the grey-box model (reading S2); space-filling designs do not. A grey-box fit with a margin is economical in data where the model error shifts the constraints uniformly (feasible from 8 evaluations on one problem, a post-hoc declared variant), but not where compensating parameters hide a shift of the optimum; fitted parameters then are physically wrong and not measured values.

**Global sensitivity of the steady-state models (Befund 108; placeholder ranges, independent inputs).** For the laboratory line the drying kinetics (critical moisture, `nu_max`) decide the energy at the optimum, the operating point and the saving of the quasi-stationary optimiser, the sorption isotherm hardly matters; for the heat-recovery line the exchanger approach and the heater efficiency decide. The pre-registered convergence criterion is met for 19 of 20 outputs at 2^14 samples (not for the optimal gas velocity).

**Robustness of the architecture ranking against sensor outliers (Befund 109; outlier parameters are placeholders).** Outliers in the moisture signal (independent at 5 % and 25 %, in bursts at 25 %) raise every model's error several times but reverse no Holm verdict and put no baseline ahead of a network; a causal Hampel filter keeps the ranking without restoring the error level and is not made mandatory (to be decided with real sensor data in AP 2).

**Six-case network of the partner model (Befund 110; model against model, inputs of the colleague, not plant-near).** Own heat recovery per process (case 1) is ahead in every mode and reaches 92.5 % (unpressurised) and 83.6 % (pressurised) of the possible saving; the exchanger physics acts more strongly than the interconnection (saving 17.9 % in the partner model against 28.4 % and 33.1 % with counter-current exchangers).

**Value of an inline moisture measurement (Befund 111; placeholder band of the drying kinetics, laboratory line).** What is measured is the value of a moisture feedback against no feedback: without it the bias-corrected optimiser needs a margin of 0.059 instead of 0.0045 kg/kg and 13.4 % more energy in the median (reading V2); the margin without feedback is explained to 91 % by the drying kinetics (critical moisture, `nu_max`), so narrowing them by drying experiments lowers this value directly. Not measured is the added value of an inline measurement against periodic laboratory samples, and a soft sensor with measured process responses; the soft sensor of the existing pipeline (commands and disturbances only) is structurally blind to the mismatch. A bias correction with a 30-minute filter makes outliers harmless.

**Follow-up of the value of the moisture feedback (Befund 112; placeholder band of the drying kinetics and placeholder laboratory settings, laboratory line, simulation).** A laboratory sample every 4 h captures 93 % of the value of the inline sensor (every 8 h about 80 %), so an inline sensor has little added value for this line while the model mismatch is constant per draw; with a time-varying kinetics (product change, feed fluctuation) the value of frequent measurement rises. A soft sensor with measured bed temperature and exhaust humidity is worse than no feedback, with or without domain randomisation. The project lead's reading (a hypothesis, still to be tested): a structural limit of observability in quasi-stationary continuous operation, no verdict on transient or batch operation.

**Learned sequence models as the environment for control (Befund 113; one-step problem of Befund 96, placeholders).** With the margin 5 m, RL (SAC, TD3) trained on the composite GRU of the architecture pipeline and the optimiser on it stay feasible on the grey-box model (reading G0), but the margin carries it: the GRU underestimate the moisture systematically (0.005-0.008 kg/kg), the optimisation seeks these errors out, and at the margin m the optimiser violates the limit in 39 of 75 cases on one of the models. An ensemble reduces this and does not replace the margin. RL does not exploit the model more than the optimiser; the learned environment costs about 4.6 % energy against the optimiser on the grey box with the margin m.

**Joint optimisation of operating point and heat recovery (Befund 114; model against model, placeholders, one line).** Optimising one after the other suffices (reading J0 at minimum approaches of 5, 10 and 20 K and for both medium variants): the joint optimum stays at the operating point without recovery. The value of the recovery depends steeply on the minimum approach (13.75 % energy at 5 K, 0.48 % at 10 K, none at 20 K, medians): a design question, not a control question.

**Heat pump and storage under an hourly electricity price (Befund 115; plant structure on placeholders, real day-ahead prices DE-LU 2024).** A simple price rule suffices: it is 0.65 % above the MPC with perfect forecast (per test month +0.31 to +0.88 %), and the MPC is practically optimal (+0.010 % above hindsight). RL (SAC, TD3) ends behind the constant rule, untuned, but the reading does not depend on its quality: the whole headroom over the price rule is 0.65 %. One year of prices, tariff = day-ahead price + 0.08 EUR/kWh (placeholder).

**Observability of the bed moisture from gas-side measurements (Befund 116; laboratory line, placeholders, simulation).** Observable in principle (R^2 >= 0.999 at fixed inputs), but with one sensor per quantity every signal-to-noise ratio for a moisture change of 0.01 kg/kg is below 1 (0.28-0.60); only six redundant bed-temperature sensors reach 1.07-1.26 (reading O2, qualified). In practice unknown input offsets limit it (up to 3.9 times the signal); in the steady state water feed and bed moisture are hardly separable, transients carry information. The failure of the soft sensor of Befund 112 is therefore not fully explained. The analytic water-balance expression overestimates the slope by 5-10 % (gas density effect).

**Plant-near model of plant A (Befund 117; two exported days, one per product, feed and kinetics placeholders).** The grey-box model of the laboratory line with the exhaust leaving at the bed temperature does not represent plant A: the bed-exhaust gap is 5.03 and 10.12 K on the two days, and the energy balance closes only with the measured exhaust temperature as the gas outlet. The two days are two different products, so day-specific and product-specific cannot be separated; the most plausible cause is partial evaporation in the free space above the bed (top spray) with a product-dependent share, for which a two-zone model is needed. Energy questions at the plant are computed with the measured exhaust temperature; the laboratory results stay valid within their frame. The headroom of the plant-near step is not citable.

**Heat network across campaigns (Befund 118; scenario band on placeholders, plants A, B, C, one compressor-heat source).** With consumers that stand still a heat network pays clearly (reading N1 in every source power and mode): at 400 kW and an availability of 0.57 the network benefit is 31.6-42.1 % with independent standstills and 4.9-27.6 % with joint ones, depending on a permanent sink of 0-200 kW; what decides is the simultaneity of the standstills. Citable as network benefit is the value at 400 kW (from 600 kW the value mainly measures the connection of further consumers); the consumers saturate at 1200-1400 kW. Simple rules stay at most 6.3 % below the bound with foresight, in the median about 1 %: no argument for RL, a rolling dispatch planning on the production plan is the appropriate alternative (not started, needs data of the application partner).

**Campaign network 2 (Befund 119; scenario band on placeholders, rules and LP only).** A dynamic cascade order does not help (equal efficiencies: the largest demand first). A rolling planning with an exactly known standstill plan closes the storage part of the gap to the bound with foresight everywhere (at most 0.98 %); with plan deviations of up to 24 h and a naive correction it stays at a median of 0.37 % and at most 3.29 %, mostly with joint standstills and a large storage. The rest of the gap of the simple rules (up to 3.15 %) is the physical series cascade, a question of the hydraulic design. Against the fair baseline without a network the benefit at 400 kW is 0.00 % in continuous operation and 4.0-39.6 % with standstills (a = 0.57): it comes entirely from the standstills. A simple rule is mostly sufficient, planning with the production plan pays up to about 3 %; RL is not justified.

**Static surrogate of the dryer balance (Befund 120; synthetic plants, placeholders, no statement about plant A).** With the balance of the partner available at run time, pretraining a network on it is not the lever: a pretrained and fine-tuned net beats the same net from scratch only at 2 plant points and never beats the balance-based alternatives jointly (reading R3; a post-hoc stronger fine-tuning leaves it unchanged). Calibrating a few physical parameters is best wherever the structure fits, a constant bias is a hard baseline at up to 4 points, a residual network pays only from about 16-64 points for deviations outside the calibrated structure, and outside the trained range no learning method is reliable. Under realistic input errors 163 of 168 pairwise verdicts lose their resolution: at the plant the knowledge of the inputs matters more than the choice of the model. The partner input sets are on laboratory scale (supply air 150-300 degC), plant A is about 300 times larger at 83-85 degC; stage 2 on plant A is halted.

**Ranking of the six heat-recovery cases of the partner workbook (Befund 121; model against model, box and bounds placeholders).** No case is best everywhere in any mode. In the main mode (physical, unpressurised) case 1 is strictly best on 0.471 of the admissible box and best or practically equal on 0.666, in the neighbourhood of the workbook point on 0.950 / 0.993; the partner mode overestimates the robustness. A simple rule decides the case (case 1 if exhaust 1 is at least as warm as exhaust 2; hit rate 0.966-0.978). Always choosing case 1 costs in the median nothing, at most 0.042 kg/h (10.1 %); the circuit flows weigh more than the choice of the case. Area shares depend on the chosen box; the rule and the distribution of the extra consumption are what carries.

**Hybrid model against a pure GRU with few runs (Befund 122; synthetic truth, placeholder moisture limit).** A grey-box model with a learned residual (M3) needs no resolvably smaller safety margin than a pure GRU (M1) at up to 16 training runs (reading Y2; with 3 seeds the thresholds are of the order of the margins, so this means "not resolvably better", not "equally good"). Its rollout moisture error is 8 to 12 times smaller at 4 and 8 runs, yet the margin is set by the least favourable cases, not by the mean error. Refitting two kinetic parameters of the physical model needs 0.0019-0.0039 kg/kg, but this is favoured by construction (the truth has the same structure); with a structural error it would not hold. An ensemble with mean + k std does not reach 95 % with k <= 10 in 6 of 12 cells. A follow-up with a structurally deviating truth waits for the real structural deviation of the plant.

**Calibration of the plant-near model of plant A (Befund 123; two exported days, one per product, kinetics placeholders).** Per day only two quantities of the grey-box model are determinable (temperature level in the bed and bed-exhaust gap); a fixed distance and a heat transfer above the bed cannot be told apart on one day, the effective heat capacity is not determinable stationarily, and critical moisture and nu_max are not separable. The stationary calibration is no better on the other day than a constant bias (exhaust error up to 7.66 K against 5.51 K for the bias; reading K1). The cross-check across days is a check across products: the bed temperature transfers within 2.14 K, the exhaust temperature does not. Until transient data and several days per product are available a bias suffices; step 3 (dynamics) is an open follow-up.

**Hybrid against GRU against parameter refit with a structurally deviating truth (Befund 124; synthetic truth with evaporation above the bed, placeholders).** The pre-registered reading on the safety margin comes out "mixed": the hybrid needs a resolvably smaller margin than the refit with a bias at 16 training runs, not than the plain refit. The zero margin of the hybrid is caution, not accuracy (it overestimates the moisture); a margin favours models that err to the safe side, so the cost at a held limit has to be read with it. Calibration with a bias has the lowest energy (7.6-8.1 % above the oracle), the plain GRU is level from 8 runs and most accurate in the rollout, and the parameter refit cannot represent the structural error. The result depends on the direction of the error (bed drier than expected; the opposite sign is not tested).

**Hybrid against GRU against calibration with a structural error to the unsafe side (Befund 125; synthetic truth with exhaust recirculation, placeholders).** The pre-registered reading on the energy at a held limit comes out E3 (nothing resolved): the hybrid and the GRU hold the moisture limit within the allowed margin in only 6 of 15 cells each, the calibrations in 13 of 15, so eleven of twelve paired tests have too few pairs. Where admissible, the calibrations cost 1.4-1.7 % above the oracle, the hybrid 19-43 %. The hybrid has the smallest rollout error at 4 and 8 runs yet is admissible least often: the mean error does not decide suitability for control. With Befund 124 the picture is the same in all four studies of the line: calibrate first, then bias, only then learn. The line is closed until the real structural deviation of the plant is known.

**Throughput as a manipulated variable: load following of the granulator (Befund 126; synthetic truth, day-ahead prices, placeholders).** A two-level price rule saves 2.07 % of the cost per kg at the held moisture limit against constant throughput; an exact schedule gains the same (2.06 %), an economic MPC 2.88 %, a perfect preview 3.89 %. The MPC differs from the rule by its smaller margin, not by its schedule, so a price rule suffices and reinforcement learning is not justified (reading T1). The gain exists only with an electric heater (none with gas), is below 2 % in some months, and the negative control at a constant price is not clean. The wide throughput band waits for the application partner's answers on turn-down and product change.

**Learned prediction of optimised transient set points for load following (Befund 127; synthetic twin with perfect physics, placeholders).** With a learned model the law of the schedule costs 2.98 % (GRU in the loop) to 7.07 % (GRU map without feedback) more per kg than with the known model, 3.87 % with inline moisture feedback; no learned arm is within 2 % of the twin and none reaches constant throughput with the true steady optimum (load following gains 2.07 % with the known model). The gap is the safety margin the learned model needs, more data beyond 16 runs do not close it, and networks that output the commands directly do not beat a fixed set point (reading U3 in every family). The margins reported are optimistic: on test days no arm holds its margin in all seeds.

**Stationary Dyssol flowsheets as a data source (Befund 128; stored values of a delivery varied in a local box).** A quadratic regression reaches the thresholds (95th percentile 1 K on the exhaust temperature, 1 % on the fuel) from 32 Dyssol runs for one line and 128 for two lines, an MLP from 64 and 256, a linear regression never (reading D2); the data need follows the number of coefficients. Dyssol and a Python rebuild agree to rounding at all 2560 points. The result is for closed formulas and says nothing about dynamic Dyssol models; the chain (design of experiments, run, control, fit, reading) carries over.

**Order dependence of the steady-state optimiser (Befund 129; synthetic truth, placeholders).** The steady optimum of a query depends on what the solver solved before (warm start, rounded cache). Of 94211 queries the warm start is worse than a cold multi-start in 1.82 %, a single cold start in 1.58 %; eight starts are reliable. No key number of Befund 105, 126 or the learned-set-point study changes by more than 10 % when the dependence is removed (largest change 3.78 %; reading O0), but two margins move (R1 0.005859 instead of 0.006641, C2 0.007812 instead of 0.007422). A switch `cold_starts` (default off) removes the dependence; new studies set it to 8. The controllers with a dynamic optimiser were not recomputed.

**Partner sweep sheet of 2026-11-24 and the cost of the medium flow (Befund 130; model against model, placeholders).** The rebuild of the stationary Dyssol units meets the delivered sweep of the medium flow in 91 of 128 values within rounding and 116 within one unit of the last decimal (our own Dyssol runs agree with the rebuild; the deviations lie between the sheet and Dyssol), and the sheet is not a test set for the surrogates of Befund 128. With ideal exchangers the cost of fuel plus pump electricity has no interior optimum of the medium flow up to 15 000 kg/h; a reliable optimum needs an exchanger model with a finite area.

**Dyssol flowsheet with the fresh-gas state as an input (Befund 131; model against model, placeholders).** With the fresh-gas state and the full range of the medium flow as inputs a surrogate of the one-line flowsheet needs an MLP and 128 to 256 Dyssol runs, the quadratic regression does not reach the thresholds up to 512 runs (the cause is the range of the medium flow, descriptively; the rule of thumb of Befund 128 holds only in its box), and the partner sheet is met at 8 of its 11 points.

**Process 1 of the partner sweep sheet against plant A (Befund 132; model against measurement on eight segments of two days).** At the measured inputs the Dyssol dryer unit is not over-saturated at any segment, its outlet lies 5.05 to 5.77 K above the measured exhaust (no validation: the unmeasured solid fraction dominates), and of the inputs of process 1 the solid fraction alone removes its over-saturation.

**The six heat-recovery cases at the plant inputs of the partner deliveries (Befund 133; model against model, placeholders).** At the plant inputs case 2, not case 1, is the best case at all nine admissible points (delivered units and all three modes of the rebuild), the worded rule of Befund 121 is wrong there, and exchanging the sizes of the two lines alone turns the order; with both circuits at the same small flow the two cases tie in the physical modes.

**Cases 1 and 2 over the size ratio of the two lines (Befund 134; model against model, placeholders).** The generalised rule of Befund 133 (the warmer exhaust to the larger sink) does not hold when the size ratio varies (right at 0.80 of the points, 0.61 where it crosses); computing both cases with a closed-form balance costs 0.17 % of the saving on average, and without a calculation case 1 is the better default.

**Dynamic Dyssol runs as a data source (Befund 135; probe on the stock units, descriptive, placeholders).** The chain from excitation plan to fixed grid runs (2 h of process time in about 1.5 min, 64 runs in about 31 min with eight processes); steps of the gas flow need ramps, and the grid error of 25 s is to be named as a lower bound next to the model errors.

**Learning curves on dynamic Dyssol data (Befund 136; stock unit, no process statement).** On the product moisture over 900 s the LSTM meets the threshold from 16 training runs (the GRU from 8, without a resolved advantage over ARX there), about 15 times better than ARX, which and persistence never meet it; the data need is 16 training plus 16 validation runs, with the threshold as a setting and the networks not trained out.

**Spray granulator unit of Dyssol as a data source (Befund 137; probe on the stock unit, descriptive, programme not complete).** The chain works for the unit, but its solver is stable only in a narrow window of its tolerances, over 2 h the particle size is an integrator of the spray rate, and the moisture is no learning target while the equilibrium moisture is a constant; long runs and the steady state against the throughput are open.

**RL arm of the dynamic headroom problem (Befund 138; model against model, placeholder rate of 0.5 K/s).** SAC and TD3 keep the moisture limit in all five seeds but use more energy than the quasi-stationary set-point optimisation at the held constraint (median -1.69 % and -2.44 %, resolved), reaching 46 to 81 % of its saving (not to be multiplied with the 8.93 % of Befund 105); the RL line stays closed, no follow-up study.

**xLSTM, Mamba and Transformer on dynamic Dyssol data (Befund 139; extension of Befund 136, stock unit, no process statement).** Under the protocol of Befund 94 (sizes not matched, cap of 200 epochs, not trained out) none of the three reaches the threshold of the product moisture with up to 64 training runs, where GRU and LSTM do from 8 and 16 runs; this is read as worse in this configuration under this budget, not as a property of the architecture.

**Calibration and transfer on the Dyssol spray granulator (Befund 140; rehearsal on a placeholder, a lower bound for the laboratory).** With the three constants calibrated on the size samples alone one plant run suffices in all twelve cells and the hybrid with a learned residual beats the fine-tuned network; the first reading (calibration with the weighting of the design) is superseded.

**Classifying discharge of the Dyssol spray granulator (Befund 141; descriptive probe on a placeholder, stock unit).** Within 16 h of process time at 1.35 and 1.8 kg/h no steady size distribution sets in: after a filling phase of 6 to 8 h the bed d50 keeps rising by 13 to 16 um/h, about 2 %/h at the end, and four of six attempts of the unit stood still; the stock units are exhausted for this question, further work follows on the model of TUHH-A (`docs/60_dyssol_sprgran_classify_probe.md`).

**One-step bandit (Befund 93, follow-up of Befund 68).** A residual action and a separated
moisture cost lift SAC from a negative to a clearly positive closed-regret fraction, but no cell
meets the feasibility gate; RL stays a diagnostic finding. **Citation rule:** the median 0.91 of
the cell `ressep` lies above the reachable admissible ceiling 0.82 of the residual box, so it is
carried by infeasible points and is not to be quoted as a performance figure.

**Margin needed by the RL policy (Befund 96, addendum to Befund 93).** RL needs a margin of 5 m
(m = the margin of the earlier cells) to be feasible against the true quality limit in all five
seeds: 6.9 % extra energy over the optimiser with margin m (median, range 6.3-8.1 %), of which
6.5 points are the margin itself (the optimiser pays it too) and 0.4 points the policy. The gate is
met only by the strict pre-registered reading and only at the 25 grid contexts; quality limit,
lower gas-velocity bound and penalty weight are placeholders.

**Inference cost (Befund 97).** On an idle machine, one thread: a prediction of one window by a network of
the eight architectures takes 4.8 ms (GRU) to 31.6 ms (Transformer); the hybrid of study A is dominated (98.8 %) by the
simulator channel it needs ahead of the prediction (about 253 ms of 256 ms per prediction).

## Installation

One virtual environment with every extra of `pyproject.toml`:

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[torch,sklearn,plant-data,train,rl,api,dev]"
python -c "import twinlink_ml; print(twinlink_ml.__file__)"   # must point to this repo's src/
```

The grey-box simulator, the heat network and the partner-model rebuilds need only NumPy and
SciPy; PyTorch is needed for the sequence models, `gymnasium` / `stable-baselines3` for RL.

```bash
pytest                      # full suite takes a long time (tens of minutes)
ruff check . && ruff format --check .
```

In a git worktree, start every run with `tools/run_here.sh <python args>` so that the worktree
loads its own code; never run `pip install -e .` from a worktree.

## A first look

```python
from twinlink_ml.simulation import GreyBoxFluidBedGranulator, load_process_config

config = load_process_config("conf/process/greybox_gab_placeholder.yaml")
simulator = GreyBoxFluidBedGranulator(config)
trajectory = simulator.rollout(actions, disturbances, seed=0)   # (batch, time, channel)
```

New studies generate their data with `DataSpec.new_study(...)` (preset version 2: planned
future set points, own disturbance process for the solid fraction, per-run cap of the gas
velocity). The plain `DataSpec` defaults reproduce old data only.

The scripts in `scripts/` are the entry points of the studies (`report_*`, `analyze_*`,
`probe_*`, `run_*`). Each artifact records the git commit, the dirty flag, the config
fingerprint and where the code was loaded from. Long runs (hours) belong on a local machine and
are resumable with `--resume`.

## Working rules (short version, details in `CLAUDE.md`)

- **Run-level splits, never window-level.** Learning curves are the primary result, 3-5 seeds,
  median and range. Baselines come before any architecture comparison.
- **Always name the test set** (excited vs. constant-run holdout). Rank claims only after
  checking against the resolution limit (paired resolution over seeds).
- Commit scripts before running them; clean working tree before any run that writes artifacts;
  never overwrite an artifact.
- Lab-book entries are append-only; corrections are dated addenda.
- If a finding changes existing results, report first, fix after confirmation.

## Confidentiality

Partner companies, their customers' products and third-party persons are never named in the
repository; established pseudonyms are used (application partner, consortium coordinator,
software integration partner, associated partner). `tests/test_denylist.py` checks tracked files
against a local denylist before a commit is trusted. Workbooks and raw plant data stay in the
git-ignored `local/` directory (see `local.example`).

## Caveats

- Most process parameters are placeholders (`provenance.status: placeholder`; the loader warns).
  Treat absolute energy and CO2 numbers as relative.
- The simulator is a laboratory-scale model; statements about the partner's plant scale are
  extrapolations and are labelled as such.
- Results marked *suspended*, *withdrawn* or *provisional* in the lab book are not to be cited
  until the entry that supersedes them says so.

## Further reading

[`docs/01_projektsteckbrief.md`](docs/01_projektsteckbrief.md) (project outline),
[`docs/02_prozess_setup.md`](docs/02_prozess_setup.md) (process set-up and open questions to the
partner), [`docs/04_stand_ap1.md`](docs/04_stand_ap1.md) (lab book),
[`docs/08_synthese_m2.md`](docs/08_synthese_m2.md) (synthesis, version 6 of 2026-11-24 with Befunde up to 129; version 5f under the git tag `docs08-v5f`),
[`docs/11_partner_model_v4.md`](docs/11_partner_model_v4.md) (partner model and heat recovery),
[`CONTRIBUTING.md`](CONTRIBUTING.md).
