# 58 -- xLSTM, Mamba and Transformer on the learning curves of the Dyssol dryer

Status: **results; pre-registered reading E-** (section 15): under the protocol of Befund 94
(network sizes not matched, cap of 200 epochs, fits not trained out) none of the three networks
reaches the threshold of the product moisture with up to 64 training runs; the limit of this
statement is section 13. The reading was accepted by the project lead on 2026-12-16 (section 21).
Sections 1 to 8 were committed BEFORE any run of this study (c6fa316:
dry run, probe and main run came after it) and are unchanged. The results below section 8 take
their numbers only from the artifacts named there; numbers from local logs and records are
labelled as local. Branch `dyssol-dynamic-lc-arch` (from `master` d829fa9), worktree
`C:/twinlink_work/dynlc-arch`. Merged into `master` on 2026-12-16 as document 58 and Befund 139. Task of the project lead (2026-12-15): add xLSTM, Mamba and the Transformer to the
learning curves on dynamic Dyssol data, the dryer first, the spray granulator later.

Code: `src/twinlink_ml/dyssol_dynamic/learning_curve.py` (networks and reading of the extension
added, nothing of Befund 136 changed), `scripts/run_dyssol_dynamic_lc.py` (`--networks`, `--arms`;
defaults those of Befund 136), `scripts/analyze_dyssol_dynamic_lc.py` (the evaluation takes the
methods and families as arguments; defaults those of Befund 136),
`scripts/analyze_dyssol_dynamic_lc_arch.py` (new),
`scripts/collect_dyssol_dynamic_lc_single_worker.py` (new, after the main run: single-worker
training times, section 18.2), tests `tests/test_dyssol_dynamic_lc.py`. No change of a default, a
config, a threshold or an existing artifact; no Dyssol run.

Artifacts (all `git/dirty` False): `dyssol_dynamic_lc_arch_v1_training` (written at c6fa316),
`dyssol_dynamic_lc_arch_v1_timing` (9c325dd), `dyssol_dynamic_lc_arch_v1_analysis` (1103337),
`dyssol_dynamic_lc_arch_v1_timing_ref` (30cdd8c), `dyssol_dynamic_lc_arch_v1_single_worker`
(4fb87b7); read, unchanged: `dyssol_dynamic_lc_v1_training`, `_v1_analysis`, `_v1_timing`,
`dyssol_dynamic_lc_precheck_v1` and the data stage of Befund 136.

## 1. Occasion and scope

Befund 136 (docs/55) applied the methodology of AP 1 to data of the Dyssol stock unit
"Fluidized bed dryer" with two networks, the composite GRU and LSTM. The other three
architectures of the comparison on the grey-box model (Befund 94; docs/08, section on the
architecture comparison) have not seen Dyssol data. This study trains them on the data of Befund
136 and reads their learning curves next to those of GRU and LSTM. Nothing else is varied.

**Every statement holds for the tool chain and for the amount of data, not for a real process**
(docs/55, section 1: invented design, example material properties, `X_eq` a constant without a
source, liquid with the solids feed and no spray), **and for the untuned configuration of Befund
94** (section 3): the Transformer and Mamba are small by design there, and no hyperparameter is
adapted to the Dyssol data. A network that falls behind here is this configuration falling
behind, not the architecture.

## 2. What is taken from Befund 136, unchanged

| | |
|---|---|
| Data | the packed 1-s grid of the data stage of Befund 136 (`dyssol_dynamic_lc_data_v1`, 104 runs of 2 h; the digest of the file is checked against the data artifact at every load); no new Dyssol run |
| Pools | 64 training runs, 16 validation runs, excited test set of 16 runs, constant-run test set of 8 runs (`conf/dyssol_dynamic/dyssol_dynamic_lc.yaml`) |
| Grid and windows | 25 s, start-up of 1800 s discarded, history 32, horizon 36 (900 s), stride 8; future inputs as planned (`DataSpec.new_study`, preset version 2) |
| Learning curve | N = 1, 2, 4, 8, 16, 32, 64 training runs, nested; seeds 1 to 5; a seed permutes the training pool and initialises the networks, as in Befund 136 (the permutation of a seed is the same for every method) |
| Training | at most 200 epochs, early stopping with patience 20 on the validation pool (arm V) |
| Numbers | per cell and test set `rmse_run_median_physical` at h = 1, h = 36 and over the whole run; per (method, N) median and range over the seeds |
| Thresholds | `reading.thresholds` of the YAML (a tenth of the median within-run standard deviation on the excited test set), fixed by the pre-check of Befund 136 |
| N\*, reproduction noise, feasibility, families | the rules of docs/55, sections 7 and 8, computed by the same function |

The cells of GRU, LSTM, ARX and persistence are **not** computed again: they are read from
`artifacts/runs/dyssol_dynamic_lc_v1_training.json.gz`.

## 3. What is added

**Networks.** The composite xLSTM, Mamba and Transformer (one network per target, Befund 26)
with the capacity defaults of Befund 94 (`models/composite.py`, the configuration of
`scripts/run_arch_learning_curve_worker.py`):

| Network | Core | Hidden size | Other |
|---|---|---|---|
| xLSTM | mLSTM-only (`models/xlstm.py`), no sLSTM block | 64 | one layer |
| Mamba | selective state-space recurrence in plain PyTorch (`models/mamba.py`) | 16 | state size 16, one layer |
| Transformer | encoder (`torch_sequence._build_transformer_network`) | 16 | two heads, one layer |

Optimiser, batch size, gradient clip, rollout loss and the cap of 200 epochs are the defaults of
`TorchSequenceConfig`, as for GRU and LSTM. `learning_curve.network_config` returns the
configuration of a network; a test compares it with the factories of `composite.py` and checks
that GRU and LSTM cells are built as in Befund 136. The numbers of parameters on the Dyssol data
are reported with the results (they are in the cell records).

**Arms.** V (the arm of the reading) and R (arm V with every target multiplied by
`1 + 1e-12 u`: the reproduction noise of the medians, needed for the range of N\*). **Arm F is
not trained** for the new networks: in Befund 136 it was descriptive and gave the same N\*
(docs/55, section 18). Decision taken without asking, see section 8.

**Cells.** 3 networks x 2 arms x 7 N x 5 seeds = 210 network cells, and the 70 baseline cells
(persistence, ARX) once more as the identity gate of section 4: 280 cells.

## 4. Two checks before any reading

1. **Identity gate.** Persistence and ARX are deterministic. Every baseline cell of this study
   must give the metrics of the same cell of Befund 136 with a relative deviation of at most
   1e-9 (timings excluded), with the same training runs, scaler digest, fingerprints and number
   of windows. The gate shows that the new cells stand on the data, the splits, the scalers and
   the evaluator of the cells they are paired with. It is evaluated first on the baseline cells
   of the dry run (they do not depend on the number of epochs): **a failing gate stops the study
   before the main run** and is reported to the project lead. It is evaluated again on the main
   run by the analysis.
2. **Reproduction check.** The evaluation of this study, restricted to the methods of Befund
   136, must give the curves (relative 1e-12), the N\*, the feasibility counts, the reproduction
   noise, the families GRU against ARX, LSTM against ARX and GRU against LSTM, and the codes of
   the two networks as they are stored in `dyssol_dynamic_lc_v1_analysis.json`.

If one of the checks fails, the analysis writes no reading.

## 5. Families

Paired over the seeds (`evaluation/paired_resolution`), Holm over the seven N of a family; a
family is one pair of methods, one target, one test set and one number, as in Befund 136. A rank
is claimed only where the uncorrected test is resolved and the Holm-adjusted p value is below
0.05; the test on the logarithms of the errors (`verdict_log`) is reported next to it and is
descriptive.

* every new network against ARX and against persistence;
* every new network against the GRU and against the LSTM of Befund 136 (arm V);
* the three pairs of new networks.

There is no correction across families. The reading of section 6 uses six of them (three
networks against two references) on one target, one test set and one number.

## 6. Pre-registered reading

On the **product moisture, arm V, excited test set, h = 36**, as the reading of Befund 136. The
question is that of the learning curve: does one of the three architectures reach the threshold
with no more Dyssol runs than the networks of Befund 136, and is it resolved better than they
are? The mark is 16 training runs, the N\* of the LSTM and the `early` of the reading of Befund
136.

Per new network:

* **data need** -- `within`: the upper end of its N\* is at or below 16; `within/beyond`: only
  the lower end is (not separable within the reproduction noise); `beyond`: its N\* lies above
  16 or it has none up to 64 runs;
* **rank against GRU and LSTM** (the two families of the network, any of the seven N) --
  `ahead`: better than each of the two at one N or more and worse than neither at any N;
  `partly ahead`: better than one of them somewhere, worse than neither; `behind`: worse than
  one of them at one N or more, better than neither; `mixed`: better somewhere and worse
  somewhere; `not distinguishable`: no resolved verdict.

The reading:

* **E+** -- a new network is `within` and `ahead`: a resolved gain over both networks of Befund
  136 at no larger data need.
* **E0** -- a new network is `within`, none of those is `ahead`: the threshold is reached with
  the data need of Befund 136, without a resolved gain over both networks.
* **E0/E-** -- no new network is `within`, one is `within/beyond`.
* **E-** -- every new network is `beyond`: on these data and in this configuration the three
  architectures need more runs than GRU and LSTM or do not reach the threshold up to 64 runs.

Reported next to it, per new network: its code by the rule of Befund 136 (`L0` ... `L2`, which
includes the test against ARX at its N\*), and the feasibility (seeds of five at or below the
threshold per N) before any comparison of errors.

**Without a reading:** the other three targets, the constant-run test set, the one-step error
and the rollout over the whole run, the comparisons against persistence and among the new
networks, epochs, training time and inference time.

Implementation: `learning_curve.extension_reading`, called by
`scripts/analyze_dyssol_dynamic_lc_arch.py`; `tests/test_dyssol_dynamic_lc.py` names every
outcome.

## 7. Stages and compute rules

1. Full suite on the commit of the main run, detached, before the main run.
2. **Dry run** of all 280 cells with one epoch (`--dry-run`; output stays in the runs folder
   `C:/twinlink_runs/dyssol-dynamic-lc-arch/`). Then the identity gate on its baseline cells.
3. **Probe** (`--probe`): the six largest cells (N = 64, seed 1, three networks, two arms) with
   the full settings in one worker, one thread: time and peak working set per worker. The number
   of workers is at most 8 (physical cores) and such that workers x peak stays below 80 % of the
   memory. The wall-clock time of the main run is projected from the probe and the training
   times of Befund 136 and reported before the start. **A projection above 10 h is put to the
   project lead before the main run is started** (rule set here; the task names no budget).
4. **Main run**, detached from the session, cells saved one by one, resumable (`--resume`);
   artifact `artifacts/runs/dyssol_dynamic_lc_arch_v1_training.json.gz`.
5. **Analysis**: `artifacts/runs/dyssol_dynamic_lc_arch_v1_analysis.json`.
6. **Inference time** of the three networks on an idle machine with one thread, as in Befund
   136 (`--stage timing --networks xlstm,mamba,transformer`):
   `artifacts/runs/dyssol_dynamic_lc_arch_v1_timing.json`. Descriptive.

Scripts are committed before they run; the tree is clean at every run that writes an artifact;
ruff and the denylist test before every commit, artifact commits included.

## 8. Disclosure and decisions taken without asking

**Known before this study.** The results of Befund 136 on both test sets (GRU N\* = 8, LSTM
N\* = 16 on the product moisture, ARX and persistence without an N\*; docs/55, sections 13 and
14); the test sets have therefore been used once. On the grey-box model the three architectures
were worse than the LSTM in most cells of the untuned protocol and never better (docs/08,
section on the architecture comparison). The configuration of the three networks is that of
Befund 94 and was fixed before any Dyssol data existed; nothing is chosen after a look at the
test sets of this study. The fits of GRU and LSTM were not trained out at the cap of 200 epochs
(docs/55, section 20, caveat 7); the same cap applies here and the epochs run are reported.

**Decisions taken without asking** (the task was "add them, the dryer first"; to be confirmed
or changed by the project lead):

1. The configuration of Befund 94, untuned, including the small Transformer and Mamba (hidden
   size 16). No capacity-matched variant.
2. Arms V and R only; no arm F.
3. All four targets are trained, as in Befund 136 (the reading uses the product moisture only).
4. The mark of the reading is 16 runs and the classes are those of section 6.
5. The cells of Befund 136 are reused, not recomputed; the baselines are recomputed as the
   identity gate.
6. The rule of 10 h in section 7.
7. No new Dyssol run and no change of the start-up, the stride or the thresholds.

## 9. Decisions of the project lead (2026-12-15, during the main run)

1. **Section 8 is confirmed, all seven decisions:** the configuration of Befund 94, arms V and
   R, the mark of 16 runs, the reuse of the cells of Befund 136 (first message); all four
   targets, the rule of 10 h, no new Dyssol run and no change of the start-up, the stride or the
   thresholds (confirmed explicitly in a second message of the same day).
2. **Limit of the statements, to be stated explicitly:** the parameters of the five networks in
   one table; every statement holds "under the protocol of Befund 94 (network sizes not matched,
   cap of 200 epochs, not trained out)"; a lead of GRU or LSTM that is not resolved is NOT read
   as an inferiority of the architecture (section 13).
3. **Compute time:** comparisons between networks only from measurements alone in one worker;
   times of the main run under load are reported, not compared. Because the probe of Befund 136
   was not taken under the conditions of the probe here (day, commit, interpreter, build of the
   operating system), **GRU and LSTM are re-measured** after the chain: alone in one worker, on
   the commit and with the interpreter of the main run, the same cell (64 runs, seed 1), each
   twice in a row so that the spread of a repetition is visible, no other load meanwhile (no
   suite). The ratios of the table come from these measurements and arm V. The two probe cells
   of arm R that ran next to the suite are reported, not used (section 18).
4. **The caveats of Befund 136 on the target are taken over**, in particular how close the
   product moisture of the dryer lies to the constant equilibrium moisture (section 19).
5. Report for the merge after that; nothing is merged or pushed by this session.

## 10. Suite, dry run and identity gate (before the main run)

Full suite on the commit of the main run (c6fa316), started detached: 1946 passed, 6 skipped,
1 deselected (the one test that starts DyssolC, rule of the project lead of 2026-12-02); log
local.

Dry run of all 280 cells with one epoch, eight workers (local record
`C:/twinlink_runs/dyssol-dynamic-lc-arch/dyssol_dynamic_lc_arch_training_dry1/`, written at
c6fa316, `git/dirty` False): no cell failed, 191 s of wall time, largest peak working set of a
worker 1023 MB. Data digest, source fingerprint, start-up, number of steps, spec, sizes, seeds,
thresholds and patience equal those of the training artifact of Befund 136.

**Identity gate on the baseline cells of the dry run: passed.** 70 cells, 15 680 values, largest
relative deviation 0 (the numbers are identical, not only within 1e-9); training runs, scaler
digests, fingerprints and numbers of windows equal (log local).

## 11. Probe and projection (before the main run)

Probe (local record `.../dyssol_dynamic_lc_arch_training_probe1/`, c6fa316, `git/dirty` False;
its times are in `dyssol_dynamic_lc_arch_v1_single_worker`): the six largest cells (N = 64,
seed 1) with the full settings, one worker, one thread, one after another. The first two cells
(Mamba and Transformer of arm R) ran next to the full suite; they are 9 to 10 % slower than
their twins of arm V.

| Cell (N = 64, seed 1) | Wall time, s | Epochs run: product moisture, product temperature, exhaust temperature, exhaust humidity (cap 200) |
|---|---|---|
| xLSTM, arm V / arm R | 907 / 923 | 182, 200, 200, 200 |
| Mamba, arm V / arm R | 331 / 364 | 97, 145, 200, 200 |
| Transformer, arm V / arm R | 1926 / 2100 | 162, 200, 200, 200 |

Largest peak working set of the worker 1055 MB; eight workers need 8.4 GB of 31.9 GB (limit of
80 %: 25.5 GB; local).

Projection by the rule of section 7 (local): wall time of a probe cell x 2.01 (a largest cell in
the main run of Befund 136 with eight workers against the same cell alone in its probe; the
largest of six ratios, 1.54 to 2.01) x 14.96 (all 35 cells of a method and arm against its cell
at N = 64, seed 1, in Befund 136; the largest of four ratios, 11.5 to 15.0): 54.7 CPU-h, **6.8 h
of wall time with eight workers**. Below the 10 h of section 7: the main run was started with
eight workers on c6fa316 at 11:12 on 2026-12-15 (chain log, local).

## 12. Main run and the two checks

`artifacts/runs/dyssol_dynamic_lc_arch_v1_training.json.gz` (written at c6fa316, `git/dirty`
False): 280 cells, none failed, 18 572 s of wall time with eight workers (5.16 h; projected
6.8 h), sum over the cells 41.0 CPU-h (projected 54.7), largest cell 3948 s, largest peak working
set of a worker 1029 MB. The detached chain committed the artifacts between its stages: training
(9c325dd), inference timing `dyssol_dynamic_lc_arch_v1_timing` (written at 9c325dd, right after
the training stage), analysis `dyssol_dynamic_lc_arch_v1_analysis` (written at 1103337). The
evaluation holds 420 cells: the 70 baseline cells, GRU and LSTM of Befund 136 in the arms V and
R (140), the three new networks in V and R (210).

**Identity gate on the main run: passed.** 70 baseline cells, 15 680 values, largest relative
deviation from the cells of Befund 136: 0.

**Reproduction check: passed.** Restricted to the methods of Befund 136 the evaluation gives the
stored curves (tolerance 1e-12), N\*, feasibility counts, reproduction noise, the three families
and the codes (GRU `LA`, LSTM `L0`, reading L0) without a mismatch.

Side results of the probes (local records, not a check of the design): the six probe cells equal
their cells of the main run in every metric (relative deviation 0); the four re-measured cells of
GRU and LSTM of section 18.2 equal the cells of Befund 136 in every metric (224 metrics each,
relative deviation 0) although commit, interpreter and build of the operating system differ.

Every N of arm V is N training runs plus 16 validation runs. A run contributes 5400 s (217
steps, 19 windows).

Full suite on the commit of the results (a5d35e2: document, lab-book entry, tests and all
artifacts of this study), started detached after the re-measurement and the second timing run:
1948 passed, 6 skipped, 1 deselected (the test of section 10); log local.

## 13. Limit of the statements (addition of the project lead, 2026-12-15)

Every statement of this study on the five networks holds **under the protocol of Befund 94:
network sizes not matched, cap of 200 epochs, fits not trained out.**

| Network | Model (record of the training artifacts) | Hidden size | Parameters (four sub-networks) | Relative to the GRU |
|---|---|---|---|---|
| GRU (Befund 136) | `composite_gru_h64_l1` | 64 | 54 020 | 1 |
| LSTM (Befund 136) | `composite_lstm_h64_l1` | 64 | 71 940 | 1.33 |
| xLSTM | `composite_xlstm_h64_l1` | 64 | 7 436 | 0.138 |
| Mamba | `composite_mamba_h16_l1` | 16 | 9 812 | 0.182 |
| Transformer | `composite_transformer_h16_l1` | 16 | 31 108 | 0.576 |

The LSTM has 9.7 times the parameters of the xLSTM. No hyperparameter is adapted to the Dyssol
data, and no network is trained out. Fits that end at the cap of 200 epochs in arm V (a fit is
one target of one cell: 35 cells x 4 targets = 140 fits per network; `training/epochs_run/...`
of the cells in the two training artifacts):

| Network | All targets | Product moisture | Product moisture at N = 64 |
|---|---|---|---|
| GRU (Befund 136) | 93 of 140 (66 %) | 19 of 35 | 3 of 5 |
| LSTM (Befund 136) | 80 of 140 (57 %) | 10 of 35 | 0 of 5 |
| xLSTM | 38 of 140 (27 %) | 7 of 35 | 3 of 5 |
| Mamba | 72 of 140 (51 %) | 8 of 35 | 2 of 5 |
| Transformer | 105 of 140 (75 %) | 18 of 35 | 2 of 5 |

The classes of section 6 stay as pre-registered. Their wording is bound as follows:

* A lead of GRU or LSTM over a new network that is **not resolved is NOT read as an inferiority
  of the architecture.**
* A resolved lead is read as **"worse in this configuration under this budget"**, not as a
  property of the architecture: neither the size nor the number of epochs is matched, and the
  budget binds (three of four Transformer fits end at the cap, half of the Mamba fits).
* The study cannot separate size, epoch budget, untuned hyperparameters and architecture; it
  varies none of them.

## 14. Product moisture, excited test set, h = 36 (the reading)

Threshold 0.000136 kg/kg. Median over the five seeds, range in brackets [kg/kg]; the rows of
persistence, ARX, GRU and LSTM are those of Befund 136 (docs/55, section 13):

| Method | N = 1 | N = 2 | N = 4 | N = 8 | N = 16 | N = 32 | N = 64 |
|---|---|---|---|---|---|---|---|
| persistence | 0.00125 (0.0013 to 0.0013) | 0.00125 (0.0013 to 0.0013) | 0.00125 (0.0013 to 0.0013) | 0.00125 (0.0013 to 0.0013) | 0.00125 (0.0013 to 0.0013) | 0.00125 (0.0013 to 0.0013) | 0.00125 (0.0013 to 0.0013) |
| ARX | 0.0212 (0.0019 to 9.8e+17) | 0.00461 (0.0012 to 0.0085) | 0.00198 (0.0012 to 0.012) | 0.00128 (0.00083 to 0.0035) | 0.000903 (0.00076 to 0.0016) | 0.001 (0.00095 to 0.0011) | 0.000987 (0.00099 to 0.00099) |
| GRU (Befund 136) | 0.000585 (0.00032 to 0.0012) | 0.000258 (0.00016 to 0.00092) | 0.000217 (0.00012 to 0.001) | 0.000117 (9e-05 to 0.00014) | 9.29e-05 (8.9e-05 to 0.00013) | 6.96e-05 (6.7e-05 to 0.00011) | 6.74e-05 (6e-05 to 6.9e-05) |
| LSTM (Befund 136) | 0.000478 (0.00046 to 0.0013) | 0.000261 (0.00024 to 0.00078) | 0.000214 (0.00019 to 0.00097) | 0.000148 (0.00012 to 0.00022) | 9.32e-05 (8.4e-05 to 0.00014) | 7.35e-05 (6.5e-05 to 9.1e-05) | 7.26e-05 (7.2e-05 to 8.4e-05) |
| xLSTM | 0.00132 (0.00079 to 0.0015) | 0.0011 (0.00079 to 0.0014) | 0.00112 (0.00086 to 0.0013) | 0.000735 (0.00039 to 0.00093) | 0.000525 (0.00024 to 0.00071) | 0.000257 (0.00018 to 0.00061) | 0.000161 (0.00013 to 0.00025) |
| Mamba | 0.00125 (0.00044 to 0.0015) | 0.000707 (0.00052 to 0.0011) | 0.000854 (0.00055 to 0.001) | 0.000635 (0.00052 to 0.001) | 0.000508 (0.00042 to 0.00055) | 0.000479 (0.0004 to 0.00053) | 0.00043 (0.00035 to 0.00049) |
| Transformer | 0.000698 (0.00049 to 0.0012) | 0.000523 (0.00043 to 0.0007) | 0.000376 (0.00029 to 0.00054) | 0.00027 (0.00019 to 0.00033) | 0.000193 (0.00018 to 0.00023) | 0.000188 (0.00015 to 0.00022) | 0.000143 (0.00012 to 0.00016) |

**Feasibility first** -- seeds (of five) at or below the threshold, and N\*:

| Method | N = 1 | N = 2 | N = 4 | N = 8 | N = 16 | N = 32 | N = 64 | N\* |
|---|---|---|---|---|---|---|---|---|
| persistence | 0 | 0 | 0 | 0 | 0 | 0 | 0 | none |
| ARX | 0 | 0 | 0 | 0 | 0 | 0 | 0 | none |
| GRU (Befund 136) | 0 | 0 | 1 | 4 | 5 | 5 | 5 | 8 |
| LSTM (Befund 136) | 0 | 0 | 0 | 1 | 4 | 5 | 5 | 16 |
| xLSTM | 0 | 0 | 0 | 0 | 0 | 0 | 1 | none |
| Mamba | 0 | 0 | 0 | 0 | 0 | 0 | 0 | none |
| Transformer | 0 | 0 | 0 | 0 | 0 | 0 | 1 | none |

* **No new network has an N\* up to 64 runs.** At 64 runs the medians are 1.05 (Transformer),
  1.18 (xLSTM) and 3.16 times the threshold (Mamba); one seed of five is below the threshold for
  the Transformer and for the xLSTM, none for Mamba. GRU and LSTM of Befund 136 are at 0.49 and
  0.53 of the threshold there.
* The curves of the Transformer and of the xLSTM still fall at 64 runs (Transformer 0.000188 to
  0.000143 kg/kg from 32 to 64 runs, xLSTM 0.000257 to 0.000161); the curve of Mamba is nearly
  flat from 16 runs on (0.000508, 0.000479, 0.00043 kg/kg).
* At 64 runs the new networks are at 2.1 (Transformer), 2.4 (xLSTM) and 6.4 times (Mamba) the
  error of the GRU, and at 0.145, 0.163 and 0.436 of the error of ARX.
* **Reproduction noise:** with targets that differ by a relative 1e-12 (arm R) the medians of
  Mamba move by less than 1e-10 kg/kg, those of the Transformer by up to 1.7e-05 kg/kg (32 runs,
  0.12 of the threshold) and **those of the xLSTM by up to 7.6e-05 kg/kg (16 runs, 0.56 of the
  threshold)**; the largest value of Befund 136 was 9.9e-06 kg/kg (LSTM, 16 runs). No median of
  a new network lies within its noise of the threshold on this target: "none" is a single
  statement for each of the three (both ends of the range of N\* are none).

**Rank claims** (paired over the seeds, Holm over the seven N of a family; verdict of the
candidate; in brackets the uncorrected and the Holm-adjusted p value, the number of seeds in
which the candidate has the lower error, and the descriptive verdict on the logarithms). The
first six families are those of the reading:

| Family | N = 1 | N = 2 | N = 4 | N = 8 | N = 16 | N = 32 | N = 64 |
|---|---|---|---|---|---|---|---|
| xLSTM against GRU | unresolved (p 0.0212, Holm 0.0672; 0/5; log: unresolved) | worse (p 0.00394, Holm 0.0276; 0/5; log: worse) | unresolved (p 0.0281, Holm 0.0672; 0/5; log: unresolved) | worse (p 0.00461, Holm 0.0276; 0/5; log: worse) | unresolved (p 0.0168, Holm 0.0672; 0/5; log: worse) | unresolved (p 0.023, Holm 0.0672; 0/5; log: worse) | worse (p 0.00588, Holm 0.0294; 0/5; log: worse) |
| xLSTM against LSTM | unresolved (p 0.0341, Holm 0.0701; 0/5; log: unresolved) | worse (p 0.00406, Holm 0.0284; 0/5; log: worse) | unresolved (p 0.0234, Holm 0.0701; 0/5; log: unresolved) | worse (p 0.00493, Holm 0.0296; 0/5; log: worse) | unresolved (p 0.0166, Holm 0.0664; 0/5; log: worse) | unresolved (p 0.029, Holm 0.0701; 0/5; log: worse) | worse (p 0.00692, Holm 0.0346; 0/5; log: worse) |
| Mamba against GRU | unresolved (p 0.0385, Holm 0.0772; 0/5; log: unresolved) | unresolved (p 0.0257, Holm 0.0772; 0/5; log: worse) | unresolved (p 0.128, Holm 0.128; 1/5; log: unresolved) | worse (p 0.00196, Holm 0.00783; 0/5; log: worse) | worse (p 4.04e-05, Holm 0.000282; 0/5; log: worse) | worse (p 0.000205, Holm 0.00102; 0/5; log: worse) | worse (p 0.000131, Holm 0.000789; 0/5; log: worse) |
| Mamba against LSTM | unresolved (p 0.132, Holm 0.132; 2/5; log: unresolved) | unresolved (p 0.0253, Holm 0.076; 0/5; log: worse) | unresolved (p 0.0298, Holm 0.076; 0/5; log: unresolved) | worse (p 0.00519, Holm 0.0208; 0/5; log: worse) | worse (p 0.000201, Holm 0.001; 0/5; log: worse) | worse (p 6.12e-05, Holm 0.000428; 0/5; log: worse) | worse (p 0.000146, Holm 0.000873; 0/5; log: worse) |
| Transformer against GRU | unresolved (p 0.448, Holm 1; 2/5; log: unresolved) | unresolved (p 0.359, Holm 1; 1/5; log: unresolved) | unresolved (p 0.686, Holm 1; 2/5; log: unresolved) | worse (p 0.00127, Holm 0.00637; 0/5; log: worse) | worse (p 0.00172, Holm 0.00688; 0/5; log: worse) | worse (p 0.000487, Holm 0.00292; 0/5; log: worse) | worse (p 0.000194, Holm 0.00136; 0/5; log: worse) |
| Transformer against LSTM | unresolved (p 0.216, Holm 0.647; 1/5; log: unresolved) | unresolved (p 0.243, Holm 0.647; 1/5; log: unresolved) | unresolved (p 0.854, Holm 0.854; 2/5; log: unresolved) | unresolved (p 0.019, Holm 0.0759; 0/5; log: unresolved) | worse (p 0.00651, Holm 0.0326; 0/5; log: worse) | worse (p 0.0017, Holm 0.0102; 0/5; log: worse) | worse (p 0.00111, Holm 0.00774; 0/5; log: worse) |
| xLSTM against ARX | unresolved (p 0.374, Holm 0.451; 5/5; log: unresolved) | unresolved (p 0.0655, Holm 0.262; 5/5; log: unresolved) | unresolved (p 0.225, Holm 0.451; 4/5; log: unresolved) | unresolved (p 0.0825, Holm 0.262; 4/5; log: unresolved) | unresolved (p 0.0467, Holm 0.234; 5/5; log: unresolved) | better (p 0.00123, Holm 0.00737; 5/5; log: better) | better (p 2.75e-06, Holm 1.93e-05; 5/5; log: better) |
| Mamba against ARX | unresolved (p 0.374, Holm 0.376; 5/5; log: unresolved) | unresolved (p 0.0467, Holm 0.187; 5/5; log: better) | unresolved (p 0.188, Holm 0.376; 5/5; log: unresolved) | unresolved (p 0.109, Holm 0.328; 5/5; log: unresolved) | unresolved (p 0.02, Holm 0.0999; 5/5; log: better) | better (p 0.000103, Holm 0.000617; 5/5; log: better) | better (p 2.25e-05, Holm 0.000157; 5/5; log: better) |
| Transformer against ARX | unresolved (p 0.374, Holm 0.374; 5/5; log: unresolved) | unresolved (p 0.0408, Holm 0.136; 5/5; log: better) | unresolved (p 0.153, Holm 0.306; 5/5; log: better) | unresolved (p 0.0339, Holm 0.136; 5/5; log: better) | better (p 0.00408, Holm 0.0204; 5/5; log: better) | better (p 1.88e-05, Holm 0.000113; 5/5; log: better) | better (p 3.01e-08, Holm 2.11e-07; 5/5; log: better) |

Against persistence (without a reading): the Transformer is better at every N, Mamba from 2 runs
on, the xLSTM from 8 runs on. Among the new networks (without a reading): Mamba is worse than
the Transformer from 4 runs on; the xLSTM is worse than the Transformer at 2, 4 and 8 runs and
not resolved against it from 16 runs on; against Mamba the xLSTM is worse at 2 runs and better at
64.

## 15. Reading

**E-** (as computed by `scripts/analyze_dyssol_dynamic_lc_arch.py`; per network: xLSTM `beyond`
and `behind`, Mamba `beyond` and `behind`, Transformer `beyond` and `behind`; code by the rule of
Befund 136: `L2` for each of the three).

**Every statement of this section holds under the protocol of Befund 94 (network sizes not
matched, cap of 200 epochs, not trained out)** and for the three configurations trained here on
these data (limit of section 13). **None of them is a statement about the architectures in
general:** the study cannot separate size, epoch budget, untuned hyperparameters and architecture.

* **Data need.** Under the protocol of Befund 94 (network sizes not matched, cap of 200 epochs,
  not trained out) none of the three networks reaches the threshold of the product moisture
  (excited test set, h = 36) with up to 64 training runs plus 16 validation runs. GRU and LSTM of
  Befund 136 reach it from 8 and from 16 runs on. In this configuration and under this budget
  the three networks do not lower the data need on these data.
* **Resolved leads of GRU and LSTM** -- read as **"worse in this configuration under this
  budget"**, not as a property of the architecture: Mamba at 8, 16, 32 and 64 runs against both;
  the Transformer at 8, 16, 32 and 64 runs against the GRU and at 16, 32 and 64 runs against the
  LSTM; the xLSTM at 2, 8 and 64 runs against both. No new network is better than GRU or LSTM in
  any cell.
* **Leads that are not resolved** -- **NOT read as an inferiority of the architecture:** every
  network at 1 and 4 runs; Mamba and the Transformer at 2 runs; the Transformer against the LSTM
  at 8 runs; the xLSTM at 16 and 32 runs (lower error of GRU and LSTM in 5 of 5 seeds, Holm
  0.066 to 0.070).
* **How close:** the Transformer misses the threshold by 5 % at 64 runs with a curve that still
  falls, and its fits end at the cap (75 % of all fits; median best epoch 191 to 197.5 from 2
  runs on, section 18.1). Whether more epochs, more runs or more capacity would carry it below
  the threshold is not examined. The xLSTM is at 1.18 of the threshold with a seventh of the
  parameters of the GRU and with medians that move by up to half the threshold under a
  perturbation of 1e-12. Mamba ends at 3.16 of the threshold with a flat curve.
* The direction is that observed on the grey-box model under the same untuned protocol (section
  8). Both observations share the unmatched sizes, the cap of 200 epochs and the untuned
  hyperparameters; their agreement does not separate the architecture from the protocol and is
  not read as a statement about the architectures in general.

## 16. The other targets, excited test set, h = 36 (without a reading)

Median over the five seeds; N\* as a range where a median lies within its reproduction noise of
the threshold.

Product temperature [K], threshold 1.02:

| Method | N = 1 | N = 2 | N = 4 | N = 8 | N = 16 | N = 32 | N = 64 | N\* |
|---|---|---|---|---|---|---|---|---|
| persistence | 11.6 | 11.6 | 11.6 | 11.6 | 11.6 | 11.6 | 11.6 | none |
| ARX | 28.3 | 4.31 | 3.33 | 1.48 | 1.49 | 1.44 | 1.35 | none |
| GRU (Befund 136) | 1.24 | 1.04 | 0.698 | 0.598 | 0.476 | 0.443 | 0.416 | 4 |
| LSTM (Befund 136) | 1.57 | 0.987 | 0.706 | 0.6 | 0.48 | 0.454 | 0.412 | 2 |
| xLSTM | 5.35 | 4.11 | 3.47 | 2.72 | 1.48 | 1.01 | 0.801 | 32 to 64 |
| Mamba | 6.2 | 3.33 | 2.15 | 1.54 | 1.27 | 1.14 | 1.11 | none |
| Transformer | 2.16 | 1.35 | 1.29 | 1.03 | 0.854 | 0.742 | 0.637 | 16 |

Exhaust temperature [K], threshold 1.02:

| Method | N = 1 | N = 2 | N = 4 | N = 8 | N = 16 | N = 32 | N = 64 | N\* |
|---|---|---|---|---|---|---|---|---|
| persistence | 11.6 | 11.6 | 11.6 | 11.6 | 11.6 | 11.6 | 11.6 | none |
| ARX | 28.2 | 4.31 | 3.33 | 1.47 | 1.48 | 1.43 | 1.35 | none |
| GRU (Befund 136) | 1.39 | 0.917 | 0.712 | 0.571 | 0.47 | 0.433 | 0.416 | 2 |
| LSTM (Befund 136) | 1.57 | 1.02 | 0.754 | 0.605 | 0.491 | 0.438 | 0.411 | 2 |
| xLSTM | 6.4 | 4.95 | 4 | 2.64 | 1.13 | 1.07 | 1.56 | 16 to none |
| Mamba | 7.57 | 5.12 | 1.85 | 1.65 | 1.27 | 1.14 | 1.09 | none |
| Transformer | 2.06 | 1.52 | 1.19 | 0.985 | 0.853 | 0.76 | 0.656 | 8 |

Exhaust humidity [kg/kg], threshold 0.000399:

| Method | N = 1 | N = 2 | N = 4 | N = 8 | N = 16 | N = 32 | N = 64 | N\* |
|---|---|---|---|---|---|---|---|---|
| persistence | 0.00491 | 0.00491 | 0.00491 | 0.00491 | 0.00491 | 0.00491 | 0.00491 | none |
| ARX | 0.0242 | 0.00441 | 0.0022 | 0.00119 | 0.0011 | 0.00105 | 0.000994 | none |
| GRU (Befund 136) | 0.00163 | 0.000992 | 0.000736 | 0.000537 | 0.000361 | 0.000319 | 0.000306 | 16 |
| LSTM (Befund 136) | 0.00236 | 0.0014 | 0.00119 | 0.000705 | 0.000401 | 0.000311 | 0.000289 | 32 |
| xLSTM | 0.00433 | 0.00232 | 0.00218 | 0.00181 | 0.00151 | 0.0016 | 0.00149 | none |
| Mamba | 0.00296 | 0.00238 | 0.00121 | 0.00097 | 0.000874 | 0.000746 | 0.000685 | none |
| Transformer | 0.00126 | 0.00109 | 0.000886 | 0.000769 | 0.000571 | 0.000491 | 0.000427 | none |

* **The Transformer has an N\* on both temperatures** (16 and 8 runs; GRU and LSTM 4 and 2, 2 and
  2) and none on the exhaust humidity (0.000427 kg/kg at 64 runs, 1.07 of the threshold).
* **Mamba has no N\* on any target** of the excited test set (1.11 and 1.09 K at 64 runs).
* **The N\* of the xLSTM on the temperatures are ranges** (32 to 64; 16 to none): its medians move
  by up to 0.5 K (product temperature) and 1.1 K (exhaust temperature, 1.07 of the threshold)
  under the perturbation of 1e-12, and its median on the exhaust temperature rises again at 64
  runs (1.56 K after 1.07 K). On the exhaust humidity it stays at about 0.0015 kg/kg from 16 runs
  on.
* In the families against GRU and LSTM no cell of any target, test set or number (h = 1, h = 36,
  whole run) has a new network as the better one.

## 17. One-step error, rollout over the whole run, constant-run test set (without a reading)

Excited test set, N = 64, arm V, median over the seeds:

| | Product moisture [kg/kg] | Product temperature [K] | Exhaust temperature [K] | Exhaust humidity [kg/kg] |
|---|---|---|---|---|
| **h = 1** | | | | |
| persistence | 0.000188 | 1.31 | 1.31 | 0.00127 |
| ARX | 5.45e-05 | 0.263 | 0.263 | 0.000667 |
| GRU (Befund 136) | 3.49e-05 | 0.27 | 0.269 | 0.000325 |
| LSTM (Befund 136) | 4.48e-05 | 0.28 | 0.285 | 0.000322 |
| xLSTM | 8.12e-05 | 0.432 | 0.539 | 0.00127 |
| Mamba | 0.000124 | 0.534 | 0.579 | 0.000603 |
| Transformer | 0.000108 | 0.499 | 0.496 | 0.000389 |
| **whole run (185 steps)** | | | | |
| persistence | 0.00172 | 14 | 14 | 0.00529 |
| ARX | 0.00131 | 1.54 | 1.54 | 0.00106 |
| GRU (Befund 136) | 6.99e-05 | 0.431 | 0.428 | 0.000314 |
| LSTM (Befund 136) | 8.61e-05 | 0.43 | 0.434 | 0.00029 |
| xLSTM | 0.000175 | 0.845 | 1.67 | 0.00147 |
| Mamba | 0.000453 | 1.14 | 1.16 | 0.000705 |
| Transformer | 0.00127 | 7.85 | 5.67 | 0.00351 |

* **At one step ARX is ahead of every new network** on the product moisture and on both
  temperatures (0.263 K against 0.43 to 0.58 K).
* **The rollout of the Transformer over the whole run fails:** 0.00127 kg/kg against 0.000143
  kg/kg over 36 steps, 7.85 and 5.67 K on the temperatures. There it equals ARX on the product
  moisture (0.00131 kg/kg) and is several times worse than ARX on the other three targets. A
  rollout of 185 steps lies outside the windows of 36 steps it was trained on; not examined
  further. xLSTM and Mamba are hardly worse over the whole run than over 36 steps (0.000175
  against 0.000161 and 0.000453 against 0.00043 kg/kg), as GRU and LSTM.

Constant-run test set, h = 36 (at rest after the start-up; persistence is all but exact there,
section 19): N\* on the product moisture 32 (xLSTM), none (Mamba), 16 (Transformer), against 2
for GRU and LSTM; Mamba does not hold the steady state of the product moisture within the
threshold at any N (0.000456 kg/kg at 64 runs). On the temperatures every new network has an N\*
(xLSTM 16 and 16 to 64, Mamba 4 and 4, Transformer 2 and 2; GRU and LSTM 1); on the exhaust
humidity Mamba 8, the Transformer 2, the xLSTM none.

## 18. Epochs and compute time

### 18.1 Epochs run in arm V

Median over seeds and targets, range in brackets; cap 200:

| Method | N = 1 | N = 2 | N = 4 | N = 8 | N = 16 | N = 32 | N = 64 |
|---|---|---|---|---|---|---|---|
| GRU (Befund 136) | 122 (34 to 200) | 200 (42 to 200) | 200 (31 to 200) | 200 (117 to 200) | 200 (99 to 200) | 200 (63 to 200) | 164.5 (118 to 200) |
| LSTM (Befund 136) | 127 (48 to 200) | 167 (50 to 200) | 193.5 (36 to 200) | 200 (129 to 200) | 200 (103 to 200) | 200 (135 to 200) | 176.5 (103 to 200) |
| xLSTM | 51 (23 to 200) | 89 (28 to 200) | 76 (44 to 200) | 104.5 (56 to 200) | 154 (54 to 200) | 193.5 (35 to 200) | 165 (39 to 200) |
| Mamba | 98 (21 to 200) | 198 (63 to 200) | 200 (92 to 200) | 200 (84 to 200) | 177.5 (130 to 200) | 200 (80 to 200) | 200 (97 to 200) |
| Transformer | 162 (29 to 200) | 200 (83 to 200) | 200 (79 to 200) | 200 (200 to 200) | 200 (149 to 200) | 200 (106 to 200) | 200 (162 to 200) |

The median fit of the Transformer ends at the cap from 2 runs on (at 8 runs every fit), with a
median best epoch of 191 to 197.5: its validation error still falls when the fit is cut off.
Mamba is at the cap in the median at 4, 8, 32 and 64 runs. The xLSTM is mostly ended by early
stopping (median best epoch 30 to 83.5 up to 8 runs, 133 to 180 from 16 runs on). As in Befund
136 no network is trained out; the curves are those of this budget.

### 18.2 Training time alone in one worker (the comparison between networks)

Rule of the project lead (section 9): comparisons between networks only from measurements alone
in one worker. Artifact `dyssol_dynamic_lc_arch_v1_single_worker` (collected from local probe
records by `scripts/collect_dyssol_dynamic_lc_single_worker.py`): the largest cell (N = 64,
seed 1, arm V; 1216 training windows, cap 200, patience 20, one worker, one torch thread), every
record written at c6fa316 on a clean tree with the interpreter of the main run
(`C:/twinlink_venv`) on the same build of the operating system.

* xLSTM, Mamba, Transformer: the probe of section 11 (morning of 2026-12-15), **one measurement
  each**.
* GRU and LSTM: **re-measured after the chain** (16:26 to 16:37 on 2026-12-15), each twice in a
  row, every measurement in a process of its own, in the order GRU, GRU, LSTM, LSTM. Each
  measurement started only when no Python or DyssolC process ran and the mean processor load was
  below 5 %; the load before and after every measurement is in the log
  (`C:/twinlink_work/dynlc_arch_refprobe.log`, local: 0.2 to 3.8 %). No suite and no evaluation
  ran meanwhile.

Rule fixed before the re-measurement: the number compared is the fit time per epoch (fit time of
the cell over the epochs run, summed over the four targets); the ratio of a network is that
number over the mean of the two GRU measurements; both single values are given.

| Network | Wall time of the cell, s | Epochs run, sum over the four targets | Fit time per epoch, s | Per epoch, relative to the GRU |
|---|---|---|---|---|
| GRU, first / second | 104.5 / 105.1 | 645 | 0.1618 / 0.1627 | 0.997 / 1.003 |
| LSTM, first / second | 130.7 / 132.4 | 698 | 0.1870 / 0.1894 | 1.153 / 1.168 (mean 1.16) |
| xLSTM | 907.4 | 782 | 1.160 | 7.15 |
| Mamba | 331.4 | 642 | 0.516 | 3.18 |
| Transformer | 1926.3 | 762 | 2.523 | 15.6 |

* **Per epoch on these data and one processor thread the LSTM costs 1.16 times the GRU, Mamba
  3.2 times, the xLSTM 7.1 times and the Transformer 15.6 times** -- with 0.18, 0.14 and 0.58 of
  the parameters of the GRU (section 13). The cost does not follow the number of parameters; it
  is that of the implementations in the repository (section 3) and was not examined further.
* **Spread of a repetition:** second over first 1.005 (GRU) and 1.013 (LSTM). The cells of the
  three new networks are single measurements; their spread of repetition is not measured, and
  the load of the machine was not logged during the probe (by the logs the full suite had ended
  before the first cell of arm V started).
* The repeated cells ran the same epochs and gave the same metrics (section 12).

**Reported, not used:**

* The probe of Befund 136 (2026-12-01, eef7934, the former `.venv` on the team drive, an earlier
  build of the operating system; local record): GRU 102.6 s (0.159 s per epoch), LSTM 128.8 s
  (0.184 s per epoch), the same epochs. The re-measurement is 2.1 % slower per epoch for both.
* The cells of arm R in the probe here: Mamba 364.4 s and Transformer 2099.5 s **ran next to the
  full suite**, 10.0 % and 9.0 % above their twins of arm V with the same epochs; the xLSTM cell
  of arm R ran after the suite (922.5 s, 1.7 % above its twin).

### 18.3 Training time in the main run (reported, not compared)

Median fit time per cell over the seeds, seconds, one thread per worker, **eight workers at
once**; GRU and LSTM in the main run of Befund 136, the new networks in the main run of this
study:

| Method | N = 1 | N = 2 | N = 4 | N = 8 | N = 16 | N = 32 | N = 64 |
|---|---|---|---|---|---|---|---|
| GRU (Befund 136) | 20 | 31 | 30 | 44 | 70 | 116 | 166 |
| LSTM (Befund 136) | 17 | 22 | 25 | 40 | 75 | 137 | 223 |
| xLSTM | 63 | 117 | 107 | 270 | 516 | 1102 | 1908 |
| Mamba | 42 | 64 | 90 | 136 | 219 | 385 | 746 |
| Transformer | 274 | 380 | 421 | 716 | 1173 | 2091 | 3887 |

The slow-down under load is not the same for every network: the cell of seed 1 at N = 64, arm V,
took 3.24 (xLSTM), 2.13 (Mamba) and 1.95 times (Transformer) as long in the main run as alone
(same epochs); in Befund 136 the factors were 1.54 (GRU) and 1.77 (LSTM) against its own probe
(local record). Times under load are therefore no basis for a comparison between networks.

### 18.4 Inference time

One process, one thread, machine otherwise idle, models at N = 64 (networks fitted for 2 epochs;
the cost does not depend on the weights); median of 300 (window), 100 (run) and 15 (batch) calls
after 3 warm-up calls. The three new networks: `dyssol_dynamic_lc_arch_v1_timing`, right after
the training stage. **GRU and LSTM were measured again under the same conditions**
(`dyssol_dynamic_lc_arch_v1_timing_ref`, 16:42 on 2026-12-15, the same script and interpreter;
no Python or DyssolC process, mean processor load 4.4 % before and 2.8 % after, log local) --
an application of the rule of section 9 taken without asking, see section 20.

| Model | Parameters | One window of 36 steps [ms] | Rollout over a run of 185 steps [ms] | Batch of 304 windows, per window [us] | Relative to the GRU: window / run / batch | Per window under the load of the training run [us] (reported, not compared) |
|---|---|---|---|---|---|---|
| GRU (measured again) | 54020 | 6.4 | 26.1 | 133 | 1 | 238 |
| LSTM (measured again) | 71940 | 8.69 | 42 | 86.3 | 1.36 / 1.61 / 0.648 | 159 |
| xLSTM | 7436 | 27.3 | 90.1 | 558 | 4.26 / 3.45 / 4.19 | 3080 |
| Mamba | 9812 | 19.3 | 64.7 | 440 | 3.02 / 2.48 / 3.31 | 929 |
| Transformer | 31108 | 33.9 | 247 | 2900 | 5.3 / 9.44 / 21.8 | 4770 |

* A window of 36 steps covers 900 s of process time; the slowest model (Transformer, 33.9 ms) is
  faster than real time by four orders of magnitude.
* Spread of a repetition: persistence and ARX were timed in both timing runs of the day; ARX
  agrees within 1 % (0.994 to 1.008), persistence within 5 % (at 2 us per call). Against the
  timing artifact of Befund 136 (2026-12-01, the former interpreter; GRU 6.54 ms, 26.6 ms,
  135 us; LSTM 8.8 ms, 42.6 ms, 85.8 us) GRU and LSTM are between 2.2 % faster and 0.6 % slower
  today.

## 19. Caveats and disclosure

On the target, taken over from Befund 136 (docs/55, section 20; decision of the project lead,
section 9):

1. **Not a process statement.** The dryer is an invented design with the example material
   properties shipped with Dyssol; liquid enters with the solids feed, not through a spray.
2. **The product moisture lies close to a constant.** The equilibrium moisture `X_eq` of the unit
   is one constant without a source (the unit's default of 0.01 kg/kg; a placeholder for a
   sorption isotherm, docs/54, section 6.3), independent of temperature and gas humidity. The
   product moisture comes down to `X_eq` and sits there for a good part of every run (docs/55,
   section 20, caveat 1). On the excited test set the means of the runs lie between 0.0107 and
   0.0125 kg/kg (median 0.0112), the smallest value of any run is 0.0101 kg/kg and the largest
   0.0231 kg/kg; the median within-run standard deviation is 0.00136 kg/kg (pre-check artifact
   of Befund 136). The threshold of the reading, 0.000136 kg/kg, is 10 % of that spread. What a
   network learns on this target is the excursion of this unit model above a fixed floor; nothing
   in these data bears on a sorption behaviour.
3. **The thresholds are a setting** (10 % of the within-run spread). The Transformer misses the
   threshold of the product moisture by 5 % at 64 runs: with a threshold of 11 % it would have an
   N\* of 64 (read from the table of section 14, not computed as a reading).
4. **Start-up of 1800 s against its rule;** the solids hold-up of the bed is a slow state that
   the models do not see and that still moves the product moisture by up to 2.9 % of its
   within-run spread (docs/55, section 3).
5. **Exhaust humidity** is read at the floor of the 25-s grid (threshold 1.2 times the grid
   loss). **Product temperature and exhaust temperature** are the same signal to within 0.1 K
   (docs/55): two targets in name.
6. **The constant-run test set is at rest** after the start-up; persistence is all but exact
   there and no factor against it means anything.
7. **Five seeds; at 64 runs the seeds share all training runs** and differ only in the network.
   The test sets are fixed and have now been used twice (Befund 136 and this study).

On this study:

8. **Limit of the statements** (section 13): untuned configuration of Befund 94, sizes between
   7 436 and 71 940 parameters, cap of 200 epochs, no network trained out. A resolved lead of GRU
   or LSTM is "worse in this configuration under this budget"; a lead that is not resolved is no
   inferiority of the architecture.
9. **The medians of the xLSTM are not stable** against a perturbation of 1e-12 of the targets
   (up to 0.56 of the threshold on the product moisture, more than the threshold on the exhaust
   temperature); its N\* on the temperatures are ranges.
10. **Known beforehand** (section 8): the results of Befund 136 on both test sets and the
    direction of the comparison on the grey-box model. E- is the outcome that those results made
    likely.
11. **Compute times:** the three new networks are single measurements of the morning, GRU and
    LSTM two measurements each of the afternoon of the same day; the load was logged only for the
    re-measurement and the second timing run. All times are for one processor thread of this
    machine and the implementations in the repository (section 3; e.g. the state-space
    recurrence of Mamba in plain PyTorch).
12. Numbers named as local (suite, dry run, the gate on the dry run, the projection, the logs of
    the load, the probe of Befund 136, the comparison of the probe cells with the main run) are in
    logs and records under `C:/twinlink_runs/dyssol-dynamic-lc-arch/`,
    `C:/twinlink_runs/dyssol-dynamic-lc/` and `C:/twinlink_work/`, not in an artifact.

## 20. Open for the project lead; left to the merge

*Note of 2026-12-16: items 1, 3 and 4 are decided and item 2 (a, b and c) is confirmed (section
21). The list below is kept as it was reported.*

1. **Acceptance of E- as worded in section 15.**
2. **Taken without asking after the decisions of section 9**, to be confirmed or reverted:
   (a) the inference time of GRU and LSTM was measured again under the conditions of the timing
   stage of this study (`dyssol_dynamic_lc_arch_v1_timing_ref`), so that the table of section
   18.4 compares measurements of one day and one interpreter; (b) the single-worker training
   times were collected into an artifact by a new script
   (`dyssol_dynamic_lc_arch_v1_single_worker`), so that the ratios of section 18.2 can be cited
   and are checked by a test; (c) the form of the re-measurement: four processes in the order
   GRU, GRU, LSTM, LSTM, the worktree at c6fa316 (detached) while they ran, the criterion "no
   Python or DyssolC process and a mean processor load below 5 %" for a free machine.
3. **No follow-up is started.** Possible, if wanted: the Transformer with the cap lifted (its fits
   end at the cap and it misses the threshold by 5 % at 64 runs), or variants matched in size.
4. **The spray granulator** follows by the task of the project lead ("later"); not started.
5. **Left to the merge (done on 2026-12-16: document 58, Befund 139):** document and finding number (`NN` in the name of this file, in the
   docstrings of `scripts/analyze_dyssol_dynamic_lc_arch.py`,
   `scripts/collect_dyssol_dynamic_lc_single_worker.py`, `scripts/run_dyssol_dynamic_lc.py` and
   `src/twinlink_ml/dyssol_dynamic/learning_curve.py`, and in the lab-book entry with its
   addendum), the row of docs/12 and the README sentence. The branch `dyssol-sprgran-transfer`
   (not merged either) also appends an entry at the end of `docs/04_stand_ap1.md`; the second of
   the two merges has to keep both entries.

## 21. Decisions of the project lead (2026-12-16, after the report)

1. **The reading E- is accepted**, under the condition that section 15 is worded bound to the
   protocol ("under the protocol of Befund 94: network sizes not matched, cap of 200 epochs, not
   trained out") and makes no statement about the architectures in general. Check of section 15
   against the condition: the points on the data need, on the resolved leads and on the leads
   that are not resolved carried the bound wording; two sentences were not bound explicitly (the
   closing sentence of the point on the data need, which named "the three architectures", and
   the note that the direction is that of the grey-box model). Section 15 was therefore reworded
   in three places in a commit of its own (1e1fd4b, documentation only): an opening sentence
   binds every statement of the section to the protocol and says that none is a statement about
   the architectures in general; "the three networks" in the point on the data need; the
   agreement with the grey-box model under the same protocol is not read as a statement about
   the architectures in general. No number, no class and no verdict changed; sections 1 to 8
   are unchanged.
2. **No follow-up study** (item 3 of section 20).
3. **Open item for docs/12:** a size-matched comparison without an epoch cap, relevant for the
   method paper, not for AP 2. It is open item 48 of docs/12, entered at the merge. Proposal,
   left to the session that merges: add "not for AP 2" to the text of item 48.
4. **The spray granulator** (item 4 of section 20): the task card is not started; no session ran
   for it.
5. **Released for the merge.** The merge (c90a021) and the numbering (003bb11) were on `master`
   before the study session received these decisions. The rewording of section 15, this section
   and the lab-book addendum of 2026-12-16 are documentation-only commits on top of 003bb11 on
   the branch `dyssol-dynamic-lc-arch`; they are not merged and not pushed by the study session.
6. **The three steps taken without asking are confirmed** (item 2 of section 20; decision of the
   project lead of 2026-12-16, given separately after the decisions 1 to 5, which did not address
   them): (a) the inference time of GRU and LSTM measured again under the conditions of the
   timing stage of this study (`dyssol_dynamic_lc_arch_v1_timing_ref`, table of section 18.4);
   (b) the single-worker training times collected into an artifact by a new script
   (`dyssol_dynamic_lc_arch_v1_single_worker`, ratios of section 18.2); (c) the form of the
   re-measurement (four processes in the order GRU, GRU, LSTM, LSTM, the worktree at c6fa316
   while they ran, a free machine as "no Python or DyssolC process and a mean processor load
   below 5 %"). The confirmation changes nothing: the two artifacts and sections 18.2 and 18.4
   stand as reported.

With this the branch is closed for the study session; the managing session fast-forwards `master`
and pushes.
