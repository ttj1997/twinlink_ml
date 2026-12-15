# NN -- xLSTM, Mamba and Transformer on the learning curves of the Dyssol dryer

Status: **design and pre-registered reading; no run yet.** Sections 1 to 8 are committed BEFORE
any run of this study (dry run, probe, main run). Results follow below section 8 and take their
numbers only from the artifacts named there. Branch `dyssol-dynamic-lc-arch` (from `master`
d829fa9), worktree `C:/twinlink_work/dynlc-arch`. Not merged, not pushed; document and finding
number are assigned at the merge. Task of the project lead (2026-12-15): add xLSTM, Mamba and
the Transformer to the learning curves on dynamic Dyssol data, the dryer first, the spray
granulator later.

Code: `src/twinlink_ml/dyssol_dynamic/learning_curve.py` (networks and reading of the extension
added, nothing of Befund 136 changed), `scripts/run_dyssol_dynamic_lc.py` (`--networks`, `--arms`;
defaults those of Befund 136), `scripts/analyze_dyssol_dynamic_lc.py` (the evaluation takes the
methods and families as arguments; defaults those of Befund 136),
`scripts/analyze_dyssol_dynamic_lc_arch.py` (new), tests `tests/test_dyssol_dynamic_lc.py`. No
change of a default, a config, a threshold or an existing artifact; no Dyssol run.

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
