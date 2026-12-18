# twinlink_ml

Part of TwinLink AP1 (BMWE-funded digital-twin research project): comparing RL and
RNN/xLSTM/Transformer architectures for controlling a fluidized-bed spray granulation
process. The core is a grey-box simulator of that process, used to generate training data
and to evaluate control strategies before any real-plant deployment. See `docs/` for the
lab book (`04_stand_ap1.md`), process setup, and synthesis documents.

## Confidentiality (first, most important)

- Never commit names of partner companies, their customers' products, or third-party
  persons. Use the pseudonyms already established in the repo (application partner,
  consortium coordinator, software integration partner, associated partner); the mapping
  to real names is in `local/`, which is gitignored and absent in cloud sessions. Do not
  guess real names.
- Raw plant data is never in the repository.
- `tests/test_denylist.py` checks `local/denylist.txt` against all git-tracked files before a
  commit is trusted. When a worktree is created, copy every file from `local/` that the tests
  need, not only `local/denylist.txt` (the price file was missing last time); the denylist
  test fails (not skips) when the list is missing.

## Working rules

- When in doubt, ask instead of deciding.
- If a finding changes existing results: report first, fix after confirmation.
- No unilateral changes to defaults, penalty weights, tolerances or configs that underpin
  findings.
- Only one session merges into master and pushes; other sessions deliver branches.
- Push only the commit on which the full suite has run. Commits that change documentation
  only (docs/, CLAUDE.md; no files under src/, tests/ or scripts/) may be pushed after ruff
  and the denylist test. If master has moved in the meantime: check again, do not push.
- Edits by script: chain every step with `&&` (or set -e) so that a failing edit stops the
  sequence. After any scripted edit to docs, verify each expected change with grep (the new
  heading, the finding number, the decision paragraph, the docs/12 row, the README paragraph)
  and report the grep result. A change counts as done only when its grep check passes. Never
  report a merge as complete from the exit status of later commands.
- Before removing a worktree: list ignored and untracked content (`git status --ignored
  --porcelain`) and copy everything that is not reproducible in seconds (checkpoints, job logs,
  caches of long runs, unversioned reports) to `C:/twinlink_runs/<branch>/` (reports to
  `local/reports/`). Report the list and the copy target. Remove the worktree only after the
  copy is verified (file count and total size match).
- No `.py` files under `C:/twinlink_runs`, not even in its root (DyssolC imports every `.py` in the
  folder of its script; edit and helper scripts go to the session scratchpad or `C:/twinlink_work`).
- Budget rules in study prompts refer to wall-clock time.
- Parallel studies name their document `docs/NN_<topic>.md`; the managing session assigns the
  number at merge.

## Provenance

- Commit scripts BEFORE running them; clean working tree before any run that writes
  artifacts (`git/dirty` is logged).
- Never overwrite existing artifacts; use a new name.
- The config-fingerprint regression tests must stay green.
- Environment: one venv, local on the machine at `C:/twinlink_venv` (Python 3.14.2; moved off the
  team drive on 2026-12-02, decision of the project lead, stage 1: imports ~10x faster, tests ~1.6x;
  the checkout stays on the team drive) with every extra of `pyproject.toml`
  (`pip install -e ".[torch,sklearn,plant-data,train,rl,optimal-control,surrogate,sensitivity,api,dev]"`, includes gymnasium and,
  with `optimal-control`, CasADi 3.8.1 for `src/twinlink_ml/headroom/`; `sensitivity` carries SALib for
  `src/twinlink_ml/sensitivity/`; `api` carries pydantic for `src/twinlink_ml/api/`;
  `plant-data` carries openpyxl and h5py,
  the latter for the Dyssol file of the partner model). Package versions are pinned to those of the
  former `.venv` (CasADi 3.8.1 etc.); the full suite on it gave the same result (1903 passed, 3 skipped).
  Use it, not the system interpreter (its editable install points at an old, unrelated checkout).
  The user environment variable `TWINLINK_PYTHON` points at `C:/twinlink_venv/Scripts/python.exe`;
  `tools/run_here.sh` uses it first (then `<root>/.venv`, then `<main>/.venv`). Sessions started
  before the variable was set: call `C:/twinlink_venv/Scripts/python` directly. The old `.venv` in
  the checkout stays until the project lead releases it; do not use it for new runs.
  Check: `python -c "import twinlink_ml; print(twinlink_ml.__file__)"` shows this repo's `src/`.
- Code location: every new artifact records `code/package_dir`, `code/interpreter` and
  `code/root_checked` (`twinlink_ml.utils.code_location`, via `environment_fingerprint()` and
  `scripts/verify/_common.provenance()`). If the loaded `twinlink_ml` is not
  `<root>/src/twinlink_ml` of the repository or worktree the run belongs to, the run aborts.
  The interpreter outside the checkout is recorded as `twinlink_venv/Scripts/python.exe`.
  Artifact scripts that write their own provenance call `require_code_location(ROOT)`.
- Exception for model bundles (`twinlink_ml.api.bundle`; decision of the project lead, 2026-11-18):
  a bundle leaves the machine, so its manifest holds no absolute path and no user name
  (`code/package_dir` and `code/interpreter` are left out). It records the code commit, the dirty
  flag, the fingerprints, the preset version and `code/root_checked`; the check itself is
  unchanged (building a bundle aborts when the loaded package is not the checkout's). See
  `docs/47_module_api.md`, section 5.
- Worktrees: an editable install points at one directory only, so a worktree must load its own
  code. Start every run there with `tools/run_here.sh <python args>` (changes into the worktree
  root, sets `PYTHONPATH=<worktree>/src`, uses `TWINLINK_PYTHON`, i.e. `C:/twinlink_venv`); detached
  drivers do the same (`cd <worktree>; PYTHONPATH=<worktree>/src C:/twinlink_venv/Scripts/python ...`). Never re-run
  `pip install -e .` from a worktree (it would redirect every other run on the machine).

## Methodology

- New studies generate their data with `DataSpec.new_study(...)` (preset version 2: planned future
  set points, own disturbance process for the solid fraction, per-run cap of the gas velocity at
  `u_t` of the initial diameter with the projection kept as a counted guard; review D1/E3,
  Befund 86) and no other data configuration. The preset version is part of the fingerprints,
  records and provenance. The defaults of `DataSpec` stay at the behaviour up to Befund 81 and exist only
  to reproduce old data. Paired resolution over seeds
  (`evaluation/paired_resolution.py`) for every rank claim of a new study; the older
  `resolution.py` only to reproduce old findings.

- New studies that use the steady-state optimiser (headroom, load following) set `steady_cold_starts = 8` in `Solvers` (cold multi-start, nothing remembered between solves; the warm start was worse in 1.82 % of the queries, Befund 129). The defaults stay at 0 and exist only to reproduce old results.
- An N* whose metric lies within the reproduction noise of the threshold is reported as a range of the adjacent grid steps, not as a single value (Befund 131: N* of the MLP jumped between 128 and 256 under target differences of 3e-12).
- Run-level splits, never window-level.
- Learning curves as primary result; 3-5 seeds, median and range.
- Baselines before any architecture comparison.
- Always name the test set (excited vs. constant-run holdout).
- Rank claims only after checking against the resolution limit.
- When models are compared for use in constrained operation, the pre-registered reading is
  defined on the cost at a held constraint (e.g. energy at the margin that keeps the limit),
  not on the margin alone; a margin favours models that err on the safe side.
- When feasibility can fail (a margin is not reached), the pre-registered reading starts with
  feasibility (share of admissible cells per model, compared before any cost comparison); cost
  comparisons on paired admissible cells come second.

## Documentation

- Language: English. The lab book `docs/04_stand_ap1.md` keeps its existing entries in
  German; new entries are written in English.
- Lab book entries are append-only; corrections as dated addenda.
- In syntheses, only numbers that appear in a finding and an artifact -- never numbers
  from conversations.
- Label placeholders without a source as such.
- Translation passes must pass `tools/check_translation.py`.
- Comments, docstrings and docs are English; exceptions are listed in docs/12, section
  'Translation to English'.

## Code

Type hints, frozen dataclasses for configs, ABCs, dependency injection, `src/` layout. Run
ruff and pytest before every commit. Apply the formatter only to files you changed; format the
whole repo only as a separate commit with the evidence of the FM2 kind (`tools/check_translation.py`
against the previous commit reports no deviation, fingerprint regression tests and full suite green).

## Known pitfalls (one line each)

- R2 compresses the decisive range; compare in physical units.
- A return value fit for an optimizer (e.g. a 1e6 sentinel) can poison a learned value
  function.
- Do not confuse relative and absolute humidity; normal cubic metres are a mass unit.
- Factors against persistence are only meaningful with the test set named.

## Long runs

Long runs (hours) belong on a local machine, not in cloud sessions; sweeps are resumable
with `--resume`.

- Long-running stages save results per unit (e.g. per draw) immediately, are resumable after
  an interruption, and log progress per finished unit. A failure in one unit is logged; it
  must not discard the results of other units.
- Before a main run, a dry run covers ALL units at minimal cost, so that edge cases (empty
  sets, extreme draws) surface in minutes, not after hours. A probe run on a single unit is
  not sufficient for time or memory estimates.
- CPU-bound runs use at most as many workers as physical cores. The dry or probe run reports
  peak memory per worker; workers x peak must stay below 80 % of RAM.
- The budget rule governs cuts decided before the main run. A running main run that exceeds
  the budget continues as long as it demonstrably progresses; the overrun is documented as a
  decision of the project lead.
- Main runs are started detached from the Claude Code process (own console, scheduled task
  or WMI process creation, output to a log file), so that an ended session or an expired
  sign-in does not stop them. Watchers may be session-bound.
- Stage outputs are written directly as .json.gz (or packed by the chain between stages), so
  that the working tree stays clean between stages.
- The probe run uses full-size batches; its peak memory is the basis of the worker count (a probe
  with small batches underestimated the main run by a factor of 6).
