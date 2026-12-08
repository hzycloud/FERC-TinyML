# P6 statistical study implementation plan

> **For agentic workers:** execute directly with TDD. The supplied P0–P8 plan
> is approved and the user requested continuous completion.

**Goal:** Run UCI-HAR and WISDM for five training seeds, freeze all routing and
CIC decisions on non-test data, evaluate the four matched variants once on the
sealed test subjects, and generate aggregate statistics and reproducible figures.

**Architecture:** A study orchestrator trains P2 and fits P3 for each seed,
calibrates base/EEFP CIC policies on CIC-cal, then evaluates B0/B1/B2/P and
pre-specified robustness transforms on test. It writes per-seed row-level
predictions and manifests, then aggregates seed-level metrics with confidence
intervals and paired effects.

**Tech Stack:** Python 3.13, NumPy, SciPy, Torch, pandas/pyarrow, Matplotlib.

## Global Constraints

- Fixed subject partitions from data seed 42; independent model seeds 0–4.
- Test is unavailable until model, route, candidate thresholds and CIC thresholds
  are frozen. No post-test tuning.
- Same backbone, route budget, CIC grid, input normalization and four variant
  definitions across all seeds and datasets.
- Main ε=.10, δ=.05; ε=.05 is sensitivity. Preserve CIC NULL.
- UCI windows are dependent; no HAR IID guarantee. WISDM retains its documented
  split/class-support limitations.
- No hardware, Flash, SRAM or energy claim from host timing.

## Review Focus

- Model-select/CIC-cal/test subject roles never overlap.
- CIC consumes only final labels/mass after the frozen complete route.
- Test rows only enter inference after calibrations are complete.
- A NULL CIC policy rejects every row in test and robustness sets.
- Seed aggregation never drops failed/NULL runs or chooses the best seed.
- Robustness uses predeclared transforms and never changes thresholds.

### Task 1: Metrics and aggregation

**Files:** Create `src/ferc_tinyml/study_metrics.py`,
`tests/test_study_metrics.py`.

- [x] Write failing tests for risk-coverage/AURC, CI summaries, paired effect
  sizes and NULL handling.
- [x] Implement explicit finite/binary validation and deterministic aggregation.
- [x] Run focused and full tests.

### Task 2: One frozen-seed evaluation

**Files:** Create `src/ferc_tinyml/p6_experiment.py`,
`tests/test_p6_experiment.py`.

- [x] Test that test data is loaded only after both route calibrations and that
  predictions/metrics give CIC NULL zero acceptance.
- [x] Implement test-role normalization, lazy routing, four variants,
  robustness transforms and sealed per-seed artifacts.
- [x] Verify B0/B2 and B1/P route equality and common sample IDs.

### Task 3: Five-seed study and figures

**Files:** Create `configs/p6.yaml`, `scripts/run_p6.ps1`,
`scripts/run_p6.sh`, `scripts/verify_p6.py`; modify CLI.

- [x] Implement `study` for UCI-HAR and WISDM with train/router/CIC/evaluate
  sequence and no overwrite.
- [x] Generate CSV summaries, paired effects, robustness table,
  `reports/p6_results.md`, `reports/p6_acceptance.json` and four SVG figures.
- [x] Run fixture-level smoke before touching final test.
- [x] Commit frozen protocol, then run five seeds on both datasets exactly once.
- [x] Verify all manifests, test-use declarations, summaries and figures.

### Task 4: Review and handoff

- [x] Run tests in both environments, independently review, fix important issues.
- [x] Update progress/limitations/reproducibility, commit and merge P6.

## Self-review

Tasks cover all P6 gate metrics and robustness. MCU metrics, STM32 verification
and paper-level export of additional formats remain P7/P8.
