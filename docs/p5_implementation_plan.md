# P5 four-way matched ablation implementation plan

> **For agentic workers:** execute this plan directly with TDD. The supplied
> P0–P8 execution plan is the approved design, and the user requested
> continuous phase execution.

**Goal:** Produce reproducible B0, B1, B2 and P artifacts from one frozen INT8
multi-exit model, one subject split, one route budget and one fixed CIC grid.

**Architecture:** A new ablation runner verifies P2/P3 parents, computes route
thresholds and CIC-calibration results from frozen artifacts, then evaluates
all four variants on the same model-select rows. Each variant has its own
directory containing `metrics.json`, `predictions.parquet`, `config.yaml` and a
SHA256-indexed run manifest.

**Tech Stack:** NumPy, PyTorch, pandas/pyarrow for Parquet, pytest.

**Spec:** `ferc_codex_package/FERC_TinyML_Codex_Execution_Plan.md`, P5.

## Global Constraints

- B0/B1/B2/P use identical P2 INT8 weights, P3 router weights, split seed and
  route budget; no variant retrains or replaces the backbone.
- B0 is labelled `TinyHAR-UQ-inspired`; original streaming conformal details
  are unavailable and no exact reproduction is claimed.
- Every variant emits one final single label or abstains. This is the common
  terminal event; prediction-set coverage is not conflated with selective risk.
- B0/B1 use the fixed terminal mass threshold `.4`; B2/P use CIC-CP output from
  CIC-cal. P4 NULL is retained, producing zero acceptance for CIC variants.
- Route thresholds are selected from the same model-select route candidates and
  shared analytic MAC ceiling. CIC uses the pre-fixed calibration grid.
- This gate evaluates model-select only. Final test, calibration retuning,
  hardware claims and multi-seed statistical conclusions are prohibited.
- Failed runs retain FAILED manifests and cannot overwrite existing outputs.

## Review Focus

- A CIC NULL must produce acceptance false for every prediction, never fall
  back silently to mass threshold `.4`.
- Route variants must share the same budget and model-select input IDs; B0/P
  and B1/B2 pairs differ only in their documented factor.
- A changed or missing parent/input/calibration-grid artifact must fail before
  output creation.
- Parquet labels, predictions, errors and metrics must agree exactly.
- No final-test rows, hardware measurements or superiority claims may appear.

---

### Task 1: Pure policy comparison

**Files:** Create `src/ferc_tinyml/ablation.py`, `tests/test_ablation.py`.

**Interfaces:** Produce
`summarize_predictions(labels, predictions, errors, accepted, exits, costs, gates, null) -> dict`
and `apply_terminal_decision(uncertainty, terminal_mode, threshold) -> ndarray`.

- [x] Write failing tests for heuristic and NULL decisions, accepted-only risk,
  zero acceptance, exit histogram and cost aggregation.
- [x] Run the focused test and observe import failure.
- [x] Implement with NumPy and explicit input validation.
- [x] Run focused and full tests.

### Task 2: Real matched runner

**Files:** Create `src/ferc_tinyml/p5_experiment.py`,
`configs/ablation.yaml`; modify CLI with `evaluate`.

**Interfaces:** Produce
`run_ablation(config, parent_router_id, output_id=None) -> dict`.

- [x] Test mode matrix is exactly 2 route methods × 2 terminal modes and both
  CIC variants consume the same grid and CIC-cal role.
- [x] Test all four outputs have the required four files and identical
  model-select IDs/costs; mutate parent to verify rejection.
- [x] Implement parent verification, separate B2/P CIC calibration on CIC-cal,
  lazy model-select routing and sealed artifact writing.
- [x] Write Parquet with explicit fields and verify metrics from its values.

### Task 3: Scripts and real UCI gate

**Files:** Create `scripts/run_ablation.ps1`, `scripts/run_ablation.sh`,
`scripts/verify_p5.py`.

- [x] Run the four-way ablation twice from committed code with the same seed and
  compare all deterministic outputs.
- [x] Verify artifacts, manifest commit/seed, parent identity, row alignment,
  cost equality and CIC NULL behavior.
- [x] Generate `reports/p5_results.md` and acceptance JSON.

### Task 4: Review and handoff

- [x] Run full tests in both virtual environments.
- [x] Request independent review, fix important findings and rerun checks.
- [x] Update progress/limitations/reproducibility, commit and merge P5.

## Self-review

All P5 gate requirements map to Tasks 1–3. Final-test statistical experiments
remain P6; firmware remains P7. The plan does not create alternate backbones.
