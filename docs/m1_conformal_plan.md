# M1A Conformal Prediction Set Implementation Plan

> **For agentic workers:** execute directly with TDD. The user has approved the
> final EEFP-CIC method and requested continuous implementation.

**Goal:** Add a real split conformal prediction-set layer that converts each
INT8 exit's Dirichlet probabilities into a target-coverage prediction set and
exports the calibrated thresholds needed by the future EEFP score corrector.

**Architecture:** A NumPy module computes Dirichlet probabilities, per-class
nonconformity scores, finite-sample split-conformal quantiles and per-exit sets.
The same module rejects non-`cp_cal` calibration roles unless explicitly marked
development-only. A smoke script runs the existing sealed P2 INT8 model on the
current CIC-cal subjects and holds out subjects for an honest development
evaluation; this smoke is not final evidence because the final project still
needs a dedicated `pilot` and `cp_cal` role.

**Tech Stack:** NumPy, PyTorch INT8 inference for the existing P2 export, JSON,
NPZ, pytest.

**Spec:** `ferc_codex_package/FERC_TinyML_Codex_Execution_Plan.md`, the frozen
method proposal in `deliverables/FERC-TinyML_EEFP_CIC_Method_Proposal.docx`, and
`AGENTS.md`.

## Global Constraints

- CP set coverage and CIC single-label selective risk remain separate metrics.
- Calibration thresholds use `<=` and include ties.
- No final-test input is read in M1A.
- No model, route or CIC parameter is fitted on CP-cal data.
- Current CIC-cal is used only for a clearly marked development smoke.
- The final protocol requires a separate `pilot` and `cp_cal` subject partition.
- No IID or finite-sample guarantee is assigned to dependent HAR windows.
- EEFP cannot observe future-exit outputs during online inference.

## Review Focus

- Small calibration sets where the required conformal index exceeds `n`.
- Empty, singleton and all-class prediction sets.
- Score ties at the calibrated threshold.
- Mismatched labels, dimensions and non-finite evidence.
- Accidental use of CIC-cal or test data as final CP calibration.

---

### Task 1: Conformal primitives and invariants

**Files:**
- Create: `src/ferc_tinyml/conformal.py`
- Create: `tests/test_conformal.py`

**Interfaces:**
- Produces: `dirichlet_probabilities(evidence: np.ndarray) -> np.ndarray`
- Produces: `split_conformal_quantile(scores, alpha) -> float`
- Produces: `prediction_sets(probabilities, qhat) -> np.ndarray`
- Produces: `fit_multiexit_conformal(exit_probabilities, labels, alpha, calibration_role, development_only=False) -> dict`
- Produces: `evaluate_multiexit_sets(exit_probabilities, labels, qhats) -> dict`

- [x] Write RED tests for quantile boundaries, ties, prediction-set size and a
  synthetic coverage experiment.
- [x] Confirm the module is absent and tests fail during collection.
- [x] Implement the minimal NumPy functions and explicit metadata.
- [x] Re-run focused tests and require PASS.

### Task 2: Real INT8 development smoke

**Files:**
- Create: `scripts/run_m1a_cp_smoke.py`
- Create: `configs/conformal.yaml`
- Create: `reports/m1a_cp_smoke.log`
- Generate under ignored `results/`: calibration thresholds, set metrics and
  prediction-set arrays.

**Interfaces:**
- Consumes: sealed `p2-uci-s42-repeat` and its prepared UCI data.
- Partitions current CIC-cal subjects into development CP-fit and CP-eval.
- Writes `final_protocol_eligible=false`.
- Reads no test-role window and fits no route or CIC parameter.

- [x] Run the script against the accepted P2 INT8 export.
- [x] Verify per-exit empirical coverage, mean set size, singleton rate and
  empty-set rate are finite.
- [x] Record the current role limitation and exact commands.

### Task 3: Handoff and commit

**Files:**
- Create: `docs/m1_conformal_method.md`
- Create: `reports/m1a_results.md`
- Modify: `README.md`, `reports/progress.md`

- [x] Run focused and full tests.
- [x] Review generated artifacts and confirm no final-test access.
- [x] Commit `phase-M1A: add conformal prediction sets`.

## Self-review

The plan adds the exact missing base-set interface without pretending that a
development split is the final independent CP calibration. M1B can consume each
exit's `probabilities`, `sets`, `set_size` and `base_score`; M2 remains
responsible for a dedicated CP role and fresh CIC certification.
