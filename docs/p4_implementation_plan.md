# P4 CIC implementation plan

> **For agentic workers:** execute this plan directly with TDD. The user has
> already supplied the P0-P8 execution plan and requested continuous execution.

**Goal:** Implement the publisher-verified CIC-CP and CIC-H fixed-sequence
calibrators, validate their finite-sample behavior in known-truth IID
simulation, and apply them to the final scores of a frozen complete P3 route.

**Architecture:** A small NumPy/SciPy module computes one-sided bounds and
sequentially certifies a pre-fixed threshold grid. A separate experiment module
loads only CIC-cal data, replays the frozen P2+P3 route lazily, stores one final
mass/error pair per window, and writes calibrated policies without touching test
data. No calibration result becomes a HAR IID claim.

**Tech Stack:** Python 3.13, NumPy, SciPy, PyTorch, pytest.

**Spec:** `ferc_codex_package/FERC_TinyML_Codex_Execution_Plan.md`, especially
P4; formulas from `data/raw/cic.txt` (not committed), publisher PDF SHA256
`e8ae2c6e13cf1bee44aef53f03ae9a1e0e82fd1924e38d3c576c8d2bed6d4bd0`.

## Global Constraints

- Inputs are the frozen complete route's final single-label uncertainty and error.
- Candidate thresholds are finite, strictly increasing, and fixed independently
  of calibration/test data.
- Default risk epsilon=.10 and delta=.05; also test epsilon=.05. Never relax.
- Fixed sequence stops at the first uncertified threshold; no candidate => NULL.
- Calibration may never update route/router/backbone or use model-select/test.
- Formal risk claims require IID calibration/deployment assumptions. Subject-wise
  UCI results are empirical only because overlapping windows are dependent.
- No hardware, energy, timing or novelty claim follows from P4 statistics.

## Review Focus

- Empty selection and all-wrong samples must yield bound 1 and not certify.
- Tied scores must use `U <= t`; errors outside {0,1}/nonfinite scores fail.
- A failed early candidate must prevent scanning later apparently safe regions.
- Post-stop rows must not be evaluated; thresholds and rows must be immutable.
- Real calibration must load no test/CIC-cal leakage from another role, and must
  reject modified parent/input/threshold artifacts.

---

### Task 1: Statistical boundaries

**Files:** Create `src/ferc_tinyml/cic.py`; test `tests/test_cic.py`.

**Interfaces:** Produce `upper_bound(m, n, delta, method) -> float` and
`calibrate_cic(scores, errors, thresholds, risk, delta, method) -> dict`.
`method` is `'cp'` or `'hoeffding'`.

- [x] Test exact CP/H values, n=0, m=n, all-correct/all-wrong, ties, invalid
  thresholds/bounds and stop-at-first-failure with a later safe region.
- [x] Run the test and verify import or assertion failure before implementation.
- [x] Implement the formulas through `scipy.stats.beta.ppf`; use `<=` for
  selection and certification; return per-evaluated-step counts/bounds and NULL.
- [x] Run focused and full tests.

### Task 2: Known-truth IID Monte Carlo

**Files:** Test `tests/test_cic.py`; no separate production simulator.

**Interfaces:** Test-only simulate uniform scores with error probability
`p(E=1|U=u)=c*(1-u)`, whose conditional risk is `c*(1-t/2)`.

- [x] Test a safe regime and a high-risk regime with fixed seeds and literal
  deterministic outputs; assert NULL frequencies, known-risk violation
  frequencies and replay determinism.
- [x] Run 1000 replications for the P4 report and retain aggregate/SHA256 outputs.
- [x] Interpret only IID simulation as theorem validation; no HAR guarantee.

### Task 3: Real frozen-route calibration

**Files:** Create `src/ferc_tinyml/calibration_experiment.py`,
`configs/calibration.yaml`; modify CLI.

**Interfaces:** Implement
`calibrate_experiment(config, router_id, method, risk, delta, calibration_id)
 -> dict`; load the parent P3 manifest/router/P2 model; run one sample at a time
on CIC-cal only; call `calibrate_cic`.

- [x] Test that only CIC-cal enters scoring, thresholds are pre-fixed, parent
  artifacts remain unchanged, and a modified parent is rejected.
- [x] Implement source/config/data/parent hashes, deterministic `(u,e)` output,
  lazy route trace, CP/H sensitivity and a sealed result directory.
- [x] Add `calibrate` CLI with required method/risk/delta/run-id.
- [x] Run real UCI CIC-CP/H at epsilon .10 and .05 on frozen P3 route.
- [x] Record NULL honestly and report empirical calibration-set acceptance/risk
  separately from formal guarantee; test set remains untouched.

### Task 4: Verification and handoff

**Files:** Create `scripts/run_p4_smoke.ps1`, `scripts/verify_p4.py`, P4 docs/logs.

- [x] Run full tests and simulation in both virtual environments.
- [x] Repeat real calibration from committed code and compare exact results.
- [x] Review high-risk paths and address findings before merge.
- [x] Update progress/limitations/reproducibility, commit `phase-P4: ...`, merge
  to main, and state P5 as the next phase.

## Self-review

All P4 gate requirements map to Tasks 1-3. The highest-risk interfaces and
edge cases are pinned by tests listed in Review Focus. Later P5 method matching
and P7 hardware work are outside this plan.
