# Frozen final method specification

## Research objective

The project builds a complete MCU reliable-inference framework inspired by the
TinyHAR-UQ problem setting. It targets the same functional goal: an INT8
multi-exit HAR system that exposes uncertainty, chooses when to stop computing,
and decides whether a final single-label prediction can be returned. It does
not claim numerical parity or superiority over the 2026 reference article.

The method is:

```text
INT8 multi-exit backbone
→ Dirichlet evidence
→ original conformal prediction set
→ EEFP-inspired lightweight score correction
→ stop/continue decision under resource budget
→ terminal prediction and risk score
→ CIC fixed-sequence accept/reject gate
```

## Responsibility boundary

- **EEFP-inspired module:** corrects the current-exit conformal score using
  evidence, set characteristics and continuation cost; it controls whether to
  continue computing.
- **CIC module:** certifies the terminal single-label risk of a frozen complete
  route; it controls whether the final label is accepted.
- **Conformal prediction:** produces set-valued uncertainty and coverage
  diagnostics. Set coverage is never presented as CIC selective risk.
- **Backbone:** remains a common TinyHAR-UQ-inspired INT8 multi-exit model for
  all compared variants. Exact original replication is not claimed because the
  official implementation is unavailable.

## Data roles

The final protocol requires independent roles:

1. `train`: network training and train-only normalization.
2. `router_fit`: EEFP-inspired corrector fitting.
3. `pilot`: predeclared risk-score and candidate-threshold design.
4. `model_select`: route-budget/model selection.
5. `cp_cal`: conformal quantization, independent of EEFP fitting.
6. `cic_cal`: complete frozen-policy risk certification.
7. `test`: one-shot final evaluation after all parameters are frozen.

No subject may appear in more than one role. Until the pipeline creates a
separate `cp_cal` role, conformal runs are development-only.

## Statistical boundaries

- Split conformal sets use `1 - p_y` scores and the finite-sample quantile
  `ceil((n+1)(1-alpha))`, with `qhat=1` when that index exceeds `n`.
- Threshold inclusion uses `<=`.
- CP exchangeability is required for finite-sample set coverage.
- CIC requires IID calibration/deployment pairs for its finite-sample
  selective-risk statement.
- Overlapping HAR windows and OOD conditions receive empirical diagnostics
  only.

## Completion gates

The final method is complete only when all of the following are demonstrated:

- the online graph executes all early-exit, continue, accept and reject paths;
- at least one independent CIC calibration returns a non-null threshold;
- held-out test evaluation contains actual accepted samples;
- prediction-set coverage and size are reported separately from selective risk;
- a matched baseline comparison shows at least one reproducible efficiency or
  reliable-acceptance benefit;
- the frozen network, conformal parameters, EEFP parameters and CIC threshold
  execute consistently on the MCU;
- hardware timing, memory, stack and energy claims are based on real
  measurements, otherwise marked `NOT_MEASURED`.

## Current implementation checkpoint

M1A now provides the split-conformal primitive and a development holdout
smoke. Final-protocol eligibility remains false until the data pipeline
supplies separate `pilot` and `cp_cal` roles. The current CIC-cal development
split cannot be reused as final CP evidence.

M1B now supplies the online EEFP-inspired correction of the current conformal
score. Its correction is trained from router-fit observations, uses current and
past features only, and enforces the remaining MAC budget. A development
held-out UCI subject observes a 14.74% lower mean MAC count with a 0.00262
accuracy decrease, so it is a trade-off observation rather than a final benefit
claim. The terminal route is not yet passed to a fresh CIC calibration.

M2 now provides independent pilot, CP-cal and CIC-cal roles and runs the frozen
B0/B1/B2/P policies once on the original UCI test cohort. CIC is non-NULL for
B2 and P. On 2,947 test windows, P obtains 0.8222 acceptance and 0.07883
empirical selective risk at 33,657.66 mean total MACs. Against B2, acceptance
rises by 3.66 percentage points, empirical risk falls by 0.00454 and mean MACs
fall by 6.84%. The windows are dependent and the study is single-seed, so this
is not yet a paper-final or finite-sample HAR guarantee.

M3 repeated the complete frozen protocol for seeds 42-46. All B2/P CIC
calibrations returned non-NULL and P lowered risk in four of five seeds, but
the predeclared stability gate failed because acceptance and MAC improvements
held in only three of five seeds. The UCI result is therefore mixed rather than
paper-final.

M4A adds a paired pilot gate and B2 fallback. In an exploratory UCI replay,
EEFP activates in four of five seeds and lowers mean MACs by 6.46%, but
acceptance improves in only two seeds and risk in three. The paired gate solves
the cost-dominance symptom but not the underlying mismatch between repair
prediction and cost-adjusted route benefit.

M4B introduces a pilot-selected cost-weight grid for the correction target.
EEFP activates in all five exploratory seeds. Risk and MACs improve in 4/5,
accuracy remains within tolerance in 5/5 and CIC is non-NULL in 5/5, but
acceptance improves in only 2/5. The joint stability gate remains failed.

M4C replaces the terminal CIC score with a 13-parameter router-fit error-risk
model. Terminal-error AUROC rises in all five seeds and absolute B2/P gated
performance improves over M4B. P remains a cost/risk trade-off against B2, so
the joint stability gate remains failed.

M5 adds official MotionSense as a fresh confirmation dataset. Its seed-42
frozen smoke completes with non-NULL B2/P CIC. P's acceptance is 0.277
percentage points higher and empirical risk 0.579 points higher than B2 while
MACs fall 0.599%. Five-seed MotionSense confirmation remains outstanding.
