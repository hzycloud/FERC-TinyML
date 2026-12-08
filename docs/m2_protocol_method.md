# M2 frozen EEFP-CIC protocol

## Purpose

M2 connects the previously separate pieces into one frozen decision pipeline:

```text
INT8 multi-exit backbone
-> Dirichlet prediction sets
-> EEFP-inspired corrected score
-> pilot-selected stop threshold
-> pilot-fixed CIC threshold sequence
-> CIC calibration on the complete frozen route
-> one-shot test accept/reject
```

The test set is opened only after the model, conformal thresholds, route
thresholds, corrector and CIC candidate sequence have been written and hashed.

## Subject roles

The final UCI role map preserves the 12 subjects used to train the frozen P2
backbone and the original nine test subjects:

| Role | Subjects | Windows |
|---|---|---:|
| train | 1, 6, 11, 14, 16, 17, 21, 23, 25, 26, 27, 30 | 4,385 |
| router-fit | 8, 19 | 641 |
| pilot | 3, 29 | 685 |
| model-select | 5 | 302 |
| CP calibration | 7, 28 | 690 |
| CIC calibration | 15, 22 | 649 |
| test | 2, 4, 9, 10, 12, 13, 18, 20, 24 | 2,947 |

Every subject belongs to exactly one role. The final split therefore adds
independent `pilot` and `cp_cal` roles while preserving both the frozen training
cohort and test cohort.

## Route construction

The P2 INT8 backbone and all three Dirichlet exits are frozen. M1B is retrained
only on router-fit subjects using the future-repair target. Per-exit split
conformal thresholds are fit only on `cp_cal`.

The base and corrected route thresholds are selected on `pilot`, subject to the
mean total-MAC limit of 43,664. Model-select is retained as an untouched
development evaluation and is not used for threshold selection.

## CIC candidate sequence

After the route thresholds are frozen, terminal scores on the pilot cohort
define two independent candidate sequences from the predeclared quantiles
`0.10, ..., 0.90`. The sequences depend only on pilot scores.

For B2 and P, CIC traverses the corresponding increasing sequence from the
first candidate. At each threshold it counts accepted terminal predictions
`n` and errors `m`, computes the one-sided CP upper bound, and stops at the
first uncertified threshold. A NULL result rejects every prediction.

The development test uses `epsilon=0.10`, `delta=0.05`. Neither value is
relaxed after observing CIC or test outcomes.

## Four variants

- **B0:** base conformal score route, no CIC gate; every terminal prediction is
  accepted.
- **B1:** EEFP-corrected route, no CIC gate; every terminal prediction is
  accepted.
- **B2:** base conformal route followed by CIC.
- **P:** EEFP-corrected route followed by CIC.

All variants use the same backbone, test subjects, route budget and selected
pilot-produced stop/candidate parameters for their respective policy.

## Claim boundary

The complete UCI test executed once for seed 42. This establishes that the full
software path runs on real held-out rows and that CIC can return a non-NULL
threshold. It does not establish a HAR finite-sample guarantee because
overlapping windows and within-subject dependence violate the IID deployment
assumption. The result is not yet paper-final because the retrained backbone and
route need multiple seed repetitions.
