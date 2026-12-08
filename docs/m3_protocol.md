# M3 five-seed UCI stability protocol

## Frozen design

The M3 study predeclares five training seeds:

```text
42, 43, 44, 45, 46
```

Every seed uses the same training configuration, UCI subject roles, common
INT8 multi-exit architecture, `alpha=0.10`, CIC `epsilon=0.10`,
`delta=0.05`, route-threshold grid, pilot CIC quantiles and test subjects.

The study never selects a favorable seed, drops a NULL result or changes a
threshold after observing test predictions.

## Per-seed pipeline

For each seed:

1. train the FP32 backbone;
2. perform QAT and export static INT8 weights and parity vectors;
3. fit the EEFP-inspired correction only on router-fit subjects;
4. select base/corrected route stop thresholds only on pilot subjects;
5. fit CP thresholds only on `cp_cal`;
6. derive CIC candidate sequences only from pilot terminal scores;
7. calibrate B2 and P separately on `cic_cal`;
8. write and hash `frozen_policy.json`;
9. evaluate B0/B1/B2/P once on the original test subjects.

## Statistical summary

Test windows are dependent. The analysis first computes metrics by test
subject, then performs a subject-cluster bootstrap over the nine test subjects:

- resample subject IDs;
- include every seed for each resampled subject;
- report percentile 95% intervals from 2,000 replications with the
  predeclared bootstrap seed `20261105`;
- keep window-level values as descriptive information only.

## Stability criteria

At least four of five seeds must satisfy each of:

- P acceptance exceeds B2 acceptance;
- P selective risk is below B2 selective risk;
- P mean total MACs are below B2 mean total MACs;
- P accuracy is no more than 0.01 below B2 accuracy;
- both B2 and P CIC calibrations are non-NULL.

The criteria are directional implementation-stability gates. Passing them does
not establish a HAR finite-sample risk guarantee or statistical significance.

## Outputs

- `results/<study-id>/summary.json`
- `results/<study-id>/summary.md`
- `results/<study-id>/seed_metrics.csv`
- `results/<study-id>/subject_metrics.csv`
- `results/<study-id>/subject_cluster_effects.csv`

The final study directory must remain reproducible from the five M2 run
manifests and their frozen policy hashes.
