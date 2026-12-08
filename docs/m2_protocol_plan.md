# M2 Frozen Protocol Implementation Plan

- [x] Define an exhaustive, subject-disjoint seven-role map.
- [x] Preserve the frozen P2 train subjects and original test subjects.
- [x] Fit CP thresholds only on `cp_cal`.
- [x] Select route budgets only on `pilot`.
- [x] Preserve model-select as an untouched development evaluation.
- [x] Fix CIC candidate thresholds from pilot terminal scores.
- [x] Calibrate B2 and P separately on complete frozen `cic_cal` routes.
- [x] Write and hash the complete policy before opening test rows.
- [x] Run B0/B1/B2/P once on the real UCI test cohort.
- [x] Verify artifact hashes, role isolation, freeze hash and threshold
  application.
- [x] Repeat the frozen protocol from a clean checkout with identical metrics.
- [ ] Repeat the final pipeline over the required multi-seed study.
- [ ] Export the finalized policy to STM32 with updated golden vectors.

The single-seed run is an implementation checkpoint. It does not replace the
multi-seed paper experiment.
