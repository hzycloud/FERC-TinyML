# M1B EEFP-CP Implementation Plan

**Goal:** make the EEFP-inspired controller consume the existing conformal
score and prediction set explicitly, while preventing future-exit information
from leaking into online routing.

## Tasks

- [x] Write RED tests for future-gain targets, future-information isolation,
  bounded correction, budget routing, threshold selection and synthetic
  learnability.
- [x] Implement the online feature schema and future-gain target.
- [x] Implement the 20-parameter linear correction model and deterministic fit.
- [x] Implement corrected-score routing under a per-sample budget.
- [x] Run a real UCI INT8 development smoke on the sealed P2 model.
- [x] Verify subject-disjoint roles and absence of final-test access.
- [x] Run focused tests, full tests, verifier and P8 artifact check.
- [x] Commit `phase-M1B: correct conformal scores with EEFP routing`.
- [x] Record a clean-checkout rerun after commit.

## Acceptance boundary

The development run may report an observed accuracy/MAC trade-off. It cannot
support a final selective-risk guarantee, a general cost reduction claim or a
TinyHAR-UQ comparison.
