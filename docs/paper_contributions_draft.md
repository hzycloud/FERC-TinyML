# Conditional paper contributions draft

This is conditional language for internal manuscript planning. It does not
establish superiority, priority or a risk guarantee.

## C1: auditable integration of existing components

We construct an auditable pipeline that combines a TinyHAR-UQ-inspired common
INT8 multi-exit backbone with an EEFP-related routing adaptation and complete
frozen-path CIC calibration. TinyHAR-UQ remains cited as inspiration because
its exact architecture and streaming controller were unavailable. EEFP and CIC
remain attributed to their original authors.

## C2: five-seed empirical comparison with explicit NULL accounting

Under subject-disjoint final-test evaluation, the UCI-HAR paired B1-B0
descriptive difference is 0.0434 overall accuracy
(95% CI [-0.0552, 0.1419]), -0.1492 acceptance
(95% CI [-0.2654, -0.0330]) and -0.0428 selective risk
(95% CI [-0.1529, 0.0673]). The small five-seed sample, dependent windows and
multiple comparisons do not establish superiority.

## C3: diagnostic negative result for terminal certification

The predeclared CIC procedure returns NULL for every B2 and P run on both
datasets. We report zero acceptance and undefined selective risk rather than
retuning on final test or replacing NULL with the heuristic threshold. This
negative result isolates the gap between uncertainty ranking and finite-sample
single-label risk certification.

## C4: fresh-dataset mixed confirmation

On MotionSense, P improves acceptance versus B2 in
4/5 seeds and lowers mean MACs in
4/5 seeds, while relative selective risk
improves in only 1/5. Both B2/P policies
remain empirically below the 0.10 target on the five-seed mean, but the
predeclared stability gate fails. This is evidence for a budget-aware
acceptance trade-off, not evidence of stable risk superiority.

## C5: reproducible software deployment artifact

The MotionSense seed-42 complete Q15 B0/B1/B2/P policy is linked for
Cortex-M3 within the 64 KiB Flash and 20 KiB SRAM budgets. Device programming
and verification passed. All
23,490/23,490
fixed replay calls match the host-C policy; maximum stack high-water is
684 of
2048 reserved bytes.

Average timing over all fixed windows is
18.903
ms for B2 and
19.089
ms for P at the reported
72 MHz clock. P uses
0.98% more mean
cycles than B2, so the device evidence does not support a P-over-B2 speed
claim. Energy remains `NOT_MEASURED`, and these device timings do not replace
the five-seed statistical result.

## Unsupported claims

- No state-of-the-art or universal TinyHAR-UQ improvement claim.
- No finite-sample risk guarantee for dependent HAR windows or OOD data.
- No on-device energy claim.
- No claim that the MotionSense selective-risk reduction is stable.
