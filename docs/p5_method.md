# P5 four-way matched ablation

## Comparison design

P5 is a 2×2 factor experiment over one frozen P2 INT8 multi-exit model and one
frozen P3 router:

| Group | Route factor | Terminal single-label decision |
|---|---|---|
| B0 | evidence-mass proxy | fixed mass heuristic, threshold .4 |
| B1 | EEFP-related adaptation | fixed mass heuristic, threshold .4 |
| B2 | evidence-mass proxy | fixed-sequence CIC-CP |
| P | EEFP-related adaptation | fixed-sequence CIC-CP |

B0 and B2 use the selected `evidential_mass` route score; B1 and P use the
selected EEFP-related score. Route thresholds, router parameters, per-sample
MAC budget, CIC candidate grid, seed, subject split and backbone export are
shared. No group trains or replaces the backbone.

B0 is named **TinyHAR-UQ-inspired reconstruction / evidence-mass proxy**.
TinyHAR's full controller and original streaming-conformal implementation were
not available, so calling this exact TinyHAR replication or reporting
prediction-set coverage would be false. For a common comparison, every group
returns either one final class or abstains; acceptance-conditioned error uses
that single final class. Conformal set coverage is not reported as selective
risk.

The mass heuristic uses `U <= .4`, where U is final-exit evidential mass. CIC
variants independently calibrate complete base or EEFP routes on CIC-cal; it
would be invalid to concatenate per-exit CIC results. If CIC returns NULL,
every model-select row is rejected. The code has no fallback to .4.

## Data and evaluation isolation

The model-select role supplies the 992 common prediction IDs. B0/B1 route
thresholds and the overall MAC ceiling were chosen on this role in P3, so their
P5 metrics are development measurements with selection optimism. B2/P use
separate CIC-cal responses for terminal calibration, but their route selection
also occurred on model-select. Final-test rows remain untouched and all variant
metrics set `final_test_evaluated=false`.

Every variant lazy-routes the same ordered model-select windows. Predictions
store source ID, subject, label, prediction, final-exit uncertainty, error,
exit, route/gate/total analytic MACs, acceptance and fixed policy metadata.
`metrics.json` is computed from those stored arrays. `predictions.parquet`
provides a checkable row-level artifact, while configurations and manifests
record seed, source revision, parent/data hashes and child SHA256s.

## Current real result

With the accepted P2/P3 parents, B0/B1 use the same fixed .4 terminal rule.
B2/P both return NULL because their independently calibrated routes have the
same predeclared CIC `.02` first candidate with zero selected CIC-cal windows.
Their acceptance on model-select is therefore exactly zero. No threshold was
relaxed to obtain a non-null outcome.

The observed B1 route reaches a different development accuracy and analytic
cost than B0. These factor contrasts are recorded as engineering results, not a
statistical claim; P6 must repeat training/routing over seeds and reserve final
test for a frozen protocol. Hardware time, Flash, SRAM and energy remain
unmeasured. Complete final-test results and publication figures are outside
this gate's artifacts.
