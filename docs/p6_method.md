# P6 five-seed final-test and robustness protocol

## Frozen design

P6 trains the same TinyHAR-UQ-inspired three-exit INT8 CNN for UCI-HAR and
WISDM with model seeds 0–4. The subject split remains the earlier seed-42
partition for every run, so seed variation measures training/reselection
variability rather than changing test subjects. For each seed:

1. P2 performs FP32 warmup, QAT, INT8 conversion and export using train only.
2. P3 fits the EEFP-related router using router-fit only and selects route
   thresholds on model-select under the shared MAC constraint.
3. Separate CIC-CP policies are fit on CIC-cal for base-evidence-mass and EEFP
   routes, at epsilon .10 and .05.
4. Only after all models and thresholds are frozen are final test windows read.
5. B0/B1/B2/P are evaluated with identical test IDs, backbone and route budget.

B0 is an evidence-mass-inspired TinyHAR proxy, not the unavailable original
streaming conformal implementation. B0/B1 use the fixed terminal threshold .4;
B2/P use final-exit evidential mass with certified CIC thresholds or reject all
rows when CIC is NULL. No variant reuses a calibration row or changes a policy
after seeing test output.

## Metrics and robustness

Primary results use epsilon=.10; epsilon=.05 is a sensitivity analysis. For
each seed and condition, metrics include overall accuracy, acceptance rate,
empirical selective risk among accepted predictions, exit histogram, analytic
mean MACs, AURC, CIC null status and host-only p50/p95 route latency. Across
five seeds, the study writes mean, standard deviation and 95% t confidence
intervals without dropping NULL seeds. It also writes paired B1-B0 and P-B2
differences, Cohen's d_z and paired t-test p-values; five seeds are a small
sample, so these are descriptive rather than a strong significance claim.

AURC sorts final evidential mass ascending and integrates cumulative error over
acceptance coverage using trapezoids with the origin included. It is an
uncertainty-ranking metric independent of CIC acceptance. Prediction-set
coverage is not reported.

Robustness uses test-only transformations fixed before evaluation: normalized
Gaussian noise with std .10 and complete loss of input axis 0 (represented as
zero after train normalization). Both preserve labels and frozen thresholds.
The wearable-placement shift is unavailable in the released CIC split and is
not simulated as if observed. OOD/noise results remain empirical and carry no
CIC guarantee.

## Dataset boundaries

UCI uses nine preprocessed inertial channels; windows overlap and are not IID.
WISDM uses three accelerometer channels and the prospective split has the P1
class-support limitation (router-fit lacks Sitting). Its five-seed results are
reported to satisfy the cross-dataset protocol but are marked as limited; the
test partition is not changed to repair this.

All latency values are host Python/oneDNN wall-clock measurements. MCU
latency, cycles, Flash, SRAM and energy are NOT_MEASURED. No P6 result is a
hardware claim or a standard-IID risk guarantee.
