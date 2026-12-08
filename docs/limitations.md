# Current limitations

- TinyHAR-UQ exact original architecture/controller/streaming parameters remain
  unavailable. Only an inspired reconstruction is permissible at P2.
- CIC full implementation and mathematical review are present in P4. No
  official CIC code implementation was found; the publisher algorithm itself is
  source-pinned and independently implemented.
- EEFP original key-function runtime is now checked in P3 (isolated unchanged
  loss/AUROC definitions and direct original MLP optimizer step). Full upstream
  vision training/reported benchmark reproduction remains NOT_RUN.
- UCI is a preprocessed windowed inertial release. Exact block checks do not
  establish IID or rule out approximate duplicates; session IDs are unavailable.
- WISDM strict timestamp handling heavily reduces usable windows and produces
  absent class support in router-fit. Formal WISDM experimental readiness is
  BLOCKED on a predeclared, defensible development-only sampling protocol.
- Python 3.11, other platforms and a different clean machine remain untested.
  A separate fresh virtual environment on this host passes the locked install
  and all 12 tests (`reports/p1_clean_install.log`, `p1_clean_tests.log`).
- P2 training, QAT and real host INT8 export are implemented and repeated on
  UCI train/model-select. P3 now fits a 106-parameter FP32 host EEFP-related
  correction on independent router-fit subjects; original streaming-CP B1 is
  not completed. P4 implements complete-route CIC-CP/H and its IID validation.
  P5 and P6 are completed; P7 now provides a software-linked representative
  MCU backbone, while P8 paper/reproduction packaging remains pending.
- P2 uses qint8 weights and quint8 activations on oneDNN. Normalization,
  Dirichlet scoring, controller and bias representation retain floating point;
  an integer-only MCU model is not established. Eager QAT/TorchScript APIs emit
  deprecation warnings; retain the tested dependency lock until migration is
  validated. Selective risks are empirical model-select results, not certificates.
- P3 selects route thresholds on model-select, so its reported metrics are
  development measurements. The stop target includes all-wrong samples and
  is not correctness; later CIC must use final uncertainty from the complete
  frozen route. Gate timing is host-only and excludes base normalization;
  nonlinear/top-k costs are not included in analytic linear MAC counts.
- P4 UCI currently returns NULL for every CP/H and epsilon .10/.05 run because
  the fixed first candidate .02 selects zero CIC-cal windows. It is not a
  certified safe policy and must not be described as one. Repairing the grid
  using that calibration set would violate independence; a fresh calibration
  cohort or pre-registered pilot grid is required later.
- CIC finite-sample results are claimed only in IID synthetic experiments.
  Overlapping HAR windows remain dependent. CIC-cal descriptive accuracy is
  not accepted-selective risk or final-test performance.
- P5 B0 is an evidence-mass-inspired reconstruction, not original TinyHAR-UQ
  streaming CP. All P5 numbers are model-select development measurements.
  B2/P currently accept zero windows because CIC is NULL. No P5 result is a
  final-test comparison, statistical significance result, or hardware claim.
- P6 final test also shows B2/P cannot accept predictions because CIC returns
  NULL for all five seeds on both datasets. B0/B1 empirical risks exceed both
  targets in all five seeds; no risk-control claim is possible.
- WISDM has low accuracy and absent router-fit classes, so its P6 results are
  reported as a limited cross-dataset check rather than a deployment protocol.
  Axis loss and synthetic noise are empirical tests; no distribution-shift
  guarantee is claimed.
- The earlier P7 software-only acceptance covered a representative UCI
  seed-42 backbone before the complete-policy hardware run.
- The current P7 hardware image excludes raw IMU acquisition and includes the
  complete B0/B1/B2/P controller for already windowed, normalized and
  quantized input. Raw sensor ingestion remains outside the deployed firmware.
- P8 preserves NULL policies, dependent UCI sampling and WISDM limitations
  while incorporating the separate complete-policy hardware acceptance.
- P8 supplies an artifact bundle and conditional contribution draft, not a
  journal-formatted manuscript. The target journal and template remain
  unselected.
- M1A conformal prediction is a split-conformal reconstruction from public CP
  theory, not a verified copy of the unavailable TinyHAR-UQ streaming CP code.
  The current INT8 smoke uses CIC-cal subjects as a development fit/evaluation
  split and cannot support final coverage or selective-risk claims.
- Conformal prediction-set coverage and CIC single-label selective risk remain
  different statistical targets. Empty prediction sets are part of the current
  empirical output and will be handled by the future EEFP/continue/reject
  controller.
- M1B is an EEFP-inspired adaptation over explicit conformal features, not a
  replay of the original EEFP architecture. Its held-out development result is
  one subject and cannot establish non-inferiority, general MAC savings,
  latency, energy or selective-risk benefit.
- M1B threshold selection and evaluation both come from the earlier
  model-select role, split by subject. A dedicated final `pilot` role is still
  required. Its conformal set coverage is an empirical diagnostic and falls
  below the nominal target on the held-out subject.
- M2 corrects that role limitation with independent pilot, CP-cal and
  CIC-cal subjects and executes the original nine-subject test cohort once.
  The UCI windows overlap and remain dependent, so the CIC output is an
  empirical selective-risk diagnostic rather than a finite-sample HAR
  guarantee.
- M2 uses one backbone seed and one test execution. Its observed B2/P and B0/B1
  differences remain single-seed evidence and must not be described as
  statistical significance, paper-final superiority or hardware efficiency.
- M3 completed five backbone seeds and all ten B2/P CIC calibrations were
  non-NULL. The predeclared stability gate nevertheless failed: P improved
  acceptance and reduced MACs in only three of five seeds. P reduced selective
  risk in four of five seeds and in the subject-cluster aggregate, but the
  empirical test risk exceeded 0.10 on three seeds.
- M3's subject-cluster intervals condition on the five fixed seeds. They do
  not turn the dependent UCI windows into an IID test or support a final HAR
  risk guarantee. UCI multi-seed benefit remains mixed.
- M4A pilot pairing fixes the cost-dominance failure: the corrected route is
  active in 4/5 seeds, one seed falls back to B2, MAC reduction is present in
  4/5 seeds, and mean MACs fall 6.46%. Acceptance improves in only 2/5 seeds
  and risk in 3/5, so the joint stability gate still fails.
- M4A reuses the already exposed UCI test cohort. It is an exploratory
  mechanism check, not confirmatory evidence. WISDM must remain untouched until
  the cost-aware router revision is frozen.
- M4B adds pilot-selected cost weights `{0.5,1,2,4}` to the correction target.
  Risk and MAC improvements each occur in 4/5 seeds, but acceptance still
  improves in only 2/5. The UCI test is reused and exploratory.
- M4B's five-seed P mean has slightly lower acceptance than B2 despite a
  6.80% MAC reduction and 0.00478 lower empirical risk. The subject-cluster
  risk interval includes zero. Stable joint risk/acceptance/cost benefit remains
  unestablished.
- M4C's learned terminal risk score improves B2/P error-ranking AUROC in all
  five exploratory seeds and improves absolute gated performance over M4B.
  Relative to B2, however, P raises empirical risk by 0.00352 and lowers
  acceptance by 0.00129 while lowering MACs by 6.80%.
- M4C still reuses the UCI test cohort. Its AUROC and gated trade-off are
  exploratory; the WISDM study remains required before a confirmatory claim.

- MotionSense is added as the fresh confirmation dataset. Its seven-role split
  is project-defined because the official release has no fixed train/test
  protocol. The split was frozen before model or test evaluation and all roles
  contain all six activities.
- MotionSense windows overlap and remain time-dependent. The zero cross-role
  exact-block result is a leakage diagnostic, not an IID certificate.
- The MotionSense seed-42 smoke confirms pipeline transfer and non-NULL CIC,
  but its P gain is small and empirical risk is slightly higher than B2. One
  seed cannot establish stable improvement.
- The MotionSense five-seed confirmation fails the predeclared stability gate.
  P acceptance and mean MACs improve versus B2 in 4/5 seeds, but relative
  empirical selective risk improves in only 1/5. CIC is non-NULL for all ten
  B2/P calibrations, which establishes neither a HAR risk certificate nor a
  stable risk superiority claim.
- MotionSense cluster-bootstrap intervals condition on five fixed seeds and
  five test subjects. They do not repair overlapping-window dependence or
  establish deployment-wide coverage.
- The hardware validation uses the deterministic MotionSense seed-42 export
  and is not a sixth statistical seed or an aggregate multi-seed model.
- The physical STM32F103C8T6 runs a complete Q15 policy at a firmware-reported
  72 MHz clock. Four golden vectors and a 100-window parity sample match the
  host-C fixed-point policy exactly.
- DWT cycles and stack high-water are measured. Millisecond values are derived
  from cycles and the reported clock, not from an oscilloscope capture.
- The hardware test contains no calibrated energy measurement; energy remains
  `NOT_MEASURED`.

## Five-dataset expansion boundary

- KU-HAR, WISDM-2019, HARTH v2.0, HAR70+ and the three predeclared HHAR
  subject rotations completed five-seed runs from source commit
  `1c62f2096fc1f87184f22ae876f4bbabebdeb21b`. No executed outcome was dropped.
- No dataset meets the predeclared positive-support gate at four of five seeds
  for acceptance, selective risk and MACs, with the accuracy and joint
  non-NULL CIC conditions. None is promoted to the paper's favorable
  cross-dataset evidence.
- HARTH is the strongest near miss: joint non-NULL calibration and MAC and
  accuracy direction hold in 5/5 seeds, but acceptance improves in 3/5 and
  selective risk in only 1/5. Mean empirical risk rises from 0.0180 to 0.0196.
- WISDM-2019 has joint non-NULL calibration in 5/5 seeds. Its mean acceptance
  and MACs improve slightly and mean empirical risk falls from 0.1387 to
  0.1371, but the direction is not stable: acceptance improves in 2/5 seeds,
  risk in 1/5 and MACs in 3/5. The subject-cluster intervals include zero.
- KU-HAR remains at chance-level accuracy with NULL calibration in 5/5 seeds.
  HAR70+ has joint non-NULL calibration in only 1/5 seeds and does not improve
  risk or accuracy stably. HHAR has low absolute accuracy, NULL calibration in
  most seeds and no passing rotation.
- All real-data results remain dependent-window empirical diagnostics. They
  provide neither an IID HAR risk certificate nor a basis for cross-dataset
  raw-accuracy ranking.
