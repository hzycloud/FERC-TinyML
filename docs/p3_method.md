# P3 EEFP verification and HAR routing adaptation

Source: [Kubaty et al., ICML 2026](https://proceedings.mlr.press/v306/kubaty26a.html)
and the official [MIT repository](https://github.com/gmum/rethinking-calibration-for-eenns),
commit `c87113e7ab5a5813d0dc3c0c251bb77c859f52c0`.

## Original definition and executed scope

The stop label at exit m is one if the current prediction is correct OR no
future exit will be correct. All-wrong samples have positive stop labels: further
compute cannot rescue them. EEFP evaluates ranking of this stop event via AUROC;
it is not ordinary failure/correctness AUROC. The paper also fits a separate
meta-classifier to this target; history/top-k confidence inputs are permitted.

The executable official audit verifies the frozen archive hash and exact bytes
of eval.py, confidence_modules.py and LICENSE. It compiles selected original AST
definitions without rewriting their bodies, executing compute_meta_losses,
ComputeSavingAUROCScore and dependencies with actual torch and sklearn. All
eight three-exit correctness patterns are tested. BCE gradients recover original
targets, compared exactly with the independent implementation. AUROC ties are
checked against our rank-based calculation. Official mixed-exit AUROC returns
NaN by design; we therefore report per-exit stop-target AUROC, with NULL for a
single-class target. Original EEFlattenMLP is imported directly and performs a
real BCE/Adam update. No mock criterion or substituted upstream implementation
is used. Unrelated accelerator/vision/Slurm imports are intentionally excluded.
This is an isolated key-function smoke, **not** full original vision training or
reproduction of published benchmark numbers. Original MIT license is retained
beside the downloaded files; no upstream code is vendored into the package.

## Adaptation choices fixed before the real run

The accepted P2 actual INT8 network and train normalization remain frozen.
Only router-fit subjects (985 UCI windows) train the two correction heads. At
each of the first two exits we select its top-three Dirichlet-probability
classes, gather those same class probabilities from already visited exits,
concatenate them in head order, then use Linear/ReLU/Linear with hidden width 8.
This ordering/size and the Dirichlet inputs are project choices, not exact
official corrector reproduction. BCEWithLogitsLoss uses offline all-exit stop
labels; 100 full-batch Adam epochs at .01, seed 42. The final exit has no MLP
because its stop target is identically one. The two heads total 106 FP32
parameters / 424 bytes of raw parameter payload. Their linear MAC counts are
32 and 56, excluding top-k, gather, bias, ReLU and sigmoid operations.

Four score controls share a strictly increasing preset threshold grid
(.1,.3,.5,.7,.8,.9,.95,.99), per-sample backbone budget (visited deepest exit),
and terminal mass acceptance rule (mass<=.4): max Dirichlet probability,
1-normalized entropy, 1-evidential mass, and learned stop score. Max Dirichlet
probability is explicitly not mislabeled as raw-logit max-softmax: P2 exports
nonnegative evidence and does not preserve original pre-ReLU logits.

All candidate trajectories are simulated offline from frozen model-select
outputs. Select maximum overall accuracy among candidates whose mean analytic
backbone MACs **plus learned MLP MACs** do not exceed visited exit-2 cost 43664;
ties prefer fewer MACs, then smaller threshold. No feasible candidate returns
NULL, with no relaxed constraint. The budget is explicitly a backbone-only
per-sample cap; learned-gate overhead is separately included in mean feasibility.
These MACs exclude nonlinear/scoring overhead, so are not a complete energy or
cycle budget. The original EEFP target does not distinguish whether rescue is
at the next exit or the last; no explicit expected-next-exit-benefit model is
claimed here. This implementation uses stop confidence plus frozen MAC budget.

Every selected policy is then run through the actual lazy online iterator, and
exits, final predictions, mass scores and accept decisions must match the offline
simulation exactly. Tests prove an early decision never evaluates future stages.
The current/history-only MLP never receives labels or future outputs online.
At final exit/budget exhaustion it falls back to the current prediction, while
terminal mass independently decides acceptance. Gate timing includes feature
construction, MLP/scoring and scalar extraction, excluding backbone and the base
Dirichlet normalization; host total timing includes the Python route/controller.
It is not MCU timing. Final uncertainty for future CIC is evidential mass,
**not** 1-stop_score: stopping because all future predictions are wrong does
not justify accepting the current label.

## Interpretation and persistence

Parent P2 manifest/artifacts, dataset manifest/hash and normalization identity
are verified before fitting. Parent artifacts are checked again and backbone
outputs compared before/after. New P3 folders cannot overwrite parent or prior
runs. Source/dependency snapshots, data/parent hashes, epoch losses, all grid
outcomes, scores/targets, selected trajectories and router weights are archived.
No calibration or final-test predictions are computed. Repeated same-seed runs
must reproduce learned parameters, losses, candidate metrics and trajectories;
host timing is not expected to reproduce exactly.

This is the independently runnable **B1 routing component** with a documented
mass-heuristic terminal policy, not the completed original streaming-CP B1.
Streaming set reproduction/terminal policy matching remains for P5 and is
limited by unavailable original TinyHAR details. Model-select figures are
optimistic development measurements because thresholds are selected there;
they cannot be called final-test comparisons or risk certificates. P4 must
calibrate the frozen complete route using independent CIC-cal subjects and
the actual deployed final score; its terminal rule replaces the heuristic as
specified there. FP32 router-to-MCU mapping/quantization remains P7 work.
