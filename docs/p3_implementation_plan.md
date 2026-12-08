# P3 EEFP verification and HAR adaptation plan

Approved design: execution plan P3; build directly on the accepted P2 INT8
export, without changing its weights. This is a HAR adaptation of the official
stop-target correction, not a new EEFP algorithm or complete original demo.

- [x] Execute original official compute_meta_losses and AUROC code using
  isolated, unmodified AST definitions with actual torch/sklearn dependencies;
  directly import original EEFlattenMLP and run a real optimizer step. Verify
  executed files against the SHA-pinned source archive and preserve license.
  Full upstream ImageNet/Slurm training is not being claimed.
- [x] Test stop target current-correct OR no future-correct, including all-wrong
  and all-correct inputs, single-class AUROC NULL, history alignment and no
  access to uncomputed future exits; require true lazy online routing.
- [x] Implement a two-head small MLP (top-3 aligned probabilities/history,
  hidden width 8) over frozen INT8 Dirichlet outputs. Train BCE only on
  router-fit subjects. Final exit has no unnecessary always-one MLP.
- [x] Compare max probability, negative normalized entropy, evidence certainty
  and EEFP-related stop scoring. Fixed threshold grid and MAC-profile/budget;
  select overall accuracy under a predeclared mean MAC limit on model-select.
  Same controller budget and terminal mass-acceptance rule for all score methods.
- [x] Record target AUROC separately from correctness AUROC: stop scores are
  not probabilities of correctness. Expose final uncertainty as evidential
  mass for future complete-policy CIC, not 1-stop_score.
- [x] Add `fit-router --method eefp --run-id <P2 ID>` and `audit-eefp` CLI.
  Store new independent P3 runs; never modify a sealed P2 run. Check all
  input/parent hashes, data/split/normalizer identity and frozen outputs.
- [x] Capture epochs, source snapshots, parent/source references, hashes,
  selected policies, all candidate outcomes, predicted exits and labels,
  parameter count, per-gate host timing and analytic MLP MAC overhead.
- [x] Real UCI run twice with fixed seed; test exact router/output parity,
  full suite and independent review; log failures and commit P3.

Default choices made before model-select outcomes: 100 full-batch Adam epochs,
lr .01; threshold grid .1,.3,.5,.7,.8,.9,.95,.99; maximum per-sample backbone
budget exit 3, mean backbone-MAC ceiling equal to visited exit 2. MAC profile is
analytic, not fake hardware measurement. Additional gate MACs are reported
separately and included in the selection ceiling for the learned adapter.
Terminal acceptance uses frozen P2 mass threshold .4, without risk guarantee.
No calibration/test predictions or model updates are permitted. A feasible
candidate may not exist: record NULL rather than relax the MAC ceiling.
