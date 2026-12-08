# External baseline method audit

Date: 2026-11-12. Scope: a five-class comparison on the frozen MotionSense
seven-role protocol. The machine-readable manifest is
`src/ferc_tinyml/external_sources.py`.

## Execution boundary

These are executable HAR adaptations. None is a reproduction of the source
paper's reported benchmark or complete architecture. Every result must retain
the method ID and its adaptation label. The comparison uses the same frozen
INT8 backbone seeds and the subject roles already archived by M5.

## Audited methods

1. **BranchyNet entropy early exit.** The normalized entropy of the current
   exit is compared with a threshold fixed on development data. Routing stops
   at the first threshold crossing and uses no future exit. Chainer code and the
   original image architectures are outside this port.
2. **SelectiveNet-style adaptation.** A coverage-constrained selection head is
   fitted over frozen features. This is a post-hoc adaptation because the
   original backbone and selection head are not jointly trained end to end.
3. **Last-layer Laplace adaptation.** A linear terminal model is fit on
   router-fit features, followed by a diagonal Laplace posterior. Scores use
   predictive uncertainty. This is a last-layer HAR adaptation, not a full
   Laplace library run.
4. **EEFP-motivated stopping correction.** The existing source-audited P3/P4
   implementation predicts the value of continuing. Future correctness is used
   to construct offline fitting targets only. EEFP AUROC is a diagnostic of the
   resulting routes, never a baseline method.
5. **SGR selective classification.** A confidence-rate threshold is fixed using
   development outcomes and the requested risk limit. If no threshold is
   supported, it rejects every sample. No correlated-window IID guarantee is
   attached.

## Source status

| Method | Primary source | Source code | License status |
|---|---|---|---|
| BranchyNet | arXiv 1709.01686 | `kunglab/branchynet` @ `a33d136` | no license file noted |
| SelectiveNet | PMLR 97:2151 | `geifmany/selectivenet` @ `a6d0a8f` | no license file noted |
| Laplace Redux | arXiv 2106.14806 | `runame/laplace-redux` @ `ac4ee15` | repository checked; package reuse not implied |
| EEFP | PMLR 306:61372 | `gmum/rethinking-calibration-for-eenns` @ `c87113e` | MIT |
| SGR | NeurIPS 2017 | paper only | paper only |

The PDF and repository files are retained under ignored `.work/` for audit and
are not redistributed. Exact source hashes and commit revisions are in the
executable method manifest. L2W-DEN remains a sixth source-audited candidate;
it requires retraining and is not counted as executed until that run exists.
