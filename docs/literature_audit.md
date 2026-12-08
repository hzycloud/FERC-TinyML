# P0 literature and code audit — 2026-11-04

## Sources and verified boundary

| Source | Evidence inspected | Status / use |
|---|---|---|
| [TinyHAR-UQ](https://www.sciencedirect.com/science/article/pii/S2542660526000193), DOI 10.1016/j.iot.2026.101889 | Publisher abstract and section snippets | INT8 temporal network, exits, evidential heads and streaming conformal sets confirmed. Full method/parameters unavailable (publisher 403). No official repository found by title/GitHub search; absence is not proved. Exact reproduction BLOCKED. Use inspired reconstruction only. |
| [EEFP paper](https://proceedings.mlr.press/v306/kubaty26a.html) | Official PMLR PDF downloaded and text inspected, sections 4.1–4.3 and appendix C | Stopping target, AUROC metric and held-out corrector training verified. |
| [EEFP implementation](https://github.com/gmum/rethinking-calibration-for-eenns) | Official main archive; API revision `c87113e7ab5a5813d0dc3c0c251bb77c859f52c0`; MIT LICENSE read | Local untracked `third_party/rethinking-calibration-for-eenns-main`. Archive/source hashes checked before execution. No upstream code vendored into package. P3 isolated official key-function smoke PASS; full upstream training NOT_RUN. |
| [CIC](https://www.mdpi.com/2571-905x/9/5/109), DOI 10.3390/stats9050109 | Publisher static PDF SHA-pinned; full sections 3.1–3.5, equations 10–14, Algorithm 1 and Theorems 1–2 | Fixed independent grid; ascending sequence; first-failure stop; CP/Hoeffding; NULL and IID scope verified. P4 implementation and mathematical review COMPLETED. Publisher page direct access was rate-limited, while the frozen version-of-record PDF was retrieved. No official implementation verified. |
| [MotionSense](https://github.com/mmalekzadeh/motion-sense) | Official repository at commit `261cb0d60611a049ab38127738e42cc510ed50f4`; raw archive and MIT LICENSE checked | Used as a new confirmation dataset. Raw archive and prepared windows remain outside Git. Seven-role subject split fixed before model/test evaluation. |

## EEFP code mapping

`eval.py::compute_meta_losses(..., failure_prediction=True)` forms stop targets:
current correct OR no future correct exit. All-wrong samples therefore have
positive stop targets. `ComputeSavingAUROCScore.compute` uses the same decision
and `auroc_on_exit_decision`; this is the EEFP metric, not ordinary correctness
AUROC. Last-exit/mixture cases have special NaN handling in that implementation.

`methods/early_exit_meta.py` fits the correction model, while
`methods/early_exit_calibration.py` performs classifier calibration. They are
distinct procedures. `architectures/early_exits/meta_ee_with_history.py` and
`meta_exits/` implement the confidence input/history modules.
`scripts/confidence_correctors/paper_experiments/` contains experiment drivers.
Future exits supply offline target labels only. Low-dimensional HAR correction
or an explicit incremental-cost gate would be our adaptation, not an exact
reproduction of their vision models or a new EEFP definition.

## Open items

- TinyHAR full backbone, loss, streaming update, controller and exact splits:
  NOT_VERIFIED; do not fill them in from conjecture.
- CIC full proof and data/code availability declaration: NOT_VERIFIED in local
  archive. Implement only publisher-verified procedure, document assumptions.
- CMSIS-NN, TFLM operator/target support and hardware capabilities: P7 audit
  pending; no claim of Cortex-M3 optimized kernels yet.
- P3 update: unmodified official key loss/AUROC definitions and original
  EEFlattenMLP optimizer step are now executed and checked (isolated runtime,
  not full upstream training). See `reports/p3_official_audit.json` and
  `docs/p3_method.md`; this supersedes the earlier NOT_RUN runtime note only
  for these key-function checks.
- Source file hashes, retrieval failures and package versions are preserved in
  `reports/`; downloaded papers and code stay outside Git.
