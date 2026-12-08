# P0/P1 executable implementation plan

Spec: `ferc_codex_package/FERC_TinyML_Codex_Execution_Plan.md`.
Use this existing approved design directly, with Python/numpy and pytest for
the P1 gate. Python 3.13 is installed; record tested versions rather than
claiming the suggested 3.11 environment was tested.

- [x] P0: obtain official sources, audit definitions and licenses, record limits.
- [x] Write failing tests for deterministic five-way subject splits, duplicate
  and partial-window cross-split leakage, raw signal shape and train-only stats.
- [x] Implement `data.py`: download with SHA256 pinning, nested UCI ZIP reader,
  deterministic split manifest, normalization, exact window/block overlap audit.
- [x] Implement CLI `data prepare`, `data inspect`, `smoke`, with errors on
  missing data, no silent synthetic fallback, deterministic artifact paths.
- [x] Run real UCI preparation twice and compare manifests; run centroid data
  sanity check on train/select only. Save logs, data checksums and environment.
- [x] Implement WISDM raw parser/windowing after checking official terms;
  preserve sample intervals and never bridge subject/activity/timestamp gaps.
- [x] Test all P1 interfaces, record limitations, commit on phase branch.

Review focus: partial archives fail clearly; changed hashes fail; empty splits
fail; duplicate subjects/overlap fail; malformed or non-finite signals fail.
Later phase tests and deliverables remain governed by the original plan.
