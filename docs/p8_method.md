# P8 reproducible paper artifact method

## Evidence boundary

P8 reads committed result summaries and acceptance JSON. It does not load
ignored checkpoints, rerun final-test inference or reinterpret model-select
results as test evidence. The committed source set includes:

- P6 five-seed summary, 80 seed rows, robustness and paired effects;
- P6 and P7 clean acceptance records;
- P2/P3/P5 experiment provenance;
- the locked dependency list, P6 configuration and four validated figure
  families.

P6's acceptance hash was captured with Windows CRLF line endings while the
committed CSVs use normalized LF. The P8 builder accepts only the exact raw or
canonical LF/CRLF variants of the same recorded text hash, then hashes the
actual committed LF source in `papers/result_index.json`.

## Deterministic generation

`ferc_tinyml.paper_artifacts` validates column presence, row counts, dataset and
variant coverage, NULL acceptance and hardware status before rendering. A run
produces:

- primary and sensitivity result CSVs;
- robustness and paired-effect CSVs;
- dataset-split, experiment-setup, hardware-resource, source-license and
  claim-evidence CSVs;
- matching `booktabs` three-line LaTeX tables;
- `reports/results_summary.md`;
- `docs/paper_contributions_draft.md`;
- all four P6 figures in SVG/PDF/PNG;
- three generated SVG diagrams for method flow, claim status and MCU resources;
- figure and result SHA256 manifests.

No timestamp, host path or current Git revision is embedded in generated
content. Source revisions come from the frozen P6/P7 acceptance records. This
keeps later clean commits from changing otherwise identical artifacts.

`python3 -I scripts/run_p8.py --check` rebuilds into a temporary directory and
requires byte equality for every generated file. `scripts/run_p8_smoke.sh` and
`.ps1` invoke this check and write `reports/p8_acceptance.json`.

## Claim discipline

The generated contribution draft uses conditional language. It reports the
paired B1-B0 differences but does not call them superiority because the study
has five seeds, dependent windows and multiple comparisons. B2/P remain visible
as zero-acceptance NULL policies with undefined selective risk. WISDM remains a
limited cross-dataset result.

The P7 hardware boundary is explicit: Flash and static SRAM are link-time
values; programming, on-device parity, stack high-water, cycles, latency and
energy remain `NOT_MEASURED`.

The target journal template is not selected, so this phase supplies an
auditable contribution draft, tables and figures rather than fabricating a
journal-specific complete manuscript.
