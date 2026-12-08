# P15 project closure

Date: 2026-11-19. Fixed title:
《面向资源受限微控制器的失败感知早退与风险校准选择性推理方法》.

All currently executable registered P15 experiments are complete. The final
seal is `reports/p15/final_freeze.json` (mirrored under results/p15). Until
that file exists and its checks pass, this report alone is not a completed
seal. Once present, P15 is the final optimization round; no P16 or renamed
optimization, expanded grid or model reselection is permitted.

## What actually completed

- Prospective protocol/config seal before new experiments; commit c8eb453.
- Real72MHz component costs on32 router-fit inputs,4 warmup and3 repetitions.
- MotionSense seeds42–46, exactly120 finite policy candidates and20 weight
  sets; all25 selected new-policy CIC results non-NULL. References retained:
  B0/B1/B2/P-old/Full; no P-old overwrite.
- Fifty native software test rows and140 frozen development-target matching
  rows; actual test residuals preserved, no test threshold adjustment.
- Seed42 Q15 export and recalibration for all five selected families.
  Independent Python/Host-C agreement on23490 decisions and126846 features.
- Actual4698-input, ten-mode replay:588/588 batches,46980 calls, all decision
  fields/evidence agree with Host-C. The21 earlier validated batches were
  authenticated and resumed after external interruption; incomplete attempts
  are retained, not pooled into the final cohort.
- Complete65536-byte Flash restoration and equality at SHA256
  `1b9536a759124596a175b01da23e86cb03eac479121616bd05883c4ddce5d8bf`.
- Diagnostic image:10914B Flash,15320B static SRAM,404B observed stack peak
  across replay segments;2048B reserved. These shared ten-mode resources are
  not isolated single-policy production minima.
- Final full test suite:453 passed,175 dependency warnings, exit0. Pip check
  passed. All red/green tests and earlier successful suites are retained.
- Five required research reports, protocol-audit addendum, full Chinese and
  English nine-section drafts, four bounded contributions, A–E evidence index,
  six-figure/six-table plan, three actual data figures with source/QA, and
  initial-submission readiness checklist.

## Final result and decision

|Endpoint, seed42 actual device|B2|P15-Final|Final−B2|
|---|---:|---:|---:|
|Correctly accepted inputs|3670|3670|0|
|Wrongly accepted inputs|275|256|−19|
|Acceptance %|83.9719|83.5675|−0.4044pp|
|Selective risk %|6.9708|6.5206|−0.4502pp|
|Mean cycles|1367132.02|1353065.82|−1.0289%|
|p95 cycles|2980059.00|3111804.25|+4.4209%|

The registered descriptive three-primary-endpoint condition is PASS on this
fixed, exposed cohort/one board. It is not universal superiority: p95 is worse,
Final correctly accepts four fewer inputs than P-old, and the deployed Final
has lambda=0. No isolated nonzero-cost-penalty benefit, significance,
independent generalization or energy saving follows from this point.
Software five-seed mean gains are a separate protocol, with seed reversals.

P15-Final remains the preselected named final candidate; all other results,
including favorable alternative family points, remain in the report without
test-driven reselection. P-old is preserved as a historical formal reference.
Algorithm optimization now ends regardless of these mixed results.

## Non-completed external or out-of-protocol work

|Item|Status|Boundary|
|---|---|---|
|New unexposed final subjects/sessions|BLOCKED|Existing subjects cannot be relabeled independent; evaluate fixed policies only if new data arrives|
|P15 sensor energy protocol|NOT_MEASURED|No P14 proxy copied into P15, no Joule conversion|
|Absolute energy/Joules per inference|NOT_ESTABLISHED|Traceable voltage reference unavailable; existing DMM is insufficient for the prior gate|
|Strict equal-test-average-cycle policy experiment|NOT_EXECUTED|Not in the finite registered experiment; no post-test budget tuning added|
|True IMU end-to-end and multi-board replication|NOT_MEASURED|Host-normalized replay is not sensor end-to-end operation|
|Exact original TinyHAR replication|UNAVAILABLE_MATERIAL|Reconstruction label retained; no invented comparison|
|Actual SCI submission|BLOCKED_AUTHOR_INPUT|Journal, authorship, permissions, availability/license and declarations need confirmation|

These gaps do not authorize a new algorithm round. Historical P13 is a4698
window replay; P14 is a different256-input instrument-relative protocol.
They are not joint risk–energy observations. HAR window CP values remain
empirical diagnostics under unestablished IID assumptions.

## Audit and provenance

The original Q15 exporter did not write its pilot-grid seal before loading
calibration outputs and materialized test arrays early. Independent audit
reproduces pilot-only grids, CIC arithmetic and unchanged policy parameters,
but cannot retrospectively create that chronological seal. See
P15_Protocol_Audit_Addendum.md.

Some early runners were untracked at execution. Their recorded hashes and
base Git commits are retained, but the original full development runner
snapshot is missing. Final code cannot be represented as that exact snapshot.
See p15/Archive_Readme.md. All1804 protected historical files are checked
unchanged at final sealing; the pre-existing P8 index issue is not rewritten.

Protocol SHA256:
`8c41f1d743a6d996b5bb58a66db544f596841ead4a776cf3ca9b785fa67bd109`.
Config SHA256:
`6237a43c9afc186198ca0c1c4c82d03d3513c6c20868214a81dd973106f6645e`.

Stage commits: c8eb453 /0f8ede8 /47a60d5 /ce320f4 /18fbbb2 /53beca2.
Device analysis executed from the53beca2 checkout; final report/archival
changes are source-hashed separately. The final seal records its exact source
commit, and the subsequent Git release commit contains the seal. Its own
commit hash is obtained with `git log -1`, avoiding a self-referential file.

The complete local artifact SHA256 map is p15/delivery_manifest.json. It binds
raw attempts, logs, configurations, source, tables and manuscripts; final seal
binds that manifest and core results. Neither manifest hashes itself; the
ongoing seal log and later guard-check log are explicitly excluded. Large
data/checkpoints are not committed. Raw low-level command argv/exit/log hashes
remain in each original report/checkpoint; externally interrupted commands do
not acquire invented exit0 statuses.

## Permitted next work

Writing and author review, formatting, evidence/statistical checks, independent
verification of fixed policies, and submission preparation only. Resolve
authorship/journal/license/availability declarations using
papers/submission_readiness.md. No additional algorithm optimization.
