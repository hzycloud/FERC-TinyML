# P15 protocol audit addendum

Date: 2026-11-19 (Asia/Shanghai). This is a post-execution audit of the existing
prospectively sealed P15 protocol, not a replacement registration.

The protocol remains SHA256
`8c41f1d743a6d996b5bb58a66db544f596841ead4a776cf3ca9b785fa67bd109`;
the configuration remains
`6237a43c9afc186198ca0c1c4c82d03d3513c6c20868214a81dd973106f6645e`.
The selected policy IDs, coefficients, margins, penalties and CIC thresholds
are preserved. No extra candidate or test-guided parameter change is introduced.

## Observed chronology deviation

The Q15 exporter materialized the pilot, calibration and test input arrays
together. It then ran pilot and calibration Host-C inference before deriving
and writing the pilot candidate grids. The literal requirement to write a grid
seal before loading calibration data was therefore not met. The initial
software development/selection used only router-fit, pilot and model-select;
the software route and family selection had already been sealed before CIC.

Inspection found no calibration/test term in the Q15 grid expression. Test
Host-C inference ran after the certificate file was written. Independent
audit `scripts/audit_p15.py` reproduced all five grids from only the original
saved pilot scores and registered quantiles, then reproduced every certificate
field with the unchanged CIC calculation and saved calibration labels. All
results agree exactly. This supports functional separation of selection inputs;
it does not create a missing pre-calibration on-disk seal retrospectively.

Original selection, parameter, pilot/calibration outputs, certificate and
deployment-freeze SHA256s are pinned in
`results/p15/audit-v2/verification.json`. That audit also checks all ten slots'
exit, prediction, terminal score, head calls, MACs and evidence before/after
adding the acceptance thresholds on 1,710 pilot and 1,649 calibration inputs.

## Other scope corrections

- Frozen Host-C result JSON has zero cycle values because its timer is a zero
  stub. Those fields mean `NOT_MEASURED`; only actual validated device captures
  populate measured runtime tables. The frozen JSON is retained byte-for-byte.
- The first component profile used zero coefficients in the runtime mailbox
  for the new linear kernel. Its 2,428-cycle measurement is conditional on that
  executed configuration. The cost model stays frozen; test measurements are
  not used to refit it.
- Cross-candidate tie ordering omitted the selected threshold in one key.
  The independent reviewer found no selected family with a tie on all prior
  components. Existing selected IDs are retained; no reselection occurs.
- Initial software scripts were untracked at execution. Stage manifests pin
  their source hashes; the source commit alone does not contain those bytes.
  Commit `ce320f4` archives the implementation and audit, including later
  deployment/reporting additions. Do not label that final file as an exact
  original development-stage snapshot.
- A 2.5-second fixed device wait stopped on a state=1 incomplete mailbox.
  A 7-second attempt was interrupted and recovered. A later 4.5-second attempt
  was externally interrupted after 21 complete batches; its partial next file
  is retained. Resume verifies the complete prefix's input bytes, parameter
  readback, headers and Host-C decisions. Each segment uses the same frozen
  image/parameters/input order; stack reporting takes the maximum across
  segments. Interrupted partial output never counts as a completed batch.
- The unrelated pre-existing P8 index mismatch remains documented. No P8–P14
  report or historical hash is rewritten to hide it.

## Interpretation

P15 is exploratory on already exposed test subjects. Protocol chronology
deviation, fixed-subject seed replication, one-board timing, conditional
component costs, dependent windows and absent independent final data must
remain visible in the manuscript. The audit does not establish an IID HAR
risk guarantee, statistical superiority or P15 energy savings.
