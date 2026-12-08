# P15 archival map and source provenance

This directory indexes the last optimization round. Raw, often larger,
artifacts remain under `results/p15/`; they are hashed, not committed as
datasets/checkpoints. Successful, failed and interrupted attempts are retained.
The delivery manifest and final seal must only be created after the complete
device run and its Flash recovery are validated.

## Reproduction evidence

|Stage|Evidence and commands|Source/provenance limitation|
|---|---|---|
|Prospective protocol|docs/P15_PreRegistered_Protocol.md; configs/p15_final.json; protocol_seal.json|Committed c8eb453 before new measurements. Historical test exposure is not removed.|
|Build|results/p15/build.json and build-20261118T182308514661Z/|Recorded HEAD c8eb453; the then-untracked P15 firmware has per-file hashes. Matching source was subsequently committed, rather than pretending c8eb453 already contained it.|
|Components|results/p15/component_profile.json points to the successful attempt/report.json|Recorded HEAD47a60d5; complete argv/exit/log/capture hashes in the report. The profile JSON binds the report SHA.|
|Software development|development.log; results/p15/development_freeze.json; seed-42…46/selection.json|Recorded HEAD47a60d5 plus source hashes. The runner was then untracked and its original full snapshot is not retained; do not substitute a later runner hash for it. The frozen routing module hash matches archived source.|
|Software evaluation|evaluation.log; results/p15/evaluation.json and five seed evaluation/CIC files|The aggregate/per-seed evaluation records do not independently record a new runner hash/commit. Selection, CIC and source manifests are bound. This gap is disclosed, not filled by inference.|
|Q15 deployment|deployment.log; results/p15/deployment/freeze.json/seal.json; q15-cic.json|Recorded HEAD47a60d5, build/selection/config/artifact hashes; actual grid access-order deviation retained. Later code is not an original runner snapshot.|
|Independent audit|audit_v2.log; results/p15/audit-v2/verification.json|Actual audit source hash, original artifact pins, Python/C semantic and history checks. Post-execution audit, not retrospective preregistration.|
|Resumed device replay|replay_resumed.log; results/p15/replay/attempt-20261119T055944157280Z/|Recorded HEAD47a60d5 and runner SHA2d67cb2f3155c6fdc8008f6e5b4a2a16beabaeb8e785cb622dc59f3033443e0f. Its matching runner was archived atce320f4. Resume retains21 authenticated earlier captures.|
|Analysis/reporting|device_analysis.log; scripts/run_p15.py; build_p15_reports.py|Replay integrity analysis and drafts committed18fbbb2. Later report-only changes have their final delivery hashes; no model parameter is changed.|

Recorded Git HEAD identifies the working checkout's base, not necessarily a
clean executable source snapshot. Commit0f8ede8 archives initial P15 code;
47a60d5 fixes the file-path issue; ce320f4 archives software/Q15/audit work;
18fbbb2 archives integrity repairs, tests, figures and manuscript drafts.
The actual immutable runner hash at development differs from the available
final runner because deployment/analysis code was added later. Byte-exact
recovery of that original full runner is a provenance gap. Core policy
weights, datasets/roles, decisions, raw timing captures and mathematical
contracts are retained independently.

## Failed/interrupted records

- The first component call failed on a string/Path conversion; recovery passed.
- The first full replay timed out its fixed wait while the device remained
  computing; the incomplete mailbox was not accepted.
- A longer-wait replay was interrupted; a failed recovery attempt and its
  successful halted-device retry are both retained.
- A later attempt stopped externally after21 validated captures and one
  incomplete file. Full Flash recovery after reconnection was byte-exact.
  The resumed run verifies the prefix rather than treating the partial next
  mailbox as data. No sample or adverse policy outcome is discarded.
- Red tests and their green repairs are logs, not failed scientific trials.

All raw subprocess commands preserve their original exit codes. Commands
terminated externally may have null/no final exit status; no success code is
invented. The final full-suite log has443 passes and175 dependency warnings;
the earlier440-pass run and all red/green logs remain available. Six initial
closure-gate tests and four review regression cases were then added. The449-pass
intermediate suite is retained in `full_tests_closure.log`; the final suite is
453 passed/175 warnings in `full_tests_closure_reviewed.log` (exit0). Neither
overwrites the443-pass log.

## Allowed work after the final seal

Writing, formatting, source/evidence/statistical checks, independent evaluation
of the frozen policies and submission preparation only. No P16, enlarged
candidate grid, new optimizer, renamed optimization, NULL-driven replacement,
or validation-guided model reselection. Missing independent data and absolute
energy metrology remain explicit external gaps rather than fabricated results.
