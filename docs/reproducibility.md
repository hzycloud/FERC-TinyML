# P1 reproduction record

Run commands in README from the repository root. Tested interpreter is Python
3.13.15; the original tested P1 data environment is preserved as
`requirements-p1.lock`. The current `requirements.lock` additionally includes
tested P2 CPU Torch dependencies and the official CPU wheel index. PyPDF is
included for audit text extraction. No globally installed Torch is relied on.

`python scripts/audit_sources.py` verifies four original source hashes and
compares the EEFP main archive byte contents to the pinned commit archive.
This audit check needs the existing downloads and network access; it is not an
official EEFP runtime demo.

`python scripts/verify_p1.py` prepares both real datasets a second time in
temporary directories and compares split assignments and NPZ SHA256s, then
writes counts, absent classes and descriptive lag-one correlations to
`reports/p1_validation.json`. This command expects both datasets prepared first.
P1 `smoke` uses train/select only and has no final test evaluation flag.

Results carry Git revision and dirty-tree status. Initial development smoke
can correctly say dirty=true. Tracked command/exit logs identify what ran;
do not reinterpret a data sanity metric as TinyHAR replication or comparative
SCI evidence. `reports/p1_validation.json` indexes the local untracked NPZs by
SHA256, so external users can reproduce and verify those artifacts.

UCI archive includes an older noncommercial-use statement while the current
repository page displays CC BY 4.0. Preserve both and review permissions before
commercial redistribution; no data redistribution is part of this repository.
WISDM requires citation/readme preservation; no broader license is assumed.

No final-test predictions, risk certificates, INT8 export, MCU latency, cycles,
Flash/SRAM measurement, or energy values were produced in P1.

P2 now produces real host INT8 exports; see `docs/p2_method.md` and
`reports/p2_results.md`. Run `python scripts/verify_p2.py <run1> <run2>` to
verify all artifact hashes, exact source-snapshot contents, per-epoch losses
and FP32/QAT/INT8 select outputs across clean committed same-seed runs. This
also regenerates the P2 results Markdown from actual JSON metrics.
Both real acceptance runs used code commit
`2f5e780449b1acfbac1f75d3edbe59c54fd94ee5`; the acceptance JSON stores source,
configuration, environment, run paths and artifact checksums. Host latency
varies across repeats and is excluded from exact determinism claims.

P3 uses `configs/router.yaml` and the sealed accepted P2 run
`p2-uci-s42-repeat`. Code commit `727206d688cf8987fab03a58069f7f6542437b10`
was run twice with a clean tree, using 985 router-fit and 992 model-select
windows. `scripts/verify_p3.py <first-run> <repeat-run>` checks all artifact
hashes, the parent manifest identity, exact source-snapshot contents, router
state tensors, every epoch loss, raw score/target AUROCs, candidate metrics and
selected trajectories. It regenerates `reports/p3_results.md` and records the
isolated original-function audit in `reports/p3_acceptance.json`. The actual
command logs are `p3_final_smoke.log`, `p3_repeat.log` and `p3_verify.log`.
No cal/test prediction is included. Full upstream training and MCU deployment
remain unverified, and selected development risks carry no certificate.

P4 uses `configs/calibration.yaml` and the accepted P3 run
`p3-uci-s42-repeat`. `python scripts/fetch_cic.py` verifies the official CIC
version-of-record PDF by SHA256 without committing it. The four explicit
commands are produced by `scripts/run_p4_smoke.ps1` for CIC-CP/H at risk .10
and .05. Each command creates a new sealed P4 run from CIC-cal only.
`python scripts/run_p4_simulation.py` performs 1000 deterministic IID trials
for each of four known-risk scenarios and both bounds. Final acceptance uses a
clean committed-code run plus an independent repeat; `scripts/verify_p4.py`
checks parent/source/artifact hashes, re-runs each CIC calculation from saved
pairs, compares all pairs and source snapshots, and requires synthetic
violation frequencies no greater than delta.

P4 implementation and clean acceptance use code commit
`52babdfbdd8c2b01394db028dcd41fe6c648ea71`. The exact commands, all with exit
code 0, are recorded in `reports/p4_commands.md`; summary checksums are in
`reports/p4_acceptance.json` and the generated tables are in
`reports/p4_results.md`. The two real calibration sets produced NULL, so no
non-NULL acceptance threshold exists to deploy or evaluate.

P5 uses `configs/ablation.yaml` and the accepted P3 parent. The lock adds the
tested pandas/pyarrow versions so every variant emits a real Parquet table.
`scripts/run_ablation.sh`/`.ps1` invoke the same runner.
`scripts/verify_p5.py <first-run> <repeat-run>` verifies aggregate and child
manifests, every artifact hash, model-select ID/label/subject alignment,
route-factor pairing, equal backbone cost, CIC NULL behavior and exact repeated
content. It regenerates `reports/p5_results.md`.

The accepted four-way outputs were generated at experiment commit
`ba090ac6fd03501e83bd37f6e5b0a2d38b7224ea` and verified by commit
`80db5d4f7bce96ae00df7b507fbf929bbea5fd2d`. Exact commands are in
`reports/p5_commands.md`; `reports/p5_acceptance.json` stores run/artifact
hashes and `reports/p5_results.md` is generated from the verified tables.

P6 final-test inference ran once from clean commit
`d42393ad2316ae922acce4c721d10b3ec15e0817`. The command and aggregation
recovery are recorded in `reports/p6_commands.md`. Recovery reads only already
completed evaluation artifacts and never reruns inference. `scripts/verify_p6.py`
checks both datasets × five seeds, all parent/evaluation hashes, test-use flags,
paired route equality, the 80 seed rows, 16 summary rows, 160 robustness rows,
and all SVG/PDF/PNG figures. The clean verification ran at commit
`e45af8144803a803d33a61fead27fc12e35db8ba`; final summaries and acceptance
hashes are under `reports/`, while raw predictions and weights remain in ignored
`results/`.

P7 exports the accepted P2 seed-42 run to integer C with
`scripts/export_firmware.py`. `scripts/build_firmware.sh` or
`scripts/build_firmware.ps1` then compiles the host golden test, cross-links the
Cortex-M3 ELF, emits a binary, and invokes `scripts/verify_p7.py`. The verifier
checks generated hashes, quantized weight counts, host parity, ELF target/ABI,
undefined symbols, allocation/FP source tokens, section sizes and stack
reserve. It writes `reports/p7_acceptance.json`.

The accepted link uses Zig 0.16.0 and produces the exact binary committed at
`firmware/stm32f103/prebuilt/ferc-p2-uci-s42.bin`. The complete Python suite
passed in a supplemental Linux environment, while the project-declared locked
environment is the stronger prior acceptance path recorded for P6. No physical
MCU was connected, so all device measurements remain `NOT_MEASURED`.

P8 reads only committed P6/P7 result files and configuration. Run
`python3 -I scripts/run_p8.py --rebuild` to regenerate `papers/`,
`reports/results_summary.md` and `docs/paper_contributions_draft.md`; run
`python3 -I scripts/run_p8.py --check` to rebuild into a temporary directory and
require byte identity. `scripts/run_p8_smoke.sh`/`.ps1` provide the one-command
gate and write `reports/p8_acceptance.json`.

The P8 generator uses only the Python standard library. It does not load final
test rows, ignored checkpoints or hardware exports. It validates P6/P7
acceptance status, row counts, NULL policies, line-ending-equivalent P6 source
hashes and the absence of hardware measurements before writing any table or
claim. The complete artifact hashes are in `papers/result_index.json`.

M1A adds split conformal prediction sets through
`src/ferc_tinyml/conformal.py`. Final-protocol calls require a
`calibration_role` of `cp_cal`; other roles are rejected unless the caller
explicitly enables development-only mode. Run the current INT8 development
smoke with `scripts/run_m1a_cp_smoke.py` and verify it with
`scripts/verify_m1a.py`. The verifier rejects any artifact that reports final
test use or final-protocol eligibility.

The current `results/m1a-cp-uci-development` run uses CIC-cal subjects for a
development-only CP-fit/CP-eval split. It is excluded from final paper
evidence until a dedicated `cp_cal` subject role exists.

M1B is implemented by `src/ferc_tinyml/eefp_cp.py` and
`src/ferc_tinyml/m1b_experiment.py`. Run `scripts/run_m1b_smoke.py` with
`configs/m1b.yaml` and verify the ignored run with `scripts/verify_m1b.py`.
The verifier checks subject isolation, no final-test access, artifact hashes,
bounded correction arrays and development-only status. The M1B run uses
router-fit subjects for correction training, model-select subjects for
threshold tune/evaluation, and CIC-cal subjects for a development CP threshold.
It remains ineligible as final evidence.

Generated paper text is checked out with LF line endings through
`.gitattributes`; P8 `--check` therefore compares the same bytes from fresh
Linux and Windows checkouts while PDF/PNG artifacts remain binary.

M2 is implemented by `src/ferc_tinyml/m2_experiment.py` with the subject map in
`configs/m2.yaml`. The script validates all seven roles, writes
`frozen_policy.json` and hashes every frozen parameter before loading test
rows. `scripts/verify_m2.py` checks the freeze hash, subject isolation, CIC
threshold application, artifact hashes and the `paper_final_eligible=false`
boundary for the single-seed run.

M5 uses `configs/m4c_motionsense.yaml` with the fixed MotionSense seven-role
subject split. `scripts/run_m5_motionsense.py` trains seeds `42,43,44,45,46`
and runs the complete frozen M2 protocol for each. The actual experiment ran
from clean commit `ecb9450aef0043f3d63d705c80ab0fb87c8050e6`; both the run and
`scripts/verify_m5_motionsense.py` exited 0. The structural verifier checks five
unique seeds, one common source revision, five clean child runs, the exact test
subject set, 4,698 windows per seed, artifact hashes and the predeclared 4/5
criterion. The scientific status remains
`FAIL_M5_MOTIONSENSE_STABILITY` because relative selective risk improves in
only one seed. Commands and evidence are recorded in
`reports/motionsense_commands.md` and `reports/m5_motionsense_results.md`.

P7 hardware deployment uses the complete MotionSense seed-42 Q15 policy. The
export command is:

```powershell
$env:PYTHONPATH='src'
.\.venv\Scripts\python.exe scripts\export_complete_firmware.py `
  --p2-run results\m5-motionsense-five-seed-p2-s42 `
  --m2-run results\m5-motionsense-five-seed-m2-s42 `
  --prepared data\prepared\motionsense `
  --output results\hardware\q15-export
```

The exporter uses the same C integer backbone to generate non-test
calibration evidence and freezes the deployment CIC thresholds before test
loading. `scripts/run_stm32_golden.py` checks four device golden vectors;
`scripts/benchmark_stm32_test.py` checks parity on 100 deterministic test-role
windows and records DWT cycles; `scripts/verify_stm32_hardware.py` aggregates
the hardware acceptance record.

The measured result is `PASS_STM32_COMPLETE_HARDWARE`, with 4/4 golden and
100/100 sampled test parity. Energy remains `NOT_MEASURED`.
