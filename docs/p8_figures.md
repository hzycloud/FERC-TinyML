# P8 publication figure contract

## Quantitative figures

`papers/figures/risk_coverage`, `accuracy_cost`, `latency_memory` and
`ablation` are byte-identical copies of the validated P6 outputs. Each is
provided as editable SVG, vector PDF and 300-dpi PNG. Their hashes are in
`papers/figures/manifest.json`.

The figures show empirical five-seed outputs with intervals, zero-acceptance
NULL policies and host-only latency. They do not encode MCU timing or energy.

## Generated P8 diagrams

### `p8_method_flow.svg`

Purpose: show the subject-isolated training/selection/calibration chain, frozen
test evaluation and the separate software deployment artifact.

Sources: `docs/p6_method.md`, `docs/p7_method.md`,
`reports/p6_acceptance.json`, `reports/p7_acceptance.json`.

### `p8_claim_status.svg`

Purpose: make the evidence boundary visible beside positive results. It marks
the five-seed empirical study as supported with limits while rejecting a
dependent-window CIC guarantee and on-device performance claim.

Sources: `reports/p6_summary.csv`, `reports/p6_acceptance.json`,
`reports/p7_acceptance.json`, `docs/statistical_assumptions.md`.

### `p8_hardware_resources.svg`

Purpose: display the representative ELF's Flash and static SRAM against device
limits while keeping stack high-water, device parity, cycles, latency and
energy visibly `NOT_MEASURED`.

Sources: `reports/p7_acceptance.json`,
`reports/p7_resource_audit.log`.

The three P8 diagrams are generated deterministically as editable SVG. No
external image model or manuscript-specific rendering service is used.
