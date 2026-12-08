# P7 STM32 integer deployment plan

> **For agentic workers:** implement directly with TDD. The supplied P0–P8
> plan is approved and the user requested continuous execution.

**Goal:** Export the accepted UCI seed-42 INT8 model to a deterministic
integer C implementation, validate it against PyTorch quantized tensors, link a
bare-metal Cortex-M3 ELF, and report Flash/SRAM and hardware status truthfully.

**Architecture:** Python exporter reads the sealed P2 INT8 export and serializes
qint8 weights, int32 biases, Q31 per-channel requantization multipliers, output
qparams and normalization metadata. A C inference core implements conv/ReLU,
rounded average pooling, quantized linear/ReLU and three exits without floating
point. The same core builds on Windows host for golden-vector tests and with
Zig's Cortex-M3 freestanding target for an ELF/map.

**Tech Stack:** PyTorch 2.15 CPU, Zig 0.16 `cc` cross target, pytest, Python
`csv`/NumPy.

## Global Constraints

- Target STM32F103C8T6: Cortex-M3, 64 KiB Flash and 20 KiB SRAM, no FPU.
- Model is the accepted UCI seed-42 representative, not an aggregate multi-seed
  model. This limitation is reported explicitly.
- Firmware accepts already normalized, quantized sensor windows in the first
  version. Raw sensor preprocessing is not claimed.
- The FP32 EEFP router and NULL CIC policy are not mapped to MCU in this phase.
  The firmware exposes all three exit evidence vectors for later integration.
- No board connection means cycle count, latency, energy, flash programming and
  on-chip SRAM high-water mark are NOT_MEASURED.
- ELF section sizes and host C parity are evidence, not hardware measurements.

## Review Focus

- Per-channel scales, zero points, rounding and saturation must match PyTorch.
- Negative int32 accumulation and ReLU edge cases must be tested.
- Golden tests must compare every intermediate stage and every exit.
- Linker regions must enforce 64 KiB/20 KiB at link time.
- Reusable inference code must contain no floating-point operations.

### Task 1: Integer C exporter

**Files:** Create `src/ferc_tinyml/firmware_export.py`,
`tests/test_firmware_export.py`.

- [x] Extend P2 export as needed to capture raw quantized intermediates.
- [x] Generate deterministic C arrays and qparam metadata directly from sealed
  qint8 weights; test bias/multiplier calculations and byte-identical repeats.
- [x] Export several golden input/intermediate/output vectors.

### Task 2: C inference core and host golden test

**Files:** `firmware/stm32f103/{include,src,tests}`, `Makefile`.

- [x] Implement shape-checked fixed-point conv/requant, average-pool, linear,
  ReLU and lazy exit functions.
- [x] Test all intermediate tensors and three exits against generated golden
  vectors; test saturation/negative arithmetic.
- [x] Compile host test and compare predictions/evidence with Python INT8.

### Task 3: Cortex-M3 cross-link and resource audit

**Files:** linker script, startup, MCU harness, build script, docs.

- [x] Locate a reproducible ARM compiler (Zig bundled cross compiler or official
  GNU Arm toolchain), record version/hash and command.
- [x] Link a freestanding Cortex-M3 ELF under 64 KiB Flash/20 KiB SRAM.
- [x] Parse size/map output, inspect undefined floating-point symbols and test
  no dynamic allocation.
- [x] Audit pinned CMSIS-NN and TFLM revisions/operators; document why direct
  fixed-point kernel is used for this custom multi-exit graph.

### Task 4: Acceptance and handoff

- [x] Run all tests; check deterministic firmware artifacts and hashes.
- [x] Write `hardware_pending.md` with exact board commands and expected logs.
- [x] Commit P7 and identify P8 paper/reproduction packaging.
- [x] Merge the verified P7 branch into `main`.

## Self-review

The plan meets all software-verifiable P7 gates and clearly leaves physical
measurements pending. It does not invent a TFLite model or claim CMSIS-NN use.
