# Independent MCU comparison: software-ready

This supplement preserves the frozen MotionSense seed-42 model/Q15 policy.
It adds independent B0/B1/B2/P/full execution; the historical programmed image
and its acceptance records remain untouched. Full uses all convolution stages
and only the last pool/head (74,384 backbone MACs).

## Reproduce before connecting hardware

Run from the repository root in PowerShell:

```powershell
$env:PYTHONPATH=(Resolve-Path src).Path
.venv/Scripts/python.exe -m pytest tests/test_selected_firmware.py tests/test_selected_protocol.py tests/test_selected_provenance.py -q
.venv/Scripts/python.exe scripts/build_selected_firmware.py
.venv/Scripts/python.exe scripts/prepare_selected_replay.py
```

The Zig toolchain is installed in the project environment. Build outputs go
to ignored `firmware/stm32f103/build/selected/`, never the historical prebuilt
image. The build checks generated source hashes, soft-float ELF linkage,
Flash/SRAM limits and both host test programs. The report is
`reports/stm32_selected_build.json`.

Preparation checks the generated C/H export and every source/binary hash of
that build, then verifies all 4,698 test inputs against the legacy C policy.
The same inputs, labels and IDs are used; no fitting or selection occurs.
The resulting 23,490 rows describe five implementation modes, not independent
data samples or new accuracy experiments.

Ignored `results/selected-replay/` contains:

- `inputs.u8`: normalized, quantized input windows in prepared test-row order.
- `windows.csv`: row, original ID, subject and label.
- `expected-c-decisions.csv`: host Q15 expected decisions, all five modes.
- `requests-v2.bin`: 100 warm-up requests (20/mode on first fixed window),
  then all test windows once/mode with cyclic starting mode `row modulo 5`.
- `host_selected_replay.exe`: parity tool; its run time is not MCU latency.

`reports/selected_replay.json` records hashes, commands, tool versions and
measurement ordering. The request stream is a preparation artifact; the UART
collector must consume and verify each response before sending the next frame.
Do not stream the whole file blindly into the UART.

## Protocol and timing scope

UART v1 remains a shared diagnostic trace and retains its 238-byte response.
UART v2 request payload is a mode byte (B0=0/B1=1/B2=2/P=3/full=4) plus 1,152
input bytes. Both versions use the existing `FERC`, version, uint16 length,
uint32 byte-sum checksum header. Python helpers are `build_benchmark_request`
and `parse_benchmark_response` in `stm32_protocol.py`.

The v2 32-byte response contains status, mode, exit, label, acceptance,
score-call count, six evidence bytes, terminal int32 Q15 score, uint32 backbone
MACs, cycles, clock and stack high-water bytes. It is strictly versioned and
checksummed. The MCU MAC field is backbone-only; it is not the software table's
backbone-plus-router analytic total and is not an energy estimate.

Each timing interval executes one selected method, including the needed
features, routing, terminal score/gate and result construction. B0 computes
the base decision only; B2 adds full terminal features only where it stops;
B1/P compute the corrected route's features. UART receive/transmit, host
normalization/quantization and the request wrapper are outside the interval.
Full has no early heads or learned gate. Old shared-trace cycles cannot be
combined with independent full cycles as a matched performance comparison.

## Completed device replay

The selected binary was programmed and OpenOCD reported `Verified OK`. The
USB-serial integration then completed all 4,698 fixed test windows across
B0/B1/B2/P/full, for 23,490 measured calls. Every response matched the frozen
host C decision fields; there were zero mismatches. The MCU clock stayed at
72,000,000 Hz and maximum stack high-water was 684 of 2,048 reserved bytes.
Missing or rejected responses were not replaced.

The full evidence is in `reports/stm32_selected_device_replay.json`. Mean/p50/
p95 use all fixed test inputs including rejected decisions. DWT cycles are
measured; millisecond values use the MCU-reported clock and are not
oscilloscope measurements.

The reproducible device collector is:

```powershell
$env:PYTHONPATH=(Resolve-Path src).Path
.venv/Scripts/python.exe scripts/benchmark_selected_replay.py `
  --port COM4 `
  --output reports/stm32_selected_device_replay.json `
  --raw results/selected-replay/device-selected-responses.csv
```

Use `--limit N` only for an explicitly partial smoke test. The collector sends
the 100 frozen warm-up frames first, then sends one measured frame and waits
for its complete checksum-validated response before sending the next. Every
response is checked against the frozen host C decision fields; the raw CSV
retains all completed windows, including rejected decisions. A partial run is
never labeled as a full cohort result.

Task-block energy requires an instrument and an acquisition routine matching
its actual configuration. Follow `docs/pre_hardware_work.md`; timing and energy
for this matched comparison remain `NOT_MEASURED`. These files do not claim
real-time raw-IMU HAR, battery life or new statistical guarantees.
