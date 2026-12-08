# STM32F103C8T6 deployment and measurement protocol

## Prerequisite

A supported ST-LINK probe, an STM32F103C8T6 target, and either OpenOCD or STM32
CubeProgrammer must be connected. Preserve the probe serial number, board
identifier, supply voltage, tool versions and complete command output.

Recommended SWD wiring:

| Probe | MCU |
|---|---|
| 3.3 V reference | 3.3 V |
| GND | GND |
| SWDIO | PA13 |
| SWCLK | PA14 |
| NRST, if available | NRST |

Keep BOOT0 low. Do not connect a 5 V logic output to the MCU. Confirm the
target is a genuine or documented-compatible STM32F103C8T6 with 64 KiB Flash
and 20 KiB SRAM before programming.

## Build and inspect

On Windows:

```powershell
.\scripts\build_firmware.ps1
```

On POSIX with Zig available:

```bash
./scripts/build_firmware.sh
```

Verify before connecting hardware:

```text
firmware/stm32f103/build/firmware.elf
firmware/stm32f103/build/firmware.bin
reports/p7_acceptance.json
```

The image currently has no UART or SWO transport and only executes the all-zero
quantized input. Flashing it does not yet prove golden parity on the device.

## Program with OpenOCD

Probe first:

```bash
openocd -f interface/stlink.cfg -f target/stm32f1x.cfg \
  -c "adapter speed 1000" -c "init; targets; shutdown"
```

Program and verify:

```bash
openocd -f interface/stlink.cfg -f target/stm32f1x.cfg \
  -c "adapter speed 1000" \
  -c "program firmware/stm32f103/build/firmware.elf verify reset exit"
```

## Program with STM32CubeProgrammer

List probes:

```text
STM32_Programmer_CLI.exe -l
```

Program and verify:

```text
STM32_Programmer_CLI.exe -c port=SWD freq=1000 \
  -w firmware/stm32f103/build/firmware.bin 0x08000000 -v -rst
```

Record the probe serial and command with `port=SWD sn=<serial>` when more than
one probe is present.

## Required device tests

Before any latency or energy table is reported, add a transport that emits the
four golden inputs and all three evidence vectors, program the image, and
compare every byte with `generated/golden_data.c`. Then:

1. Read CoreDebug->DEMCR.TRCENA and enable DWT->CYCCNT.
2. Measure cold and warm runs separately with interrupts in the required state.
3. Record cycles around each prefix exit and the full three-exit path.
4. Use a logic analyzer, oscilloscope or calibrated power monitor for supply
   current and voltage; state sample rate, bandwidth, shunt and trigger.
5. Measure stack high-water by initializing unused SRAM with a known pattern
   and inspecting the lowest untouched address after worst-case execution.
6. Archive raw traces, tool output, binary hash, probe and board identifier.

These tests require the physical target. They are not simulated from ELF
section sizes.
