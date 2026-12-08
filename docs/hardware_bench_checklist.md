# STM32F103C8T6 bench checklist

## Equipment covered by this checklist

- STM32F103C8T6 core board with SWD and onboard USB-to-UART connectors;
- CMSIS-DAP debugger;
- USB data cables;
- optional external USB-to-UART adapter.

The current kit does not include an inertial measurement unit. A PC can feed
recorded and quantized dataset windows over UART for model parity and timing
tests. Live HAR acquisition additionally requires an accelerometer/gyroscope
module such as an MPU6050 or ICM-series IMU.

The current kit also has no calibrated energy measurement instrument. DWT can
measure processor cycles, and UART timestamps can measure execution latency.
Energy remains `NOT_MEASURED` until a calibrated shunt/current monitor or
oscilloscope measurement is available.

## Safe wiring

Use the labels printed on the CMSIS-DAP and the core board. Do not infer a
signal from wire colour.

| CMSIS-DAP | STM32F103C8T6 SWD | Purpose |
|---|---|---|
| `DIO` | `TMS` | SWDIO, PA13 |
| `CLK` | `TCK` | SWCLK, PA14 |
| `GND` | `GND` | Common ground |
| `RST` | `RST` | Optional reset control |
| `3V3` | not connected | Avoid dual-supply conflicts |
| `5V` | not connected | Never connect to an MCU logic pin |

Power the core board through its USB connector. Connect the CMSIS-DAP to the
PC with a second USB data cable. Confirm `BOOT0` is low for normal Flash boot.
Before applying power, check that the board and debugger do not feed the same
3.3 V rail in opposite directions.

For serial output, use the board's `USB TO UART` USB connector. If that port
does not enumerate, use the external USB-to-UART adapter:

| USB-UART adapter | MCU |
|---|---|
| TXD | RXD/PA10 |
| RXD | TXD/PA9 |
| GND | GND |

Do not connect the adapter's 5 V supply while the board is powered by another
USB cable.

## Connection gates

### G0: physical and electrical

- Board supply LED is on and supply voltage is 3.3 V;
- `BOOT0=0`;
- no 5 V signal enters the MCU;
- CMSIS-DAP and USB-to-UART are visible to the host;
- no device is warm or drawing abnormal current.

### G1: debugger

With OpenOCD installed, probe the CMSIS-DAP target:

```powershell
openocd `
  -f interface/cmsis-dap.cfg `
  -f target/stm32f1x.cfg `
  -c "adapter speed 1000" `
  -c "init; targets; shutdown"
```

Record the probe identifier, target voltage, flash size, chip ID and complete
output. A missing target stops hardware verification.

### G2: minimal programming

Program the existing representative image and use OpenOCD `verify`:

```powershell
openocd `
  -f interface/cmsis-dap.cfg `
  -f target/stm32f1x.cfg `
  -c "adapter speed 1000" `
  -c "program firmware/stm32f103/build/firmware.elf verify reset exit"
```

This proves only that the debugger can program a representative backbone.
The current image executes no UART protocol and has no on-device golden-vector
transport, so it cannot yet establish device parity for the complete policy.

### G3: complete-policy parity

Before calling the method deployed, the image must:

- implement integer normalization and input quantization;
- run the common multi-exit backbone;
- compute Dirichlet features, EEFP correction, budget gate and terminal risk;
- apply the CIC threshold frozen after integer-score recalibration;
- expose B0/B1/B2/P through one documented build-time or runtime selector;
- transmit full intermediate vectors and route decisions over UART/SWO.

Every golden vector must match host fixed-point execution, including threshold
boundary cases that accept or return NULL.

### G4: performance and energy

Use `DWT->CYCCNT` for cycles and UART event markers for latency. Report cold
and warm runs separately. Measure stack high-water with an initialized SRAM
pattern. Use a calibrated shunt/current monitor or oscilloscope for supply
voltage and current; otherwise retain `ENERGY_NOT_MEASURED`.

Save the probe serial number, chip ID, clock configuration, compiler version,
build flags, ELF/bin SHA256, UART trace and instrument settings with the raw
measurements.

## Current completion boundary

`reports/p7_acceptance.json` records a software-linked representative INT8
backbone. It is not evidence that the complete EEFP+CIC policy has run on the
STM32, and it contains no measured cycles, latency or energy.

The observed board bring-up is recorded in
`reports/stm32_hardware_bringup.md`. The physical SWD path, programming,
flash verification, reset/run and one representative golden vector have
passed. Complete-policy deployment remains pending.
