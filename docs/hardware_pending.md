# P7 hardware status

The STM32F103C8T6 is connected through CMSIS-DAP and CH340 COM4. The selected
independent B0/B1/B2/P/full firmware is programmed and has completed the frozen
normalized-data replay.

| Item | Status |
|---|---|
| Cortex-M3 ELF link | PASS |
| Host golden-vector parity | PASS |
| Static Flash usage | measured from ELF |
| Static SRAM usage | measured from ELF |
| Device programming | PASS, OpenOCD Verified OK |
| Device frozen-C decision parity | PASS, 23,490/23,490 calls |
| Stack high-water | PASS, 684/2,048 bytes |
| Latency | DWT cycles measured; milliseconds derived at 72 MHz |
| CPU cycles | MEASURED per selected method |
| Energy | NOT_MEASURED |

The accepted firmware contains the three-exit integer backbone and the complete
selected B0/B1/B2/P/full policy. It expects already normalized and quantized
input. It does not contain:

- raw accelerometer/gyroscope preprocessing;
- a TFLite Micro model or CMSIS-NN runtime;
- a calibrated current/energy acquisition path.

Consequently the current artifact is evidence for replaying frozen normalized
windows through the complete integer policy, not for real-time raw-IMU HAR,
battery lifetime or energy. INA226 voltage was characterized provisionally,
but current calibration was skipped because no known load or resistor was
available. Energy remains `NOT_MEASURED`.
