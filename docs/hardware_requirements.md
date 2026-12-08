# FERC-TinyML edge-device hardware requirements

## Scope

The research scope is a reliable dynamic time-series inference framework for
resource-constrained edge devices. Human activity recognition is retained as
the representative evaluation workload. The existing STM32F103C8T6, CMSIS-DAP,
CH340 serial bridge, wiring and passive components are sufficient to validate
the inference engine on already prepared windows. Additional hardware is
needed only when the corresponding claim requires live sensing, battery
operation or measured energy.

## Required for a live sensor pipeline

| Priority | Item | Quantity | Suggested devices | Purpose |
|---|---|---:|---|---|
| P0 | 3-axis accelerometer and gyroscope module | 1 | MPU6050 for minimum cost; ICM-20948 or LSM6DSOX for better quality | Replace UART-injected windows with live motion or vibration input |
| P1 | Pull-up resistors for I2C, if absent on the modules | 2 | 4.7 kOhm | Ensure reliable I2C communication |
| P1 | Short shielded or stranded sensor cable | 1 | 4-wire | Place the sensor away from the debug and serial cables |

The STM32 uses 3.3 V logic, but IMU breakout compatibility must be checked for
the actual module. In particular, do not assume an ICM-20948 breakout includes
the required I/O voltage conversion merely because it has a VCC pin. Check its
regulator, level shifters and pull-ups before wiring. Do not apply 5 V to the
I2C bus. See `hardware_assembly_first_stage_zh.md` for the initial bench wiring.

## Required for energy or battery-aware claims

| Priority | Item | Quantity | Suggested devices | Purpose |
|---|---|---:|---|---|
| P0 | High-side current and power monitor | 1 | INA226 recommended; INA219 acceptable for lower-rate measurements | Record bus voltage, current and accumulated energy |
| P0 | Shunt resistor appropriate to the measured range | 1 | Supplied with the selected module or calibrated separately | Convert measured voltage to current |
| P1 | Digital multimeter | 1 | Basic calibrated DMM | Verify supply voltage, current and the monitor's reported values |
| P1 | Protected lithium-ion cell and holder | 1 set | 3.7 V protected cell, holder and compatible charger/power path | Validate battery-powered operation and power cycling |
| P1 | Stable 3.3 V bench supply | 1 | Current-limited supply or battery emulator | Measure the MCU without losses from the board's 5 V regulator |
| P2 | Oscilloscope or current probe | 1 | At least 20 MHz bandwidth; 50 MHz preferred | Capture short current bursts and verify average-energy calculations |

Energy remains `NOT_MEASURED` until the voltage and current channels are
calibrated and the measurement setup, sampling rate, shunt value and raw trace
are archived.

## Optional hardware for a stronger system demonstration

| Priority | Item | Quantity | Purpose |
|---|---|---:|---|
| P1 | microSD card module and card, or use the existing W25Q64 | 1 | Long-duration local logging and power-loss recovery tests |
| P1 | Battery holder or enclosure | 1 | Mechanical stability during vibration and reset tests |
| P2 | Additional task-specific sensor | 1 | Extend beyond HAR, for example motor vibration, current, pressure or acoustic sensing |
| P2 | OLED display and buttons | Already available | On-device status and manual mode selection |

The existing motor and fan can support a non-wearable vibration case study when
combined with an accelerometer and power monitor. This would demonstrate a
motor-condition or operating-state workload without claiming that the current
HAR results already validate industrial deployment.

## Not required

- Wi-Fi or cloud connectivity for the core inference claims;
- a more powerful MCU before the current STM32 implementation has been fully
  measured;
- heart-rate, soil, rain, gas or other sensors unrelated to the selected
  workload;
- a camera, because it changes the data modality and memory profile.

## Minimum purchase list

1. MPU6050 module, or ICM-20948/LSM6DSOX for a higher-quality IMU.
2. INA226 module with a compatible shunt.
3. Digital multimeter if a calibrated one is not already available.
4. Protected 3.7 V battery, holder and charger/power path if battery operation
   will be claimed.
5. 4.7 kOhm pull-up resistors and a short four-wire sensor cable if the chosen
   modules do not provide them.

This list completes live sensing and measured-energy validation while
preserving the existing STM32, debugger, serial interface and current firmware.
