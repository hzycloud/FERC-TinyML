# P7 integer firmware method

## Export boundary

`scripts/export_firmware.py` verifies the sealed P2 manifest, reloads the
accepted UCI seed-42 INT8 model, and exports:

- qint8 convolution and fully connected weights;
- int32 per-output-channel biases;
- Q31 per-output-channel requantization multipliers;
- output zero points;
- four quantized goldens with every activation stage and all three exit
  evidence vectors;
- source run, source commit, input quantization and artifact hashes.

The representative model has 3,208 qint8 weight bytes. Its input is a
train-normalized 9-channel, 128-sample window that the caller has already
quantized. Raw sensor parsing, normalization and quantization are outside this
firmware.

The FP32 EEFP router and the CIC single-label accept/reject decision are also
outside this firmware. The device exposes all three evidence vectors so a
future, separately validated integer controller can consume them. No next-exit
outcome is available to the deployed backbone.

## Integer execution

The C core implements:

1. five-tap, stride-two convolution with zero-padded input offsets;
2. per-output-channel Q31 requantization, round-to-nearest, offset addition and
   0..255 saturation;
3. mean over each complete temporal stage with integer rounded division;
4. per-channel linear projection, bias, requantization, ReLU and saturation;
5. lazy prefix execution for exits 0, 1 or 2.

All working buffers are static. The inference translation units contain no
allocation or formatted-I/O calls. The Cortex-M3 image is compiled with a
soft-float ABI and no exception unwind tables. The linker reserves 2 KiB below
the initial stack pointer and fails if static data plus that reserve exceeds
20 KiB.

## Host parity

Python reconstructs the convolution, pooling, linear and requantization
arithmetic from raw quantized parameters before writing C. The accepted export
has zero maximum stage difference and one-LSB maximum head difference against
PyTorch's quantized operators. Prediction agreement across the four exported
goldens is 1.0. The host C test compares every stage and every exit exactly to
the exported manual-integer goldens. A separate GCC
AddressSanitizer/UndefinedBehaviorSanitizer run checks bounds and integer
behavior.

These checks establish software parity for four model-select windows. They do
not establish performance on UCI/WISDM final test, device equivalence, or a
risk guarantee.

## Cortex-M3 resource accounting

The ELF is built for ARMv7-M, Cortex-M3, Thumb-2 and the soft-float ABI. The
verification script parses ELF32 headers, sections and symbols directly and
counts loadable Flash and static RAM. When `readelf` is available it also checks
the Cortex-M3/Thumb-2 attributes; otherwise it verifies ELF machine and
soft-float flags plus the frozen compiler target. These are link-time values,
distinct from on-chip SRAM use. Stack high-water, execution cycles, latency,
programming success and energy are `NOT_MEASURED` without a connected board and
instrumentation.

The accepted image is a representative seed-42 backbone deployment, not an
aggregate multi-seed model. It cannot by itself support a paper claim that the
full FERC B0/B1/B2/P policy runs on the STM32.
