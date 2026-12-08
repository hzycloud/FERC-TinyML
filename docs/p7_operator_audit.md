# P7 CMSIS-NN and TFLite Micro operator audit

## Pinned evidence

The audit read the official repositories on 2026-11-04. Exact commits, source
URLs, Apache-2.0 license files and SHA256 hashes are frozen in
`reports/p7_official_sources_actual.json`.

- ARM CMSIS-NN HEAD:
  `9a88efea746b98f54d7674835b43b6c32e5a6f6b`.
- TensorFlow Lite Micro HEAD:
  `fd2a85dfb3bedac81920e8667565b1044c6b6a43`.

Both repositories license the audited files under Apache-2.0. Their source is
not vendored in this repository; the ignored `third_party/p7_audit/` checkout
was used only for inspection.

## Relevant operator definitions

| Operation | CMSIS-NN API | TFLM registration | Project use |
|---|---|---|---|
| one-dimensional five-tap convolution, stride two | `arm_convolve_s8` | `Register_CONV_2D_INT8` | custom fixed-point C kernel |
| per-channel 1xW average pool | `arm_avgpool_s8` | `Register_AVERAGE_POOL_2D_INT8` | custom per-channel sum and rounded divide |
| six-way evidential head | `arm_fully_connected_s8` | `Register_FULLY_CONNECTED_INT8` | custom per-channel linear and ReLU |

CMSIS-NN documents asymmetric int8 input/output offsets, optional int32 bias,
per-channel requantization multipliers and shifts, and operator-specific
scratch requirements. TFLM validates tensor dimensions and quantization
parameters, then calls these kernels in its interpreter. TFLM's tensor arena
and `micro_allocator` provide static allocator structures around an
application-supplied memory region.

## Why this firmware uses a direct kernel

The PyTorch export uses `quint8` activations with zero points in 0..255, while
the audited CMSIS-NN s8 activation interface stores int8 values and expresses
zero points as offsets. A one-to-one conversion is possible but must be
implemented and tested for every stage. The reconstructed graph also has three
prefix exits, lazy execution, fixed shapes, no need for a model interpreter,
and no published TFLite version of this multi-exit controller.

A small direct kernel makes those choices explicit and keeps the full exported
tensor layout under test. The firmware therefore does **not** claim that
CMSIS-NN or TFLM was used, benchmarked or validated.

Any future replacement by CMSIS-NN must preserve stage tensors bit-for-bit or
document a new quantization conversion, rerun the host golden vectors, audit
linked symbols, and remeasure the real device.
