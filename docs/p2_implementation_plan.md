# P2 shared backbone implementation plan

Approved spec: supplied execution plan P2. This stage executes that design;
architecture details below are project choices, not recovered TinyHAR settings.

Architecture: temporal 1D convolution represented as height-one Conv2d for
tested eager QAT kernels. Three Conv/ReLU stages, stride 2, kernel 5, channels
8/16/24; each followed by its own global-average/linear/ReLU evidence head.
Input N×C×128, six classes. Uniform expected Dirichlet log-loss over heads.
alpha=evidence+1, p=alpha/sum(alpha), mass=K/sum(alpha). Head evidence is
nonnegative; normalization is explicitly host float postprocessing.

Compare FP32 warmup, frozen-observer fake-quant QAT and converted actual INT8
CPU kernels on the same model-select subjects. Preserve train/router/select/
cal/test boundaries; do not evaluate final test in P2. Normalize using P1
train statistics. Train QAT observers on train only, then disable observers
before all validation. No inference-mode updates to model state.

Provide static deepest, confidence exit and inspired evidence-mass/budget
controllers. Budget units are analytic MACs, not fabricated measured cycles or
energy. Stop computation physically using a lazy exit iterator. A budget below
first exit errors; on budget fallback return current exit, with acceptance or
abstention explicitly separate. Streaming CP interface is exposed through per
exit probabilities, but unknown original streaming code is not invented.

- [x] Test output shapes, positive alpha, gradient flow to each stage/head.
- [x] Test real quantized Conv/Linear weights, lazy stopping and budget bounds.
- [x] Test actual INT8 export/reload parity and routed output/full-head parity.
- [x] Implement models.py using prepare_qat/convert; export quantization spec,
  int_repr weights, scales, biases, TorchScript modules and golden vectors.
- [x] Test training uses train/select only; reject corrupt artifacts, invalid
  configs, split inconsistencies and existing run directories.
- [x] Implement experiment.py and CLI train; save epoch logs, frozen weights,
  artifact hashes, configs, environment and FP32/QAT/INT8 comparison metrics.
- [x] Run real UCI training and QAT; verify same-seed repeat and parity.
- [x] Run tests and independent code review, record limitations, commit P2.

Do not claim this host export is MCU firmware: quint8 activation tensors,
qint8 weights, FP32 biases/backend requantization and float score calculation
must be mapped/verified for the target in P7. TorchScript serialized bytes are
not STM32 Flash usage; analytic live tensors are not measured SRAM usage.
