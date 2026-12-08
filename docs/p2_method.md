# P2 method and deployment boundary

The approved P2 gate is a common two/three-exit INT8 temporal backbone with
trainable evidential heads, executable early stopping, export and quantization
comparison. We implement three ordinary temporal convolutions with kernels
5, strides 2 and widths 8/16/24, represented by height-one Conv2d for the
available host quantization operators. Input is nine UCI inertial channels ×
128 samples; each exit has global average pooling, Linear(6) and ReLU evidence.
The three heads have equal training weight. No original unavailable TinyHAR
architecture/hyperparameter is asserted. No DS-CNN claim is made.

For evidence e>=0, alpha=e+1, p_k=alpha_k/sum(alpha), and mass=6/sum(alpha).
The project-chosen loss is the expected Dirichlet categorical log loss:
digamma(sum(alpha))-digamma(alpha_y), averaged over samples and exits.
There is no KL regularizer or claimed uncertainty calibration. The Dirichlet
head family follows [Sensoy et al.](https://arxiv.org/abs/1806.01768); this is
not a reproduction of TinyHAR's unverified loss. Confidence routing here uses
max Dirichlet probability, not max-softmax. Both probability and mass interfaces
are exposed for later streaming set/routing experiments.

Training settings in `configs/experiment.yaml` were fixed before the real run:
seed 42, Adam, batch 128, 12 warmup epochs at .003, 6 QAT epochs at .0005, two
CPU threads, no validation-based checkpoint selection. Only train tensors enter
gradient updates and activation observers. All observers are disabled before
model-select evaluation. Router-fit, CIC-cal and final-test arrays do not enter
prediction or fitting. Subject roles/manifest and input SHA256 are checked.

The available tested Torch 2.15.0+cpu Windows wheel reports only `onednn` as a
quantized engine. Eager Conv/ReLU and Linear/ReLU fusion, prepare_qat and convert
produce real qint8 weights and quint8 activations. See the official
[QAT API](https://docs.pytorch.org/docs/main/generated/torch.ao.quantization.prepare_qat.html)
and [quantization reference](https://docs.pytorch.org/docs/main/quantization-support.html).
These APIs and TorchScript are deprecated in the installed version; runtime
warnings are logged. Their continued availability was tested here, not assumed.

FP32 warmup and QAT use related but different trained weights. Therefore that
accuracy difference combines fine-tuning and quantization. The frozen-observer
QAT and converted model comparisons report prediction agreement and maximum/
mean evidence differences plus maximum probability error. No equality of QAT
and real INT8 is assumed. Host exported stage/head graphs must reproduce the
actual converted model exactly across all model-select cases, not just goldens.
Exported golden inputs are normalized development samples; train normalization
mean/scale is embedded in the export metadata for future raw-input pipelines.

Static full-depth computes stages and only the final head. Confidence routing
stops on max(p)>=.8 or final exit, accepting only if threshold passed. The
inspired budget controller accepts on mass<=.4, otherwise continues if the next
visited-exit MAC count fits; at the budget/final boundary it abstains if the mass
criterion still fails. The fixed default budget is the second exit cost. These
controllers are project adaptations, without TinyHAR streaming CP reproduction
or risk certification. Strict stopping is implemented with a lazy iterator.

Analytic MACs count kernel multiplications and visited Linear heads, including
prior head work for dynamic routes, excluding pooling/additions/score/controller
operations. Full-depth skips earlier head MACs. Neither MACs nor wall-clock
host timing represents measured MCU cycles/energy. Quantized weight payload
does not include all metadata, activation/input buffers, stack or firmware.
Host serialization sizes are not MCU memory measurements.

P7 must map signedness, biases, accumulation/requantization/rounding, average
pooling, raw-input normalization and final evidence arithmetic to a tested
fixed-point deployment; then regenerate/recalibrate scores if changed. No MCU
numeric parity or resource feasibility is claimed in P2.
