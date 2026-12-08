"""TinyHAR-UQ-inspired temporal CNN; actual host quantized kernels, not MCU firmware."""
import copy
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.ao import quantization as tq

from .data import sha256, verify_file


class TinyMultiExit(nn.Module):
    def __init__(self, in_channels=9, channels=(8, 16, 24), classes=6, window=128):
        super().__init__()
        if len(channels) != 3 or window != 128 or min(channels) <= 0 or classes < 2:
            raise ValueError('Require three positive widths, window=128, classes>=2')
        self.spec = dict(in_channels=in_channels, channels=list(channels), classes=classes, window=window)
        self.quant = tq.QuantStub()
        self.stages = nn.ModuleList()
        self.heads = nn.ModuleList()
        previous, width = in_channels, window
        for c in channels:
            self.stages.append(nn.Sequential(nn.Conv2d(previous, c, (1, 5),
                                                        stride=(1, 2), padding=(0, 2)), nn.ReLU()))
            width = (width + 1) // 2
            self.heads.append(nn.Sequential(nn.AvgPool2d((1, width)), nn.Flatten(1),
                                           nn.Linear(c, classes), nn.ReLU(), tq.DeQuantStub()))
            # Positive initial evidence avoids all-dead ReLU heads.
            nn.init.constant_(self.heads[-1][2].bias, 1.)
            previous = c

    def iter_exits(self, x):
        z = self.quant(x.unsqueeze(2))
        for stage, head in zip(self.stages, self.heads):
            z = stage(z)
            yield head(z)

    def forward(self, x):
        return list(self.iter_exits(x))

    def cost_profile(self):
        """Analytic multiply-accumulates, including all visited exit heads.

        Excludes pooling/additions/normalization/routing overhead; not latency.
        """
        previous, width, total, result = self.spec['in_channels'], self.spec['window'], 0, []
        for c in self.spec['channels']:
            width = (width + 1) // 2
            total += width * previous * c * 5 + c * self.spec['classes']
            result.append(total)
            previous = c
        return result


def evidence_stats(evidence):
    alpha = evidence + 1.
    total = alpha.sum(dim=1, keepdim=True)
    return dict(alpha=alpha, probabilities=alpha / total,
                mass=(alpha.shape[1] / total).squeeze(1))


def evidential_loss(evidence, target):
    """Expected Dirichlet log loss, a project choice; no claim of original loss."""
    alpha = evidence + 1.
    return (torch.digamma(alpha.sum(1)) - torch.digamma(alpha.gather(1, target[:, None]).squeeze(1))).mean()


def prepare_qat_model(model, backend):
    if backend not in torch.backends.quantized.supported_engines:
        raise ValueError(f'Unsupported quantization backend {backend}')
    torch.backends.quantized.engine = backend
    model = copy.deepcopy(model).train()
    for stage in model.stages:
        tq.fuse_modules(stage, [['0', '1']], inplace=True)
    for head in model.heads:
        tq.fuse_modules(head, [['2', '3']], inplace=True)
    model.qconfig = tq.get_default_qat_qconfig(backend)
    return tq.prepare_qat(model, inplace=False)


def convert_int8(qat):
    frozen = copy.deepcopy(qat).eval()
    frozen.apply(tq.disable_observer)
    return tq.convert(frozen, inplace=False)


@torch.inference_mode()
def route_one(model, x, policy, confidence=.8, mass=.4, budget=None):
    if x.shape != (1, model.spec['in_channels'], model.spec['window']):
        raise ValueError('Routing requires one correctly shaped sample')
    if policy not in ('full', 'confidence', 'budget'):
        raise ValueError(f'Unknown policy {policy}')
    if not 0 <= confidence <= 1 or not 0 <= mass <= 1:
        raise ValueError('Thresholds must be in [0,1]')
    costs = model.cost_profile()
    if policy == 'budget' and (budget is None or budget < costs[0]):
        raise ValueError('budget cannot reach the first exit')
    if policy == 'full':
        z = model.quant(x.unsqueeze(2))
        for stage in model.stages:
            z = stage(z)
        evidence = model.heads[-1](z)
        return dict(exit=2, evidence=evidence,
                    macs=costs[-1] - sum(model.spec['channels'][:-1])*model.spec['classes'],
                    accepted=True, prediction=int(evidence.argmax(1).item()),
                    uncertainty=float(evidence_stats(evidence)['mass'].item()))
    for i, evidence in enumerate(model.iter_exits(x)):
        stats = evidence_stats(evidence)
        if policy == 'confidence':
            accepted = bool(stats['probabilities'].max() >= confidence)
            stop = accepted or i == 2
        else:
            accepted = bool(stats['mass'].item() <= mass)
            stop = accepted or i == 2 or costs[i+1] > budget
        if stop:
            return dict(exit=i, evidence=evidence, macs=costs[i], accepted=accepted,
                        prediction=int(evidence.argmax(1).item()),
                        uncertainty=float(stats['mass'].item()))


@torch.inference_mode()
def export_int8(model, directory, example, normalization=None):
    """Export per-stage host graphs, raw quantized weights and golden outputs."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    quant = model.quant
    info = dict(spec=model.spec, backend=torch.backends.quantized.engine,
                torch_version=torch.__version__, host_only=True,
                input_scale=float(quant.scale), input_zero_point=int(quant.zero_point),
                input_domain='train-normalized float window', normalization=normalization,
                activation_dtype='quint8', weight_dtype='qint8',
                float_operations=['input normalization', 'bias storage/backend requantization',
                                  'Dirichlet probabilities/mass', 'host controller'],
                layers={}, artifacts={})
    weights = {}
    z = quant(example.unsqueeze(2))
    for i, (stage, head) in enumerate(zip(model.stages, model.heads)):
        torch.jit.trace(stage, z).save(str(directory / f'stage_{i}.pt'))
        z = stage(z)
        torch.jit.trace(head, z).save(str(directory / f'head_{i}.pt'))
        for name, layer in [(f'stage_{i}', stage[0]), (f'head_{i}', head[2])]:
            w = layer.weight()
            if w.dtype != torch.qint8:
                raise ValueError('Export requires actually quantized weights')
            weights[name + '_int8'] = w.int_repr().numpy()
            weights[name + '_bias_fp32'] = layer.bias().detach().numpy()
            per_channel = w.qscheme() in (torch.per_channel_affine, torch.per_channel_symmetric)
            scales = w.q_per_channel_scales().tolist() if per_channel else [w.q_scale()]
            zeros = w.q_per_channel_zero_points().tolist() if per_channel else [w.q_zero_point()]
            info['layers'][name] = dict(weight_shape=list(w.shape), scales=scales, zero_points=zeros,
                axis=w.q_per_channel_axis() if per_channel else None,
                output_scale=float(layer.scale), output_zero_point=int(layer.zero_point))
    np.savez_compressed(directory / 'weights.npz', **weights)
    np.savez_compressed(directory / 'golden.npz', inputs=example.numpy(),
                        **{f'exit_{i}': e.numpy() for i, e in enumerate(model(example))})
    for name in ['weights.npz', 'golden.npz'] + [f'{kind}_{i}.pt' for i in range(3) for kind in ('stage', 'head')]:
        info['artifacts'][name] = sha256(directory / name)
    (directory / 'quantization.json').write_text(json.dumps(info, indent=2), encoding='utf-8')
    return info


def load_int8(directory):
    directory = Path(directory)
    info = json.loads((directory / 'quantization.json').read_text(encoding='utf-8'))
    if info['backend'] not in torch.backends.quantized.supported_engines:
        raise ValueError('Export backend unavailable on this host')
    for name, digest in info['artifacts'].items():
        verify_file(directory / name, digest)
    torch.backends.quantized.engine = info['backend']
    model = TinyMultiExit(**info['spec']).eval()
    model.quant = torch.ao.nn.quantized.Quantize(info['input_scale'], info['input_zero_point'], torch.quint8)
    model.stages = nn.ModuleList([torch.jit.load(str(directory / f'stage_{i}.pt')) for i in range(3)])
    model.heads = nn.ModuleList([torch.jit.load(str(directory / f'head_{i}.pt')) for i in range(3)])
    with np.load(directory / 'golden.npz', allow_pickle=False) as golden, torch.inference_mode():
        outputs = model(torch.from_numpy(golden['inputs']))
        if not all(np.array_equal(e.numpy(), golden[f'exit_{i}']) for i, e in enumerate(outputs)):
            raise ValueError('Host INT8 golden-vector mismatch after reload')
    return model
