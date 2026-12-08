import json

import pytest
import torch

from ferc_tinyml.models import (TinyMultiExit, evidence_stats, evidential_loss,
                              prepare_qat_model, convert_int8, route_one,
                              export_int8, load_int8)


def test_shapes_evidence_and_all_heads_trainable():
    torch.manual_seed(3)
    model = TinyMultiExit()
    x, y = torch.randn(4, 9, 128), torch.tensor([0, 1, 2, 3])
    outputs = model(x)
    assert len(outputs) == 3
    loss = sum(evidential_loss(e, y) for e in outputs)
    loss.backward()
    for i, e in enumerate(outputs):
        assert e.shape == (4, 6) and (e >= 0).all()
        stats = evidence_stats(e)
        torch.testing.assert_close(stats['probabilities'].sum(1), torch.ones(4))
        assert (stats['alpha'] >= 1).all()
        assert (stats['mass'] > 0).all() and (stats['mass'] <= 1).all()
        assert model.stages[i][0].weight.grad.abs().sum() > 0
        assert model.heads[i][2].weight.grad.abs().sum() > 0


def calibrated_pair():
    torch.manual_seed(7)
    torch.set_num_threads(1)
    model = prepare_qat_model(TinyMultiExit(), 'onednn')
    x = torch.randn(8, 9, 128)
    model(x)
    model.apply(torch.ao.quantization.disable_observer)
    model.eval()
    return model, convert_int8(model), x


def test_real_int8_kernels_and_export_roundtrip(tmp_path):
    qat, quant, x = calibrated_pair()
    assert quant.stages[0][0].weight().dtype == torch.qint8
    assert quant.heads[0][2].weight().dtype == torch.qint8
    result = export_int8(quant, tmp_path, x)
    assert result['host_only'] is True
    restored = load_int8(tmp_path)
    for a, b in zip(quant(x), restored(x)):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert (tmp_path / 'quantization.json').exists()
    assert (tmp_path / 'weights.npz').exists()


@pytest.mark.parametrize('quantized', [False, True])
def test_lazy_confidence_exit_skips_future_computation(quantized):
    qat, quant, x = calibrated_pair()
    model = quant if quantized else TinyMultiExit().eval()
    calls = []
    handle = model.stages[1].register_forward_hook(lambda *args: calls.append(1))
    result = route_one(model, x[:1], 'confidence', confidence=0.)
    handle.remove()
    assert result['exit'] == 0 and calls == []
    torch.testing.assert_close(result['evidence'], model(x[:1])[0], rtol=0, atol=0)


def test_budget_fallback_and_full_depth():
    _, model, x = calibrated_pair()
    costs = model.cost_profile()
    assert costs[0] < costs[1] < costs[2]
    with pytest.raises(ValueError, match='budget'):
        route_one(model, x[:1], 'budget', budget=costs[0]-1)
    result = route_one(model, x[:1], 'budget', budget=costs[1], mass=0.)
    assert result['exit'] == 1 and result['macs'] == costs[1]
    assert result['accepted'] is False
    result = route_one(model, x[:1], 'full')
    assert result['exit'] == 2
    torch.testing.assert_close(result['evidence'], model(x[:1])[-1], rtol=0, atol=0)
    with pytest.raises(ValueError):
        route_one(model, x[:2], 'full')


def test_static_full_depth_skips_unused_intermediate_heads():
    _, model, x = calibrated_pair()
    calls = []
    handle = model.heads[0].register_forward_hook(lambda *args: calls.append(0))
    result = route_one(model, x[:1], 'full')
    handle.remove()
    assert calls == []
    assert result['macs'] == model.cost_profile()[-1] - 6*(8+16)


def test_reload_rejects_changed_quantizer_metadata(tmp_path):
    _, model, x = calibrated_pair()
    export_int8(model, tmp_path, x)
    path = tmp_path/'quantization.json'
    meta = json.loads(path.read_text())
    meta['input_scale'] *= 2
    path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match='golden'):
        load_int8(tmp_path)
