from pathlib import Path
import hashlib
import json

import numpy as np
import pytest
import torch

from ferc_tinyml.models import TinyMultiExit, convert_int8, prepare_qat_model


def _record(seed=42, samples=40):
    generator = np.random.default_rng(seed)
    labels = generator.integers(0, 3, size=samples)
    evidence = generator.normal(size=(3, samples, 3)).astype(np.float32)
    probabilities = np.exp(evidence)
    probabilities /= probabilities.sum(axis=2, keepdims=True)
    predictions = probabilities.argmax(axis=2)
    return {
        'labels': labels,
        'evidence': evidence,
        'probabilities': probabilities,
        'predictions': predictions,
        'terminal_features': evidence[-1].copy(),
        'costs': np.array([10, 20, 30]),
        'ids': np.array([f'{seed}-{i}' for i in range(samples)]),
        'subjects': np.full(samples, 10, dtype=np.int64),
    }


def test_policy_fit_uses_development_roles_and_never_accepts_test_input():
    from ferc_tinyml.external_comparison import fit_external_policy

    config = {
        'seed': 42,
        'selective_coverage': .8,
        'laplace_coverage': .8,
        'sgr_risk': .1,
        'cic_delta': .05,
        'head_epochs': 10,
        'learning_rate': .03,
        'entropy_thresholds': [.2, .4, .6, .8, 1.],
        'mean_cost_limit': 25.,
    }
    policy = fit_external_policy(
        router_fit=_record(1), model_select=_record(2), config=config)
    assert set(policy['public']['methods']) == {
        'branchynet', 'selectivenet_adaptation',
        'laplace_redux_adaptation', 'eefp_correction', 'sgr'}
    assert policy['public']['data_roles_used'] == [
        'router_fit', 'model_select']
    assert policy['public']['test_accessed'] is False


def test_external_test_metrics_keep_null_and_accepted_risk_distinct():
    from ferc_tinyml.external_comparison import summarize_external_outcome

    result = summarize_external_outcome(
        labels=np.array([0, 1, 2, 0]),
        predictions=np.array([0, 2, 2, 1]),
        accepted=np.array([True, False, False, True]),
        exits=np.array([0, 2, 2, 1]),
        costs=np.array([10, 20, 30]),
        null=False)
    assert result['accuracy'] == .5
    assert result['acceptance_rate'] == .5
    assert result['selective_risk'] == .5
    assert result['mean_total_macs'] == 22.5

    result = summarize_external_outcome(
        labels=np.array([1]), predictions=np.array([0]),
        accepted=np.array([False]), exits=np.array([2]),
        costs=np.array([10, 20, 30]), null=True)
    assert result['selective_risk'] is None
    assert result['null'] is True


def test_runner_refuses_existing_output_before_loading_parents(tmp_path):
    from ferc_tinyml.external_comparison import run_external_comparison

    output = tmp_path / 'exists'
    output.mkdir()
    with pytest.raises(FileExistsError):
        run_external_comparison({}, tmp_path / 'study', tmp_path / 'data', output)


def test_external_outputs_use_pooled_penultimate_features_not_logits():
    from ferc_tinyml.external_comparison import external_outputs

    torch.manual_seed(19)
    x = torch.randn(7, 9, 128)
    qat = prepare_qat_model(TinyMultiExit(), 'onednn')
    qat(x)
    model = convert_int8(qat.eval())
    outputs, features = external_outputs(model, x, batch_size=3)
    assert len(outputs) == 3
    assert features.shape == (7, 24)
    assert torch.isfinite(features).all()


def test_terminal_head_payload_is_dequantized_with_export_metadata(tmp_path):
    from ferc_tinyml.external_comparison import load_terminal_linear_weights

    import json

    (tmp_path / 'quantization.json').write_text(json.dumps({
        'layers': {
            'head_2': {
                'scales': [.5, .25],
                'zero_points': [1, 0],
            },
        },
    }), encoding='utf-8')
    np.savez(
        tmp_path / 'weights.npz',
        head_2_int8=np.array([[1, 3], [4, 2]], dtype=np.int8),
        head_2_bias_fp32=np.array([.1, -.2], dtype=np.float32),
    )
    weights, biases = load_terminal_linear_weights(tmp_path)
    np.testing.assert_allclose(
        weights, np.array([[0., 1.], [1., .5]]))
    np.testing.assert_allclose(biases, [.1, -.2])


def test_external_output_verifier_checks_hashes_and_five_method_classes(tmp_path):
    from ferc_tinyml.external_comparison import verify_external_output

    methods = [
        'branchynet', 'selectivenet_adaptation',
        'laplace_redux_adaptation', 'eefp_correction', 'sgr']
    summary = {
        'status': 'PASS_EXTERNAL_FIVE_CLASS_COMPARISON',
        'method_classes_executed': 5,
        'methods': methods,
        'seeds': [42, 43, 44, 45, 46],
        'per_seed': [
            {'seed': seed, 'method': method, 'class': f'class-{method}'}
            for seed in range(42, 47) for method in methods
        ],
    }
    summary_path = tmp_path / 'summary.json'
    summary_path.write_text(json.dumps(summary), encoding='utf-8')
    digest = hashlib.sha256(summary_path.read_bytes()).hexdigest()
    (tmp_path / 'manifest.json').write_text(json.dumps({
        'status': 'COMPLETED',
        'stage': 'EXTERNAL_BASELINE_COMPARISON',
        'artifacts': {'summary.json': digest},
    }), encoding='utf-8')
    result = verify_external_output(tmp_path)
    assert result['method_classes'] == 5
    summary_path.write_text('{}', encoding='utf-8')
    with pytest.raises(ValueError, match='SHA256'):
        verify_external_output(tmp_path)
