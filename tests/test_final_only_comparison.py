import numpy as np
import pytest
import torch

from ferc_tinyml import final_only_comparison as comparison
from ferc_tinyml.models import TinyMultiExit, convert_int8, prepare_qat_model


def test_quantized_final_only_matches_final_head_without_early_heads():
    torch.manual_seed(17)
    torch.set_num_threads(1)
    x = torch.randn(5, 9, 128)
    qat = prepare_qat_model(TinyMultiExit(), 'onednn')
    qat(x)
    model = convert_int8(qat.eval())
    expected = model(x)[-1]
    calls = []
    handles = [head.register_forward_hook(lambda *args: calls.append(1))
               for head in model.heads[:-1]]
    try:
        actual = comparison.final_only_outputs(model, x, batch_size=2)
    finally:
        for handle in handles:
            handle.remove()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert calls == []
    assert comparison.final_only_macs(model) == 74384


def paired_fixture():
    rows = {'ids': np.array(['a', 'b', 'c', 'd']),
            'subject': np.array([10, 10, 16, 16]),
            'y': np.array([0, 1, 2, 3])}
    routes = {'ids': rows['ids'].copy(), 'subject': rows['subject'].copy(),
              'labels': rows['y'].copy()}
    for prefix in ('base', 'corrected'):
        routes[prefix + '_predictions'] = np.array([0, 1, 0, 3])
        routes[prefix + '_macs'] = np.array([20, 30, 40, 50])
    for variant in ('B0', 'B1', 'B2', 'P'):
        routes[variant + '_accepted'] = np.array([True, True, False, True])
    return rows, routes


def test_paired_metrics_keep_all_input_accuracy_and_accepted_risk_distinct():
    rows, routes = paired_fixture()
    result = comparison.paired_metrics(np.array([0, 1, 2, 0]), rows, routes, 100)
    assert result['full']['accuracy'] == .75
    assert result['full']['acceptance_rate'] == 1
    assert result['P']['accuracy'] == .75
    assert result['P']['acceptance_rate'] == .75
    assert result['P']['selective_risk'] == 0
    assert result['P']['mean_accounted_macs'] == 35
    assert result['P_vs_full']['mac_reduction_fraction'] == .65
    routes['P_accepted'][:] = False
    assert comparison.paired_metrics(np.array([0, 1, 2, 0]), rows, routes, 100)['P']['selective_risk'] is None


@pytest.mark.parametrize('field', ['ids', 'subject', 'labels'])
def test_pairing_rejects_mismatched_identity_subject_or_label(field):
    rows, routes = paired_fixture()
    routes[field][0] = routes[field][-1]
    with pytest.raises(ValueError, match='pair'):
        comparison.paired_metrics(rows['y'], rows, routes, 100)


def test_pairing_rejects_duplicate_window_ids():
    rows, routes = paired_fixture()
    rows['ids'][1] = rows['ids'][0]
    routes['ids'] = rows['ids'].copy()
    with pytest.raises(ValueError, match='duplicate'):
        comparison.paired_metrics(rows['y'], rows, routes, 100)


@pytest.mark.parametrize('mismatch', ['policy_revision', 'seed_contract'])
def test_source_pairing_rejects_wrong_policy_revision_or_seed_contract(mismatch):
    study = {'seeds': [42, 43, 44, 45, 46], 'source_commit': 'original'}
    backbone = {'seed': 42, 'commit': 'original'}
    policy = {'seed': 42, 'commit': 'original', 'parent_manifest_sha256': 'digest'}
    comparison.validate_sources(study, backbone, policy, 42, 'digest')
    if mismatch == 'policy_revision':
        policy['commit'] = 'different'
    else:
        study['seeds'] = [41, 42, 43, 44, 45]
    with pytest.raises(ValueError, match='source|Seed'):
        comparison.validate_sources(study, backbone, policy, 42, 'digest')
