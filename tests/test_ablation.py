import numpy as np
import pytest

from ferc_tinyml.ablation import apply_terminal_decision, summarize_predictions


def test_terminal_heuristic_and_cic_null_are_distinct():
    uncertainty = np.array([.1, .4, .41])
    np.testing.assert_array_equal(
        apply_terminal_decision(uncertainty, 'mass_heuristic', .4),
        [True, True, False])
    np.testing.assert_array_equal(
        apply_terminal_decision(uncertainty, 'cic', .4), [True, True, False])
    np.testing.assert_array_equal(
        apply_terminal_decision(uncertainty, 'cic', None), [False, False, False])


def test_summary_uses_accepted_only_risk_and_shared_cost_profile():
    result = summarize_predictions(
        labels=np.array([0, 1, 2, 3]),
        predictions=np.array([0, 2, 2, 1]),
        errors=np.array([0, 1, 0, 1]),
        accepted=np.array([True, False, False, True]),
        exits=np.array([0, 1, 2, 0]),
        costs=np.array([10, 20, 30]),
        gate_costs=np.array([1, 2, 3, 4]),
        null=False)
    assert result['sample_count'] == 4
    assert result['overall_accuracy'] == .5
    assert result['acceptance_rate'] == .5
    assert result['accepted_count'] == 2
    assert result['selective_risk'] == .5
    assert result['exit_counts'] == [2, 1, 1]
    assert result['mean_backbone_macs'] == 17.5
    assert result['mean_gate_macs'] == 2.5
    assert result['mean_total_macs'] == 20.


def test_zero_acceptance_has_null_selective_risk():
    result = summarize_predictions([0], [1], [1], [False], [2],
                                   np.array([1, 2, 3]), [0], True)
    assert result['acceptance_rate'] == 0.
    assert result['selective_risk'] is None
    assert result['null'] is True


def test_summary_rejects_inconsistent_evidence():
    args = dict(labels=np.array([0]), predictions=np.array([1]),
                errors=np.array([0]), accepted=np.array([True]),
                exits=np.array([0]), costs=np.array([1, 2]), gate_costs=np.array([0]))
    with pytest.raises(ValueError, match='error'):
        summarize_predictions(**args, null=False)
    args['errors'] = np.array([1])
    args['accepted'] = np.array([True])
    with pytest.raises(ValueError, match='NULL'):
        summarize_predictions(**args, null=True)
    with pytest.raises(ValueError, match='terminal'):
        apply_terminal_decision([.1], 'unknown', .4)
