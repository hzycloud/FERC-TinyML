"""Analytical checks for read-only, development-frozen P9 diagnostics."""
import itertools

import numpy as np
import pytest


def test_transition_oracle_exhaustive_patterns_and_budget():
    from ferc_tinyml.p9_diagnosis import exit_diagnostics
    correct = np.array(list(itertools.product([False, True], repeat=3))).T
    predictions = (~correct).astype(int)
    result = exit_diagnostics(predictions, np.zeros(8, dtype=int), [10, 20, 40], 40)
    assert result['exit_accuracy'] == [.5, .5, .5]
    assert result['transitions'][0]['counts'] == {'CC': 2, 'WC': 2, 'WW': 2, 'CW': 2}
    assert result['oracle']['accuracy'] == 7 / 8
    assert result['oracle']['mean_macs'] == 16.25
    assert result['recoverable'][0]['count'] == 3
    limited = exit_diagnostics(predictions, np.zeros(8, dtype=int), [10, 20, 40], 20)
    assert limited['oracle']['accuracy'] == 6 / 8


def test_mean_budget_oracle_never_exceeds_limit():
    from ferc_tinyml.p9_diagnosis import budget_oracle
    predictions = np.array([[1, 1, 1, 0], [0, 1, 1, 0], [0, 0, 1, 1]])
    result = budget_oracle(predictions, np.zeros(4, dtype=int), [10, 20, 40], 15)
    assert result['accuracy'] == .5
    assert result['mean_macs'] == 12.5
    with pytest.raises(ValueError):
        budget_oracle(predictions, np.zeros(4, dtype=int), [10, 20, 40], 9)


def test_binary_metrics_ties_polarity_and_undefined():
    from ferc_tinyml.p9_diagnosis import binary_diagnostics
    result = binary_diagnostics([0, 1, 0, 1], [.1, .9, .2, .8], .5)
    assert result['auroc'] == 1
    assert result['auprc_ap'] == 1
    assert result['accuracy'] == 1
    assert result['recall'] == 1
    tied = binary_diagnostics([0, 1], [.5, .5], .5)
    assert tied['auroc'] == .5
    assert tied['positive_predictions'] == 0  # strict >, matching route
    undefined = binary_diagnostics([0, 0], [.1, .2], .5)
    assert undefined['auroc'] is None
    assert undefined['auprc_ap'] is None
    assert undefined['recall'] is None
    positive_only = binary_diagnostics([1, 1], [.1, .2], .5)
    assert positive_only['auroc'] is None
    assert positive_only['auprc_ap'] is None
    inclusive = binary_diagnostics([0, 1], [.5, .5], .5, inclusive=True)
    assert inclusive['positive_predictions'] == 2


def test_operating_point_selection_is_development_only_and_keeps_ties():
    from ferc_tinyml.p9_diagnosis import freeze_operating_points, operating_point
    scores = np.array([.1, .1, .3, .9])
    predictions = np.array([0, 0, 1, 1])
    labels = np.zeros(4, dtype=int)
    points = freeze_operating_points(scores, predictions, labels, [.1, .3, .9], 'model_select')
    match = next(p for p in points if p['criterion'] == 'acceptance' and p['target'] == .5)
    assert match['threshold'] == .1
    assert operating_point(scores, predictions, labels, match['threshold'])['acceptance'] == .5
    assert operating_point(scores, predictions, labels, None)['risk'] is None
    with pytest.raises(ValueError, match='model_select'):
        freeze_operating_points(scores, predictions, labels, [.1], 'test')


def test_pareto_uses_risk_acceptance_cost_and_retains_equal_points():
    from ferc_tinyml.p9_diagnosis import pareto_mask
    rows = [
        {'risk': .1, 'acceptance': .8, 'cost': 20},
        {'risk': .2, 'acceptance': .7, 'cost': 30},
        {'risk': .05, 'acceptance': .6, 'cost': 40},
        {'risk': .1, 'acceptance': .8, 'cost': 20},
        {'risk': None, 'acceptance': 0, 'cost': 10},
    ]
    assert pareto_mask(rows) == [True, False, True, True, False]
