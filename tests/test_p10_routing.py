"""P10 information boundaries and analytical objective checks."""
import numpy as np
import pytest


def test_integrated_utility_penalizes_confident_errors_and_damage():
    from ferc_tinyml.p10_routing import utility_targets
    pred = np.array([[0, 1, 0, 1], [1, 0, 0, 1]])
    scores = np.full((2, 4), .5)
    dc, du = utility_targets(pred, np.zeros(4, int), scores, scores.ravel(), .1)
    np.testing.assert_array_equal(dc, [[-1, 1, 0, 0]])
    assert du[0, 0] < 0 < du[0, 1]
    assert du[0, 2] == du[0, 3] == 0


def test_fit_is_role_restricted_and_ridge_deterministic():
    from ferc_tinyml.p10_routing import fit_heads
    x = np.arange(36).reshape(2, 6, 3) / 36
    y = np.ones((1, 6)) * .2
    w = fit_heads(x, y, .01, role='router_fit')
    assert w.shape == (1, 4)
    np.testing.assert_allclose(w, fit_heads(x, y, .01, role='router_fit'))
    with pytest.raises(ValueError, match='router_fit'):
        fit_heads(x, y, .01, role='test')
    with pytest.raises(ValueError):
        fit_heads(x, y * np.nan, .01, role='router_fit')


def test_causal_route_ignores_future_features_and_enforces_budget():
    from ferc_tinyml.p10_routing import causal_exits
    x = np.zeros((3, 2, 9))
    w = np.zeros((2, 10)); w[:, -1] = 1
    a = causal_exits(x, w, [10, 20, 40], 20, [0.4, .6], 0, 0)
    np.testing.assert_array_equal(a, [1, 1])
    w[0, -1] = -1
    a = causal_exits(x, w, [10, 20, 40], 40, [.4, .6], 0, 0)
    x[1:] = np.nan  # unevaluated future exits must not be read
    np.testing.assert_array_equal(causal_exits(x, w, [10, 20, 40], 40, [.4, .6], 0, 0), a)
    with pytest.raises(ValueError):
        causal_exits(x, w, [10, 20, 40], 9, [.4, .6], 0, 0)


def test_fixed_matching_uses_development_weights_not_test_targets():
    from ferc_tinyml.p10_routing import match_gates, mixture_point
    points = [dict(threshold=None, acceptance=0., accepted_errors=0, accepted_count=0, n=100),
              dict(threshold=.2, acceptance=.4, accepted_errors=2, accepted_count=40, n=100),
              dict(threshold=.8, acceptance=.8, accepted_errors=12, accepted_count=80, n=100)]
    frozen = match_gates(points, 'acceptance', .6, role='model_select')
    assert frozen['weight_high'] == pytest.approx(.5)
    p = mixture_point([.1, .3, .6, .9], [0, 0, 1, 1], frozen)
    assert p['acceptance'] == .5
    with pytest.raises(ValueError, match='model_select'):
        match_gates(points, 'risk', .1, role='test')


def test_budget_hash_mixture_is_row_order_invariant():
    from ferc_tinyml.p10_routing import hash_mixture
    ids = np.array(['a', 'b', 'c', 'd'])
    chosen = hash_mixture(ids, .5, 42)
    np.testing.assert_array_equal(chosen[::-1], hash_mixture(ids[::-1], .5, 42))
    assert not hash_mixture(ids, 0, 42).any()
    assert hash_mixture(ids, 1, 42).all()


def test_weighted_objective_equals_weighted_target():
    from ferc_tinyml.p10_routing import fit_heads
    x = np.linspace(0, 1, 60).reshape(3, 10, 2)
    dc = np.tile(np.linspace(-1, 1, 10), (2, 1))
    du = np.tile(np.linspace(1, -.5, 10), (2, 1))
    beta, ridge = 2., .01
    target = (dc + beta * du) / (1 + beta)
    w = fit_heads(x, target, ridge, 'router_fit')
    # First-order condition of the normalized multiobjective loss.
    design = np.c_[x[0], np.ones(10)]
    residual = design.T @ (design @ w[0] - target[0]) + ridge * np.r_[w[0, :-1], 0]
    np.testing.assert_allclose(residual, 0, atol=2e-6)


def test_unmatchable_acceptance_and_all_wrong_risk_keep_null():
    from ferc_tinyml.p10_routing import match_gates
    points = [dict(threshold=None, acceptance=0., accepted_errors=0, n=10),
              dict(threshold=.5, acceptance=.5, accepted_errors=5, n=10)]
    assert not match_gates(points, 'acceptance', .9, 'model_select')['matched']
    p = match_gates(points, 'risk', .1, 'model_select')
    assert p['development_acceptance'] == 0
    assert not p['matched']


def test_partial_evaluation_cannot_overwrite_frozen_artifacts(tmp_path):
    from ferc_tinyml.p10_routing import require_absent
    frozen = tmp_path / 'cic_freeze.json'
    frozen.touch()
    with pytest.raises(FileExistsError):
        require_absent([tmp_path / 'evaluation.json', frozen])


def test_singleton_seed_mean_does_not_claim_a_confidence_interval(monkeypatch):
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    from build_p10_report import seed_summary
    result = seed_summary([.2])
    assert result['mean'] == .2 and result['n'] == 1
    assert result['std'] is result['ci_low'] is result['ci_high'] is None
    assert seed_summary([.1, .2])['ci_high'] > .15
