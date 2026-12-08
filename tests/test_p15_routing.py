"""P15 contracts: target signs, role isolation and causal conservative routing."""
import numpy as np
import pytest

from ferc_tinyml.p15_routing import acceptance_utility, continuation_destinations, route, quantize_weights, targets, candidate_specs


def test_correct_acceptance_reward_wrong_penalty_and_rejection():
    # One accepted correct, one accepted wrong, one rejected wrong.
    actual = acceptance_utility(np.array([[1, 0, 0]]), np.array([[.1, .1, .9]]), [.5])
    np.testing.assert_allclose(actual, [[1/9, -1, 0]])


def test_unsigned_correctness_does_not_wrap_wrong_acceptance_penalty():
    actual=acceptance_utility(np.array([[0,1]],dtype=np.uint8),np.array([[.1,.1]]),[.5])
    np.testing.assert_allclose(actual,[[-1,1/9]])


def test_forced_continuation_uses_baseline_terminal_not_oracle():
    base = np.array([[.1, .1], [.1, .9], [.1, .1]])
    np.testing.assert_array_equal(continuation_destinations(base, .5), [[1, 2], [2, 2]])


def test_conservative_route_never_extends_base_and_ignores_future_nan():
    features = np.zeros((3, 2, 9)); features[1:, 0] = np.nan
    base = np.array([[.1, .9], [.1, .1], [.1, .1]])
    weights = np.zeros((2, 10)); weights[:, -1] = 1
    exits, calls = route(features, base, weights, [.1, .1], 0, .5, conservative=True, margin=.02)
    np.testing.assert_array_equal(exits, [0, 1])
    np.testing.assert_array_equal(calls, [0, 1])


def test_conservative_negative_gain_prunes_and_exact_margin_preserves():
    f = np.zeros((3, 1, 9)); b = np.full((3, 1), .9)
    w = np.zeros((2, 10)); w[:, -1] = -.02
    e, _ = route(f, b, w, [0, 0], 0, .5, conservative=True, margin=.02)
    np.testing.assert_array_equal(e, [2])
    w[:, -1] = -.021
    e, _ = route(f, b, w, [0, 0], 0, .5, conservative=True, margin=.02)
    np.testing.assert_array_equal(e, [0])


def test_quantization_checks_overflow_instead_of_saturating_model():
    with pytest.raises(ValueError):
        quantize_weights(np.full((2, 10), 1e10))
    q = quantize_weights(np.full((2, 10), 1/32768))
    assert q.dtype == np.int32
    np.testing.assert_array_equal(q, np.ones((2, 10), dtype=np.int32))


def test_utility_target_follows_forced_baseline_destination():
    pred=np.array([[0,0],[1,0],[0,1]])
    label=np.array([1,1]); score=np.full((3,2),.1)
    base=np.array([[.9,.9],[.1,.9],[.1,.1]])
    acc, ca, destination=targets(pred,label,score,[.5],base,.5)
    np.testing.assert_array_equal(destination,[[1,2],[2,2]])
    np.testing.assert_array_equal(acc,[[1,1],[-1,1]])
    np.testing.assert_allclose(ca,[[10/9,10/9],[-10/9,10/9]])


def test_registered_grid_is_finite_and_does_not_duplicate_final_margin():
    specs=candidate_specs({'ridge':[.1,1.], 'lambda':[0.,.05], 'conservative_margin':[.02,.05]})
    assert len(specs)==24
    assert sum(s['family']=='P15-Final' for s in specs)==8
    assert len({s['id'] for s in specs})==24
