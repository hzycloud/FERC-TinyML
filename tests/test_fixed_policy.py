import math

import numpy as np

from ferc_tinyml.fixed_policy import (
    Q15_ONE,
    build_online_features_q15,
    linear_q15,
    round_ratio,
    simulate_route_q15,
    tanh_q15,
    terminal_logits_q15,
)


def test_signed_round_ratio_matches_integer_rounding():
    assert round_ratio(5, 2) == 3
    assert round_ratio(-5, 2) == -3
    assert round_ratio(5, -2) == -3
    assert round_ratio(-5, -2) == 3


def test_q15_tanh_tracks_reference_over_operating_range():
    values = np.arange(-10 * Q15_ONE, 10 * Q15_ONE + 1, Q15_ONE // 8)
    actual = np.array([tanh_q15(int(value)) for value in values])
    expected = np.tanh(values / Q15_ONE)
    assert np.max(np.abs(actual / Q15_ONE - expected)) < 1.1e-3
    assert tanh_q15(20 * Q15_ONE) == Q15_ONE
    assert tanh_q15(-20 * Q15_ONE) == -Q15_ONE


def test_q15_linear_matches_float_with_quantization_error():
    features = np.array([Q15_ONE, Q15_ONE // 2, -Q15_ONE // 4])
    weights = np.array([Q15_ONE // 2, -Q15_ONE // 3, Q15_ONE])
    bias = Q15_ONE // 5

    actual = linear_q15(features, weights, bias) / Q15_ONE
    expected = 1 * .5 + .5 * (-1 / 3) + (-.25) * 1 + .2
    assert abs(actual - expected) < 3 / Q15_ONE


def test_fixed_features_preserve_online_information_order():
    evidence = np.zeros((3, 1, 6), dtype=np.uint8)
    evidence[0, 0] = np.array([69, 5, 5, 5, 5, 5])
    evidence[1, 0] = np.array([5, 69, 5, 5, 5, 5])
    changed_future = evidence.copy()
    changed_future[2, 0] = np.array([5, 5, 69, 5, 5, 5])
    costs = np.array([10, 30, 70])
    qhats = np.array([Q15_ONE // 2] * 3)

    first = build_online_features_q15(
        evidence, qhats, costs, budget=70)
    future = build_online_features_q15(
        changed_future, qhats, costs, budget=70)

    np.testing.assert_array_equal(
        first['features'][0], future['features'][0])
    np.testing.assert_array_equal(
        first['features'][1], future['features'][1])
    assert not np.array_equal(
        first['features'][2], future['features'][2])
    assert first['features'][0, 0, 0] == round(0.30 * Q15_ONE)
    assert first['features'][0, 0, 3] > first['features'][2, 0, 3]
    assert first['predictions'][0, 0] == 0
    assert first['predictions'][1, 0] == 1


def test_fixed_entropy_is_close_to_float_reference():
    evidence = np.array([
        [[5, 17, 36, 2, 101, 13]],
        [[5, 17, 36, 2, 101, 13]],
    ], dtype=np.uint8)
    qhats = np.array([Q15_ONE, Q15_ONE])
    result = build_online_features_q15(
        evidence, qhats, np.array([10, 20]), budget=20)
    probabilities = (evidence + 1) / (evidence + 1).sum(axis=2, keepdims=True)
    expected = -(
        probabilities * np.log(np.maximum(probabilities, np.finfo(float).tiny))
    ).sum(axis=2) / math.log(6)
    assert abs(result['features'][0, 0, 1] / Q15_ONE - expected[0, 0]) < 3e-3


def test_fixed_features_apply_head_output_scale_before_dirichlet():
    evidence = np.array([
        [[15, 0, 0, 0, 0, 39]],
        [[0, 0, 0, 0, 0, 1]],
    ], dtype=np.uint8)
    scale = round(0.13040940463542938 * Q15_ONE)
    result = build_online_features_q15(
        evidence,
        np.array([Q15_ONE, Q15_ONE]),
        np.array([10, 20]),
        budget=20,
        evidence_scales_q15=np.array([scale, Q15_ONE]),
    )
    alpha = np.array([15, 0, 0, 0, 0, 39]) * scale / Q15_ONE + 1
    expected_base = 1 - alpha.max() / alpha.sum()
    assert abs(
        result['base_scores_q15'][0, 0] / Q15_ONE -
        expected_base
    ) < 2 / Q15_ONE


def test_q15_route_matches_integer_threshold_and_budget_semantics():
    scores = np.array([
        [Q15_ONE * 9 // 10, Q15_ONE * 9 // 10, Q15_ONE * 9 // 10],
        [Q15_ONE * 9 // 10, Q15_ONE * 8 // 10, Q15_ONE // 10],
        [0, 0, 0],
    ])
    predictions = np.array([
        [0, 1, 2],
        [1, 2, 3],
        [2, 3, 4],
    ])
    costs = np.array([10, 20, 30])

    route = simulate_route_q15(
        scores, predictions, costs, per_sample_budget=20,
        threshold=Q15_ONE // 2)
    np.testing.assert_array_equal(route['exits'], [1, 1, 1])
    np.testing.assert_array_equal(route['predictions'], [1, 2, 3])
    np.testing.assert_array_equal(route['backbone_macs'], [20, 20, 20])
    np.testing.assert_array_equal(route['score_calls'], [2, 2, 2])

    route = simulate_route_q15(
        scores, predictions, costs, per_sample_budget=30,
        threshold=Q15_ONE // 2)
    np.testing.assert_array_equal(route['exits'], [2, 2, 1])


def test_terminal_logit_uses_only_features_from_selected_exit():
    features = np.zeros((3, 2, 9), dtype=np.int64)
    features[0, 0, 0] = Q15_ONE
    features[1, 0, 0] = 2 * Q15_ONE
    features[2, 0, 0] = 3 * Q15_ONE
    features[0, 1, 1] = Q15_ONE
    weights = np.zeros(12, dtype=np.int64)
    weights[0] = Q15_ONE // 2
    weights[9 + 1] = Q15_ONE // 4

    scores = terminal_logits_q15(
        features, np.array([0, 1]), weights, bias=0)
    np.testing.assert_array_equal(
        scores,
        np.array([Q15_ONE // 2, Q15_ONE // 4]),
    )
