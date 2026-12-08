import numpy as np
import pytest
import torch


def probability_stumps(predictions, confidence=.95):
    predictions = np.asarray(predictions, dtype=np.int64)
    confidence = np.broadcast_to(
        np.asarray(confidence, dtype=np.float64), (len(predictions),))
    probabilities = np.repeat(
        ((1 - confidence) / 5)[:, None], 6, axis=1)
    probabilities[np.arange(len(predictions)), predictions] = confidence
    return probabilities


def test_future_gain_targets_use_future_only_for_offline_labels():
    from ferc_tinyml.eefp_cp import future_gain_targets

    predictions = np.array([
        [0, 1, 0],
        [0, 1, 2],
        [1, 2, 0],
        [3, 3, 3],
    ]).T
    labels = np.array([0, 0, 0, 3])
    targets = future_gain_targets(predictions, labels)
    np.testing.assert_array_equal(
        targets,
        np.array([
            [False, True, False],
            [False, False, False],
            [True, True, False],
            [False, False, False],
        ]).T,
    )


def test_cost_adjusted_targets_require_repair_value_to_exceed_cost():
    from ferc_tinyml.eefp_cp import cost_adjusted_gain_targets

    predictions = np.array([
        [0, 1, 0],
        [0, 0, 1],
        [0, 0, 0],
    ])
    labels = np.array([0, 0, 0])
    costs = np.array([10., 20., 30.])

    cheap = cost_adjusted_gain_targets(
        predictions, labels, costs, cost_weight=.1)
    expensive = cost_adjusted_gain_targets(
        predictions, labels, costs, cost_weight=3.)
    np.testing.assert_array_equal(
        cheap,
        np.array([
            [False, True, False],
            [False, False, True],
            [False, False, False],
        ]),
    )
    assert not expensive[:-1].any()


def test_online_features_never_change_after_current_exit():
    from ferc_tinyml.eefp_cp import build_online_features

    first_probabilities = probability_stumps([2, 4, 3], [.8, .95, .6])
    changed_future = probability_stumps([2, 0, 5], [.8, .3, .6])
    evidence_a = first_probabilities * 100 - 1
    evidence_b = evidence_a.copy()
    evidence_b[1:] = changed_future[1:] * 100 - 1
    qhats = np.array([.70, .60, .50])
    costs = np.array([100, 200, 300], dtype=np.int64)

    a = build_online_features(
        [row[None, :] for row in evidence_a], qhats, costs, budget=300)
    b = build_online_features(
        [row[None, :] for row in evidence_b], qhats, costs, budget=300)

    np.testing.assert_allclose(a['features'][0], b['features'][0])
    assert not np.allclose(a['features'][1], b['features'][1])
    using_current_prefix = build_online_features(
        [row[None, :] for row in evidence_a[:2]],
        qhats[:2], costs[:2], budget=200)
    np.testing.assert_allclose(
        a['features'][1][:, :7],
        using_current_prefix['features'][1][:, :7],
    )


def test_online_feature_schema_records_cost_and_cp_set_state():
    from ferc_tinyml.eefp_cp import FEATURE_NAMES, build_online_features

    evidence = np.zeros((3, 1, 6))
    evidence[0, 0] = np.array([69, 5, 5, 5, 5, 5])
    record = build_online_features(
        evidence, qhats=np.array([.5, .5, .5]),
        costs=np.array([10, 30, 70]), budget=70)

    assert record['features'].shape == (3, 1, len(FEATURE_NAMES))
    row = dict(zip(FEATURE_NAMES, record['features'][0, 0].tolist()))
    assert row['base_nonconformity'] == pytest.approx(.30)
    assert row['relative_continuation_cost'] == pytest.approx(20 / 60)
    assert row['relative_remaining_budget'] == pytest.approx(1.0)
    assert record['prediction_sets'].shape == (3, 1, 6)
    assert record['predictions'][0, 0] == 0


def test_correction_is_bounded_and_equal_base_at_final_exit():
    from ferc_tinyml.eefp_cp import (
        CorrectedScoreModel,
        apply_corrected_scores,
    )

    torch.manual_seed(5)
    features = torch.randn(3, 4, 9)
    base = torch.full((3, 4), .4)
    model = CorrectedScoreModel(exit_count=3, feature_count=9, scale=.25)
    result = apply_corrected_scores(model, features, base)

    assert result['gain_probability'].shape == (3, 4)
    assert torch.isnan(result['gain_probability'][-1]).all()
    assert torch.equal(result['delta'][-1], torch.zeros(4))
    assert torch.equal(result['corrected_score'][-1], base[-1])
    assert torch.all(result['delta'][:-1].abs() <= .25)
    assert torch.all((result['corrected_score'] >= 0) &
                     (result['corrected_score'] <= 1))


def test_route_stops_on_cost_or_threshold_before_terminal_exit():
    from ferc_tinyml.eefp_cp import simulate_route

    scores = np.array([
        [.9, .9, .9],
        [.9, .8, .1],
        [0., 0., 0.],
    ])
    predictions = np.array([
        [0, 1, 2],
        [1, 2, 3],
        [2, 3, 4],
    ])
    costs = np.array([10, 20, 30])
    result = simulate_route(
        scores, predictions, costs, per_sample_budget=20, threshold=.5)
    np.testing.assert_array_equal(result['exits'], np.array([1, 1, 1]))
    np.testing.assert_array_equal(
        result['route_predictions'], np.array([1, 2, 3]))
    np.testing.assert_array_equal(
        result['backbone_macs'], np.array([20, 20, 20]))

    result = simulate_route(
        scores, predictions, costs, per_sample_budget=30, threshold=.5)
    np.testing.assert_array_equal(result['exits'], np.array([2, 2, 1]))


def test_threshold_selection_never_relaxes_mean_cost_limit():
    from ferc_tinyml.eefp_cp import select_route_threshold

    rows = [
        dict(threshold=.9, overall_accuracy=.95, mean_total_macs=101),
        dict(threshold=.3, overall_accuracy=.80, mean_total_macs=80),
        dict(threshold=.5, overall_accuracy=.80, mean_total_macs=90),
    ]
    assert select_route_threshold(rows, 100)['threshold'] == .3
    assert select_route_threshold(rows, 50) is None


def test_corrector_learns_a_synthetic_future_gain_boundary():
    from ferc_tinyml.eefp_cp import (
        CorrectedScoreModel,
        fit_corrected_score_model,
    )

    generator = torch.Generator().manual_seed(7)
    features = torch.randn(3, 240, 9, generator=generator)
    targets = torch.zeros(3, 240)
    targets[0] = features[0, :, 0] > 0
    targets[1] = features[1, :, 1] > 0
    model, report = fit_corrected_score_model(
        features, targets, epochs=100, learning_rate=.05, seed=9, scale=.25)
    assert isinstance(model, CorrectedScoreModel)
    assert report['status'] == 'COMPLETED'
    assert report['parameter_count'] == (
        (len(features[0, 0]) + 1) * (len(features) - 1))

    with torch.inference_mode():
        scores = torch.sigmoid(model(0, features[0]))
    accuracy = ((scores >= .5) == targets[0]).float().mean()
    assert accuracy > .85
