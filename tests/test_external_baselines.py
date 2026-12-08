import numpy as np
import pytest
import torch


def test_normalized_entropy_ranges_from_certain_to_uniform():
    from ferc_tinyml.external_baselines import normalized_entropy

    probabilities = np.array([
        [1., 0., 0.],
        [1/3, 1/3, 1/3],
    ])
    np.testing.assert_allclose(normalized_entropy(probabilities), [0., 1.])
    with pytest.raises(ValueError, match='probabil'):
        normalized_entropy([[.5, .6]])


def test_branchynet_stops_at_first_entropy_crossing_without_future_outputs():
    from ferc_tinyml.external_baselines import branchynet_route

    probabilities = np.array([
        [[.9, .1], [.8, .2], [.7, .3]],
        [[.99, .01], [.1, .9], [.8, .2]],
        [[.95, .05], [.05, .95], [.5, .5]],
    ])
    changed_future = probabilities.copy()
    changed_future[1:] = 1 - changed_future[1:]
    costs = np.array([10, 20, 30])
    a = branchynet_route(
        probabilities, costs, thresholds=np.array([.6, .7, 1.]))
    b = branchynet_route(
        changed_future, costs, thresholds=np.array([.6, .7, 1.]))
    np.testing.assert_array_equal(a['exits'], [0, 1, 2])
    np.testing.assert_array_equal(a['predictions'], [0, 1, 0])
    np.testing.assert_array_equal(a['exits'], b['exits'])
    np.testing.assert_array_equal(a['backbone_macs'], [10, 20, 30])


def test_selective_style_fit_learns_correct_examples_on_router_fit_inputs():
    from ferc_tinyml.external_baselines import (
        fit_selectivenet_style, selective_scores)

    generator = torch.Generator().manual_seed(8)
    features = torch.randn(80, 8, generator=generator)
    labels = (features[:, 0] > 0).long()
    model, report = fit_selectivenet_style(
        features, labels, coverage=.8, epochs=120,
        learning_rate=.05, seed=4)
    scores = selective_scores(model, features)
    assert scores.shape == (80,)
    assert report['labeled_data_role'] == 'router_fit'
    assert report['coverage_target'] == .8
    assert report['online_label_access'] is False
    assert np.corrcoef(scores, labels.numpy())[0, 1] < -.8


def test_last_layer_laplace_is_finite_and_preserves_prediction_shape():
    from ferc_tinyml.external_baselines import (
        fit_last_layer_laplace, laplace_scores)

    generator = torch.Generator().manual_seed(12)
    features = torch.randn(180, 6, generator=generator)
    labels = features.argmax(dim=1)
    posterior, report = fit_last_layer_laplace(
        features, labels, epochs=100, prior_precision=.1, seed=7)
    prediction, uncertainty = laplace_scores(
        posterior, features[:13], samples=32)
    assert prediction.shape == (13,)
    assert uncertainty.shape == (13,)
    assert np.isfinite(uncertainty).all()
    assert np.all(uncertainty >= 0)
    assert report['posterior'] == 'diagonal_gaussian_last_layer'
    assert report['online_label_access'] is False


def test_laplace_can_preserve_a_frozen_pretrained_terminal_head():
    from ferc_tinyml.external_baselines import (
        fit_last_layer_laplace, laplace_scores)

    generator = torch.Generator().manual_seed(21)
    features = torch.randn(90, 6, generator=generator)
    weights = torch.eye(6)
    biases = torch.zeros(6)
    labels = (features @ weights.T + biases).argmax(dim=1)
    posterior, report = fit_last_layer_laplace(
        features, labels, base_weights=weights, base_biases=biases,
        prior_precision=100., seed=9)
    prediction, uncertainty = laplace_scores(posterior, features, samples=8)
    assert np.mean(prediction == labels.numpy()) == 1.
    assert report['base_fit'] == 'frozen_terminal_head'
    assert report['epochs'] == []


def test_sgr_returns_null_instead_of_weakening_risk_target():
    from ferc_tinyml.external_baselines import sgr_threshold

    assert sgr_threshold(
        confidences=np.array([.9, .8, .7]), correct=np.array([1, 1, 1]),
        risk=.1, delta=.05)['threshold'] is None
    result = sgr_threshold(
        confidences=np.ones(200), correct=np.ones(200),
        risk=.1, delta=.05)
    assert result['threshold'] == 0.
    assert result['null'] is False
