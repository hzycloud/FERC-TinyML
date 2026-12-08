import numpy as np
import pytest


def one_hot_distribution(labels, correct_probability):
    labels = np.asarray(labels, dtype=np.int64)
    correct = np.asarray(correct_probability, dtype=np.float64)
    classes = int(labels.max()) + 1
    wrong = (1.0 - correct) / (classes - 1)
    probabilities = np.full((len(labels), classes), wrong[:, None])
    probabilities[np.arange(len(labels)), labels] = correct
    return probabilities


def test_dirichlet_probabilities_are_normalized_and_finite():
    from ferc_tinyml.conformal import dirichlet_probabilities

    evidence = np.array([[0.0, 1.0, 3.0], [2.0, 2.0, 2.0]])
    probabilities = dirichlet_probabilities(evidence)
    assert probabilities.shape == evidence.shape
    assert np.isfinite(probabilities).all()
    assert (probabilities > 0).all()
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
    np.testing.assert_allclose(probabilities[0], np.array([1, 2, 4]) / 7)


def test_split_conformal_quantile_handles_small_n_and_ties():
    from ferc_tinyml.conformal import split_conformal_quantile

    scores = np.arange(1, 10, dtype=np.float64) / 10
    assert split_conformal_quantile(scores, .10) == pytest.approx(.90)
    assert split_conformal_quantile(scores, .50) == pytest.approx(.50)
    assert split_conformal_quantile(np.array([.2, .2, .2]), .10) == 1.0
    with pytest.raises(ValueError):
        split_conformal_quantile(np.array([]), .10)
    with pytest.raises(ValueError):
        split_conformal_quantile(np.array([np.nan]), .10)


def test_prediction_sets_include_threshold_ties():
    from ferc_tinyml.conformal import prediction_sets, summarize_prediction_sets

    probabilities = np.array([
        [.80, .15, .05],
        [.20, .70, .10],
        [.34, .33, .33],
    ])
    sets = prediction_sets(probabilities, .80)
    np.testing.assert_array_equal(
        sets,
        np.array([
            [True, False, False],
            [True, True, False],
            [True, True, True],
        ]),
    )
    metrics = summarize_prediction_sets(sets, np.array([0, 1, 2]))
    assert metrics['coverage'] == 1.0
    assert metrics['mean_size'] == pytest.approx(2.0)
    assert metrics['singleton_rate'] == pytest.approx(1 / 3)
    assert metrics['empty_rate'] == 0.0
    assert metrics['all_class_rate'] == pytest.approx(1 / 3)


def test_multiexit_fit_enforces_cp_role_and_marks_development_smoke():
    from ferc_tinyml.conformal import fit_multiexit_conformal

    labels = np.array([0, 1, 2, 0])
    exits = [one_hot_distribution(labels, np.full(4, .8)) for _ in range(3)]
    with pytest.raises(ValueError, match='cp_cal'):
        fit_multiexit_conformal(exits, labels, .10, calibration_role='cic_cal')

    smoke = fit_multiexit_conformal(
        exits, labels, .10, calibration_role='cic_cal', development_only=True)
    assert smoke['protocol_eligible'] is False
    assert smoke['development_only'] is True
    assert smoke['calibration_role'] == 'cic_cal'
    assert len(smoke['exits']) == 3
    assert smoke['coverage_metric'] == 'prediction_set_coverage'
    assert smoke['risk_certificate'] is False

    final = fit_multiexit_conformal(
        exits, labels, .10, calibration_role='cp_cal')
    assert final['protocol_eligible'] is True
    assert final['development_only'] is False


def test_synthetic_split_conformal_coverage_is_near_target():
    from ferc_tinyml.conformal import (
        evaluate_multiexit_sets,
        fit_multiexit_conformal,
    )

    rng = np.random.default_rng(7)
    calibration_labels = rng.integers(0, 5, size=3000)
    evaluation_labels = rng.integers(0, 5, size=5000)
    calibration_probabilities = one_hot_distribution(
        calibration_labels, rng.uniform(.40, .95, size=len(calibration_labels)))
    evaluation_probabilities = one_hot_distribution(
        evaluation_labels, rng.uniform(.40, .95, size=len(evaluation_labels)))

    fitted = fit_multiexit_conformal(
        [calibration_probabilities], calibration_labels, .10,
        calibration_role='cp_cal')
    metrics = evaluate_multiexit_sets(
        [evaluation_probabilities], evaluation_labels,
        [fitted['exits'][0]['qhat']])
    assert .88 <= metrics['exits'][0]['coverage'] <= .92
    assert 0 < metrics['exits'][0]['mean_size'] < 5


def test_invalid_probabilities_and_labels_are_rejected():
    from ferc_tinyml.conformal import fit_multiexit_conformal

    labels = np.array([0, 1])
    with pytest.raises(ValueError, match='sum to one'):
        fit_multiexit_conformal(
            [np.array([[.8, .3], [.2, .8]])], labels, .1,
            calibration_role='cp_cal')
    with pytest.raises(ValueError, match='labels'):
        fit_multiexit_conformal(
            [np.array([[.8, .2], [.2, .8]])], np.array([0, 4]), .1,
            calibration_role='cp_cal')
