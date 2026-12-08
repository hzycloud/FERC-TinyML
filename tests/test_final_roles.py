import numpy as np
import pytest


def roles():
    return {
        'train': [1, 2],
        'router_fit': [3],
        'pilot': [4],
        'model_select': [5],
        'cp_cal': [6],
        'cic_cal': [7],
        'test': [8],
    }


def test_final_roles_require_disjoint_complete_subject_map():
    from ferc_tinyml.final_roles import validate_subject_roles

    normalized = validate_subject_roles(roles(), np.arange(1, 9), expected_train=[1, 2])
    assert normalized['pilot'] == [4]
    bad = roles()
    bad['pilot'] = [4, 5]
    with pytest.raises(ValueError, match='overlap'):
        validate_subject_roles(bad, np.arange(1, 9))
    missing = roles()
    missing.pop('test')
    with pytest.raises(ValueError, match='exactly seven'):
        validate_subject_roles(missing, np.arange(1, 9))


def test_role_rows_cannot_cross_subjects():
    from ferc_tinyml.final_roles import validate_no_subject_overlap_in_rows

    validate_no_subject_overlap_in_rows(
        np.array([1, 1, 2]), np.array(['train', 'train', 'pilot']))
    with pytest.raises(ValueError, match='crosses roles'):
        validate_no_subject_overlap_in_rows(
            np.array([1, 1]), np.array(['train', 'pilot']))


def test_pilot_thresholds_are_frozen_increasing_and_label_free():
    from ferc_tinyml.final_roles import pilot_candidate_thresholds

    scores = np.array([.05, .1, .1, .2, .4, .8, .9])
    expected = pilot_candidate_thresholds(scores, [.1, .25, .5, .75, .9])
    actual = pilot_candidate_thresholds(scores[::-1], [.1, .25, .5, .75, .9])
    np.testing.assert_allclose(actual, expected)
    assert np.all(np.diff(actual) > 0)
    assert actual[0] > 0 and actual[-1] < 1


def test_null_selective_outcome_rejects_all_and_does_not_impute_risk():
    from ferc_tinyml.final_roles import selective_outcome

    result = selective_outcome(
        np.array([.1, .2]), np.array([0, 1]), np.array([0, 0]), None)
    assert result['acceptance_rate'] == 0
    assert result['accepted_samples'] == 0
    assert result['selective_risk'] is None
