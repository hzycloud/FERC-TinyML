from ferc_tinyml.p13 import (
    acceptance_impact,
    classify_acceptance_mismatch,
    paired_cluster_bootstrap,
)


def test_acceptance_mismatch_categories_are_exclusive():
    assert classify_acceptance_mismatch(
        prediction_equal=False, exit_equal=False, acceptance_equal=False
    ) == 'prediction_and_exit_difference'
    assert classify_acceptance_mismatch(
        prediction_equal=False, exit_equal=True, acceptance_equal=False
    ) == 'prediction_difference'
    assert classify_acceptance_mismatch(
        prediction_equal=True, exit_equal=False, acceptance_equal=False
    ) == 'exit_difference'
    assert classify_acceptance_mismatch(
        prediction_equal=True, exit_equal=True, acceptance_equal=False
    ) == 'same_route_prediction_acceptance_boundary'
    assert classify_acceptance_mismatch(
        prediction_equal=True, exit_equal=True, acceptance_equal=True
    ) == 'none'


def test_acceptance_impact_distinguishes_error_and_correct_changes():
    assert acceptance_impact(
        q15_accepted=True, float_accepted=False, label_correct=False
    ) == 'new_error_acceptance'
    assert acceptance_impact(
        q15_accepted=True, float_accepted=False, label_correct=True
    ) == 'new_correct_acceptance'
    assert acceptance_impact(
        q15_accepted=False, float_accepted=True, label_correct=False
    ) == 'new_error_rejection'
    assert acceptance_impact(
        q15_accepted=False, float_accepted=True, label_correct=True
    ) == 'new_correct_rejection'
    assert acceptance_impact(
        q15_accepted=True, float_accepted=True, label_correct=False
    ) == 'none'


def test_paired_cluster_bootstrap_is_deterministic_and_cluster_sized():
    first = paired_cluster_bootstrap(
        [1, 1, 0, 0], [0, 1, 0, 0], ['a', 'a', 'b', 'b'],
        replications=200, seed=7,
    )
    second = paired_cluster_bootstrap(
        [1, 1, 0, 0], [0, 1, 0, 0], ['a', 'a', 'b', 'b'],
        replications=200, seed=7,
    )
    assert first == second
    assert first['clusters'] == 2
    assert paired_cluster_bootstrap(
        [1], [0], ['a'], replications=20
    )['scope'] == 'NOT_ESTIMABLE_LESS_THAN_TWO_CLUSTERS'
