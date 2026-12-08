import numpy as np
import pytest

from ferc_tinyml.cic import calibrate_cic, monte_carlo_cic, upper_bound


def test_upper_bounds_match_publisher_formulas():
    assert upper_bound(0, 0, .05, 'cp') == 1.
    assert upper_bound(0, 10, .05, 'cp') == pytest.approx(0.2588655508930522)
    assert upper_bound(1, 10, .05, 'cp') == pytest.approx(0.39416330243650466)
    assert upper_bound(10, 10, .05, 'cp') == 1.
    assert upper_bound(0, 0, .05, 'hoeffding') == 1.
    assert upper_bound(3, 10, .05, 'hoeffding') == pytest.approx(0.6870227560204949)
    assert upper_bound(10, 10, .05, 'hoeffding') == 1.


@pytest.mark.parametrize(
    'm,n,delta,method',
    [(-1, 2, .05, 'cp'), (3, 2, .05, 'cp'), (0, 2, 0, 'cp'),
     (0, 2, .05, 'unknown'), (0.5, 2, .05, 'cp')],
)
def test_upper_bound_rejects_invalid_inputs(m,n,delta,method):
    with pytest.raises(ValueError):
        upper_bound(m, n, delta, method)


def test_all_correct_certifies_wide_threshold():
    scores = np.arange(100) / 100
    errors = np.zeros(100, dtype=int)
    result = calibrate_cic(scores, errors, [.5, .8], .10, .05, 'cp')
    assert result['null'] is False
    assert result['threshold'] == .8
    assert [row['certified'] for row in result['steps']] == [True, True]


def test_all_wrong_and_empty_selection_fail_with_null():
    all_wrong = calibrate_cic([.1, .2, .3], [1, 1, 1], [.1], .1, .05, 'cp')
    assert all_wrong['null'] is True and all_wrong['threshold'] is None
    assert all_wrong['steps'][0]['upper_bound'] == 1.
    assert all_wrong['acceptance_count'] == 0
    empty = calibrate_cic([.5, .6], [0, 1], [.1, .2], .1, .05, 'hoeffding')
    assert empty['null'] is True
    assert [row['n'] for row in empty['steps']] == [0]
    assert empty['acceptance_count'] == 0


def test_ties_use_less_than_or_equal():
    result = calibrate_cic([0, 1, 1], [0, 1, 1], [1], .5, .05, 'cp')
    assert result['steps'][0]['n'] == 3
    assert result['steps'][0]['m'] == 2


def test_fixed_sequence_stops_before_later_safe_threshold():
    scores = np.arange(8)
    errors = [0, 0, 1, 1, 1, 0, 0, 0]
    result = calibrate_cic(scores, errors, [1, 2, 3, 4, 7], .9, .05, 'cp')
    assert result['threshold'] == 2
    assert [row['certified'] for row in result['steps']] == [True, True, False]
    assert result['steps'][-1]['threshold'] == 3
    assert result['calibrated_index'] == 1


def test_calibrator_rejects_bad_data_and_nonfixed_grid():
    with pytest.raises(ValueError, match='threshold'):
        calibrate_cic([.1, .2], [0, 1], [.2, .1], .1, .05, 'cp')
    with pytest.raises(ValueError, match='threshold'):
        calibrate_cic([.1, .2], [0, 1], [.1, .1], .1, .05, 'cp')
    with pytest.raises(ValueError, match='error'):
        calibrate_cic([.1, .2], [0, 2], [.1], .1, .05, 'cp')
    with pytest.raises(ValueError, match='score'):
        calibrate_cic([.1, np.nan], [0, 1], [.1], .1, .05, 'cp')
    with pytest.raises(ValueError, match='length'):
        calibrate_cic([.1, .2], [0], [.1], .1, .05, 'cp')
    with pytest.raises(ValueError, match='risk'):
        calibrate_cic([.1], [0], [.1], 1., .05, 'cp')


def test_known_truth_iid_simulation_safe_and_risky_regimes():
    kwargs = dict(n=1000, replications=40, thresholds=np.arange(.1, 1.01, .1),
                  risk=.10, delta=.05, method='cp', seed=123)
    safe = monte_carlo_cic(error_scale=.08, **kwargs)
    risky = monte_carlo_cic(error_scale=.40, **kwargs)
    assert safe['null_count'] < safe['replications']
    assert safe['violation_count'] == 0
    assert risky['null_count'] >= 39
    assert risky['violation_frequency_all'] <= .05
    assert risky == monte_carlo_cic(error_scale=.40, **kwargs)
