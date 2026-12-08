import json
import zipfile

import numpy as np
import pytest

from ferc_tinyml.calibration_experiment import calibrate_experiment, load_calibration_data
from ferc_tinyml.experiment import train_experiment
from ferc_tinyml.router_experiment import fit_router_experiment
from test_experiment import fixture_data


def test_loader_exposes_only_cic_calibration_samples(tmp_path):
    fixture_data(tmp_path, 100.)
    first = load_calibration_data(tmp_path)
    fixture_data(tmp_path, -999.)
    repeated = load_calibration_data(tmp_path)
    assert set(first) == {'x', 'y', 'subject', 'ids', 'manifest', 'normalizer'}
    assert first['x'].shape == (3, 9, 128)
    assert len(set(first['subject'].tolist())) == 1
    np.testing.assert_array_equal(first['ids'], repeated['ids'])
    np.testing.assert_array_equal(first['ids'], ['15', '16', '17'])
    np.testing.assert_array_equal(first['y'], repeated['y'])


def make_parents(tmp_path):
    prepared = tmp_path / 'data'
    fixture_data(prepared)
    base = dict(
        prepared=str(prepared), results=str(tmp_path), channels=[8, 16, 24],
        classes=6, window=128, float_epochs=1, qat_epochs=1, batch_size=4,
        learning_rate=.003, qat_learning_rate=.0005, threads=1,
        backend='onednn', confidence_threshold=.8, mass_threshold=.4,
        budget_exit=1,
    )
    train_experiment(base, 42, 'base')
    router_config = dict(
        results=str(tmp_path), top_k=3, hidden=8, epochs=2, learning_rate=.01,
        thresholds=[.1, .9], budget_exit=2, mean_cost_exit=2,
        accept_mass=.4, threads=1,
    )
    fit_router_experiment(router_config, 'base', 42, 'router')


def test_calibration_is_sealed_deterministic_and_uses_frozen_route(tmp_path):
    make_parents(tmp_path)
    parent = tmp_path / 'router'
    before = (parent / 'manifest.json').read_bytes()
    config = dict(results=str(tmp_path), thresholds=[.05, .2, .4, .8, 1.],
                  threads=1)
    first = calibrate_experiment(config, 'router', 'cp', .10, .05, 'cal-a')
    second = calibrate_experiment(config, 'router', 'cp', .10, .05, 'cal-b')
    assert first['result'] == second['result']
    assert first['final_test_evaluated'] is False
    assert first['test_data_used'] is False
    assert first['calibration_set_descriptive']['sample_count'] == 3
    assert first['frozen_route']['method'] == 'eefp'
    assert first['candidate_thresholds_fixed_independently'] is True
    assert first['result']['candidate_thresholds'] == [.05, .2, .4, .8, 1.]
    assert (parent / 'manifest.json').read_bytes() == before
    with np.load(tmp_path / 'cal-a' / 'calibration_pairs.npz') as pairs:
        assert pairs['uncertainty'].shape == (3,)
        assert pairs['error'].shape == (3,)
        assert not np.any(pairs['is_test'])
    with zipfile.ZipFile(tmp_path / 'cal-a' / 'source_snapshot.zip') as source:
        assert 'src/ferc_tinyml/cic.py' in source.namelist()
    with pytest.raises(FileExistsError):
        calibrate_experiment(config, 'router', 'cp', .10, .05, 'cal-a')


def test_corrupt_parent_artifact_is_rejected(tmp_path):
    make_parents(tmp_path)
    config = dict(results=str(tmp_path), thresholds=[.2], threads=1)
    with (tmp_path / 'router' / 'router.pt').open('ab') as output:
        output.write(b'changed')
    with pytest.raises(ValueError, match='SHA256'):
        calibrate_experiment(config, 'router', 'cp', .10, .05, 'cal-bad')


@pytest.mark.parametrize(
    'method,risk,delta',
    [('bad', .1, .05), ('cp', 0, .05), ('cp', .1, 1), ('hoeffding', -.1, .05)],
)
def test_invalid_calibration_settings_fail(tmp_path, method, risk, delta):
    with pytest.raises(ValueError):
        calibrate_experiment(dict(results=str(tmp_path), thresholds=[.2], threads=1),
                             'missing-parent', method, risk, delta, 'cal')
