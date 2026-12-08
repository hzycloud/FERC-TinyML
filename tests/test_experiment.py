import hashlib
import json
import zipfile

import numpy as np
import pytest

from ferc_tinyml.experiment import load_development, train_experiment


def fixture_data(path, held_value=100.):
    path.mkdir(exist_ok=True)
    rng = np.random.default_rng(3)
    x = rng.normal(size=(20, 9, 128)).astype('float32')
    x[12:] = held_value
    roles = np.array(['train']*8 + ['model_select']*4 + ['router_fit']*3 + ['cic_cal']*3 + ['test']*2)
    subjects = np.array([1]*8 + [2]*4 + [3]*3 + [4]*3 + [5]*2)
    np.savez_compressed(path / 'windows.npz', x=x, y=np.arange(20) % 6,
                        subject=subjects, role=roles, ids=np.arange(20).astype(str),
                        mean=np.zeros((1, 9, 1)), scale=np.ones((1, 9, 1)))
    manifest = dict(artifact_sha256=hashlib.sha256((path/'windows.npz').read_bytes()).hexdigest(),
                    dataset='fixture', subject_split=dict(train=[1], model_select=[2], router_fit=[3],
                                                        cic_cal=[4], test=[5]))
    (path / 'manifest.json').write_text(json.dumps(manifest))


def test_development_loader_excludes_router_cal_test(tmp_path):
    fixture_data(tmp_path, 100.)
    a = load_development(tmp_path)
    fixture_data(tmp_path, -999.)
    b = load_development(tmp_path)
    for role in ('train', 'model_select'):
        np.testing.assert_array_equal(a[role][0], b[role][0])
        assert a[role][0].shape[0] == (8 if role == 'train' else 4)
    assert set(a) == {'train', 'model_select', 'manifest', 'normalizer'}


def test_development_loader_accepts_seven_role_final_schema(tmp_path):
    roles = np.array([
        'train', 'train', 'router_fit', 'pilot', 'model_select',
        'model_select', 'cp_cal', 'cic_cal', 'test',
    ])
    subjects = np.array([1, 1, 2, 3, 4, 4, 5, 6, 7])
    x = np.arange(9 * 9 * 128, dtype=np.float32).reshape(9, 9, 128)
    np.savez_compressed(
        tmp_path / 'windows.npz',
        x=x,
        y=np.arange(9) % 6,
        subject=subjects,
        role=roles,
        ids=np.arange(9).astype(str),
        mean=np.zeros((1, 9, 1)),
        scale=np.ones((1, 9, 1)),
    )
    split = {
        role: sorted(set(subjects[roles == role].tolist()))
        for role in set(roles)
    }
    manifest = {
        'artifact_sha256': hashlib.sha256(
            (tmp_path / 'windows.npz').read_bytes()).hexdigest(),
        'dataset': 'seven_role_fixture',
        'subject_split': split,
    }
    (tmp_path / 'manifest.json').write_text(json.dumps(manifest))
    loaded = load_development(tmp_path)
    assert loaded['train'][0].shape[0] == 2
    assert loaded['model_select'][0].shape[0] == 2
    assert set(loaded) == {'train', 'model_select', 'manifest', 'normalizer'}


def test_training_run_and_repeated_seed(tmp_path):
    fixture_data(tmp_path/'data')
    config = dict(prepared=str(tmp_path/'data'), results=str(tmp_path), channels=[8,16,24],
                  classes=6, window=128, float_epochs=1, qat_epochs=1, batch_size=4,
                  learning_rate=.003, qat_learning_rate=.0005, threads=1, backend='onednn',
                  confidence_threshold=.8, mass_threshold=.4, budget_exit=1)
    a = train_experiment(config, seed=42, run_id='a')
    b = train_experiment(config, seed=42, run_id='b')
    assert a['per_exit'] == b['per_exit']
    assert a['qat_int8_parity'] == b['qat_int8_parity']
    assert a['export_parity']['exact'] is True
    assert a['final_test_evaluated'] is False
    assert (tmp_path/'a'/'manifest.json').exists()
    assert (tmp_path/'a'/'export'/'golden.npz').exists()
    meta = json.loads((tmp_path/'a'/'export'/'quantization.json').read_text())
    assert meta['input_domain'] == 'train-normalized float window'
    assert meta['normalization']['fit_split'] == 'train'
    assert len(meta['normalization']['mean']) == 9
    with zipfile.ZipFile(tmp_path/'a'/'source_snapshot.zip') as source:
        assert 'src/ferc_tinyml/models.py' in source.namelist()
    manifest = json.loads((tmp_path/'a'/'manifest.json').read_text())
    assert manifest['source_snapshot_sha256'] == manifest['artifacts']['source_snapshot.zip']
    with pytest.raises(FileExistsError):
        train_experiment(config, seed=42, run_id='a')
    with pytest.raises(ValueError):
        train_experiment(config, seed=42, run_id='../escape')


def test_corrupt_input_rejected(tmp_path):
    fixture_data(tmp_path)
    (tmp_path/'windows.npz').write_bytes(b'changed')
    with pytest.raises(ValueError, match='SHA256'):
        load_development(tmp_path)
