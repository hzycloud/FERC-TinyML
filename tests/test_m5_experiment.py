import hashlib
import json
from pathlib import Path

import pytest

from ferc_tinyml.m5_motionsense_experiment import (
    _m5_status,
    run_m5_motionsense_study,
)
from ferc_tinyml.m5_motionsense_verification import verify_m5_motionsense


MOTIONSENSE_TEST_SUBJECTS = [10, 16, 17, 19, 20]


def _write_json(path, value):
    Path(path).write_text(json.dumps(value), encoding='utf-8')


def _study_fixture(tmp_path, *, seeds=None, run_seeds=None, subjects=None):
    seeds = seeds or [42, 43, 44, 45, 46]
    run_seeds = run_seeds or seeds
    subjects = subjects or {
        seed: MOTIONSENSE_TEST_SUBJECTS for seed in run_seeds
    }
    study = tmp_path / 'study'
    study.mkdir()
    runs = []
    for seed in run_seeds:
        protocol_run = f'child-{seed}'
        (tmp_path / protocol_run).mkdir()
        runs.append({
            'seed': seed,
            'protocol_run': protocol_run,
            'backbone_run': f'backbone-{seed}',
            'eefp_active': True,
        })
    _write_json(study / 'summary.json', {
        'status': 'PASS_M5_MOTIONSENSE_STABILITY',
        'dataset': 'motionsense',
        'confirmatory_dataset': True,
        'seed_count': 5,
        'seeds': seeds,
        'success_protocol': {
            'required_positive_seeds': 4,
            'criteria': {'predeclared criterion': 4},
        },
        'seed_metrics': [
            {
                'seed': seed,
                'P-B2_acceptance_rate': .01,
                'P-B2_selective_risk': .02,
                'P-B2_mean_total_macs': -100.,
            }
            for seed in seeds
        ],
        'variant_summary': {},
        'subject_cluster_bootstrap': {},
    })
    (study / 'summary.md').write_text('# M5\n', encoding='utf-8')
    for name in (
        'seed_metrics.csv',
        'subject_metrics.csv',
        'subject_cluster_effects.csv',
    ):
        (study / name).write_text('value\n1\n', encoding='utf-8')
    artifact_names = (
        'summary.json',
        'summary.md',
        'seed_metrics.csv',
        'subject_metrics.csv',
        'subject_cluster_effects.csv',
    )
    _write_json(study / 'manifest.json', {
        'status': 'COMPLETED',
        'stage': 'M5_MOTIONSENSE_FIVE_SEED_CONFIRMATION',
        'source_commit': 'abc123',
        'working_tree_dirty': False,
        'artifacts': {
            name: hashlib.sha256((study / name).read_bytes()).hexdigest()
            for name in artifact_names
        },
        'runs': runs,
    })
    return study, subjects


@pytest.mark.parametrize(
    ('source', 'expected'),
    [
        ('PASS_M3_UCI_STABILITY', 'PASS_M5_MOTIONSENSE_STABILITY'),
        ('FAIL_M3_UCI_STABILITY', 'FAIL_M5_MOTIONSENSE_STABILITY'),
    ],
)
def test_m5_reuses_the_predeclared_stability_outcome(source, expected):
    assert _m5_status(source) == expected


@pytest.mark.parametrize(
    'seeds',
    [
        [42],
        [42, 42, 43, 44, 45],
    ],
)
def test_m5_runner_requires_five_unique_seeds(tmp_path, seeds):
    with pytest.raises(ValueError, match='five unique seeds'):
        run_m5_motionsense_study(
            {'seeds': seeds},
            tmp_path / 'prepared',
            tmp_path / 'results',
            'study',
            {},
            {},
        )


def test_m5_verifier_rejects_fewer_than_five_child_runs(tmp_path):
    study, _ = _study_fixture(
        tmp_path,
        seeds=[42, 43, 44, 45, 46],
        run_seeds=[42, 43, 44, 45],
    )

    with pytest.raises(ValueError, match='five runs'):
        verify_m5_motionsense(study)


def test_m5_verifier_rejects_wrong_motionsense_test_subjects(
        tmp_path, monkeypatch):
    study, _ = _study_fixture(tmp_path)

    def verify_child(run_dir):
        seed = int(run_dir.name.rsplit('-', 1)[1])
        test_subjects = list(MOTIONSENSE_TEST_SUBJECTS)
        if seed == 46:
            test_subjects[-1] = 99
        return {
            'working_tree_dirty': False,
            'test_subjects': len(test_subjects),
            'test_windows': 10,
            'source_commit': 'abc123',
            'roles': {'test': test_subjects},
        }

    monkeypatch.setattr(
        'ferc_tinyml.m5_motionsense_verification.verify_m2_run',
        verify_child,
    )

    with pytest.raises(ValueError, match='test subjects'):
        verify_m5_motionsense(study)


def test_m5_verifier_rejects_raw_data_or_model_artifacts(tmp_path):
    study, _ = _study_fixture(tmp_path)
    manifest = json.loads((study / 'manifest.json').read_text())
    payload = b'not a committed dataset'
    (study / 'windows.npz').write_bytes(payload)
    manifest['artifacts'] = {
        'windows.npz': hashlib.sha256(payload).hexdigest(),
    }
    _write_json(study / 'manifest.json', manifest)

    with pytest.raises(ValueError, match='artifact'):
        verify_m5_motionsense(study)


def test_m5_verifier_exposes_seed_rows_for_paper_tables(
        tmp_path, monkeypatch):
    study, _ = _study_fixture(tmp_path)

    def verify_child(_run_dir):
        return {
            'working_tree_dirty': False,
            'test_subjects': 5,
            'test_windows': 10,
            'source_commit': 'abc123',
            'roles': {'test': list(MOTIONSENSE_TEST_SUBJECTS)},
        }

    monkeypatch.setattr(
        'ferc_tinyml.m5_motionsense_verification.verify_m2_run',
        verify_child,
    )
    result = verify_m5_motionsense(study)

    assert [row['seed'] for row in result['seed_metrics']] == [
        42, 43, 44, 45, 46,
    ]
