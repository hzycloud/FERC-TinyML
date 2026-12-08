import json
from pathlib import Path

import numpy as np


def synthetic_run(root, seed, *, p_null=False):
    run = Path(root) / f'm2-{seed}'
    run.mkdir()
    labels = np.array([0, 0, 1, 1])
    subjects = np.array([10, 10, 11, 11])
    base_predictions = np.array([0, 1, 0, 1])
    corrected_predictions = np.array([0, 0, 1, 1])
    base_scores = np.array([.1, .8, .2, .9])
    corrected_scores = np.array([.1, .2, .1, .9])
    b2_accepted = base_scores <= .3
    p_accepted = np.zeros(4, dtype=bool) if p_null else corrected_scores <= .3
    np.savez_compressed(
        run / 'test_routes.npz',
        labels=labels,
        subject=subjects,
        base_predictions=base_predictions,
        corrected_predictions=corrected_predictions,
        base_scores=base_scores,
        corrected_scores=corrected_scores,
        base_exits=np.zeros(4, dtype=np.int64),
        corrected_exits=np.zeros(4, dtype=np.int64),
        base_macs=np.array([100, 200, 100, 200]),
        corrected_macs=np.array([80, 180, 80, 180]),
        B0_accepted=np.ones(4, dtype=bool),
        B1_accepted=np.ones(4, dtype=bool),
        B2_accepted=b2_accepted,
        P_accepted=p_accepted,
    )
    metrics = {
        'test': {
            'seed': seed,
            'subject_count': 2,
            'window_count': 4,
            'metrics': {
                variant: {
                    'cic_null': (
                        p_null if variant == 'P' else False)
                    if variant in ('B2', 'P') else None,
                }
                for variant in ('B0', 'B1', 'B2', 'P')
            },
        },
    }
    (run / 'metrics.json').write_text(json.dumps(metrics))
    (run / 'manifest.json').write_text(json.dumps({
        'status': 'COMPLETED',
        'commit': 'abc',
        'working_tree_dirty': False,
        'freeze_sha256': f'freeze-{seed}',
    }))
    return run


def test_m3_aggregation_uses_subject_cluster_bootstrap():
    import tempfile

    from ferc_tinyml.m3_experiment import aggregate_m3_runs

    config = {
        'bootstrap_replications': 100,
        'bootstrap_seed': 7,
        'min_positive_seed_fraction': .8,
        'max_accuracy_drop': .01,
    }
    with tempfile.TemporaryDirectory() as temporary:
        seeds = [42, 43, 44, 45, 46]
        runs = [synthetic_run(temporary, seed) for seed in seeds]
        summary, subjects, effects = aggregate_m3_runs(
            runs, seeds, config, verify=False)
    assert summary['status'] == 'PASS_M3_UCI_STABILITY'
    assert summary['subject_cluster_bootstrap']['acceptance_rate']['clusters'] == 2
    assert summary['subject_cluster_bootstrap']['mean_total_macs']['mean'] < 0
    assert len(subjects) == 40
    assert len(effects) == 10


def test_m3_null_seed_is_not_dropped():
    import tempfile

    from ferc_tinyml.m3_experiment import aggregate_m3_runs

    config = {
        'bootstrap_replications': 50,
        'bootstrap_seed': 7,
        'min_positive_seed_fraction': 1.,
        'max_accuracy_drop': .01,
    }
    with tempfile.TemporaryDirectory() as temporary:
        seeds = [42, 43, 44, 45, 46]
        runs = [
            synthetic_run(temporary, seed, p_null=seed == 46)
            for seed in seeds
        ]
        summary, _, _ = aggregate_m3_runs(runs, seeds, config, verify=False)
    assert summary['status'] == 'FAIL_M3_UCI_STABILITY'
    assert summary['success_protocol']['criteria']['B2 and P CIC non-NULL'] == 4
    assert next(row for row in summary['seed_metrics'] if row['seed'] == 46)[
        'P_selective_risk'] is None
