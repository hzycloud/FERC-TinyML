import numpy as np
import pytest


def test_development_split_holds_out_complete_subjects():
    from ferc_tinyml.conformal_experiment import split_development_subjects

    subjects = np.array([10, 10, 11, 11, 12, 12])
    fit, evaluation = split_development_subjects(subjects)
    assert set(subjects[fit].tolist()) == {10, 11}
    assert set(subjects[evaluation].tolist()) == {12}
    assert not np.any(fit & evaluation)
    assert fit.sum() + evaluation.sum() == len(subjects)


def test_development_split_rejects_single_subject():
    from ferc_tinyml.conformal_experiment import split_development_subjects

    with pytest.raises(ValueError, match='at least two subjects'):
        split_development_subjects(np.array([1, 1, 1]))


def test_smoke_config_rejects_non_conformal_alpha(tmp_path):
    from ferc_tinyml.conformal_experiment import run_m1a_smoke

    with pytest.raises(ValueError, match='alpha'):
        run_m1a_smoke(
            p2_run=tmp_path / 'missing',
            prepared=tmp_path / 'data',
            output=tmp_path / 'out',
            alphas=[0.0],
            batch_size=8,
            threads=1,
        )
