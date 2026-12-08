import numpy as np
import pytest

from ferc_tinyml.study_metrics import (aggregate_seed_metrics, aurc,
                                       paired_effect, risk_coverage_curve,
                                       summarize_values)


def test_risk_coverage_and_aurc_from_hand_checked_fixture():
    coverage,risk=risk_coverage_curve([.4,.1,.3,.2],[1,0,1,0])
    np.testing.assert_allclose(coverage,[0,.25,.5,.75,1])
    np.testing.assert_allclose(risk,[0,0,0,1/3,.5])
    assert aurc([.4,.1,.3,.2],[1,0,1,0]) == pytest.approx(7/48)


def test_risk_coverage_accepts_tied_scores_as_one_threshold():
    coverage,risk=risk_coverage_curve([.1,.2,.2,.3],[0,0,1,1])
    np.testing.assert_allclose(coverage,[0,.25,.75,1])
    np.testing.assert_allclose(risk,[0,0,1/3,.5])
    assert aurc([.2,.1,.2,.3],[1,0,0,1]) == pytest.approx(9/48)


def test_summarize_values_ci_and_paired_effect():
    summary=summarize_values([1,2,3,4,5])
    assert summary['mean']==3 and summary['n']==5
    assert summary['ci_low']<3<summary['ci_high']
    effect=paired_effect([1,2,3],[2,4,6])
    assert effect['mean_difference']==2
    assert effect['paired_n']==3
    assert effect['cohens_dz']>1


def test_seed_aggregation_preserves_null_and_counts_violations():
    rows=[
        dict(seed=0,accuracy=.9,acceptance=.8,selective_risk=.05,null=False),
        dict(seed=1,accuracy=.8,acceptance=.6,selective_risk=.2,null=False),
        dict(seed=2,accuracy=.85,acceptance=0.,selective_risk=None,null=True),
    ]
    result=aggregate_seed_metrics(rows,.1)
    assert result['seed_count']==3
    assert result['null_count']==1 and result['null_rate']==pytest.approx(1/3)
    assert result['risk_violation_count']==1
    assert result['risk_violation_frequency']==pytest.approx(1/3)
    assert result['accuracy']['mean']==pytest.approx(.85)
    assert result['acceptance']['mean']==pytest.approx(1.4/3)


def test_seed_aggregation_treats_nan_risk_as_null():
    rows=[
        dict(seed=0,accuracy=.9,acceptance=.8,selective_risk=.05,null=False),
        dict(seed=1,accuracy=.8,acceptance=0.,selective_risk=np.nan,null=True),
    ]
    result=aggregate_seed_metrics(rows,.1)
    assert result['nonnull_count']==1
    assert result['null_count']==1
    assert result['selective_risk']['mean']==pytest.approx(.05)


def test_metrics_reject_invalid_inputs():
    with pytest.raises(ValueError,match='length'):
        risk_coverage_curve([.1],[1,0])
    with pytest.raises(ValueError,match='binary'):
        risk_coverage_curve([.1],[2])
    with pytest.raises(ValueError,match='values'):
        summarize_values([])
    with pytest.raises(ValueError,match='risk'):
        aggregate_seed_metrics([],1.)
