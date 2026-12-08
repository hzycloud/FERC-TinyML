"""P6 risk-coverage, confidence intervals and paired seed comparisons."""
import numpy as np
from scipy.stats import t, ttest_rel


def risk_coverage_curve(scores, errors):
    scores=np.asarray(scores,dtype=np.float64)
    errors=np.asarray(errors)
    if scores.ndim!=1 or errors.ndim!=1 or scores.shape!=errors.shape:
        raise ValueError('scores and errors must have equal one-dimensional length')
    if not len(scores) or not np.isfinite(scores).all():
        raise ValueError('scores must be nonempty and finite')
    if not np.isin(errors,(0,1)).all():
        raise ValueError('errors must be binary')
    order=np.argsort(scores,kind='stable')
    ordered_scores=scores[order]
    cumulative=np.cumsum(errors[order].astype(np.float64))
    counts=np.arange(1,len(scores)+1,dtype=np.float64)
    # A selective classifier accepts every row tied at a threshold together.
    # Evaluating ties as separate prefixes would make AURC depend on row order.
    last_tie=np.r_[ordered_scores[1:]!=ordered_scores[:-1],True]
    cumulative=cumulative[last_tie]
    counts=counts[last_tie]
    coverage=counts/len(scores)
    risk=cumulative/counts
    return np.concatenate(([0.],coverage)),np.concatenate(([0.],risk))


def aurc(scores,errors):
    coverage,risk=risk_coverage_curve(scores,errors)
    return float(np.trapezoid(risk,coverage))


def summarize_values(values,confidence=.95):
    values=np.asarray(values,dtype=np.float64)
    if values.ndim!=1 or not len(values) or not np.isfinite(values).all():
        raise ValueError('values must be a nonempty finite sequence')
    n=len(values)
    mean=float(values.mean())
    std=float(values.std(ddof=1)) if n>1 else 0.
    if n>1:
        half=float(t.ppf((1+confidence)/2,n-1)*std/np.sqrt(n))
    else:
        half=0.
    return dict(n=n,mean=mean,std=std,ci_low=mean-half,ci_high=mean+half)


def paired_effect(first,second,confidence=.95):
    first=np.asarray(first,dtype=np.float64)
    second=np.asarray(second,dtype=np.float64)
    if first.ndim!=1 or second.ndim!=1 or first.shape!=second.shape or len(first)<2:
        raise ValueError('paired arrays must have equal length >=2')
    if not np.isfinite(first).all() or not np.isfinite(second).all():
        raise ValueError('paired values must be finite')
    differences=second-first
    summary=summarize_values(differences,confidence)
    std=float(differences.std(ddof=1))
    dz=(float(differences.mean())/std if std>0 else None)
    if std==0:
        p_value=1. if np.isclose(differences.mean(),0) else 0.
    else:
        p_value=float(ttest_rel(second,first).pvalue)
    return dict(paired_n=len(first),mean_difference=summary['mean'],
        ci_low=summary['ci_low'],ci_high=summary['ci_high'],
        cohens_dz=dz,paired_t_p_value=p_value)


def aggregate_seed_metrics(rows,risk_level):
    if not np.isfinite(risk_level) or not 0<risk_level<1:
        raise ValueError('risk_level must be in (0,1)')
    if not rows:
        raise ValueError('rows must be nonempty')
    accuracy=[float(row['accuracy']) for row in rows]
    acceptance=[float(row['acceptance']) for row in rows]
    nullable=[row['selective_risk'] for row in rows]
    nonnull=[float(value) for value in nullable
             if value is not None and np.isfinite(value)]
    violations=sum(value is not None and np.isfinite(value) and value>risk_level
                   for value in nullable)
    return dict(
        seed_count=len(rows),
        accuracy=summarize_values(accuracy),
        acceptance=summarize_values(acceptance),
        selective_risk=(summarize_values(nonnull) if nonnull else None),
        nonnull_count=len(nonnull),
        null_count=sum(bool(row['null']) for row in rows),
        null_rate=sum(bool(row['null']) for row in rows)/len(rows),
        risk_violation_count=violations,
        risk_violation_frequency=violations/len(rows))
