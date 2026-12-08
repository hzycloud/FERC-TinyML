"""P13 parity classification and acceptance-impact accounting."""


def classify_acceptance_mismatch(prediction_equal, exit_equal, acceptance_equal):
    """Assign one descriptive reason to a float-versus-Q15 mismatch."""
    if acceptance_equal:
        return 'none'
    if not prediction_equal and not exit_equal:
        return 'prediction_and_exit_difference'
    if not prediction_equal:
        return 'prediction_difference'
    if not exit_equal:
        return 'exit_difference'
    return 'same_route_prediction_acceptance_boundary'


def acceptance_impact(q15_accepted, float_accepted, label_correct):
    """Describe the error consequence when acceptance differs."""
    q15_accepted = bool(q15_accepted)
    float_accepted = bool(float_accepted)
    label_correct = bool(label_correct)
    if q15_accepted == float_accepted:
        return 'none'
    if q15_accepted:
        return 'new_correct_acceptance' if label_correct else 'new_error_acceptance'
    return 'new_correct_rejection' if label_correct else 'new_error_rejection'


def paired_cluster_bootstrap(values_a, values_b, clusters, replications=2000,
                             seed=42, confidence=.95):
    """Descriptive cluster bootstrap for paired differences A-B."""
    import numpy as np

    a = np.asarray(values_a, dtype=np.float64)
    b = np.asarray(values_b, dtype=np.float64)
    clusters = np.asarray(clusters)
    if a.shape != b.shape or a.ndim != 1 or clusters.shape != a.shape:
        raise ValueError('values and clusters must align one-dimensionally')
    if replications < 1 or not 0 < confidence < 1:
        raise ValueError('invalid bootstrap settings')
    unique = np.unique(clusters)
    if len(unique) < 2:
        return dict(mean_difference=None, ci_low=None, ci_high=None,
                    clusters=int(len(unique)), repeated_clusters=0,
                    scope='NOT_ESTIMABLE_LESS_THAN_TWO_CLUSTERS')
    rng = np.random.default_rng(seed)
    differences = []
    for _ in range(replications):
        draw = rng.choice(unique, size=len(unique), replace=True)
        indexes = np.concatenate([
            np.flatnonzero(clusters == cluster) for cluster in draw
        ])
        differences.append(float(np.mean(a[indexes] - b[indexes])))
    alpha = (1 - confidence) / 2
    return dict(
        mean_difference=float(np.mean(a - b)),
        ci_low=float(np.quantile(differences, alpha)),
        ci_high=float(np.quantile(differences, 1 - alpha)),
        clusters=int(len(unique)),
        repeated_clusters=int(np.sum(np.bincount(
            np.searchsorted(unique, draw), minlength=len(unique)
        ) > 1)),
        scope='DESCRIPTIVE_CLUSTER_BOOTSTRAP_DEPENDENT_WINDOWS',
    )
