"""Subject-level role enforcement for the final EEFP-CIC protocol."""
from itertools import combinations

import numpy as np


FINAL_ROLES = (
    'train',
    'router_fit',
    'pilot',
    'model_select',
    'cp_cal',
    'cic_cal',
    'test',
)


def validate_subject_roles(subject_roles, observed_subjects, expected_train=None):
    """Validate a disjoint, complete seven-role subject map."""
    if set(subject_roles) != set(FINAL_ROLES):
        raise ValueError('Final protocol requires exactly seven subject roles')
    normalized = {}
    seen = set()
    for role in FINAL_ROLES:
        values = [int(value) for value in subject_roles[role]]
        if not values or len(set(values)) != len(values):
            raise ValueError(f'{role} must contain unique nonempty subjects')
        overlap = seen & set(values)
        if overlap:
            raise ValueError(f'Subject roles overlap: {sorted(overlap)}')
        seen.update(values)
        normalized[role] = sorted(values)
    if isinstance(observed_subjects, (set, frozenset)):
        observed = {int(value) for value in observed_subjects}
    else:
        observed = {
            int(value) for value in np.unique(np.asarray(observed_subjects))
        }
    if seen != observed:
        raise ValueError(
            f'Role map must cover every subject exactly once: '
            f'missing={sorted(observed-seen)}, unknown={sorted(seen-observed)}')
    if expected_train is not None and set(normalized['train']) != set(expected_train):
        raise ValueError('Final split must preserve the frozen backbone train subjects')
    return normalized


def role_mask(subjects, roles, role):
    if role not in FINAL_ROLES:
        raise ValueError(f'Unknown final role: {role}')
    subjects = np.asarray(subjects)
    roles = np.asarray(roles)
    if subjects.shape != roles.shape or subjects.ndim != 1:
        raise ValueError('Subjects and roles must be aligned vectors')
    mask = roles == role
    if not mask.any():
        raise ValueError(f'Final role is empty: {role}')
    return mask


def validate_no_subject_overlap_in_rows(subjects, roles):
    subjects = np.asarray(subjects)
    roles = np.asarray(roles)
    if subjects.shape != roles.shape or subjects.ndim != 1:
        raise ValueError('Subjects and roles must be aligned vectors')
    for subject in np.unique(subjects):
        if len(set(roles[subjects == subject].tolist())) != 1:
            raise ValueError(f'Subject {subject} crosses roles')


def pilot_candidate_thresholds(scores, quantiles):
    """Create a frozen increasing threshold sequence from pilot scores only."""
    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim != 1 or not len(scores) or not np.isfinite(scores).all():
        raise ValueError('Pilot scores must be a nonempty finite vector')
    quantiles = np.asarray(quantiles, dtype=np.float64)
    if (
        quantiles.ndim != 1
        or not len(quantiles)
        or not np.isfinite(quantiles).all()
        or np.any(quantiles <= 0)
        or np.any(quantiles >= 1)
        or np.any(np.diff(quantiles) <= 0)
    ):
        raise ValueError('Quantiles must be strictly increasing in (0, 1)')
    values = np.unique(np.quantile(scores, quantiles, method='linear'))
    if not len(values):
        raise ValueError('Pilot quantiles produced no threshold candidates')
    return values


def selective_outcome(scores, predictions, labels, threshold):
    """Apply a frozen threshold; None means reject every prediction."""
    scores = np.asarray(scores, dtype=np.float64)
    predictions = np.asarray(predictions)
    labels = np.asarray(labels)
    if scores.ndim != 1 or predictions.shape != scores.shape or labels.shape != scores.shape:
        raise ValueError('Scores, predictions and labels must align')
    if not np.isfinite(scores).all():
        raise ValueError('Scores must be finite')
    if threshold is None:
        accepted = np.zeros(len(scores), dtype=bool)
    else:
        if not np.isfinite(threshold):
            raise ValueError('threshold must be finite or None')
        accepted = scores <= float(threshold)
    errors = predictions != labels
    return {
        'accepted': accepted,
        'acceptance_rate': float(accepted.mean()),
        'selective_risk': (
            float(errors[accepted].mean()) if accepted.any() else None),
        'accepted_errors': int(errors[accepted].sum()),
        'accepted_samples': int(accepted.sum()),
    }
