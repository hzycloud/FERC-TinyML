"""Strict importer for a future, unexposed HAR capture session."""
from pathlib import Path

import numpy as np
import pandas as pd

from ferc_tinyml.data import sha256


IDENTITY_COLUMNS = ('timestamp_us', 'subject_id', 'session_id', 'activity')
DEFAULT_CHANNELS = ('ax', 'ay', 'az', 'gx', 'gy', 'gz')


def _as_frame(source):
    if isinstance(source, pd.DataFrame):
        return source.copy()
    path = Path(source)
    return pd.read_csv(path)


def load_capture_csv(source, sampling_rate_hz, class_map,
                     channel_columns=DEFAULT_CHANNELS, gap_tolerance=.10):
    """Load and validate raw long-form capture data without fitting preprocessing."""
    frame = _as_frame(source)
    required = {*IDENTITY_COLUMNS, *channel_columns}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f'missing capture columns: {sorted(missing)}')
    if not np.isfinite(sampling_rate_hz) or sampling_rate_hz <= 0:
        raise ValueError('sampling_rate_hz must be finite and positive')
    if not 0 <= gap_tolerance < 1:
        raise ValueError('gap_tolerance must be in [0,1)')
    if not class_map or not all(isinstance(name, str) for name in class_map):
        raise ValueError('class_map must be a nonempty activity-to-integer map')
    values = np.asarray(frame[list(channel_columns)], dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError('capture channels must be finite')
    timestamps = pd.to_numeric(frame['timestamp_us'], errors='raise').astype(np.int64)
    frame = frame.copy()
    frame['timestamp_us'] = timestamps
    frame['subject_id'] = frame['subject_id'].astype(str)
    frame['session_id'] = frame['session_id'].astype(str)
    frame['activity'] = frame['activity'].astype(str)
    unknown = sorted(set(frame['activity']) - set(class_map))
    if unknown:
        raise ValueError(f'activities absent from class_map: {unknown}')
    frame['activity_id'] = frame['activity'].map(class_map).astype(np.int64)
    expected_step = 1_000_000 / float(sampling_rate_hz)
    checks = []
    for (subject, session), part in frame.groupby(
            ['subject_id', 'session_id'], sort=False):
        if len(part) < 2:
            raise ValueError(f'capture session too short: {subject}/{session}')
        increments = np.diff(part['timestamp_us'].to_numpy(dtype=np.int64))
        if np.any(increments <= 0):
            raise ValueError(
                f'non-monotone timestamp in session {subject}/{session}'
            )
        ratio = increments / expected_step
        excessive = ratio > 1 + gap_tolerance
        checks.append(dict(
            subject_id=subject,
            session_id=session,
            samples=int(len(part)),
            duration_us=int(part['timestamp_us'].iloc[-1] - part['timestamp_us'].iloc[0]),
            median_interval_us=float(np.median(increments)),
            max_interval_us=int(increments.max()),
            gap_count=int(excessive.sum()),
            gap_fraction=float(excessive.mean()),
            activity_counts=part['activity'].value_counts().to_dict(),
        ))
    frame.attrs['quality_checks'] = checks
    frame.attrs['sampling_rate_hz'] = float(sampling_rate_hz)
    frame.attrs['channel_columns'] = tuple(channel_columns)
    return frame


def validate_new_sessions(frame, exposed_subjects, exposed_sessions):
    """Require a genuinely new session and never repartition an exposed one."""
    required = {'subject_id', 'session_id'}
    if not required.issubset(frame.columns):
        raise ValueError('subject_id and session_id are required')
    subjects = sorted(frame['subject_id'].astype(str).unique().tolist())
    sessions = sorted(frame['session_id'].astype(str).unique().tolist())
    exposed_subjects = {str(value) for value in exposed_subjects}
    exposed_sessions = {str(value) for value in exposed_sessions}
    reused = sorted(set(sessions) & exposed_sessions)
    if reused:
        raise ValueError(f'exposed session cannot be reused: {reused}')
    if not sessions:
        raise ValueError('at least one new session is required')
    return dict(
        subjects=subjects,
        sessions=sessions,
        reused_subjects_with_new_sessions=sorted(
            set(subjects) & exposed_subjects
        ),
        exposed_session_overlap=reused,
    )


def window_capture(frame, window=128, stride=64):
    """Create fixed windows without mixing activity labels."""
    if not isinstance(window, int) or window < 1:
        raise ValueError('window must be a positive integer')
    if not isinstance(stride, int) or not 1 <= stride <= window:
        raise ValueError('stride must be in [1,window]')
    required = {
        'subject_id', 'session_id', 'timestamp_us', 'activity_id',
        *(frame.attrs.get('channel_columns') or DEFAULT_CHANNELS),
    }
    if not required.issubset(frame.columns):
        raise ValueError(f'missing window columns: {sorted(required - set(frame.columns))}')
    channels = tuple(frame.attrs.get('channel_columns') or DEFAULT_CHANNELS)
    xs = []
    ys = []
    subjects = []
    sessions = []
    starts = []
    ids = []
    for (subject, session), part in frame.groupby(
            ['subject_id', 'session_id'], sort=False):
        part = part.reset_index(drop=True)
        for start in range(0, len(part) - window + 1, stride):
            segment = part.iloc[start:start + window]
            labels = segment['activity_id'].unique()
            if len(labels) != 1:
                raise ValueError(
                    f'activity changes inside candidate window {subject}/{session}/{start}'
                )
            xs.append(
                segment[list(channels)].to_numpy(dtype=np.float64).T
            )
            ys.append(int(labels[0]))
            subjects.append(subject)
            sessions.append(session)
            starts.append(int(segment['timestamp_us'].iloc[0]))
            ids.append(f'{subject}:{session}:{starts[-1]}')
    if not xs:
        raise ValueError('capture produced no complete windows')
    return dict(
        x=np.stack(xs).astype(np.float32),
        y=np.asarray(ys, dtype=np.int64),
        subject=np.asarray(subjects),
        session=np.asarray(sessions),
        start_timestamp_us=np.asarray(starts, dtype=np.int64),
        ids=np.asarray(ids),
        role=np.full(len(xs), 'final_test'),
        channels=np.asarray(channels),
    )


def import_capture_csv(source, output, *, channel_columns, sampling_rate_hz,
                       class_map, exposed_subjects, exposed_sessions,
                       normalizer_mean, normalizer_scale, consent_reference,
                       window=128, stride=64):
    """Write a future final-test package while refusing consentless/old sessions."""
    if not consent_reference or not str(consent_reference).strip():
        raise ValueError('an ethics/consent reference is required')
    output = Path(output)
    if output.exists():
        raise FileExistsError(f'refusing to overwrite prepared cohort: {output}')
    source_path = Path(source)
    frame = load_capture_csv(
        source_path, sampling_rate_hz, class_map, channel_columns
    )
    cohort = validate_new_sessions(
        frame, exposed_subjects, exposed_sessions
    )
    windows = window_capture(frame, window=window, stride=stride)
    mean = np.asarray(normalizer_mean, dtype=np.float64)
    scale = np.asarray(normalizer_scale, dtype=np.float64)
    if mean.shape != (len(channel_columns),) or scale.shape != mean.shape:
        raise ValueError('normalizer shape must match channels')
    if not np.isfinite(mean).all() or not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError('frozen normalizer must be finite with positive scale')
    normalized = ((windows['x'] - mean[None, :, None]) / scale[None, :, None])
    if not np.isfinite(normalized).all():
        raise ValueError('normalized windows are nonfinite')
    output.mkdir(parents=True)
    np.savez_compressed(
        output / 'windows.npz',
        x=normalized.astype(np.float32),
        y=windows['y'],
        subject=windows['subject'],
        session=windows['session'],
        ids=windows['ids'],
        role=windows['role'],
        start_timestamp_us=windows['start_timestamp_us'],
        mean=mean.reshape(1, -1, 1).astype(np.float32),
        scale=scale.reshape(1, -1, 1).astype(np.float32),
    )
    import json
    manifest = dict(
        status='DATA_COLLECTION_IMPORTED_NOT_EVALUATED',
        source_sha256=sha256(source_path),
        artifact_sha256=sha256(output / 'windows.npz'),
        channel_columns=list(channel_columns),
        sampling_rate_hz=float(sampling_rate_hz),
        window=window,
        stride=stride,
        class_map=class_map,
        subjects=cohort['subjects'],
        sessions=cohort['sessions'],
        reused_subjects_with_new_sessions=(
            cohort['reused_subjects_with_new_sessions']
        ),
        windows=int(len(windows['y'])),
        quality_checks=frame.attrs['quality_checks'],
        consent_reference=str(consent_reference),
        normalizer_fit='frozen_train_only_parent_not_refit',
        role='final_test',
    )
    (output / 'manifest.json').write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + '\n',
        encoding='utf-8',
        newline='\n',
    )
    return manifest
