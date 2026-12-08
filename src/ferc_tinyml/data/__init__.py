"""Raw sensor ingestion and subject-disjoint preparation, without test fitting."""
import hashlib
import io
import json
from pathlib import Path
import re
import shutil
import tarfile
import urllib.request
import zipfile

import numpy as np
import pandas as pd

SIGNALS = [f'{kind}_{axis}' for kind in ('body_acc', 'body_gyro', 'total_acc')
           for axis in 'xyz']
ROLES = ('train', 'router_fit', 'model_select', 'cic_cal', 'test')
FINAL_ROLES = (
    'train',
    'router_fit',
    'pilot',
    'model_select',
    'cp_cal',
    'cic_cal',
    'test',
)
WISDM_LABELS = ('Walking', 'Jogging', 'Upstairs', 'Downstairs', 'Sitting', 'Standing')
MOTIONSENSE_LABELS = ('dws', 'ups', 'wlk', 'jog', 'sit', 'std')
PAMAP2_LABELS = ('lying', 'sitting', 'standing', 'walking', 'running', 'cycling')
MHEALTH_LABELS = (
    'standing_still',
    'sitting_relaxing',
    'lying_down',
    'walking',
    'climbing_stairs',
    'waist_bends',
)
PAMAP2_ACTIVITY_IDS = (1, 2, 3, 4, 5, 6)
MHEALTH_ACTIVITY_IDS = (1, 2, 3, 4, 5, 6)
PAMAP2_SUBJECTS = tuple(range(101, 109))
PAMAP2_ACCELERATION_COLUMNS = (4, 5, 6, 21, 22, 23, 38, 39, 40)
MHEALTH_ACCELERATION_COLUMNS = (0, 1, 2, 5, 6, 7, 14, 15, 16)
PAMAP2_CHANNELS = (
    'hand_acc_x', 'hand_acc_y', 'hand_acc_z',
    'chest_acc_x', 'chest_acc_y', 'chest_acc_z',
    'ankle_acc_x', 'ankle_acc_y', 'ankle_acc_z',
)
MHEALTH_CHANNELS = (
    'chest_acc_x', 'chest_acc_y', 'chest_acc_z',
    'ankle_acc_x', 'ankle_acc_y', 'ankle_acc_z',
    'arm_acc_x', 'arm_acc_y', 'arm_acc_z',
)
MOTIONSENSE_TRIALS = {
    'dws': {1, 2, 11},
    'ups': {3, 4, 12},
    'wlk': {7, 8, 15},
    'jog': {9, 16},
    'sit': {5, 13},
    'std': {6, 14},
}
MOTIONSENSE_COLUMNS = (
    'userAcceleration.x',
    'userAcceleration.y',
    'userAcceleration.z',
    'gravity.x',
    'gravity.y',
    'gravity.z',
    'rotationRate.x',
    'rotationRate.y',
    'rotationRate.z',
)


def sha256(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def verify_file(path, expected):
    actual = sha256(path)
    if actual != expected:
        raise ValueError(f'SHA256 mismatch for {path}: expected {expected}, got {actual}')
    return actual


def download(url, path, expected):
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(path.suffix + '.partial')
        try:
            with urllib.request.urlopen(url, timeout=60) as response, partial.open('wb') as out:
                while chunk := response.read(1024 * 1024):
                    out.write(chunk)
            verify_file(partial, expected)
            partial.replace(path)
        finally:
            partial.unlink(missing_ok=True)
    verify_file(path, expected)
    return path


def load_uci(path):
    """Read original inertial window files; support UCI's nested ZIP wrapper."""
    with zipfile.ZipFile(path) as outer:
        nested = [n for n in outer.namelist() if n.endswith('UCI HAR Dataset.zip')]
        payload = io.BytesIO(outer.read(nested[0])) if nested else path
    xs, ys, subjects, ids = [], [], [], []
    with zipfile.ZipFile(payload) as archive:
        for part in ('train', 'test'):
            prefix = f'UCI HAR Dataset/{part}/'
            def read(name, dtype):
                return np.loadtxt(io.BytesIO(archive.read(prefix + name)), dtype=dtype, ndmin=1)
            s = read(f'subject_{part}.txt', np.int64)
            y = read(f'y_{part}.txt', np.int64) - 1
            channels = [read(f'Inertial Signals/{signal}_{part}.txt', np.float32)
                        .reshape(-1, 128) for signal in SIGNALS]
            x = np.stack(channels, axis=1)
            if len(s) != len(y) or len(y) != len(x) or not np.isin(y, np.arange(6)).all():
                raise ValueError(f'Invalid UCI dimensions/labels: {part}')
            xs.append(x)
            ys.append(y)
            subjects.append(s)
            ids.extend(f'{part}:{i}' for i in range(len(y)))
        test_subjects = sorted(np.unique(subjects[1]).tolist())
        if set(subjects[0]) & set(test_subjects):
            raise ValueError('Official UCI train/test subject overlap')
    return dict(x=np.concatenate(xs), y=np.concatenate(ys), subject=np.concatenate(subjects),
                ids=np.asarray(ids), official_test_subjects=test_subjects)


def split_subjects(subjects, seed, official_test=None):
    pool = sorted(np.unique(subjects).tolist())
    test = sorted(official_test) if official_test is not None else []
    if len(test) != len(set(test)) or not set(test) <= set(pool):
        raise ValueError('Invalid official test subjects')
    rng = np.random.default_rng(seed)
    if official_test is None:
        shuffled = rng.permutation(pool).tolist()
        count = max(1, round(len(pool) * .2))
        test, pool = sorted(shuffled[:count]), shuffled[count:]
    else:
        pool = [s for s in pool if s not in test]
    if len(pool) < 4 or not test:
        raise ValueError('Insufficient subjects for five nonempty partitions')
    dev = rng.permutation(sorted(pool)).tolist()
    held = max(1, len(dev) // 7)
    train_count = len(dev) - 3 * held
    groups = [dev[:train_count], dev[train_count:train_count+held],
              dev[train_count+held:train_count+2*held], dev[train_count+2*held:], test]
    result = {role: sorted(group) for role, group in zip(ROLES, groups)}
    assert sorted(s for group in result.values() for s in group) == sorted(np.unique(subjects).tolist())
    return result


def fit_normalizer(x, train_mask):
    if not np.any(train_mask):
        raise ValueError('Empty training partition')
    train = x[train_mask].astype(np.float64)
    if not np.isfinite(train).all():
        raise ValueError('Non-finite training inputs')
    mean = train.mean(axis=(0, 2), keepdims=True).astype(np.float32)
    scale = np.maximum(train.std(axis=(0, 2), keepdims=True), 1e-6).astype(np.float32)
    return mean, scale


def audit_windows(x, subjects, roles, block=64):
    """Detect subject leakage and exact shared signal blocks across partitions.

    For UCI's known 128/64 window/stride this tests full windows and both
    overlapping halves. This is an exact-content diagnostic, not proof of IID
    or detection of arbitrary approximate duplicates.
    """
    if x.ndim != 3 or len(x) != len(subjects) or len(x) != len(roles):
        raise ValueError('Invalid window/metadata dimensions')
    if not np.isfinite(x).all():
        raise ValueError('Signals must be finite')
    for s in np.unique(subjects):
        if len(np.unique(roles[subjects == s])) != 1:
            raise ValueError(f'subject {s} spans multiple partitions')
    seen = {}
    within = 0
    block = min(block, x.shape[-1])
    starts = sorted(set([0, x.shape[-1] - block]))
    for window, role in zip(x, roles):
        for start in starts:
            # Canonical float32 bytes; compares all axes together, not just zeros on one axis.
            key = hashlib.sha256(np.ascontiguousarray(window[:, start:start+block],
                                                     dtype='<f4').tobytes()).digest()
            if key in seen:
                if seen[key] != role:
                    raise ValueError('Exact signal block overlap across partitions')
                within += 1
            seen[key] = str(role)
    return dict(cross_split_block_matches=0, within_split_repeated_blocks=within,
                block_length=block, block_starts=starts, subject_disjoint=True,
                scope='Exact aligned boundary-block diagnostic; not an IID certificate')


def window_wisdm(stream, window=128, stride=64, max_gap_ns=150000000):
    """Contiguous same-subject/activity windows, broken by gaps/reset/bad records.

    Timestamps are retained as int64 nanoseconds. File record offsets define
    window provenance. No interpolation or majority relabeling is performed.
    """
    if not 0 < stride <= window:
        raise ValueError('Require 0 < stride <= window')
    xs, ys, subjects, ids, groups, starts = [], [], [], [], [], []
    time_start, time_end = [], []
    segment, segment_key, previous_ts, group = [], None, None, 0
    malformed, valid, records = 0, 0, 0

    def flush():
        nonlocal segment, group
        if segment:
            for start in range(0, len(segment) - window + 1, stride):
                chunk = segment[start:start+window]
                xs.append([r[2] for r in chunk])
                subjects.append(segment_key[0])
                ys.append(WISDM_LABELS.index(segment_key[1]))
                ids.append(f'raw:{chunk[0][0]}:{chunk[-1][0]}')
                starts.append(chunk[0][0])
                time_start.append(chunk[0][1])
                time_end.append(chunk[-1][1])
                groups.append(group)
            group += 1
        segment = []

    # The release is semicolon-delimited; some records share a physical line.
    for line in stream:
        for raw in line.strip().split(';'):
            if not raw.strip():
                continue
            records += 1
            fields = raw.strip().split(',')
            # The official release has records ending in an extra delimiter.
            if len(fields) == 7 and not fields[-1].strip():
                fields.pop()
            try:
                if len(fields) != 6 or fields[1] not in WISDM_LABELS:
                    raise ValueError('Malformed record')
                s, activity, ts = int(fields[0]), fields[1], int(fields[2])
                values = [float(v) for v in fields[3:]]
                if s <= 0 or ts <= 0 or not np.isfinite(values).all():
                    raise ValueError('Invalid values')
            except ValueError:
                malformed += 1
                flush()
                segment_key, previous_ts = None, None
                continue
            key = (s, activity)
            if key != segment_key or (previous_ts is not None and
                                      not 0 < ts - previous_ts <= max_gap_ns):
                flush()
            segment_key, previous_ts = key, ts
            segment.append((records, ts, values))
            valid += 1
    flush()
    if not xs:
        raise ValueError('No complete WISDM windows')
    return dict(x=np.asarray(xs, dtype=np.float32).transpose(0, 2, 1),
                y=np.asarray(ys), subject=np.asarray(subjects), ids=np.asarray(ids),
                groups=np.asarray(groups), starts=np.asarray(starts),
                time_start=np.asarray(time_start, dtype=np.int64),
                time_end=np.asarray(time_end, dtype=np.int64),
                parse_report=dict(total_records=records, valid_records=valid,
                                  malformed_records=malformed, segments=group))


def _empty_window_set(channels, window):
    return dict(
        x=np.empty((0, channels, window), dtype=np.float32),
        y=np.empty(0, dtype=np.int64),
        subject=np.empty(0, dtype=np.int64),
        ids=np.empty(0, dtype=str),
        groups=np.empty(0, dtype=np.int64),
        starts=np.empty(0, dtype=np.int64),
        time_start=np.empty(0, dtype=np.int64),
        time_end=np.empty(0, dtype=np.int64),
    )


def window_mhealth_frame(frame, subject, source, window=128, stride=64,
                         sampling_rate_hz=50, group_offset=0):
    """Window contiguous labeled MHEALTH rows from the three 3-axis IMUs."""
    if not 0 < stride <= window:
        raise ValueError('Require 0 < stride <= window')
    if not np.isfinite(sampling_rate_hz) or sampling_rate_hz <= 0:
        raise ValueError('sampling_rate_hz must be positive')
    if frame.shape[1] < 24:
        raise ValueError('MHEALTH records require 24 columns')
    values = frame.iloc[:, list(MHEALTH_ACCELERATION_COLUMNS)].to_numpy(
        dtype=np.float64)
    labels = frame.iloc[:, 23].to_numpy(dtype=np.float64)
    finite = np.isfinite(values).all(axis=1) & np.isfinite(labels)
    mapped = np.full(len(labels), -1, dtype=np.int64)
    for label in MHEALTH_ACTIVITY_IDS:
        mapped[labels == label] = MHEALTH_LABELS.index(
            MHEALTH_LABELS[label - 1])
    state = np.where(finite, mapped, -1)
    if not len(state):
        return _empty_window_set(len(MHEALTH_CHANNELS), window)
    breaks = np.ones(len(state), dtype=bool)
    breaks[1:] = state[1:] != state[:-1]
    segments = np.split(np.arange(len(state)), np.flatnonzero(breaks)[1:])
    xs, ys, subjects, ids, groups, starts = [], [], [], [], [], []
    time_start, time_end = [], []
    group = group_offset
    step_ns = int(round(1e9 / sampling_rate_hz))
    for segment in segments:
        if len(segment) < window or state[segment[0]] < 0:
            if len(segment):
                group += 1
            continue
        for start in range(0, len(segment) - window + 1, stride):
            chosen = segment[start:start + window]
            xs.append(values[chosen].T.astype(np.float32))
            ys.append(int(state[chosen[0]]))
            subjects.append(int(subject))
            ids.append(
                f'{source}:sub_{subject}:{chosen[0]}:{chosen[-1]}')
            groups.append(group)
            starts.append(chosen[0])
            time_start.append(chosen[0] * step_ns)
            time_end.append(chosen[-1] * step_ns)
        group += 1
    if not xs:
        return _empty_window_set(len(MHEALTH_CHANNELS), window)
    return dict(
        x=np.stack(xs),
        y=np.asarray(ys, dtype=np.int64),
        subject=np.asarray(subjects, dtype=np.int64),
        ids=np.asarray(ids),
        groups=np.asarray(groups, dtype=np.int64),
        starts=np.asarray(starts, dtype=np.int64),
        time_start=np.asarray(time_start, dtype=np.int64),
        time_end=np.asarray(time_end, dtype=np.int64),
    )


def load_mhealth(path, window=128, stride=64, sampling_rate_hz=50,
                 activity_ids=MHEALTH_ACTIVITY_IDS):
    """Read the official UCI MHEALTH log archive without using null rows."""
    if tuple(int(value) for value in activity_ids) != MHEALTH_ACTIVITY_IDS:
        raise ValueError('MHEALTH uses exactly activity IDs 1 through 6')
    pieces = []
    files = []
    with zipfile.ZipFile(path) as archive:
        names = sorted(
            name for name in archive.namelist()
            if re.fullmatch(
                r'MHEALTHDATASET/mHealth_subject(\d+)\.log', name))
        if len(names) != 10:
            raise ValueError('MHEALTH archive must contain subjects 1 through 10')
        for name in names:
            match = re.fullmatch(
                r'MHEALTHDATASET/mHealth_subject(\d+)\.log', name)
            subject = int(match.group(1))
            with archive.open(name) as stream:
                frame = pd.read_csv(
                    stream, sep=r'\s+', header=None, engine='c')
            piece = window_mhealth_frame(
                frame,
                subject,
                name,
                window=window,
                stride=stride,
                sampling_rate_hz=sampling_rate_hz,
                group_offset=len(files),
            )
            files.append(dict(subject=subject, source=name,
                              windows=int(len(piece['y']))))
            if len(piece['y']):
                pieces.append(piece)
    if not pieces:
        raise ValueError('MHEALTH archive produced no complete windows')
    result = {
        key: np.concatenate([piece[key] for piece in pieces])
        for key in pieces[0]
    }
    result['parse_report'] = {
        'official_log_files': len(files),
        'per_subject': files,
        'windows': int(len(result['y'])),
        'sampling_rate_hz': sampling_rate_hz,
        'channels': list(MHEALTH_CHANNELS),
        'activity_ids': list(MHEALTH_ACTIVITY_IDS),
        'null_class_used': False,
    }
    return result


def window_pamap2_frame(frame, subject, source, window=128, stride=64,
                        source_sampling_rate_hz=100, target_sampling_rate_hz=50,
                        max_gap_seconds=.025, group_offset=0):
    """Resample contiguous PAMAP2 protocol activity to 50 Hz and window it."""
    if not 0 < stride <= window:
        raise ValueError('Require 0 < stride <= window')
    if not 0 < target_sampling_rate_hz <= source_sampling_rate_hz:
        raise ValueError('Target sampling rate must not exceed source rate')
    if not np.isfinite(max_gap_seconds) or max_gap_seconds <= 0:
        raise ValueError('max_gap_seconds must be positive')
    if frame.shape[1] < 41:
        raise ValueError('PAMAP2 records require at least 41 columns')
    timestamps = frame.iloc[:, 0].to_numpy(dtype=np.float64)
    labels = frame.iloc[:, 1].to_numpy(dtype=np.float64)
    values = frame.iloc[:, list(PAMAP2_ACCELERATION_COLUMNS)].to_numpy(
        dtype=np.float64)
    finite = (
        np.isfinite(timestamps)
        & np.isfinite(labels)
        & np.isfinite(values).all(axis=1)
    )
    mapped = np.full(len(labels), -1, dtype=np.int64)
    for label in PAMAP2_ACTIVITY_IDS:
        mapped[labels == label] = PAMAP2_LABELS.index(
            PAMAP2_LABELS[label - 1])
    state = np.where(finite, mapped, -1)
    if not len(state):
        return _empty_window_set(len(PAMAP2_CHANNELS), window)
    delta = np.diff(timestamps)
    breaks = np.ones(len(state), dtype=bool)
    breaks[1:] = (
        (state[1:] != state[:-1])
        | ~(finite[1:] & finite[:-1])
        | (delta <= 0)
        | (delta > max_gap_seconds)
    )
    segments = np.split(np.arange(len(state)), np.flatnonzero(breaks)[1:])
    xs, ys, subjects, ids, groups, starts = [], [], [], [], [], []
    time_start, time_end = [], []
    group = group_offset
    for segment in segments:
        if len(segment) < 2 or state[segment[0]] < 0:
            if len(segment):
                group += 1
            continue
        segment_time = timestamps[segment]
        segment_values = values[segment]
        grid = np.arange(
            segment_time[0],
            segment_time[-1] + 1e-12,
            1.0 / target_sampling_rate_hz,
        )
        grid = grid[grid <= segment_time[-1]]
        if len(grid) < window:
            group += 1
            continue
        resampled = np.stack([
            np.interp(grid, segment_time, segment_values[:, channel])
            for channel in range(segment_values.shape[1])
        ], axis=1)
        for start in range(0, len(grid) - window + 1, stride):
            chunk = resampled[start:start + window]
            xs.append(chunk.T.astype(np.float32))
            ys.append(int(state[segment[0]]))
            subjects.append(int(subject))
            ids.append(
                f'{source}:sub_{subject}:{grid[start]:.4f}:{grid[start + window - 1]:.4f}')
            groups.append(group)
            starts.append(int(round(grid[start] * 1000)))
            time_start.append(int(round(grid[start] * 1e9)))
            time_end.append(int(round(grid[start + window - 1] * 1e9)))
        group += 1
    if not xs:
        return _empty_window_set(len(PAMAP2_CHANNELS), window)
    return dict(
        x=np.stack(xs),
        y=np.asarray(ys, dtype=np.int64),
        subject=np.asarray(subjects, dtype=np.int64),
        ids=np.asarray(ids),
        groups=np.asarray(groups, dtype=np.int64),
        starts=np.asarray(starts, dtype=np.int64),
        time_start=np.asarray(time_start, dtype=np.int64),
        time_end=np.asarray(time_end, dtype=np.int64),
    )


def _pamap2_inner_archive(path):
    path = Path(path)
    with zipfile.ZipFile(path) as outer:
        nested = next(
            (name for name in outer.namelist()
             if name.endswith('PAMAP2_Dataset.zip')),
            None,
        )
        if nested is None:
            return path, None
        cached = path.with_name('pamap2_dataset.zip')
        if not cached.exists():
            partial = cached.with_suffix(cached.suffix + '.partial')
            try:
                with outer.open(nested) as source, partial.open('wb') as target:
                    shutil.copyfileobj(source, target, length=1024 * 1024)
                partial.replace(cached)
            finally:
                partial.unlink(missing_ok=True)
        return cached, nested


def load_pamap2(path, window=128, stride=64,
                source_sampling_rate_hz=100, target_sampling_rate_hz=50,
                max_gap_seconds=.025,
                subjects=PAMAP2_SUBJECTS,
                activity_ids=PAMAP2_ACTIVITY_IDS):
    """Read PAMAP2 protocol files and preserve subject/activity provenance."""
    if tuple(int(value) for value in activity_ids) != PAMAP2_ACTIVITY_IDS:
        raise ValueError('PAMAP2 uses exactly activity IDs 1 through 6')
    selected_subjects = tuple(int(value) for value in subjects)
    if len(set(selected_subjects)) != len(selected_subjects) or not selected_subjects:
        raise ValueError('PAMAP2 subjects must be nonempty and unique')
    archive_path, nested = _pamap2_inner_archive(path)
    pieces = []
    files = []
    with zipfile.ZipFile(archive_path) as archive:
        for subject in selected_subjects:
            name = f'PAMAP2_Dataset/Protocol/subject{subject}.dat'
            if name not in archive.namelist():
                raise ValueError(f'Missing PAMAP2 subject file: {name}')
            with archive.open(name) as stream:
                frame = pd.read_csv(
                    stream,
                    sep=r'\s+',
                    header=None,
                    engine='c',
                )
            piece = window_pamap2_frame(
                frame,
                subject,
                name,
                window=window,
                stride=stride,
                source_sampling_rate_hz=source_sampling_rate_hz,
                target_sampling_rate_hz=target_sampling_rate_hz,
                max_gap_seconds=max_gap_seconds,
                group_offset=len(files),
            )
            files.append(dict(subject=subject, source=name,
                              windows=int(len(piece['y']))))
            if len(piece['y']):
                pieces.append(piece)
    if not pieces:
        raise ValueError('PAMAP2 archive produced no complete windows')
    result = {
        key: np.concatenate([piece[key] for piece in pieces])
        for key in pieces[0]
    }
    result['parse_report'] = {
        'outer_archive': str(path),
        'nested_archive': nested,
        'nested_archive_sha256': sha256(archive_path),
        'official_protocol_files': len(files),
        'per_subject': files,
        'windows': int(len(result['y'])),
        'source_sampling_rate_hz': source_sampling_rate_hz,
        'target_sampling_rate_hz': target_sampling_rate_hz,
        'channels': list(PAMAP2_CHANNELS),
        'activity_ids': list(PAMAP2_ACTIVITY_IDS),
        'subject109_excluded': 'No selected protocol activity is present',
    }
    return result


def load_wisdm(path, window=128, stride=64, max_gap_ns=150000000):
    with tarfile.open(path) as archive:
        with archive.extractfile('WISDM_ar_v1.1/WISDM_ar_v1.1_raw.txt') as raw:
            return window_wisdm(io.TextIOWrapper(raw, encoding='utf-8'), window, stride, max_gap_ns)


def window_motionsense_file(frame, subject, folder, window=128, stride=64,
                            sampling_rate_hz=50, group_offset=0):
    """Window one official MotionSense trial without bridging row-index gaps."""
    if not 0 < stride <= window:
        raise ValueError('Require 0 < stride <= window')
    if not np.isfinite(sampling_rate_hz) or sampling_rate_hz <= 0:
        raise ValueError('sampling_rate_hz must be positive')
    if folder.count('_') != 1:
        raise ValueError(f'Invalid MotionSense folder: {folder}')
    activity, trial_text = folder.rsplit('_', 1)
    if activity not in MOTIONSENSE_TRIALS:
        raise ValueError(f'Unknown MotionSense activity: {activity}')
    if int(trial_text) not in MOTIONSENSE_TRIALS[activity]:
        raise ValueError(f'Unexpected trial for {activity}: {trial_text}')
    if not isinstance(subject, int) or subject < 1:
        raise ValueError('MotionSense subject must be a positive integer')
    missing = {'Unnamed: 0', *MOTIONSENSE_COLUMNS} - set(frame.columns)
    if missing:
        raise ValueError(f'Missing MotionSense columns: {sorted(missing)}')
    indices = frame['Unnamed: 0'].to_numpy()
    values = frame[list(MOTIONSENSE_COLUMNS)].to_numpy(dtype=np.float64)
    if (
        not np.isfinite(indices).all()
        or not np.isfinite(values).all()
        or np.any(indices < 0)
        or np.any(indices != np.floor(indices))
    ):
        raise ValueError('Invalid MotionSense sample rows')
    indices = indices.astype(np.int64)
    if len(indices) < window:
        return dict(
            x=np.empty((0, len(MOTIONSENSE_COLUMNS), window), dtype=np.float32),
            y=np.empty(0, dtype=np.int64),
            subject=np.empty(0, dtype=np.int64),
            ids=np.empty(0, dtype=str),
            groups=np.empty(0, dtype=np.int64),
            starts=np.empty(0, dtype=np.int64),
            time_start=np.empty(0, dtype=np.int64),
            time_end=np.empty(0, dtype=np.int64),
        )
    breaks = np.flatnonzero(np.diff(indices) != 1) + 1
    segments = np.split(np.arange(len(indices)), breaks)
    step_ns = int(round(1e9 / sampling_rate_hz))
    label = MOTIONSENSE_LABELS.index(activity)
    xs, ys, subjects, ids, groups, starts = [], [], [], [], [], []
    time_start, time_end = [], []
    group = group_offset
    for segment in segments:
        for start in range(0, len(segment) - window + 1, stride):
            chosen = segment[start:start+window]
            xs.append(values[chosen].T.astype(np.float32))
            ys.append(label)
            subjects.append(subject)
            ids.append(
                f'{folder}:sub_{subject}:{indices[chosen[0]]}:{indices[chosen[-1]]}')
            groups.append(group)
            starts.append(indices[chosen[0]])
            time_start.append(indices[chosen[0]] * step_ns)
            time_end.append(indices[chosen[-1]] * step_ns)
        group += 1
    if not xs:
        return dict(
            x=np.empty((0, len(MOTIONSENSE_COLUMNS), window), dtype=np.float32),
            y=np.empty(0, dtype=np.int64),
            subject=np.empty(0, dtype=np.int64),
            ids=np.empty(0, dtype=str),
            groups=np.empty(0, dtype=np.int64),
            starts=np.empty(0, dtype=np.int64),
            time_start=np.empty(0, dtype=np.int64),
            time_end=np.empty(0, dtype=np.int64),
        )
    return dict(
        x=np.stack(xs),
        y=np.asarray(ys, dtype=np.int64),
        subject=np.asarray(subjects, dtype=np.int64),
        ids=np.asarray(ids),
        groups=np.asarray(groups, dtype=np.int64),
        starts=np.asarray(starts, dtype=np.int64),
        time_start=np.asarray(time_start, dtype=np.int64),
        time_end=np.asarray(time_end, dtype=np.int64),
    )


def load_motionsense(path, window=128, stride=64):
    """Read official A_DeviceMotion_data.zip and preserve trial provenance."""
    pieces = []
    files = 0
    skipped_files = 0
    with zipfile.ZipFile(path) as archive:
        pattern = re.compile(
            r'^A_DeviceMotion_data/([a-z]+_\d+)/sub_(\d+)\.csv$')
        names = sorted(
            name for name in archive.namelist()
            if pattern.fullmatch(name) and not name.startswith('__MACOSX/'))
        if not names:
            raise ValueError('MotionSense archive contains no official CSV files')
        for name in names:
            match = pattern.fullmatch(name)
            folder, subject_text = match.groups()
            frame = pd.read_csv(io.BytesIO(archive.read(name)))
            piece = window_motionsense_file(
                frame,
                int(subject_text),
                folder,
                window=window,
                stride=stride,
                group_offset=files,
            )
            files += 1
            if not len(piece['y']):
                skipped_files += 1
                continue
            pieces.append(piece)
    if not pieces:
        raise ValueError('MotionSense archive produced no complete windows')
    result = {
        key: np.concatenate([piece[key] for piece in pieces])
        for key in pieces[0]
    }
    files_per_subject = {
        int(subject): int((result['subject'] == subject).sum())
        for subject in np.unique(result['subject'])
    }
    if sorted(files_per_subject) != list(range(1, 25)):
        raise ValueError('MotionSense does not contain subjects 1..24')
    result['parse_report'] = {
        'official_csv_files': files,
        'skipped_files_without_complete_window': skipped_files,
        'windows': int(len(result['y'])),
        'windows_per_subject': {
            str(key): value for key, value in files_per_subject.items()
        },
        'sampling_rate_hz': 50,
        'channels': list(MOTIONSENSE_COLUMNS),
    }
    return result


def split_subjects_final(subjects, seed):
    """Deterministic seven-role subject split with two subjects per calibration role."""
    pool = sorted(np.unique(subjects).tolist())
    if len(pool) < 15:
        raise ValueError('At least fifteen subjects are required')
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(pool).tolist()
    test_count = max(1, round(len(pool) * .2))
    test = sorted(shuffled[:test_count])
    development = shuffled[test_count:]
    if len(development) < 10:
        raise ValueError('Too few development subjects for seven roles')
    held_roles = FINAL_ROLES[1:-1]
    held = {
        role: sorted(development[index * 2:index * 2 + 2])
        for index, role in enumerate(held_roles)
    }
    train = sorted(development[len(held_roles) * 2:])
    result = {
        'train': train,
        **held,
        'test': test,
    }
    if set(result) != set(FINAL_ROLES):
        raise ValueError('Seven-role split is incomplete')
    if sorted(value for group in result.values() for value in group) != pool:
        raise ValueError('Seven-role split is not exhaustive')
    return result


def prepare(config):
    name, source = config['dataset'], config['source']
    path = download(source['url'], source['path'], source['sha256'])
    if name == 'uci_har':
        data = load_uci(path)
    elif name == 'wisdm':
        data = load_wisdm(path, config.get('window', 128), config.get('stride', 64),
                         config.get('max_gap_ns', 150000000))
    elif name == 'motionsense':
        data = load_motionsense(path, config.get('window', 128), config.get('stride', 64))
    elif name == 'pamap2':
        data = load_pamap2(
            path,
            config.get('window', 128),
            config.get('stride', 64),
            config.get('source_sampling_rate_hz', 100),
            config.get('target_sampling_rate_hz', 50),
            config.get('max_gap_seconds', .025),
            config.get('subjects', PAMAP2_SUBJECTS),
            config.get('activity_ids', PAMAP2_ACTIVITY_IDS),
        )
    elif name == 'mhealth':
        data = load_mhealth(
            path,
            config.get('window', 128),
            config.get('stride', 64),
            config.get('sampling_rate_hz', 50),
            config.get('activity_ids', MHEALTH_ACTIVITY_IDS),
        )
    elif name in ('kuhar', 'wisdm2019', 'harth', 'har70plus', 'hhar'):
        from .expanded_data import load_expanded
        data = load_expanded(path, config)
    else:
        raise ValueError(f'Unsupported dataset {name}')
    if config.get('subject_split') is not None:
        split = {role: sorted(int(value) for value in subjects)
                 for role, subjects in config['subject_split'].items()}
        all_subjects = sorted(int(value) for value in np.unique(data['subject']))
        flat = sorted(value for group in split.values() for value in group)
        if (
            set(split) != set(FINAL_ROLES)
            or flat != all_subjects
            or any(not group for group in split.values())
        ):
            raise ValueError('Explicit subject split must be exhaustive and seven-role')
    elif name == 'motionsense':
        split = split_subjects_final(data['subject'], config['seed'])
    else:
        split = split_subjects(data['subject'], config['seed'], data.get('official_test_subjects'))
    roles = np.empty(len(data['y']), dtype='<U12')
    for role, subject_list in split.items():
        roles[np.isin(data['subject'], subject_list)] = role
    audit = audit_windows(data['x'], data['subject'], roles)
    if len(set(data['ids'])) != len(data['ids']):
        raise ValueError('Duplicate source window IDs')
    mean, scale = fit_normalizer(data['x'], roles == 'train')
    out = Path(config['output'])
    out.mkdir(parents=True, exist_ok=True)
    arrays = {k: data[k] for k in ('x', 'y', 'subject', 'ids', 'groups', 'starts',
                                 'time_start', 'time_end') if k in data}
    arrays.update(role=roles, mean=mean, scale=scale)
    np.savez_compressed(out / 'windows.npz', **arrays)
    manifest = dict(dataset=name, seed=config['seed'], config=config,
                    source_sha256=sha256(path), artifact_sha256=sha256(out / 'windows.npz'),
                    shape=list(data['x'].shape), subject_split=split, audit=audit,
                    normalization_fit='train only', parse_report=data.get('parse_report'),
                    counts={r: int((roles == r).sum()) for r in split},
                    class_counts={r: np.bincount(data['y'][roles == r], minlength=config.get('classes', 6)).tolist()
                                  for r in split},
                    formal_iid_guarantee=False)
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    return manifest
