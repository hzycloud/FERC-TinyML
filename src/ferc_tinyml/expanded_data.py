"""Predeclared acceleration tasks for five independent-cohort extensions.

Phone tasks use acceleration only to avoid inventing synchronization of the
separate gyro clocks. Different datasets are not matched sensor benchmarks.
"""
import io
import re
import zipfile

import numpy as np
import pandas as pd

from .data import FINAL_ROLES, _empty_window_set


TASKS = {
    'kuhar': dict(codes=[0, 1, 11, 14, 15, 16],
                  labels=['standing', 'sitting', 'walking', 'running', 'upstairs', 'downstairs'],
                  channels=['acc_x', 'acc_y', 'acc_z'], hz=50),
    'wisdm2019': dict(codes=list('ABCDE'),
                      labels=['walking', 'jogging', 'stairs', 'sitting', 'standing'],
                      channels=['phone_acc_x', 'phone_acc_y', 'phone_acc_z'], hz=20),
    'harth': dict(codes=[1, 2, 4, 5, 6, 7],
                  labels=['walking', 'running', 'upstairs', 'downstairs', 'standing', 'sitting'],
                  channels=['back_x', 'back_y', 'back_z', 'thigh_x', 'thigh_y', 'thigh_z'], hz=50),
    'har70plus': dict(codes=[1, 3, 4, 5, 6, 7, 8],
                      labels=['walking', 'shuffling', 'upstairs', 'downstairs', 'standing', 'sitting', 'lying'],
                      channels=['back_x', 'back_y', 'back_z', 'thigh_x', 'thigh_y', 'thigh_z'], hz=50),
    'hhar': dict(codes=['bike', 'sit', 'stand', 'walk', 'stairsup', 'stairsdown'],
                 labels=['biking', 'sitting', 'standing', 'walking', 'upstairs', 'downstairs'],
                 channels=['nexus4_1_acc_x', 'nexus4_1_acc_y', 'nexus4_1_acc_z'], hz=50),
}


def expansion_roles(subjects, hhar_fold=None):
    """Freeze roles from IDs only, without inspecting labels or model outcomes."""
    pool = sorted(int(s) for s in np.unique(subjects))
    if hhar_fold is not None:
        if len(pool) != 9 or hhar_fold not in (0, 1, 2):
            raise ValueError('HHAR requires nine subjects and fold 0, 1 or 2')
        order = np.roll(pool, -3*hhar_fold).tolist()
        test_count, held = 1, 1
    else:
        if len(pool) < 15:
            raise ValueError('Use an explicitly declared small-cohort protocol')
        order = np.random.default_rng(20261113).permutation(pool).tolist()
        test_count, held = round(len(pool)*.2), max(1, len(pool)//12)
    result = {'test': sorted(order[:test_count])}
    position = test_count
    for role in FINAL_ROLES[1:-1]:
        result[role] = sorted(order[position:position+held])
        position += held
    result['train'] = sorted(order[position:])
    if not result['train']:
        raise ValueError('No training subjects')
    return {role: result[role] for role in FINAL_ROLES}


def window_sensor_rows(values, labels, timestamps_ns, subject, source, label_map,
                       window=128, stride=64, max_gap_ns=30_000_000,
                       resample_hz=None):
    """Split before interpolation/windowing; never bridge invalid/excluded rows."""
    values = np.asarray(values, dtype=np.float64)
    labels = np.asarray(labels)
    times = np.asarray(timestamps_ns, dtype=np.int64)
    if (values.ndim != 2 or len(values) != len(labels) or len(times) != len(labels)
            or not 0 < stride <= window or max_gap_ns <= 0):
        raise ValueError('Invalid sensor dimensions/window/gap')
    if resample_hz is not None and (not np.isfinite(resample_hz) or resample_hz <= 0):
        raise ValueError('Invalid resampling frequency')
    mapped = np.array([label_map.get(v, -1) for v in labels], dtype=np.int64)
    finite = np.isfinite(values).all(axis=1)
    mapped[~finite] = -1
    if not len(labels):
        return _empty_window_set(values.shape[1], window)
    breaks = np.ones(len(labels), bool)
    dt = np.diff(times)
    breaks[1:] = ((mapped[1:] != mapped[:-1]) | (mapped[1:] < 0)
                   | (mapped[:-1] < 0) | (dt <= 0) | (dt > max_gap_ns))
    segments = np.split(np.arange(len(labels)), np.flatnonzero(breaks)[1:])
    rows = []
    for group, segment in enumerate(segments):
        if mapped[segment[0]] < 0:
            continue
        signal, clock = values[segment], times[segment]
        if resample_hz is not None:
            # Subtract int64 origin BEFORE converting to float; absolute epoch
            # nanoseconds cannot be represented exactly by float64.
            relative = clock - clock[0]
            step = int(round(1e9/resample_hz))
            grid = np.arange(0, relative[-1]+1, step, dtype=np.int64)
            signal = np.stack([np.interp(grid, relative, signal[:, c])
                               for c in range(signal.shape[1])], axis=1)
            clock = clock[0] + grid
        for start in range(0, len(signal)-window+1, stride):
            end = start+window-1
            rows.append((signal[start:start+window].T.astype(np.float32),
                         int(mapped[segment[0]]), int(subject),
                         f'{source}:segment{group}:sample{start}:t{int(clock[start])}',
                         group, int(segment[np.searchsorted(times[segment], clock[start], side='right')-1]),
                         int(clock[start]), int(clock[end])))
    if not rows:
        return _empty_window_set(values.shape[1], window)
    keys = ('x', 'y', 'subject', 'ids', 'groups', 'starts', 'time_start', 'time_end')
    columns = list(zip(*rows))
    return {key: np.stack(column) if key == 'x' else np.asarray(column)
            for key, column in zip(keys, columns)}


def _combine(pieces, files, dataset):
    pieces = [p for p in pieces if len(p['y'])]
    if not pieces:
        raise ValueError(f'No complete {dataset} windows')
    offset = 0
    for piece in pieces:
        groups, inverse = np.unique(piece['groups'], return_inverse=True)
        piece['groups'] = inverse + offset
        offset += len(groups)
    result = {key: np.concatenate([p[key] for p in pieces]) for key in pieces[0]}
    result['parse_report'] = dict(task=TASKS[dataset], files=files,
                                  windows=len(result['y']), acceleration_only=True,
                                  subject_identity='recording filename/official user field')
    return result


def _archive_payload(path, dataset):
    """Support UCI's outer wrappers; do not unpack unrelated content to disk."""
    outer = zipfile.ZipFile(path)
    nested = [n for n in outer.namelist()
              if n.lower().endswith('.zip') and (
                  dataset == 'wisdm2019' and 'wisdm-dataset' in n.lower()
                  or dataset == 'hhar' and 'activity recognition' in n.lower())]
    if nested:
        payload = io.BytesIO(outer.read(nested[0]))
        outer.close()
        return zipfile.ZipFile(payload)
    return outer


def load_expanded(path, config):
    dataset = config['dataset']
    task = TASKS[dataset]
    mapping = {v: i for i, v in enumerate(task['codes'])}
    kwargs = dict(window=config.get('window', 128), stride=config.get('stride', 64))
    pieces, files = [], []
    with _archive_payload(path, dataset) as archive:
        if dataset == 'kuhar':
            for name in sorted(archive.namelist()):
                match = re.fullmatch(r'(\d+)\.[^/]+/(\d+)_.*\.csv', name)
                if not match or int(match[1]) not in mapping:
                    continue
                label, subject = int(match[1]), int(match[2])
                with archive.open(name) as stream:
                    frame = pd.read_csv(stream, header=None)
                # The v5 trimmed release actually contains .010 time increments
                # (seconds), despite the legacy description saying milliseconds.
                clock = frame.iloc[:, 0].to_numpy(dtype=float)
                if np.all(clock == 0) and np.all(frame.iloc[:, 1:4].to_numpy() == 0):
                    files.append(dict(source=name, subject=subject, windows=0,
                                      excluded_reason='acceleration_clock_and_signal_all_zero'))
                    continue
                positive = np.diff(clock)
                positive = positive[positive > 0]
                if not len(positive) or not .009 < np.median(positive) < .011:
                    raise ValueError(f'KU-HAR clock is not 100 Hz seconds: {name}')
                piece = window_sensor_rows(
                    frame.iloc[:, 1:4].to_numpy(), np.full(len(frame), label),
                    np.rint(clock*1e9).astype(np.int64), subject, name, mapping,
                    max_gap_ns=25_000_000, resample_hz=50, **kwargs)
                pieces.append(piece)
                files.append(dict(source=name, subject=subject, windows=len(piece['y'])))
        elif dataset in ('harth', 'har70plus'):
            folder = 'harth' if dataset == 'harth' else 'har70plus'
            pattern = re.compile(r'(?:.*/)?'+folder+r'/(?:S)?(\d+)\.csv')
            for name in sorted(archive.namelist()):
                match = pattern.fullmatch(name)
                if not match:
                    continue
                subject = int(match[1])
                with archive.open(name) as stream:
                    frame = pd.read_csv(stream)
                clock = pd.to_datetime(frame['timestamp'], format='mixed').astype('datetime64[ns]').to_numpy(dtype=np.int64)
                piece = window_sensor_rows(
                    frame[task['channels']].to_numpy(), frame['label'].to_numpy(),
                    clock, subject, name, mapping, max_gap_ns=30_000_000, **kwargs)
                pieces.append(piece)
                files.append(dict(source=name, subject=subject, windows=len(piece['y'])))
        elif dataset == 'wisdm2019':
            for name in sorted(archive.namelist()):
                match = re.search(r'(?:^|/)raw/phone/accel/data_(\d+)_accel_phone\.txt$', name)
                if not match:
                    continue
                subject = int(match[1])
                with archive.open(name) as stream:
                    frame = pd.read_csv(stream, header=None, names=['subject', 'label', 'time', 'x', 'y', 'z'],
                                        dtype={'subject': int, 'time': np.int64})
                if not (frame['subject'] == subject).all():
                    raise ValueError('WISDM filename and subject fields disagree')
                frame['z'] = pd.to_numeric(frame['z'].astype(str).str.rstrip(';'), errors='coerce')
                piece = window_sensor_rows(frame[['x', 'y', 'z']].to_numpy(),
                                            frame['label'].to_numpy(), frame['time'].to_numpy(),
                                            subject, name, mapping, max_gap_ns=150_000_000, **kwargs)
                pieces.append(piece)
                files.append(dict(source=name, subject=subject, windows=len(piece['y'])))
        elif dataset == 'hhar':
            names = [n for n in archive.namelist() if n.endswith('Phones_accelerometer.csv')]
            if len(names) != 1:
                raise ValueError('HHAR requires one official Phones_accelerometer.csv')
            chosen = []
            with archive.open(names[0]) as stream:
                for chunk in pd.read_csv(stream, chunksize=200_000, usecols=['Creation_Time', 'x', 'y', 'z', 'User', 'Device', 'gt']):
                    chosen.append(chunk[chunk['Device'] == 'nexus4_1'].copy())
            frame = pd.concat(chosen, ignore_index=True)
            for user, subject_frame in frame.groupby('User', sort=True):
                if str(user) not in 'abcdefghi' or len(str(user)) != 1:
                    raise ValueError(f'Unknown HHAR user {user}')
                subject = ord(str(user))-ord('a')+1
                subject_frame = subject_frame.sort_values(
                    'Creation_Time', kind='stable')
                piece = window_sensor_rows(
                    subject_frame[['x', 'y', 'z']].to_numpy(),
                    subject_frame['gt'].astype(str).str.strip().str.lower().to_numpy(),
                    subject_frame['Creation_Time'].to_numpy(dtype=np.int64),
                    subject, f'{names[0]}:nexus4_1:user{user}', mapping,
                    max_gap_ns=100_000_000, resample_hz=50, **kwargs)
                pieces.append(piece)
                files.append(dict(source=names[0], subject=subject, user=str(user),
                                  device='nexus4_1', windows=len(piece['y'])))
    return _combine(pieces, files, dataset)
