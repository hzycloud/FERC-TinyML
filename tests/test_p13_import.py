from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from ferc_tinyml.data.new_session_import import (
    import_capture_csv,
    load_capture_csv,
    validate_new_sessions,
    window_capture,
)


def synthetic_capture(seconds=4, subject='new-01', session='session-a'):
    samples = seconds * 50
    timestamps = np.arange(samples, dtype=np.int64) * 20_000
    values = np.column_stack([
        np.linspace(-1, 1, samples) + offset
        for offset in range(6)
    ])
    return pd.DataFrame({
        'timestamp_us': timestamps,
        'subject_id': subject,
        'session_id': session,
        'activity': 'walking',
        **{
            name: values[:, index]
            for index, name in enumerate(('ax', 'ay', 'az', 'gx', 'gy', 'gz'))
        },
    })


def test_new_session_validation_rejects_exposed_session():
    frame = synthetic_capture()
    with pytest.raises(ValueError, match='session'):
        validate_new_sessions(
            frame,
            exposed_subjects={'old-01'},
            exposed_sessions={'session-a'},
        )
    validated = validate_new_sessions(
        frame,
        exposed_subjects={'old-01'},
        exposed_sessions={'session-b'},
    )
    assert validated['subjects'] == ['new-01']
    assert validated['sessions'] == ['session-a']


def test_capture_validation_rejects_nonmonotone_timestamps():
    frame = synthetic_capture()
    frame.loc[10, 'timestamp_us'] = frame.loc[9, 'timestamp_us']
    with pytest.raises(ValueError, match='timestamp'):
        load_capture_csv(
            frame,
            sampling_rate_hz=50,
            class_map={'walking': 0},
        )


def test_window_capture_uses_fixed_window_stride_and_ids():
    frame = load_capture_csv(
        synthetic_capture(seconds=4),
        sampling_rate_hz=50,
        class_map={'walking': 0},
    )
    windows = window_capture(frame, window=128, stride=64)
    assert windows['x'].shape == (2, 6, 128)
    assert windows['y'].tolist() == [0, 0]
    assert len(set(windows['ids'])) == 2
    assert windows['role'].tolist() == ['final_test', 'final_test']


def test_import_requires_consent_and_refuses_overwrite(tmp_path):
    source = tmp_path / 'capture.csv'
    synthetic_capture().to_csv(source, index=False)
    output = tmp_path / 'prepared'
    with pytest.raises(ValueError, match='consent'):
        import_capture_csv(
            source,
            output,
            channel_columns=('ax', 'ay', 'az', 'gx', 'gy', 'gz'),
            sampling_rate_hz=50,
            class_map={'walking': 0},
            exposed_subjects={'old-01'},
            exposed_sessions={'old-session'},
            normalizer_mean=np.zeros(6),
            normalizer_scale=np.ones(6),
            consent_reference='',
        )
    manifest = import_capture_csv(
        source,
        output,
        channel_columns=('ax', 'ay', 'az', 'gx', 'gy', 'gz'),
        sampling_rate_hz=50,
        class_map={'walking': 0},
        exposed_subjects={'old-01'},
        exposed_sessions={'old-session'},
        normalizer_mean=np.zeros(6),
        normalizer_scale=np.ones(6),
        consent_reference='ethics-approval-01',
    )
    assert manifest['status'] == 'DATA_COLLECTION_IMPORTED_NOT_EVALUATED'
    assert manifest['windows'] == 2
    with pytest.raises(FileExistsError):
        import_capture_csv(
            source,
            output,
            channel_columns=('ax', 'ay', 'az', 'gx', 'gy', 'gz'),
            sampling_rate_hz=50,
            class_map={'walking': 0},
            exposed_subjects={'old-01'},
            exposed_sessions={'old-session'},
            normalizer_mean=np.zeros(6),
            normalizer_scale=np.ones(6),
            consent_reference='ethics-approval-01',
        )


def test_one_shot_final_entry_refuses_missing_cohort(tmp_path):
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [
            sys.executable,
            str(root / 'scripts/run_p13_final_test.py'),
            '--prepared',
            str(tmp_path / 'missing'),
            '--output',
            str(tmp_path / 'result'),
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert 'manifest.json' in result.stderr
