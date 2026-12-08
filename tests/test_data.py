import io
import zipfile

import numpy as np
import pandas as pd
import pytest

from ferc_tinyml.data import (
    MOTIONSENSE_COLUMNS, SIGNALS, audit_windows, fit_normalizer, load_motionsense,
    load_uci, split_subjects, split_subjects_final, verify_file,
    window_mhealth_frame, window_motionsense_file, window_pamap2_frame,
    window_wisdm,
)


def test_subject_split_reproducible_and_isolated():
    subjects = np.repeat(np.arange(1, 31), 2)
    official_test = [2, 4, 9, 10, 12, 13, 18, 20, 24]
    a = split_subjects(subjects, 42, official_test)
    assert a == split_subjects(subjects, 42, official_test)
    assert a != split_subjects(subjects, 43, official_test)
    assert sorted(map(len, a.values())) == [3, 3, 3, 9, 12]
    assert a['test'] == official_test
    assert sorted(s for group in a.values() for s in group) == list(range(1, 31))


def test_split_rejects_invalid_subject_pool():
    with pytest.raises(ValueError):
        split_subjects(np.arange(4), 42, [])
    with pytest.raises(ValueError):
        split_subjects(np.arange(30), 42, [100])


def test_train_only_normalizer():
    x = np.array([[[1., 3.]], [[5., 7.]], [[1000., 1000.]]], dtype=np.float32)
    mean, scale = fit_normalizer(x, np.array([True, True, False]))
    assert mean.item() == 4.
    np.testing.assert_allclose(scale, np.sqrt(5.))
    with pytest.raises(ValueError):
        fit_normalizer(x, np.zeros(3, bool))


def test_overlap_audit_detects_partial_cross_split_window():
    a = np.arange(16, dtype=np.float32).reshape(1, 2, 8)
    b = np.concatenate([a[:, :, 4:], a[:, :, :4] + 100], axis=2)
    x = np.concatenate([a, b])
    with pytest.raises(ValueError, match='overlap'):
        audit_windows(x, np.array([1, 2]), np.array(['train', 'test']), block=4)
    # Overlap within one subject/split is expected and must not be called leakage.
    report = audit_windows(x, np.array([1, 1]), np.array(['train', 'train']), block=4)
    assert report['cross_split_block_matches'] == 0


def test_overlap_audit_rejects_same_subject_and_duplicates():
    x = np.arange(16, dtype=np.float32).reshape(2, 1, 8)
    with pytest.raises(ValueError, match='subject'):
        audit_windows(x, np.array([1, 1]), np.array(['train', 'test']), block=4)
    with pytest.raises(ValueError, match='overlap'):
        audit_windows(np.repeat(x[:1], 2, axis=0), np.array([1, 2]),
                      np.array(['train', 'test']), block=4)
    x[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match='finite'):
        audit_windows(x, np.array([1, 2]), np.array(['train', 'test']))


def test_uci_reads_inertial_signals_not_features(tmp_path):
    path = tmp_path / 'uci.zip'
    with zipfile.ZipFile(path, 'w') as z:
        for part, subject in [('train', 1), ('test', 2)]:
            prefix = f'UCI HAR Dataset/{part}/'
            z.writestr(prefix + f'subject_{part}.txt', f'{subject}\n')
            z.writestr(prefix + f'y_{part}.txt', '1\n')
            for i, signal in enumerate(SIGNALS):
                z.writestr(prefix + f'Inertial Signals/{signal}_{part}.txt',
                           ' '.join([str(i)] * 128) + '\n')
    data = load_uci(path)
    assert data['x'].shape == (2, 9, 128)
    assert data['x'].dtype == np.float32
    assert data['y'].tolist() == [0, 0]
    assert data['official_test_subjects'] == [2]
    assert len(set(data['ids'])) == 2
    with pytest.raises(ValueError, match='SHA256'):
        verify_file(path, '0' * 64)


def test_wisdm_windows_do_not_bridge_gaps_or_activity_changes():
    # window=4, stride=2; timestamp reset splits the recording.
    text = ''.join(f'1,Walking,{(i+1) * 50000000},1,2,3;\n' for i in range(6))
    text += 'invalid;\n'
    text += ''.join(f'1,Walking,{(i+1) * 50000000},4,5,6;\n' for i in range(4))
    text += ''.join(f'1,Sitting,{(i+1) * 50000000},7,8,9;\n' for i in range(4))
    data = window_wisdm(io.StringIO(text), window=4, stride=2)
    assert data['x'].shape == (4, 3, 4)
    assert len(set(data['groups'])) == 3
    assert data['parse_report']['malformed_records'] == 1
    assert data['y'].tolist() == [0, 0, 0, 4]


def test_wisdm_trailing_delimiter_and_timestamp_provenance():
    text = ''.join(f'21,Walking,{(i+1)*50000000},1,2,3,;\n' for i in range(4))
    data = window_wisdm(io.StringIO(text), window=4, stride=2)
    assert data['x'].shape == (1, 3, 4)
    assert data['parse_report']['malformed_records'] == 0
    assert data['time_start'].tolist() == [50000000]
    assert data['time_end'].tolist() == [200000000]


def test_wisdm_large_gap_breaks_windows():
    text = ''.join(f'1,Walking,{t},1,2,3;\n'
                   for t in [1, 50000001, 100000001, 999000000, 1049000000, 1099000000])
    with pytest.raises(ValueError, match='No complete'):
        window_wisdm(io.StringIO(text), window=4, stride=2)


def test_mhealth_windows_drop_null_rows_and_do_not_bridge_activities():
    frame = pd.DataFrame(np.zeros((12, 24), dtype=float))
    frame.iloc[:, list((0, 1, 2, 5, 6, 7, 14, 15, 16))] = np.arange(
        12, dtype=float)[:, None]
    frame.iloc[:, 23] = [1, 1, 1, 1, 0, 0, 2, 2, 2, 2, 2, 2]
    data = window_mhealth_frame(
        frame, subject=7, source='subject7.log', window=4, stride=2)
    assert data['x'].shape == (3, 9, 4)
    assert data['y'].tolist() == [0, 1, 1]
    assert data['subject'].tolist() == [7, 7, 7]
    assert len(set(data['groups'])) == 2
    assert data['time_start'].tolist() == [0, 120_000_000, 160_000_000]


def test_pamap2_resamples_100hz_to_50hz_before_windowing():
    frame = pd.DataFrame(np.zeros((101, 54), dtype=float))
    frame.iloc[:, 0] = np.arange(101, dtype=float) / 100.
    frame.iloc[:, 1] = 1
    for column in (4, 5, 6, 21, 22, 23, 38, 39, 40):
        frame.iloc[:, column] = np.arange(101, dtype=float) + column
    data = window_pamap2_frame(
        frame,
        subject=101,
        source='subject101.dat',
        window=32,
        stride=16,
        max_gap_seconds=.025,
    )
    assert data['x'].shape == (2, 9, 32)
    assert data['y'].tolist() == [0, 0]
    assert data['subject'].tolist() == [101, 101]
    assert data['time_start'].tolist() == [0, 320_000_000]
    assert data['time_end'].tolist() == [620_000_000, 940_000_000]


def motionsense_frame(indices):
    frame = pd.DataFrame(
        np.arange(len(indices) * len(MOTIONSENSE_COLUMNS), dtype=float).reshape(
            len(indices), len(MOTIONSENSE_COLUMNS)),
        columns=MOTIONSENSE_COLUMNS,
    )
    frame.insert(0, 'Unnamed: 0', indices)
    return frame


def test_motionsense_windowing_selects_nine_motion_channels_and_breaks_gaps():
    frame = motionsense_frame([0, 1, 3, 4, 5, 6])
    data = window_motionsense_file(
        frame, subject=3, folder='wlk_7', window=4, stride=2, group_offset=5)
    assert data['x'].shape == (1, 9, 4)
    assert data['y'].tolist() == [2]
    assert data['subject'].tolist() == [3]
    assert data['groups'].tolist() == [6]
    assert data['time_start'].tolist() == [60_000_000]
    assert data['ids'].tolist() == ['wlk_7:sub_3:3:6']


def test_motionsense_loader_requires_all_24_subjects(tmp_path):
    path = tmp_path / 'motionsense.zip'
    with zipfile.ZipFile(path, 'w') as archive:
        for subject in range(1, 25):
            buffer = io.StringIO()
            motionsense_frame(list(range(5))).to_csv(buffer, index=False)
            archive.writestr(
                f'A_DeviceMotion_data/wlk_7/sub_{subject}.csv',
                buffer.getvalue(),
            )
    data = load_motionsense(path, window=4, stride=2)
    assert data['x'].shape == (24, 9, 4)
    assert set(data['subject']) == set(range(1, 25))
    assert data['parse_report']['official_csv_files'] == 24
    assert data['parse_report']['channels'] == list(MOTIONSENSE_COLUMNS)


def test_motionsense_seven_role_split_is_deterministic_and_exhaustive():
    subjects = np.repeat(np.arange(1, 25), 2)
    first = split_subjects_final(subjects, 42)
    second = split_subjects_final(subjects, 42)
    assert first == second
    assert sorted(map(len, first.values())) == [2, 2, 2, 2, 2, 5, 9]
    assert sorted(v for group in first.values() for v in group) == list(range(1, 25))
    assert set(first) == {
        'train', 'router_fit', 'pilot', 'model_select', 'cp_cal',
        'cic_cal', 'test',
    }
