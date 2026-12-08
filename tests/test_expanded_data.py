"""Catch windows that bridge a bad row, activity boundary or sensor gap."""
import io
import zipfile

import numpy as np
import pytest

from ferc_tinyml import data


def test_sensor_windows_break_at_invalid_rows_gaps_and_class_changes():
    from ferc_tinyml.expanded_data import window_sensor_rows

    values = np.arange(36, dtype=float).reshape(12, 3)
    values[4] = np.nan
    times = np.arange(12, dtype=np.int64) * 20_000_000
    times[9:] += 200_000_000
    result = window_sensor_rows(values, np.array([1]*8 + [2]*4), times,
                                501, 'fixture', {1: 0, 2: 1},
                                window=3, stride=2, max_gap_ns=30_000_000)
    assert result['x'].shape == (3, 3, 3)
    assert result['starts'].tolist() == [0, 5, 9]
    assert result['y'].tolist() == [0, 0, 1]
    assert result['subject'].tolist() == [501, 501, 501]
    assert result['time_start'].tolist() == [0, 100_000_000, 380_000_000]


def test_sensor_resampling_preserves_physical_duration_and_recording_identity():
    from ferc_tinyml.expanded_data import window_sensor_rows

    times = 1_700_000_000_000_000_000 + np.arange(9, dtype=np.int64)*10_000_000
    values = np.repeat(np.arange(9, dtype=float)[:, None], 3, axis=1)
    result = window_sensor_rows(values, np.zeros(9, int), times,
                                1001, 'one.csv', {0: 0}, window=3, stride=2,
                                max_gap_ns=25_000_000, resample_hz=50)
    np.testing.assert_array_equal(result['x'][0, 0], [0, 2, 4])
    np.testing.assert_array_equal(result['x'][1, 0], [4, 6, 8])
    assert result['time_end'][1] - result['time_start'][1] == 40_000_000
    assert result['starts'].tolist() == [0, 4]
    assert len(set(result['ids'])) == 2


def test_kuhar_keeps_subjects_from_filenames_and_uses_seconds_not_description_ms(tmp_path):
    from ferc_tinyml.expanded_data import load_expanded

    archive = tmp_path / 'ku.zip'
    rows = np.column_stack((np.arange(260)*.01,
                           np.arange(260), np.ones((260, 2)),
                           np.arange(260)*.01, np.ones((260, 3))))
    text = io.StringIO()
    np.savetxt(text, rows, delimiter=',')
    with zipfile.ZipFile(archive, 'w') as z:
        z.writestr('0.Stand/1001_A_1.csv', text.getvalue())
        z.writestr('1.Sit/1002_A_2.csv', text.getvalue())
        z.writestr('11.Walk/1002_L_5.csv', '\n'.join(['0,0,0,0,0,1,2,3']*260))
    result = load_expanded(archive, {'dataset': 'kuhar', 'window': 128, 'stride': 64})
    assert result['subject'].tolist() == [1001, 1002]
    assert result['y'].tolist() == [0, 1]
    assert result['x'].shape == (2, 3, 128)
    assert result['groups'].tolist() == [0, 1]
    assert result['time_end'][0] - result['time_start'][0] == 2_540_000_000
    assert any(f.get('excluded_reason') == 'acceleration_clock_and_signal_all_zero'
               for f in result['parse_report']['files'])


def test_harth_does_not_merge_repeated_labels_across_an_excluded_activity(tmp_path):
    from ferc_tinyml.expanded_data import load_expanded

    import pandas as pd
    frame = pd.DataFrame({'timestamp': pd.date_range('2020-01-01', periods=9, freq='20ms'),
                          **{name: np.arange(9) for name in
                             ('back_x', 'back_y', 'back_z', 'thigh_x', 'thigh_y', 'thigh_z')},
                          'label': [1]*4 + [8] + [1]*4})
    archive = tmp_path / 'har.zip'
    with zipfile.ZipFile(archive, 'w') as z:
        z.writestr('repo/harth/S006.csv', frame.to_csv(index=False))
    result = load_expanded(archive, {'dataset': 'harth', 'window': 4, 'stride': 2})
    assert result['starts'].tolist() == [0, 5]
    assert result['subject'].tolist() == [6, 6]
    assert result['x'].shape == (2, 6, 4)


def test_wisdm2019_preserves_user_field_and_strips_accel_delimiter(tmp_path):
    from ferc_tinyml.expanded_data import load_expanded

    rows = [
        f'{1601},A,{i*50_000_000},{i},{i+1},{i+2};'
        for i in range(6)
    ]
    archive = tmp_path / 'wisdm2019.zip'
    with zipfile.ZipFile(archive, 'w') as z:
        z.writestr(
            'wisdm-dataset/raw/phone/accel/data_1601_accel_phone.txt',
            '\n'.join(rows) + '\n',
        )
    result = load_expanded(
        archive, {'dataset': 'wisdm2019', 'window': 4, 'stride': 2})
    assert result['x'].shape == (2, 3, 4)
    assert result['y'].tolist() == [0, 0]
    assert result['subject'].tolist() == [1601, 1601]
    np.testing.assert_array_equal(result['x'][0, :, 0], [0, 1, 2])
    assert result['groups'].tolist() == [0, 0]


def test_hhar_accepts_single_official_phone_accelerometer_csv(tmp_path):
    from ferc_tinyml.expanded_data import load_expanded

    rows = [
        'Index,Creation_Time,x,y,z,User,Model,Device,gt',
        '0,1000000000,1,2,3,a,nexus4,nexus4_1,bike',
        '1,1040000000,3,4,5,a,nexus4,nexus4_1,bike',
        '2,1020000000,2,3,4,a,nexus4,nexus4_1,bike',
        '3,1060000000,4,5,6,a,nexus4,nexus4_1,bike',
        '4,2020000000,5,6,7,b,nexus4,nexus4_1,bike',
        '5,20000000000,9,9,9,a,nexus4,nexus4_1,sit',
    ]
    archive = tmp_path / 'hhar.zip'
    with zipfile.ZipFile(archive, 'w') as z:
        z.writestr('Phones_accelerometer.csv', '\n'.join(rows) + '\n')
    result = load_expanded(
        archive, {'dataset': 'hhar', 'window': 4, 'stride': 2})
    assert result['x'].shape == (1, 3, 4)
    assert result['y'].tolist() == [0]
    assert result['subject'].tolist() == [1]
    np.testing.assert_array_equal(result['x'][0, :3, 0], [1, 2, 3])
    assert result['parse_report']['files'][0]['device'] == 'nexus4_1'


def test_frozen_subject_split_is_disjoint_and_does_not_depend_on_signals():
    from ferc_tinyml.expanded_data import expansion_roles

    roles = expansion_roles(np.arange(18)+501)
    assert set(roles) == set(data.FINAL_ROLES)
    assert len(roles['train']) == 9
    assert len(roles['test']) == 4
    assert sorted(s for group in roles.values() for s in group) == list(range(501, 519))
    assert roles == expansion_roles(np.arange(18)[::-1]+501)
    for fold in range(3):
        small = expansion_roles(np.arange(1, 10), hhar_fold=fold)
        assert small['test'] == [1+3*fold]
        assert len(small['train']) == 3
        assert len({s for group in small.values() for s in group}) == 9
