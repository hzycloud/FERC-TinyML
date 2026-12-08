"""Synthetic closure fixtures do not claim that a device experiment ran."""
from copy import deepcopy
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import seal_p15


def _records():
    methods = ['B0', 'B1', 'B2', 'P-old', 'Full', 'P15-Control',
               'P15-A', 'P15-B', 'P15-C', 'P15-Final']
    return (
        dict(policy_candidates=120, fitted_weight_sets=20),
        dict(status='COMPLETED_EXPLORATORY_SOFTWARE', rows=[dict(seed=s, method=m) for s in range(42, 47) for m in methods]),
        dict(status='PASS_REAL_MCU_REPLAY_ANALYZED', test_count=4698, parity=dict(status='PASS'), methods=[dict(method=m) for m in methods]),
        dict(status='PASS_REAL_MCU_REPLAY', flash_restored_byte_exact=True, captures=[dict(count=8)] * 587 + [dict(count=2)]),
        dict(status='PASS_INDEPENDENT_PYTHON_Q15_AND_HISTORY', history_changed=[], history_files=1804),
    )


def test_finite_completed_records_can_close_without_independent_data():
    assert seal_p15.validate_completion(*_records()) == 'FINITE_P15_EXECUTION_COMPLETE'


@pytest.mark.parametrize('which,key,value', [
    (0, 'policy_candidates', 121),
    (2, 'parity', dict(status='FAIL')),
    (3, 'flash_restored_byte_exact', False),
    (4, 'history_changed', ['reports/P13_Final_Report.md']),
])
def test_expansion_parity_restore_or_history_failure_blocks_seal(which, key, value):
    records = deepcopy(_records())
    records[which][key] = value
    with pytest.raises(ValueError):
        seal_p15.validate_completion(*records)


def test_partial_replay_cannot_close_even_with_pass_label():
    records = deepcopy(_records())
    records[3]['captures'] = records[3]['captures'][:21]
    with pytest.raises(ValueError):
        seal_p15.validate_completion(*records)


@pytest.mark.parametrize('section', ['software', 'device'])
def test_unknown_or_duplicate_methods_cannot_satisfy_roster_count(section):
    records = deepcopy(_records())
    if section == 'software':
        records[1]['rows'][0]['method'] = records[1]['rows'][1]['method']
    else:
        records[2]['methods'][0]['method'] = 'UNREGISTERED'
    with pytest.raises(ValueError):
        seal_p15.validate_completion(*records)


def test_parameter_bytes_cannot_be_rehashed_into_a_new_seal(tmp_path):
    path = tmp_path / 'parameters.bin'
    path.write_bytes(b'abd')
    frozen_abc_sha = 'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad'
    with pytest.raises(ValueError, match='binding'):
        seal_p15.verify_digests([(path, frozen_abc_sha)])


def test_unchanged_frozen_bytes_satisfy_digest_binding(tmp_path):
    path = tmp_path / 'parameters.bin'
    path.write_bytes(b'abc')
    frozen_abc_sha = 'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad'
    assert seal_p15.verify_digests([(path, frozen_abc_sha)]) is None
