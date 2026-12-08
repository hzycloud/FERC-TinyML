import importlib.util
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]


def study():
    sys.path.insert(0, str(ROOT/'scripts'))
    spec = importlib.util.spec_from_file_location('p14_study', ROOT/'scripts/p14_study.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def roster():
    return [dict(row=str(i), id=f'window-{i}', label=str(i % 6)) for i in range(258)]


def test_canonical_inputs_ignore_labels_and_preserve_original_numeric_order():
    source = b''.join(bytes([i % 256])*1152 for i in range(258))
    selected, ids = study().select_inputs(source, roster())
    assert selected == source[:294912]
    assert ids[0] == dict(row=0, id='window-0')
    assert ids[-1] == dict(row=255, id='window-255')
    changed = [{**r, 'label': 'never-read'} for r in roster()]
    assert study().select_inputs(source, changed) == (selected, ids)


@pytest.mark.parametrize('fault', ['short', 'duplicate', 'row_order'])
def test_reject_ambiguous_or_incomplete_canonical_selection(fault):
    rows, source = roster(), bytes(258*1152)
    if fault == 'short': source = source[:-1]
    if fault == 'duplicate': rows[1]['id'] = rows[0]['id']
    if fault == 'row_order': rows[1]['row'] = '2'
    with pytest.raises(ValueError):
        study().select_inputs(source, rows)


def test_latin_schedule_has_every_mode_once_in_each_position_and_block():
    plan = study().measurement_schedule(142)
    assert len(plan) == 800
    assert plan == study().measurement_schedule(142)
    assert len({(p['block'], p['mode'], p['chunk']) for p in plan}) == 800
    for block in range(5):
        assert len({p['mode'] for p in plan if p['block'] == block}) == 5
    for position in range(5):
        assert len({p['mode'] for p in plan if p['position'] == position}) == 5
    assert [p['chunk'] for p in plan[:32]] == list(range(32))


def observations():
    return dict(clock_hz=72000000, elapsed_cycles=72000000, calls=2,
                acquisition_cycles=720000, samples=[
                    dict(begin_cycles=18000000, end_cycles=18000000, shunt_uv=10., bus_voltage_raw_v=2.),
                    dict(begin_cycles=54000000, end_cycles=54000000, shunt_uv=20., bus_voltage_raw_v=2.)])


def test_relative_integral_has_endpoint_holds_and_is_not_joules():
    result = study().relative_integral(observations(), 0)
    assert result['relative_index_per_call'] == 15
    assert result['endpoint_hold_fraction'] == .5
    assert result['max_midpoint_gap_ms'] == 500
    assert result['observer_fraction'] == .01
    assert result['absolute_energy'] == 'NOT_ESTABLISHED'


@pytest.mark.parametrize('fault', ['zero_calls', 'negative', 'nan', 'reverse', 'outside',
                                  'nan_calls', 'inf_calls', 'overflow'])
def test_invalid_integrals_are_rejected_not_clipped(fault):
    row = observations()
    if fault == 'zero_calls': row['calls'] = 0
    if fault == 'negative': row['samples'][0]['shunt_uv'] = -1
    if fault == 'nan': row['samples'][0]['bus_voltage_raw_v'] = float('nan')
    if fault == 'reverse': row['samples'].reverse()
    if fault == 'outside': row['samples'][-1]['end_cycles'] = 72000001
    if fault == 'nan_calls': row['calls'] = float('nan')
    if fault == 'inf_calls': row['calls'] = float('inf')
    if fault == 'overflow':
        for s in row['samples']: s['shunt_uv'],s['bus_voltage_raw_v'] = 1e308,1.
    with pytest.raises(ValueError):
        study().relative_integral(row, 0)


def complete_rows():
    return [dict(block=b, mode=m, chunk=c, relative_index_per_call=2 if m=='P' else 1)
            for b in range(5) for m in ('B0','B1','B2','P','full') for c in range(32)]


def test_block_contrasts_require_full_study_and_equal_weight_chunks():
    result = study().paired_summary(complete_rows())
    assert result['P_vs_B2_percent_by_block'] == [100.]*5
    assert result['mean_percent'] == 100
    assert result['range_percent'] == [100, 100]
    assert result['independent_boards'] == 1


@pytest.mark.parametrize('fault', ['missing', 'duplicate', 'mode', 'invalid'])
def test_no_partial_or_mismatched_study_can_be_summarized(fault):
    rows = complete_rows()
    if fault == 'missing': rows.pop()
    if fault == 'duplicate': rows[-1] = rows[0].copy()
    if fault == 'mode': rows[-1]['mode'] = 'unknown'
    if fault == 'invalid': rows[-1]['relative_index_per_call'] = -1
    with pytest.raises(ValueError):
        study().paired_summary(rows)


def test_full_collection_cannot_start_without_fresh_zero_evidence():
    result = subprocess.run([sys.executable, str(ROOT/'scripts/run_p14_study.py'), '--run-study'],
                            cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 2
    assert 'zero-current' in result.stderr


def test_cli_exposes_hardware_opt_in():
    result = subprocess.run([sys.executable, str(ROOT/'scripts/run_p14_study.py'),
                            '--help'], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0
    assert '--run-check' in result.stdout


@pytest.mark.parametrize('fault', [None,'count','input','mode','first','checksum','accepted','exit'])
def test_generic_capture_parity_checks_request_and_every_aggregate(fault):
    module = study()
    inputs = bytes(1152)
    ref = dict(exit_index=0,prediction=1,accepted=1,score_calls=1,terminal_score_q15=2,backbone_macs=3)
    # Independent literal FNV below is derived from the 12-byte little-endian
    # decision payload, twice; it is not calculated by the production helper.
    payload = bytes([0,1,1,1,2,0,0,0,3,0,0,0])*2
    checksum = 2166136261
    for byte in payload:
        checksum = (checksum ^ byte)*16777619 % 4294967296
    input_checksum = 2166136261
    for byte in inputs:
        input_checksum = (input_checksum ^ byte)*16777619 % 4294967296
    result = dict(mode=0,input_count=1,target_ms=1875,input_fnv=input_checksum,
        expected_input_fnv=input_checksum,first_results=[ref.copy()],rounds=2,
        decision_fnv=checksum,accepted=2,exit0=2,exit1=0,exit2=0)
    if fault == 'count': result['input_count']=2
    if fault == 'input': inputs=bytes([1])*1152
    if fault == 'mode': result['mode']=1
    if fault == 'first': result['first_results'][0]['prediction']=2
    if fault == 'checksum': result['decision_fnv']^=1
    if fault == 'accepted': result['accepted']=1
    if fault == 'exit': result['exit0']=1
    if fault is None:
        module.validate_decisions(result,inputs,[ref],0,1875)
    else:
        with pytest.raises(ValueError): module.validate_decisions(result,inputs,[ref],0,1875)


@pytest.mark.parametrize('fault', [None,'report','redirect_elf','unlisted_host','wrong_bin'])
def test_only_the_reviewed_p14d_image_and_listed_tools_can_be_consumed(fault):
    build = dict(firmware_elf='energy.elf',firmware_bin='energy.bin',host_reference='host.exe',artifacts={
        'energy.elf':'53abee7bfeac0e956e313be8f7d73765f252455300f091a0b7f4432e3c0f1cda',
        'energy.bin':'51b15aceb3ae1db83f57c8d140e72dc7d35528693e156e4e037ecc2f9422d4e4',
        'host.exe':'842dbc9ebf6a443a5ae83964120648ad604cc460493262a661a33563dce3eced'})
    report_sha = '9dab21b99c5db8707a1de733fa7e45ca8e58f3cf09090b87a0d6171ff660dc6a'
    if fault == 'report': report_sha = '0'*64
    if fault == 'redirect_elf': build['firmware_elf'] = 'different.elf'
    if fault == 'unlisted_host': del build['artifacts']['host.exe']
    if fault == 'wrong_bin': build['artifacts']['energy.bin'] = '0'*64
    if fault is None: study().validate_build_identity(build,report_sha)
    else:
        with pytest.raises(ValueError): study().validate_build_identity(build,report_sha)
