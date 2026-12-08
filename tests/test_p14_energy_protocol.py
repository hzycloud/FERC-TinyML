import importlib.util
from pathlib import Path
import struct
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]


def helper():
    spec = importlib.util.spec_from_file_location('p14_protocol', ROOT/'scripts/p14_protocol.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def runner():
    sys.path.insert(0,str(ROOT/'scripts'))
    spec = importlib.util.spec_from_file_location('p14_runner', ROOT/'scripts/run_p14_energy.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def capture():
    h = [0] * 32
    h[:8] = [0x42343150, 1, 2, 0, 0, 1, 0, 0]
    h[8:13] = [72000000, 0, 1, 2, 2000000]
    h[13] = 1000000
    h[16] = 0x811C9DC5
    h[18:24] = [700, 128, 3600000, 0x4127, 0x5449, 0x2260]
    h[24:29] = [1, 1, 1, 0, 0]
    blob = bytearray(11584)
    struct.pack_into('<32I', blob, 0, *h)
    struct.pack_into('<4B i II 6B 2x', blob, 9344, 0, 0, 1, 1, 0, 100, 1000000, *([1]*6))
    struct.pack_into('<II4H', blob, 9536, 0, 1000, 100, 4000, 8, 0)
    struct.pack_into('<II4H', blob, 9552, 1999000, 2000000, 101, 4000, 8, 0)
    return blob


def test_fnv_and_native_protocol_layout(tmp_path):
    executable = tmp_path/'energy.exe'
    result = subprocess.run([sys.executable, '-m', 'ziglang', 'cc', '-std=c11',
        '-O2', '-UNDEBUG', '-Wall', '-Wextra', '-Werror', '-Iinclude', '-Igenerated',
        'src/energy_protocol.c', 'tests/host_energy_test.c', '-o', str(executable)],
        cwd=ROOT/'firmware/stm32f103', capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    result = subprocess.run([str(executable)], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert helper().fnv1a(b'hello') == 0x4f9f2cab


def test_decode_complete_raw_capture():
    result = helper().decode_capture(capture())
    assert result['calls'] == 1
    assert result['first_results'][0]['accepted'] == 1
    assert len(result['samples']) == 2
    assert result['samples'][0]['shunt_uv'] == 250
    assert result['energy'] == 'ABSOLUTE_ENERGY_NOT_ESTABLISHED'


@pytest.mark.parametrize('word,value', [(0,0), (1,2), (2,1), (4,5), (5,0),
    (5,9), (6,3001), (8,8000000), (9,1), (10,0), (11,129), (11,1),
    (18,2049), (19,127), (21,0), (22,0), (23,0), (24,2), (26,2)])
def test_reject_invalid_or_incomplete_capture(word, value):
    blob = capture()
    struct.pack_into('<I', blob, word*4, value)
    with pytest.raises(ValueError):
        helper().decode_capture(blob)


@pytest.mark.parametrize('bad', ['truncated','not_ready','overflow','reversed','bad_time'])
def test_reject_bad_raw_trace(bad):
    blob = capture()
    if bad == 'truncated': blob = blob[:-1]
    if bad == 'not_ready': struct.pack_into('<H', blob, 9536+12, 0)
    if bad == 'overflow': struct.pack_into('<H', blob, 9536+12, 12)
    if bad == 'reversed': struct.pack_into('<I', blob, 9552, 0)
    if bad == 'bad_time': struct.pack_into('<I', blob, 9552+4, 2000001)
    with pytest.raises(ValueError):
        helper().decode_capture(blob)


def test_energy_runner_requires_explicit_hardware_opt_in():
    result = subprocess.run([sys.executable, str(ROOT/'scripts/run_p14_energy.py')],
                            cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 2
    assert '--run' in result.stderr


@pytest.mark.parametrize('word', range(8))
def test_armed_request_rejects_stale_done_or_wrong_request(word):
    values = [0x42343150,1,0,0,2,4,1875,123]
    helper().validate_armed(struct.pack('<8I', *values),2,4,1875,123)
    values[word] ^= 1
    with pytest.raises(ValueError):
        helper().validate_armed(struct.pack('<8I', *values),2,4,1875,123)


def test_debug_poll_is_disabled_for_entire_active_window(tmp_path):
    command = runner().measurement_command(0x20000000,tmp_path/'raw.bin')
    begin, end = command.index('resume;'), command.index('poll on;')
    assert command.index('poll off;') < begin < end
    import re
    wait = int(re.search(r'sleep (\d+);',command[begin:end]).group(1))
    assert wait >= 6000
    assert command.index('halt; dump_image') > end


@pytest.mark.parametrize('fault', ['restore','readback','mismatch',None])
def test_unverified_flash_is_never_started_after_recovery(tmp_path,fault):
    module = runner()
    before, after = tmp_path/'before.bin', tmp_path/'after.bin'
    before.write_bytes(b'F'*65536)
    calls = []
    def run(command,label):
        calls.append((label,command[-1]))
        if label == 'restore-original-flash' and fault == 'restore':
            raise RuntimeError('program failed')
        if label == 'verify-restored-flash':
            if fault == 'readback': raise RuntimeError('readback failed')
            after.write_bytes((b'X' if fault in ('restore','mismatch') else b'F')*65536)
    report = module.recover_flash(run,['openocd'],before,after,True)
    if fault:
        assert report['recovery_errors']
        assert calls[-1][1] == 'init; reset halt; shutdown'
        assert not any('reset run' in c for _,c in calls)
    else:
        assert not report['recovery_errors']
        assert report['flash_restored_byte_exact'] is True
        assert calls[-1][1] == 'init; reset run; shutdown'
    assert ' reset ' not in calls[0][1]
