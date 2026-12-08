import importlib.util
from pathlib import Path
import struct
import subprocess
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]


def helper():
    spec = importlib.util.spec_from_file_location('ina_probe', ROOT / 'scripts/ina226_probe.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_real_c_i2c_transaction_and_faults(tmp_path):
    result = subprocess.run([sys.executable, '-m', 'ziglang', 'cc', '-std=c11',
        '-O2', '-UNDEBUG', '-Wall', '-Wextra', '-Werror', '-Idiagnostics', 'diagnostics/i2c_probe.c',
        'tests/host_i2c_test.c', '-o', str(tmp_path / 'i2c.exe')],
        cwd=ROOT / 'firmware/stm32f103', capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    result = subprocess.run([str(tmp_path / 'i2c.exe')], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


def transcript(die='2260', manufacturer='5449'):
    return ('INA226_DIAG_V1\nBUS PB6_SCL=1 PB7_SDA=1\n'
            f'DEVICE addr=0x40 manufacturer=0x{manufacturer} die=0x{die} config=0x4127\n'
            'INA226_DONE devices=1 bus_error=0\n')


@pytest.mark.parametrize('die', ['2260', '2261'])
def test_recognizes_documented_id(die):
    result = helper().parse_diagnostic(transcript(die))
    assert result['status'] == 'PASS_INA226_IDENTITY'
    assert result['devices'][0]['address'] == 0x40


@pytest.mark.parametrize('data', [transcript(manufacturer='0000'),
    transcript(die='0000'), transcript().replace('PB7_SDA=1', 'PB7_SDA=0'),
    transcript().replace('INA226_DONE devices=1 bus_error=0\n', ''),
    transcript().replace('devices=1', 'devices=2'),
    transcript().replace('addr=0x40', 'addr=0x20')])
def test_incomplete_or_wrong_identity_is_not_pass(data):
    with pytest.raises(ValueError):
        helper().parse_diagnostic(data)


def test_absent_device_fails():
    with pytest.raises(ValueError):
        helper().parse_diagnostic('INA226_DIAG_V1\nBUS PB6_SCL=1 PB7_SDA=1\nINA226_DONE devices=0 bus_error=0\n')


@pytest.mark.parametrize('address,entry,allowed', [
    (0x20000000, 0x20000001, True), (0x08000000, 0x20000001, False),
    (0x20000000, 0x08000001, False), (0x20002fff, 0x20002fff, False)])
def test_elf_only_loads_inside_reserved_ram(tmp_path, address, entry, allowed):
    header = struct.pack('<16sHHIIIIIHHHHHH', b'\x7fELF\x01\x01\x01'+b'\0'*9,
        2, 40, 1, entry, 52, 0, 0x5000200, 52, 32, 1, 40, 0, 0)
    program = struct.pack('<8I', 1, 84, address, address, 4, 4, 5, 4)
    path = tmp_path / 'image.elf'
    path.write_bytes(header+program+b'\0'*4)
    if allowed:
        assert helper().validate_ram_elf(path)['entry'] == entry
    else:
        with pytest.raises(ValueError):
            helper().validate_ram_elf(path)


@pytest.mark.parametrize('actual,allowed', [(b'ABCD', True), (b'ABCE', False), (b'ABC', False)])
def test_sram_bytes_verified_before_execution(tmp_path, actual, allowed):
    header = struct.pack('<16sHHIIIIIHHHHHH', b'\x7fELF\x01\x01\x01'+b'\0'*9,
        2, 40, 1, 0x20000001, 52, 0, 0x5000200, 52, 32, 1, 40, 0, 0)
    program = struct.pack('<8I', 1, 84, 0x20000000, 0x20000000, 4, 4, 5, 4)
    elf, ram = tmp_path/'image.elf', tmp_path/'ram.bin'
    elf.write_bytes(header+program+b'ABCD')
    ram.write_bytes(actual)
    if allowed:
        helper().verify_ram_readback(elf, ram)
    else:
        with pytest.raises(ValueError):
            helper().verify_ram_readback(elf, ram)


def test_snapshot_error_cannot_suppress_reset(tmp_path):
    calls = []
    def run(command, label, cwd):
        calls.append(label)
        if label == 'device-recovery-snapshot':
            raise RuntimeError('readback failed')
    errors = helper().reset_original_firmware(run, ['openocd'], tmp_path/'after.bin')
    assert calls == ['device-recovery-snapshot', 'device-recovery-reset']
    assert 'readback failed' in errors[0]


def test_malformed_second_segment_must_not_escape_ram_validation(tmp_path):
    header = struct.pack('<16sHHIIIIIHHHHHH', b'\x7fELF\x01\x01\x01'+b'\0'*9,
        2, 40, 1, 0x20000001, 52, 0, 0x5000200, 52, 32, 2, 40, 0, 0)
    ram = struct.pack('<8I', 1, 116, 0x20000000, 0x20000000, 4, 4, 5, 4)
    flash = struct.pack('<8I', 1, 120, 0x08000000, 0x08000000, 4, 0, 5, 4)
    path = tmp_path/'malformed.elf'
    path.write_bytes(header+ram+flash+b'ABCDEFGH')
    with pytest.raises(ValueError):
        helper().validate_ram_elf(path)


def test_interrupt_during_snapshot_still_attempts_reset(tmp_path):
    calls = []
    def run(command, label, cwd):
        calls.append(label)
        if label == 'device-recovery-snapshot':
            raise KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        helper().reset_original_firmware(run, ['openocd'], tmp_path/'after.bin')
    assert calls == ['device-recovery-snapshot', 'device-recovery-reset']


def analog_transcript(shunt=0xffff, bus=0x0a50, mask=8):
    text = transcript().replace('addr=0x40', 'addr=0x44')
    samples = ''.join(f'ANALOG addr=0x44 index={i:02d} shunt=0x{shunt:04X} bus=0x{bus:04X} mask=0x{mask:04X}\n'
                      for i in range(32))
    return text.replace('INA226_DONE', samples+'INA226_DONE')


@pytest.mark.parametrize('shunt,uv', [(0, 0), (1, 2.5), (0xffff, -2.5), (0x8000, -81920), (0x7fff, 81917.5)])
def test_real_register_signed_conversion_and_zero_verdict(shunt, uv):
    result = helper().parse_zero_diagnostic(analog_transcript(shunt=shunt))
    assert len(result['samples']) == 32
    assert result['samples'][0]['shunt_uv'] == uv
    assert result['samples'][0]['bus_voltage_v'] == pytest.approx(3.3)
    assert result['status'] == ('PASS_INA226_ZERO_SANITY' if abs(uv) <= 20 else 'FAIL_INA226_ZERO_SANITY')
    assert result['current'] == 'NOT_CALIBRATED_OR_MEASURED'


@pytest.mark.parametrize('change', [
    lambda t: t.replace('index=00', 'index=01'),
    lambda t: t.replace('ANALOG addr=0x44 index=00', 'ANALOG addr=0x45 index=00'),
    lambda t: t.replace('mask=0x0008', 'mask=0x0000'),
    lambda t: t.replace('config=0x4127', 'config=0x4120'),
    lambda t: t.replace('bus=0x0A50', 'bus=0x8000'),
    lambda t: '\n'.join(line for line in t.split('\n') if 'index=31' not in line)])
def test_zero_capture_rejects_invalid_or_incomplete_samples(change):
    with pytest.raises(ValueError):
        helper().parse_zero_diagnostic(change(analog_transcript()))


def test_zero_wiring_failure_keeps_raw_observations():
    result = helper().parse_zero_diagnostic(analog_transcript(bus=0))
    assert result['status'] == 'FAIL_INA226_ZERO_SANITY'
    assert result['samples'][0]['bus_raw'] == 0
    assert result['bus_voltage_v']['mean'] == 0


def test_analog_capture_keeps_raw_samples_outside_three_volt_sanity_window():
    result = helper().parse_analog_diagnostic(analog_transcript(bus=4000))
    assert result['status'] == 'CAPTURED_INA226_RAW'
    assert len(result['samples']) == 32
    assert result['samples'][0]['bus_voltage_v'] == 5.0
    assert result['current'] == 'NOT_CALIBRATED_OR_MEASURED'
    assert result['energy'] == 'NOT_MEASURED'


def test_analog_capture_cli_requires_real_run(tmp_path):
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / 'scripts/ina226_probe.py'),
            '--analog-check',
            '--output',
            str(tmp_path / 'analog.json'),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2
    assert '--analog-check requires --run' in result.stderr


@pytest.mark.parametrize('enabled', [0, 1])
def test_cross_compiled_analog_capture_is_opt_in(tmp_path, enabled):
    obj = tmp_path/'probe.o'
    result = subprocess.run([sys.executable, '-m', 'ziglang', 'cc',
        '-target', 'thumb-freestanding-eabi', '-mcpu=cortex_m3', '-mfloat-abi=soft',
        '-Os', '-ffreestanding', '-Wall', '-Wextra', '-Werror',
        f'-DFERC_INA226_ANALOG={enabled}', '-Iinclude', '-Idiagnostics',
        '-c', 'diagnostics/ina226_ram.c', '-o', str(obj)],
        cwd=ROOT/'firmware/stm32f103', capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert (b'ANALOG addr=' in obj.read_bytes()) == bool(enabled)


def swd_log(text, magic=0x31414E49, version=1, length=None, overflow=0):
    payload = text.encode('ascii')
    return struct.pack('<4I', magic, version,
                       len(payload) if length is None else length, overflow) + payload.ljust(4096, b'\0')


def test_swd_log_decodes_same_complete_raw_transcript():
    module = helper()
    text = module.parse_swd_log(swd_log(analog_transcript(bus=4000)))
    assert text == analog_transcript(bus=4000)
    assert module.parse_analog_diagnostic(text)['bus_voltage_v']['mean'] == 5.0


@pytest.mark.parametrize('change', [
    lambda: swd_log(transcript(), magic=0),
    lambda: swd_log(transcript(), version=2),
    lambda: swd_log(transcript(), length=4097),
    lambda: swd_log(transcript(), overflow=1),
    lambda: swd_log(transcript())[:-1],
    lambda: swd_log(transcript(), length=0),
])
def test_swd_log_rejects_invalid_header_overflow_and_truncation(change):
    with pytest.raises(ValueError):
        helper().parse_swd_log(change())


def test_swd_capture_cli_requires_real_run(tmp_path):
    result = subprocess.run([sys.executable, str(ROOT/'scripts/ina226_probe.py'),
        '--swd-only', '--output', str(tmp_path/'swd.json')],
        cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 2
    assert '--swd-only requires --run' in result.stderr


def test_native_swd_log_capacity_and_overflow(tmp_path):
    result = subprocess.run([sys.executable, '-m', 'ziglang', 'cc', '-std=c11',
        '-O2', '-UNDEBUG', '-Wall', '-Wextra', '-Werror', '-Idiagnostics', '-Iinclude',
        'diagnostics/swd_log.c', 'tests/host_swd_log_test.c',
        '-o', str(tmp_path/'swd-log.exe')], cwd=ROOT/'firmware/stm32f103',
        capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    result = subprocess.run([str(tmp_path/'swd-log.exe')], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize('clear_applied', [True, False])
def test_swd_capture_cannot_accept_previous_log_when_new_entry_never_runs(tmp_path, monkeypatch, clear_applied):
    module = helper()
    monkeypatch.setattr(module, 'openocd_base', lambda report: ['openocd'])
    header = struct.pack('<16sHHIIIIIHHHHHH', b'\x7fELF\x01\x01\x01'+b'\0'*9,
        2, 40, 1, 0x20000001, 52, 0, 0x5000200, 52, 32, 1, 40, 0, 0)
    program = struct.pack('<8I', 1, 84, 0x20000000, 0x20000000, 4, 4, 5, 4)
    elf = tmp_path/'image.elf'
    elf.write_bytes(header+program+b'ABCD')
    report = {'ram_image': module.validate_ram_elf(elf)}
    old = bytearray(swd_log(analog_transcript()))
    flash = b'F' * 65536
    calls = []

    def run(command, label, cwd):
        calls.append(label)
        if label == 'device-swd-sram-load':
            (tmp_path/'flash-before.bin').write_bytes(flash)
            (tmp_path/'sram-loaded.bin').write_bytes(b'ABCD')
            if 'mww 0x20003000 0 4' in command[-1] and clear_applied:
                old[:16] = bytes(16)
            (tmp_path/'swd-log-cleared.bin').write_bytes(old[:16])
        elif label == 'device-swd-capture':
            # Simulate a failed new entry: SRAM stays as it was before resume.
            (tmp_path/'diagnostic-swd.bin').write_bytes(old)
        elif label == 'device-recovery-snapshot':
            (tmp_path/'flash-after.bin').write_bytes(flash)

    with pytest.raises(ValueError):
        module.execute_device_swd(SimpleNamespace(zero_check=False, analog_check=True),
                                  report, run, elf, tmp_path)
    assert calls[-2:] == ['device-recovery-snapshot', 'device-recovery-reset']
    assert report['flash_unchanged'] is True
