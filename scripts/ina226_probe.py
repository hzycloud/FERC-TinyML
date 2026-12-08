"""Read INA226 identity/raw voltages in RAM, then recover Flash firmware."""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
FW = ROOT / 'firmware/stm32f103'
RAM_START, RAM_END = 0x20000000, 0x20003000
SWD_LOG_ADDRESS, SWD_LOG_CAPACITY = 0x20003000, 4096


def parse_swd_log(data):
    if len(data) != 16 + SWD_LOG_CAPACITY:
        raise ValueError('Incomplete SWD log snapshot')
    magic, version, length, overflow = struct.unpack_from('<4I', data)
    if magic != 0x31414E49 or version != 1 or not 0 < length <= SWD_LOG_CAPACITY or overflow:
        raise ValueError('Invalid, incomplete or overflowed SWD log')
    return data[16:16+length].decode('ascii')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def parse_diagnostic(text):
    if 'INA226_DIAG_V1\n' not in text or 'BUS PB6_SCL=1 PB7_SDA=1\n' not in text:
        raise ValueError('Missing diagnostic header or bus is not idle high')
    devices = [dict(zip(('address', 'manufacturer', 'die', 'config'),
                       (int(v, 16) for v in match))) for match in re.findall(
        r'^DEVICE addr=0x([0-9A-F]{2}) manufacturer=0x([0-9A-F]{4}) die=0x([0-9A-F]{4}) config=0x([0-9A-F]{4})$', text, re.M)]
    done = re.findall(r'^INA226_DONE devices=(\d+) bus_error=(\d+)$', text, re.M)
    if len(done) != 1 or int(done[0][1]) or int(done[0][0]) != len(devices) or not devices:
        raise ValueError('Incomplete diagnostic, bus fault, or no responding device')
    if len({d['address'] for d in devices}) != len(devices):
        raise ValueError('Duplicate device address')
    for d in devices:
        if not 0x40 <= d['address'] <= 0x4F or d['manufacturer'] != 0x5449 or d['die'] not in (0x2260, 0x2261):
            raise ValueError(f'Unexpected device identity: {d}')
    return dict(status='PASS_INA226_IDENTITY', devices=devices)


def parse_analog_diagnostic(text):
    identity = parse_diagnostic(text)
    if len(identity['devices']) != 1 or identity['devices'][0]['address'] != 0x44 or identity['devices'][0]['config'] != 0x4127:
        raise ValueError('Zero check requires the observed 0x44 device and continuous 0x4127 config')
    rows = re.findall(r'^ANALOG addr=0x([0-9A-F]{2}) index=(\d{2}) shunt=0x([0-9A-F]{4}) bus=0x([0-9A-F]{4}) mask=0x([0-9A-F]{4})$', text, re.M)
    if len(rows) != 32 or sum(line.startswith('ANALOG ') for line in text.splitlines()) != 32:
        raise ValueError('Expected exactly 32 complete analog observations')
    samples = []
    for index, (address, number, shunt, bus, mask) in enumerate(rows):
        address, shunt, bus, mask = (int(v, 16) for v in (address, shunt, bus, mask))
        if address != 0x44 or int(number) != index or not mask & 8 or bus & 0x8000:
            raise ValueError('Invalid address, sample order, conversion-ready flag or bus MSB')
        signed = shunt if shunt < 0x8000 else shunt-0x10000
        samples.append(dict(index=index, shunt_raw=shunt, bus_raw=bus, mask_raw=mask,
                            shunt_uv=signed*2.5, bus_voltage_v=bus*.00125))
    def summary(key):
        values = [s[key] for s in samples]
        return dict(min=min(values), max=max(values), mean=sum(values)/len(values))
    return dict(
        status='CAPTURED_INA226_RAW',
        samples=samples,
        bus_voltage_v=summary('bus_voltage_v'),
        shunt_uv=summary('shunt_uv'),
        current='NOT_CALIBRATED_OR_MEASURED',
        energy='NOT_MEASURED',
        limitation=(
            'Sequential raw shunt/bus observations; gain, shunt and energy '
            'calibration are not established'),
    )


def parse_zero_diagnostic(text):
    analog = parse_analog_diagnostic(text)
    samples = analog['samples']
    passed = all(3.0 <= s['bus_voltage_v'] <= 3.6 and abs(s['shunt_uv']) <= 20 for s in samples)
    return dict(status='PASS_INA226_ZERO_SANITY' if passed else 'FAIL_INA226_ZERO_SANITY',
                samples=samples, bus_voltage_v=analog['bus_voltage_v'],
                shunt_uv=analog['shunt_uv'],
                criteria=dict(bus_voltage_v=[3.0, 3.6], absolute_shunt_uv_max=20, count=32),
                current='NOT_CALIBRATED_OR_MEASURED', energy='NOT_MEASURED',
                limitation='Sequential wiring/zero sanity observations; no gain calibration, IID or energy claim')


def validate_ram_elf(path):
    data = Path(path).read_bytes()
    if len(data) < 52 or data[:7] != b'\x7fELF\x01\x01\x01':
        raise ValueError('Expected little-endian ELF32')
    h = struct.unpack_from('<16sHHIIIIIHHHHHH', data)
    if h[2] != 40 or not h[4] & 1 or not RAM_START <= (h[4] & ~1) < RAM_END:
        raise ValueError('Expected Thumb ARM entry in reserved SRAM')
    if h[9] != 32 or not h[10]:
        raise ValueError('Missing ELF32 program headers')
    ranges, segments = [], []
    for i in range(h[10]):
        p = struct.unpack_from('<8I', data, h[5]+i*32)
        if p[0] != 1:
            continue
        if p[4] != p[5]:
            raise ValueError('Inconsistent ELF load file/memory sizes')
        if not p[5]:
            continue
        if p[2] != p[3] or not RAM_START <= p[3] < p[3]+p[5] <= RAM_END:
            raise ValueError('Load segment outside reserved SRAM')
        if p[5] != p[4] or p[1]+p[4] > len(data):
            raise ValueError('Uninitialized/truncated RAM segment is unsupported')
        ranges.append([p[3], p[3]+p[5]])
        segments.append(dict(address=p[3], offset=p[1], size=p[4]))
    if not ranges or not any(a <= (h[4] & ~1) < b for a, b in ranges):
        raise ValueError('Entry not covered by loaded segment')
    return dict(entry=h[4], load_ranges=ranges, segments=segments,
                stack_top=0x20005000, stack_reserve=2048)


def verify_ram_readback(elf, readback):
    image = validate_ram_elf(elf)
    source, actual = Path(elf).read_bytes(), Path(readback).read_bytes()
    expected_size = max(b for _, b in image['load_ranges'])-RAM_START
    if len(actual) != expected_size:
        raise ValueError('Incomplete SRAM readback')
    for segment in image['segments']:
        at, offset, size = segment['address']-RAM_START, segment['offset'], segment['size']
        if actual[at:at+size] != source[offset:offset+size]:
            raise ValueError('SRAM readback mismatch; do not execute')


def tcl_path(p):
    value = p.resolve().as_posix()
    if any(c in value for c in '{}\n\r'):
        raise ValueError('Unsupported Tcl path characters')
    return '{'+value+'}'


def reset_original_firmware(run, base, after):
    errors = []
    # Independent calls: a readback failure must never skip the reset attempt.
    try:
        try:
            run([*base, '-c', f'init; reset halt; dump_image {tcl_path(after)} 0x08000000 65536; shutdown'],
                'device-recovery-snapshot', ROOT)
        except Exception as error:
            errors.append(f'device-recovery-snapshot: {type(error).__name__}: {error}')
    finally:
        try:
            run([*base, '-c', 'init; reset run; shutdown'], 'device-recovery-reset', ROOT)
        except Exception as error:
            errors.append(f'device-recovery-reset: {type(error).__name__}: {error}')
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true', help='execute diagnostic on connected board, restoring original firmware')
    parser.add_argument('--port', default='COM4')
    parser.add_argument('--swd-only', action='store_true',
                        help='read diagnostic SRAM through SWD without enabling UART; requires --run')
    parser.add_argument('--zero-check', action='store_true', help='check the declared IN+/IN-/VBS-to-3V3 setup; requires --run')
    parser.add_argument(
        '--analog-check', action='store_true',
        help='capture 32 raw shunt/bus observations without a bus-range verdict; requires --run')
    parser.add_argument('--output', type=Path, default=ROOT/'reports/ina226_probe.json')
    args = parser.parse_args()
    if args.swd_only and not args.run:
        parser.error('--swd-only requires --run and the single-supply wiring')
    if args.zero_check and not args.run:
        parser.error('--zero-check requires --run and the documented zero-check wiring')
    if args.analog_check and not args.run:
        parser.error('--analog-check requires --run and reviewed analog wiring')
    if args.zero_check and args.analog_check:
        parser.error('--zero-check and --analog-check are mutually exclusive')
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    work = ROOT/'results/hardware'/f'ina226-probe-{stamp}'
    work.mkdir(parents=True, exist_ok=False)
    commands = []

    def run(command, label, cwd=FW):
        log = work/f'{label}.log'
        entry = dict(command=list(map(str, command)), log=str(log.relative_to(ROOT)))
        commands.append(entry)
        try:
            with log.open('wb') as stream:
                result = subprocess.run(list(map(str, command)), cwd=cwd, stdout=stream,
                                        stderr=subprocess.STDOUT, timeout=30)
            entry['exit_code'] = result.returncode
        except subprocess.TimeoutExpired:
            entry.update(exit_code=None, status='TIMEOUT', timeout_seconds=30)
            raise
        except BaseException as error:
            entry.update(exit_code=None, status=type(error).__name__)
            raise
        finally:
            if log.exists():
                entry['sha256'] = sha(log)
        if result.returncode:
            raise RuntimeError(f'{label}: {log.read_text(encoding="utf-8", errors="replace")}')

    sources = [FW/'diagnostics/i2c_probe.c', FW/'diagnostics/ina226_ram.c',
               FW/('diagnostics/swd_log.c' if args.swd_only else 'src/uart.c')]
    zig = [sys.executable, '-m', 'ziglang']
    report = dict(status='INA226_BUILD_STARTED', source_commit=subprocess.check_output(
        ['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip(),
        working_tree_dirty=bool(subprocess.check_output(['git', '-C', str(ROOT), 'status', '--porcelain'], text=True).strip()),
        execution_command=[sys.executable, *sys.argv], commands=commands,
        pins={'SCL':'PB6', 'SDA':'PB7', 'VCC':'3V3', 'GND':'GND'},
        identity_source='https://www.ti.com/lit/ds/symlink/ina226.pdf (SBOS547C)',
        energy='NOT_MEASURED', matched_latency='NOT_MEASURED', flash_programming='NOT_PERFORMED')
    report['zero_check_requested'] = args.zero_check
    report['analog_check_requested'] = args.analog_check
    report['transport'] = 'SWD_SRAM_NO_UART' if args.swd_only else 'UART'
    report['diagnostic_core_clock_hz'] = 8000000
    report['seed'] = None
    exit_code = 1
    try:
        host = work/'host_i2c.exe'
        run([*zig, 'cc', '-std=c11', '-O2', '-UNDEBUG', '-Wall', '-Wextra', '-Werror',
             '-Idiagnostics', sources[0], 'tests/host_i2c_test.c', '-o', host], 'host-build')
        run([host], 'host-test')
        objects = []
        for source in sources:
            obj = work/(source.stem+'.o')
            run([*zig, 'cc', '-target', 'thumb-freestanding-eabi', '-mcpu=cortex_m3',
                 '-mfloat-abi=soft', '-ffreestanding', '-fno-builtin', '-Os',
                 '-fno-unwind-tables', '-fno-asynchronous-unwind-tables',
                 '-Wall', '-Wextra', '-Werror', '-Iinclude', '-Idiagnostics',
                 f'-DFERC_INA226_ANALOG={int(args.zero_check or args.analog_check)}',
                 '-c', source, '-o', obj], 'compile-'+source.stem)
            objects.append(obj)
        elf = work/'ina226-ram.elf'
        run([*zig, 'ld.lld', '-T', 'diagnostics/ram.ld', f'--Map={work/"ina226-ram.map"}',
             '-o', elf, *objects], 'ram-link')
        report['ram_image'] = validate_ram_elf(elf)
        report['status'] = 'PASS_INA226_RAM_BUILD'
        if args.run:
            execute_device(args, report, run, elf, work)
        exit_code = 0
    except Exception as error:
        report.update(status='FAIL_INA226_PROBE', error=f'{type(error).__name__}: {error}')
    except KeyboardInterrupt:
        report.update(status='INTERRUPTED_INA226_PROBE', error='KeyboardInterrupt')
        exit_code = 130
    finally:
        inputs = sources + [FW/'diagnostics/i2c_probe.h', FW/'diagnostics/ram.ld',
                            FW/'include/uart.h', FW/'tests/host_i2c_test.c', Path(__file__)]
        if args.swd_only:
            inputs.append(FW/'diagnostics/swd_log.h')
        report.update(exit_code=exit_code,
            input_sha256={str(p.relative_to(ROOT)):sha(p) for p in inputs},
            artifacts={str(p.relative_to(ROOT)):sha(p) for p in work.iterdir() if p.is_file()})
        args.output.parent.mkdir(parents=True, exist_ok=True)
        contents = json.dumps(report, indent=2)+'\n'
        (work/'report.json').write_text(contents, encoding='utf-8', newline='\n')
        args.output.write_text(contents, encoding='utf-8', newline='\n')
        print(json.dumps({k:report[k] for k in ('status','exit_code','flash_programming')}))
        if 'error' in report:
            print(report['error'])
    return exit_code


def openocd_base(report):
    openocd = shutil.which('openocd')
    if not openocd:
        raise RuntimeError('OpenOCD unavailable; no target modified')
    install = Path(openocd).parent.parent
    scripts = next((p for p in (install/'openocd/scripts', install/'scripts',
                               install/'share/openocd/scripts')
                    if (p/'target/stm32f1x.cfg').is_file()), None)
    if scripts is None:
        raise RuntimeError('OpenOCD scripts not found; no target modified')
    base = [openocd, '-s', str(scripts), '-f', 'interface/cmsis-dap.cfg',
            '-c', 'transport select swd', '-f', 'target/stm32f1x.cfg',
            '-c', 'stm32f1x.cpu configure -work-area-size 0',
            '-c', 'adapter speed 1000', '-c', 'gdb_port disabled',
            '-c', 'tcl_port disabled', '-c', 'telnet_port disabled']

    report['openocd_config_sha256'] = {str(p): sha(p) for p in
        (scripts/'target/stm32f1x.cfg', scripts/'interface/cmsis-dap.cfg')}
    return base


def execute_device_swd(args, report, run, elf, work):
    base = openocd_base(report)
    before, after = work/'flash-before.bin', work/'flash-after.bin'
    error = None
    report['recovery_uart'] = 'NOT_RUN_UART_DISCONNECTED_FOR_POWER_ISOLATION'
    report['functional_inference_recovery'] = 'NOT_TESTED'
    try:
        entry = report['ram_image']['entry']
        loaded = work/'sram-loaded.bin'
        cleared = work/'swd-log-cleared.bin'
        size = max(b for _, b in report['ram_image']['load_ranges'])-RAM_START
        command = (f'init; reset halt; mdw 0xE0042000; '
                   f'dump_image {tcl_path(before)} 0x08000000 65536; '
                   f'load_image {tcl_path(elf)}; mww {SWD_LOG_ADDRESS:#x} 0 4; '
                   f'dump_image {tcl_path(cleared)} {SWD_LOG_ADDRESS:#x} 16; '
                   f'dump_image {tcl_path(loaded)} '
                   f'{RAM_START:#x} {size}; shutdown')
        run([*base, '-c', command], 'device-swd-sram-load', ROOT)
        verify_ram_readback(elf, loaded)
        report['sram_readback'] = 'PASS_BYTE_EXACT_BEFORE_RESUME'
        if cleared.read_bytes() != bytes(16):
            raise ValueError('SWD log header was not invalidated; do not execute')
        report['swd_log_initialization'] = 'PASS_HEADER_ZEROED_BEFORE_EXECUTION'
        capture = work/'diagnostic-swd.bin'
        command = (f'init; poll; wait_halt 2000; reg sp 0x20005000; reg xpsr 0x01000000; '
                   f'reg pc {entry:#x}; resume; sleep 3000; halt; '
                   f'dump_image {tcl_path(capture)} {SWD_LOG_ADDRESS:#x} '
                   f'{16+SWD_LOG_CAPACITY}; shutdown')
        run([*base, '-c', command], 'device-swd-capture', ROOT)
        report['diagnostic_text'] = parse_swd_log(capture.read_bytes())
        report.update(parse_diagnostic(report['diagnostic_text']))
        if args.zero_check:
            report['zero_check'] = parse_zero_diagnostic(report['diagnostic_text'])
            report['status'] = report['zero_check']['status']
            if report['status'] != 'PASS_INA226_ZERO_SANITY':
                raise ValueError('Declared zero wiring is outside the predeclared criteria; raw observations retained')
        elif args.analog_check:
            report['analog_check'] = parse_analog_diagnostic(report['diagnostic_text'])
            report['status'] = report['analog_check']['status']
    except Exception as caught:
        error = caught
    finally:
        recovery_errors = reset_original_firmware(run, base, after)
        try:
            if not before.exists() or before.stat().st_size != 65536 or after.stat().st_size != 65536:
                raise RuntimeError('Incomplete Flash snapshots')
            report['flash_before_sha256'], report['flash_after_sha256'] = sha(before), sha(after)
            if sha(before) != sha(after):
                raise RuntimeError('Flash readback changed')
            report['flash_unchanged'] = True
        except Exception as caught:
            recovery_errors.append(f'{type(caught).__name__}: {caught}')
        if recovery_errors:
            report['recovery_error'] = recovery_errors
            if error is None:
                error = RuntimeError('; '.join(recovery_errors))
        else:
            report['recovery_reset'] = 'PASS_RESET_RUN_COMMAND'
    if error is not None:
        raise error


def execute_device(args, report, run, elf, work):
    if args.swd_only:
        return execute_device_swd(args, report, run, elf, work)
    import serial
    from ferc_tinyml.stm32_protocol import build_request, parse_c_array, parse_response

    base = openocd_base(report)
    before, after = work/'flash-before.bin', work/'flash-after.bin'
    source = FW/'generated/golden_data.c'
    request = build_request(parse_c_array(source.read_text(encoding='utf-8'),
                    'ferc_golden_inputs').astype('uint8').reshape(4, 1152)[0])
    report['recovery_golden_sha256'] = sha(source)
    report['uart_port'], report['uart_baud'] = args.port, 115200
    error = None
    port = serial.Serial(port=None, baudrate=115200, timeout=.1, write_timeout=2,
                         rtscts=False, dsrdtr=False)
    port.dtr = port.rts = False
    port.port = args.port
    with port:
        port.reset_input_buffer()
        try:
            entry = report['ram_image']['entry']
            loaded = work/'sram-loaded.bin'
            size = max(b for _, b in report['ram_image']['load_ranges'])-RAM_START
            command = (f'init; reset halt; dump_image {tcl_path(before)} 0x08000000 65536; '
                       f'load_image {tcl_path(elf)}; dump_image {tcl_path(loaded)} '
                       f'{RAM_START:#x} {size}; shutdown')
            run([*base, '-c', command], 'device-sram-load', ROOT)
            verify_ram_readback(elf, loaded)
            report['sram_readback'] = 'PASS_BYTE_EXACT_BEFORE_RESUME'
            # A fresh OpenOCD process initially reports UNKNOWN even when the
            # physical core remains halted; poll before register writes.
            command = (f'init; poll; wait_halt 2000; reg sp 0x20005000; reg xpsr 0x01000000; '
                       f'reg pc {entry:#x}; resume; shutdown')
            run([*base, '-c', command], 'device-sram-run', ROOT)
            data = bytearray()
            deadline = time.monotonic()+8
            while time.monotonic() < deadline:
                data.extend(port.read(max(1, port.in_waiting)))
                if re.search(rb'INA226_DONE [^\n]*\n', data):
                    break
            (work/'diagnostic-uart.bin').write_bytes(data)
            report['diagnostic_text'] = data.decode('ascii')
            report.update(parse_diagnostic(report['diagnostic_text']))
            if args.zero_check:
                report['zero_check'] = parse_zero_diagnostic(report['diagnostic_text'])
                report['status'] = report['zero_check']['status']
                if report['status'] != 'PASS_INA226_ZERO_SANITY':
                    raise ValueError('Declared 3V3 zero wiring is outside the predeclared sanity criteria; raw observations retained')
            elif args.analog_check:
                report['analog_check'] = parse_analog_diagnostic(
                    report['diagnostic_text'])
                report['status'] = report['analog_check']['status']
        except Exception as caught:
            error = caught
        finally:
            recovery_errors = reset_original_firmware(run, base, after)
            try:
                if not before.exists() or before.stat().st_size != 65536 or after.stat().st_size != 65536:
                    raise RuntimeError('Incomplete Flash snapshots')
                report['flash_before_sha256'], report['flash_after_sha256'] = sha(before), sha(after)
                if sha(before) != sha(after):
                    raise RuntimeError('Flash readback changed')
                report['flash_unchanged'] = True
            except Exception as caught:
                recovery_errors.append(f'{type(caught).__name__}: {caught}')
            try:
                ready = bytearray()
                deadline = time.monotonic()+.75
                while time.monotonic() < deadline and b'FERC_READY\n' not in ready:
                    ready.extend(port.read(max(1, port.in_waiting)))
                (work/'recovery-startup.bin').write_bytes(ready)
                port.reset_input_buffer()
                if port.write(request) != len(request):
                    raise RuntimeError('Incomplete recovery UART request')
                port.flush()
                data = bytearray()
                deadline = time.monotonic()+4
                restored = None
                while time.monotonic() < deadline:
                    data.extend(port.read(max(1, port.in_waiting)))
                    at = data.find(b'FERC')
                    if at < 0 or len(data) < at+11:
                        continue
                    length = int.from_bytes(data[at+5:at+7], 'little')
                    if length == 238 and len(data) >= at+11+length:
                        (work/'recovery-uart.bin').write_bytes(data)
                        restored = parse_response(data[at:at+11+length])
                        break
                (work/'recovery-uart.bin').write_bytes(data)
                if restored is None or restored['status'] != 0:
                    raise RuntimeError('Original FERC UART protocol did not recover')
                report['recovery_uart'] = 'PASS_FERC_V1_CHECKSUM_AND_STATUS'
            except Exception as caught:
                recovery_errors.append(f'{type(caught).__name__}: {caught}')
            if recovery_errors:
                report['recovery_error'] = recovery_errors
                if error is None:
                    error = RuntimeError('; '.join(recovery_errors))
    if error is not None:
        raise error


if __name__ == '__main__':
    raise SystemExit(main())
