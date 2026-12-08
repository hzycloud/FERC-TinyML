import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import serial
from serial.tools import list_ports
from ferc_tinyml.stm32_protocol import INPUT_BYTES, build_request, parse_c_array, parse_response

ROOT = Path.cwd()
OUT = ROOT / 'results/hardware/serial-check-2026-11-11'
OUT.mkdir(parents=True, exist_ok=True)
REPORT = ROOT / '.work/serial-check-2026-11-11.json'
source = ROOT / 'firmware/stm32f103/generated/golden_data.c'
request = build_request(parse_c_array(source.read_text(encoding='utf-8'),
                                     'ferc_golden_inputs').astype('uint8').reshape(4, INPUT_BYTES)[0])
report = dict(status='UART_CHECK_STARTED', port='COM4', baud=115200,
              framing='8N1; RTS/CTS and DSR/DTR disabled', golden_index=0,
              source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
              working_tree_dirty=bool(subprocess.check_output(['git', 'status', '--porcelain'], text=True).strip()),
              command=sys.argv, python=sys.version, pyserial=serial.__version__,
              script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              golden_source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
              enumerated_ports=[{'device': p.device, 'description': p.description, 'hwid': p.hwid}
                                for p in list_ports.comports()],
              board_voltage='USER_REPORTED_3.3V', firmware_programming='NOT_PERFORMED',
              ina226_communication='NOT_TESTED_NO_DRIVER', energy='NOT_MEASURED',
              matched_latency='NOT_MEASURED')
passive, received = b'', bytearray()
exit_code = 1
try:
    port = serial.Serial(port=None, baudrate=115200, timeout=.1, write_timeout=2,
                         rtscts=False, dsrdtr=False)
    port.dtr = False
    port.rts = False
    port.port = 'COM4'
    with port:
        until = time.monotonic() + .6
        while time.monotonic() < until:
            passive += port.read(max(1, port.in_waiting))
        sent = port.write(request)
        port.flush()
        report['bytes_written'] = sent
        if sent != len(request):
            raise RuntimeError('Incomplete request write')
        until = time.monotonic() + 4
        frame = None
        while time.monotonic() < until:
            received.extend(port.read(max(1, port.in_waiting)))
            offset = received.find(b'FERC')
            if offset < 0 or len(received) < offset+11:
                continue
            length = int.from_bytes(received[offset+5:offset+7], 'little')
            if length > 1024:
                continue
            if len(received) >= offset+11+length:
                frame = bytes(received[offset:offset+11+length])
                break
    if frame is None:
        raise TimeoutError(f'No complete FERC response; {len(received)} bytes received')
    response = parse_response(frame)
    if response['status'] != 0:
        raise RuntimeError(f'MCU status {response["status"]}')
    report.update(status='PASS_STM32_UART_PROTOCOL', response=response,
                  bytes_in_response_frame=len(frame), checksum='PASS',
                  inference_parity='NOT_EVALUATED_IN_THIS_COMMUNICATION_CHECK')
    exit_code = 0
except Exception as error:
    report.update(status='FAIL_STM32_UART_PROTOCOL', error=f'{type(error).__name__}: {error}')
finally:
    artifacts = {'request.bin': request, 'passive.bin': passive, 'response-stream.bin': bytes(received)}
    for name, data in artifacts.items():
        (OUT / name).write_bytes(data)
    report.update(exit_code=exit_code, bytes_received=len(received),
                  passive_bytes=len(passive),
                  artifacts={str((OUT / name).relative_to(ROOT)): hashlib.sha256(data).hexdigest()
                             for name, data in artifacts.items()})
    REPORT.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8', newline='\n')
    print(json.dumps({k: report[k] for k in ('status', 'port', 'baud', 'bytes_received', 'exit_code')}, indent=2))
    if 'error' in report:
        print(report['error'])
raise SystemExit(exit_code)
