"""Binary UART protocol used by the STM32 complete-policy firmware."""
import re
import struct

import numpy as np

PROTOCOL_VERSION = 1
INPUT_BYTES = 1152
RESULT_BYTES = 238
BENCHMARK_MODES = ('B0', 'B1', 'B2', 'P', 'full')
BENCHMARK_RESULT_BYTES = 32


def checksum(payload):
    return sum(int(value) for value in payload) & 0xFFFFFFFF


def build_request(input_q):
    input_q = bytes(input_q)
    if len(input_q) != INPUT_BYTES:
        raise ValueError(f'Firmware request requires {INPUT_BYTES} bytes')
    return (
        b'FERC'
        + bytes([PROTOCOL_VERSION])
        + struct.pack('<H', len(input_q))
        + struct.pack('<I', checksum(input_q))
        + input_q
    )


def parse_response(frame):
    frame = bytes(frame)
    if len(frame) < 11 or frame[:4] != b'FERC':
        raise ValueError('Invalid firmware response header')
    if frame[4] != PROTOCOL_VERSION:
        raise ValueError('Unexpected firmware protocol version')
    length = struct.unpack_from('<H', frame, 5)[0]
    expected = struct.unpack_from('<I', frame, 7)[0]
    payload = frame[11:11 + length]
    if len(payload) != length or len(frame) != 11 + length:
        raise ValueError('Truncated firmware response')
    if checksum(payload) != expected:
        raise ValueError('Firmware response checksum mismatch')
    if length != RESULT_BYTES:
        raise ValueError(
            f'Unexpected firmware payload length: {length}')

    offset = 0
    result = {'status': payload[offset]}
    offset += 1
    result['evidence'] = np.frombuffer(
        payload[offset:offset + 18], dtype=np.uint8).reshape(3, 6).tolist()
    offset += 18
    result['predictions'] = list(payload[offset:offset + 3])
    offset += 3
    result['base_scores_q15'] = list(struct.unpack_from(
        '<3i', payload, offset))
    offset += 12
    result['corrected_scores_q15'] = list(struct.unpack_from(
        '<3i', payload, offset))
    offset += 12
    result['features_q15'] = [
        list(struct.unpack_from('<9i', payload, offset + index * 36))
        for index in range(3)
    ]
    offset += 108
    result['prefix_cycles'] = list(struct.unpack_from(
        '<3I', payload, offset))
    offset += 12
    result['stack_high_water_bytes'] = struct.unpack_from(
        '<I', payload, offset)[0]
    offset += 4
    result['clock_hz'] = struct.unpack_from('<I', payload, offset)[0]
    offset += 4
    variants = {}
    for name in ('B0', 'B1', 'B2', 'P'):
        exit_index, prediction, accepted, score_calls = payload[
            offset:offset + 4]
        terminal_score, backbone_macs, cycles = struct.unpack_from(
            '<iII', payload, offset + 4)
        variants[name] = {
            'exit_index': exit_index,
            'prediction': prediction,
            'accepted': accepted,
            'score_calls': score_calls,
            'terminal_score_q15': terminal_score,
            'backbone_macs': backbone_macs,
            'cycles': cycles,
        }
        offset += 16
    if offset != RESULT_BYTES:
        raise ValueError('Firmware response parser offset mismatch')
    result['variants'] = variants
    return result


def build_benchmark_request(input_q, mode):
    """Version 2 executes exactly one method for matched MCU timing."""
    input_q = bytes(input_q)
    if len(input_q) != INPUT_BYTES or mode not in BENCHMARK_MODES:
        raise ValueError('Invalid benchmark input length or mode')
    payload = bytes([BENCHMARK_MODES.index(mode)]) + input_q
    return (b'FERC\x02' + struct.pack('<HI', len(payload), checksum(payload))
            + payload)


def parse_benchmark_response(frame):
    frame = bytes(frame)
    if len(frame) < 11 or frame[:4] != b'FERC':
        raise ValueError('Invalid benchmark response header')
    if frame[4] != 2:
        raise ValueError('Unexpected benchmark protocol version')
    length, expected = struct.unpack_from('<HI', frame, 5)
    if length != BENCHMARK_RESULT_BYTES or len(frame) != 11 + length:
        raise ValueError('Invalid benchmark response length')
    payload = frame[11:]
    if checksum(payload) != expected:
        raise ValueError('Benchmark response checksum mismatch')
    status, mode, exit_index, prediction, accepted, calls = payload[:6]
    if mode >= len(BENCHMARK_MODES) or exit_index >= 3 or prediction >= 6:
        raise ValueError('Invalid benchmark decision')
    if accepted > 1 or calls > 3:
        raise ValueError('Invalid benchmark gate or score count')
    score, macs, cycles, clock, stack = struct.unpack_from('<i4I', payload, 12)
    return dict(status=status, mode=BENCHMARK_MODES[mode],
                exit_index=exit_index, prediction=prediction, accepted=accepted,
                score_calls=calls, evidence=list(payload[6:12]),
                terminal_score_q15=score, backbone_macs=macs, cycles=cycles,
                clock_hz=clock, stack_high_water_bytes=stack)


def parse_c_array(source, name):
    pattern = re.compile(
        rf'\b{re.escape(name)}(?:\s*\[[^=;]+\])?\s*=\s*\{{(.*?)\}};',
        re.DOTALL,
    )
    match = pattern.search(source)
    if not match:
        raise ValueError(f'C array not found: {name}')
    return np.asarray(
        [int(value) for value in re.findall(r'-?\d+', match.group(1))],
        dtype=np.int64,
    )
