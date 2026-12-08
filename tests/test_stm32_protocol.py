import struct

import numpy as np
import pytest

from ferc_tinyml.stm32_protocol import (
    INPUT_BYTES,
    RESULT_BYTES,
    build_request,
    checksum,
    parse_c_array,
    parse_response,
)


def synthetic_response():
    payload = bytearray(RESULT_BYTES)
    payload[0] = 0
    payload[1:19] = bytes(range(1, 19))
    payload[19:22] = bytes([2, 3, 4])
    struct.pack_into('<3i', payload, 22, 10, 20, 30)
    struct.pack_into('<3i', payload, 34, 11, 21, 31)
    features = list(range(27))
    struct.pack_into('<27i', payload, 46, *features)
    struct.pack_into('<3I', payload, 154, 100, 200, 300)
    struct.pack_into('<I', payload, 166, 512)
    struct.pack_into('<I', payload, 170, 72_000_000)
    offset = 174
    for index in range(4):
        struct.pack_into(
            '<BBBBiII', payload, offset,
            index % 3, index, index % 2, index + 1,
            1000 + index, 2000 + index, 3000 + index,
        )
        offset += 16
    return (
        b'FERC' + bytes([1]) + struct.pack('<H', RESULT_BYTES)
        + struct.pack('<I', checksum(payload)) + bytes(payload)
    )


def test_request_has_header_payload_and_checksum():
    input_q = np.arange(INPUT_BYTES, dtype=np.uint16).astype(np.uint8)
    request = build_request(input_q)
    assert request[:4] == b'FERC'
    assert request[4] == 1
    assert int.from_bytes(request[5:7], 'little') == INPUT_BYTES
    assert int.from_bytes(request[7:11], 'little') == checksum(input_q)
    assert request[11:] == input_q.tobytes()


def test_response_parser_reads_all_fields():
    result = parse_response(synthetic_response())
    assert result['status'] == 0
    assert result['evidence'][0] == list(range(1, 7))
    assert result['base_scores_q15'] == [10, 20, 30]
    assert result['features_q15'][2] == list(range(18, 27))
    assert result['stack_high_water_bytes'] == 512
    assert result['clock_hz'] == 72_000_000
    assert result['variants']['P']['terminal_score_q15'] == 1003
    assert result['variants']['P']['cycles'] == 3003


def test_response_parser_rejects_corrupt_checksum():
    frame = bytearray(synthetic_response())
    frame[-1] ^= 0xFF
    with pytest.raises(ValueError, match='checksum'):
        parse_response(frame)


def test_c_array_parser_handles_nested_numeric_rows():
    values = parse_c_array(
        'const int32_t values[2][2] = {\n {1, -2},\n {3, 4}\n};',
        'values',
    )
    assert values.tolist() == [1, -2, 3, 4]
