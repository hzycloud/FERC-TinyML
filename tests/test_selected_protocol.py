import struct

import pytest

from ferc_tinyml.stm32_protocol import (
    INPUT_BYTES, build_benchmark_request, checksum,
    parse_benchmark_response, parse_response,
)


def response(mode=3):
    payload = struct.pack('<6B6Bi4I', 0, mode, 1, 4, 1, 2,
                          5, 4, 3, 2, 1, 0, -123, 43648,
                          123456, 72000000, 768)
    return (b'FERC\x02' + struct.pack('<HI', len(payload), checksum(payload))
            + payload)


@pytest.mark.parametrize('mode', ['B0', 'B1', 'B2', 'P', 'full'])
def test_benchmark_request_selects_one_mode(mode):
    frame = build_benchmark_request(bytes(INPUT_BYTES), mode)
    assert frame[:5] == b'FERC\x02'
    assert struct.unpack_from('<H', frame, 5)[0] == INPUT_BYTES + 1
    assert frame[11] == ['B0', 'B1', 'B2', 'P', 'full'].index(mode)
    assert checksum(frame[11:]) == struct.unpack_from('<I', frame, 7)[0]


def test_benchmark_parser_and_legacy_version_are_separate():
    result = parse_benchmark_response(response())
    assert result['mode'] == 'P'
    assert result['evidence'] == [5, 4, 3, 2, 1, 0]
    assert result['terminal_score_q15'] == -123
    assert result['cycles'] == 123456
    assert result['clock_hz'] == 72000000
    assert result['stack_high_water_bytes'] == 768
    with pytest.raises(ValueError, match='version'):
        parse_response(response())


@pytest.mark.parametrize('frame', [response()[:-1], response()+b'x',
                                   response(5)])
def test_benchmark_parser_rejects_malformed_frames(frame):
    with pytest.raises(ValueError):
        parse_benchmark_response(frame)


def test_benchmark_parser_checks_checksum_and_version():
    frame = bytearray(response())
    frame[-1] ^= 1
    with pytest.raises(ValueError, match='checksum'):
        parse_benchmark_response(frame)
    frame = bytearray(response())
    frame[4] = 1
    with pytest.raises(ValueError, match='version'):
        parse_benchmark_response(frame)
    with pytest.raises(ValueError):
        build_benchmark_request(bytes(3), 'full')
    with pytest.raises(ValueError):
        build_benchmark_request(bytes(INPUT_BYTES), 'unknown')
