"""Mailbox corruption must fail before claiming any device measurement."""
import struct
from pathlib import Path
import sys
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from p15_hardware import decode_header, tcl_path


def test_logged_firmware_paths_accept_json_string_values(tmp_path):
    path = tmp_path / 'image.elf'
    assert tcl_path(str(path)) == tcl_path(path)


def test_short_or_wrong_identity_header_cannot_be_a_measurement():
    with pytest.raises(ValueError):
        decode_header(b'\0' * 63)
    with pytest.raises(ValueError):
        decode_header(struct.pack('<16I', *([0] * 16)))


def test_error_state_or_wrong_clock_is_rejected():
    header = [0x50313542, 1, 2, 0, 8, 0, 72000000, 512] + [0] * 8
    assert decode_header(struct.pack('<16I', *header))['count'] == 8
    header[5] = 1
    with pytest.raises(ValueError):
        decode_header(struct.pack('<16I', *header))
    header[5] = 0; header[6] = 8000000
    with pytest.raises(ValueError):
        decode_header(struct.pack('<16I', *header))
