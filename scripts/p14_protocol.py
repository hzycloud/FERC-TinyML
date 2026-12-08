"""P14 SRAM protocol: raw observations, no absolute energy claim."""
import struct

MODES = ('B0', 'B1', 'B2', 'P', 'full')
MAILBOX_BYTES, INPUT_OFFSET, RESULT_OFFSET, SAMPLE_OFFSET = 11584, 128, 9344, 9536
FIELDS = ('magic version state command mode input_count target_ms expected_input_fnv '
          'clock_hz error calls sample_count elapsed_cycles inference_cycles_low '
          'inference_cycles_high acquisition_cycles decision_fnv input_fnv '
          'stack_high_water sample_capacity sample_interval_cycles config manufacturer '
          'die rounds accepted exit0 exit1 exit2 reserved0 reserved1 reserved2').split()


def fnv1a(data, value=2166136261):
    for byte in data:
        value = ((value ^ byte) * 16777619) & 0xffffffff
    return value


def decision_bytes(row):
    return struct.pack('<4BiI', row['exit_index'], row['prediction'],
                       row['accepted'], row['score_calls'],
                       row['terminal_score_q15'], row['backbone_macs'])


def validate_armed(data, mode, count, target_ms, checksum):
    expected = (0x42343150, 1, 0, 0, mode, count, target_ms, checksum)
    if len(data) != 32 or struct.unpack('<8I', data) != expected:
        raise ValueError('Request header was not verified armed; do not resume')


def decode_capture(data):
    if len(data) != MAILBOX_BYTES:
        raise ValueError('Incomplete mailbox snapshot')
    h = dict(zip(FIELDS, struct.unpack_from('<32I', data)))
    if (h['magic'] != 0x42343150 or h['version'] != 1 or h['state'] != 2 or h['command']
        or h['mode'] > 4 or not 1 <= h['input_count'] <= 8 or h['target_ms'] > 3000
        or h['clock_hz'] != 72000000 or h['error'] or h['sample_capacity'] != 128
        or not 2 <= h['sample_count'] <= 128 or h['config'] != 0x4127
        or h['manufacturer'] != 0x5449 or h['die'] not in (0x2260, 0x2261)
        or not 0 < h['stack_high_water'] <= 2048
        or not h['rounds'] or h['calls'] > 100000 or h['elapsed_cycles'] > 360000000
        or h['calls'] != h['rounds']*h['input_count']
        or h['exit0']+h['exit1']+h['exit2'] != h['calls'] or h['accepted'] > h['calls']
        or h['elapsed_cycles'] <= 0 or h['elapsed_cycles'] < h['target_ms']*72000
        or h['sample_interval_cycles'] != 3600000):
        raise ValueError('Invalid or incomplete P14 result header')
    infer = h['inference_cycles_low'] + (h['inference_cycles_high'] << 32)
    if infer + h['acquisition_cycles'] > h['elapsed_cycles']:
        raise ValueError('Cycle accounting exceeds measured boundary')
    results = []
    for index in range(h['input_count']):
        values = struct.unpack_from('<4BiII6B2x', data, RESULT_OFFSET+24*index)
        row = dict(zip(('exit_index','prediction','accepted','score_calls',
                       'terminal_score_q15','backbone_macs','cycles'), values[:7]))
        if row['exit_index'] > 2 or row['prediction'] > 5 or row['accepted'] > 1:
            raise ValueError('Invalid first-round decision')
        row['evidence'] = list(values[7:])
        results.append(row)
    samples, previous = [], -1
    for index in range(h['sample_count']):
        begin, end, shunt, bus, mask, reserved = struct.unpack_from('<II4H', data, SAMPLE_OFFSET+index*16)
        if (not previous < begin <= end <= h['elapsed_cycles'] or not mask & 8
            or mask & 4 or bus & 0x8000 or reserved):
            raise ValueError('Invalid timestamp, conversion or overflow in raw trace')
        signed = shunt if shunt < 0x8000 else shunt-65536
        samples.append(dict(index=index, begin_cycles=begin, end_cycles=end,
                            shunt_raw=shunt, bus_raw=bus, mask_raw=mask,
                            shunt_uv=signed*2.5, bus_voltage_raw_v=bus*.00125))
        previous = end
    return dict(**h, inference_cycles=infer, first_results=results, samples=samples,
                energy='ABSOLUTE_ENERGY_NOT_ESTABLISHED')
