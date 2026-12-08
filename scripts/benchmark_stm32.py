"""Measure warm DWT cycles for the complete STM32 policy policy."""
import argparse
import json
from pathlib import Path

import numpy as np
import serial

from ferc_tinyml.stm32_protocol import (
    INPUT_BYTES,
    build_request,
    parse_c_array,
    parse_response,
)


def read_exact(port, length):
    data = bytearray()
    while len(data) < length:
        chunk = port.read(length - len(data))
        if not chunk:
            raise TimeoutError(
                f'UART timeout after {len(data)}/{length} bytes')
        data.extend(chunk)
    return bytes(data)


def exchange(port, input_q):
    port.reset_input_buffer()
    port.write(build_request(input_q))
    port.flush()
    header = read_exact(port, 11)
    length = int.from_bytes(header[5:7], 'little')
    return parse_response(header + read_exact(port, length))


def summarize(values, clock_hz):
    values = np.asarray(values, dtype=np.float64)
    return {
        'count': len(values),
        'mean_cycles': float(values.mean()),
        'std_cycles': float(values.std(ddof=1)) if len(values) > 1 else 0.,
        'min_cycles': int(values.min()),
        'p50_cycles': float(np.quantile(values, .50)),
        'p95_cycles': float(np.quantile(values, .95)),
        'max_cycles': int(values.max()),
        'mean_latency_ms_nominal': float(values.mean() / clock_hz * 1000.),
        'p95_latency_ms_nominal': float(
            np.quantile(values, .95) / clock_hz * 1000.),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', default='COM4')
    parser.add_argument('--baud', type=int, default=115200)
    parser.add_argument('--repeats', type=int, default=20)
    parser.add_argument(
        '--generated',
        type=Path,
        default=Path('firmware/stm32f103/generated'),
    )
    parser.add_argument(
        '--output',
        type=Path,
        default=Path('reports/stm32_complete_cycles.json'),
    )
    args = parser.parse_args()
    if args.repeats < 2:
        parser.error('--repeats must be at least two')
    source = (
        args.generated / 'golden_data.c').read_text(encoding='utf-8')
    inputs = parse_c_array(
        source, 'ferc_golden_inputs').astype('uint8').reshape(
            4, INPUT_BYTES)

    samples = {
        'B0': [], 'B1': [], 'B2': [], 'P': [],
    }
    stack_high_water = []
    clock_values = []
    with serial.Serial(
        args.port, args.baud, timeout=3,
        rtscts=False, dsrdtr=False,
    ) as port:
        for index in range(4):
            clock_values.append(
                exchange(port, inputs[index])['clock_hz'])
        for repetition in range(args.repeats):
            for index in range(4):
                response = exchange(port, inputs[index])
                if response['status'] != 0:
                    raise RuntimeError(
                        f'Firmware status {response["status"]} at '
                        f'golden={index} repetition={repetition}')
                for variant in samples:
                    samples[variant].append(
                        response['variants'][variant]['cycles'])
                stack_high_water.append(
                    response['stack_high_water_bytes'])
                clock_values.append(response['clock_hz'])

    clocks = sorted(set(clock_values))
    if len(clocks) != 1:
        raise RuntimeError(f'Firmware clock changed during run: {clocks}')
    clock_hz = clocks[0]
    summary = {
        variant: summarize(values, clock_hz)
        for variant, values in samples.items()
    }
    result = {
        'status': 'PASS_STM32_WARM_CYCLE_BENCHMARK',
        'port': args.port,
        'baud': args.baud,
        'repeats_per_golden': args.repeats,
        'golden_count': 4,
        'measurements_per_variant': args.repeats * 4,
        'clock_hz_observed': clock_hz,
        'clock_source': 'clock frequency reported by firmware RCC state',
        'cold_measurements_discarded': 4,
        'cycles': summary,
        'stack_high_water_bytes': {
            'min': int(min(stack_high_water)),
            'max': int(max(stack_high_water)),
            'reserved': 2048,
            'within_reserve': max(stack_high_water) <= 2048,
        },
        'energy': 'NOT_MEASURED',
        'latency_scope': (
            'DWT cycles are measured; milliseconds are nominal derivations '
            'from the clock frequency reported by the firmware'),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
