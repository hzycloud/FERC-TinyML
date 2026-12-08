"""Send an exported golden window to the complete STM32 policy firmware."""
import argparse
import json
from pathlib import Path

import serial

from ferc_tinyml.stm32_protocol import (
    INPUT_BYTES,
    build_request,
    parse_c_array,
    parse_response,
)


def _read_exact(port, length):
    data = bytearray()
    while len(data) < length:
        chunk = port.read(length - len(data))
        if not chunk:
            raise TimeoutError(f'UART timeout after {len(data)}/{length} bytes')
        data.extend(chunk)
    return bytes(data)


def _wait_ready(port):
    marker = b'FERC_READY\n'
    previous_timeout = port.timeout
    port.timeout = .25
    try:
        port.read_until(marker)
    finally:
        port.timeout = previous_timeout


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', default='COM4')
    parser.add_argument('--baud', type=int, default=115200)
    parser.add_argument('--golden-index', type=int, default=0)
    parser.add_argument(
        '--generated',
        type=Path,
        default=Path('firmware/stm32f103/generated'),
    )
    parser.add_argument(
        '--output',
        type=Path,
        default=Path('reports/stm32_complete_golden_acceptance.json'),
    )
    args = parser.parse_args()
    if not 0 <= args.golden_index < 4:
        parser.error('--golden-index must be in [0,3]')

    golden_source = (
        args.generated / 'golden_data.c').read_text(encoding='utf-8')
    policy_source = (
        args.generated / 'policy_data.c').read_text(encoding='utf-8')
    inputs = parse_c_array(
        golden_source, 'ferc_golden_inputs').astype('uint8')
    inputs = inputs.reshape(4, INPUT_BYTES)
    expected = {
        'evidence': parse_c_array(
            policy_source, 'ferc_policy_golden_evidence'
        ).reshape(4, 3, 6),
        'base_scores_q15': parse_c_array(
            policy_source, 'ferc_policy_golden_base_score_q15'
        ).reshape(4, 3),
        'corrected_scores_q15': parse_c_array(
            policy_source, 'ferc_policy_golden_corrected_score_q15'
        ).reshape(4, 3),
        'features_q15': parse_c_array(
            policy_source, 'ferc_policy_golden_features_q15'
        ).reshape(4, 3, 9),
        'exit': parse_c_array(
            policy_source, 'ferc_policy_golden_exit'
        ).reshape(4, 4),
        'prediction': parse_c_array(
            policy_source, 'ferc_policy_golden_label'
        ).reshape(4, 4),
        'accepted': parse_c_array(
            policy_source, 'ferc_policy_golden_accept'
        ).reshape(4, 4),
        'terminal_score_q15': parse_c_array(
            policy_source, 'ferc_policy_golden_terminal_score_q15'
        ).reshape(4, 4),
        'backbone_macs': parse_c_array(
            policy_source, 'ferc_policy_golden_backbone_macs'
        ).reshape(4, 4),
        'score_calls': parse_c_array(
            policy_source, 'ferc_policy_golden_score_calls'
        ).reshape(4, 4),
    }

    index = args.golden_index
    request = build_request(inputs[index])
    with serial.Serial(
        args.port, args.baud, timeout=3,
        rtscts=False, dsrdtr=False,
    ) as port:
        port.reset_input_buffer()
        _wait_ready(port)
        port.write(request)
        port.flush()
        header = _read_exact(port, 11)
        length = int.from_bytes(header[5:7], 'little')
        response = parse_response(header + _read_exact(port, length))

    maximum_visited_exit = int(max(
        expected['exit'][index, 0],
        expected['exit'][index, 1],
    ))
    checks = {
        'status': response['status'] == 0,
        'visited_evidence': response['evidence'][:maximum_visited_exit + 1]
        == expected['evidence'][index, :maximum_visited_exit + 1].tolist(),
        'visited_features': response['features_q15'][:maximum_visited_exit + 1]
        == expected['features_q15'][
            index, :maximum_visited_exit + 1].tolist(),
        'base_scores': response['base_scores_q15'][:maximum_visited_exit + 1]
        == expected['base_scores_q15'][
            index, :maximum_visited_exit + 1].tolist(),
        'corrected_scores': response[
            'corrected_scores_q15'][:maximum_visited_exit + 1]
        == expected['corrected_scores_q15'][
            index, :maximum_visited_exit + 1].tolist(),
        'cycles_nonzero': all(
            variant['cycles'] > 0
            for variant in response['variants'].values()),
        'stack_high_water_recorded': response[
            'stack_high_water_bytes'] > 0,
        'stack_high_water_within_reserve': response[
            'stack_high_water_bytes'] <= 2048,
        'clock_configured': response['clock_hz'] in {
            8_000_000, 72_000_000,
        },
        'prefix_cycles_monotone': all(
            left <= right for left, right in zip(
                response['prefix_cycles'][:maximum_visited_exit + 1],
                response['prefix_cycles'][1:maximum_visited_exit + 1])),
    }
    for variant_index, name in enumerate(('B0', 'B1', 'B2', 'P')):
        actual = response['variants'][name]
        checks[f'{name}_exit'] = (
            actual['exit_index'] == expected['exit'][variant_index, index])
        checks[f'{name}_prediction'] = (
            actual['prediction'] == expected['prediction'][
                variant_index, index])
        checks[f'{name}_accepted'] = (
            actual['accepted'] == expected['accepted'][variant_index, index])
        checks[f'{name}_terminal_score'] = (
            actual['terminal_score_q15'] == expected[
                'terminal_score_q15'][variant_index, index])
        checks[f'{name}_backbone_macs'] = (
            actual['backbone_macs'] == expected[
                'backbone_macs'][variant_index, index])
        checks[f'{name}_score_calls'] = (
            actual['score_calls'] == expected[
                'score_calls'][variant_index, index])

    checks = {
        name: bool(value) for name, value in checks.items()
    }
    status = (
        'PASS_STM32_COMPLETE_GOLDEN'
        if all(checks.values())
        else 'FAIL_STM32_COMPLETE_GOLDEN'
    )
    result = {
        'status': status,
        'port': args.port,
        'baud': args.baud,
        'golden_index': index,
        'checks': checks,
        'response': response,
        'hardware': {
            'board': 'STM32F103C8T6',
            'programmed': 'YES',
            'complete_policy_on_device': all(checks.values()),
            'clock_hz': response['clock_hz'],
            'cycles': 'MEASURED_DWT',
            'stack_high_water_bytes': response[
                'stack_high_water_bytes'],
            'latency': 'DERIVED_FROM_REPORTED_CLOCK',
            'latency_note': (
                'DWT cycles divided by the firmware-reported RCC clock; '
                'UART and host wait excluded'),
            'energy': 'NOT_MEASURED',
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({
        'status': status,
        'checks': checks,
        'cycles': {
            name: value['cycles']
            for name, value in response['variants'].items()
        },
    }, indent=2))
    if status != 'PASS_STM32_COMPLETE_GOLDEN':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
