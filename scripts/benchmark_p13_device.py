"""Replay the frozen 4,698-window cohort on the P13 device firmware."""
import argparse
import json
from pathlib import Path
import subprocess

import pandas as pd

from benchmark_selected_replay import (
    BENCHMARK_MODES,
    WARMUP_REQUESTS,
    build_measurement_plan,
    decision_mismatches,
    exchange,
    load_windows,
    sha256,
    summarize_device_rows,
    write_rows,
)
import serial


ROOT = Path(__file__).resolve().parents[1]
PREPARED = ROOT / 'results/selected-replay'
HOST_DECISIONS = ROOT / 'results/p13/parity/host_q15_decisions.csv'
P13_FIRMWARE = ROOT / 'results/p13/firmware_build/firmware.bin'


def load_expected():
    frame = pd.read_csv(HOST_DECISIONS)
    mode_index = {name: index for index, name in enumerate(BENCHMARK_MODES)}
    rows = {}
    for item in frame.to_dict('records'):
        key = (int(item['row']), mode_index[item['mode']])
        if key in rows:
            raise ValueError(f'duplicate expected decision: {key}')
        rows[key] = {
            'mode': key[1],
            'exit_index': int(item['exit_index']),
            'prediction': int(item['prediction']),
            'accepted': int(item['accepted']),
            'score_calls': int(item['score_calls']),
            'terminal_score_q15': int(item['terminal_score_q15']),
            'backbone_macs': int(item['backbone_macs']),
        }
    expected_keys = {
        (row, mode)
        for row in range(4698)
        for mode in range(len(BENCHMARK_MODES))
    }
    if set(rows) != expected_keys:
        raise ValueError('host decision table does not cover 4,698 x 5')
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', default='COM4')
    parser.add_argument('--baud', type=int, default=115200)
    parser.add_argument('--limit', type=int)
    parser.add_argument(
        '--output', type=Path,
        default=ROOT / 'reports/p13/stm32_device_replay.json',
    )
    parser.add_argument(
        '--raw', type=Path,
        default=ROOT / 'results/p13/hardware_validation/device_p13_responses.csv',
    )
    args = parser.parse_args()
    expected = load_expected()
    plan = build_measurement_plan(
        PREPARED / 'requests-v2.bin', expected
    )
    windows = load_windows(PREPARED / 'windows.csv')
    requested = min(args.limit or len(plan), len(plan))
    measured = []
    mismatches = []
    clocks = []
    stacks = []
    with serial.Serial(
        args.port, args.baud, timeout=5, rtscts=False, dsrdtr=False
    ) as port:
        port.reset_input_buffer()
        requests = (PREPARED / 'requests-v2.bin').read_bytes()
        for index in range(WARMUP_REQUESTS):
            offset = index * 1164
            response = exchange(port, requests[offset:offset + 1164])
            expected_mode = BENCHMARK_MODES[index // 20]
            if response['status'] != 0 or response['mode'] != expected_mode:
                raise RuntimeError(f'warmup failure {index}: {response}')
            clocks.append(response['clock_hz'])
            stacks.append(response['stack_high_water_bytes'])
        for index, item in enumerate(plan[:requested]):
            response = exchange(port, item['request'])
            actual = {**response}
            failed = decision_mismatches(actual, item['expected'])
            metadata = windows[item['row']]
            row = {
                'request_index': index,
                'row': item['row'],
                'id': metadata['id'],
                'subject': metadata['subject'],
                'label': metadata['label'],
                **actual,
            }
            measured.append(row)
            clocks.append(response['clock_hz'])
            stacks.append(response['stack_high_water_bytes'])
            if failed:
                mismatches.append(dict(
                    request_index=index, row=item['row'], mode=response['mode'],
                    fields=failed, actual=response, expected=item['expected'],
                ))
                if len(mismatches) >= 20:
                    raise RuntimeError('stopped after 20 parity mismatches')
            if (index + 1) % 1000 == 0:
                print(f'progress={index + 1}/{requested}', flush=True)
    write_rows(args.raw, measured)
    clock_values = sorted(set(clocks))
    if len(clock_values) != 1:
        raise RuntimeError(f'clock changed during replay: {clock_values}')
    status = (
        'PASS_P13_STM32_FULL_REPLAY'
        if not mismatches and requested == len(plan)
        else 'PASS_P13_STM32_PARTIAL_REPLAY'
        if not mismatches else 'FAIL_P13_STM32_REPLAY'
    )
    report = dict(
        status=status,
        port=args.port,
        baud=args.baud,
        windows=4698,
        modes=list(BENCHMARK_MODES),
        requested_measurements=requested,
        completed_measurements=len(measured),
        warmup_requests=WARMUP_REQUESTS,
        clock_hz=clock_values[0],
        firmware_sha256=sha256(P13_FIRMWARE),
        prepared_requests_sha256=sha256(PREPARED / 'requests-v2.bin'),
        expected_decisions_sha256=sha256(HOST_DECISIONS),
        decision_parity='PASS' if not mismatches else 'FAIL',
        mismatches=mismatches,
        metrics=summarize_device_rows(measured),
        stack_high_water_bytes={
            'min': min(stacks), 'max': max(stacks),
            'reserved': 2048,
        },
        raw_csv=str(args.raw),
        raw_csv_sha256=sha256(args.raw),
        energy='NOT_MEASURED',
        latency_scope='DWT around selected-policy call; UART and host wait excluded',
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2) + '\n', encoding='utf-8', newline='\n'
    )
    print(json.dumps({
        'status': status,
        'completed': len(measured),
        'decision_parity': report['decision_parity'],
        'metrics': report['metrics'],
        'stack_high_water_bytes': report['stack_high_water_bytes'],
    }, indent=2))
    return 0 if status.startswith('PASS') else 1


if __name__ == '__main__':
    raise SystemExit(main())
