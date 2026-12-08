"""Run a prepared UART-v2 replay and verify every selected STM32 decision."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import serial

from ferc_tinyml.stm32_protocol import (
    BENCHMARK_MODES,
    BENCHMARK_RESULT_BYTES,
    INPUT_BYTES,
    parse_benchmark_response,
)


ROOT = Path(__file__).resolve().parents[1]
REQUEST_BYTES = 11 + 1 + INPUT_BYTES
WARMUP_REQUESTS = 100
EXPECTED_WINDOWS = 4698
EXPECTED_MEASUREMENTS = EXPECTED_WINDOWS * len(BENCHMARK_MODES)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_exact(port, length):
    data = bytearray()
    while len(data) < length:
        chunk = port.read(length - len(data))
        if not chunk:
            raise TimeoutError(
                f'UART timeout after {len(data)}/{length} bytes')
        data.extend(chunk)
    return bytes(data)


def exchange(port, request):
    port.reset_input_buffer()
    if port.write(request) != len(request):
        raise RuntimeError('Incomplete UART request')
    port.flush()
    header = read_exact(port, 11)
    length = int.from_bytes(header[5:7], 'little')
    if header[:4] != b'FERC' or header[4] != 2:
        raise ValueError('Invalid UART v2 response header')
    if length != BENCHMARK_RESULT_BYTES:
        raise ValueError(f'Unexpected UART v2 payload length: {length}')
    return parse_benchmark_response(header + read_exact(port, length))


def load_expected(path):
    with Path(path).open(encoding='utf-8', newline='') as stream:
        rows = {}
        for item in csv.DictReader(stream):
            row = int(item['row'])
            mode = int(item['mode'])
            if not 0 <= mode < len(BENCHMARK_MODES) or (row, mode) in rows:
                raise ValueError('Invalid or duplicate expected decision')
            rows[(row, mode)] = {
                key: int(item[key])
                for key in (
                    'row', 'mode', 'exit_index', 'prediction', 'accepted',
                    'score_calls', 'terminal_score_q15', 'backbone_macs',
                )
            }
    expected_keys = {
        (row, mode)
        for row in range(EXPECTED_WINDOWS)
        for mode in range(len(BENCHMARK_MODES))
    }
    if set(rows) != expected_keys:
        raise ValueError('Expected CSV does not cover 4,698 windows x 5 modes')
    return rows


def build_measurement_plan(request_data, expected):
    data = Path(request_data).read_bytes() if isinstance(request_data, (str, Path)) else bytes(request_data)
    if len(data) % REQUEST_BYTES:
        raise ValueError('Request stream length is not a whole number of frames')
    frames = [
        data[offset:offset + REQUEST_BYTES]
        for offset in range(0, len(data), REQUEST_BYTES)
    ]
    window_count, remainder = divmod(len(expected), len(BENCHMARK_MODES))
    if remainder or set(expected) != {
        (row, mode)
        for row in range(window_count)
        for mode in range(len(BENCHMARK_MODES))
    }:
        raise ValueError('Expected decisions do not form complete rows')
    expected_measurements = window_count * len(BENCHMARK_MODES)
    if len(frames) != WARMUP_REQUESTS + expected_measurements:
        raise ValueError('Request stream has an unexpected frame count')
    warmups = frames[:WARMUP_REQUESTS]
    warmup_input = warmups[0][12:]
    for index, frame in enumerate(warmups):
        expected_mode = index // 20
        if (
            frame[:5] != b'FERC\x02'
            or frame[11] != expected_mode
            or frame[12:] != warmup_input
        ):
            raise ValueError('Invalid warm-up request ordering')
    plan = []
    for measured_index, frame in enumerate(frames[WARMUP_REQUESTS:]):
        row, offset = divmod(measured_index, len(BENCHMARK_MODES))
        mode = (row + offset) % len(BENCHMARK_MODES)
        if frame[:5] != b'FERC\x02' or frame[11] != mode:
            raise ValueError('Measured request mode rotation drift')
        plan.append({
            'row': row,
            'mode': mode,
            'request': frame,
            'expected': expected[(row, mode)],
        })
    return plan


def decision_mismatches(actual, expected):
    expected_mode = BENCHMARK_MODES[expected['mode']]
    fields = {
        'mode': expected_mode,
        'exit_index': expected['exit_index'],
        'prediction': expected['prediction'],
        'accepted': expected['accepted'],
        'score_calls': expected['score_calls'],
        'terminal_score_q15': expected['terminal_score_q15'],
        'backbone_macs': expected['backbone_macs'],
    }
    return [
        name for name, value in fields.items()
        if actual[name] != value
    ]


def summarize(values):
    array = np.asarray(values, dtype=np.float64)
    return {
        'count': int(array.size),
        'mean': float(array.mean()),
        'min': float(array.min()),
        'p50': float(np.quantile(array, .50)),
        'p95': float(np.quantile(array, .95)),
        'max': float(array.max()),
    }


def summarize_device_rows(rows):
    result = {}
    for mode in BENCHMARK_MODES:
        selected = [row for row in rows if row['mode'] == mode]
        cycles = [row['cycles'] for row in selected]
        stack = [row['stack_high_water_bytes'] for row in selected]
        accepted = np.asarray(
            [row['accepted'] for row in selected], dtype=bool)
        predictions = np.asarray(
            [row['prediction'] for row in selected], dtype=np.int64)
        labels = np.asarray(
            [row['label'] for row in selected], dtype=np.int64)
        exits = np.bincount(
            np.asarray(
                [row['exit_index'] for row in selected], dtype=np.int64),
            minlength=3,
        )
        clock_hz = selected[0]['clock_hz'] if selected else None
        cycle_summary = summarize(cycles) if cycles else None
        result[mode] = {
            'sample_count': len(selected),
            'accepted_count': int(accepted.sum()),
            'acceptance_rate': float(accepted.mean()) if selected else None,
            'coverage': float(accepted.mean()) if selected else None,
            'selective_risk': (
                float((predictions[accepted] != labels[accepted]).mean())
                if selected and accepted.any() else None),
            'exit_counts': exits.tolist(),
            'clock_hz': clock_hz,
            'cycles': cycle_summary,
            'mean_latency_ms_nominal': (
                cycle_summary['mean'] / clock_hz * 1000.
                if cycle_summary else None),
            'p95_latency_ms_nominal': (
                cycle_summary['p95'] / clock_hz * 1000.
                if cycle_summary else None),
            'stack_high_water_bytes': summarize(stack) if stack else None,
            'energy': 'NOT_MEASURED',
        }
    return result


def load_windows(path):
    with Path(path).open(encoding='utf-8', newline='') as stream:
        rows = {
            int(item['row']): {
                'id': item['id'],
                'subject': int(item['subject']),
                'label': int(item['label']),
            }
            for item in csv.DictReader(stream)
        }
    if set(rows) != set(range(EXPECTED_WINDOWS)):
        raise ValueError('Window metadata does not cover all frozen rows')
    return rows


def write_rows(path, rows):
    fields = [
        'request_index', 'row', 'id', 'subject', 'label', 'mode',
        'status', 'exit_index', 'prediction', 'accepted', 'score_calls',
        'terminal_score_q15', 'backbone_macs', 'cycles', 'clock_hz',
        'stack_high_water_bytes',
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(
            stream, fieldnames=fields, lineterminator='\n',
            extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', default='COM4')
    parser.add_argument('--baud', type=int, default=115200)
    parser.add_argument(
        '--prepared', type=Path,
        default=ROOT / 'results/selected-replay')
    parser.add_argument(
        '--selected-report', type=Path,
        default=ROOT / 'reports/selected_replay.json')
    parser.add_argument(
        '--deploy-report', type=Path,
        default=ROOT / 'reports/stm32_selected_deploy.json')
    parser.add_argument('--limit', type=int)
    parser.add_argument(
        '--output', type=Path,
        default=ROOT / 'reports/stm32_selected_device_replay.json')
    parser.add_argument(
        '--raw', type=Path,
        default=ROOT / 'results/selected-replay/device-selected-responses.csv')
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error('--limit must be positive')

    expected = load_expected(args.prepared / 'expected-c-decisions.csv')
    plan = build_measurement_plan(
        args.prepared / 'requests-v2.bin', expected)
    windows = load_windows(args.prepared / 'windows.csv')
    selected_report = json.loads(
        args.selected_report.read_text(encoding='utf-8'))
    deploy_report = json.loads(
        args.deploy_report.read_text(encoding='utf-8'))
    if selected_report['status'] != 'PASS_SELECTED_HOST_REPLAY':
        raise ValueError('Host selected replay has not passed')
    if selected_report['working_tree_dirty']:
        raise ValueError('Host replay provenance was not clean')
    if deploy_report['firmware']['program'] != 'PASS' or \
            deploy_report['firmware']['verify'] != 'PASS':
        raise ValueError('Selected firmware program/verify did not pass')
    if selected_report['selected_firmware_sha256'] != \
            deploy_report['firmware']['binary_sha256']:
        raise ValueError('Prepared replay and programmed firmware differ')

    requested = min(args.limit or len(plan), len(plan))
    measured_rows, mismatches = [], []
    clocks, warmup_stack = [], []
    source_commit = subprocess.check_output(
        ['git', '-C', str(ROOT), 'rev-parse', 'HEAD'],
        text=True).strip()
    working_tree_dirty = bool(subprocess.check_output(
        ['git', '-C', str(ROOT), 'status', '--porcelain'],
        text=True).strip())
    report = {
        'status': 'RUNNING_STM32_SELECTED_REPLAY',
        'source_commit': source_commit,
        'working_tree_dirty': working_tree_dirty,
        'port': args.port,
        'baud': args.baud,
        'requested_measurements': requested,
        'completed_measurements': 0,
        'full_cohort': requested == len(plan),
        'firmware_sha256': deploy_report['firmware']['binary_sha256'],
        'prepared_report': str(args.selected_report),
        'prepared_report_sha256': sha256(args.selected_report),
        'requests_sha256': sha256(args.prepared / 'requests-v2.bin'),
        'expected_sha256': sha256(
            args.prepared / 'expected-c-decisions.csv'),
        'warmup_requests': WARMUP_REQUESTS,
        'decision_parity': 'PENDING',
        'energy': 'NOT_MEASURED',
        'latency_scope': (
            'DWT cycles measured around one selected method; milliseconds '
            'are derived from the clock reported by the MCU'),
    }
    error = None
    try:
        with serial.Serial(
            args.port, args.baud, timeout=5,
            rtscts=False, dsrdtr=False,
        ) as port:
            port.reset_input_buffer()
            warmup_data = (
                args.prepared / 'requests-v2.bin').read_bytes()
            for index in range(WARMUP_REQUESTS):
                offset = index * REQUEST_BYTES
                response = exchange(
                    port, warmup_data[offset:offset + REQUEST_BYTES])
                expected_mode = BENCHMARK_MODES[index // 20]
                if response['status'] != 0 or response['mode'] != expected_mode:
                    raise RuntimeError(
                        f'Warm-up failure at {index}: {response}')
                clocks.append(response['clock_hz'])
                warmup_stack.append(response['stack_high_water_bytes'])

            for index, item in enumerate(plan[:requested]):
                response = exchange(port, item['request'])
                if response['status'] != 0:
                    raise RuntimeError(
                        f'Firmware status {response["status"]} '
                        f'at measured request {index}')
                failed = decision_mismatches(response, item['expected'])
                metadata = windows[item['row']]
                measured_rows.append({
                    'request_index': index,
                    'row': item['row'],
                    'id': metadata['id'],
                    'subject': metadata['subject'],
                    'label': metadata['label'],
                    **response,
                })
                clocks.append(response['clock_hz'])
                if failed:
                    mismatches.append({
                        'request_index': index,
                        'row': item['row'],
                        'mode': response['mode'],
                        'fields': failed,
                        'actual': response,
                        'expected': item['expected'],
                    })
                    if len(mismatches) == 20:
                        raise RuntimeError(
                            'Stopped after 20 parity mismatches')
                if (index + 1) % 500 == 0:
                    print(
                        f'progress={index + 1}/{requested}',
                        flush=True,
                    )
    except Exception as caught:
        error = f'{type(caught).__name__}: {caught}'

    write_rows(args.raw, measured_rows)
    clocks_unique = sorted(set(clocks))
    if error is None and len(clocks_unique) != 1:
        error = f'MCU clock changed during replay: {clocks_unique}'
    if error is None and mismatches:
        error = f'{len(mismatches)} decision mismatch(es)'
    if error is None:
        report['status'] = (
            'PASS_STM32_SELECTED_FULL_REPLAY'
            if requested == len(plan)
            else 'PASS_STM32_SELECTED_PARTIAL_REPLAY'
        )
        report['decision_parity'] = 'PASS'
    else:
        report['status'] = 'FAIL_STM32_SELECTED_REPLAY'
        report['decision_parity'] = 'FAIL'
        report['error'] = error
    report.update({
        'completed_measurements': len(measured_rows),
        'parity_mismatches': mismatches,
        'clock_hz': clocks_unique[0] if len(clocks_unique) == 1 else None,
        'metrics': (
            summarize_device_rows(measured_rows)
            if measured_rows else {}
        ),
        'warmup_stack_high_water_bytes': {
            'min': min(warmup_stack) if warmup_stack else None,
            'max': max(warmup_stack) if warmup_stack else None,
            'reserved': deploy_report['build']['reserved_stack_bytes'],
        },
        'raw_csv': str(args.raw),
        'raw_csv_sha256': sha256(args.raw),
    })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2) + '\n',
        encoding='utf-8',
        newline='\n',
    )
    print(json.dumps({
        'status': report['status'],
        'completed_measurements': report['completed_measurements'],
        'decision_parity': report['decision_parity'],
        'clock_hz': report['clock_hz'],
        'energy': report['energy'],
    }, indent=2))
    return 0 if error is None else 1


if __name__ == '__main__':
    raise SystemExit(main())
