"""Measure the complete STM32 policy on deterministic MotionSense test rows."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import serial

from ferc_tinyml.complete_firmware import (
    _build_host_evidence_tool,
    _host_evidence,
    _policy_parameters,
    _routes,
)
from ferc_tinyml.models import load_int8
from ferc_tinyml.stm32_protocol import build_request, parse_response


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


def summarize(values):
    values = np.asarray(values, dtype=np.float64)
    return {
        'mean_cycles': float(values.mean()),
        'std_cycles': float(values.std(ddof=1)),
        'min_cycles': int(values.min()),
        'p50_cycles': float(np.quantile(values, .50)),
        'p95_cycles': float(np.quantile(values, .95)),
        'max_cycles': int(values.max()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', default='COM4')
    parser.add_argument('--baud', type=int, default=115200)
    parser.add_argument('--samples', type=int, default=100)
    parser.add_argument('--only-sample', type=int)
    parser.add_argument(
        '--prepared', type=Path,
        default=Path('data/prepared/motionsense'))
    parser.add_argument(
        '--p2-run', type=Path,
        default=Path('results/m5-motionsense-five-seed-p2-s42'))
    parser.add_argument(
        '--m2-run', type=Path,
        default=Path('results/m5-motionsense-five-seed-m2-s42'))
    parser.add_argument(
        '--output', type=Path,
        default=Path('reports/stm32_complete_test_sample.json'))
    args = parser.parse_args()
    if args.samples < 4:
        parser.error('--samples must be at least four')

    quantization = json.loads(
        (args.p2_run / 'export' / 'quantization.json').read_text(
            encoding='utf-8'))
    with np.load(args.prepared / 'windows.npz', allow_pickle=False) as data:
        test = data['role'].astype(str) == 'test'
        x = (data['x'][test] - data['mean']) / data['scale']
        labels = data['y'][test].astype(np.int64)
        ids = data['ids'][test].astype(str)
        subjects = data['subject'][test].astype(np.int64)
    indices = np.unique(np.rint(np.linspace(
        0, len(x) - 1, args.samples)).astype(np.int64))
    x = x[indices]
    labels = labels[indices]
    ids = ids[indices]
    subjects = subjects[indices]
    input_q = np.clip(
        np.rint(
            x / float(quantization['input_scale'])
            + int(quantization['input_zero_point'])
        ),
        0,
        255,
    ).astype(np.uint8)
    if args.only_sample is not None:
        if not 0 <= args.only_sample < len(input_q):
            parser.error('--only-sample is outside the selected sample')
        keep = [args.only_sample]
        x = x[keep]
        labels = labels[keep]
        ids = ids[keep]
        subjects = subjects[keep]
        input_q = input_q[keep]
        indices = indices[keep]
    thresholds, frozen, parameters = _policy_parameters(
        args.p2_run, args.m2_run)
    model = load_int8(args.p2_run / 'export').eval()
    host_tool = _build_host_evidence_tool(
        Path('firmware/stm32f103/generated'))
    evidence_q = _host_evidence(x, quantization, host_tool)
    generated_policy = json.loads(
        (Path('firmware/stm32f103/generated/fixed_policy.json')).read_text(
            encoding='utf-8'))
    costs = np.asarray(model.cost_profile(), dtype=np.int64)
    budget = int(thresholds['budget']['per_sample_macs'])
    expected_record, expected_corrected_scores, expected_base, expected_corrected = _routes(
        evidence_q, parameters, costs, budget, thresholds['eefp_active'])
    expected_thresholds = generated_policy['cic_thresholds_logit_q15']

    variant_rows = {
        'B0': {'cycles': [], 'predictions': [], 'accepted': []},
        'B1': {'cycles': [], 'predictions': [], 'accepted': []},
        'B2': {'cycles': [], 'predictions': [], 'accepted': []},
        'P': {'cycles': [], 'predictions': [], 'accepted': []},
    }
    stack = []
    clock_values = []
    exits = {name: [] for name in variant_rows}
    parity_mismatches = []
    with serial.Serial(
        args.port, args.baud, timeout=3,
        rtscts=False, dsrdtr=False,
    ) as port:
        for index in range(min(4, len(input_q))):
            clock_values.append(
                exchange(port, input_q[index])['clock_hz'])
        for index, input_window in enumerate(input_q):
            response = exchange(port, input_window)
            if response['status'] != 0:
                raise RuntimeError(
                    f'Firmware error {response["status"]} at sample {index}')
            stack.append(response['stack_high_water_bytes'])
            clock_values.append(response['clock_hz'])
            for variant, row in variant_rows.items():
                actual = response['variants'][variant]
                row['cycles'].append(actual['cycles'])
                row['predictions'].append(actual['prediction'])
                row['accepted'].append(actual['accepted'])
                exits[variant].append(actual['exit_index'])
            maximum_exit = int(max(
                expected_base['exits'][index],
                expected_corrected['exits'][index],
            ))
            expected_variants = {
                'B0': (expected_base, True),
                'B1': (expected_corrected, True),
                'B2': (
                    expected_base,
                    expected_base['terminal_logits_q15'][index] <=
                    expected_thresholds['base'],
                ),
                'P': (
                    expected_corrected,
                    expected_corrected['terminal_logits_q15'][index] <=
                    expected_thresholds['corrected'],
                ),
            }
            comparisons = {
                'evidence': response['evidence'][:maximum_exit + 1] ==
                evidence_q[:maximum_exit + 1, index].tolist(),
                'features': response['features_q15'][:maximum_exit + 1] ==
                expected_record['features'][
                    :maximum_exit + 1, index].tolist(),
                'base_scores': response['base_scores_q15'][
                    :maximum_exit + 1] == expected_record[
                        'base_scores_q15'][:maximum_exit + 1, index].tolist(),
                'corrected_scores': response['corrected_scores_q15'][
                    :maximum_exit + 1] ==
                expected_corrected_scores['scores_q15'][
                    :maximum_exit + 1, index].tolist(),
            }
            for variant, (route, accepted) in expected_variants.items():
                actual = response['variants'][variant]
                comparisons[f'{variant}_exit'] = (
                    actual['exit_index'] == route['exits'][index])
                comparisons[f'{variant}_prediction'] = (
                    actual['prediction'] == route['predictions'][index])
                comparisons[f'{variant}_accepted'] = (
                    actual['accepted'] == int(accepted))
                comparisons[f'{variant}_terminal_score'] = (
                    actual['terminal_score_q15'] == (
                        int(route['terminal_logits_q15'][index])
                        if variant in {'B2', 'P'} else 0))
            failed = [
                name for name, passed in comparisons.items() if not passed
            ]
            if failed:
                parity_mismatches.append({
                    'sample': index,
                    'failed': failed,
                    'actual': {
                        name: dict(value) if isinstance(value, dict) else value
                        for name, value in response['variants'].items()
                    },
                    'expected': {
                        name: {
                            'exit_index': int(route['exits'][index]),
                            'prediction': int(route['predictions'][index]),
                            'accepted': int(accepted),
                            'terminal_score_q15': int(
                                route['terminal_logits_q15'][index]),
                        }
                        for name, (route, accepted) in expected_variants.items()
                    },
                })

    clocks = sorted(set(clock_values))
    if len(clocks) != 1:
        raise RuntimeError(f'Firmware clock changed during run: {clocks}')
    clock_hz = clocks[0]
    metrics = {}
    for variant, row in variant_rows.items():
        predictions = np.asarray(row['predictions'])
        accepted = np.asarray(row['accepted'], dtype=bool)
        errors = predictions != labels
        metrics[variant] = {
            **summarize(row['cycles']),
            'mean_latency_ms_nominal': float(
                np.mean(row['cycles']) / clock_hz * 1000.),
            'p95_latency_ms_nominal': float(
                np.quantile(row['cycles'], .95) / clock_hz * 1000.),
            'exit_counts': np.bincount(
                np.asarray(exits[variant]), minlength=3).tolist(),
            'acceptance_rate': float(accepted.mean()),
            'selective_risk': (
                float(errors[accepted].mean()) if accepted.any() else None),
            'decision_parity_scope': (
                'checked over all sampled windows in fixed_policy_parity'),
        }
    result = {
        'status': (
            'PASS_STM32_TEST_SAMPLE_BENCHMARK'
            if not parity_mismatches
            else 'FAIL_STM32_TEST_SAMPLE_BENCHMARK'
        ),
        'scope': 'descriptive hardware timing sample; no new risk conclusion',
        'port': args.port,
        'baud': args.baud,
        'sample_count': len(input_q),
        'sampling_rule': (
            'evenly spaced deterministic indices over the fixed test role'),
        'test_indices': indices.tolist(),
        'ids': ids.tolist(),
        'subjects': subjects.tolist(),
        'labels': labels.tolist(),
        'prepared_sha256': hashlib.sha256(
            (args.prepared / 'windows.npz').read_bytes()).hexdigest(),
        'quantization_source_sha256': hashlib.sha256(
            (args.p2_run / 'export' / 'quantization.json').read_bytes()
        ).hexdigest(),
        'clock_hz_observed': clock_hz,
        'clock_source': 'clock frequency reported by firmware RCC state',
        'metrics': metrics,
        'fixed_policy_parity': {
            'status': (
                'PASS' if not parity_mismatches else 'FAIL'),
            'sample_count': len(input_q),
            'mismatches': parity_mismatches,
        },
        'stack_high_water_bytes': {
            'min': int(min(stack)),
            'max': int(max(stack)),
            'reserved': 2048,
            'within_reserve': max(stack) <= 2048,
        },
        'energy': 'NOT_MEASURED',
        'hardware': {
            'board': 'STM32F103C8T6',
            'complete_policy_on_device': True,
            'cycles': 'MEASURED_DWT',
            'latency': 'DERIVED_FROM_MEASURED_CYCLES_AND_REPORTED_CLOCK',
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, indent=2))
    if parity_mismatches:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
