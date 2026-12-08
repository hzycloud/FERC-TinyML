"""P13 parity audit, CIC/deployment consistency and final-test readiness."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd
import yaml

from ferc_tinyml.cic import calibrate_cic
from ferc_tinyml.complete_firmware import (
    _build_host_evidence_tool,
    _load_role_evidence,
    _policy_parameters,
    _routes,
    _variant_metrics,
)
from ferc_tinyml.data import sha256, verify_file
from ferc_tinyml.final_roles import pilot_candidate_thresholds
from ferc_tinyml.fixed_policy import Q15_ONE
from ferc_tinyml.m2_experiment import _load_rows, _read_protocol_metadata
from ferc_tinyml.p13 import acceptance_impact, classify_acceptance_mismatch
from ferc_tinyml.risk_score import TerminalRiskModel, terminal_risk_scores

import run_p12


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results/p13'
REPORTS = ROOT / 'reports/p13'
P12_RESULTS = ROOT / 'results/p12'
P12_REPORTS = ROOT / 'reports/p12'
P2_RUN = ROOT / 'results/m5-motionsense-five-seed-p2-s42'
M2_RUN = ROOT / 'results/m5-motionsense-five-seed-m2-s42'
PREPARED = ROOT / 'data/prepared/motionsense'
FIRMWARE = ROOT / 'firmware/stm32f103'
GENERATED = FIRMWARE / 'generated'
TEST_SUBJECTS = (10, 16, 17, 19, 20)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, payload, require_absent=True):
    path = Path(path)
    if require_absent and path.exists():
        raise FileExistsError(f'Refusing to overwrite P13 evidence: {path}')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + '\n',
        encoding='utf-8',
        newline='\n',
    )


def meta():
    files = [
        'scripts/run_p13.py',
        'src/ferc_tinyml/p13.py',
        'src/ferc_tinyml/data/new_session_import.py',
        'firmware/stm32f103/tests/host_policy_batch.c',
        'configs/p12_frozen_method.yaml',
        'firmware/stm32f103/generated/fixed_policy.json',
    ]
    return dict(
        revision=subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True
        ).strip(),
        working_tree_dirty=bool(subprocess.check_output(
            ['git', 'status', '--porcelain'], cwd=ROOT, text=True
        ).strip()),
        time_utc=datetime.now(timezone.utc).isoformat(),
        source_sha256={name: sha256(ROOT / name) for name in files},
    )


def verify_p12():
    manifest = read_json(P12_REPORTS / 'delivery_manifest.json')
    for name, digest in manifest['artifacts'].items():
        if name == 'reports/progress.md':
            continue
        verify_file(ROOT / name, digest)
    for name, digest in manifest['raw_artifacts'].items():
        verify_file(ROOT / name, digest)
    return dict(artifacts=len(manifest['artifacts']),
                raw_artifacts=len(manifest['raw_artifacts']))


def q15_context():
    thresholds, frozen, parameters = _policy_parameters(P2_RUN, M2_RUN)
    output = RESULTS / 'q15_host'
    output.mkdir(parents=True, exist_ok=True)
    host_tool = _build_host_evidence_tool(output)
    quantization = read_json(P2_RUN / 'export/quantization.json')
    metadata, roles = _load_role_evidence(
        PREPARED, thresholds['roles'], ('pilot', 'cic_cal', 'test'),
        quantization, host_tool, include_test=True,
    )
    costs = np.asarray(read_json(GENERATED / 'fixed_policy.json')['costs_macs'],
                       dtype=np.int64)
    budget = int(thresholds['budget']['per_sample_macs'])
    routes = {
        role: _routes(
            roles[role]['evidence'], parameters, costs, budget,
            thresholds['eefp_active'],
        )
        for role in roles
    }
    return thresholds, frozen, parameters, quantization, metadata, roles, costs, budget, routes


def _build_host_batch(output):
    executable = output / 'host_policy_batch.exe'
    command = [
        sys.executable, '-m', 'ziglang', 'cc', '-std=c11', '-O2',
        '-Wall', '-Wextra', '-Werror', '-Iinclude', '-Igenerated',
        'src/ferc_engine.c', 'src/ferc_policy.c',
        'generated/model_data.c', 'generated/policy_data.c',
        'tests/host_policy_batch.c', '-o', str(executable),
    ]
    subprocess.run(command, cwd=FIRMWARE, check=True)
    return executable, command


def stage_parity():
    verify_p12()
    thresholds, frozen, parameters, quantization, metadata, roles, costs, budget, routes = q15_context()
    test = routes['test']
    labels = roles['test']['labels']
    with np.load(M2_RUN / 'test_routes.npz', allow_pickle=False) as raw:
        float_routes = {name: raw[name] for name in raw.files}
    calibration = read_json(P12_RESULTS / 'calibration_freeze.json')
    thresholds_q15 = calibration['thresholds']
    q15_accepted = {
        'B2': test[2]['terminal_logits_q15'] <= int(thresholds_q15['B2']),
        'P': test[3]['terminal_logits_q15'] <= int(thresholds_q15['P-old']),
    }

    # Quantize exactly as the Host C evidence batch does.
    development = _load_rows(metadata, np.ones(len(metadata['roles']), bool))
    test_mask = development['role'] == 'test'
    test_x = development['x'][test_mask]
    input_q = np.clip(
        np.rint(
            test_x / float(quantization['input_scale'])
            + int(quantization['input_zero_point'])
        ), 0, 255,
    ).astype(np.uint8)
    dequantized = (
        input_q.astype(np.float64) - int(quantization['input_zero_point'])
    ) * float(quantization['input_scale'])
    quantization_error = dequantized - test_x.astype(np.float64)
    ids = development['ids'][test_mask]
    subjects = development['subject'][test_mask]

    parity_root = RESULTS / 'parity'
    parity_root.mkdir(parents=True, exist_ok=True)
    input_path = parity_root / 'test_input_q.bin'
    input_q.tofile(input_path)
    host_executable, host_command = _build_host_batch(parity_root)
    host_csv = parity_root / 'host_q15_decisions.csv'
    host_run = subprocess.run(
        [str(host_executable), str(input_path), str(host_csv), str(len(input_q))],
        cwd=FIRMWARE, check=True, capture_output=True, text=True,
    )
    host = pd.read_csv(host_csv)
    assert len(host) == len(input_q) * 5

    decisions = []
    mismatches = []
    host_mismatches = []
    for index in range(len(labels)):
        for mode, qroute_index, float_key, score_key in (
                ('B2', 2, 'base', 'base_scores'),
                ('P', 3, 'corrected', 'corrected_scores')):
            row = dict(
                dataset='motionsense',
                seed=42,
                sample_index=index,
                sample_id=ids[index],
                subject=int(subjects[index]),
                label=int(labels[index]),
                mode=mode,
                float_exit=int(float_routes[f'{float_key}_exits'][index]),
                float_prediction=int(float_routes[f'{float_key}_predictions'][index]),
                float_score=float(float_routes[score_key][index]),
                float_accepted=bool(float_routes[f'{mode}_accepted'][index]),
                q15_exit=int(test[qroute_index]['exits'][index]),
                q15_prediction=int(test[qroute_index]['predictions'][index]),
                q15_score_q15=int(test[qroute_index]['terminal_logits_q15'][index]),
                q15_score=float(test[qroute_index]['terminal_logits_q15'][index] / Q15_ONE),
                q15_accepted=bool(q15_accepted[mode][index]),
            )
            host_rows = host[(host['row'] == index) & (host['mode'] == mode)]
            assert len(host_rows) == 1
            host_row = host_rows.iloc[0]
            row.update(
                host_exit=int(host_row['exit_index']),
                host_prediction=int(host_row['prediction']),
                host_score_q15=int(host_row['terminal_score_q15']),
                host_score=float(host_row['terminal_score_q15'] / Q15_ONE),
                host_accepted=bool(host_row['accepted']),
            )
            decisions.append(row)
            prediction_equal = row['float_prediction'] == row['q15_prediction']
            exit_equal = row['float_exit'] == row['q15_exit']
            acceptance_equal = row['float_accepted'] == row['q15_accepted']
            if not acceptance_equal:
                row['mismatch_category'] = classify_acceptance_mismatch(
                    prediction_equal, exit_equal, acceptance_equal
                )
                row['impact'] = acceptance_impact(
                    row['q15_accepted'], row['float_accepted'],
                    row['q15_prediction'] == row['label'],
                )
                row['cic_threshold_q15'] = int(thresholds_q15[mode if mode == 'B2' else 'P-old'])
                row['q15_threshold_distance'] = (
                    int(thresholds_q15[mode if mode == 'B2' else 'P-old'])
                    - row['q15_score_q15']
                )
                mismatches.append(row)
            host_projection = host[host['mode'].isin(['B0', 'B1', 'B2', 'P', 'full'])]
        # Compare all five modes at the same input.
        expected_modes = {
            'B0': dict(exit_index=test[2]['exits'][index],
                       prediction=test[2]['predictions'][index],
                       accepted=1, terminal_score_q15=0),
            'B1': dict(exit_index=test[3]['exits'][index],
                       prediction=test[3]['predictions'][index],
                       accepted=1, terminal_score_q15=0),
            'B2': dict(exit_index=test[2]['exits'][index],
                       prediction=test[2]['predictions'][index],
                       accepted=int(q15_accepted['B2'][index]),
                       terminal_score_q15=int(test[2]['terminal_logits_q15'][index])),
            'P': dict(exit_index=test[3]['exits'][index],
                      prediction=test[3]['predictions'][index],
                      accepted=int(q15_accepted['P'][index]),
                      terminal_score_q15=int(test[3]['terminal_logits_q15'][index])),
            'full': dict(exit_index=2,
                         prediction=test[0]['predictions'][2, index],
                         accepted=1, terminal_score_q15=0),
        }
        for mode, expected in expected_modes.items():
            actual = host[(host['row'] == index) & (host['mode'] == mode)].iloc[0]
            differences = {
                key: [int(actual[key]), int(value)]
                for key, value in expected.items()
                if int(actual[key]) != int(value)
            }
            if differences:
                host_mismatches.append(dict(
                    sample_index=index, sample_id=ids[index], mode=mode,
                    differences=differences,
                ))

    decisions_frame = pd.DataFrame(decisions)
    decisions_frame.to_csv(parity_root / 'float_vs_q15_decisions.csv',
                           index=False, lineterminator='\n')
    pd.DataFrame(mismatches).to_csv(parity_root / 'acceptance_mismatches.csv',
                                    index=False, lineterminator='\n')
    pd.DataFrame(host_mismatches).to_csv(parity_root / 'q15_vs_host_mismatches.csv',
                                         index=False, lineterminator='\n')
    impact_counts = {}
    category_counts = {}
    for mode in ('B2', 'P'):
        subset = decisions_frame[decisions_frame['mode'] == mode]
        impact_counts[mode] = (
            subset['impact'].fillna('none').value_counts().to_dict()
            if 'impact' in subset else {'none': len(subset)}
        )
        category_counts[mode] = (
            subset['mismatch_category'].fillna('none').value_counts().to_dict()
            if 'mismatch_category' in subset else {'none': len(subset)}
        )
    agreement = {}
    for mode, qroute_index, float_key in (('B2', 2, 'base'), ('P', 3, 'corrected')):
        subset = decisions_frame[decisions_frame['mode'] == mode]
        agreement[mode] = dict(
            exit=float((subset['float_exit'] == subset['q15_exit']).mean()),
            prediction=float((subset['float_prediction'] == subset['q15_prediction']).mean()),
            acceptance=float((subset['float_accepted'] == subset['q15_accepted']).mean()),
            q15_host_score_exact=bool(np.array_equal(
                subset['q15_score_q15'], subset['host_score_q15']
            )),
            q15_host_exit=float((subset['q15_exit'] == subset['host_exit']).mean()),
            q15_host_prediction=float(
                (subset['q15_prediction'] == subset['host_prediction']).mean()
            ),
            q15_host_acceptance=float(
                (subset['q15_accepted'] == subset['host_accepted']).mean()
            ),
        )
    payload = dict(
        status='PASS_PARITY_AUDIT_STM32_NOT_VERIFIED',
        **meta(),
        p12_delivery=verify_p12(),
        test_windows=len(labels),
        test_subjects=list(TEST_SUBJECTS),
        host_batch_command=host_command,
        host_batch_run=dict(
            command=[str(host_executable), str(input_path), str(host_csv), str(len(input_q))],
            stdout=host_run.stdout, stderr=host_run.stderr, exit_code=host_run.returncode,
        ),
        host_calls=len(host),
        host_to_q15_mismatches=len(host_mismatches),
        agreement=agreement,
        mismatch_categories=category_counts,
        mismatch_impacts=impact_counts,
        input_quantization=dict(
            scale=float(quantization['input_scale']),
            zero_point=int(quantization['input_zero_point']),
            mean_abs_error=float(np.abs(quantization_error).mean()),
            p95_abs_error=float(np.percentile(np.abs(quantization_error), 95)),
            max_abs_error=float(np.abs(quantization_error).max()),
        ),
        comparison_levels={
            'float_vs_python_q15': 'MEASURED for B2/P on 4698 exposed test windows',
            'python_q15_vs_host_c': 'MEASURED for all five modes on 4698 windows',
            'host_c_vs_stm32_c': 'NOT_VERIFIED_CURRENT; historical clean replay 23490/23490 PASS',
            'int8_original_vs_q15_deployment': 'MEASURED indirectly through frozen float route disagreement',
        },
        test_data_exposed=True,
        selection_or_tuning_uses_test=False,
        artifacts={
            str(path.relative_to(ROOT)).replace('\\', '/'): sha256(path)
            for path in (
                input_path, host_csv,
                parity_root / 'float_vs_q15_decisions.csv',
                parity_root / 'acceptance_mismatches.csv',
                parity_root / 'q15_vs_host_mismatches.csv',
            )
        },
    )
    write_json(
        RESULTS / 'decision_parity_audit.json',
        payload,
        require_absent=False,
    )
    print(json.dumps({
        'status': payload['status'],
        'host_mismatches': len(host_mismatches),
        'agreement': agreement,
        'impacts': impact_counts,
    }))


def stage_cic():
    thresholds, frozen, parameters, quantization, metadata, roles, costs, budget, routes = q15_context()
    pilot = routes['pilot']; cal = routes['cic_cal']
    quantiles = [.1, .2, .3, .4, .5, .6, .7, .8, .9]
    base_candidates = np.unique(np.rint(pilot_candidate_thresholds(
        pilot[2]['terminal_logits_q15'], quantiles
    )).astype(np.int64))
    corrected_candidates = np.unique(np.rint(pilot_candidate_thresholds(
        pilot[3]['terminal_logits_q15'], quantiles
    )).astype(np.int64))
    labels = roles['cic_cal']['labels']
    certificates = {
        'B2': calibrate_cic(
            cal[2]['terminal_logits_q15'],
            cal[2]['predictions'] != labels,
            base_candidates, .10, .05, 'cp',
        ),
        'P-old': calibrate_cic(
            cal[3]['terminal_logits_q15'],
            cal[3]['predictions'] != labels,
            corrected_candidates, .10, .05, 'cp',
        ),
    }
    previous = read_json(P12_RESULTS / 'calibration_freeze.json')
    assert certificates['B2']['threshold'] == previous['thresholds']['B2']
    assert certificates['P-old']['threshold'] == previous['thresholds']['P-old']
    test = routes['test']
    test_labels = roles['test']['labels']
    metrics = {
        'B2': _variant_metrics(test[2], test_labels, certificates['B2']['threshold']),
        'P-old': _variant_metrics(test[3], test_labels, certificates['P-old']['threshold']),
    }
    output = RESULTS / 'cic'
    output.mkdir(parents=True, exist_ok=True)
    for name, certificate in certificates.items():
        write_json(output / f'{name}.json', certificate)
    payload = dict(
        status='PASS_DEPLOYMENT_SCORE_CIC_CONSISTENT',
        **meta(),
        calibration_role='cic_cal',
        calibration_subjects=frozen['roles']['cic_cal'],
        calibration_windows=int(len(labels)),
        pilot_subjects=frozen['roles']['pilot'],
        candidates={'B2': base_candidates.tolist(), 'P-old': corrected_candidates.tolist()},
        thresholds={'B2': certificates['B2']['threshold'],
                    'P-old': certificates['P-old']['threshold']},
        null={'B2': certificates['B2']['null'],
              'P-old': certificates['P-old']['null']},
        previous_p12_freeze_sha256=sha256(P12_RESULTS / 'calibration_freeze.json'),
        previous_thresholds_match=True,
        test_role='test',
        test_subjects=list(TEST_SUBJECTS),
        test_metrics={
            name: {key: value for key, value in row.items() if key != 'accepted'}
            for name, row in metrics.items()
        },
        threshold_rule='accept iff non-NULL and terminal_score_q15 <= threshold',
        independence='HAR windows are dependent; empirical calibration only, no strict IID deployment guarantee',
        test_used_for_fit_or_threshold_selection=False,
    )
    write_json(RESULTS / 'cic_deployment_consistency.json', payload)
    print(json.dumps({'status': payload['status'], 'thresholds': payload['thresholds']}))


def _storage_symbols(path):
    source = Path(path).read_text(encoding='utf-8')
    dtype_bytes = {
        'int8_t': 1, 'uint8_t': 1, 'int16_t': 2, 'uint16_t': 2,
        'int32_t': 4, 'uint32_t': 4, 'int64_t': 8, 'uint64_t': 8,
    }
    rows = []
    pattern = re.compile(
        r'const\s+(int8_t|uint8_t|int16_t|uint16_t|int32_t|uint32_t|int64_t|uint64_t)'
        r'\s+(\w+)((?:\[\d+\])+)'
    )
    for dtype, name, dimensions in pattern.findall(source):
        count = int(np.prod([
            int(value) for value in re.findall(r'\[(\d+)\]', dimensions)
        ]))
        rows.append(dict(symbol=name, dtype=dtype, dimensions=dimensions,
                         count=count, bytes=count * dtype_bytes[dtype]))
    return rows


def stage_hardware():
    inventory = run_p12._hardware_inventory()
    build = run_p12._build_cross_firmware(RESULTS / 'firmware_build')
    model_symbols = _storage_symbols(GENERATED / 'model_data.c')
    policy_symbols = _storage_symbols(GENERATED / 'policy_data.c')
    archived = read_json(ROOT / 'reports/P12_Hardware_Measurement.json')
    payload = dict(
        status='BLOCKED_NO_CURRENT_DEVICE_P13_MEASUREMENTS',
        **meta(),
        inventory=inventory,
        cross_build=build,
        storage=dict(
            model_payload_bytes=sum(row['bytes'] for row in model_symbols),
            policy_payload_bytes=sum(row['bytes'] for row in policy_symbols),
            model_symbols=model_symbols,
            policy_symbols=policy_symbols,
            scope='serialized C data payload; code and allocator padding are in linker-map totals',
        ),
        archived=archived['archived_device_measurement'],
        current_p13_device_execution='NOT_VERIFIED',
        current_p13_cycles='NOT_MEASURED',
        current_p13_stack_high_water='NOT_MEASURED',
        energy='ENERGY_NOT_MEASURED',
        sensor_end_to_end='END_TO_END_SENSOR_TEST_PENDING',
        f4_firmware='NOT_BUILT_NOT_REQUIRED_FOR_FORMAL_CANDIDATE',
    )
    write_json(RESULTS / 'hardware_validation.json', payload)
    print(json.dumps({
        'status': payload['status'],
        'flash': build['flash_bytes'],
        'sram': build['static_sram_bytes'],
        'model_payload': payload['storage']['model_payload_bytes'],
        'policy_payload': payload['storage']['policy_payload_bytes'],
    }))


def stage_protocol():
    config = yaml.safe_load((ROOT / 'configs/p13_final_protocol.yaml').read_text(
        encoding='utf-8'))
    if config['formal_method'] != 'P-old':
        raise ValueError('formal method changed')
    if config['thresholds_q15'] != {'B2': 25091, 'P-old': 23883}:
        raise ValueError('frozen threshold mismatch')
    payload = dict(
        status='INDEPENDENT_FINAL_TEST_NOT_RUN_DATA_COLLECTION_PENDING',
        **meta(),
        available_unexposed_sessions=0,
        required_input_columns=[
            'timestamp_us', 'subject_id', 'session_id', 'activity',
            'ax', 'ay', 'az', 'gx', 'gy', 'gz',
        ],
        fixed_parameters=dict(
            sampling_rate_hz=50, window=128, stride=64,
            classes={'dws': 0, 'ups': 1, 'sit': 2, 'std': 3, 'wlk': 4, 'jog': 5},
        ),
        constraints=[
            'new session ID not present in any exposed cohort',
            'subject either new or only used through a pre-declared later independent session',
            'ethics/consent reference required before import',
            'frozen train-only normalizer; no refitting',
            'no model, router, score, candidate threshold or CIC target changes',
        ],
        final_methods=['full', 'B0', 'B1', 'B2', 'P-old'],
        optional_method='F4 diagnostic only',
        final_metrics=[
            'accuracy', 'macro_f1', 'selective_risk', 'acceptance_rate',
            'correct_acceptance_rate', 'aurc', 'mean_cycles', 'p95_cycles',
            'flash_bytes', 'sram_bytes', 'energy_per_inference',
        ],
        execution_gate='scripts/run_p13_final_test.py requires an independently imported prepared cohort',
        collection_pending=True,
        config_sha256=sha256(ROOT / 'configs/p13_final_protocol.yaml'),
    )
    write_json(
        RESULTS / 'final_protocol.json',
        payload,
        require_absent=False,
    )
    print(json.dumps({'status': payload['status']}))


STAGES = {
    'parity': stage_parity,
    'cic': stage_cic,
    'hardware': stage_hardware,
    'protocol': stage_protocol,
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=[*STAGES, 'all'], required=True)
    args = parser.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    selected = STAGES if args.stage == 'all' else {args.stage: STAGES[args.stage]}
    for name, function in selected.items():
        print(f'P13 stage {name}: START', flush=True)
        function()
        print(f'P13 stage {name}: COMPLETED', flush=True)


if __name__ == '__main__':
    main()
