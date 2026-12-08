"""P12 frozen-candidate, deployment, calibration and hardware audit."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd
import torch
import yaml
from serial.tools import list_ports

from ferc_tinyml.cic import calibrate_cic
from ferc_tinyml.complete_firmware import (
    _build_host_evidence_tool,
    _load_role_evidence,
    _policy_parameters,
    _routes,
    _variant_metrics,
    _verify_completed,
)
from ferc_tinyml.data import sha256, verify_file
from ferc_tinyml.fixed_policy import Q15_ONE
from ferc_tinyml.p12 import (
    DecisionParityThresholds,
    agreement,
    can_continue_q15,
    continue_route_q15,
    resource_margin,
    terminal_accept_q15,
    validate_q15_parameters,
)


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results/p12'
REPORTS = ROOT / 'reports/p12'
CONFIG = ROOT / 'configs/p12_frozen_method.yaml'
P2_RUN = ROOT / 'results/m5-motionsense-five-seed-p2-s42'
M2_RUN = ROOT / 'results/m5-motionsense-five-seed-m2-s42'
PREPARED = ROOT / 'data/prepared/motionsense'
GENERATED = ROOT / 'firmware/stm32f103/generated'
FIRMWARE = ROOT / 'firmware/stm32f103'
FLASH_LIMIT = 64 * 1024
SRAM_LIMIT = 20 * 1024
STACK_RESERVE = 2048
ROLE_NAMES = (
    'train', 'router_fit', 'pilot', 'model_select',
    'cp_cal', 'cic_cal', 'test',
)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, payload, require_absent=True):
    path = Path(path)
    if require_absent and path.exists():
        raise FileExistsError(f'Refusing to overwrite P12 evidence: {path}')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + '\n',
        encoding='utf-8',
        newline='\n',
    )


def revision():
    return subprocess.check_output(
        ['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True
    ).strip()


def git_status():
    return subprocess.check_output(
        ['git', 'status', '--porcelain'], cwd=ROOT, text=True
    ).splitlines()


def source_meta():
    files = [
        'configs/p12_frozen_method.yaml',
        'scripts/run_p12.py',
        'src/ferc_tinyml/p12.py',
        'src/ferc_tinyml/fixed_policy.py',
        'src/ferc_tinyml/complete_firmware.py',
        'src/ferc_tinyml/cic.py',
        'tests/test_p12_export.py',
        'tests/test_p12_decision_parity.py',
        'firmware/stm32f103/src/ferc_policy.c',
        'firmware/stm32f103/include/ferc_policy.h',
        'firmware/stm32f103/tests/host_p12_boundaries.c',
    ]
    return dict(
        revision=revision(),
        working_tree_dirty=bool(git_status()),
        time_utc=datetime.now(timezone.utc).isoformat(),
        python=platform.python_version(),
        numpy=np.__version__,
        torch=torch.__version__,
        source_sha256={name: sha256(ROOT / name) for name in files},
    )


def verify_p11_history():
    manifest = read_json(ROOT / 'reports/p11/delivery_manifest.json')
    checked = 0
    for name, digest in manifest['artifacts'].items():
        if name == 'reports/progress.md':
            continue
        verify_file(ROOT / name, digest)
        checked += 1
    for directory, hashes in manifest['raw_artifacts'].items():
        for name, digest in hashes.items():
            verify_file(ROOT / directory / name, digest)
            checked += 1
    return checked


def stage_freeze():
    config = yaml.safe_load(CONFIG.read_text(encoding='utf-8'))
    if config['formal_candidate'] != 'P-old':
        raise ValueError('P12 formal candidate must remain P-old')
    p2 = _verify_completed(P2_RUN)
    m2 = _verify_completed(M2_RUN)
    thresholds, frozen, parameters = _policy_parameters(P2_RUN, M2_RUN)
    fixed = read_json(GENERATED / 'fixed_policy.json')
    if frozen['status'] != 'FROZEN_BEFORE_TEST' or fixed['status'] != 'FROZEN_BEFORE_TEST':
        raise ValueError('P-old was not frozen before test')
    expected = {
        'qhats_q15': list(parameters['qhats_q15']),
        'base_route_threshold_q15': parameters['base_route_threshold_q15'],
        'corrected_route_threshold_q15': parameters['corrected_route_threshold_q15'],
        'correction_scale_q15': parameters['correction_scale_q15'],
        'corrector_weights_q15': [list(row) for row in parameters['corrector_weights_q15']],
        'corrector_biases_q15': list(parameters['corrector_biases_q15']),
        'risk_weights_q15': list(parameters['risk_weights_q15']),
        'risk_bias_q15': parameters['risk_bias_q15'],
        'evidence_scales_q15': list(parameters['evidence_scales_q15']),
    }
    for name, value in expected.items():
        assert fixed[name] == value, name
    p11_checks = verify_p11_history()
    files = [
        P2_RUN / 'manifest.json', P2_RUN / 'qat.pt',
        P2_RUN / 'export/quantization.json', P2_RUN / 'export/weights.npz',
        M2_RUN / 'manifest.json', M2_RUN / 'frozen_policy.json',
        M2_RUN / 'thresholds.json', M2_RUN / 'corrector.pt',
        M2_RUN / 'risk_score.pt', PREPARED / 'manifest.json',
        PREPARED / 'windows.npz', GENERATED / 'manifest.json',
        GENERATED / 'fixed_policy.json', GENERATED / 'model_data.c',
        GENERATED / 'model_data.h', GENERATED / 'policy_data.c',
        GENERATED / 'policy_data.h', GENERATED / 'golden_data.c',
        GENERATED / 'golden_data.h',
    ]
    payload = dict(
        status='FROZEN_ENGINEERING_CANDIDATE_NOT_PROVEN_SUPERIOR',
        formal_candidate='P-old',
        paper_title_zh=config['paper_title_zh'],
        config=config,
        config_sha256=sha256(CONFIG),
        **source_meta(),
        p2_manifest=p2,
        m2_manifest=m2,
        p11_preserved_hash_checks=p11_checks,
        artifact_sha256={
            str(path.relative_to(ROOT)).replace('\\', '/'): sha256(path)
            for path in files
        },
        dependencies={
            name: version
            for name, version in (
                ('numpy', np.__version__),
                ('torch', torch.__version__),
                ('pandas', pd.__version__),
            )
        },
        fixed_policy=fixed,
        candidate_scope=(
            'Algorithm template plus a frozen MotionSense seed-42 deployment '
            'artifact; it is not one universal trained network across seeds.'
        ),
        limitations=config['known_limitations'],
    )
    write_json(RESULTS / 'method_freeze.json', payload)
    print(json.dumps({
        'status': payload['status'],
        'formal_candidate': payload['formal_candidate'],
        'p11_hash_checks': p11_checks,
        'files_hashed': len(payload['artifact_sha256']),
    }))


def stage_data_audit():
    rows = []
    dataset_summaries = []
    for directory in sorted((ROOT / 'data/prepared').iterdir()):
        if directory.name.endswith('-repeat'):
            continue
        windows_path = directory / 'windows.npz'
        manifest_path = directory / 'manifest.json'
        if not windows_path.is_file() or not manifest_path.is_file():
            continue
        manifest = read_json(manifest_path)
        source = manifest.get('config', {}).get('source', {})
        with np.load(windows_path, allow_pickle=False) as data:
            roles = data['role'].astype(str)
            subjects = data['subject'].astype(np.int64)
            groups = data['groups'].astype(np.int64) if 'groups' in data else None
            starts = data['starts'].astype(np.int64) if 'starts' in data else None
            time_start = data['time_start'].astype(float) if 'time_start' in data else None
            ends = data['time_end'].astype(float) if 'time_end' in data else None
            role_values = sorted(set(roles))
            all_subjects = sorted(set(subjects.tolist()))
            unassigned = sorted(set(all_subjects) - set(subjects[roles != 'unassigned'].tolist()))
            for role in ROLE_NAMES:
                mask = roles == role
                if not mask.any():
                    continue
                rows.append(dict(
                    dataset=directory.name,
                    role=role,
                    windows=int(mask.sum()),
                    subject_ids=sorted(set(subjects[mask].tolist())),
                    session_id_scope=(
                        'NOT_RETAINED'
                        if groups is None
                        else f'{len(set(groups[mask].tolist()))} retained group IDs'
                    ),
                    group_id_min=None if groups is None else int(groups[mask].min()),
                    group_id_max=None if groups is None else int(groups[mask].max()),
                    window_start_min=None if starts is None else int(starts[mask].min()),
                    window_start_max=None if starts is None else int(starts[mask].max()),
                    time_start_min=(
                        None if time_start is None else float(time_start[mask].min())
                    ),
                    time_end_max=None if ends is None else float(ends[mask].max()),
                    used_for_backbone_train=role == 'train',
                    used_for_router_fit=role == 'router_fit',
                    used_for_hyperparameter_selection=role == 'model_select',
                    used_for_cic_calibration=role == 'cic_cal',
                    used_for_historical_test=role == 'test',
                    exposed_to_development=True,
                    source_url=source.get('url') or source.get('repository'),
                    source_sha256=manifest.get('source_sha256'),
                    license=source.get('license'),
                ))
            dataset_summaries.append(dict(
                dataset=directory.name,
                windows=int(len(roles)),
                subjects=all_subjects,
                subject_count=len(all_subjects),
                unassigned_subjects=unassigned,
                roles={role: int((roles == role).sum()) for role in role_values},
                subject_disjoint_roles=bool(
                    manifest.get('audit', {}).get('subject_disjoint', True)
                ),
                cross_split_block_matches=int(
                    manifest.get('audit', {}).get('cross_split_block_matches', -1)
                ),
                source_url=source.get('url') or source.get('repository'),
                source_sha256=manifest.get('source_sha256'),
                license=source.get('license'),
                prepared_sha256=manifest.get('artifact_sha256'),
                formal_iid_guarantee=bool(manifest.get('formal_iid_guarantee', False)),
            ))
    frame = pd.DataFrame(rows)
    frame.to_csv(REPORTS / 'data_exposure_roles.csv', index=False, lineterminator='\n')
    unavailable = [
        item for item in dataset_summaries
        if not item['unassigned_subjects'] and 'test' in item['roles']
    ]
    payload = dict(
        status=(
            'DATA_UNAVAILABLE_FOR_INDEPENDENT_FINAL_TEST'
            if unavailable else 'UNASSIGNED_SUBJECTS_FOUND_REQUIRE_PROTOCOL_REVIEW'
        ),
        audit_time_utc=datetime.now(timezone.utc).isoformat(),
        role_definitions={
            'train': 'backbone fit',
            'router_fit': 'router and terminal-risk fit',
            'pilot': 'route/CIC candidate generation',
            'model_select': 'development selection only',
            'cp_cal': 'evidential-set conformal calibration',
            'cic_cal': 'complete-policy risk calibration',
            'test': 'historical evaluation after freeze',
        },
        datasets=dataset_summaries,
        independent_final_units_available=False,
        reason=(
            'Every prepared subject is assigned to an existing protocol role, '
            'and every canonical test role was already exposed in P8-P11. '
            'Repartitioning correlated windows would not create a new cohort.'
        ),
        required_new_data=[
            'new subjects from the same deployment population, preferably new recording sessions/devices',
            'or a formally external HAR cohort with compatible channels, sampling rate and class taxonomy',
            'pre-registered role assignment before any new method selection or threshold inspection',
        ],
    )
    write_json(
        RESULTS / 'data_exposure_audit.json',
        payload,
        require_absent=False,
    )
    print(json.dumps({
        'status': payload['status'],
        'datasets': len(dataset_summaries),
        'role_rows': len(rows),
    }))


def _compile_host_test(name, output, sources):
    command = [
        sys.executable, '-m', 'ziglang', 'cc', '-std=c11', '-O2',
        '-Wall', '-Wextra', '-Werror', '-Iinclude', '-Igenerated',
        *sources, '-o', str(output),
    ]
    subprocess.run(command, cwd=FIRMWARE, check=True)
    result = subprocess.run(
        [str(output)], cwd=FIRMWARE, check=True,
        capture_output=True, text=True
    )
    return dict(command=command, stdout=result.stdout.strip(), exit_code=0)


def stage_export():
    output = RESULTS / 'q15_export'
    output.mkdir(parents=True, exist_ok=True)
    thresholds, frozen, parameters = _policy_parameters(P2_RUN, M2_RUN)
    fixed = read_json(GENERATED / 'fixed_policy.json')
    validate_q15_parameters(
        multipliers=[],
        biases=[parameters['risk_bias_q15'], *parameters['corrector_biases_q15']],
        q15_values=[
            parameters['base_route_threshold_q15'],
            parameters['corrected_route_threshold_q15'],
            *parameters['qhats_q15'],
        ],
    )
    host_checks = []
    host_checks.append(_compile_host_test(
        'host_test', output / 'host_test.exe',
        ['src/ferc_engine.c', 'src/ferc_policy.c',
         'generated/model_data.c', 'generated/policy_data.c',
         'generated/golden_data.c', 'tests/host_test.c'],
    ))
    host_checks.append(_compile_host_test(
        'host_selected_test', output / 'host_selected_test.exe',
        ['src/ferc_engine.c', 'src/ferc_policy.c',
         'generated/model_data.c', 'generated/policy_data.c',
         'generated/golden_data.c', 'tests/host_selected_test.c'],
    ))
    host_checks.append(_compile_host_test(
        'host_p12_boundaries', output / 'host_p12_boundaries.exe',
        ['src/ferc_engine.c', 'src/ferc_policy.c',
         'generated/model_data.c', 'generated/policy_data.c',
         'tests/host_p12_boundaries.c'],
    ))
    base_threshold = fixed['base_route_threshold_q15']
    corrected_threshold = fixed['corrected_route_threshold_q15']
    costs = fixed['costs_macs']
    budget = fixed['per_sample_budget_macs']
    boundary_vectors = [
        dict(case='input_min', output_q=0),
        dict(case='input_max', output_q=255),
        dict(case='base_route_equal_stops',
             result=continue_route_q15(base_threshold, base_threshold, 0, costs[1], budget)),
        dict(case='base_route_above_continues',
             result=continue_route_q15(base_threshold + 1, base_threshold, 0, costs[1], budget)),
        dict(case='corrected_route_equal_stops',
             result=continue_route_q15(corrected_threshold, corrected_threshold, 0, costs[1], budget)),
        dict(case='terminal_accept_equal',
             result=terminal_accept_q15(
                 fixed['cic_thresholds_logit_q15']['corrected'],
                 fixed['cic_thresholds_logit_q15']['corrected'], fixed['cic_calibration']['corrected']['null'])),
        dict(case='terminal_reject_above',
             result=terminal_accept_q15(
                 fixed['cic_thresholds_logit_q15']['corrected'] + 1,
                 fixed['cic_thresholds_logit_q15']['corrected'], fixed['cic_calibration']['corrected']['null'])),
        dict(case='deepest_exit_fallback',
             result=not can_continue_q15(2, costs[2], budget)),
        dict(case='unreachable_budget',
             result=not can_continue_q15(1, budget + 1, budget)),
    ]
    payload = dict(
        status='PASS_Q15_HOST_EXPORT_AND_BOUNDARIES_STM32_EXECUTION_NOT_RERUN',
        **source_meta(),
        host_checks=host_checks,
        golden_vectors=4,
        stress_vectors=32,
        boundary_vectors=boundary_vectors,
        q15={
            'one': Q15_ONE,
            'qhats': parameters['qhats_q15'],
            'base_route_threshold': base_threshold,
            'corrected_route_threshold': corrected_threshold,
            'risk_bias': parameters['risk_bias_q15'],
            'corrector_biases': parameters['corrector_biases_q15'],
        },
        artifact_sha256={
            str(path.relative_to(ROOT)).replace('\\', '/'): sha256(path)
            for path in [
                GENERATED / 'manifest.json', GENERATED / 'fixed_policy.json',
                GENERATED / 'model_data.c', GENERATED / 'model_data.h',
                GENERATED / 'policy_data.c', GENERATED / 'policy_data.h',
                GENERATED / 'golden_data.c', GENERATED / 'golden_data.h',
            ]
        },
        tolerance={
            'host_c_vs_python_golden': 'exact integer equality',
            'forbidden_runtime_arithmetic': ['float', 'double'],
            'int32_parameter_range': 'enforced by export',
            'q15_domain': f'[-{Q15_ONE},{Q15_ONE}]',
        },
        stm32_execution='NOT_RUN_NO_CONNECTED_DEVICE',
    )
    write_json(RESULTS / 'q15_consistency_pre_calibration.json', payload)
    print(json.dumps({
        'status': payload['status'],
        'host_checks': [item['stdout'] for item in host_checks],
    }))


def _q15_routes_for_roles(role_names, include_test=False):
    thresholds, frozen, parameters = _policy_parameters(P2_RUN, M2_RUN)
    with tempfile.TemporaryDirectory(prefix='p12-host-evidence-') as temporary:
        host_tool = _build_host_evidence_tool(Path(temporary))
        quantization = read_json(P2_RUN / 'export/quantization.json')
        metadata, roles = _load_role_evidence(
            PREPARED, thresholds['roles'], role_names, quantization,
            host_tool, include_test=include_test,
        )
    costs = np.asarray(read_json(GENERATED / 'fixed_policy.json')['costs_macs'], dtype=np.int64)
    budget = int(thresholds['budget']['per_sample_macs'])
    routes = {
        role: _routes(
            roles[role]['evidence'], parameters, costs, budget,
            thresholds['eefp_active'],
        )
        for role in role_names
    }
    return thresholds, frozen, parameters, costs, budget, routes, roles


def stage_calibrate():
    thresholds, frozen, parameters, costs, budget, routes, roles = (
        _q15_routes_for_roles(('pilot', 'cic_cal'))
    )
    pilot = routes['pilot']
    calibration = routes['cic_cal']
    candidate_quantiles = [.1, .2, .3, .4, .5, .6, .7, .8, .9]

    from ferc_tinyml.final_roles import pilot_candidate_thresholds
    base_candidates = np.unique(np.rint(pilot_candidate_thresholds(
        pilot[2]['terminal_logits_q15'], candidate_quantiles
    )).astype(np.int64))
    corrected_candidates = np.unique(np.rint(pilot_candidate_thresholds(
        pilot[3]['terminal_logits_q15'], candidate_quantiles
    )).astype(np.int64))
    fixed = read_json(GENERATED / 'fixed_policy.json')
    np.testing.assert_array_equal(
        base_candidates, np.asarray(fixed['cic_candidates_logit_q15']['base'])
    )
    np.testing.assert_array_equal(
        corrected_candidates,
        np.asarray(fixed['cic_candidates_logit_q15']['corrected']),
    )
    labels = roles['cic_cal']['labels']
    base_cic = calibrate_cic(
        calibration[2]['terminal_logits_q15'],
        calibration[2]['predictions'] != labels,
        base_candidates, .10, .05, 'cp',
    )
    corrected_cic = calibrate_cic(
        calibration[3]['terminal_logits_q15'],
        calibration[3]['predictions'] != labels,
        corrected_candidates, .10, .05, 'cp',
    )
    assert base_cic == fixed['cic_calibration']['base']
    assert corrected_cic == fixed['cic_calibration']['corrected']
    output = RESULTS / 'cic_certificates'
    output.mkdir(parents=True, exist_ok=True)
    common = dict(
        **source_meta(),
        calibration_role='cic_cal',
        calibration_subjects=frozen['roles']['cic_cal'],
        calibration_windows=int(len(labels)),
        candidate_generation_role='pilot',
        candidate_generation_subjects=frozen['roles']['pilot'],
        risk=.10,
        delta=.05,
        method='cp',
        fixed_sequence=True,
        first_failure_stops=True,
        null_preserved=True,
        iid_claim=False,
        har_window_dependence_warning=(
            'The CP bound is an empirical diagnostic for dependent HAR windows; '
            'it is not a deployment risk guarantee without an IID sampling model.'
        ),
    )
    write_json(output / 'B2.json', dict(
        variant='B2', **common, certificate=base_cic,
        accepted_threshold_logit_q15=base_cic['threshold'],
    ))
    write_json(output / 'P.json', dict(
        variant='P-old', **common, certificate=corrected_cic,
        accepted_threshold_logit_q15=corrected_cic['threshold'],
    ))
    freeze_payload = dict(
        status='CALIBRATION_FROZEN_BEFORE_P12_TEST_REPLAY',
        **source_meta(),
        fixed_policy_sha256=sha256(GENERATED / 'fixed_policy.json'),
        thresholds={
            'B2': base_cic['threshold'],
            'P-old': corrected_cic['threshold'],
        },
        null={'B2': base_cic['null'], 'P-old': corrected_cic['null']},
        candidate_thresholds={
            'B2': base_candidates.tolist(),
            'P-old': corrected_candidates.tolist(),
        },
        test_read=False,
    )
    write_json(RESULTS / 'calibration_freeze.json', freeze_payload)
    print(json.dumps({
        'status': freeze_payload['status'],
        'B2': base_cic['threshold'],
        'P-old': corrected_cic['threshold'],
    }))


def stage_parity():
    freeze = read_json(RESULTS / 'calibration_freeze.json')
    thresholds, frozen, parameters, costs, budget, routes, roles = (
        _q15_routes_for_roles(('test',), include_test=True)
    )
    test = routes['test']
    labels = roles['test']['labels']
    metrics = {
        'B0': _variant_metrics(test[2], labels, None),
        'B1': _variant_metrics(test[3], labels, None),
        'B2': _variant_metrics(test[2], labels, freeze['thresholds']['B2']),
        'P': _variant_metrics(test[3], labels, freeze['thresholds']['P-old']),
    }
    fixed_metrics = read_json(GENERATED / 'fixed_test_metrics.json')['test_metrics']
    for name in metrics:
        actual = {key: value for key, value in metrics[name].items() if key != 'accepted'}
        assert actual == fixed_metrics[name], name
    with np.load(M2_RUN / 'test_routes.npz', allow_pickle=False) as reference:
        assessment = DecisionParityThresholds().assess(
            exits=min(
                agreement(reference['base_exits'], test[2]['exits']),
                agreement(reference['corrected_exits'], test[3]['exits']),
            ),
            predictions=min(
                agreement(reference['base_predictions'], test[2]['predictions']),
                agreement(reference['corrected_predictions'], test[3]['predictions']),
            ),
            acceptance=min(
                agreement(reference['B2_accepted'], metrics['B2']['accepted']),
                agreement(reference['P_accepted'], metrics['P']['accepted']),
            ),
        )
    payload = dict(
        status=assessment['status'],
        **source_meta(),
        comparison='Q15 complete policy versus frozen float policy on already exposed test role',
        calibration_freeze_sha256=sha256(RESULTS / 'calibration_freeze.json'),
        test_role='test',
        test_subjects=frozen['roles']['test'],
        test_windows=int(len(labels)),
        thresholds=freeze['thresholds'],
        decision_assessment=assessment,
        q15_metrics={
            name: {key: value for key, value in row.items() if key != 'accepted'}
            for name, row in metrics.items()
        },
        exact_archived_q15_metrics_match=True,
        independent_final_test=False,
        interpretation=(
            'Agreement is decision parity after integer deployment, not new accuracy '
            'evidence. The test subjects were already exposed in P8-P11.'
        ),
    )
    write_json(RESULTS / 'decision_parity.json', payload)
    print(json.dumps(payload['decision_assessment']))


def _hardware_inventory():
    ports = [
        dict(device=port.device, description=port.description, hwid=port.hwid)
        for port in list_ports.comports()
    ]
    probes = []
    if os.name == 'nt':
        command = (
            "Get-CimInstance Win32_PnPEntity | "
            "Where-Object { $_.Name -match 'CMSIS[- ]?DAP|ST-Link|CH340|USB-SERIAL' } | "
            "Select-Object Status,Name,PNPDeviceID | ConvertTo-Json -Compress"
        )
        result = subprocess.run(
            ['powershell', '-NoProfile', '-Command', command],
            capture_output=True, text=True, check=False,
        )
        if result.stdout.strip():
            parsed = json.loads(result.stdout)
            probes = parsed if isinstance(parsed, list) else [parsed]
    return dict(status='PRESENT' if ports or probes else 'NO_SERIAL_OR_DEBUG_PROBE',
                serial_ports=ports, debug_probes=probes)


def _build_cross_firmware(output):
    output.mkdir(parents=True, exist_ok=True)
    zig = [sys.executable, '-m', 'ziglang']
    version = subprocess.check_output([*zig, 'version'], text=True).strip()
    common = [
        '-target', 'thumb-freestanding-eabi', '-mcpu=cortex_m3',
        '-mfloat-abi=soft', '-ffreestanding', '-fno-builtin', '-Os',
        '-fno-exceptions', '-fno-unwind-tables',
        '-fno-asynchronous-unwind-tables', '-Wall', '-Wextra', '-Werror',
        '-ffunction-sections', '-fdata-sections', '-Iinclude', '-Igenerated',
    ]
    sources = [
        'src/startup.c', 'src/mcu_main.c', 'src/ferc_engine.c',
        'src/ferc_policy.c', 'src/uart.c', 'generated/model_data.c',
        'generated/policy_data.c',
    ]
    commands = []
    host_checks = []
    for test, include_policy, include_golden in (
            ('host_test', True, True),
            ('host_selected_test', True, True),
            ('host_p12_boundaries', True, False)):
        executable = output / f'{test}.exe'
        test_sources = ['src/ferc_engine.c']
        if include_policy:
            test_sources.append('src/ferc_policy.c')
        test_sources.append('generated/model_data.c')
        if include_policy:
            test_sources.append('generated/policy_data.c')
        if include_golden:
            test_sources.append('generated/golden_data.c')
        test_sources.append(f'tests/{test}.c')
        host_checks.append(_compile_host_test(test, executable, test_sources))
    objects = []
    for source in sources:
        obj = output / (Path(source).stem + '.o')
        command = [*zig, 'cc', *common, '-c', source, '-o', str(obj)]
        subprocess.run(command, cwd=FIRMWARE, check=True)
        commands.append(command)
        objects.append(str(obj))
    elf = output / 'firmware.elf'
    binary = output / 'firmware.bin'
    map_path = output / 'firmware.map'
    link = [*zig, 'ld.lld', f'--Map={map_path}', '-T', 'linker.ld',
            '--gc-sections', '-o', str(elf), *objects]
    subprocess.run(link, cwd=FIRMWARE, check=True)
    commands.append(link)
    objcopy = [*zig, 'objcopy', '-O', 'binary', str(elf), str(binary)]
    subprocess.run(objcopy, cwd=FIRMWARE, check=True)
    commands.append(objcopy)
    from verify_p7 import elf_metadata
    metadata = elf_metadata(elf)
    sizes = {
        name: section['size']
        for name, section in metadata['sections'].items()
    }
    flash = sum(sizes.get(name, 0) for name in ('.isr_vector', '.text', '.data'))
    static_sram = sizes.get('.data', 0) + sizes.get('.bss', 0)
    margins = resource_margin(
        flash, static_sram, STACK_RESERVE, FLASH_LIMIT, SRAM_LIMIT
    )
    if not margins['fits'] or flash != binary.stat().st_size:
        raise ValueError('P12 firmware exceeds resources or image layout differs')
    return dict(
        status='PASS_CROSS_COMPILE_HOST_PARITY_STM32_NOT_RUN',
        toolchain=f'Zig {version}', flags=common, commands=commands,
        host_checks=host_checks, flash_bytes=flash,
        static_sram_bytes=static_sram, reserved_stack_bytes=STACK_RESERVE,
        resource_margin=margins,
        undefined_symbols=metadata['undefined_symbols'],
        artifacts={
            str(path.relative_to(ROOT)).replace('\\', '/'): sha256(path)
            for path in (elf, binary, map_path)
        },
    )


def stage_hardware():
    inventory = _hardware_inventory()
    build = _build_cross_firmware(RESULTS / 'firmware_build')
    archived_path = ROOT / 'reports/stm32_selected_device_acceptance.json'
    archived = read_json(archived_path)
    for name, item in archived['artifacts'].items():
        verify_file(ROOT / item['path'], item['sha256'])
    raw_csv = ROOT / archived['artifacts']['raw_csv']['path']
    raw = pd.read_csv(raw_csv, usecols=['mode', 'cycles'])
    archived_metrics = dict(archived['metrics'])
    for name, frame in raw.groupby('mode'):
        archived_metrics[name] = {
            **archived_metrics[name],
            'p50_cycles': float(np.percentile(frame['cycles'], 50)),
            'max_cycles': float(frame['cycles'].max()),
        }
    payload = dict(
        status='BLOCKED_NO_CURRENT_DEVICE_P12_MEASUREMENTS',
        **source_meta(),
        current_inventory=inventory,
        p12_cross_build=build,
        archived_device_measurement=dict(
            status='HISTORICAL_PASS_NOT_RERUN_IN_P12',
            report=str(archived_path.relative_to(ROOT)).replace('\\', '/'),
            report_sha256=sha256(archived_path),
            source_commit=archived['source_commit'],
            board=archived['board'],
            firmware=archived['firmware'],
            replay=archived['replay'],
            metrics=archived_metrics,
            clock_hz=archived['replay']['clock_hz'],
            cycles='MEASURED_AT_ARCHIVED_REVISION',
            energy='NOT_MEASURED',
            limitations=archived['limitations'],
        ),
        p12_new_device_cycles='NOT_MEASURED',
        p12_new_stack_high_water='NOT_MEASURED',
        energy='NOT_MEASURED',
        end_to_end_sensor='END_TO_END_SENSOR_TEST_PENDING',
        blocker=(
            'No serial port or CMSIS-DAP/ST-Link debug probe is present. '
            'The prior board incident also forbids substituting a guessed '
            'power or measurement condition.'
        ),
    )
    write_json(
        ROOT / 'reports/P12_Hardware_Measurement.json',
        payload,
        require_absent=False,
    )
    print(json.dumps({
        'status': payload['status'],
        'inventory': inventory,
        'flash': build['flash_bytes'],
        'sram': build['static_sram_bytes'],
        'host_checks': [item['exit_code'] for item in build['host_checks']],
    }))


def stage_tinyhar():
    payload = dict(
        status='OFFICIAL_CODE_NOT_FOUND_AND_METHOD_DETAILS_PARTIALLY_BLOCKED',
        **source_meta(),
        doi='10.1016/j.iot.2026.101889',
        verified_title=(
            'TinyHAR-UQ: Battery-aware, uncertainty-controlled tinyML for '
            'wearable activity recognition on IoT edge devices'
        ),
        authors=[
            'Ismail Lamaakal', 'Chaymae Yahyati', 'Yassine Maleh',
            'Khalid El Makkaoui', 'Ibrahim Ouahbi',
        ],
        publication='Internet of Things, Volume 36, March 2026, 101889',
        verified_abstract_components=[
            'int8 temporal backbone', 'multiple early exits',
            'Dirichlet evidential heads', 'streaming integer-only conformal layer',
            'budget-aware stop/continue/abstain controller',
            'micro-temperature personalization',
            'Cortex-M4F nRF52840 and ESP32-S3 deployment',
            'UCI-HAR, WISDM, PAMAP2 and MotionSense subject-wise splits',
        ],
        official_code=None,
        code_search=(
            'Author GitHub profile and exact-title/repository searches found no '
            'TinyHAR-UQ repository; only unrelated XTinyHAR and SNAP-UQ repositories.'
        ),
        full_text_access='Publisher full-text open/find requests returned HTTP 403',
        allowed_comparison_label='TinyHAR-UQ-inspired reconstruction',
        comparison_metric_mapping={
            'FERC acceptance_rate': 'FERC single-label accepted fraction',
            'TinyHAR-UQ prediction-set coverage': 'set contains label; not equivalent',
            'TinyHAR-UQ average_set_size': 'no direct FERC counterpart',
            'selective_risk': 'must use matching single-label accepted errors',
        },
        required_matches=[
            'dataset and subject split', 'raw inputs and preprocessing',
            'backbone and exits', 'quantization', 'calibration role',
            'risk/miscoverage target', 'MCU clock and toolchain',
            'sensor acquisition boundary', 'measurement instrument',
        ],
        sources={
            'doi': 'https://doi.org/10.1016/j.iot.2026.101889',
            'publisher': 'https://www.sciencedirect.com/science/article/pii/S2542660526000193',
            'author_github': 'https://github.com/Ism-ail11',
        },
    )
    write_json(RESULTS / 'tinyhar_audit.json', payload)
    print(json.dumps({'status': payload['status'], 'official_code': None}))


STAGES = {
    'freeze': stage_freeze,
    'data-audit': stage_data_audit,
    'export': stage_export,
    'calibrate': stage_calibrate,
    'parity': stage_parity,
    'hardware': stage_hardware,
    'tinyhar': stage_tinyhar,
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=[*STAGES, 'all'], required=True)
    args = parser.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    stages = STAGES if args.stage == 'all' else {args.stage: STAGES[args.stage]}
    for name, function in stages.items():
        print(f'P12 stage {name}: START', flush=True)
        function()
        print(f'P12 stage {name}: COMPLETED', flush=True)


if __name__ == '__main__':
    main()
