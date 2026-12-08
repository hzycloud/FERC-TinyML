"""Verify and seal P12 software, deployment and evidence artifacts."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np

from run_p12 import (
    CONFIG,
    GENERATED,
    RESULTS,
    REPORTS,
    ROOT,
    read_json,
    verify_p11_history,
    write_json,
)
from ferc_tinyml.data import sha256, verify_file


FIGURE_STEMS = (
    'FERC_Method_Overview',
    'Risk_Coverage',
    'Runtime_Comparison',
    'Memory_Footprint',
    'CIC_Certification',
)


def verify():
    freeze = read_json(RESULTS / 'method_freeze.json')
    assert freeze['formal_candidate'] == 'P-old'
    assert freeze['status'] == 'FROZEN_ENGINEERING_CANDIDATE_NOT_PROVEN_SUPERIOR'
    assert freeze['config_sha256'] == sha256(CONFIG)
    for name, digest in freeze['artifact_sha256'].items():
        verify_file(ROOT / name, digest)
    p11_checks = verify_p11_history()
    assert p11_checks >= 400

    data_audit = read_json(RESULTS / 'data_exposure_audit.json')
    assert data_audit['status'] == 'DATA_UNAVAILABLE_FOR_INDEPENDENT_FINAL_TEST'
    assert data_audit['independent_final_units_available'] is False
    assert len(data_audit['datasets']) == 12
    assert all(not item['unassigned_subjects'] for item in data_audit['datasets'])
    assert all('test' in item['roles'] for item in data_audit['datasets'])

    consistency = read_json(RESULTS / 'q15_consistency_pre_calibration.json')
    assert consistency['status'].startswith('PASS_Q15_HOST_EXPORT')
    assert len(consistency['host_checks']) == 3
    assert all(item['exit_code'] == 0 for item in consistency['host_checks'])
    assert consistency['golden_vectors'] == 4 and consistency['stress_vectors'] == 32
    quantized = {
        item['case']: item['output_q']
        for item in consistency['boundary_vectors'] if 'output_q' in item
    }
    boundary = {
        item['case']: item['result']
        for item in consistency['boundary_vectors'] if 'result' in item
    }
    assert quantized == {'input_min': 0, 'input_max': 255}
    assert boundary['base_route_equal_stops'] is False
    assert boundary['base_route_above_continues'] is True
    assert boundary['corrected_route_equal_stops'] is False
    assert boundary['terminal_accept_equal'] is True
    assert boundary['terminal_reject_above'] is False
    assert boundary['deepest_exit_fallback'] is True
    assert boundary['unreachable_budget'] is True

    freeze_cal = read_json(RESULTS / 'calibration_freeze.json')
    assert freeze_cal['status'] == 'CALIBRATION_FROZEN_BEFORE_P12_TEST_REPLAY'
    assert freeze_cal['test_read'] is False
    assert freeze_cal['thresholds'] == {'B2': 25091.0, 'P-old': 23883.0}
    assert freeze_cal['null'] == {'B2': False, 'P-old': False}
    for name in ('B2', 'P'):
        cert = read_json(RESULTS / f'cic_certificates/{name}.json')
        certificate = cert['certificate']
        assert certificate['risk'] == .10 and certificate['delta'] == .05
        assert np.all(np.diff(certificate['candidate_thresholds']) > 0)
        assert not certificate['null']
        assert certificate['evaluated_candidates'] == len(certificate['steps'])
        assert certificate['steps'][-1]['upper_bound'] <= .10

    parity = read_json(RESULTS / 'decision_parity.json')
    assert parity['status'] == 'PASS'
    for value in parity['decision_assessment']['agreements'].values():
        assert value >= .99
    assert parity['exact_archived_q15_metrics_match']
    assert not parity['independent_final_test']

    hardware = read_json(ROOT / 'reports/P12_Hardware_Measurement.json')
    assert hardware['status'] == 'BLOCKED_NO_CURRENT_DEVICE_P12_MEASUREMENTS'
    assert hardware['current_inventory']['status'] == 'NO_SERIAL_OR_DEBUG_PROBE'
    build = hardware['p12_cross_build']
    assert build['status'] == 'PASS_CROSS_COMPILE_HOST_PARITY_STM32_NOT_RUN'
    assert build['resource_margin']['fits']
    assert build['undefined_symbols'] == []
    assert all(item['exit_code'] == 0 for item in build['host_checks'])
    archived = hardware['archived_device_measurement']
    verify_file(ROOT / archived['report'], archived['report_sha256'])
    assert archived['status'] == 'HISTORICAL_PASS_NOT_RERUN_IN_P12'
    assert archived['replay']['completed'] == archived['replay']['measurements'] == 23490
    assert archived['replay']['mismatches'] == 0
    assert hardware['p12_new_device_cycles'] == 'NOT_MEASURED'
    assert hardware['energy'] == 'NOT_MEASURED'
    assert hardware['end_to_end_sensor'] == 'END_TO_END_SENSOR_TEST_PENDING'

    tinyhar = read_json(RESULTS / 'tinyhar_audit.json')
    assert tinyhar['status'] == 'OFFICIAL_CODE_NOT_FOUND_AND_METHOD_DETAILS_PARTIALLY_BLOCKED'
    assert tinyhar['official_code'] is None
    assert tinyhar['full_text_access'].endswith('HTTP 403')

    for stem in FIGURE_STEMS:
        assert (ROOT / 'figures/p12' / f'{stem}.svg').is_file()
        assert (ROOT / 'figures/p12' / f'{stem}.png').is_file()
    for stem in FIGURE_STEMS[1:]:
        assert (ROOT / 'figures/p12' / f'{stem}.pdf').is_file()
        collision = read_json(REPORTS / f'{stem}.collision.json')
        assert collision['verdict'] == 'PASS'
        assert collision['summary']['fail'] == 0 and collision['summary']['warn'] == 0
        alignment = read_json(REPORTS / f'{stem}.alignment.json')
        assert alignment['verdict'] in {'PASS', 'NOT APPLICABLE'}
    svg_audit = read_json(REPORTS / 'FERC_Method_Overview.svg_audit.log')
    assert svg_audit['verdict'] == 'PASS'
    qa = read_json(REPORTS / 'figure_qa_execution.json')
    assert len(qa) == 9 and all(item['exit_code'] == 0 for item in qa)

    required_reports = [
        'P12_Final_Report.md',
        'P12_Method_Freeze.md',
        'P12_Data_Exposure_Audit.md',
        'P12_Independent_Test_Protocol.md',
        'P12_Quantization_Consistency.md',
        'P12_CIC_Recalibration.md',
        'P12_STM32_Deployment.md',
        'P12_TinyHAR_Baseline_Audit.md',
        'P12_TinyHAR_Comparison_Protocol.md',
        'P12_Host_Device_Parity.md',
    ]
    assert all((ROOT / 'reports' / name).is_file() for name in required_reports)
    raw = {
        str(path.relative_to(ROOT)).replace('\\', '/'): sha256(path)
        for path in sorted((RESULTS).rglob('*'))
        if path.is_file()
    }
    return dict(
        status='PASS_SOFTWARE_WITH_EXTERNAL_BLOCKERS',
        method='P-old',
        p11_hash_checks=p11_checks,
        independent_final_cohort='MISSING',
        host_decision_parity='PASS',
        q15_cic='PASS_EMPIRICAL_CP_NOT_IID_GUARANTEE',
        current_device='NO_SERIAL_OR_DEBUG_PROBE',
        new_device_cycles='NOT_MEASURED',
        energy='NOT_MEASURED',
        tinyhar='OFFICIAL_CODE_AND_FULL_METHOD_NOT_VERIFIED',
        figures=len(FIGURE_STEMS),
        raw_artifacts=raw,
    )


def delivery_files():
    files = [
        path for path in (ROOT / 'reports').glob('P12*.md')
    ] + [
        ROOT / 'reports/P12_Hardware_Measurement.json',
    ]
    files += [path for path in (ROOT / 'reports/p12').rglob('*') if path.is_file()
              and path.name != 'delivery_manifest.json']
    files += [path for path in (ROOT / 'reports').glob('p12_*.log')]
    files += [path for path in (ROOT / 'figures/p12').rglob('*') if path.is_file()]
    files += [path for path in RESULTS.rglob('*') if path.is_file()]
    files += [ROOT / name for name in (
        'configs/p12_frozen_method.yaml',
        'scripts/run_p12.py',
        'scripts/build_p12_report.py',
        'scripts/verify_p12.py',
        'src/ferc_tinyml/p12.py',
        'tests/test_p12_export.py',
        'tests/test_p12_decision_parity.py',
        'firmware/stm32f103/tests/host_p12_boundaries.c',
        'firmware/stm32f103/src/ferc_policy.c',
        'firmware/stm32f103/include/ferc_policy.h',
        'reports/progress.md',
    )]
    return sorted(set(files))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seal', action='store_true')
    parser.add_argument('--check-delivery', action='store_true')
    args = parser.parse_args()
    result = verify()
    manifest_path = REPORTS / 'delivery_manifest.json'
    if args.check_delivery:
        manifest = read_json(manifest_path)
        for path, digest in manifest['artifacts'].items():
            verify_file(ROOT / path, digest)
        for path, digest in manifest['raw_artifacts'].items():
            verify_file(ROOT / path, digest)
    else:
        write_json(REPORTS / 'verification.json', result, require_absent=False)
    if args.seal:
        if manifest_path.exists():
            raise FileExistsError('P12 delivery already sealed')
        revision = subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True
        ).strip()
        commands = [
            dict(command='python -m pytest tests/test_p12_export.py tests/test_p12_decision_parity.py -q (RED)',
                 exit_code=2, log='reports/p12_tests_red.log'),
            dict(command='python -m pytest tests/test_p12_export.py tests/test_p12_decision_parity.py -q',
                 exit_code=0, log='reports/p12_tests_green.log'),
            dict(command='python scripts/run_p12.py --stage freeze', exit_code=0, log='reports/p12_freeze.log'),
            dict(command='python scripts/run_p12.py --stage data-audit', exit_code=0, log='reports/p12_data_audit.log'),
            dict(command='python scripts/run_p12.py --stage export', exit_code=1,
                 log='reports/p12_export_red.log', note='Initial host_test source closure failure retained'),
            dict(command='python scripts/run_p12.py --stage export', exit_code=0, log='reports/p12_export.log'),
            dict(command='python scripts/run_p12.py --stage calibrate', exit_code=0, log='reports/p12_calibrate.log'),
            dict(command='python scripts/run_p12.py --stage parity', exit_code=0, log='reports/p12_parity.log'),
            dict(command='python scripts/run_p12.py --stage hardware', exit_code=0, log='reports/p12_hardware.log'),
            dict(command='python scripts/run_p12.py --stage tinyhar', exit_code=0, log='reports/p12_tinyhar.log'),
            dict(command='python scripts/build_p12_report.py --qa-scripts <installed audit scripts>',
                 exit_code=0, log='reports/p12_report_build.log'),
            dict(command='python -m pytest -q', exit_code=0, log='reports/p12_full_tests.log'),
            dict(command='python -m pip check', exit_code=0, log='reports/p12_pip_check.log'),
            dict(command='python scripts/verify_p12.py', exit_code=0, log='reports/p12_verify.log'),
            dict(command='python scripts/run_p8.py --check (known inherited issue)', exit_code=1,
                 log='reports/p12_p8_readonly.log'),
        ]
        write_json(manifest_path, dict(
            status=result['status'],
            analysis_source_revision=revision,
            executed_from_dirty_p12_tree=True,
            source_hashes={
                str(path.relative_to(ROOT)).replace('\\', '/'): sha256(path)
                for path in delivery_files() if path.suffix in {'.py', '.yaml', '.c', '.h'}
            },
            commands=commands,
            failures_preserved='P12 RED tests, export closure failure, figure QA repairs and inherited P8 mismatch are retained',
            artifacts={
                str(path.relative_to(ROOT)).replace('\\', '/'): sha256(path)
                for path in delivery_files()
            },
            raw_artifacts=result['raw_artifacts'],
            declared_gaps=dict(
                independent_final_cohort='MISSING',
                current_device='NO_SERIAL_OR_DEBUG_PROBE',
                p12_device_cycles='NOT_MEASURED',
                p12_stack_high_water='NOT_MEASURED',
                energy='NOT_MEASURED',
                end_to_end_sensor='END_TO_END_SENSOR_TEST_PENDING',
                tinyhar_official_code='NOT_FOUND',
            ),
        ))
    print(json.dumps({
        key: value for key, value in result.items() if key != 'raw_artifacts'
    }, ensure_ascii=False))


if __name__ == '__main__':
    main()
