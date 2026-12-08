"""Verify and seal P13 parity, deployment and data-gate evidence."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np

from run_p13 import RESULTS, REPORTS, ROOT, meta, read_json, write_json
from ferc_tinyml.data import sha256, verify_file


FIGURES = (
    'Quantization_Parity', 'Decision_Mismatch', 'CIC_Risk_Coverage',
    'MCU_Runtime', 'MCU_Memory', 'Method_Comparison',
)
REPORTS_REQUIRED = (
    'P13_Final_Report.md', 'P13_Decision_Parity_Audit.md',
    'P13_CIC_Deployment_Consistency.md', 'P13_STM32_Full_Validation.md',
    'P13_Runtime_Profiling.md', 'P13_Memory_Profiling.md',
    'P13_Energy_Measurement.md', 'P13_Independent_Data_Plan.md',
    'P13_Data_Collection_Requirements.md', 'P13_Final_Evaluation_Protocol.md',
)


def verify_p12_history():
    manifest = read_json(ROOT / 'reports/p12/delivery_manifest.json')
    checked = 0
    for name, digest in manifest['artifacts'].items():
        if name == 'reports/progress.md':
            continue
        verify_file(ROOT / name, digest)
        checked += 1
    for name, digest in manifest['raw_artifacts'].items():
        verify_file(ROOT / name, digest)
        checked += 1
    return checked


def verify():
    p12_checks = verify_p12_history()
    assert p12_checks >= 100
    parity = read_json(RESULTS / 'decision_parity_audit.json')
    assert parity['status'] == 'PASS_PARITY_AUDIT_STM32_NOT_VERIFIED'
    assert parity['host_calls'] == parity['test_windows'] * 5 == 23490
    assert parity['host_to_q15_mismatches'] == 0
    for mode in ('B2', 'P'):
        values = parity['agreement'][mode]
        assert values['q15_host_score_exact']
        assert values['q15_host_exit'] == values['q15_host_prediction'] == values['q15_host_acceptance'] == 1.0
        assert values['exit'] >= .99 and values['prediction'] >= .99 and values['acceptance'] >= .99
    for name, digest in parity['artifacts'].items():
        verify_file(ROOT / name, digest)
    mismatches = np.genfromtxt(
        RESULTS / 'parity/acceptance_mismatches.csv',
        delimiter=',', names=True, dtype=None, encoding='utf-8',
    )
    assert len(mismatches) == 74

    cic = read_json(RESULTS / 'cic_deployment_consistency.json')
    assert cic['status'] == 'PASS_DEPLOYMENT_SCORE_CIC_CONSISTENT'
    assert cic['previous_thresholds_match']
    assert cic['thresholds'] == {'B2': 25091.0, 'P-old': 23883.0}
    assert cic['null'] == {'B2': False, 'P-old': False}
    assert not cic['test_used_for_fit_or_threshold_selection']

    hardware = read_json(RESULTS / 'hardware_validation.json')
    assert hardware['status'] == 'BLOCKED_NO_CURRENT_DEVICE_P13_MEASUREMENTS'
    assert hardware['inventory']['status'] == 'NO_SERIAL_OR_DEBUG_PROBE'
    assert hardware['cross_build']['status'] == 'PASS_CROSS_COMPILE_HOST_PARITY_STM32_NOT_RUN'
    assert hardware['cross_build']['resource_margin']['fits']
    assert hardware['current_p13_device_execution'] == 'NOT_VERIFIED'
    assert hardware['energy'] == 'ENERGY_NOT_MEASURED'
    assert hardware['storage']['model_payload_bytes'] > 0
    assert hardware['storage']['policy_payload_bytes'] > 0

    protocol = read_json(RESULTS / 'final_protocol.json')
    assert protocol['status'] == 'INDEPENDENT_FINAL_TEST_NOT_RUN_DATA_COLLECTION_PENDING'
    assert protocol['available_unexposed_sessions'] == 0
    assert not (RESULTS / 'independent_test').exists()
    assert (ROOT / 'src/ferc_tinyml/data/new_session_import.py').is_file()
    assert (ROOT / 'scripts/run_p13_final_test.py').is_file()

    for stem in FIGURES:
        for suffix in ('svg', 'pdf', 'png'):
            assert (ROOT / 'figures/p13' / f'{stem}.{suffix}').is_file()
        collision = read_json(REPORTS / f'{stem}.collision.json')
        assert collision['verdict'] == 'PASS'
        assert collision['summary']['fail'] == 0 and collision['summary']['warn'] == 0
        alignment = read_json(REPORTS / f'{stem}.alignment.json')
        assert alignment['verdict'] in {'PASS', 'NOT APPLICABLE'}
    qa = read_json(REPORTS / 'figure_qa_execution.json')
    assert len(qa) == 12 and all(item['exit_code'] == 0 for item in qa)
    assert all((ROOT / 'reports' / name).is_file() for name in REPORTS_REQUIRED)
    assert (ROOT / 'figures/p13/P13_Captions.md').is_file()
    assert (REPORTS / 'qa_notes.md').is_file()

    raw = {
        str(path.relative_to(ROOT)).replace('\\', '/'): sha256(path)
        for path in sorted(RESULTS.rglob('*')) if path.is_file()
        and 'independent_test' not in path.parts
    }
    return dict(
        status='PASS_SOFTWARE_WITH_EXTERNAL_BLOCKERS',
        p12_hash_checks=p12_checks,
        host_c_calls=parity['host_calls'],
        host_q15_mismatches=parity['host_to_q15_mismatches'],
        float_q15_acceptance_mismatches=int(len(mismatches)),
        cic_thresholds=cic['thresholds'],
        current_device='NO_SERIAL_OR_DEBUG_PROBE',
        p13_device_cycles='NOT_MEASURED',
        energy='ENERGY_NOT_MEASURED',
        independent_final_cohort='DATA_COLLECTION_PENDING',
        figures=len(FIGURES),
        raw_artifacts=raw,
    )


def delivery_files():
    files = [path for path in (ROOT / 'reports').glob('P13*.md')]
    files += [path for path in (REPORTS).rglob('*') if path.is_file()
              and path.name != 'delivery_manifest.json']
    files += list((ROOT / 'reports').glob('p13_*.log'))
    files += [path for path in (ROOT / 'figures/p13').rglob('*') if path.is_file()]
    files += [path for path in RESULTS.rglob('*') if path.is_file()]
    files += [ROOT / name for name in (
        'configs/p13_final_protocol.yaml',
        'scripts/run_p13.py',
        'scripts/build_p13_report.py',
        'scripts/run_p13_final_test.py',
        'scripts/verify_p13.py',
        'src/ferc_tinyml/p13.py',
        'src/ferc_tinyml/data/__init__.py',
        'src/ferc_tinyml/data/new_session_import.py',
        'firmware/stm32f103/tests/host_policy_batch.c',
        'tests/test_p13_import.py',
        'tests/test_p13_parity.py',
        'docs/superpowers/plans/2026-11-17-p13-parity.md',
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
            raise FileExistsError('P13 delivery already sealed')
        revision = subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True
        ).strip()
        commands = [
            dict(command='python -m pytest tests/test_p13_import.py tests/test_p13_parity.py -q (RED)',
                 exit_code=2, log='reports/p13_tests_red.log'),
            dict(command='python -m pytest tests/test_p13_import.py tests/test_p13_parity.py -q',
                 exit_code=0, log='reports/p13_tests_green.log'),
            dict(command='python scripts/run_p13.py --stage parity', exit_code=0,
                 log='reports/p13_parity.log'),
            dict(command='python scripts/run_p13.py --stage cic', exit_code=0,
                 log='reports/p13_cic.log'),
            dict(command='python scripts/run_p13.py --stage hardware', exit_code=0,
                 log='reports/p13_hardware.log'),
            dict(command='python scripts/run_p13.py --stage protocol', exit_code=0,
                 log='reports/p13_protocol.log'),
            dict(command='python scripts/build_p13_report.py --qa-scripts <installed audit scripts>',
                 exit_code=0, log='reports/p13_report_build.log'),
            dict(command='python -m pytest -q', exit_code=0, log='reports/p13_full_tests.log'),
            dict(command='python -m pip check', exit_code=0, log='reports/p13_pip_check.log'),
            dict(command='python scripts/verify_p13.py', exit_code=0, log='reports/p13_verify.log'),
            dict(command='python scripts/run_p8.py --check (known inherited issue)',
                 exit_code=1, log='reports/p13_p8_readonly.log'),
        ]
        write_json(manifest_path, dict(
            status=result['status'],
            analysis_source_revision=revision,
            executed_from_dirty_p13_tree=True,
            source_hashes={
                str(path.relative_to(ROOT)).replace('\\', '/'): sha256(path)
                for path in delivery_files()
                if path.suffix in {'.py', '.c', '.h', '.yaml'}
            },
            commands=commands,
            failures_preserved='P13 RED tests and three figure-layout QA failures are retained',
            artifacts={
                str(path.relative_to(ROOT)).replace('\\', '/'): sha256(path)
                for path in delivery_files()
            },
            raw_artifacts=result['raw_artifacts'],
            declared_gaps=dict(
                independent_final_cohort='DATA_COLLECTION_PENDING',
                current_device='NO_SERIAL_OR_DEBUG_PROBE',
                p13_device_cycles='NOT_MEASURED',
                p13_stack_high_water='NOT_MEASURED',
                energy='ENERGY_NOT_MEASURED',
                sensor_end_to_end='END_TO_END_SENSOR_TEST_PENDING',
                tinyhar_official_code='NOT_FOUND',
            ),
        ))
    print(json.dumps({
        key: value for key, value in result.items() if key != 'raw_artifacts'
    }, ensure_ascii=False))


if __name__ == '__main__':
    main()
