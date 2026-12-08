"""Verify P11 real-data artifacts and seal a SHA256 delivery index."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd

import run_p10 as p10
from run_p11 import ROOT, TABLES, OUT, FAMILIES, CONFIG, read_json, write_json, history_hashes
from ferc_tinyml.data import sha256, verify_file


POLICIES = ['E1', 'E2', 'E3', 'E4', *FAMILIES, *[f'{name}-budget' for name in FAMILIES]]


def assert_records(stored_rows, frame):
    assert len(stored_rows) == len(frame), (len(stored_rows), len(frame))
    for stored, actual in zip(stored_rows, frame.to_dict('records')):
        assert set(stored).issubset(actual), (set(stored), set(actual))
        for key, value in stored.items():
            if value is None:
                assert pd.isna(actual[key]), key
            elif isinstance(value, (float, int, np.floating, np.integer)) and not isinstance(value, bool):
                assert np.isclose(value, actual[key], rtol=0, atol=1e-8), (key, value, actual[key])
            else:
                assert value == actual[key], (key, value, actual[key])


def verify():
    stages = {name: read_json(TABLES / f'{name}.json') for name in ('audit', 'develop', 'calibrate', 'evaluate')}
    config = read_json(CONFIG)
    expected = {(group, seed) for group in p10.GROUP_NAMES for seed in config['seeds']}
    for stage, payload in stages.items():
        assert payload['status'] == 'COMPLETED' and payload['stage'] == stage
        assert len(payload['results']) == 55
        assert {(row['group'], row['seed']) for row in payload['results']} == expected
    selection = read_json(TABLES / 'selection_freeze.json')
    assert selection['status'] == 'GLOBAL_FAMILY_FROZEN_BEFORE_CIC_AND_TEST'
    assert selection['selection_role'] == 'model_select' and selection['selected_family'] == 'F4'
    assert config['risk'] == .10 and config['delta'] == .05
    assert config['score_fit_role'] == 'router_fit' and config['selection_role'] == 'model_select'

    p10_manifest = read_json(ROOT / 'reports/p10/delivery_manifest.json')
    p10_raw = {key.replace('\\', '/'): value for key, value in p10_manifest['raw_artifacts'].items()}
    raw = {}
    checks = 0
    for audit, develop, calibrate, evaluation in zip(
            stages['audit']['results'], stages['develop']['results'],
            stages['calibrate']['results'], stages['evaluate']['results']):
        group, seed = audit['group'], audit['seed']
        assert (develop['group'], develop['seed']) == (calibrate['group'], calibrate['seed']) == (
            evaluation['group'], evaluation['seed']) == (group, seed)
        directory = OUT / f'{group}-s{seed}'
        p10_directory = p10.OUT / f'{group}-s{seed}'
        p10_key = str(p10_directory.relative_to(ROOT)).replace('\\', '/')
        p10_hashes = p10_raw[p10_key]

        hashes = {}
        for name, digest in [
                ('audit.json', develop['audit_sha256']),
                ('development_freeze.json', calibrate['development_freeze_sha256']),
                ('cic_freeze.json', evaluation['cic_freeze_sha256']),
                ('routes.npz', evaluation['routes_sha256'])]:
            verify_file(directory / name, digest)
            hashes[name] = digest
            checks += 1
        hashes['evaluation.json'] = sha256(directory / 'evaluation.json')
        checks += 1
        verify_file(directory / 'cic_cal.npz', calibrate['cic_cal_sha256'])
        hashes['cic_cal.npz'] = calibrate['cic_cal_sha256']
        checks += 1
        verify_file(p10_directory / 'test.npz', evaluation['test_source_sha256'])
        assert evaluation['test_source_sha256'] == p10_hashes['test.npz']
        for role, digest in develop['source_caches'].items():
            verify_file(p10_directory / f'{role}.npz', digest)
            checks += 1

        audit_record = read_json(directory / 'audit.json')
        frozen = read_json(directory / 'development_freeze.json')
        cal = read_json(directory / 'cic_freeze.json')
        evaluated = read_json(directory / 'evaluation.json')
        assert audit_record['same_score'] and audit_record['old_score_sha256'] == audit_record['p10_score_sha256']
        assert audit_record['training_role_reuse']['score_fit'] == audit_record['roles']['router_fit']
        assert frozen['training_role_reuse'] and not frozen['actual_calibration_or_test_used_for_selection']
        assert frozen['selection_role'] == 'model_select' and frozen['config_sha256'] == sha256(CONFIG)
        assert frozen['scorer']['parameter_count'] == 30
        assert frozen['scorer']['terminal_macs'] == 9 and frozen['scorer']['online_future_information'] is False
        assert frozen['selected_index'] in range(len(config['score_l2']))
        assert np.isfinite(np.asarray(frozen['scorer']['weights'])).all()
        assert frozen['policies']['E1'] == frozen['policies']['E2']
        assert frozen['policies']['E3'] == frozen['policies']['E4']
        assert frozen['policies']['F1']['router'] == 'old' and frozen['policies']['F1']['score'] == 'old'
        assert frozen['policies']['F2']['router'] == 'old' and frozen['policies']['F2']['score'] == 'p11'
        assert frozen['policies']['F3']['router'] == 'p10' and frozen['policies']['F3']['score'] == 'old'
        assert frozen['policies']['F4']['router'] == 'p10' and frozen['policies']['F4']['score'] == 'p11'
        assert selection['freezes'][f'{group}-s{seed}'] == sha256(directory / 'development_freeze.json')
        assert cal['development_freeze_sha256'] == sha256(directory / 'development_freeze.json')
        assert cal['selection_freeze_sha256'] == sha256(TABLES / 'selection_freeze.json')
        assert cal['role'] == 'cic_cal' and cal['no_reselection']
        assert set(cal['certificates']) == set(POLICIES)
        for name in POLICIES:
            certificate = cal['certificates'][name]['certificate']
            assert certificate['risk'] == .10 and certificate['delta'] == .05
            assert np.all(np.diff(certificate['candidate_thresholds']) > 0)
            assert certificate['null'] == (certificate['threshold'] is None)
            if certificate['stopped_index'] is not None:
                assert certificate['evaluated_candidates'] == certificate['stopped_index'] + 1
        assert evaluated == evaluation and evaluated['historical_parity'] == {name: 'PASS_HISTORICAL_ROUTE_SCORE_CIC'
                                                                              for name in ('E1', 'E2', 'E3', 'E4')}
        assert not evaluated['unexposed_final_test_used']
        assert len(evaluated['metrics']) == 12 and len(evaluated['matching']) == 32
        assert {row['variant'] for row in evaluated['metrics']} == set(POLICIES)
        assert all(row['mcu_cycles'] == 'NOT_MEASURED' for row in evaluated['metrics'])
        assert directory.joinpath('development_freeze.json').stat().st_mtime_ns <= directory.joinpath('cic_freeze.json').stat().st_mtime_ns
        raw[str(directory.relative_to(ROOT)).replace('\\', '/')] = hashes

    metrics = pd.read_csv(TABLES / 'metrics.csv')
    matching = pd.read_csv(TABLES / 'matching.csv')
    gates = pd.read_csv(TABLES / 'gate_points.csv')
    interactions = pd.read_csv(TABLES / 'interactions.csv')
    candidates = pd.read_csv(TABLES / 'cic_candidates.csv')
    assert (len(metrics), len(matching), len(gates), len(interactions), len(candidates)) == (660, 1760, 6413, 495, 5753)
    assert_records([row for run in stages['evaluate']['results'] for row in run['metrics']], metrics)
    assert_records([row for run in stages['evaluate']['results'] for row in run['matching']], matching)
    assert_records([row for run in stages['evaluate']['results'] for row in run['gate_points']], gates)
    assert_records([row for run in stages['evaluate']['results'] for row in run['interactions']], interactions)
    assert_records([row for run in stages['calibrate']['results'] for row in run['diagnostics']], candidates)
    assert pd.read_csv(TABLES / 'seed_summary.csv').shape == (2112, 10)
    assert pd.read_csv(TABLES / 'paired_effects.csv').shape == (1056, 10)
    assert pd.read_csv(TABLES / 'interaction_summary.csv').shape == (495, 10)
    assert pd.read_csv(TABLES / 'budget_feasibility.csv').shape == (220, 7)
    assert pd.read_csv(TABLES / 'joint_requirement_costs.csv').shape == (660, 20)

    figure_qa = read_json(TABLES / 'figure_qa_execution.json')
    assert len(figure_qa) == 12 and all(item['exit_code'] == 0 for item in figure_qa)
    for kind in ('alignment', 'collision'):
        reports = list(TABLES.glob(f'P11_*.{kind}.json'))
        assert len(reports) == 6
        assert all(read_json(path).get('verdict') == 'PASS' for path in reports)
        if kind == 'collision':
            assert all(read_json(path)['summary']['fail'] == 0 and read_json(path)['summary']['warn'] == 0
                       for path in reports)
    source_validation = read_json(ROOT / 'reports/p11_figure_source_validation.json')
    assert source_validation['summary']['ready'] and source_validation['summary']['counts']['FAIL'] == 0
    for name in ('AUROC_Comparison', 'AURC_Comparison', 'Risk_Coverage', 'CIC_Certification',
                 'Risk_Runtime_Pareto', 'Correct_Acceptance_Efficiency'):
        for suffix in ('svg', 'pdf', 'png'):
            assert ROOT.joinpath('figures', f'P11_{name}.{suffix}').is_file()
    observations = read_json(TABLES / 'figure_observations.json')
    assert observations['rows'] == 660 and observations['matching_rows'] == 1760
    assert observations['groups'] == 11 and observations['seeds_per_group'] == 5
    assert observations['no_downsampling'] and observations['all_other_policies_retained_in_tables']
    assert read_json(TABLES / 'history_before.json') == history_hashes(), 'Protected P8/P9/P10 history changed'
    return dict(status='PASS_SOFTWARE_WITH_DECLARED_GAPS', runs=55, policies=660,
                matching_rows=1760, cic_candidate_rows=5753, gate_points=6413,
                checked_raw_hashes=checks, raw_artifacts=raw, history_hashes_unchanged=True,
                hardware_new='NOT_MEASURED', independent_final_cohort='MISSING',
                training_role_reuse='router_fit reused for score fit; disclosed')


def delivery_files():
    files = [path for path in TABLES.rglob('*') if path.is_file() and path.name != 'delivery_manifest.json']
    files += list((ROOT / 'reports').glob('P11_*.md')) + list((ROOT / 'reports').glob('p11_*.log'))
    files += list((ROOT / 'figures').glob('P11_*'))
    files.append(ROOT / 'reports/progress.md')
    files += [ROOT / name for name in (
        'scripts/run_p11.py', 'scripts/build_p11_report.py', 'scripts/verify_p11.py',
        'src/ferc_tinyml/p11_scoring.py', 'tests/test_p11_scoring.py',
        'configs/p11_decoupling.json', 'docs/superpowers/plans/2026-11-17-p11-decoupling.md')]
    return sorted(set(files))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seal', action='store_true')
    parser.add_argument('--check-delivery', action='store_true')
    args = parser.parse_args()
    result = verify()
    manifest_path = TABLES / 'delivery_manifest.json'
    if args.check_delivery:
        manifest = read_json(manifest_path)
        for path, digest in manifest['artifacts'].items():
            verify_file(ROOT / path, digest)
        for directory, hashes in manifest['raw_artifacts'].items():
            for name, digest in hashes.items():
                verify_file(ROOT / directory / name, digest)
    else:
        write_json(TABLES / 'verification.json', result)
    if args.seal:
        if manifest_path.exists():
            raise FileExistsError('P11 delivery already sealed')
        revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
        commands = [
            dict(command='python scripts/run_p11.py --stage audit', exit_code=1,
                 log='reports/p11_audit_execution.log', note='Initial Windows path-key failure retained'),
            dict(command='python scripts/run_p11.py --stage audit', exit_code=0, log='reports/p11_audit_retry.log'),
            dict(command='python scripts/run_p11.py --stage develop', exit_code=0, log='reports/p11_develop_execution.log'),
            dict(command='python scripts/run_p11.py --stage calibrate', exit_code=0, log='reports/p11_calibrate_execution.log'),
            dict(command='python scripts/run_p11.py --stage evaluate', exit_code=0, log='reports/p11_evaluate_execution.log'),
            dict(command='python scripts/build_p11_report.py --qa-scripts <installed audit scripts>', exit_code=0,
                 log='reports/p11_report_build_final.log'),
            dict(command='python -m pytest -q', exit_code=0, log='reports/p11_full_tests_final.log'),
            dict(command='python -m ferc_tinyml.cli smoke --prepared data/prepared/uci_har', exit_code=0,
                 log='reports/p11_smoke_final.log'),
            dict(command='python -m pip check', exit_code=0, log='reports/p11_pip_check.log'),
            dict(command='python scripts/verify_p11.py', exit_code=0, log='reports/p11_verify.log'),
            dict(command='python scripts/run_p8.py --check (known inherited index mismatch)', exit_code=1,
                 log='reports/p11_p8_readonly.log'),
        ]
        write_json(manifest_path, dict(
            status=result['status'], analysis_source_revision=revision,
            executed_from_dirty_p11e_tree=True,
            source_hashes={str(p.relative_to(ROOT)).replace('\\', '/'): sha256(p) for p in delivery_files()
                           if p.parts[-2:] == ('scripts', p.name) or p.name in (
                               'p11_scoring.py', 'test_p11_scoring.py', 'p11_decoupling.json')},
            commands=commands,
            failures_preserved='P11 audit path RED, report import RED, source-QA WARN, and historical P8 index mismatch are retained',
            artifacts={str(p.relative_to(ROOT)).replace('\\', '/'): sha256(p) for p in delivery_files()},
            raw_artifacts=result['raw_artifacts'],
            declared_gaps=dict(new_mcu_cycles='NOT_MEASURED', new_mcu_memory='NOT_MEASURED',
                               energy='NOT_MEASURED', independent_final_cohort='MISSING',
                               training_role_reuse='score-fit reused router-fit subjects'),
        ))
    print(json.dumps({key: value for key, value in result.items() if key != 'raw_artifacts'}, ensure_ascii=False))


if __name__ == '__main__':
    main()
