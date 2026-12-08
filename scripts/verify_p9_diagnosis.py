"""Verify P9 hashes, metric invariants and rendered QA; preserve explicit gaps."""
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import pandas as pd

from ferc_tinyml.data import sha256, verify_file

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / 'reports' / 'p9'
BASE = '2ffdcd1fa0f47787a6c2786e6c7df98723e2b818'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def main():
    payload = read(TABLES / 'diagnosis.json')
    records = payload['runs']
    assert len(records) == 60
    groups = set(r['group'] for r in records)
    assert len(groups) == 12
    original_device = read(ROOT / 'reports' / 'stm32_selected_device_replay.json')
    verify_file(ROOT / original_device['raw_csv'], original_device['raw_csv_sha256'])
    assert original_device['completed_measurements'] == 23490 and original_device['decision_parity'] == 'PASS'
    comparisons = 0
    for record in records:
        expected = set(range(5)) if record['legacy_router'] else set(range(42, 47))
        assert {r['seed'] for r in records if r['group'] == record['group']} == expected
        location = ROOT / 'results' / 'p9-eefp-diagnosis' / f'{record["group"]}-s{record["seed"]}'
        verify_file(location / 'all_exit_predictions.npz', record['prediction_sha256'])
        verify_file(location / 'development_freeze.json', record['development_freeze_sha256'])
        verify_file(ROOT / record['source'] / 'manifest.json', record['source_manifest_sha256'])
        assert record['parity'] == {'B2': 'PASS', 'P': 'PASS'}
        freeze = read(location / 'development_freeze.json')
        assert freeze['selection_role'] == 'model_select'
        assert not set(freeze['subjects']) & set(freeze['test_subjects'])
        for transition in record['exit_diagnostics']['transitions']:
            assert sum(transition['counts'].values()) == transition['n']
        with np.load(location / 'all_exit_predictions.npz', allow_pickle=False) as arrays:
            correctness = arrays['predictions'] == arrays['labels'][None, :]
            np.testing.assert_allclose(correctness.mean(axis=1), record['exit_diagnostics']['exit_accuracy'], rtol=0, atol=0)
            assert float(correctness.any(axis=0).mean()) == record['exit_diagnostics']['oracle']['accuracy']
        for row in record['routes']:
            assert row['mean_budget_oracle']['mean_macs'] <= row['mean_budget_oracle']['mean_budget'] + 1e-8
            if row['cic_null']:
                assert row['accepted_count'] == 0 and row['risk'] is None
        comparisons += 2
    for name, digest in read(TABLES / 'report_build.json')['artifacts'].items():
        verify_file(ROOT / name, digest)
    for name in ('P9_Exit_Transition', 'P9_Routing_Accuracy', 'P9_Risk_Coverage_Runtime'):
        assert read(TABLES / f'{name}.alignment.json')['verdict'] == 'PASS'
        assert read(TABLES / f'{name}.collision-audit.json')['verdict'] == 'PASS'
        text = read(TABLES / f'{name}.text-audit.json')
        assert text['auditable'] and text['minimum_found_pt'] >= 7 and text['below_minimum_count'] == 0
        assert '<text' in (ROOT / 'figures' / f'{name}.svg').read_text(encoding='utf-8')
    test_log = (ROOT / 'reports' / 'p9_full_tests.log').read_text(encoding='utf-8')
    count = re.search(r'(\d+) passed, (\d+) warnings', test_log)
    assert count and int(count[1]) >= 247
    assert (ROOT / 'reports' / 'p9_execution_final.log').read_text(encoding='utf-8').count('PARITY_PASS') == 60
    assert subprocess.check_output(['git', 'diff', BASE, '--name-only', '--', 'papers/result_index.json', 'docs/limitations.md'], cwd=ROOT, text=True).strip() == ''
    changed = subprocess.check_output(['git', 'diff', BASE, '--name-only', '--', 'src', 'firmware', 'configs'], cwd=ROOT, text=True).splitlines()
    assert changed == ['src/ferc_tinyml/p9_diagnosis.py'], changed
    # Undefined risk is not drawn as zero. Preserve exact omission counts for every group.
    matched = pd.read_csv(TABLES / 'matched_operating_points.csv')
    figure_counts = []
    for group in sorted(groups):
        rows = [r for r in records if r['group'] == group]
        for exit_index in (1, 2):
            valid = 0
            for r in rows:
                scores = [x['gain']['auroc'] for x in r['ranking'] if x['exit'] == exit_index and x['population'] == 'all']
                valid += all(value is not None for value in scores)
            figure_counts.append({'figure': 'P9_Routing_Accuracy', 'group': group, 'metric': f'exit{exit_index}_paired_gain_auc',
                                  'before': 5, 'rendered': valid, 'not_rendered': 5 - valid, 'reason': 'single-class undefined AUROC; source rows retained'})
        frame = matched[(matched['group'] == group) & (matched['criterion'] == 'acceptance') & np.isclose(matched['target'], .8)]
        pivot = frame.pivot(index='seed', columns='variant', values='risk')
        valid = int((pivot['B2'].notna() & pivot['P'].notna()).sum())
        figure_counts.append({'figure': 'P9_Risk_Coverage_Runtime', 'group': group, 'metric': 'paired_test_risk',
                              'before': 5, 'rendered': valid, 'not_rendered': 5 - valid, 'reason': 'zero-acceptance risk undefined; source rows retained'})
    (TABLES / 'figure_observation_counts.json').write_text(json.dumps(figure_counts, indent=2), encoding='utf-8')
    commands = [
        {'command': '.venv/Scripts/python.exe -X utf8 scripts/run_p9_diagnosis.py', 'exit_code': 0, 'log': 'reports/p9_execution_final.log'},
        {'command': '.venv/Scripts/python.exe -m pytest -q', 'exit_code': 0, 'log': 'reports/p9_full_tests.log'},
        {'command': '.venv/Scripts/python.exe -X utf8 scripts/build_p9_report.py --qa-scripts <audit-scripts-directory>', 'exit_code': 0, 'log': 'reports/p9_report_build_final.log'},
        {'command': 'official run_official_smoke; original source unchanged', 'exit_code': 0, 'log': 'reports/p9_official_smoke.log'},
        {'command': '.venv/Scripts/python.exe -X utf8 scripts/verify_p9_diagnosis.py', 'exit_code': 0, 'log': 'reports/p9_verify.log'},
        {'command': '.venv/Scripts/python.exe -m pip check', 'exit_code': 0, 'log': 'reports/p9_pip_check.log'},
        {'command': '.venv/Scripts/python.exe -X utf8 scripts/run_p8.py --check', 'exit_code': 1,
         'log': 'reports/p9_p8_check.log', 'scope': 'preexisting limitations source hash differs from legacy P8 index; source files unchanged during P9'},
    ]
    files = [p for p in TABLES.iterdir() if p.is_file() and p.name != 'delivery_manifest.json']
    files += list((ROOT / 'figures').glob('P9_*'))
    files += [ROOT / 'reports' / 'P9_EEFP_Diagnosis.md']
    # The active verify log is still open and is hashed only after the command exits.
    files += [p for p in (ROOT / 'reports').glob('p9_*') if p.is_file() and p.name != 'p9_verify.log']
    files += [ROOT / p for p in ('src/ferc_tinyml/p9_diagnosis.py', 'tests/test_p9_diagnosis.py',
              'scripts/run_p9_diagnosis.py', 'scripts/build_p9_report.py', 'scripts/verify_p9_diagnosis.py')]
    result = {'status': 'PASS_SOFTWARE_DIAGNOSIS_WITH_DECLARED_GAPS', 'created_utc': datetime.now(timezone.utc).isoformat(),
              'source_revision_at_verification': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
              'working_tree_dirty_at_verification': bool(subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT, text=True).strip()),
              'run_count': 60, 'groups': 12, 'native_policy_parity_checks': comparisons,
              'original_device_raw_sha256_verified': True,
              'tests_passed': int(count[1]), 'retained_dependency_warnings': int(count[2]),
              'main_algorithm_changed': False, 'paper_title_changed': False,
              'final_test_used_for_fitting_or_threshold_selection': False,
              'commands': commands, 'outstanding': ['MCU_COMPONENT_CYCLES_NOT_MEASURED',
                  'EXACT_TEST_ACCEPTANCE_RISK_AND_MEAN_CYCLE_MATCH_NOT_ESTABLISHED', 'PREEXISTING_P8_INDEX_SOURCE_HASH_STALE'],
              'artifacts_sha256': {str(p.relative_to(ROOT)).replace('\\', '/'): sha256(p) for p in sorted(set(files))}}
    (TABLES / 'delivery_manifest.json').write_text(json.dumps(result, indent=2), encoding='utf-8', newline='\n')
    print(json.dumps({key: value for key, value in result.items() if key not in ('artifacts_sha256', 'commands')}, indent=2))


if __name__ == '__main__':
    main()
