"""Verify P10 real artifacts and optionally seal a delivery SHA256 index."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd

from run_p10 import ROOT, TABLES, OUT, GROUP_NAMES, read_json, write_json, history_snapshot
from ferc_tinyml.data import sha256, verify_file


def verify():
    stage = {s: read_json(TABLES / f'stage_{s}.json') for s in 'abc'}
    expected = {(g, s) for g in GROUP_NAMES for s in range(42, 47)}
    for phase, d in stage.items():
        assert {(r['group'], r['seed']) for r in d['results']} == expected, phase
        assert len(d['results']) == 55
    raw = {}; checks = 0
    for a, b, c in zip(stage['a']['results'], stage['b']['results'], stage['c']['results']):
        assert (a['group'], a['seed']) == (b['group'], b['seed']) == (c['group'], c['seed'])
        directory = OUT / f"{a['group']}-s{a['seed']}"
        hashes = {}
        for name, digest in [('stage_a.json', a['file_sha256']), ('routing_freeze.json', b['freeze_sha256']),
                             ('cic_freeze.json', c['cic_freeze_sha256']), ('test.npz', c['test_sha256']), ('routes.npz', c['routes_sha256'])]:
            verify_file(directory / name, digest); hashes[name] = digest; checks += 1
        for role, digest in a['provenance']['caches'].items():
            verify_file(directory / f'{role}.npz', digest); hashes[f'{role}.npz'] = digest; checks += 1
        e = read_json(directory / 'evaluation.json'); hashes['evaluation.json'] = sha256(directory / 'evaluation.json')
        assert e == c
        f = read_json(directory / 'routing_freeze.json'); cal = read_json(directory / 'cic_freeze.json')
        assert f['selection_roles'] == ['router_fit', 'pilot', 'model_select']
        assert f['no_cic_or_test_selection'] and cal['role'] == 'cic_cal'
        assert cal['routing_freeze_sha256'] == sha256(directory / 'routing_freeze.json')
        assert directory.joinpath('routing_freeze.json').stat().st_mtime_ns <= directory.joinpath('cic_freeze.json').stat().st_mtime_ns <= directory.joinpath('test.npz').stat().st_mtime_ns
        for value in cal['results'].values():
            assert value['risk'] == .1 and value['delta'] == .05
            assert np.all(np.diff(value['candidate_thresholds']) > 0)
            if value['stopped_index'] is not None:
                assert value['evaluated_candidates'] == value['stopped_index'] + 1
            assert value['null'] == (value['threshold'] is None)
        assert e['online_future_information'] is False
        assert e['native_parity'] == {n: 'PASS_NATIVE_ROUTE_SCORE_AND_CIC' for n in ('B2', 'P-old')}
        raw[str(directory.relative_to(ROOT))] = hashes
    metrics = pd.read_csv(TABLES / 'metrics.csv'); matching = pd.read_csv(TABLES / 'matching.csv')
    assert len(metrics) == 550 and len(matching) == 2310
    for name, table in [('metrics', metrics), ('matching', matching)]:
        expected_rows = [r for c in stage['c']['results'] for r in c[name]]
        for stored, actual in zip(expected_rows, table.to_dict('records')):
            assert stored.keys() == actual.keys()
            for key, value in stored.items():
                if value is None: assert pd.isna(actual[key]), key
                elif isinstance(value, (float, int)) and not isinstance(value, bool): assert np.isclose(value, actual[key], rtol=0, atol=1e-8), key
                else: assert value == actual[key], key
    for csv in ('seed_summary.csv', 'paired_effects.csv'):
        frame = pd.read_csv(TABLES / csv)
        count = 'valid_n' if csv.startswith('seed') else 'paired_n'
        singleton = frame[frame[count] < 2]
        assert singleton[['std', 'ci_low', 'ci_high']].isna().all().all(), 'Invalid singleton interval'
    for item in read_json(TABLES / 'figure_qa_execution.json'):
        assert item['exit_code'] == 0
    for path in TABLES.glob('P10_*.collision.json'):
        assert read_json(path)['summary']['fail'] == 0
    assert read_json(TABLES / 'history_before.json') == history_snapshot(), 'Prior evidence changed'
    return dict(status='PASS_SOFTWARE_WITH_DECLARED_GAPS', runs=55, policies=550, matching_rows=2310,
                native_parity_checks=110, checked_raw_hashes=checks, raw_artifacts=raw,
                history_hashes_unchanged=True, hardware_new='NOT_MEASURED', independent_final_cohort='MISSING')


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--seal', action='store_true'); parser.add_argument('--check-delivery', action='store_true')
    args = parser.parse_args()
    result = verify()
    if args.check_delivery:
        for path, digest in read_json(TABLES / 'delivery_manifest.json')['artifacts'].items():
            verify_file(ROOT / path, digest)
    else:
        write_json(TABLES / 'verification.json', result)
    if args.seal:
        target = TABLES / 'delivery_manifest.json'
        if target.exists(): raise FileExistsError('Delivery already sealed')
        files = [p for p in TABLES.rglob('*') if p.is_file()]
        files += list((ROOT / 'reports').glob('P10_*.md')) + list((ROOT / 'reports').glob('p10_*.log'))
        files += list((ROOT / 'figures').glob('P10_*'))
        files += [ROOT / p for p in ('scripts/run_p10.py', 'scripts/build_p10_report.py', 'scripts/verify_p10.py',
                                     'src/ferc_tinyml/p10_routing.py', 'tests/test_p10_routing.py', 'configs/p10_routing.json',
                                     'docs/superpowers/plans/2026-11-17-p10-risk-cost-routing.md')]
        code_revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
        commands = [
            dict(command='python -m pytest tests/test_p10_routing.py -q (initial RED)', exit_code=1, log='reports/p10_tests_red.log'),
            dict(command='python -m pytest tests/test_p10_routing.py -q (initial GREEN)', exit_code=0, log='reports/p10_tests_green.log'),
            *[dict(command=f'python scripts/run_p10.py --stage {s}', exit_code=0, log=f'reports/p10_{s}_execution.log') for s in 'abc'],
            dict(command='python scripts/build_p10_report.py --qa-scripts <installed audit scripts> (release)', exit_code=0, log='reports/p10_report_release.log'),
            dict(command='python -m pytest -q', exit_code=0, log='reports/p10_full_tests_final.log'),
            dict(command='python -m ferc_tinyml.cli smoke --prepared data/prepared/uci_har', exit_code=0, log='reports/p10_smoke.log'),
            dict(command='python -m pip check', exit_code=0, log='reports/p10_pip_check.log'),
            dict(command='python scripts/verify_p10.py', exit_code=0, log='reports/p10_verify.log'),
            dict(command='python scripts/run_p8.py --check (known preexisting issue)', exit_code=1, log='reports/p10_p8_readonly.log')]
        write_json(target, dict(status=result['status'], analysis_source_revision=code_revision,
                                source_snapshots='reports/p10/source_snapshots.json', commands=commands,
                                failures_preserved='Initial report encoding/geometry failures and RED regression logs retained; see QA notes',
                                artifacts={str(p.relative_to(ROOT)).replace('\\', '/'): sha256(p) for p in sorted(set(files))},
                                raw_artifacts=result['raw_artifacts']))
    print(json.dumps({k: v for k, v in result.items() if k != 'raw_artifacts'}, ensure_ascii=False))


if __name__ == '__main__':
    main()
