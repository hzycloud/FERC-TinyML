"""Archive completed P15 evidence; never train, select or access a device."""
import argparse
from collections import Counter
import json
import platform
import subprocess
import sys

from p15_hardware import ROOT, OUT, sha, write, verify_protocol

METHODS = ('B0', 'B1', 'B2', 'P-old', 'Full', 'P15-Control',
           'P15-A', 'P15-B', 'P15-C', 'P15-Final')


def verify_digests(bindings):
    for path, digest in bindings:
        if sha(path) != digest:
            raise ValueError('Frozen artifact binding changed: ' + str(path))


def validate_completion(development, evaluation, device, replay, audit):
    """Unfavorable results may close; missing execution or integrity may not."""
    checks = [
        development['policy_candidates'] == 120,
        development['fitted_weight_sets'] == 20,
        evaluation['status'] == 'COMPLETED_EXPLORATORY_SOFTWARE',
        Counter((r['seed'], r['method']) for r in evaluation['rows']) ==
        Counter((s, m) for s in range(42, 47) for m in METHODS),
        device['status'] == 'PASS_REAL_MCU_REPLAY_ANALYZED',
        device['test_count'] == 4698 and len(device['methods']) == 10,
        Counter(r['method'] for r in device['methods']) == Counter(METHODS),
        device['parity']['status'] == 'PASS',
        replay['status'] == 'PASS_REAL_MCU_REPLAY',
        replay['flash_restored_byte_exact'] is True,
        len(replay['captures']) == 588 and sum(c['count'] for c in replay['captures']) == 4698,
        audit['status'] == 'PASS_INDEPENDENT_PYTHON_Q15_AND_HISTORY',
        audit['history_files'] == 1804 and not audit['history_changed'],
    ]
    if not all(checks):
        raise ValueError('Incomplete/expanded P15 execution or failed integrity; cannot freeze')
    return 'FINITE_P15_EXECUTION_COMPLETE'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    verify_protocol()  # includes refusal to overwrite an existing final seal
    names = ['development_freeze.json', 'evaluation.json', 'replay_metrics.json',
             'replay/latest.json', 'audit-v2/verification.json']
    records = [json.loads((OUT / name).read_text(encoding='utf-8')) for name in names]
    status = validate_completion(*records)
    development, evaluation, device, replay, audit = records
    deployment = json.loads((OUT / 'deployment/freeze.json').read_text())
    deployment_seal = json.loads((OUT / 'deployment/seal.json').read_text())
    profile = json.loads((OUT / 'component_profile.json').read_text())
    bindings = [
        (OUT / 'development_freeze.json', evaluation['development_freeze_sha256']),
        (OUT / 'development_freeze.json', deployment['development_freeze_sha256']),
        (OUT / 'deployment/freeze.json', deployment_seal['freeze_sha256']),
        (OUT / 'deployment/freeze.json', audit['deployment_freeze_sha256']),
        (OUT / 'build.json', deployment['build_report_sha256']),
        (OUT / 'build.json', replay['build_report_sha256']),
        (OUT / 'component_profile.json', deployment['profile_sha256']),
        (ROOT / 'configs/p15_final.json', deployment['config_sha256']),
        (OUT / 'seed-42/selection.json', deployment['selection_sha256']),
        (OUT / 'deployment/test-final-results.bin', deployment['commands']['test_final']['output_sha256']),
        (profile['report'], profile['report_sha256']),
    ]
    for seed, digest in development['selected_sha256'].items():
        directory = OUT / f'seed-{seed}'
        cic = json.loads((directory / 'cic_freeze.json').read_text())
        result = json.loads((directory / 'evaluation.json').read_text())
        bindings.extend([(directory / 'selection.json', digest),
                         (directory / 'selection.json', cic['selection_sha256']),
                         (directory / 'selection.json', result['selection_sha256']),
                         (directory / 'cic_freeze.json', result['cic_sha256'])])
    for mapping in [deployment['artifacts'], audit['original_artifact_sha256']]:
        bindings.extend((OUT / 'deployment' / name, digest) for name, digest in mapping.items())
    verify_digests(bindings)
    if records[2]['capture_hashes'] != [c['capture_sha256'] for c in records[3]['captures']]:
        raise ValueError('Analyzed/captured queue hashes differ')
    for capture in records[3]['captures']:
        if sha(capture['capture']) != capture['capture_sha256']:
            raise ValueError('Captured bytes changed before final sealing')
    history = json.loads((OUT / 'history_before.json').read_text())
    changed = [name for name, digest in history['sha256'].items() if sha(ROOT / name) != digest]
    if changed:
        raise ValueError('Protected history changed: ' + repr(changed))
    required = [ROOT / 'reports' / f'P15_{name}.md' for name in
                ['Final_Report', 'Component_Cost', 'Matched_Ablation', 'STM32_Validation',
                 'Final_Recommendation', 'Project_Closure']]
    required += [ROOT / 'papers' / name for name in
                 ['manuscript_zh_v1.md', 'manuscript_en_v1.md', 'contributions_final.md',
                  'experimental_evidence_index.md', 'figures_and_tables_plan.md']]
    for path in required:
        text = path.read_text(encoding='utf-8')
        if not text.strip() or 'PENDING_FULL_REPLAY' in text:
            raise ValueError('Incomplete required deliverable: ' + str(path))
    if args.check_only:
        print(json.dumps(dict(status=status, history_files=len(history['sha256']), write=False)))
        return
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    reports = sorted(set((ROOT / 'reports').glob('P[89]*.md')) |
                     set((ROOT / 'reports').glob('P1[0-5]*.md')) |
                     {ROOT / 'reports/p8_results.md', ROOT / 'reports/five-dataset-expansion/five_dataset_expansion.md'})
    inventory = []
    for path in reports:
        text = path.read_text(encoding='utf-8')
        inventory.append(dict(path=path.relative_to(ROOT).as_posix(), sha256=sha(path),
                              bytes=path.stat().st_size,
                              headings=[line for line in text.splitlines() if line.startswith('#')]))
    write(ROOT / 'reports/p15/final_report_inventory.json', dict(status='FINAL_FORMAL_REPORT_INVENTORY', reports=inventory))
    write(ROOT / 'reports/p15/environment.json', dict(
        python=sys.version, platform=platform.platform(), source_commit=commit,
        pip_freeze=subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'], text=True).splitlines()))
    paths = set(OUT.rglob('*')) | set((ROOT / 'reports/p15').rglob('*')) | set(required)
    for pattern in ['reports/P15_*.md', 'figures/P15_*', 'scripts/*p15*.py', 'tests/test_p15*.py',
                    'src/ferc_tinyml/p15*.py', 'firmware/stm32f103/p15/*', 'papers/*.md']:
        paths.update(ROOT.glob(pattern))
    paths.update(ROOT / name for name in ['AGENTS.md', 'reports/progress.md',
                 'docs/P15_PreRegistered_Protocol.md', 'configs/p15_final.json', 'pyproject.toml',
                 'docs/superpowers/plans/2026-11-19-p15-final-optimization.md'])
    excluded = {'delivery_manifest.json', 'final_freeze.json', 'seal.log', 'closure_guard.log'}
    entries = {path.relative_to(ROOT).as_posix(): dict(sha256=sha(path), bytes=path.stat().st_size)
               for path in sorted(paths) if path.is_file() and path.name not in excluded}
    manifest = dict(status='P15_LOCAL_ARCHIVE_SHA256', source_commit=commit, files=entries,
                    exclusions=sorted(excluded), raw_data_committed=False,
                    original_runner_snapshot_gap='Disclosed in Archive_Readme.md; final source is not retroactive provenance')
    for path in [OUT / 'delivery_manifest.json', ROOT / 'reports/p15/delivery_manifest.json']:
        write(path, manifest)
    seal = dict(status='P15_FROZEN_OPTIMIZATION_CLOSED', date='2026-11-19', source_commit=commit,
                protocol_sha256=sha(ROOT / 'docs/P15_PreRegistered_Protocol.md'),
                config_sha256=sha(ROOT / 'configs/p15_final.json'),
                delivery_manifest_sha256=sha(OUT / 'delivery_manifest.json'),
                core_sha256={name: sha(OUT / name) for name in names +
                             ['component_profile.json', 'deployment/freeze.json', 'deployment/seal.json',
                              'deployment/parameters.bin', 'deployment/q15-cic.json']},
                new_optimization_allowed=False, independent_final_data='BLOCKED',
                p15_energy='NOT_MEASURED', absolute_energy='NOT_ESTABLISHED',
                history_files_verified=len(history['sha256']), artifact_count=len(entries))
    for path in [OUT / 'final_freeze.json', ROOT / 'reports/p15/final_freeze.json']:
        write(path, seal)
    print(json.dumps(dict(status=seal['status'], files=len(entries), source_commit=commit,
                          manifest_sha256=seal['delivery_manifest_sha256'])))


if __name__ == '__main__':
    main()
