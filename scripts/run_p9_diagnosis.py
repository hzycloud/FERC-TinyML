"""Replay frozen experiments for P9. Never trains or edits a source policy."""
import argparse
import csv
from datetime import datetime, timezone
from functools import lru_cache
import json
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np
import pandas as pd
import torch

from ferc_tinyml.data import sha256, verify_file
from ferc_tinyml.eefp_cp import CorrectedScoreModel, apply_corrected_scores, build_online_features, simulate_route, cost_adjusted_gain_targets
from ferc_tinyml.experiment import predictions
from ferc_tinyml.models import load_int8, evidence_stats
from ferc_tinyml.p9_diagnosis import (binary_diagnostics, budget_oracle, exit_diagnostics,
                                    freeze_operating_points, operating_point, pareto_mask)
from ferc_tinyml.risk_score import TerminalRiskModel, terminal_risk_scores
from ferc_tinyml.routing import stopping_score
from ferc_tinyml.router_experiment import load_router

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results' / 'p9-eefp-diagnosis'
TABLES = ROOT / 'reports' / 'p9'
GROUPS = {
    'motionsense': ('m5-motionsense-five-seed', 'motionsense'),
    'uci_har': ('m4c-uci-learned-risk-replay', 'uci_har'),
    'pamap2': ('m6-pamap2-five-seed', 'pamap2'),
    'mhealth': ('m6-mhealth-five-seed', 'mhealth'),
    'kuhar': ('expansion-kuhar-five-seed-clean', 'kuhar'),
    'wisdm2019': ('expansion-wisdm2019-five-seed-clean', 'wisdm2019'),
    'harth': ('expansion-harth-five-seed-clean', 'harth'),
    'har70plus': ('expansion-har70plus-five-seed-clean', 'har70plus'),
    **{f'hhar_f{f}': (f'expansion-hhar-f{f}-five-seed-clean', f'hhar_f{f}') for f in range(3)},
    'wisdm_legacy': ('p6-study/wisdm', 'wisdm'),
}


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8', newline='\n')


def csv_rows(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader()
        writer.writerows(rows)


def verify_manifest(directory):
    manifest = read_json(directory / 'manifest.json')
    if manifest['status'] != 'COMPLETED':
        raise ValueError(f'Incomplete source: {directory}')
    for name, digest in manifest['artifacts'].items():
        verify_file(directory / name, digest)
    return manifest


@lru_cache(maxsize=1)
def prepared_arrays(name):
    directory = ROOT / 'data' / 'prepared' / name
    manifest = read_json(directory / 'manifest.json')
    verify_file(directory / 'windows.npz', manifest['artifact_sha256'])
    with np.load(directory / 'windows.npz', allow_pickle=False) as source:
        arrays = {key: source[key] for key in ('x', 'y', 'ids', 'subject', 'role', 'mean', 'scale')}
    return arrays, manifest


def infer_role(model, arrays, cohort, qhats, costs, budget, batch_size):
    mask = np.isin(arrays['subject'], cohort)
    x = ((arrays['x'][mask] - arrays['mean']) / arrays['scale']).astype(np.float32)
    with torch.inference_mode():
        outputs = predictions(model, torch.from_numpy(x), batch_size)
    record = build_online_features([v.numpy() for v in outputs], qhats, costs, budget)
    record.update(labels=arrays['y'][mask].astype(np.int64), ids=arrays['ids'][mask].astype(str),
                  subject=arrays['subject'][mask].astype(np.int64), evidence=np.stack([v.numpy() for v in outputs]))
    return record


def modern_context(directory, manifest, costs):
    frozen = read_json(directory / 'frozen_policy.json')
    thresholds = read_json(directory / 'thresholds.json')
    checkpoint = torch.load(directory / 'corrector.pt', weights_only=True, map_location='cpu')
    corrector = CorrectedScoreModel(**checkpoint['spec'])
    corrector.load_state_dict(checkpoint['state_dict'])
    corrector.eval()
    risk_model = None
    if frozen['terminal_score'] == 'learned_error_risk':
        checkpoint = torch.load(directory / 'risk_score.pt', weights_only=True, map_location='cpu')
        risk_model = TerminalRiskModel(checkpoint['feature_count'], checkpoint['exit_count'])
        risk_model.load_state_dict(checkpoint['state_dict'])
        risk_model.eval()

    def route(record):
        correction = apply_corrected_scores(corrector, record['features'], record['base_scores'])
        raw_score = correction['corrected_score'].numpy()
        base = simulate_route(record['base_scores'], record['predictions'], costs,
                              thresholds['budget']['per_sample_macs'], frozen['base_route_threshold'])
        p = simulate_route(raw_score, record['predictions'], costs, thresholds['budget']['per_sample_macs'],
                           frozen['corrected_route_threshold'], gate_macs_per_call=9) if frozen['eefp_active'] else base
        for r in (base, p):
            r['risk_scores'] = terminal_risk_scores(risk_model, record['features'], r['exits']) if risk_model else r['terminal_scores']
        return {'B2': base, 'P': p}, raw_score if frozen['eefp_active'] else record['base_scores'], correction['gain_probability'].numpy()

    candidates = {variant: thresholds['cic_candidate_thresholds_from_pilot'][key] + [1.0]
                  for variant, key in [('B2', 'base'), ('P', 'corrected')]}
    native = {'B2': frozen['base_cic_threshold'], 'P': frozen['corrected_cic_threshold']}
    route_thresholds = {'B2': frozen['base_route_threshold'], 'P': frozen['corrected_route_threshold']}
    for variant in candidates:
        if native[variant] is not None:
            candidates[variant].append(native[variant])
    return frozen, thresholds, route, candidates, native, route_thresholds


def legacy_context(directory, manifest, costs):
    metrics = read_json(directory / 'evaluation' / 'metrics.json')
    router, _ = load_router(directory / 'p3')
    route_thresholds = {'B2': metrics['route_thresholds']['evidential_mass'], 'P': metrics['route_thresholds']['eefp']}

    def route(record):
        outputs = [torch.from_numpy(v) for v in record['evidence']]
        history = [evidence_stats(v)['probabilities'] for v in outputs]
        mass = np.stack([evidence_stats(v)['mass'].numpy() for v in outputs])
        raw = {}
        results = {}
        with torch.inference_mode():
            for variant, method in [('B2', 'evidential_mass'), ('P', 'eefp')]:
                stop = np.stack([stopping_score(outputs[k], history[:k + 1], method, router).numpy() for k in range(2)] + [np.ones(len(record['labels']))])
                exits = np.full(len(record['labels']), 2, dtype=int)
                active = np.ones(len(exits), dtype=bool)
                for k in range(2):
                    stopping = active & ((stop[k] > route_thresholds[variant]) | (costs[k + 1] > metrics['per_sample_backbone_macs_budget']))
                    exits[stopping] = k
                    active[stopping] = False
                rows = np.arange(len(exits))
                gates = (router.gate_macs(0) + (exits >= 1) * router.gate_macs(1)) if variant == 'P' else np.zeros(len(exits), dtype=int)
                results[variant] = {'exits': exits, 'route_predictions': record['predictions'][exits, rows],
                                    'risk_scores': mass[exits, rows], 'total_macs': costs[exits] + gates,
                                    'backbone_macs': costs[exits], 'gate_macs': gates}
                raw[variant] = 1.0 - stop
        record['base_scores'] = raw['B2']
        return results, raw['P'], raw['P']

    native = {variant: metrics['calibration_results']['0.1'][key]['threshold'] for variant, key in [('B2', 'evidential_mass'), ('P', 'eefp')]}
    candidates = {variant: manifest['config']['thresholds'] for variant in native}
    return metrics, route, candidates, native, {key: 1.0 - value for key, value in route_thresholds.items()}


def diagnose_run(group, seed):
    prefix, prepared = GROUPS[group]
    legacy = group == 'wisdm_legacy'
    directory = ROOT / 'results' / prefix / f'seed-{seed}' if legacy else ROOT / 'results' / f'{prefix}-m2-s{seed}'
    source_dir = directory / 'evaluation' if legacy else directory
    manifest = verify_manifest(source_dir)
    p2 = directory / 'p2' if legacy else Path(manifest['parent_p2'])
    verify_file(p2 / 'manifest.json', manifest['p2_manifest_sha256'] if legacy else manifest['parent_manifest_sha256'])
    p2_manifest = verify_manifest(p2)
    arrays, data_manifest = prepared_arrays(prepared)
    verify_file(ROOT / 'data' / 'prepared' / prepared / 'windows.npz', p2_manifest['source_manifest']['artifact_sha256'])
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    model = load_int8(p2 / 'export').eval()
    costs = np.asarray(model.cost_profile())
    if legacy:
        context, route, candidates, native, thresholds = legacy_context(directory, manifest, costs)
        roles = data_manifest['subject_split']
        budget = context['per_sample_backbone_macs_budget']
        qhats = [.5, .5, .5]  # unused by this legacy route; no CP fitting
    else:
        frozen, context, route, candidates, native, thresholds = modern_context(directory, manifest, costs)
        roles = frozen['roles']
        budget = context['budget']['per_sample_macs']
        qhats = frozen['qhats']
        assert manifest['config']['risk'] == .1 and manifest['config']['delta'] == .05
    cohorts = [set(v) for v in roles.values()]
    assert all(not a & b for i, a in enumerate(cohorts) for b in cohorts[i + 1:])
    destination = OUT / f'{group}-s{seed}'
    destination.mkdir(parents=True, exist_ok=True)
    development = infer_role(model, arrays, roles['model_select'], qhats, costs, budget, 128)
    dev_routes, _, _ = route(development)
    operating = {}
    for variant, r in dev_routes.items():
        operating[variant] = freeze_operating_points(r['risk_scores'], r['route_predictions'], development['labels'], candidates[variant], 'model_select')
    freeze = {'status': 'DIAGNOSTIC_FROZEN_BEFORE_TEST_REPLAY', 'group': group, 'seed': seed,
              'selection_role': 'model_select', 'subjects': roles['model_select'], 'test_subjects': roles['test'],
              'candidates': candidates, 'native_cic_thresholds': native, 'points': operating,
              'common_per_input_backbone_budget': float(budget),
              'mean_mac_reference_budget': min(float(r['total_macs'].mean()) for r in dev_routes.values()),
              'source_manifest_sha256': sha256(source_dir / 'manifest.json'),
              'not_a_new_cic_certificate': True, 'not_confirmatory_new_cohort': True}
    write_json(destination / 'development_freeze.json', freeze)
    freeze_hash = sha256(destination / 'development_freeze.json')
    test = infer_role(model, arrays, roles['test'], qhats, costs, budget, 128)
    routes, corrected_scores, gain_scores = route(test)
    parity = {}
    if legacy:
        archived = pd.read_parquet(source_dir / 'predictions.parquet')
        for variant, r in routes.items():
            rows = archived[(archived['condition'] == 'reference') & (archived['risk_level'] == .1) & (archived['variant'] == variant)]
            assert np.array_equal(rows['sample_id'].to_numpy(), test['ids'])
            assert np.array_equal(rows['prediction'].to_numpy(), r['route_predictions'])
            assert np.array_equal(rows['exit'].to_numpy(), r['exits'])
            np.testing.assert_allclose(rows['uncertainty'], r['risk_scores'], rtol=0, atol=1e-6)
            parity[variant] = 'PASS'
    else:
        with np.load(directory / 'test_routes.npz', allow_pickle=False) as archived:
            assert np.array_equal(test['ids'], archived['ids'])
            assert np.array_equal(test['labels'], archived['labels'])
            for variant, key in [('B2', 'base'), ('P', 'corrected')]:
                r = routes[variant]
                for field, original in [('route_predictions', 'predictions'), ('exits', 'exits'), ('total_macs', 'macs')]:
                    assert np.array_equal(r[field], archived[f'{key}_{original}']), (group, seed, variant, field)
                np.testing.assert_allclose(r['risk_scores'], archived[f'{key}_scores'], rtol=0, atol=1e-6)
                accepted = np.zeros(len(test['labels']), dtype=bool) if native[variant] is None else r['risk_scores'] <= native[variant]
                assert np.array_equal(accepted, archived[f'{variant}_accepted'])
                parity[variant] = 'PASS'
    assert sha256(destination / 'development_freeze.json') == freeze_hash
    exits = exit_diagnostics(test['predictions'], test['labels'], costs, budget)
    correct = test['predictions'] == test['labels'][None, :]
    route_rows, ranking_rows, candidate_rows, matched_rows = [], [], [], []
    terminal = {}
    for variant, r in routes.items():
        own = operating_point(r['risk_scores'], r['route_predictions'], test['labels'], native[variant])
        accuracy = float((r['route_predictions'] == test['labels']).mean())
        counts = np.bincount(r['exits'], minlength=3)
        row = {'group': group, 'seed': seed, 'variant': variant, 'n': len(test['labels']),
               'accuracy': accuracy, **own, 'cic_null': native[variant] is None,
               'mean_macs': float(r['total_macs'].mean()), 'mean_gate_macs': float(r['gate_macs'].mean()),
               'mean_exit_depth': float(r['exits'].mean() + 1), 'oracle_gap': exits['oracle']['accuracy'] - accuracy,
               'exit1_fraction': counts[0] / len(test['labels']), 'exit2_fraction': counts[1] / len(test['labels']),
               'exit3_fraction': counts[2] / len(test['labels']), 'mcu_cycles': 'NOT_MEASURED'}
        row['correct_accepts_per_million_macs'] = own['correct_acceptance'] / row['mean_macs'] * 1e6
        row['mean_budget_oracle'] = budget_oracle(test['predictions'][costs <= budget], test['labels'], costs[costs <= budget], row['mean_macs'])
        route_rows.append(row)
        scores = test['base_scores'] if variant == 'B2' else corrected_scores
        for k in range(2):
            reached = r['exits'] >= k
            continued = r['exits'] > k
            future_correct = correct[k + 1:][costs[k + 1:] <= budget].any(axis=0)
            gain = ~correct[k] & future_correct
            for population, mask in [('all', np.ones(len(reached), dtype=bool)), ('reached', reached)]:
                error_metrics = binary_diagnostics(~correct[k, mask], scores[k, mask], thresholds[variant], inclusive=legacy)
                gain_metrics = binary_diagnostics(gain[mask], scores[k, mask], thresholds[variant], inclusive=legacy)
                # Stop-positive is the complement of recoverability; negate the continue score.
                official_stop = correct[k] | ~correct[k + 1:].any(axis=0)
                stop_metrics = binary_diagnostics(official_stop[mask], -scores[k, mask], -thresholds[variant], inclusive=not legacy)
                error_only = mask & ~correct[k]
                recover_metrics = binary_diagnostics(gain[error_only], scores[k, error_only], thresholds[variant], inclusive=legacy)
                raw_gain = binary_diagnostics(gain[mask], gain_scores[k, mask], .5) if variant == 'P' else None
                adjusted_metrics = None
                if variant == 'P' and not legacy:
                    adjusted = cost_adjusted_gain_targets(test['predictions'], test['labels'], costs, frozen['cost_weight'])
                    adjusted_metrics = binary_diagnostics(adjusted[k, mask], gain_scores[k, mask], .5)
                ranking_rows.append({'group': group, 'seed': seed, 'variant': variant, 'exit': k + 1,
                                     'population': population, 'failure': error_metrics, 'gain': gain_metrics,
                                     'official_stop_target': stop_metrics, 'recoverable_among_errors': recover_metrics,
                                     'raw_gain_probability': raw_gain, 'trained_cost_adjusted_target': adjusted_metrics})
            row[f'exit{k+1}_continued_count'] = int(continued.sum())
            row[f'exit{k+1}_unnecessary_count'] = int((continued & ~gain).sum())
            row[f'exit{k+1}_unnecessary_fraction_of_continued'] = float((continued & ~gain).sum() / continued.sum()) if continued.any() else None
            row[f'exit{k+1}_missed_gain_count'] = int((reached & ~continued & gain).sum())
            row[f'exit{k+1}_repairable_recall'] = float((continued & gain).sum() / (reached & gain).sum()) if (reached & gain).any() else None
        terminal[variant] = binary_diagnostics(r['route_predictions'] != test['labels'], r['risk_scores'], .5)
        for threshold in [None] + sorted(set(candidates[variant])):
            point = operating_point(r['risk_scores'], r['route_predictions'], test['labels'], threshold)
            candidate_rows.append({'group': group, 'seed': seed, 'variant': variant, 'threshold': threshold,
                                   **point, 'cost': row['mean_macs'], 'cost_unit': 'MACs', 'mcu_cycles': 'NOT_MEASURED'})
        for selection in operating[variant]:
            point = operating_point(r['risk_scores'], r['route_predictions'], test['labels'], selection['threshold'])
            matched_rows.append({'group': group, 'seed': seed, 'variant': variant,
                                 'criterion': selection['criterion'], 'target': selection['target'],
                                 'threshold': selection['threshold'], 'development_acceptance': selection['acceptance'],
                                 'development_risk': selection['risk'], **point, 'mean_macs': row['mean_macs'],
                                 'correct_accepts_per_million_macs': point['correct_acceptance'] / row['mean_macs'] * 1e6,
                                 'common_budget_correct_yield': point['correct_acceptance'] / row['mean_macs'] * freeze['mean_mac_reference_budget'],
                                 'diagnostic_only_not_certified': True})
    for row, pareto in zip(candidate_rows, pareto_mask(candidate_rows)):
        row['pareto'] = pareto
    b, p = routes['B2'], routes['P']
    b_correct, p_correct = b['route_predictions'] == test['labels'], p['route_predictions'] == test['labels']
    p_accepted = np.zeros(len(p_correct), dtype=bool) if native['P'] is None else p['risk_scores'] <= native['P']
    transition = {'changed_predictions': int((b['route_predictions'] != p['route_predictions']).sum()),
                  'repaired': int((~b_correct & p_correct).sum()), 'damaged': int((b_correct & ~p_correct).sum()),
                  'accepted_damaged': int((p_accepted & b_correct & ~p_correct).sum()),
                  'accepted_persistent_errors': int((p_accepted & ~b_correct & ~p_correct).sum())}
    array_file = destination / 'all_exit_predictions.npz'
    np.savez_compressed(array_file, ids=test['ids'], subject=test['subject'], labels=test['labels'],
                        predictions=test['predictions'], evidence=test['evidence'], base_scores=test['base_scores'],
                        corrected_scores=corrected_scores, gain_probability=gain_scores,
                        base_exits=b['exits'], corrected_exits=p['exits'])
    result = {'group': group, 'seed': seed, 'source': str(source_dir.relative_to(ROOT)), 'source_revision': manifest.get('commit'),
              'legacy_router': legacy, 'eefp_active': True if legacy else frozen['eefp_active'],
              'cost_weight': None if legacy else frozen['cost_weight'], 'roles': roles, 'prepared_sha256': data_manifest['artifact_sha256'],
              'original_config': manifest['config'], 'parity': parity, 'native_thresholds': native,
              'route_thresholds': thresholds, 'exit_diagnostics': exits, 'routes': route_rows,
              'ranking': ranking_rows, 'terminal_ranking': terminal, 'route_transition': transition,
              'candidates': candidate_rows, 'matched': matched_rows,
              'source_manifest_sha256': sha256(source_dir / 'manifest.json'),
              'backbone_manifest_sha256': sha256(p2 / 'manifest.json'),
              'development_freeze_sha256': freeze_hash, 'prediction_sha256': sha256(array_file)}
    write_json(destination / 'diagnosis.json', result)
    print(json.dumps({'group': group, 'seed': seed, 'status': 'PARITY_PASS',
                      'exit_accuracy': exits['exit_accuracy'], 'oracle': exits['oracle']['accuracy'],
                      'P_accuracy': route_rows[1]['accuracy']}, allow_nan=False), flush=True)
    return result


def assemble():
    records = []
    for group in GROUPS:
        for seed in (range(5) if group == 'wisdm_legacy' else range(42, 47)):
            path = OUT / f'{group}-s{seed}'
            record = read_json(path / 'diagnosis.json')
            verify_file(path / 'development_freeze.json', record['development_freeze_sha256'])
            verify_file(path / 'all_exit_predictions.npz', record['prediction_sha256'])
            verify_file(ROOT / record['source'] / 'manifest.json', record['source_manifest_sha256'])
            freeze = read_json(path / 'development_freeze.json')
            assert freeze['source_manifest_sha256'] == record['source_manifest_sha256']
            records.append(record)
    TABLES.mkdir(parents=True, exist_ok=True)
    write_json(TABLES / 'diagnosis.json', {'status': 'COMPLETED_SOFTWARE_DIAGNOSIS', 'runs': records})
    csv_rows(TABLES / 'route_metrics.csv', [{k: v for k, v in row.items() if k != 'mean_budget_oracle'} for r in records for row in r['routes']])
    csv_rows(TABLES / 'matched_operating_points.csv', [row for r in records for row in r['matched']])
    csv_rows(TABLES / 'pareto_candidates.csv', [row for r in records for row in r['candidates']])
    csv_rows(TABLES / 'exit_transitions.csv', [{'group': r['group'], 'seed': r['seed'],
              'from_exit': t['from_exit'], 'to_exit': t['to_exit'], 'n': t['n'], **t['counts']} for r in records for t in r['exit_diagnostics']['transitions']])
    ranking = []
    for r in records:
        for row in r['ranking']:
            for target in ('failure', 'gain', 'official_stop_target', 'recoverable_among_errors', 'raw_gain_probability', 'trained_cost_adjusted_target'):
                if row[target] is not None:
                    ranking.append({k: row[k] for k in ('group', 'seed', 'variant', 'exit', 'population')} | {'target': target} | row[target])
    csv_rows(TABLES / 'ranking_metrics.csv', ranking)
    device = pd.read_csv(ROOT / 'results' / 'selected-replay' / 'device-selected-responses.csv')
    device_rows = []
    for mode, frame in device.groupby('mode', sort=False):
        error = frame['prediction'] != frame['label']
        accepted = frame['accepted'].astype(bool)
        device_rows.append({'mode': mode, 'n': len(frame), 'accuracy': float((~error).mean()),
                            'acceptance': float(accepted.mean()), 'risk': float(error[accepted].mean()) if accepted.any() else None,
                            'mean_cycles': float(frame['cycles'].mean()), 'p95_cycles': float(frame['cycles'].quantile(.95)),
                            'mean_depth': float(frame['exit_index'].mean() + 1)})
    for row, pareto in zip(device_rows, pareto_mask([{'risk': r['risk'], 'acceptance': r['acceptance'], 'cost': r['mean_cycles']} for r in device_rows])):
        row['native_cycle_pareto'] = pareto
    csv_rows(TABLES / 'device_runtime.csv', device_rows)
    cycle_strata = []
    for (mode, exit_index), frame in device.groupby(['mode', 'exit_index']):
        cycle_strata.append({'mode': mode, 'terminal_exit': int(exit_index + 1), 'n': len(frame),
                            'mean_cycles': float(frame['cycles'].mean()), 'p95_cycles': float(frame['cycles'].quantile(.95)),
                            'scope': 'MEASURED complete-policy cycles conditional on terminal exit; not stage-only'})
    csv_rows(TABLES / 'device_cycles_by_exit.csv', cycle_strata)
    paired = device.pivot(index='row', columns='mode', values='cycles')
    paired_exits = device.pivot(index='row', columns='mode', values='exit_index')
    device_difference = []
    for k in range(3):
        same = (paired_exits['B2'] == k) & (paired_exits['P'] == k)
        delta = paired.loc[same, 'P'] - paired.loc[same, 'B2']
        device_difference.append({'exit': k + 1, 'matched_rows': len(delta), 'mean_policy_cycle_difference': float(delta.mean()) if len(delta) else None,
                                  'scope': 'paired same exit, complete-policy difference; NOT pure EEFP timing'})
    write_json(TABLES / 'device_diagnosis.json', {'source_sha256': sha256(ROOT / 'results/selected-replay/device-selected-responses.csv'),
               'representative_Q15_policy_seed': 42, 'modes': device_rows, 'paired_same_exit': device_difference,
               'per_exit_component_cycles': 'NOT_MEASURED', 'eefp_only_cycles': 'NOT_MEASURED',
               'new_device_execution': 'NOT_RUN_NO_DEVICE', 'energy': 'NOT_MEASURED'})
    manifest = {'created_utc': datetime.now(timezone.utc).isoformat(), 'status': 'SOFTWARE_COMPLETE_HARDWARE_COMPONENTS_NOT_MEASURED',
                'command': sys.argv, 'source_revision': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                'python': platform.python_version(), 'torch': torch.__version__, 'numpy': np.__version__,
                'run_count': len(records), 'groups': list(GROUPS), 'har_iid_guarantee': False,
                'training_or_policy_mutation': False, 'final_test_threshold_selection': False,
                'code_sha256': {str(p.relative_to(ROOT)): sha256(p) for p in [Path(__file__), ROOT/'src/ferc_tinyml/p9_diagnosis.py']},
                'artifacts': {p.name: sha256(p) for p in TABLES.iterdir() if p.is_file() and p.name != 'manifest.json'}}
    write_json(TABLES / 'manifest.json', manifest)
    print(json.dumps({'status': manifest['status'], 'runs': len(records)}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--group', choices=['all', *GROUPS], default='all')
    parser.add_argument('--seed', type=int)
    parser.add_argument('--assemble-only', action='store_true')
    args = parser.parse_args()
    if args.assemble_only:
        assemble()
        return
    for group in GROUPS if args.group == 'all' else [args.group]:
        for seed in [args.seed] if args.seed is not None else (range(5) if group == 'wisdm_legacy' else range(42, 47)):
            diagnose_run(group, seed)
    if args.group == 'all' and args.seed is None:
        assemble()


if __name__ == '__main__':
    main()
