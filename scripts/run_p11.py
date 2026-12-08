"""P11 audit → development freeze → independent CIC → exposed replay.

Historical E1/E2 and E3/E4 are intentionally identical score-module pairs.
F1–F4 are the separately named, nondegenerate P11 experiment.
"""
import argparse
from datetime import datetime, timezone
import itertools
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np
import pandas as pd
import torch

import run_p10 as p10
from run_p9_diagnosis import ROOT, read_json, write_json, csv_rows, verify_manifest
from ferc_tinyml.data import sha256, verify_file
from ferc_tinyml.final_roles import pilot_candidate_thresholds
from ferc_tinyml.p10_routing import require_absent, hash_mixture, match_gates, mixture_point
from ferc_tinyml.p11_scoring import fit_score, terminal_scores, total_cost_metrics, factorial_contrasts, cic_audit, select_family, budget_feasibility

OUT = ROOT / 'results' / 'p11-module-decoupling'
TABLES = ROOT / 'reports' / 'p11'
CONFIG = ROOT / 'configs' / 'p11_decoupling.json'
BASE = '16a8731a253bad9fcae6576c82142521bde4efd1'
FAMILIES = ['F1', 'F2', 'F3', 'F4']


def meta():
    files = ['scripts/run_p11.py', 'src/ferc_tinyml/p11_scoring.py', 'configs/p11_decoupling.json',
             'scripts/run_p10.py', 'scripts/run_p9_diagnosis.py', 'src/ferc_tinyml/cic.py', 'src/ferc_tinyml/risk_score.py']
    return dict(revision=p10.revision(), source_sha256={p: sha256(ROOT / p) for p in files},
                time_utc=datetime.now(timezone.utc).isoformat(), python=platform.python_version(), numpy=np.__version__, torch=torch.__version__)


def history_hashes():
    files = subprocess.check_output(['git', '-c', 'core.quotepath=false', 'ls-tree', '-r', '--name-only', BASE], cwd=ROOT, text=True, encoding='utf-8').splitlines()
    return {name: sha256(ROOT / name) for name in files if name != 'reports/progress.md'}


def artifact_entry(manifest, relative_path):
    normalized = {key.replace('\\', '/'): value for key, value in manifest['raw_artifacts'].items()}
    return normalized[str(relative_path).replace('\\', '/')]


def context(group, seed):
    directory = p10.OUT / f'{group}-s{seed}'
    manifest = artifact_entry(read_json(ROOT / 'reports/p10/delivery_manifest.json'), directory.relative_to(ROOT))
    verify_file(directory / 'stage_a.json', manifest['stage_a.json'])
    verify_file(directory / 'routing_freeze.json', manifest['routing_freeze.json'])
    a = read_json(directory / 'stage_a.json'); f = read_json(directory / 'routing_freeze.json')
    source = Path(a['provenance']['source_directory'])
    verify_file(source / 'manifest.json', a['provenance']['source_manifest_sha256'])
    verify_manifest(source)
    return dict(directory=directory, p10_hashes=manifest, a=a, frozen=f, source=source,
                costs=np.asarray(a['provenance']['costs']), budget=a['provenance']['budget'], mean_limit=a['provenance']['mean_limit'])


def development_records(ctx):
    records = {}
    for role, digest in ctx['a']['provenance']['caches'].items():
        path = ctx['directory'] / f'{role}.npz'; verify_file(path, digest)
        records[role] = p10.load_record(path)
    return records


def base_route(ctx, record, router):
    old_name = 'P-old' if router == 'old' else 'P'
    specs = ctx['frozen']['policies']
    return p10.policy_route(specs[old_name], record, specs, ctx['source'], ctx['costs'], ctx['budget'], ctx['a']['provenance']['seed'])


def run_policy(ctx, record, spec, scorer):
    route = base_route(ctx, record, spec['router'])
    exits = route['exits'].copy(); gate = route['gate_macs'].copy()
    if 'probability' in spec:
        keep = hash_mixture(record['ids'], spec['probability'], ctx['a']['provenance']['seed'])
        exits[~keep] = 0; gate[~keep] = 0
    rows = np.arange(len(exits))
    score = record['all_risk'][exits, rows] if spec['score'] == 'old' else terminal_scores(scorer['weights'], record['features'], exits)
    return dict(exits=exits, route_predictions=record['predictions'][exits, rows], risk_scores=score,
                backbone_macs=ctx['costs'][exits], gate_macs=gate, total_macs=ctx['costs'][exits] + gate,
                terminal_macs=12 if spec['score'] == 'old' else 9)


def policy_metrics(record, route, threshold):
    m = p10.metrics(record, route, threshold)
    accepted = np.zeros(len(record['labels']), bool) if threshold is None else route['risk_scores'] <= threshold
    correct = route['route_predictions'] == record['labels']
    m.update(total_cost_metrics(route['backbone_macs'], route['gate_macs'], route['terminal_macs'], accepted, correct))
    m['efficiency_million'] = m['correct_acceptance_efficiency'] * 1e6
    m['terminal_macs'] = route['terminal_macs']
    m['brier'] = float(np.mean((route['risk_scores'] - ~correct) ** 2))
    return m


def gates(route, config):
    return pilot_candidate_thresholds(route['risk_scores'], config['gate_quantiles']).tolist()


def require_frozen_config(config, expected_hash):
    if config.get('risk') != .1 or config.get('delta') != .05 or config != read_json(CONFIG) or sha256(CONFIG) != expected_hash:
        raise ValueError('Frozen configuration/risk/delta mismatch; refusing calibration or replay')


def stage_preflight(directory, stage):
    outputs = dict(develop=['development_freeze.json', 'cic_cal.npz', 'cic_freeze.json', 'routes.npz', 'evaluation.json'],
                   calibrate=['cic_cal.npz', 'cic_freeze.json', 'routes.npz', 'evaluation.json'],
                   evaluate=['routes.npz', 'evaluation.json'])
    require_absent([directory / name for name in outputs[stage]])


def audit_run(group, seed, config):
    ctx = context(group, seed); dest = OUT / f'{group}-s{seed}'
    if dest.exists(): raise FileExistsError('P11 audit directory already exists')
    dest.mkdir(parents=True)
    source_frozen = read_json(ctx['source'] / 'frozen_policy.json')
    roles = source_frozen['roles']
    assert all(not set(a) & set(b) for a, b in itertools.combinations(roles.values(), 2))
    assert source_frozen['terminal_score'] == 'learned_error_risk'
    score_hash = sha256(ctx['source'] / 'risk_score.pt')
    assert score_hash == source_frozen['risk_score_sha256']
    # P10 itself loads this same checkpoint for every route; no new-score state.
    assert 'risk_score' not in ctx['frozen']['policies']['P']
    roles_reused = dict(score_fit=roles['router_fit'], router_fit=roles['router_fit'], independent=False)
    original_quantiles = ctx['a']['provenance']['raw_config']['cic_quantiles']
    np.testing.assert_allclose(original_quantiles, config['gate_quantiles'], rtol=0, atol=1e-12)
    row = dict(group=group, seed=seed, source=str(ctx['source']), roles=roles, training_role_reuse=roles_reused,
               old_score_sha256=score_hash, p10_score_sha256=score_hash, same_score=True,
               source_manifest_sha256=sha256(ctx['source'] / 'manifest.json'), p10_freeze_sha256=sha256(ctx['directory'] / 'routing_freeze.json'),
               expected_historical_equalities=['E1=E2', 'E3=E4'], new_unexposed_final_cohort=False,
               original_quantiles=original_quantiles, config_sha256=sha256(CONFIG))
    write_json(dest / 'audit.json', row)
    return row


def develop_run(group, seed, config):
    ctx = context(group, seed); dest = OUT / f'{group}-s{seed}'
    stage_preflight(dest, 'develop')
    audit = read_json(dest / 'audit.json'); assert audit['config_sha256'] == sha256(CONFIG)
    records = development_records(ctx); fit = records['router_fit']; dev = records['model_select']; pilot = records['pilot']
    target = (fit['predictions'] != fit['labels'][None, :]).astype(float)
    fit_routes = [base_route(ctx, fit, router) for router in ('old', 'p10')]
    weight = np.full(target.shape, config['all_exit_floor'] / len(target))
    for route in fit_routes:
        weight[route['exits'], np.arange(len(fit['labels']))] += (1 - config['all_exit_floor']) / 2
    for subject in np.unique(fit['subject']):
        mask = fit['subject'] == subject; weight[:, mask] /= mask.sum()
    candidates = []
    for l2 in config['score_l2']:
        scorer = fit_score(fit['features'], target, weight, l2, seed, config['score_epochs'], config['score_learning_rate'], role='score_fit')
        values = []
        for router in ('old', 'p10'):
            r = run_policy(ctx, dev, dict(router=router, score='p11'), scorer)
            values.append(policy_metrics(dev, r, None)['aurc'])
        scorer['selection_mean_aurc'] = float(np.mean(values)); candidates.append(scorer)
    selected_index = min(range(len(candidates)), key=lambda i: (candidates[i]['selection_mean_aurc'], i))
    scorer = candidates[selected_index]
    specs = {}
    for name, router, score in [('E1', 'old', 'old'), ('E2', 'old', 'old'), ('E3', 'p10', 'old'), ('E4', 'p10', 'old'),
                                ('F1', 'old', 'old'), ('F2', 'old', 'p11'), ('F3', 'p10', 'old'), ('F4', 'p10', 'p11')]:
        spec = dict(router=router, score=score)
        rp = run_policy(ctx, pilot, spec, scorer); rd = run_policy(ctx, dev, spec, scorer)
        spec['gates'] = ctx['frozen']['policies']['P-old' if router == 'old' else 'P']['gates'] if name.startswith('E') else gates(rp, config)
        spec['development_metrics'] = policy_metrics(dev, rd, None)
        if name.startswith('F'):
            pts = p10.points(dev, rd, spec['gates']); spec['matching'] = []
            for criterion, targets in [('acceptance', config['acceptance_targets']), ('risk', config['risk_targets'])]:
                for target_value in targets:
                    spec['matching'].append(dict(criterion=criterion, target=target_value, **match_gates(pts, criterion, target_value, 'model_select')))
            risk_gate = match_gates(pts, 'risk', config['joint_risk_target'], 'model_select')
            for coverage in config['acceptance_targets']:
                possible = risk_gate['matched'] and risk_gate['development_acceptance'] >= coverage
                spec['matching'].append(dict(criterion='joint_risk_acceptance', target=coverage, risk_target=config['joint_risk_target'],
                                             **risk_gate, feasible_joint=bool(possible), thinning=coverage / risk_gate['development_acceptance'] if possible else 0.))
            screen = cic_audit(rd['risk_scores'], rd['route_predictions'] != dev['labels'], spec['gates'], config['risk'], config['delta'])['certificate']
            screened = policy_metrics(dev, rd, screen['threshold'])
            spec['development_screen'] = dict(certificate=screen, metrics=screened,
                                               feasible=screened['mean_accounted_macs'] <= ctx['mean_limit'] + 12,
                                               not_an_independent_certificate=True)
        specs[name] = spec
    # These equalities include the gate protocol, not only the score function.
    assert specs['E1'] == specs['E2'] and specs['E3'] == specs['E4']
    np.testing.assert_allclose(specs['F1']['gates'], specs['E1']['gates'], atol=1e-7, rtol=0)
    common = min(specs[n]['development_metrics']['mean_accounted_macs'] for n in FAMILIES)
    for name in FAMILIES:
        source = specs[name]; first = float(ctx['costs'][0] + (12 if source['score'] == 'old' else 9))
        mean = source['development_metrics']['mean_accounted_macs']
        probability = float(np.clip((common - first) / max(mean - first, 1e-9), 0, 1)) if mean > common else 1.
        spec = dict(router=source['router'], score=source['score'], probability=probability, expected_development_target=common)
        rp = run_policy(ctx, pilot, spec, scorer); rd = run_policy(ctx, dev, spec, scorer)
        spec['gates'] = gates(rp, config); spec['development_metrics'] = policy_metrics(dev, rd, None)
        specs[f'{name}-budget'] = spec
    result = dict(status='DEVELOPMENT_FROZEN_BEFORE_CIC_AND_TEST', group=group, seed=seed, **meta(),
                  audit_sha256=sha256(dest / 'audit.json'), config_sha256=sha256(CONFIG),
                  source_caches=ctx['a']['provenance']['caches'], scoring_candidates=candidates, selected_index=selected_index,
                  scorer=scorer, policies=specs, mean_limit=ctx['mean_limit'] + 12,
                  fit_subjects=fit['subject'].tolist()[:0] + sorted(np.unique(fit['subject']).astype(int).tolist()),
                  training_role_reuse=True, selection_role='model_select', actual_calibration_or_test_used_for_selection=False)
    write_json(dest / 'development_freeze.json', result)
    return result


def freeze_selection(results):
    rows = []
    for run in results:
        dataset = 'hhar' if run['group'].startswith('hhar') else run['group']
        for name in FAMILIES:
            screen = run['policies'][name]['development_screen']; m = screen['metrics']
            rows.append(dict(group=run['group'], dataset=dataset, seed=run['seed'], variant=name, feasible=float(screen['feasible']),
                             nonnull=float(not screen['certificate']['null']), correct_acceptance=m['correct_acceptance'],
                             efficiency=m['efficiency_million'], p95_macs=m['p95_accounted_macs']))
    frame = pd.DataFrame(rows)
    macro = frame.groupby(['dataset', 'variant'])[['feasible','nonnull','correct_acceptance','efficiency','p95_macs']].mean().groupby('variant').mean().reset_index().to_dict('records')
    selected = select_family(macro, role='model_select')
    payload = dict(status='GLOBAL_FAMILY_FROZEN_BEFORE_CIC_AND_TEST', **meta(), selection_role='model_select',
                   selected_family=selected, development_macro=macro, development_rows=rows,
                   macro_unit='9datasets; 3HHAR rotations share one dataset weight',
                   failure_rule='No family reselection using actual CIC-cal or exposed test; NULL of selected policy means abstain',
                   freezes={f"{r['group']}-s{r['seed']}": sha256(OUT / f"{r['group']}-s{r['seed']}" / 'development_freeze.json') for r in results})
    write_json(TABLES / 'selection_freeze.json', payload)
    return payload


def calibrate_run(group, seed, config):
    ctx = context(group, seed); dest = OUT / f'{group}-s{seed}'
    stage_preflight(dest, 'calibrate')
    frozen = read_json(dest / 'development_freeze.json'); selection = read_json(TABLES / 'selection_freeze.json')
    require_frozen_config(config, frozen['config_sha256'])
    require_frozen_config(config, selection['source_sha256']['configs/p11_decoupling.json'])
    verify_file(dest / 'development_freeze.json', selection['freezes'][f'{group}-s{seed}'])
    directory, manifest, arrays, model, costs, old, thresholds, _, _, _, risk_model = p10.source_context(group, seed)
    record = p10.score_record(p10.infer_role(model, arrays, old['roles']['cic_cal'], old['qhats'], costs, ctx['budget'], 128), risk_model)
    p10.cache_record(dest / 'cic_cal.npz', record)
    certificates = {}; diagnostics = []; budget_matching = {}
    for name, spec in frozen['policies'].items():
        if name.endswith('-budget'):
            minimum = float(ctx['costs'][0] + (12 if spec['score'] == 'old' else 9))
            maximum = frozen['policies'][name[:-7]]['development_metrics']['mean_accounted_macs']
            budget_matching[name] = budget_feasibility(spec['expected_development_target'], minimum, maximum)
        route = run_policy(ctx, record, spec, frozen['scorer'])
        c = cic_audit(route['risk_scores'], route['route_predictions'] != record['labels'], spec['gates'], config['risk'], config['delta'])
        certificates[name] = c
        for point in c['candidates']:
            diagnostics.append(dict(group=group, seed=seed, variant=name, calibration_n=len(record['labels']),
                                    calibration_accuracy=float((route['route_predictions'] == record['labels']).mean()), **point))
    assert certificates['E1'] == certificates['E2'] and certificates['E3'] == certificates['E4']
    result = dict(status='CALIBRATION_FROZEN_BEFORE_TEST', group=group, seed=seed, **meta(),
                  development_freeze_sha256=sha256(dest / 'development_freeze.json'), selection_freeze_sha256=sha256(TABLES / 'selection_freeze.json'),
                  cic_cal_sha256=sha256(dest / 'cic_cal.npz'), certificates=certificates, diagnostics=diagnostics, budget_matching=budget_matching,
                  role='cic_cal', subjects=old['roles']['cic_cal'], no_reselection=True)
    write_json(dest / 'cic_freeze.json', result)
    return result


def evaluate_run(group, seed, config):
    ctx = context(group, seed); dest = OUT / f'{group}-s{seed}'
    stage_preflight(dest, 'evaluate')
    frozen = read_json(dest / 'development_freeze.json'); certs = read_json(dest / 'cic_freeze.json')
    require_frozen_config(config, frozen['config_sha256'])
    assert certs['development_freeze_sha256'] == sha256(dest / 'development_freeze.json')
    assert certs['selection_freeze_sha256'] == sha256(TABLES / 'selection_freeze.json')
    verify_file(ctx['directory'] / 'test.npz', ctx['p10_hashes']['test.npz'])
    test = p10.load_record(ctx['directory'] / 'test.npz')
    archived = p10.load_record(ctx['directory'] / 'routes.npz')
    verify_file(ctx['directory'] / 'routes.npz', ctx['p10_hashes']['routes.npz'])
    old_certs = read_json(ctx['directory'] / 'cic_freeze.json')['results']
    rows = []; matching = []; gates_rows = []; dump = dict(ids=test['ids'], subject=test['subject'], labels=test['labels']); parity = {}
    profile, _ = p10.estimated_profile(ctx['costs'])
    for name, spec in frozen['policies'].items():
        route = run_policy(ctx, test, spec, frozen['scorer'])
        threshold = certs['certificates'][name]['certificate']['threshold']
        m = policy_metrics(test, route, threshold)
        m.update(group=group, seed=seed, variant=name, cic_null=threshold is None, threshold=threshold,
                 development_mean_budget=ctx['mean_limit'] + 12, test_mean_budget_exceeded=m['mean_accounted_macs'] > ctx['mean_limit'] + 12,
                 estimated_mean_cycles=float(profile[route['exits']].mean()), estimated_p95_cycles=float(np.percentile(profile[route['exits']],95)),
                 mcu_cycles='NOT_MEASURED', cost_scope='MAC all inputs; cycles unvalidated archival exit-profile transfer')
        rows.append(m)
        for key in ('exits', 'risk_scores', 'route_predictions', 'total_macs'):
            dump[f'{name}_{key}'] = route[key]
        if name.startswith('E'):
            original = 'P-old' if spec['router'] == 'old' else 'P'
            assert np.array_equal(route['exits'], archived[f'{original}_exits'])
            np.testing.assert_allclose(route['risk_scores'], archived[f'{original}_risk_scores'], rtol=0, atol=1e-6)
            assert threshold == old_certs[original]['threshold']
            parity[name] = 'PASS_HISTORICAL_ROUTE_SCORE_CIC'
        for point in p10.points(test, route, spec['gates']):
            gates_rows.append(dict(group=group, seed=seed, variant=name, mean_accounted_macs=m['mean_accounted_macs'], **point))
        for fixed in spec.get('matching', []):
            point = mixture_point(route['risk_scores'], route['route_predictions'] != test['labels'], fixed)
            if fixed['criterion'] == 'joint_risk_acceptance':
                for key in ('acceptance', 'correct_acceptance', 'wrong_acceptance'): point[key] *= fixed['thinning']
                if not fixed['feasible_joint']: point['risk'] = None
            matching.append(dict(group=group, seed=seed, variant=name, **fixed, **point,
                                 mean_accounted_macs=m['mean_accounted_macs'], certified_policy=False))
    interactions = []
    lookup = {r['variant']: r for r in rows}
    for metric in ('auroc','auprc','aurc','acceptance','risk','correct_acceptance','efficiency_million','mean_accounted_macs','mean_depth'):
        interactions.append(dict(group=group, seed=seed, metric=metric, **factorial_contrasts({n: lookup[n][metric] for n in FAMILIES})))
    for a, b in [('E1','E2'), ('E3','E4')]:
        for key in ('exits','risk_scores','route_predictions','total_macs'): assert np.array_equal(dump[f'{a}_{key}'], dump[f'{b}_{key}'])
    np.savez_compressed(dest / 'routes.npz', **dump)
    result = dict(status='COMPLETED_EXPLORATORY', group=group, seed=seed, **meta(),
                  development_freeze_sha256=sha256(dest / 'development_freeze.json'), cic_freeze_sha256=sha256(dest / 'cic_freeze.json'),
                  test_source_sha256=ctx['p10_hashes']['test.npz'], routes_sha256=sha256(dest / 'routes.npz'),
                  historical_parity=parity, historical_equalities='E1=E2,E3=E4; no historical score intervention',
                  metrics=rows, matching=matching, gate_points=gates_rows, interactions=interactions,
                  exit_accuracies=(test['predictions'] == test['labels'][None,:]).mean(axis=1).tolist(),
                  unexposed_final_test_used=False, scope=config['test_scope'])
    write_json(dest / 'evaluation.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--stage', choices=['audit','develop','calibrate','evaluate'], required=True)
    args = parser.parse_args(); config = read_json(CONFIG)
    torch.set_num_threads(2); torch.use_deterministic_algorithms(True)
    TABLES.mkdir(parents=True, exist_ok=True)
    require_absent([TABLES / f'{args.stage}.json'])
    if args.stage == 'develop': require_absent([TABLES / 'selection_freeze.json'])
    if args.stage != 'audit':
        for group, seed in itertools.product(p10.GROUP_NAMES, config['seeds']):
            directory = OUT / f'{group}-s{seed}'
            stage_preflight(directory, args.stage)
            if args.stage in ('calibrate', 'evaluate'):
                require_frozen_config(config, read_json(directory / 'development_freeze.json')['config_sha256'])
    if not (TABLES / 'history_before.json').exists(): write_json(TABLES / 'history_before.json', history_hashes())
    results = []
    for group, seed in itertools.product(p10.GROUP_NAMES, config['seeds']):
        row = dict(audit=audit_run, develop=develop_run, calibrate=calibrate_run, evaluate=evaluate_run)[args.stage](group, seed, config)
        results.append(row); print(f'{args.stage} {group} seed{seed}: COMPLETED', flush=True)
    if args.stage == 'develop': freeze_selection(results)
    write_json(TABLES / f'{args.stage}.json', dict(status='COMPLETED', stage=args.stage, command=sys.argv, **meta(), config=config, results=results))
    if args.stage == 'calibrate': csv_rows(TABLES / 'cic_candidates.csv', [p for r in results for p in r['diagnostics']])
    if args.stage == 'evaluate':
        for key in ('metrics','matching','gate_points','interactions'):
            csv_rows(TABLES / f'{key}.csv', [p for r in results for p in r[key]])
    assert read_json(TABLES / 'history_before.json') == history_hashes(), 'Protected baseline files changed'
    print(f'{args.stage}:55 real runs, protected history unchanged', flush=True)


if __name__ == '__main__': main()
