"""P10 staged development, freeze, independent CIC and exploratory replay."""
import argparse
from datetime import datetime, timezone
import itertools
import json
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np
import pandas as pd
import torch

from run_p9_diagnosis import (ROOT, GROUPS, read_json, write_json, csv_rows,
                              verify_manifest, prepared_arrays, infer_role, modern_context)
from ferc_tinyml.data import sha256, verify_file
from ferc_tinyml.models import load_int8
from ferc_tinyml.risk_score import TerminalRiskModel, terminal_risk_scores
from ferc_tinyml.p9_diagnosis import binary_diagnostics, exit_diagnostics, operating_point
from ferc_tinyml.p10_routing import utility_targets, fit_heads, causal_exits, match_gates, mixture_point, hash_mixture, require_absent
from ferc_tinyml.study_metrics import aurc
from ferc_tinyml.cic import calibrate_cic

OUT = ROOT / 'results' / 'p10-risk-cost-routing'
TABLES = ROOT / 'reports' / 'p10'
CONFIG = ROOT / 'configs' / 'p10_routing.json'
GROUP_NAMES = [g for g in GROUPS if g != 'wisdm_legacy']


def revision():
    return subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()


def source_context(group, seed):
    prefix, prepared = GROUPS[group]
    directory = ROOT / 'results' / f'{prefix}-m2-s{seed}'
    manifest = verify_manifest(directory)
    p2 = Path(manifest['parent_p2'])
    verify_file(p2 / 'manifest.json', manifest['parent_manifest_sha256'])
    parent = verify_manifest(p2)
    arrays, data_manifest = prepared_arrays(prepared)
    assert parent['source_manifest']['artifact_sha256'] == data_manifest['artifact_sha256']
    model = load_int8(p2 / 'export').eval()
    costs = np.asarray(model.cost_profile(), dtype=np.int64)
    frozen, thresholds, route, candidates, native, _ = modern_context(directory, manifest, costs)
    roles = frozen['roles']
    pairs = list(itertools.combinations(roles.values(), 2))
    assert all(not set(a) & set(b) for a, b in pairs), 'subject leakage'
    assert manifest['config']['risk'] == .1 and manifest['config']['delta'] == .05
    assert frozen['terminal_score'] == 'learned_error_risk', 'Unsupported historical score; no silent reinterpretation'
    checkpoint = torch.load(directory / 'risk_score.pt', weights_only=True, map_location='cpu')
    risk_model = TerminalRiskModel(checkpoint['feature_count'], checkpoint['exit_count'])
    risk_model.load_state_dict(checkpoint['state_dict']); risk_model.eval()
    return directory, manifest, arrays, model, costs, frozen, thresholds, route, candidates, native, risk_model


def score_record(record, model):
    record['all_risk'] = np.stack([terminal_risk_scores(model, record['features'], np.full(len(record['labels']), k)) for k in range(3)])
    return record


def load_record(path):
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def cache_record(path, record):
    np.savez_compressed(path, **{k: record[k] for k in ('features', 'base_scores', 'predictions', 'labels', 'ids', 'subject', 'all_risk')})


def route_from_exits(record, exits, costs, gate):
    rows = np.arange(len(exits))
    calls = np.minimum(exits + 1, len(costs) - 1)
    return dict(exits=exits, route_predictions=record['predictions'][exits, rows],
                risk_scores=record['all_risk'][exits, rows], backbone_macs=costs[exits],
                gate_macs=calls * gate, total_macs=costs[exits] + calls * gate, score_calls=calls)


def metrics(record, route, threshold=None):
    errors = route['route_predictions'] != record['labels']
    scores = route['risk_scores']
    point = operating_point(scores, route['route_predictions'], record['labels'], threshold)
    detection = binary_diagnostics(errors, scores, .5)
    correct = record['predictions'] == record['labels'][None, :]
    continuations = 0; unnecessary = 0
    for k in range(2):
        continued = route['exits'] > k
        recoverable = ~correct[k] & correct[k + 1:].any(axis=0)
        continuations += int(continued.sum())
        unnecessary += int((continued & ~recoverable).sum())
    selected_correct = ~errors
    repaired = ~correct[0] & selected_correct
    damaged = correct[0] & ~selected_correct
    return dict(n=len(errors), accuracy=float(selected_correct.mean()), **point,
                wrong_acceptance=point['accepted_errors'] / len(errors),
                auroc=detection['auroc'], auprc=detection['auprc_ap'], failure_accuracy=detection['accuracy'],
                failure_recall=detection['recall'], aurc=aurc(scores, errors),
                mean_macs=float(route['total_macs'].mean()), p95_macs=float(np.percentile(route['total_macs'], 95)),
                mean_backbone_macs=float(route['backbone_macs'].mean()), mean_gate_macs=float(route['gate_macs'].mean()),
                mean_accounted_macs=float(route['total_macs'].mean() + 12),
                mean_depth=float(route['exits'].mean() + 1),
                exit1=float((route['exits'] == 0).mean()), exit2=float((route['exits'] == 1).mean()), exit3=float((route['exits'] == 2).mean()),
                continuation_count=continuations, unnecessary_count=unnecessary,
                unnecessary_fraction=unnecessary / continuations if continuations else None,
                unnecessary_per_input=unnecessary / len(errors),
                repairs=int(repaired.sum()), damages=int(damaged.sum()),
                accepted_damages=int((damaged & (np.zeros(len(errors), bool) if threshold is None else scores <= threshold)).sum()))


def gate_grid(route, config):
    return sorted(set(np.quantile(route['risk_scores'], config['gate_quantiles']).astype(float).tolist() + [1.]))


def points(record, route, gates):
    return [dict(threshold=t, n=len(record['labels']), **operating_point(route['risk_scores'], route['route_predictions'], record['labels'], t)) for t in [None] + gates]


def select_key(m, development_points, risk):
    eligible = [p for p in development_points if p['risk'] is not None and p['risk'] <= risk]
    best = max(eligible, key=lambda p: (p['correct_acceptance'], p['acceptance'])) if eligible else dict(correct_acceptance=0., acceptance=0.)
    return (-best['correct_acceptance'], m['aurc'], m['mean_macs'])


def estimated_profile(costs):
    # Archived conditional full-policy costs, not isolated stage measurements.
    measured = pd.read_csv(ROOT / 'reports' / 'p9' / 'device_cycles_by_exit.csv')
    base = measured[measured['mode'] == 'B2'].sort_values('terminal_exit')['mean_cycles'].to_numpy()
    reference_macs = np.array([23088., 43664., 74528.])
    proxy = base * np.asarray(costs) / reference_macs
    return proxy, np.diff(proxy) / (proxy[-1] - proxy[0])


def search(record_fit, pilot, dev, costs, budget, mean_limit, family, config):
    dc, du = utility_targets(record_fit['predictions'], record_fit['labels'], record_fit['all_risk'], record_fit['all_risk'].ravel(), config['risk'])
    beta_grid = [0.] if family == 'Cost' else config['beta']
    lam_grid = [0.] if family == 'Risk' else config['lambda']
    _, inc = estimated_profile(costs)
    rows = []; policies = {}
    for beta, ridge in itertools.product(beta_grid, config['ridge']):
        weights = fit_heads(record_fit['features'], (dc + beta * du) / (1 + beta), ridge, role='router_fit')
        for lam, margin in itertools.product(lam_grid, config['margin']):
            spec = dict(family=family, beta=beta, ridge=ridge, lam=lam, margin=margin, weights=weights.tolist(), incremental_cost=inc.tolist())
            r = new_route(dev, spec, costs, budget)
            m = metrics(dev, r)
            p = new_route(pilot, spec, costs, budget)
            gates = gate_grid(p, config)
            pts = points(dev, r, gates)
            key = select_key(m, pts, config['risk'])
            index = len(rows)
            spec.update(gates=gates, development_metrics=m, development_key=list(key), development_points=pts, feasible=m['mean_macs'] <= mean_limit)
            policies[index] = spec
            rows.append(dict(index=index, family=family, beta=beta, ridge=ridge, lam=lam, margin=margin,
                             feasible=spec['feasible'], selection_correct_acceptance=-key[0], **m))
    feasible = [i for i, p in policies.items() if p['feasible']]
    if not feasible:
        return None, rows
    chosen = min(feasible, key=lambda i: (*policies[i]['development_key'], i))
    return policies[chosen], rows


def new_route(record, spec, costs, budget):
    exits = causal_exits(record['features'], spec['weights'], costs, budget, spec['incremental_cost'], spec['lam'], spec['margin'])
    return route_from_exits(record, exits, costs, 9)


def history_snapshot():
    files = subprocess.check_output(['git', 'ls-files', 'papers', 'reports/P9_EEFP_Diagnosis.md', 'reports/p9', 'figures/P9*', 'docs/limitations.md'], cwd=ROOT, text=True).splitlines()
    return {name: sha256(ROOT / name) for name in files}


def stage_a(group, seed, config):
    dest = OUT / f'{group}-s{seed}'
    if dest.exists():
        raise FileExistsError(f'Refusing to overwrite P10 run: {dest}')
    dest.mkdir(parents=True)
    directory, manifest, arrays, model, costs, frozen, thresholds, old_route, candidates, native, risk_model = source_context(group, seed)
    records = {}
    for role in ('router_fit', 'pilot', 'model_select'):
        records[role] = score_record(infer_role(model, arrays, frozen['roles'][role], frozen['qhats'], costs, thresholds['budget']['per_sample_macs'], 128), risk_model)
        cache_record(dest / f'{role}.npz', records[role])
    budget = thresholds['budget']['per_sample_macs']
    mean_limit = thresholds['budget']['mean_total_macs_limit']
    selected, rows = search(records['router_fit'], records['pilot'], records['model_select'], costs, budget, mean_limit, 'Risk', config)
    provenance = dict(group=group, seed=seed, revision=revision(), source_directory=str(directory), source_manifest_sha256=sha256(directory / 'manifest.json'),
                      parent_p2=manifest['parent_p2'], parent_manifest_sha256=manifest['parent_manifest_sha256'],
                      data_sha256=manifest.get('data_manifest_sha256'), config_sha256=sha256(CONFIG), costs=costs.tolist(), roles=frozen['roles'],
                      budget=budget, mean_limit=mean_limit, qhats=frozen['qhats'], raw_config=manifest['config'],
                      caches={role: sha256(dest / f'{role}.npz') for role in records}, scope=config['test_scope'])
    write_json(dest / 'stage_a.json', dict(status='COMPLETED_DEVELOPMENT_ONLY', provenance=provenance, selected=selected, search_rows=rows))
    return dict(group=group, seed=seed, status='COMPLETED_DEVELOPMENT_ONLY', selected=selected, provenance=provenance, file_sha256=sha256(dest / 'stage_a.json'))


def development_baselines(source, pilot, dev, costs):
    manifest = verify_manifest(source)
    frozen, thresholds, route, candidates, native, _ = modern_context(source, manifest, costs)
    routes_dev, _, _ = route(dev); routes_pilot, _, _ = route(pilot)
    specs = {}
    for name, key in [('B2', 'B2'), ('P-old', 'P')]:
        r = routes_dev[key]
        # The P9 helper appends diagnostic threshold 1; native CIC must instead
        # replay the exact historical pilot sequence, without that addition.
        gates = thresholds['cic_candidate_thresholds_from_pilot']['base' if key == 'B2' else 'corrected']
        specs[name] = dict(kind='historical', old_key=key, gates=gates, native_threshold=native[key],
                           development_metrics=metrics(dev, r), development_points=points(dev, r, gates))
    return specs, routes_dev


def stage_b(group, seed, config):
    dest = OUT / f'{group}-s{seed}'
    if (dest / 'routing_freeze.json').exists():
        raise FileExistsError('P10 route already frozen; refusing overwrite')
    a = read_json(dest / 'stage_a.json'); provenance = a['provenance']
    assert provenance['config_sha256'] == sha256(CONFIG)
    for role, digest in provenance['caches'].items():
        verify_file(dest / f'{role}.npz', digest)
    records = {role: load_record(dest / f'{role}.npz') for role in provenance['caches']}
    costs = np.asarray(provenance['costs'])
    specs, old_dev = development_baselines(Path(provenance['source_directory']), records['pilot'], records['model_select'], costs)
    rows = []
    for family in ('Risk', 'Cost', 'Joint'):
        selected, searched = (a['selected'], a['search_rows']) if family == 'Risk' else search(records['router_fit'], records['pilot'], records['model_select'], costs, provenance['budget'], provenance['mean_limit'], family, config)
        rows.extend(searched)
        specs[family] = dict(kind='new', **selected) if selected is not None else dict(**specs['B2'], fallback='NO_FEASIBLE_CANDIDATE')
    eligible = [name for name in ('Risk', 'Cost', 'Joint') if specs[name]['kind'] == 'new']
    chosen = min(eligible, key=lambda name: (*specs[name]['development_key'], name)) if eligible else 'B2'
    specs['P'] = dict(**specs[chosen], selected_family=chosen)
    for name, spec in list(specs.items()):
        spec['matching'] = []
        for criterion, targets in [('acceptance', config['acceptance_targets']), ('risk', config['risk_targets'])]:
            for target in targets:
                spec['matching'].append(dict(criterion=criterion, target=target, **match_gates(spec['development_points'], criterion, target, role='model_select')))
    # Common expected development budget, mixed down only toward the first exit.
    common = min(specs[n]['development_metrics']['mean_macs'] for n in ('B2', 'P'))
    for name in ('B2', 'P'):
        source = specs[name]
        first_cost = float(costs[0])  # bypass branch never calls the router
        original_cost = source['development_metrics']['mean_macs']
        probability = np.clip((common - first_cost) / max(original_cost - first_cost, 1e-9), 0, 1) if original_cost > common else 1.
        spec = dict(kind='budget_mix', source=name, probability=float(probability), common_development_target=common)
        r = policy_route(spec, records['pilot'], specs, Path(provenance['source_directory']), costs, provenance['budget'], seed)
        spec['gates'] = gate_grid(r, config)
        rd = policy_route(spec, records['model_select'], specs, Path(provenance['source_directory']), costs, provenance['budget'], seed)
        spec['development_metrics'] = metrics(records['model_select'], rd)
        specs[f'{name}-budget'] = spec
    payload = dict(status='ROUTING_FROZEN_BEFORE_CIC_AND_TEST', revision=revision(), time_utc=datetime.now(timezone.utc).isoformat(),
                   config=config, config_sha256=sha256(CONFIG), stage_a_sha256=sha256(dest / 'stage_a.json'), provenance=provenance,
                   policies=specs, search_rows=rows, selected_family=chosen,
                   selection_roles=['router_fit', 'pilot', 'model_select'], no_cic_or_test_selection=True)
    write_json(dest / 'routing_freeze.json', payload)
    return dict(group=group, seed=seed, selected_family=chosen, policies=specs, freeze_sha256=sha256(dest / 'routing_freeze.json'))


def policy_route(spec, record, specs, source, costs, budget, seed):
    if spec['kind'] == 'new':
        return new_route(record, spec, costs, budget)
    if spec['kind'] == 'historical':
        _, _, route, _, _, _ = modern_context(source, verify_manifest(source), costs)
        routes, _, _ = route(record)
        return routes[spec['old_key']]
    r = policy_route(specs[spec['source']], record, specs, source, costs, budget, seed)
    keep = hash_mixture(record['ids'], spec['probability'], seed)
    exits = np.where(keep, r['exits'], 0)
    # First-exit branch skips the router completely; account that explicitly.
    result = route_from_exits(record, exits, costs, 0)
    result['gate_macs'] = np.where(keep, r['gate_macs'], 0)
    result['total_macs'] += result['gate_macs']
    return result


def stage_c(group, seed, config):
    dest = OUT / f'{group}-s{seed}'
    require_absent([dest / name for name in ('evaluation.json', 'cic_freeze.json', 'test.npz', 'routes.npz')])
    freeze_hash = sha256(dest / 'routing_freeze.json')
    freeze = read_json(dest / 'routing_freeze.json')
    assert freeze['config_sha256'] == sha256(CONFIG)
    directory, manifest, arrays, model, costs, old_frozen, thresholds, _, _, _, risk_model = source_context(group, seed)
    assert sha256(directory / 'manifest.json') == freeze['provenance']['source_manifest_sha256']
    budget = freeze['provenance']['budget']; specs = freeze['policies']
    cal = score_record(infer_role(model, arrays, old_frozen['roles']['cic_cal'], old_frozen['qhats'], costs, budget, 128), risk_model)
    calibration = {}
    for name, spec in specs.items():
        r = policy_route(spec, cal, specs, directory, costs, budget, seed)
        calibration[name] = calibrate_cic(r['risk_scores'], r['route_predictions'] != cal['labels'], spec['gates'], config['risk'], config['delta'])
    certificate = dict(status='GATE_FROZEN_BEFORE_TEST', revision=revision(), routing_freeze_sha256=freeze_hash,
                       role='cic_cal', subjects=old_frozen['roles']['cic_cal'], results=calibration)
    write_json(dest / 'cic_freeze.json', certificate)
    cic_hash = sha256(dest / 'cic_freeze.json')
    test = score_record(infer_role(model, arrays, old_frozen['roles']['test'], old_frozen['qhats'], costs, budget, 128), risk_model)
    cache_record(dest / 'test.npz', test)
    rows = []; matching = []; gate_rows = []; routes_dump = dict(ids=test['ids'], labels=test['labels'], subject=test['subject'])
    profile, _ = estimated_profile(costs)
    for name, spec in specs.items():
        route = policy_route(spec, test, specs, directory, costs, budget, seed)
        threshold = calibration[name]['threshold']
        m = metrics(test, route, threshold)
        m.update(group=group, seed=seed, variant=name, cic_null=threshold is None, threshold=threshold, selected_family=freeze['selected_family'],
                 estimated_mean_cycles=float(profile[route['exits']].mean()), estimated_p95_cycles=float(np.percentile(profile[route['exits']], 95)),
                 cycle_scope='ESTIMATED_PROFILE_TRANSFER_NOT_MEASURED', mcu_cycles='NOT_MEASURED')
        rows.append(m)
        for key in ('exits', 'risk_scores', 'route_predictions', 'total_macs'):
            routes_dump[f'{name}_{key}'] = route[key]
        for p in spec.get('matching', []):
            matching.append(dict(group=group, seed=seed, variant=name, criterion=p['criterion'], target=p['target'],
                                 development_acceptance=p['development_acceptance'], development_risk=p['development_risk'],
                                 development_matched=p['matched'], **mixture_point(route['risk_scores'], route['route_predictions'] != test['labels'], p)))
        for p in points(test, route, spec['gates']):
            gate_rows.append(dict(group=group, seed=seed, variant=name, mean_macs=m['mean_macs'], estimated_mean_cycles=m['estimated_mean_cycles'], **p))
    # Actual historical terminal policies were accept-all. No fictional streaming-CP baseline.
    for name, source in [('B0', 'B2'), ('B1', 'P-old')]:
        r = policy_route(specs[source], test, specs, directory, costs, budget, seed)
        rows.append(dict(group=group, seed=seed, variant=name, cic_null=False, threshold=1., selected_family=freeze['selected_family'],
                         **metrics(test, r, 1.), estimated_mean_cycles=float(profile[r['exits']].mean()),
                         estimated_p95_cycles=float(np.percentile(profile[r['exits']], 95)), cycle_scope='ESTIMATED_PROFILE_TRANSFER_NOT_MEASURED', mcu_cycles='NOT_MEASURED'))
    parity = {}
    with np.load(directory / 'test_routes.npz', allow_pickle=False) as old:
        assert np.array_equal(test['ids'], old['ids'])
        for name, key in [('B2', 'base'), ('P-old', 'corrected')]:
            assert np.array_equal(routes_dump[f'{name}_exits'], old[f'{key}_exits'])
            np.testing.assert_allclose(routes_dump[f'{name}_risk_scores'], old[f'{key}_scores'], atol=1e-6, rtol=0)
            original_threshold = old_frozen['base_cic_threshold' if name == 'B2' else 'corrected_cic_threshold']
            assert calibration[name]['threshold'] == original_threshold, (group, seed, name, calibration[name]['threshold'], original_threshold)
            parity[name] = 'PASS_NATIVE_ROUTE_SCORE_AND_CIC'
    np.savez_compressed(dest / 'routes.npz', **routes_dump)
    assert sha256(dest / 'routing_freeze.json') == freeze_hash
    assert sha256(dest / 'cic_freeze.json') == cic_hash
    result = dict(status='COMPLETED_EXPLORATORY', group=group, seed=seed, revision=revision(),
                  routing_freeze_sha256=freeze_hash, cic_freeze_sha256=cic_hash,
                  test_sha256=sha256(dest / 'test.npz'), routes_sha256=sha256(dest / 'routes.npz'),
                  native_parity=parity, metrics=rows, matching=matching, gates=gate_rows,
                  exit_diagnostics=exit_diagnostics(test['predictions'], test['labels'], costs, budget),
                  parameter_counts=dict(old_router=20, new_router=20, old_and_new_terminal_scorer=13),
                  online_future_information=False, cohort_scope=config['test_scope'])
    write_json(dest / 'evaluation.json', result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['a', 'b', 'c'], required=True)
    parser.add_argument('--group', choices=GROUP_NAMES, action='append')
    parser.add_argument('--seed', type=int, action='append')
    args = parser.parse_args()
    config = read_json(CONFIG)
    torch.set_num_threads(2); torch.use_deterministic_algorithms(True)
    TABLES.mkdir(parents=True, exist_ok=True)
    if not (TABLES / 'history_before.json').exists():
        write_json(TABLES / 'history_before.json', history_snapshot())
    results = []
    for group, seed in itertools.product(args.group or GROUP_NAMES, args.seed or config['seeds']):
        result = {'a': stage_a, 'b': stage_b, 'c': stage_c}[args.stage](group, seed, config)
        results.append(result)
        print(json.dumps(dict(stage=args.stage, group=group, seed=seed, status='COMPLETED'), ensure_ascii=False), flush=True)
    suffix = '-subset' if args.group or args.seed else ''
    target = TABLES / f'stage_{args.stage}{suffix}.json'
    if target.exists():
        raise FileExistsError('Refusing to overwrite stage evidence')
    code = ['scripts/run_p10.py', 'src/ferc_tinyml/p10_routing.py', 'scripts/run_p9_diagnosis.py',
            'src/ferc_tinyml/eefp_cp.py', 'src/ferc_tinyml/risk_score.py', 'src/ferc_tinyml/cic.py']
    write_json(target, dict(status='COMPLETED', command=sys.argv, revision=revision(), source_sha256={p: sha256(ROOT / p) for p in code}, python=platform.python_version(),
                           numpy=np.__version__, torch=torch.__version__, config=config, config_sha256=sha256(CONFIG), results=results))
    before = read_json(TABLES / 'history_before.json')
    assert before == {name: sha256(ROOT / name) for name in before}, 'Archived evidence changed'
    if args.stage == 'c':
        csv_rows(TABLES / f'metrics{suffix}.csv', [r for run in results for r in run['metrics']])
        csv_rows(TABLES / f'matching{suffix}.csv', [r for run in results for r in run['matching']])
        csv_rows(TABLES / f'gate_points{suffix}.csv', [r for run in results for r in run['gates']])
    print(f'STAGE {args.stage}: {len(results)} runs; history hashes unchanged', flush=True)


if __name__ == '__main__':
    main()
