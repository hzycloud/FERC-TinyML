"""Frozen-policy UCI development of the complete EEFP-CIC route."""
from datetime import datetime, timezone
import json
import platform
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import torch
import yaml

from .cic import calibrate_cic
from .conformal import (
    dirichlet_probabilities,
    evaluate_multiexit_sets,
    fit_multiexit_conformal,
)
from .data import sha256, verify_file
from .eefp_cp import (
    FEATURE_NAMES,
    apply_corrected_scores,
    build_online_features,
    cost_adjusted_gain_targets,
    fit_corrected_score_model,
    future_gain_targets,
    select_route_threshold,
    simulate_route,
    summarize_route,
)
from .experiment import predictions
from .final_roles import (
    FINAL_ROLES,
    pilot_candidate_thresholds,
    role_mask,
    selective_outcome,
    validate_no_subject_overlap_in_rows,
    validate_subject_roles,
)
from .models import load_int8
from .risk_score import fit_terminal_risk_model, terminal_risk_scores


def _verified_completed_run(directory):
    directory = Path(directory)
    manifest = json.loads((directory / 'manifest.json').read_text(encoding='utf-8'))
    if manifest.get('status') != 'COMPLETED':
        raise ValueError(f'Parent run is not complete: {directory}')
    for name, digest in manifest.get('artifacts', {}).items():
        verify_file(directory / name, digest)
    return manifest


def _validate_config(config):
    if config.get('cic_method') not in ('cp', 'hoeffding'):
        raise ValueError('cic_method must be cp or hoeffding')
    for key in ('epochs', 'batch_size', 'threads', 'seed'):
        value = config.get(key)
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ValueError(f'{key} must be a positive integer')
    for key in ('alpha', 'learning_rate', 'correction_scale', 'risk', 'delta'):
        value = config.get(key)
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f'{key} must be positive and finite')
    for key in ('alpha', 'risk', 'delta'):
        if config[key] >= 1:
            raise ValueError(f'{key} must be below one')
    for key in ('route_thresholds', 'cic_quantiles'):
        values = np.asarray(config.get(key), dtype=np.float64)
        if (
            values.ndim != 1
            or not len(values)
            or not np.isfinite(values).all()
            or np.any(values <= 0)
            or np.any(values >= 1)
            or np.any(np.diff(values) <= 0)
        ):
            raise ValueError(f'{key} must be strictly increasing in (0, 1)')
    if config.get('per_sample_budget_exit') not in (1, 2):
        raise ValueError('per_sample_budget_exit must be 1 or 2')
    if config.get('mean_cost_exit') not in (0, 1, 2):
        raise ValueError('mean_cost_exit must be 0, 1 or 2')
    tolerance = config.get('paired_accuracy_tolerance')
    if not np.isfinite(tolerance) or not 0 <= tolerance < 1:
        raise ValueError('paired_accuracy_tolerance must be in [0, 1)')
    corrector_target = config.get('corrector_target')
    if corrector_target not in ('future_gain', 'cost_adjusted'):
        raise ValueError('corrector_target must be future_gain or cost_adjusted')
    cost_weights = config.get('cost_weights')
    if cost_weights is not None:
        values = np.asarray(cost_weights, dtype=np.float64)
        if (
            values.ndim != 1
            or not len(values)
            or not np.isfinite(values).all()
            or np.any(values <= 0)
            or np.any(np.diff(values) <= 0)
        ):
            raise ValueError('cost_weights must be positive and strictly increasing')
    elif not np.isfinite(config.get('cost_weight')) or config['cost_weight'] <= 0:
        raise ValueError('cost_weight must be finite and positive')
    if corrector_target == 'future_gain' and cost_weights is not None:
        raise ValueError('cost weight grid requires cost_adjusted target')
    if config.get('terminal_score') not in ('base_nonconformity', 'learned_error_risk'):
        raise ValueError('Unknown terminal score mode')
    epochs = config.get('terminal_risk_epochs')
    if not isinstance(epochs, int) or isinstance(epochs, bool) or epochs < 1:
        raise ValueError('terminal_risk_epochs must be a positive integer')
    if (
        not np.isfinite(config.get('terminal_risk_learning_rate'))
        or config['terminal_risk_learning_rate'] <= 0
    ):
        raise ValueError('terminal_risk_learning_rate must be positive')


def _role_vector(subjects, subject_roles):
    mapping = {
        int(subject): role
        for role in FINAL_ROLES
        for subject in subject_roles[role]
    }
    missing = set(int(value) for value in np.unique(subjects)) - set(mapping)
    if missing:
        raise ValueError(f'Rows contain unmapped subjects: {sorted(missing)}')
    return np.array([mapping[int(subject)] for subject in subjects], dtype=object)


def _read_protocol_metadata(prepared, subject_roles, expected_train):
    prepared = Path(prepared)
    manifest = json.loads((prepared / 'manifest.json').read_text(encoding='utf-8'))
    verify_file(prepared / 'windows.npz', manifest['artifact_sha256'])
    with np.load(prepared / 'windows.npz', allow_pickle=False) as data:
        source_roles = data['role'].astype(str)
        subjects = data['subject'].astype(np.int64)
        mean = data['mean']
        scale = data['scale']
    roles = _role_vector(subjects, subject_roles)
    validate_no_subject_overlap_in_rows(subjects, roles)
    normalized = validate_subject_roles(
        subject_roles, subjects, expected_train=expected_train)
    if not np.isfinite(mean).all() or not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError('Invalid train-only normalization')
    return {
        'directory': prepared,
        'manifest': manifest,
        'classes': manifest.get('config', {}).get('classes', 6),
        'source_roles': source_roles,
        'subjects': subjects,
        'roles': roles,
        'mean': mean,
        'scale': scale,
        'subject_roles': normalized,
        'normalizer': {
            'mean': mean.reshape(-1).tolist(),
            'scale': scale.reshape(-1).tolist(),
            'fit_split': 'train',
        },
    }


def _load_rows(metadata, mask):
    with np.load(metadata['directory'] / 'windows.npz', allow_pickle=False) as data:
        x = ((data['x'][mask] - metadata['mean']) /
             metadata['scale']).astype(np.float32)
        y = data['y'][mask].astype(np.int64)
        ids = data['ids'][mask].astype(str)
    if not np.isfinite(x).all() or not np.isin(y, np.arange(metadata['classes'])).all():
        raise ValueError('Invalid selected row data')
    return {
        'x': x,
        'y': y,
        'ids': ids,
        'subject': metadata['subjects'][mask],
        'role': metadata['roles'][mask],
    }


def _candidate_rows(scores, exit_predictions, labels, costs,
                    thresholds, budget, gate_macs_per_call):
    rows = []
    for threshold in thresholds:
        route = simulate_route(
            scores,
            exit_predictions,
            costs,
            budget,
            float(threshold),
            gate_macs_per_call=gate_macs_per_call,
        )
        summary = summarize_route(route, labels)
        summary['threshold'] = float(threshold)
        summary['route'] = route
        rows.append(summary)
    return rows


def _public_rows(rows):
    return [
        {key: value for key, value in row.items() if key != 'route'}
        for row in rows
    ]


def select_paired_corrected_candidate(base_candidate, corrected_candidates,
                                      accuracy_tolerance):
    """Select a corrected route only when pilot cost/accuracy harm is bounded."""
    if not np.isfinite(accuracy_tolerance) or not 0 <= accuracy_tolerance < 1:
        raise ValueError('accuracy_tolerance must be in [0, 1)')
    accuracy_floor = (
        float(base_candidate['overall_accuracy']) - float(accuracy_tolerance))
    mac_limit = float(base_candidate['mean_total_macs'])
    eligible = [
        row for row in corrected_candidates
        if row['overall_accuracy'] >= accuracy_floor
        and row['mean_total_macs'] <= mac_limit
    ]
    selected = select_route_threshold(eligible, mac_limit)
    return selected, {
        'fallback': selected is None,
        'activation_rule': (
            'corrected pilot accuracy >= base - tolerance and '
            'corrected pilot mean MACs <= base'),
        'accuracy_tolerance': float(accuracy_tolerance),
        'accuracy_floor': accuracy_floor,
        'base_pilot_accuracy': float(base_candidate['overall_accuracy']),
        'base_pilot_mean_total_macs': mac_limit,
        'eligible_candidate_count': len(eligible),
    }


def _no_gate_outcome(predictions_by_sample, labels):
    predictions_by_sample = np.asarray(predictions_by_sample)
    labels = np.asarray(labels)
    accepted = np.ones(len(labels), dtype=bool)
    return {
        'accepted': accepted,
        'acceptance_rate': 1.0,
        'selective_risk': float((predictions_by_sample != labels).mean()),
        'accepted_errors': int((predictions_by_sample != labels).sum()),
        'accepted_samples': len(labels),
    }


def _test_variant(route, labels, outcome, costs, dataset):
    accepted = outcome['accepted']
    accepted_macs = route['total_macs'][accepted]
    return {
        'accuracy': float((route['route_predictions'] == labels).mean()),
        'acceptance_rate': outcome['acceptance_rate'],
        'selective_risk': outcome['selective_risk'],
        'accepted_samples': outcome['accepted_samples'],
        'accepted_errors': outcome['accepted_errors'],
        'exit_counts': np.bincount(
            route['exits'], minlength=route['exit_count']).tolist(),
        'mean_total_macs_all': float(route['total_macs'].mean()),
        'mean_total_macs_accepted': (
            float(accepted_macs.mean()) if len(accepted_macs) else None),
        'backbone_costs': costs.tolist(),
        'risk_certificate': False,
        'scope': (
            f'Single-seed empirical {dataset} test; dependent windows, '
            'no IID guarantee'),
    }


def run_m2_protocol(p2_run, prepared, output, config,
                    run_id='m2-eefp-cic-uci-seed42'):
    """Fit non-test roles, freeze the complete policy, then evaluate test once."""
    _validate_config(config)
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,100}', run_id):
        raise ValueError('Invalid run ID')
    p2_run = Path(p2_run).resolve()
    prepared = Path(prepared).resolve()
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    parent_manifest = _verified_completed_run(p2_run)
    expected_train = parent_manifest.get('source_manifest', {}).get(
        'subject_split', {}).get('train')
    if not expected_train:
        raise ValueError('Parent source manifest has no frozen train subjects')
    metadata = _read_protocol_metadata(
        prepared, config['roles'], expected_train)
    if metadata['manifest'] != parent_manifest['source_manifest']:
        raise ValueError('Prepared data changed since backbone training')
    quant_info = json.loads(
        (p2_run / 'export' / 'quantization.json').read_text(encoding='utf-8'))
    if quant_info['normalization'] != metadata['normalizer']:
        raise ValueError('Prepared normalization differs from the P2 export')

    torch.set_num_threads(config['threads'])
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(config['seed'])
    model = load_int8(p2_run / 'export').eval()
    costs = np.asarray(model.cost_profile(), dtype=np.int64)
    if costs.shape != (3,) or np.any(np.diff(costs) <= 0):
        raise ValueError('Expected three strictly increasing exit costs')
    budget = float(costs[config['per_sample_budget_exit']])
    mean_limit = float(costs[config['mean_cost_exit']])

    non_test_mask = metadata['roles'] != 'test'
    development = _load_rows(metadata, non_test_mask)
    masks = {
        role: role_mask(development['role'], development['role'], role)
        for role in FINAL_ROLES[:-1]
    }
    all_x = torch.from_numpy(development['x'])

    def predict(mask):
        return predictions(
            model, all_x[torch.from_numpy(mask)], config['batch_size'])

    fit_outputs = predict(masks['router_fit'])
    pilot_outputs = predict(masks['pilot'])
    model_select_outputs = predict(masks['model_select'])
    cp_outputs = predict(masks['cp_cal'])
    cic_outputs = predict(masks['cic_cal'])

    conformal = fit_multiexit_conformal(
        [dirichlet_probabilities(values.numpy()) for values in cp_outputs],
        development['y'][masks['cp_cal']],
        config['alpha'],
        calibration_role='cp_cal',
        development_only=False,
    )
    qhats = np.asarray(
        [row['qhat'] for row in conformal['exits']], dtype=np.float64)

    def record(outputs):
        return build_online_features(
            [values.numpy() for values in outputs], qhats, costs, budget)

    fit_record = record(fit_outputs)
    pilot_record = record(pilot_outputs)
    model_select_record = record(model_select_outputs)
    cic_record = record(cic_outputs)
    fit_labels = development['y'][masks['router_fit']]
    risk_model = None
    risk_training = None
    if config['terminal_score'] == 'learned_error_risk':
        risk_model, risk_training = fit_terminal_risk_model(
            torch.from_numpy(fit_record['features']),
            torch.from_numpy(fit_record['predictions']),
            torch.from_numpy(fit_labels),
            epochs=config['terminal_risk_epochs'],
            learning_rate=config['terminal_risk_learning_rate'],
            seed=config['seed'],
        )

    def route_cic_scores(record_data, route):
        if risk_model is None:
            return route['terminal_scores']
        return terminal_risk_scores(
            risk_model,
            torch.from_numpy(record_data['features']),
            route['exits'],
        )

    route_thresholds = [float(value) for value in config['route_thresholds']]
    base_pilot_candidates = _candidate_rows(
        pilot_record['base_scores'],
        pilot_record['predictions'],
        development['y'][masks['pilot']],
        costs,
        route_thresholds,
        budget,
        gate_macs_per_call=0,
    )
    selected_base = select_route_threshold(base_pilot_candidates, mean_limit)
    if selected_base is None:
        raise ValueError('No pilot route threshold satisfies the mean-cost limit')

    weights = (
        [float(value) for value in config['cost_weights']]
        if config.get('cost_weights') is not None
        else [float(config['cost_weight'])])
    weight_records = []
    for cost_weight in weights:
        if config['corrector_target'] == 'future_gain':
            fit_targets = future_gain_targets(
                fit_record['predictions'], fit_labels)
        else:
            fit_targets = cost_adjusted_gain_targets(
                fit_record['predictions'],
                fit_labels,
                costs,
                cost_weight,
            )
        candidate_model, candidate_training = fit_corrected_score_model(
            torch.from_numpy(fit_record['features']),
            torch.from_numpy(fit_targets),
            epochs=config['epochs'],
            learning_rate=config['learning_rate'],
            seed=config['seed'],
            scale=config['correction_scale'],
        )
        candidate_training['target_mode'] = config['corrector_target']
        candidate_training['cost_weight'] = float(cost_weight)
        with torch.inference_mode():
            candidate_pilot = apply_corrected_scores(
                candidate_model,
                torch.from_numpy(pilot_record['features']),
                torch.from_numpy(pilot_record['base_scores']),
            )['corrected_score'].numpy()
        candidate_rows = _candidate_rows(
            candidate_pilot,
            pilot_record['predictions'],
            development['y'][masks['pilot']],
            costs,
            route_thresholds,
            budget,
            gate_macs_per_call=len(FEATURE_NAMES),
        )
        candidate_selected, candidate_pairing = (
            select_paired_corrected_candidate(
                selected_base,
                candidate_rows,
                config['paired_accuracy_tolerance'],
            )
        )
        weight_records.append({
            'cost_weight': float(cost_weight),
            'model': candidate_model,
            'training': candidate_training,
            'pilot_corrected': candidate_pilot,
            'candidates': candidate_rows,
            'selected': candidate_selected,
            'pairing': candidate_pairing,
        })

    active_records = [
        record_data for record_data in weight_records
        if record_data['selected'] is not None
    ]
    if active_records:
        chosen = min(
            active_records,
            key=lambda item: (
                -item['selected']['overall_accuracy'],
                item['selected']['mean_total_macs'],
                item['cost_weight'],
            ),
        )
        selected_corrected = chosen['selected']
        pairing = chosen['pairing']
        eefp_active = True
    else:
        chosen = weight_records[0]
        selected_corrected = selected_base
        pairing = chosen['pairing']
        eefp_active = False

    corrector = chosen['model']
    training = chosen['training']
    selected_cost_weight = chosen['cost_weight']
    pilot_corrected = chosen['pilot_corrected']
    corrected_pilot_candidates = chosen['candidates']

    def corrected(record_data):
        return apply_corrected_scores(
            corrector,
            torch.from_numpy(record_data['features']),
            torch.from_numpy(record_data['base_scores']),
        )['corrected_score'].numpy()

    model_select_corrected = corrected(model_select_record)
    cic_corrected = corrected(cic_record)
    if not eefp_active:
        selected_corrected = selected_base

    base_pilot_route = simulate_route(
        pilot_record['base_scores'], pilot_record['predictions'], costs,
        budget, selected_base['threshold'])
    corrected_pilot_route = (
        simulate_route(
            pilot_corrected, pilot_record['predictions'], costs, budget,
            selected_corrected['threshold'],
            gate_macs_per_call=len(FEATURE_NAMES))
        if eefp_active else base_pilot_route
    )
    base_pilot_cic_scores = route_cic_scores(
        pilot_record, base_pilot_route)
    corrected_pilot_cic_scores = route_cic_scores(
        pilot_record, corrected_pilot_route)
    base_cic_thresholds = pilot_candidate_thresholds(
        base_pilot_cic_scores, config['cic_quantiles'])
    corrected_cic_thresholds = pilot_candidate_thresholds(
        corrected_pilot_cic_scores, config['cic_quantiles'])

    cic_labels = development['y'][masks['cic_cal']]
    base_cic_route = simulate_route(
        cic_record['base_scores'], cic_record['predictions'], costs,
        budget, selected_base['threshold'])
    corrected_cic_route = (
        simulate_route(
            cic_corrected, cic_record['predictions'], costs, budget,
            selected_corrected['threshold'],
            gate_macs_per_call=len(FEATURE_NAMES))
        if eefp_active else base_cic_route
    )
    base_cic_scores = route_cic_scores(cic_record, base_cic_route)
    corrected_cic_scores = route_cic_scores(cic_record, corrected_cic_route)
    base_cic = calibrate_cic(
        base_cic_scores,
        (base_cic_route['route_predictions'] != cic_labels).astype(np.int8),
        base_cic_thresholds,
        config['risk'],
        config['delta'],
        config['cic_method'],
    )
    corrected_cic = (
        calibrate_cic(
            corrected_cic_scores,
            (corrected_cic_route['route_predictions'] != cic_labels).astype(np.int8),
            corrected_cic_thresholds,
            config['risk'],
            config['delta'],
            config['cic_method'],
        )
        if eefp_active else base_cic
    )

    select_labels = development['y'][masks['model_select']]
    base_select_route = simulate_route(
        model_select_record['base_scores'], model_select_record['predictions'],
        costs, budget, selected_base['threshold'])
    corrected_select_route = (
        simulate_route(
            model_select_corrected, model_select_record['predictions'],
            costs, budget, selected_corrected['threshold'],
            gate_macs_per_call=len(FEATURE_NAMES))
        if eefp_active else base_select_route
    )
    select_evaluation = {
        'base': summarize_route(base_select_route, select_labels),
        'corrected': summarize_route(corrected_select_route, select_labels),
        'prediction_sets': evaluate_multiexit_sets(
            [dirichlet_probabilities(values.numpy())
             for values in model_select_outputs],
            select_labels,
            qhats),
        'scope': 'Untouched model-select development subject; no CIC gate',
    }

    output.mkdir(parents=True, exist_ok=False)
    checkpoint_path = output / 'corrector.pt'
    torch.save(
        {
            'spec': {
                'exit_count': corrector.spec.exit_count,
                'feature_count': corrector.spec.feature_count,
                'scale': corrector.spec.scale,
            },
            'state_dict': corrector.state_dict(),
        },
        checkpoint_path,
    )
    risk_score_path = None
    if risk_model is not None:
        risk_score_path = output / 'risk_score.pt'
        torch.save(
            {
                'feature_count': risk_model.feature_count,
                'exit_count': risk_model.exit_count,
                'state_dict': risk_model.state_dict(),
            },
            risk_score_path,
        )
    risk_training_public = (
        {
            key: value for key, value in risk_training.items()
            if key != 'epochs'
        }
        if risk_training is not None else None
    )
    thresholds_payload = {
        'roles': metadata['subject_roles'],
        'cp_calibration_role': 'cp_cal',
        'cp_protocol_eligible': True,
        'qhats': qhats.tolist(),
        'route_thresholds_fixed': route_thresholds,
        'base_selected_route_threshold': selected_base['threshold'],
        'corrected_selected_route_threshold': selected_corrected['threshold'],
        'eefp_active': bool(eefp_active),
        'corrected_route_source': 'corrected' if eefp_active else 'base_fallback',
        'paired_selection': pairing,
        'corrector_target': config['corrector_target'],
        'cost_weight': selected_cost_weight,
        'cost_weight_grid': [float(value) for value in weights],
        'cost_weight_selection': [
            {
                'cost_weight': item['cost_weight'],
                'paired_selection': item['pairing'],
                'selected_route_threshold': (
                    None if item['selected'] is None
                    else item['selected']['threshold']),
                'selected_accuracy': (
                    None if item['selected'] is None
                    else item['selected']['overall_accuracy']),
                'selected_mean_total_macs': (
                    None if item['selected'] is None
                    else item['selected']['mean_total_macs']),
            }
            for item in weight_records
        ],
        'terminal_score': config['terminal_score'],
        'risk_score_sha256': (
            sha256(risk_score_path) if risk_score_path is not None else None),
        'risk_training': risk_training_public,
        'budget': {
            'per_sample_macs': budget,
            'mean_total_macs_limit': mean_limit,
        },
        'cic_candidate_thresholds_from_pilot': {
            'base': base_cic_thresholds.tolist(),
            'corrected': corrected_cic_thresholds.tolist(),
        },
        'cic_calibration': {
            'base': base_cic,
            'corrected': corrected_cic,
        },
    }
    thresholds_path = output / 'thresholds.json'
    thresholds_path.write_text(
        json.dumps(thresholds_payload, indent=2), encoding='utf-8')
    frozen_payload = {
        'status': 'FROZEN_BEFORE_TEST',
        'parent_backbone_commit': parent_manifest.get('commit'),
        'parent_backbone_manifest_sha256': sha256(p2_run / 'manifest.json'),
        'qhats': qhats.tolist(),
        'base_route_threshold': selected_base['threshold'],
        'corrected_route_threshold': selected_corrected['threshold'],
        'eefp_active': bool(eefp_active),
        'corrected_route_source': 'corrected' if eefp_active else 'base_fallback',
        'paired_selection': pairing,
        'base_cic_threshold': base_cic['threshold'],
        'corrected_cic_threshold': corrected_cic['threshold'],
        'corrector_sha256': sha256(checkpoint_path),
        'corrector_target': config['corrector_target'],
        'cost_weight': selected_cost_weight,
        'cost_weight_grid': [float(value) for value in weights],
        'terminal_score': config['terminal_score'],
        'risk_score_sha256': (
            sha256(risk_score_path) if risk_score_path is not None else None),
        'thresholds_sha256': sha256(thresholds_path),
        'roles': metadata['subject_roles'],
    }
    frozen_path = output / 'frozen_policy.json'
    frozen_path.write_text(
        json.dumps(frozen_payload, indent=2), encoding='utf-8')
    freeze_sha256 = sha256(frozen_path)

    test_mask = metadata['roles'] == 'test'
    test_data = _load_rows(metadata, test_mask)
    test_outputs = predictions(
        model, torch.from_numpy(test_data['x']), config['batch_size'])
    test_record = build_online_features(
        [values.numpy() for values in test_outputs], qhats, costs, budget)
    test_corrected = corrected(test_record)
    base_test_route = simulate_route(
        test_record['base_scores'], test_record['predictions'], costs,
        budget, selected_base['threshold'])
    corrected_test_route = (
        simulate_route(
            test_corrected, test_record['predictions'], costs, budget,
            selected_corrected['threshold'],
            gate_macs_per_call=len(FEATURE_NAMES))
        if eefp_active else base_test_route
    )
    base_test_cic_scores = route_cic_scores(test_record, base_test_route)
    corrected_test_cic_scores = route_cic_scores(
        test_record, corrected_test_route)
    labels = test_data['y']
    outcomes = {
        'B0': _no_gate_outcome(base_test_route['route_predictions'], labels),
        'B1': _no_gate_outcome(
            corrected_test_route['route_predictions'], labels),
        'B2': selective_outcome(
            base_test_cic_scores,
            base_test_route['route_predictions'],
            labels,
            base_cic['threshold'],
        ),
        'P': selective_outcome(
            corrected_test_cic_scores,
            corrected_test_route['route_predictions'],
            labels,
            corrected_cic['threshold'],
        ),
    }
    test_metrics = {
        'B0': _test_variant(
            base_test_route, labels, outcomes['B0'], costs,
            metadata['manifest']['dataset']),
        'B1': _test_variant(
            corrected_test_route, labels, outcomes['B1'], costs,
            metadata['manifest']['dataset']),
        'B2': _test_variant(
            base_test_route, labels, outcomes['B2'], costs,
            metadata['manifest']['dataset']),
        'P': _test_variant(
            corrected_test_route, labels, outcomes['P'], costs,
            metadata['manifest']['dataset']),
    }
    test_metrics['B2']['cic_null'] = base_cic['null']
    test_metrics['P']['cic_null'] = corrected_cic['null']
    routes_path = output / 'test_routes.npz'
    np.savez_compressed(
        routes_path,
        ids=test_data['ids'],
        subject=test_data['subject'],
        labels=labels,
        base_predictions=base_test_route['route_predictions'],
        corrected_predictions=corrected_test_route['route_predictions'],
        base_scores=base_test_cic_scores,
        corrected_scores=corrected_test_cic_scores,
        base_exits=base_test_route['exits'],
        corrected_exits=corrected_test_route['exits'],
        base_macs=base_test_route['total_macs'],
        corrected_macs=corrected_test_route['total_macs'],
        B0_accepted=outcomes['B0']['accepted'],
        B1_accepted=outcomes['B1']['accepted'],
        B2_accepted=outcomes['B2']['accepted'],
        P_accepted=outcomes['P']['accepted'],
    )
    metrics_path = output / 'metrics.json'
    metrics = {
        'stage': 'M2_EEFP_CIC_FROZEN_SMOKE',
        'dataset': metadata['manifest']['dataset'],
        'method_scope': (
            'TinyHAR-UQ-inspired reconstruction with EEFP-inspired CP-score '
            'correction and CIC single-label gate'),
        'roles': metadata['subject_roles'],
        'data_counts': {
            role: int((development['role'] == role).sum())
            for role in FINAL_ROLES[:-1]
        } | {'test': int(test_mask.sum())},
        'exit_costs_macs': costs.tolist(),
        'budget': {
            'per_sample_macs': budget,
            'mean_total_macs_limit': mean_limit,
        },
        'conformal': conformal,
        'training': {
            key: value for key, value in training.items() if key != 'epochs'
        },
        'corrector_target': config['corrector_target'],
        'cost_weight': selected_cost_weight,
        'cost_weight_grid': [float(value) for value in weights],
        'cost_weight_selection': thresholds_payload['cost_weight_selection'],
        'terminal_score': config['terminal_score'],
        'risk_training': risk_training_public,
        'risk_training_loss_first': (
            risk_training['epochs'][0] if risk_training is not None else None),
        'risk_training_loss_last': (
            risk_training['epochs'][-1] if risk_training is not None else None),
        'training_loss_first': training['epochs'][0],
        'training_loss_last': training['epochs'][-1],
        'pilot': {
            'base_candidates': _public_rows(base_pilot_candidates),
            'corrected_candidates': _public_rows(corrected_pilot_candidates),
            'selected_base': {
                key: value for key, value in selected_base.items()
                if key != 'route'
            },
            'selected_corrected': {
                key: value for key, value in selected_corrected.items()
                if key != 'route'
            },
            'paired_selection': pairing,
            'eefp_active': bool(eefp_active),
            'corrected_route_source': (
                'corrected' if eefp_active else 'base_fallback'),
        },
        'cic_calibration': {
            'base': base_cic,
            'corrected': corrected_cic,
        },
        'model_select': select_evaluation,
        'freeze': {
            'status': 'FROZEN_BEFORE_TEST',
            'sha256': freeze_sha256,
            'test_inputs_loaded_after_freeze': True,
        },
        'test': {
            'single_seed': True,
            'seed': config['seed'],
            'subject_count': len(np.unique(test_data['subject'])),
            'window_count': len(labels),
            'metrics': test_metrics,
        },
        'eefp_active': bool(eefp_active),
        'corrected_route_source': (
            'corrected' if eefp_active else 'base_fallback'),
        'statistical_guarantee_applicable_to_har': False,
        'risk_certificate': False,
        'paper_final_eligible': False,
        'protocol_roles_complete': True,
        'hardware_status': 'NOT_MEASURED',
    }
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding='utf-8')

    artifact_names = [
        'thresholds.json', 'corrector.pt', 'frozen_policy.json',
        'test_routes.npz', 'metrics.json',
    ]
    if risk_score_path is not None:
        artifact_names.insert(2, 'risk_score.pt')
    try:
        revision = subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'], text=True).strip()
        dirty = bool(subprocess.check_output(
            ['git', 'status', '--porcelain'], text=True).strip())
    except (OSError, subprocess.CalledProcessError):
        revision, dirty = None, None
    manifest = {
        'status': 'COMPLETED',
        'stage': 'M2_EEFP_CIC_FROZEN_SMOKE',
        'run_id': run_id,
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'commit': revision,
        'working_tree_dirty': dirty,
        'command': sys.argv,
        'python': platform.python_version(),
        'torch': torch.__version__,
        'numpy': np.__version__,
        'seed': config['seed'],
        'config': config,
        'parent_p2': str(p2_run),
        'parent_commit': parent_manifest.get('commit'),
        'parent_manifest_sha256': sha256(p2_run / 'manifest.json'),
        'prepared_data_sha256': metadata['manifest']['artifact_sha256'],
        'protocol_roles_complete': True,
        'paper_final_eligible': False,
        'final_test_evaluated': True,
        'test_data_used': True,
        'test_inputs_loaded_after_freeze': True,
        'freeze_sha256': freeze_sha256,
        'artifacts': {
            name: sha256(output / name) for name in artifact_names
        },
    }
    (output / 'manifest.json').write_text(
        json.dumps(manifest, indent=2), encoding='utf-8')
    return metrics
