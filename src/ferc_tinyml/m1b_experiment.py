"""Development-only M1B EEFP correction of conformal risk scores."""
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
    fit_corrected_score_model,
    future_gain_targets,
    select_route_threshold,
    simulate_route,
    summarize_route,
)
from .experiment import predictions
from .models import load_int8
from .routing import score_auc


DEV_ROLES = ('router_fit', 'model_select', 'cic_cal')


def _verified_completed_run(directory):
    directory = Path(directory)
    manifest = json.loads((directory / 'manifest.json').read_text(encoding='utf-8'))
    if manifest.get('status') != 'COMPLETED':
        raise ValueError(f'Parent run is not complete: {directory}')
    for name, digest in manifest.get('artifacts', {}).items():
        verify_file(directory / name, digest)
    return manifest


def load_m1b_development_data(directory):
    """Load only the development roles and verify subject isolation."""
    directory = Path(directory)
    manifest = json.loads((directory / 'manifest.json').read_text(encoding='utf-8'))
    verify_file(directory / 'windows.npz', manifest['artifact_sha256'])
    with np.load(directory / 'windows.npz', allow_pickle=False) as data:
        roles = data['role'].astype(str)
        subjects = data['subject'].astype(np.int64)
        if not set(DEV_ROLES).issubset(set(roles)):
            raise ValueError('Required development roles are missing')
        for subject in np.unique(subjects):
            if len(set(roles[subjects == subject].tolist())) != 1:
                raise ValueError('Subject leakage across roles')
        selected = np.isin(roles, DEV_ROLES)
        mean = data['mean']
        scale = data['scale']
        if not np.isfinite(mean).all() or not np.isfinite(scale).all() or np.any(scale <= 0):
            raise ValueError('Invalid train-only normalization')
        x = ((data['x'][selected] - mean) / scale).astype(np.float32)
        y = data['y'][selected].astype(np.int64)
        ids = data['ids'][selected].astype(str)
        selected_roles = roles[selected]
        selected_subjects = subjects[selected]
    if not np.isfinite(x).all() or not np.isin(y, np.arange(6)).all():
        raise ValueError('Invalid development data')
    return {
        'x': x,
        'y': y,
        'ids': ids,
        'role': selected_roles,
        'subject': selected_subjects,
        'manifest': manifest,
        'normalizer': {
            'mean': mean.reshape(-1).tolist(),
            'scale': scale.reshape(-1).tolist(),
            'fit_split': 'train',
        },
    }


def _validate_config(config):
    positive_ints = ('epochs', 'batch_size', 'threads', 'seed')
    for key in positive_ints:
        if not isinstance(config.get(key), int) or isinstance(config[key], bool) or config[key] < 1:
            raise ValueError(f'{key} must be a positive integer')
    for key in ('alpha', 'learning_rate', 'correction_scale'):
        if not np.isfinite(config.get(key)) or config[key] <= 0:
            raise ValueError(f'{key} must be positive and finite')
    if not 0 < config['alpha'] < 1:
        raise ValueError('alpha must be in (0, 1)')
    thresholds = np.asarray(config.get('thresholds'), dtype=np.float64)
    if (
        thresholds.ndim != 1
        or not len(thresholds)
        or not np.isfinite(thresholds).all()
        or np.any(thresholds < 0)
        or np.any(thresholds > 1)
        or np.any(np.diff(thresholds) <= 0)
    ):
        raise ValueError(
            'thresholds must be a nonempty strictly increasing sequence in [0, 1]')
    if config.get('per_sample_budget_exit') not in (1, 2):
        raise ValueError('per_sample_budget_exit must be 1 or 2')
    if config.get('mean_cost_exit') not in (0, 1, 2):
        raise ValueError('mean_cost_exit must be 0, 1 or 2')


def _role_mask(data, role):
    mask = data['role'] == role
    if not mask.any():
        raise ValueError(f'Empty development role: {role}')
    return mask


def _subject_split(subjects, role):
    unique = sorted(int(value) for value in np.unique(subjects[role]))
    if len(unique) < 2:
        raise ValueError(f'{role} requires at least two subjects for development split')
    return unique[:-1], [unique[-1]]


def _candidate_rows(scores, predictions_by_exit, labels, costs,
                    thresholds, budget, gate_macs_per_call):
    rows = []
    for threshold in thresholds:
        route = simulate_route(
            scores,
            predictions_by_exit,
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


def _without_routes(rows):
    return [
        {key: value for key, value in row.items() if key != 'route'}
        for row in rows
    ]


def run_m1b_smoke(p2_run, prepared, output, config, run_id='m1b-eefp-cp-smoke'):
    """Train and select an EEFP-inspired corrector without touching test data."""
    _validate_config(config)
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,100}', run_id):
        raise ValueError('Invalid run ID')
    p2_run = Path(p2_run).resolve()
    prepared = Path(prepared).resolve()
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)

    parent_manifest = _verified_completed_run(p2_run)
    data = load_m1b_development_data(prepared)
    if data['manifest'] != parent_manifest['source_manifest']:
        raise ValueError('Prepared data changed since backbone training')
    quant_info = json.loads(
        (p2_run / 'export' / 'quantization.json').read_text(encoding='utf-8'))
    if quant_info['normalization'] != data['normalizer']:
        raise ValueError('Prepared normalization differs from the P2 export')

    torch.set_num_threads(config['threads'])
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(config['seed'])
    model = load_int8(p2_run / 'export').eval()
    costs = np.asarray(model.cost_profile(), dtype=np.int64)
    if costs.shape != (3,) or np.any(np.diff(costs) <= 0):
        raise ValueError('Expected three strictly increasing cumulative exit costs')
    budget = float(costs[config['per_sample_budget_exit']])
    mean_limit = float(costs[config['mean_cost_exit']])

    router_mask = _role_mask(data, 'router_fit')
    select_mask = _role_mask(data, 'model_select')
    cp_mask = _role_mask(data, 'cic_cal')
    tune_subjects, eval_subjects = _subject_split(data['subject'], select_mask)
    cp_fit_subjects, _ = _subject_split(data['subject'], cp_mask)
    tune_mask = select_mask & np.isin(data['subject'], tune_subjects)
    eval_mask = select_mask & np.isin(data['subject'], eval_subjects)
    cp_fit_mask = cp_mask & np.isin(data['subject'], cp_fit_subjects)

    all_x = torch.from_numpy(data['x'])
    fit_outputs = predictions(model, all_x[torch.from_numpy(router_mask)],
                              config['batch_size'])
    cp_outputs = predictions(model, all_x[torch.from_numpy(cp_fit_mask)],
                             config['batch_size'])
    tune_outputs = predictions(model, all_x[torch.from_numpy(tune_mask)],
                               config['batch_size'])
    eval_outputs = predictions(model, all_x[torch.from_numpy(eval_mask)],
                               config['batch_size'])
    cp_probabilities = [
        dirichlet_probabilities(values.numpy()) for values in cp_outputs
    ]
    conformal = fit_multiexit_conformal(
        cp_probabilities,
        data['y'][cp_fit_mask],
        config['alpha'],
        calibration_role='cic_cal',
        development_only=True,
    )
    qhats = np.asarray(
        [row['qhat'] for row in conformal['exits']], dtype=np.float64)

    fit_record = build_online_features(
        [values.numpy() for values in fit_outputs], qhats, costs, budget)
    tune_record = build_online_features(
        [values.numpy() for values in tune_outputs], qhats, costs, budget)
    eval_record = build_online_features(
        [values.numpy() for values in eval_outputs], qhats, costs, budget)
    fit_targets = future_gain_targets(
        fit_record['predictions'], data['y'][router_mask])
    corrector, training = fit_corrected_score_model(
        torch.from_numpy(fit_record['features']),
        torch.from_numpy(fit_targets),
        epochs=config['epochs'],
        learning_rate=config['learning_rate'],
        seed=config['seed'],
        scale=config['correction_scale'],
    )
    tune_corrected = apply_corrected_scores(
        corrector,
        torch.from_numpy(tune_record['features']),
        torch.from_numpy(tune_record['base_scores']),
    )
    eval_corrected = apply_corrected_scores(
        corrector,
        torch.from_numpy(eval_record['features']),
        torch.from_numpy(eval_record['base_scores']),
    )
    tune_corrected_scores = tune_corrected['corrected_score'].numpy()
    eval_corrected_scores = eval_corrected['corrected_score'].numpy()

    thresholds = [float(value) for value in config['thresholds']]
    base_candidates = _candidate_rows(
        tune_record['base_scores'],
        tune_record['predictions'],
        data['y'][tune_mask],
        costs,
        thresholds,
        budget,
        gate_macs_per_call=0,
    )
    corrected_candidates = _candidate_rows(
        tune_corrected_scores,
        tune_record['predictions'],
        data['y'][tune_mask],
        costs,
        thresholds,
        budget,
        gate_macs_per_call=len(FEATURE_NAMES),
    )
    selected_base = select_route_threshold(base_candidates, mean_limit)
    selected_corrected = select_route_threshold(corrected_candidates, mean_limit)
    if selected_base is None or selected_corrected is None:
        raise ValueError('No route threshold satisfies the predeclared mean-cost limit')

    base_eval_route = simulate_route(
        eval_record['base_scores'],
        eval_record['predictions'],
        costs,
        budget,
        selected_base['threshold'],
    )
    corrected_eval_route = simulate_route(
        eval_corrected_scores,
        eval_record['predictions'],
        costs,
        budget,
        selected_corrected['threshold'],
        gate_macs_per_call=len(FEATURE_NAMES),
    )
    eval_labels = data['y'][eval_mask]
    base_eval = summarize_route(base_eval_route, eval_labels)
    corrected_eval = summarize_route(corrected_eval_route, eval_labels)
    eval_set_metrics = evaluate_multiexit_sets(
        [dirichlet_probabilities(values.numpy()) for values in eval_outputs],
        eval_labels,
        qhats,
    )

    eval_targets = future_gain_targets(eval_record['predictions'], eval_labels)
    gain_auc = {
        'base_score': [],
        'gain_probability': [],
        'corrected_score': [],
    }
    gain_probability = eval_corrected['gain_probability'].numpy()
    for exit_index in range(len(eval_outputs) - 1):
        gain_auc['base_score'].append(score_auc(
            eval_record['base_scores'][exit_index],
            eval_targets[exit_index],
        ))
        gain_auc['gain_probability'].append(score_auc(
            gain_probability[exit_index],
            eval_targets[exit_index],
        ))
        gain_auc['corrected_score'].append(score_auc(
            eval_corrected_scores[exit_index],
            eval_targets[exit_index],
        ))

    output.mkdir(parents=True, exist_ok=False)
    thresholds_path = output / 'thresholds.json'
    thresholds_payload = {
        'status': 'DEVELOPMENT_ONLY',
        'alpha': config['alpha'],
        'cp_qhats': qhats.tolist(),
        'cp_fit_subjects': cp_fit_subjects,
        'cp_calibration_role': 'cic_cal-development',
        'cp_protocol_eligible': False,
        'tune_subjects': tune_subjects,
        'evaluation_subjects': eval_subjects,
        'per_sample_budget_macs': budget,
        'mean_total_macs_limit': mean_limit,
        'base_selected_threshold': selected_base['threshold'],
        'corrected_selected_threshold': selected_corrected['threshold'],
    }
    thresholds_path.write_text(
        json.dumps(thresholds_payload, indent=2), encoding='utf-8')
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
    arrays_path = output / 'evaluation_scores.npz'
    np.savez_compressed(
        arrays_path,
        labels=eval_labels,
        ids=data['ids'][eval_mask],
        subject=data['subject'][eval_mask],
        exit_predictions=eval_record['predictions'],
        base_scores=eval_record['base_scores'],
        gain_probability=gain_probability,
        corrected_scores=eval_corrected_scores,
        future_gain_targets=eval_targets,
        base_exits=base_eval_route['exits'],
        corrected_exits=corrected_eval_route['exits'],
    )
    metrics_path = output / 'metrics.json'
    metrics = {
        'stage': 'M1B_EEFP_CP_DEVELOPMENT_SMOKE',
        'method_scope': 'EEFP-inspired corrected conformal score; not original EEFP',
        'development_only': True,
        'final_protocol_eligible': False,
        'final_test_evaluated': False,
        'test_data_used': False,
        'backbone_frozen': True,
        'cic_modified': False,
        'cp_metric_is_prediction_set_coverage': True,
        'risk_certificate': False,
        'hardware_status': 'NOT_MEASURED',
        'data_counts': {
            'corrector_fit': int(router_mask.sum()),
            'threshold_tune': int(tune_mask.sum()),
            'evaluation': int(eval_mask.sum()),
            'cp_fit': int(cp_fit_mask.sum()),
        },
        'subjects': {
            'corrector_fit': sorted(set(data['subject'][router_mask].tolist())),
            'threshold_tune': tune_subjects,
            'evaluation': eval_subjects,
            'cp_fit': cp_fit_subjects,
        },
        'exit_costs_macs': costs.tolist(),
        'budget': {
            'per_sample_macs': budget,
            'mean_total_macs_limit': mean_limit,
        },
        'conformal': conformal,
        'training': {
            key: value for key, value in training.items() if key != 'epochs'
        },
        'training_loss_first': training['epochs'][0],
        'training_loss_last': training['epochs'][-1],
        'candidates': {
            'base': _without_routes(base_candidates),
            'corrected': _without_routes(corrected_candidates),
        },
        'selected': {
            'base': {
                key: value for key, value in selected_base.items()
                if key != 'route'
            },
            'corrected': {
                key: value for key, value in selected_corrected.items()
                if key != 'route'
            },
        },
        'evaluation': {
            'base': base_eval,
            'corrected': corrected_eval,
            'effect_corrected_minus_base': {
                'overall_accuracy': (
                    corrected_eval['overall_accuracy'] -
                    base_eval['overall_accuracy']),
                'mean_total_macs': (
                    corrected_eval['mean_total_macs'] -
                    base_eval['mean_total_macs']),
            },
            'future_gain_auroc_by_exit': gain_auc,
            'prediction_sets': eval_set_metrics,
            'scope': (
                'One held-out development subject; no final-test or '
                'selective-risk claim'),
        },
        'gate_macs_scope': (
            'Linear-corrector multiply-adds only; CP feature construction is '
            'not included'),
    }
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding='utf-8')

    artifact_names = (
        'thresholds.json', 'corrector.pt', 'evaluation_scores.npz',
        'metrics.json',
    )
    try:
        revision = subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'], text=True).strip()
        dirty = bool(subprocess.check_output(
            ['git', 'status', '--porcelain'], text=True).strip())
    except (OSError, subprocess.CalledProcessError):
        revision, dirty = None, None
    manifest = {
        'status': 'COMPLETED',
        'stage': 'M1B_EEFP_CP_DEVELOPMENT_SMOKE',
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
        'prepared_data_sha256': data['manifest']['artifact_sha256'],
        'development_only': True,
        'final_protocol_eligible': False,
        'final_test_evaluated': False,
        'test_data_used': False,
        'artifacts': {
            name: sha256(output / name) for name in artifact_names
        },
    }
    (output / 'manifest.json').write_text(
        json.dumps(manifest, indent=2), encoding='utf-8')
    return metrics
