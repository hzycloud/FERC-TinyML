"""Five-class external comparison over frozen M5 backbones and subject roles."""
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np
import torch
from torch import nn

from .data import sha256
from .experiment import predictions
from .external_baselines import (
    branchynet_route,
    fit_last_layer_laplace,
    fit_selectivenet_style,
    laplace_scores,
    selective_scores,
    sgr_threshold,
)
from .external_sources import EXTERNAL_METHODS
from .m2_experiment import (
    _load_rows,
    _read_protocol_metadata,
    _verified_completed_run,
)
from .m5_motionsense_verification import verify_m5_motionsense
from .models import evidence_stats, load_int8


METHODS = (
    'branchynet',
    'selectivenet_adaptation',
    'laplace_redux_adaptation',
    'eefp_correction',
    'sgr',
)


def load_terminal_linear_weights(export_directory):
    """Dequantize the exported final linear layer for a float Laplace wrapper."""
    export_directory = Path(export_directory)
    info = json.loads(
        (export_directory / 'quantization.json').read_text(encoding='utf-8'))
    layer = info['layers']['head_2']
    with np.load(export_directory / 'weights.npz', allow_pickle=False) as data:
        quantized = data['head_2_int8'].astype(np.float64)
        biases = data['head_2_bias_fp32'].astype(np.float64)
    scales = np.asarray(layer['scales'], dtype=np.float64)
    zeros = np.asarray(layer['zero_points'], dtype=np.float64)
    if scales.shape != (quantized.shape[0],) or zeros.shape != scales.shape:
        raise ValueError('Exported final-layer quantization metadata is invalid')
    weights = (quantized - zeros[:, None]) * scales[:, None]
    return weights, biases


@torch.inference_mode()
def external_outputs(model, x, batch_size):
    """Return all evidence outputs and pooled penultimate terminal features."""
    if batch_size < 1 or not len(x):
        raise ValueError('Need a positive batch size and nonempty inputs')
    model.eval()
    collected = [[] for _ in range(len(model.stages))]
    feature_parts = []
    for batch in x.split(batch_size):
        z = model.quant(batch.unsqueeze(2))
        for exit_index, (stage, head) in enumerate(
                zip(model.stages, model.heads)):
            z = stage(z)
            modules = [_head_child(head, index) for index in range(5)]
            pooled = modules[0](z)
            features = modules[1](pooled)
            evidence = modules[2](features)
            relu = modules[3]
            is_identity = (
                isinstance(relu, nn.Identity)
                or getattr(relu, 'original_name', None) == 'Identity')
            if not is_identity:
                evidence = relu(evidence)
            evidence = modules[4](evidence)
            collected[exit_index].append(evidence)
            if exit_index == len(model.stages) - 1:
                feature_parts.append(features.dequantize())
    return (
        [torch.cat(parts) for parts in collected],
        torch.cat(feature_parts),
    )


def _head_child(head, index):
    try:
        return head[index]
    except (NotImplementedError, TypeError):
        return getattr(head, str(index))


def _record(outputs, terminal_features, rows, model):
    evidence = np.stack([values.numpy() for values in outputs])
    probabilities = np.stack([
        evidence_stats(values)['probabilities'].numpy()
        for values in outputs
    ])
    return {
        'labels': rows['y'],
        'evidence': evidence,
        'probabilities': probabilities,
        'predictions': probabilities.argmax(axis=2),
        'terminal_features': terminal_features.numpy(),
        'costs': np.asarray(model.cost_profile(), dtype=np.int64),
        'ids': rows['ids'],
        'subjects': rows['subject'],
    }


def _select_branchynet(record, thresholds, mean_cost_limit):
    candidates = []
    for threshold in thresholds:
        route = branchynet_route(
            record['probabilities'],
            record['costs'],
            np.concatenate((np.full(len(record['costs']) - 1, threshold), [1.])),
        )
        accuracy = float((
            route['predictions'] == record['labels']).mean())
        mean_cost = float(route['backbone_macs'].mean())
        candidates.append({
            'threshold': float(threshold),
            'accuracy': accuracy,
            'mean_total_macs': mean_cost,
        })
    feasible = [row for row in candidates if row['mean_total_macs'] <= mean_cost_limit]
    if not feasible:
        raise ValueError('BranchyNet entropy grid has no feasible mean-cost policy')
    selected = min(
        feasible, key=lambda row: (
            -row['accuracy'], row['mean_total_macs'], row['threshold']))
    return selected, candidates


def _coverage_threshold(scores, coverage):
    scores = np.asarray(scores, dtype=np.float64)
    if not np.isfinite(coverage) or not 0 < coverage <= 1:
        raise ValueError('coverage must be in (0,1]')
    return float(np.quantile(scores, coverage, method='higher'))


def fit_external_policy(router_fit, model_select, config,
                        terminal_weights=None, terminal_biases=None):
    """Fit heads and freeze all non-EEFP choices on development roles only."""
    if not isinstance(config, dict):
        raise ValueError('config must be a mapping')
    required = {
        'seed', 'selective_coverage', 'laplace_coverage', 'sgr_risk',
        'cic_delta', 'head_epochs', 'learning_rate',
        'entropy_thresholds', 'mean_cost_limit',
    }
    missing = required - set(config)
    if missing:
        raise ValueError(f'Missing external-comparison config: {sorted(missing)}')
    terminal_features = router_fit['terminal_features']
    terminal_predictions = router_fit['predictions'][-1]
    correctness = (
        terminal_predictions == router_fit['labels']).astype(np.int64)
    selective_model, selective_report = fit_selectivenet_style(
        terminal_features,
        correctness,
        coverage=config['selective_coverage'],
        epochs=config['head_epochs'],
        learning_rate=config['learning_rate'],
        seed=config['seed'],
    )
    laplace_posterior, laplace_report = fit_last_layer_laplace(
        terminal_features,
        router_fit['labels'],
        epochs=config['head_epochs'],
        prior_precision=config.get('laplace_prior_precision', .1),
        seed=config['seed'],
        base_weights=terminal_weights,
        base_biases=terminal_biases,
    )
    model_select_features = model_select['terminal_features']
    selective = selective_scores(selective_model, model_select_features)
    _, laplace_u = laplace_scores(
        laplace_posterior, model_select_features, samples=32)
    branch_selected, branch_candidates = _select_branchynet(
        model_select,
        [float(value) for value in config['entropy_thresholds']],
        float(config['mean_cost_limit']),
    )
    terminal_confidence = model_select['probabilities'][-1].max(axis=1)
    sgr = sgr_threshold(
        terminal_confidence,
        (model_select['predictions'][-1] == model_select['labels']).astype(
            np.int64),
        risk=config['sgr_risk'],
        delta=config['cic_delta'],
    )
    policy = {
        'status': 'FROZEN_BEFORE_TEST',
        'test_accessed': False,
        'data_roles_used': ['router_fit', 'model_select'],
        'seed': int(config['seed']),
        'methods': {
            'branchynet': {
                **branch_selected,
                'candidates': branch_candidates,
                'method_class': 'heuristic_early_exit',
                'accept_all_native_outputs': True,
                'adaptation': True,
            },
            'selectivenet_adaptation': {
                'score_threshold': _coverage_threshold(
                    selective, config['selective_coverage']),
                'coverage_target': float(config['selective_coverage']),
                'training': selective_report,
                'adaptation': True,
            },
            'laplace_redux_adaptation': {
                'score_threshold': _coverage_threshold(
                    laplace_u, config['laplace_coverage']),
                'coverage_target': float(config['laplace_coverage']),
                'training': laplace_report,
                'adaptation': True,
            },
            'eefp_correction': {
                'source': 'archived M2 corrected route',
                'adaptation': True,
            },
            'sgr': {
                'confidence_threshold': sgr['confidence_threshold'],
                'score_threshold': sgr['score_threshold'],
                'null': sgr['null'],
                'risk': sgr['risk'],
                'delta': sgr['delta'],
                'adaptation': False,
            },
        },
    }
    return {
        'public': policy,
        'selective_model': selective_model,
        'laplace_posterior': laplace_posterior,
    }


def summarize_external_outcome(labels, predictions, accepted, exits, costs,
                               null):
    labels = np.asarray(labels)
    predictions = np.asarray(predictions)
    accepted = np.asarray(accepted).astype(bool)
    exits = np.asarray(exits, dtype=np.int64)
    costs = np.asarray(costs, dtype=np.float64)
    n = len(labels)
    if (
        n == 0
        or predictions.shape != (n,)
        or accepted.shape != (n,)
        or exits.shape != (n,)
        or not np.issubdtype(labels.dtype, np.integer)
        or not np.issubdtype(predictions.dtype, np.integer)
    ):
        raise ValueError('External outcome arrays must align')
    if np.any(exits < 0):
        raise ValueError('Exit indices must be nonnegative')
    if costs.ndim == 1 and len(costs) != n:
        if np.any(exits >= len(costs)):
            raise ValueError('Exit index outside profile')
        per_sample = costs[exits]
    elif costs.shape == (n,):
        per_sample = costs
    else:
        raise ValueError('Costs must be a profile or one cost per sample')
    errors = predictions != labels
    if null and accepted.any():
        raise ValueError('NULL policy cannot accept')
    return {
        'accuracy': float((~errors).mean()),
        'acceptance_rate': float(accepted.mean()),
        'accepted_samples': int(accepted.sum()),
        'selective_risk': (
            float(errors[accepted].mean()) if accepted.any() else None),
        'null': bool(null),
        'exit_counts': np.bincount(
            exits, minlength=max(1, int(exits.max()) + 1)).tolist(),
        'mean_total_macs': float(per_sample.mean()),
        'mean_accepted_macs': (
            float(per_sample[accepted].mean()) if accepted.any() else None),
    }


def apply_external_policy(record, fitted, eefp_routes):
    public = fitted['public']
    methods = public['methods']
    branch = branchynet_route(
        record['probabilities'],
        record['costs'],
        np.concatenate((
            np.full(len(record['costs']) - 1, methods['branchynet']['threshold']),
            [1.],
        )),
    )
    outcomes = {
        'branchynet': summarize_external_outcome(
            record['labels'], branch['predictions'],
            np.ones(len(record['labels']), dtype=bool),
            branch['exits'], branch['backbone_macs'], False),
    }
    final_features = record['terminal_features']
    selective = selective_scores(fitted['selective_model'], final_features)
    selective_threshold = methods[
        'selectivenet_adaptation']['score_threshold']
    outcomes['selectivenet_adaptation'] = summarize_external_outcome(
        record['labels'], record['predictions'][-1],
        selective <= selective_threshold,
        np.full(len(record['labels']), 2), record['costs'], False)

    laplace_prediction, laplace_u = laplace_scores(
        fitted['laplace_posterior'], final_features, samples=32)
    laplace_threshold = methods[
        'laplace_redux_adaptation']['score_threshold']
    outcomes['laplace_redux_adaptation'] = summarize_external_outcome(
        record['labels'], laplace_prediction,
        laplace_u <= laplace_threshold,
        np.full(len(record['labels']), 2), record['costs'], False)

    confidence = record['probabilities'][-1].max(axis=1)
    sgr_confidence = methods['sgr']['confidence_threshold']
    sgr_null = sgr_confidence is None
    accepted_sgr = (
        np.zeros(len(record['labels']), dtype=bool)
        if sgr_null else confidence >= sgr_confidence)
    outcomes['sgr'] = summarize_external_outcome(
        record['labels'], record['predictions'][-1], accepted_sgr,
        np.full(len(record['labels']), 2), record['costs'], sgr_null)

    if not np.array_equal(record['ids'], eefp_routes['ids']):
        raise ValueError('EEFP route IDs do not match external test rows')
    outcomes['eefp_correction'] = summarize_external_outcome(
        record['labels'], eefp_routes['corrected_predictions'],
        np.ones(len(record['labels']), dtype=bool),
        eefp_routes['corrected_exits'].astype(np.int64),
        eefp_routes['corrected_macs'], False)
    arrays = {
        'ids': record['ids'],
        'subjects': record['subjects'],
        'labels': record['labels'],
        'branchnet_exits': branch['exits'],
        'branchynet_predictions': branch['predictions'],
        'selective_scores': selective,
        'selective_predictions': record['predictions'][-1],
        'selective_accepted': selective <= selective_threshold,
        'laplace_scores': laplace_u,
        'laplace_predictions': laplace_prediction,
        'laplace_accepted': laplace_u <= laplace_threshold,
        'sgr_scores': 1. - confidence,
        'sgr_accepted': accepted_sgr,
        'eefp_predictions': eefp_routes['corrected_predictions'],
        'eefp_accepted': np.ones(len(record['labels']), dtype=bool),
    }
    return outcomes, arrays


def _write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')


def _write_csv(path, rows):
    with Path(path).open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(
            handle, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def _summary_markdown(rows, source_commit):
    lines = [
        '# Five-class MotionSense external comparison',
        '',
        f'Source commit: `{source_commit}`',
        '',
        '| Method | Class | Accuracy | Acceptance | Selective risk | Mean MACs |',
        '|---|---|---:|---:|---:|---:|',
    ]
    classes = {row['id']: row['class'] for row in EXTERNAL_METHODS}
    for method in METHODS:
        group = [row for row in rows if row['method'] == method]
        risk_values = [
            row['selective_risk'] for row in group
            if row['selective_risk'] is not None]
        lines.append(
            f"| {method} | {classes[method]} | "
            f"{np.mean([row['accuracy'] for row in group]):.4f} | "
            f"{np.mean([row['acceptance_rate'] for row in group]):.4f} | "
            f"{np.mean(risk_values):.4f} | "
            f"{np.mean([row['mean_total_macs'] for row in group]):.2f} |")
    lines.extend((
        '',
        'All methods use the frozen M5 test subjects and INT8 backbones. '
        'HAR windows are dependent; these are empirical comparisons without '
        'an automatic IID certificate. Device time and energy are NOT_MEASURED.',
    ))
    return '\n'.join(lines) + '\n'


def verify_external_output(directory):
    """Verify hashes, five classes and complete seed-method coverage."""
    directory = Path(directory)
    manifest = json.loads(
        (directory / 'manifest.json').read_text(encoding='utf-8'))
    if (
        manifest.get('status') != 'COMPLETED'
        or manifest.get('stage') != 'EXTERNAL_BASELINE_COMPARISON'
    ):
        raise ValueError('External comparison manifest is incomplete')
    for name, expected in manifest.get('artifacts', {}).items():
        if sha256(directory / name) != expected:
            raise ValueError(f'SHA256 mismatch: {name}')
    summary = json.loads(
        (directory / 'summary.json').read_text(encoding='utf-8'))
    if summary.get('status') != 'PASS_EXTERNAL_FIVE_CLASS_COMPARISON':
        raise ValueError('External comparison did not pass its structural gate')
    if set(summary.get('methods', [])) != set(METHODS):
        raise ValueError('External comparison method roster changed')
    pairs = {
        (int(row['seed']), row['method'])
        for row in summary.get('per_seed', [])
    }
    expected = {(seed, method) for seed in range(42, 47) for method in METHODS}
    if pairs != expected:
        raise ValueError('External comparison lacks complete seed-method coverage')
    classes = {row['class'] for row in summary['per_seed']}
    if len(classes) != 5 or summary.get('method_classes_executed') != 5:
        raise ValueError('External comparison did not execute five classes')
    return {
        'status': 'PASS_EXTERNAL_OUTPUT_VERIFICATION',
        'method_classes': len(classes),
        'seed_method_rows': len(summary['per_seed']),
        'artifacts': len(manifest['artifacts']),
        'source_commit': summary.get('source_commit'),
    }


def run_external_comparison(config, study, prepared, output):
    study, prepared, output = map(Path, (study, prepared, output))
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite external comparison: {output}')
    verification = verify_m5_motionsense(study)
    study_manifest = _verified_completed_run(study)
    if config.get('seeds') != [42, 43, 44, 45, 46]:
        raise ValueError('External comparison requires seeds 42 through 46')
    source_commit = subprocess.check_output(
        ['git', 'rev-parse', 'HEAD'], text=True).strip()
    dirty = bool(subprocess.check_output(
        ['git', 'status', '--porcelain'], text=True).strip())
    output.mkdir(parents=True)
    torch.set_num_threads(int(config.get('threads', 2)))
    torch.use_deterministic_algorithms(True)
    records, array_hashes, policy_hashes = [], {}, {}
    reference_study_ids = None
    for run in study_manifest['runs']:
        seed = int(run['seed'])
        p2 = study.parent / run['backbone_run']
        m2 = study.parent / run['protocol_run']
        p2_manifest = _verified_completed_run(p2)
        _verified_completed_run(m2)
        frozen = json.loads(
            (m2 / 'frozen_policy.json').read_text(encoding='utf-8'))
        metadata = _read_protocol_metadata(
            prepared, frozen['roles'],
            p2_manifest['source_manifest']['subject_split']['train'])
        model = load_int8(p2 / 'export')
        role_records = {}
        for role in ('router_fit', 'model_select', 'cic_cal', 'test'):
            rows = _load_rows(metadata, metadata['roles'] == role)
            outputs, features = external_outputs(
                model, torch.from_numpy(rows['x']), int(config['batch_size']))
            role_records[role] = _record(outputs, features, rows, model)
        fitted = fit_external_policy(
            role_records['router_fit'],
            role_records['model_select'],
            config | {'seed': seed},
            *load_terminal_linear_weights(p2 / 'export'),
        )
        public_policy = fitted['public']
        public_policy.update({
            'parent_backbone_manifest_sha256': sha256(p2 / 'manifest.json'),
            'parent_protocol_manifest_sha256': sha256(m2 / 'manifest.json'),
            'source_commit': source_commit,
        })
        policy_path = output / f'policy-s{seed}.json'
        _write_json(policy_path, public_policy)
        torch.save({
            'selective_state_dict': fitted['selective_model'].state_dict(),
            'laplace_posterior': fitted['laplace_posterior'],
        }, output / f'heads-s{seed}.pt')
        policy_hashes[policy_path.name] = sha256(policy_path)
        policy_hashes[f'heads-s{seed}.pt'] = sha256(
            output / f'heads-s{seed}.pt')

        test = role_records['test']
        with np.load(m2 / 'test_routes.npz', allow_pickle=False) as archive:
            eefp = {name: archive[name].copy() for name in archive.files}
        if reference_study_ids is None:
            reference_study_ids = test['ids'].copy()
        elif not np.array_equal(reference_study_ids, test['ids']):
            raise ValueError('Seeds do not share the same test windows')
        outcomes, arrays = apply_external_policy(test, fitted, eefp)
        path = output / f'predictions-s{seed}.npz'
        np.savez_compressed(path, **arrays)
        array_hashes[path.name] = sha256(path)
        for method in METHODS:
            records.append({
                'seed': seed,
                'method': method,
                'class': next(
                    row['class'] for row in EXTERNAL_METHODS
                    if row['id'] == method),
                **outcomes[method],
            })
        print(json.dumps({'seed': seed, 'methods': METHODS}), flush=True)
    means = {}
    for method in METHODS:
        group = [row for row in records if row['method'] == method]
        risk = [
            row['selective_risk'] for row in group
            if row['selective_risk'] is not None]
        means[method] = {
            'accuracy': float(np.mean([row['accuracy'] for row in group])),
            'acceptance_rate': float(np.mean(
                [row['acceptance_rate'] for row in group])),
            'selective_risk_mean_nonnull': (
                float(np.mean(risk)) if risk else None),
            'mean_total_macs': float(np.mean(
                [row['mean_total_macs'] for row in group])),
            'null_seed_count': sum(row['null'] for row in group),
        }
    summary = {
        'status': 'PASS_EXTERNAL_FIVE_CLASS_COMPARISON',
        'stage': 'EXTERNAL_BASELINE_COMPARISON',
        'dataset': 'motionsense',
        'source_commit': source_commit,
        'working_tree_dirty': dirty,
        'seeds': [int(row['seed']) for row in study_manifest['runs']],
        'test_windows_per_seed': len(reference_study_ids),
        'independent_confirmatory_test': False,
        'already_inspected_test_extension': True,
        'risk_certificate_applicable_to_har': False,
        'hardware_status': 'NOT_MEASURED',
        'energy': 'NOT_MEASURED',
        'method_classes_executed': len({row['class'] for row in records}),
        'methods': list(METHODS),
        'variant_means': means,
        'per_seed': records,
        'method_metadata': list(EXTERNAL_METHODS),
        'm5_verification': verification,
        'policy_sha256': policy_hashes,
        'prediction_sha256': array_hashes,
    }
    _write_json(output / 'summary.json', summary)
    _write_csv(output / 'summary.csv', records)
    (output / 'summary.md').write_text(
        _summary_markdown(records, source_commit), encoding='utf-8')
    artifacts = {
        **policy_hashes,
        **array_hashes,
        'summary.json': sha256(output / 'summary.json'),
        'summary.csv': sha256(output / 'summary.csv'),
        'summary.md': sha256(output / 'summary.md'),
    }
    _write_json(output / 'manifest.json', {
        'status': 'COMPLETED',
        'stage': 'EXTERNAL_BASELINE_COMPARISON',
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'source_commit': source_commit,
        'working_tree_dirty': dirty,
        'python': platform.python_version(),
        'torch': torch.__version__,
        'numpy': np.__version__,
        'seeds': summary['seeds'],
        'command': sys.argv,
        'exit_code': 0,
        'test_accessed_after_policy_freeze': True,
        'artifacts': artifacts,
    })
    return summary
