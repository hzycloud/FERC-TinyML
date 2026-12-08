"""Post hoc, same-backbone final-only inference comparison; no fitting."""
import json
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np
import torch

from .data import sha256
from .m2_experiment import _load_rows, _read_protocol_metadata, _verified_completed_run
from .m5_motionsense_verification import verify_m5_motionsense
from .models import load_int8


def final_only_macs(model):
    """Convolution/dense MACs with the two unused early heads removed."""
    return model.cost_profile()[-1] - sum(model.spec['channels'][:-1]) * model.spec['classes']


@torch.inference_mode()
def final_only_outputs(model, x, batch_size=256):
    if batch_size < 1 or not len(x):
        raise ValueError('Need a positive batch size and nonempty inputs')
    model.eval()
    outputs = []
    for batch in x.split(batch_size):
        z = model.quant(batch.unsqueeze(2))
        for stage in model.stages:
            z = stage(z)
        outputs.append(model.heads[-1](z))
    return torch.cat(outputs)


def paired_metrics(full_predictions, rows, routes, full_macs):
    """Fail closed on mispaired test data; accuracy uses every input."""
    for key, route_key in [('ids', 'ids'), ('subject', 'subject'), ('y', 'labels')]:
        if not np.array_equal(rows[key], routes[route_key]):
            raise ValueError(f'Test pairing mismatch: {key}')
    labels = rows['y']
    if len(np.unique(rows['ids'])) != len(labels):
        raise ValueError('Test pairing contains duplicate window ids')
    if full_predictions.shape != labels.shape or not len(labels) or full_macs <= 0:
        raise ValueError('Invalid final-only predictions or cost')
    full_accuracy = float(np.mean(full_predictions == labels))
    result = {'full': {
        'accuracy': full_accuracy, 'acceptance_rate': 1.,
        'selective_risk': 1. - full_accuracy,
        'mean_accounted_macs': int(full_macs),
    }}
    for name, prefix in [('B0', 'base'), ('B1', 'corrected'), ('B2', 'base'), ('P', 'corrected')]:
        prediction = routes[prefix + '_predictions']
        accepted = routes[name + '_accepted'].astype(bool)
        macs = routes[prefix + '_macs']
        if any(a.shape != labels.shape for a in (prediction, accepted, macs)):
            raise ValueError('Invalid paired route shape')
        if not np.isfinite(macs).all() or np.any(macs <= 0):
            raise ValueError('Invalid paired route cost')
        result[name] = {
            'accuracy': float(np.mean(prediction == labels)),
            'acceptance_rate': float(accepted.mean()),
            'selective_risk': float(np.mean(prediction[accepted] != labels[accepted])) if accepted.any() else None,
            'mean_accounted_macs': float(macs.mean()),
        }
    result['P_vs_full'] = {
        'accuracy_difference': result['P']['accuracy'] - full_accuracy,
        'mac_reduction_fraction': 1. - result['P']['mean_accounted_macs'] / full_macs,
    }
    return result


def validate_sources(study, backbone, policy, seed, parent_digest):
    if study['seeds'] != [42, 43, 44, 45, 46]:
        raise ValueError('Seed contract requires 42 through 46')
    if backbone['seed'] != seed or policy['seed'] != seed:
        raise ValueError('Seed pairing mismatch')
    if policy['parent_manifest_sha256'] != parent_digest:
        raise ValueError('Protocol does not use the paired backbone')
    if any(m['commit'] != study['source_commit'] for m in (backbone, policy)):
        raise ValueError('Backbone or policy source differs from frozen study')


def run_final_only_comparison(study, prepared, output, batch_size=256):
    """Evaluate archived, frozen models; never fit, select, or recalibrate."""
    study, prepared, output = map(Path, (study, prepared, output))
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite comparison: {output}')
    if batch_size < 1:
        raise ValueError('batch_size must be positive')
    source_commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    dirty = bool(subprocess.check_output(['git', 'status', '--porcelain'], text=True).strip())
    verification = verify_m5_motionsense(study)
    study_manifest = _verified_completed_run(study)
    input_hashes = {str(study / 'manifest.json'): sha256(study / 'manifest.json')}
    records, prediction_hashes = [], {}
    reference_ids = None
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    output.mkdir(parents=True)
    for record in study_manifest['runs']:
        p2 = study.parent / record['backbone_run']
        m2 = study.parent / record['protocol_run']
        pm, mm = _verified_completed_run(p2), _verified_completed_run(m2)
        validate_sources(study_manifest, pm, mm, record['seed'], sha256(p2 / 'manifest.json'))
        frozen = json.loads((m2 / 'frozen_policy.json').read_text(encoding='utf-8'))
        metadata = _read_protocol_metadata(prepared, frozen['roles'], pm['source_manifest']['subject_split']['train'])
        if metadata['manifest'] != pm['source_manifest']:
            raise ValueError('Prepared data differs from frozen backbone source')
        if mm['prepared_data_sha256'] != metadata['manifest']['artifact_sha256']:
            raise ValueError('Protocol and backbone data differ')
        quantization = json.loads((p2 / 'export/quantization.json').read_text(encoding='utf-8'))
        if quantization['normalization'] != metadata['normalizer']:
            raise ValueError('Export normalization differs from train-only data normalization')
        rows = _load_rows(metadata, metadata['roles'] == 'test')
        if reference_ids is None:
            reference_ids = rows['ids'].copy()
        elif not np.array_equal(reference_ids, rows['ids']):
            raise ValueError('Seeds do not share the same test windows')
        model = load_int8(p2 / 'export')
        outputs = final_only_outputs(model, torch.from_numpy(rows['x']), batch_size)
        full_predictions = outputs.argmax(1).numpy()
        with np.load(m2 / 'test_routes.npz', allow_pickle=False) as routes:
            metrics = paired_metrics(full_predictions, rows, routes, final_only_macs(model))
        path = output / f"predictions-s{record['seed']}.npz"
        np.savez_compressed(path, ids=rows['ids'], subject=rows['subject'], labels=rows['y'],
                            final_predictions=full_predictions, final_evidence=outputs.numpy())
        prediction_hashes[path.name] = sha256(path)
        for directory in (p2, m2):
            input_hashes[str(directory / 'manifest.json')] = sha256(directory / 'manifest.json')
        records.append({'seed': record['seed'], 'windows': len(rows['y']), 'metrics': metrics})
        print(json.dumps(records[-1]), flush=True)
    means = {
        variant: {metric: float(np.mean([r['metrics'][variant][metric] for r in records]))
                  if all(r['metrics'][variant][metric] is not None for r in records) else None
                  for metric in records[0]['metrics'][variant]}
        for variant in ('full', 'B0', 'B1', 'B2', 'P')
    }
    input_hashes[str(prepared / 'windows.npz')] = metadata['manifest']['artifact_sha256']
    input_hashes[str(prepared / 'manifest.json')] = sha256(prepared / 'manifest.json')
    result = {
        'status': 'PASS_FINAL_ONLY_COMPARISON', 'dataset': 'motionsense',
        'scope': 'Post hoc same-backbone final-only inference ablation; weights trained jointly with early exits, no separate single-exit training',
        'source_commit': source_commit, 'working_tree_dirty': dirty,
        'training_and_policy_commit': verification['source_commit'],
        'command': sys.argv, 'batch_size': batch_size, 'threads': 2,
        'python': platform.python_version(), 'torch': torch.__version__, 'numpy': np.__version__,
        'backend': torch.backends.quantized.engine,
        'seeds': [r['seed'] for r in records],
        'test_subjects': frozen['roles']['test'], 'unique_test_windows': len(reference_ids),
        'test_evaluations': sum(r['windows'] for r in records),
        'variant_means': means, 'per_seed': records,
        'P_vs_full': {
            'accuracy_difference': means['P']['accuracy'] - means['full']['accuracy'],
            'mac_reduction_fraction': 1. - means['P']['mean_accounted_macs'] / means['full']['mean_accounted_macs'],
        },
        'cost_scope': 'Analytic convolution/dense MACs plus archived EEFP linear routing MACs; excludes pooling, nonlinear features, terminal-risk scoring, preprocessing and transport. Not latency or energy.',
        'aggregation': 'Arithmetic mean over all five seeds; shared dependent test windows. Baseline all-input error and P accepted-only error concern different subsets.',
        'original_stability_status': verification['study_status'],
        'risk_certificate': False, 'new_fitting_or_selection': False,
        'matched_single_exit_mcu_latency': 'NOT_MEASURED', 'energy': 'NOT_MEASURED',
        'input_sha256': input_hashes, 'prediction_sha256': prediction_hashes,
    }
    summary = output / 'summary.json'
    summary.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    manifest = {'status': 'COMPLETED', 'source_commit': source_commit,
                'working_tree_dirty': dirty,
                'artifacts': {**prediction_hashes, 'summary.json': sha256(summary)}}
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    return result
