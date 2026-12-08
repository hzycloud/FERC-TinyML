"""Development-only M1A conformal calibration smoke on the sealed P2 model."""
from datetime import datetime, timezone
import json
import platform
from pathlib import Path
import re
import subprocess
import sys

import numpy as np

from .conformal import (
    dirichlet_probabilities,
    evaluate_multiexit_sets,
    fit_multiexit_conformal,
    prediction_sets,
)
from .data import sha256, verify_file


def _verified_completed_run(directory):
    directory = Path(directory)
    manifest = json.loads((directory / 'manifest.json').read_text(encoding='utf-8'))
    if manifest.get('status') != 'COMPLETED':
        raise ValueError(f'Parent run is not complete: {directory}')
    for name, digest in manifest.get('artifacts', {}).items():
        verify_file(directory / name, digest)
    return manifest


def split_development_subjects(subjects):
    """Hold out the final deterministic subset of complete development subjects."""
    values = np.asarray(subjects, dtype=np.int64)
    if values.ndim != 1 or not len(values):
        raise ValueError('Subjects must be a nonempty vector')
    unique = np.unique(values)
    if len(unique) < 2:
        raise ValueError('Development conformal split needs at least two subjects')
    evaluation_count = max(1, min(len(unique) - 1, round(len(unique) * .25)))
    evaluation_subjects = set(unique[-evaluation_count:].tolist())
    evaluation = np.array(
        [subject in evaluation_subjects for subject in values], dtype=bool)
    return ~evaluation, evaluation


def _validate_alphas(alphas):
    values = [float(value) for value in alphas]
    if not values or any(not np.isfinite(value) or not 0 < value < 1
                         for value in values):
        raise ValueError('alpha values must be finite and in (0, 1)')
    if len(set(values)) != len(values):
        raise ValueError('alpha values must be unique')
    return sorted(values, reverse=True)


def run_m1a_smoke(p2_run, prepared, output, alphas, batch_size, threads,
                  run_id='m1a-cp-smoke'):
    """Fit and evaluate development-only split conformal sets per exit."""
    alphas = _validate_alphas(alphas)
    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1:
        raise ValueError('batch_size must be a positive integer')
    if not isinstance(threads, int) or isinstance(threads, bool) or threads < 1:
        raise ValueError('threads must be a positive integer')
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,100}', run_id):
        raise ValueError('Invalid run ID')

    import torch

    from .calibration_experiment import load_calibration_data
    from .experiment import predictions
    from .models import load_int8

    p2_run = Path(p2_run).resolve()
    prepared = Path(prepared).resolve()
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    parent_manifest = _verified_completed_run(p2_run)
    data = load_calibration_data(prepared)
    if data['manifest'] != parent_manifest['source_manifest']:
        raise ValueError('Prepared data changed since P2 training')
    quant_info = json.loads(
        (p2_run / 'export' / 'quantization.json').read_text(encoding='utf-8'))
    if quant_info['normalization'] != data['normalizer']:
        raise ValueError('Prepared normalization differs from the P2 export')
    fit_mask, evaluation_mask = split_development_subjects(data['subject'])

    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    model = load_int8(p2_run / 'export').eval()
    evidence = predictions(
        model, torch.from_numpy(data['x']), batch_size)
    probabilities = [dirichlet_probabilities(values.numpy())
                     for values in evidence]

    fits = {}
    evaluations = {}
    sets_arrays = {
        'labels': data['y'][evaluation_mask],
        'ids': data['ids'][evaluation_mask],
        'subject': data['subject'][evaluation_mask],
    }
    for alpha in alphas:
        fitted = fit_multiexit_conformal(
            [values[fit_mask] for values in probabilities],
            data['y'][fit_mask],
            alpha,
            calibration_role='cic_cal',
            development_only=True,
        )
        qhats = [row['qhat'] for row in fitted['exits']]
        evaluated = evaluate_multiexit_sets(
            [values[evaluation_mask] for values in probabilities],
            data['y'][evaluation_mask],
            qhats,
        )
        key = f'{alpha:.2f}'
        fits[key] = fitted
        evaluations[key] = evaluated
        sets_arrays[f'qhat_{key}'] = np.asarray(qhats, dtype=np.float64)
        for exit_index, values in enumerate(probabilities):
            sets_arrays[f'set_{key}_exit_{exit_index}'] = prediction_sets(
                values[evaluation_mask], qhats[exit_index])

    output.mkdir(parents=True, exist_ok=False)
    thresholds_path = output / 'conformal_thresholds.json'
    thresholds = {
        'method': 'split_conformal_prediction_sets',
        'calibration_role': 'cic_cal-development',
        'development_only': True,
        'protocol_eligible': False,
        'exchangeability_required': True,
        'coverage_metric': 'prediction_set_coverage',
        'cic_selective_risk_equivalent': False,
        'fits': fits,
    }
    thresholds_path.write_text(
        json.dumps(thresholds, indent=2), encoding='utf-8')
    metrics_path = output / 'metrics.json'
    metrics = {
        'stage': 'M1A_DEVELOPMENT_CP_SMOKE',
        'model': 'TinyHAR-UQ-inspired INT8 reconstruction',
        'calibration_role': 'cic_cal-development',
        'fit_subjects': sorted(
            int(value) for value in np.unique(data['subject'][fit_mask])),
        'evaluation_subjects': sorted(
            int(value) for value in np.unique(data['subject'][evaluation_mask])),
        'fit_samples': int(fit_mask.sum()),
        'evaluation_samples': int(evaluation_mask.sum()),
        'final_protocol_eligible': False,
        'final_test_evaluated': False,
        'test_data_used': False,
        'route_modified': False,
        'cic_modified': False,
        'evaluations': evaluations,
        'hardware_status': 'NOT_MEASURED',
    }
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding='utf-8')
    sets_path = output / 'prediction_sets.npz'
    np.savez_compressed(sets_path, **sets_arrays)
    artifact_names = ('conformal_thresholds.json', 'metrics.json', 'prediction_sets.npz')
    try:
        revision = subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'], text=True).strip()
        dirty = bool(subprocess.check_output(
            ['git', 'status', '--porcelain'], text=True).strip())
    except (OSError, subprocess.CalledProcessError):
        revision, dirty = None, None
    manifest = {
        'status': 'COMPLETED',
        'stage': 'M1A_DEVELOPMENT_CP_SMOKE',
        'run_id': run_id,
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'commit': revision,
        'working_tree_dirty': dirty,
        'command': sys.argv,
        'python': platform.python_version(),
        'torch': torch.__version__,
        'numpy': np.__version__,
        'parent_p2': str(p2_run),
        'parent_commit': parent_manifest.get('commit'),
        'parent_manifest_sha256': sha256(p2_run / 'manifest.json'),
        'prepared_data_sha256': data['manifest']['artifact_sha256'],
        'alphas': alphas,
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
