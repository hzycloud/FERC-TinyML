"""Five-seed UCI study for the frozen EEFP-CIC protocol."""
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import statistics
import subprocess

import numpy as np

from .data import sha256
from .experiment import train_experiment
from .m2_experiment import run_m2_protocol
from .m2_verification import verify_m2_run


VARIANTS = ('B0', 'B1', 'B2', 'P')
ACCEPTANCE_KEY = {
    'B0': 'B0_accepted',
    'B1': 'B1_accepted',
    'B2': 'B2_accepted',
    'P': 'P_accepted',
}
PREDICTION_KEY = {
    'B0': 'base_predictions',
    'B1': 'corrected_predictions',
    'B2': 'base_predictions',
    'P': 'corrected_predictions',
}
PREDICTIONS_KEY = PREDICTION_KEY
MACS_KEY = {
    'B0': 'base_macs',
    'B1': 'corrected_macs',
    'B2': 'base_macs',
    'P': 'corrected_macs',
}


def _mean(values):
    values = [float(value) for value in values if value is not None and np.isfinite(value)]
    return float(np.mean(values)) if values else None


def _stdev(values):
    values = [float(value) for value in values if value is not None and np.isfinite(value)]
    return float(np.std(values, ddof=1)) if len(values) > 1 else None


def _load_run(directory):
    directory = Path(directory)
    manifest = json.loads((directory / 'manifest.json').read_text(encoding='utf-8'))
    metrics = json.loads((directory / 'metrics.json').read_text(encoding='utf-8'))
    with np.load(directory / 'test_routes.npz', allow_pickle=False) as data:
        routes = {name: data[name].copy() for name in data.files}
    return manifest, metrics, routes


def _subject_rows(seed, metrics, routes):
    labels = np.asarray(routes['labels'])
    subjects = np.asarray(routes['subject'])
    rows = []
    for subject in sorted(int(value) for value in np.unique(subjects)):
        mask = subjects == subject
        subject_labels = labels[mask]
        for variant in VARIANTS:
            predictions = np.asarray(routes[PREDICTION_KEY[variant]])[mask]
            accepted = np.asarray(routes[ACCEPTANCE_KEY[variant]])[mask].astype(bool)
            macs = np.asarray(routes[MACS_KEY[variant]])[mask]
            errors = predictions != subject_labels
            rows.append({
                'seed': int(seed),
                'subject': subject,
                'variant': variant,
                'windows': int(mask.sum()),
                'accuracy': float((~errors).mean()),
                'acceptance_rate': float(accepted.mean()),
                'accepted_samples': int(accepted.sum()),
                'selective_risk': (
                    float(errors[accepted].mean()) if accepted.any() else None),
                'accepted_errors': int(errors[accepted].sum()),
                'mean_total_macs': float(macs.mean()),
                'mean_accepted_macs': (
                    float(macs[accepted].mean()) if accepted.any() else None),
                'cic_null': (
                    metrics['test']['metrics'][variant].get('cic_null')
                    if variant in ('B2', 'P') else None),
            })
    return rows


def _seed_rows(seed_rows):
    rows = []
    seeds = sorted(set(row['seed'] for row in seed_rows))
    for seed in seeds:
        by_variant = {}
        for variant in VARIANTS:
            group = [
                row for row in seed_rows
                if row['seed'] == seed and row['variant'] == variant
            ]
            windows = sum(row['windows'] for row in group)
            accepted = sum(row['accepted_samples'] for row in group)
            accepted_macs = sum(
                row['mean_accepted_macs'] * row['accepted_samples']
                for row in group if row['accepted_samples'])
            by_variant[variant] = {
                'accuracy': (
                    sum(row['accuracy'] * row['windows'] for row in group)
                    / windows if windows else None),
                'acceptance_rate': (
                    accepted / windows if windows else None),
                'selective_risk': (
                    sum(row['accepted_errors'] for row in group) / accepted
                    if accepted else None),
                'mean_total_macs': (
                    sum(row['mean_total_macs'] * row['windows'] for row in group)
                    / windows if windows else None),
                'mean_accepted_macs': (
                    accepted_macs / accepted if accepted else None),
                'cic_null': next(
                    (row['cic_null'] for row in group
                     if row['cic_null'] is not None), None),
            }
        row = {'seed': seed}
        for variant in VARIANTS:
            source = by_variant[variant]
            for metric in (
                'accuracy', 'acceptance_rate', 'selective_risk',
                'mean_total_macs', 'mean_accepted_macs',
            ):
                row[f'{variant}_{metric}'] = source[metric]
            row[f'{variant}_cic_null'] = source['cic_null']
        for comparison, reference in (('P-B2', 'B2'), ('P-B1', 'B1'), ('P-B0', 'B0')):
            for metric in ('accuracy', 'acceptance_rate', 'selective_risk', 'mean_total_macs'):
                left = by_variant['P'][metric]
                right = by_variant[reference][metric]
                row[f'{comparison}_{metric}'] = (
                    None if left is None or right is None else left - right)
        rows.append(row)
    return rows


def _cluster_bootstrap(effects, metric, clusters, replications, seed):
    rng = np.random.default_rng(seed)
    values_by_cluster = {}
    for row in effects:
        value = row[metric]
        if value is None or not np.isfinite(value):
            continue
        values_by_cluster.setdefault(int(row['subject']), []).append(float(value))
    available = sorted(values_by_cluster)
    if not available:
        return {'mean': None, 'ci_low': None, 'ci_high': None,
                'clusters': 0, 'replications': 0}
    estimates = []
    for _ in range(replications):
        selected = rng.choice(available, size=len(available), replace=True)
        sampled = [
            value for cluster in selected
            for value in values_by_cluster[int(cluster)]
        ]
        if sampled:
            estimates.append(float(np.mean(sampled)))
    return {
        'mean': _mean(
            value for cluster in available for value in values_by_cluster[cluster]),
        'ci_low': float(np.quantile(estimates, .025)),
        'ci_high': float(np.quantile(estimates, .975)),
        'clusters': len(available),
        'replications': len(estimates),
    }


def _variant_summary(seed_rows):
    summary = {}
    for variant in VARIANTS:
        summary[variant] = {}
        for metric in (
            'accuracy', 'acceptance_rate', 'selective_risk',
            'mean_total_macs', 'mean_accepted_macs',
        ):
            key = f'{variant}_{metric}'
            values = [row[key] for row in seed_rows]
            summary[variant][metric] = {
                'mean': _mean(values),
                'std': _stdev(values),
                'min': (
                    min(value for value in values if value is not None)
                    if any(value is not None for value in values) else None),
                'max': (
                    max(value for value in values if value is not None)
                    if any(value is not None for value in values) else None),
            }
        if variant in ('B2', 'P'):
            summary[variant]['null_count'] = sum(
                row[f'{variant}_cic_null'] is True for row in seed_rows)
            summary[variant]['null_rate'] = (
                summary[variant]['null_count'] / len(seed_rows))
    return summary


def aggregate_m3_runs(run_directories, seeds, config, verify=True):
    run_directories = [Path(path) for path in run_directories]
    if len(run_directories) != len(seeds) or len(seeds) != 5:
        raise ValueError('M3 requires exactly five predeclared seeds')
    if len(set(seeds)) != len(seeds):
        raise ValueError('M3 seeds must be unique')
    loaded = []
    subject_rows = []
    for seed, directory in zip(seeds, run_directories):
        if verify:
            verify_m2_run(directory)
        manifest, metrics, routes = _load_run(directory)
        if metrics['test']['seed'] != seed:
            raise ValueError('M2 seed does not match the predeclared study seed')
        loaded.append({
            'seed': seed,
            'directory': str(directory),
            'manifest': manifest,
            'metrics': metrics,
            'routes': routes,
        })
        subject_rows.extend(_subject_rows(seed, metrics, routes))

    subject_sets = [
        tuple(sorted(int(value) for value in np.unique(item['routes']['subject'])))
        for item in loaded
    ]
    if len(set(subject_sets)) != 1:
        raise ValueError('Every M3 seed must use the same test subjects')

    effect_rows = []
    for seed in seeds:
        seed_subjects = sorted(set(
            int(row['subject']) for row in subject_rows if row['seed'] == seed))
        for subject in seed_subjects:
            variants = {
                row['variant']: row
                for row in subject_rows
                if row['seed'] == seed and row['subject'] == subject
            }
            effect = {'seed': seed, 'subject': subject}
            for metric in (
                'accuracy', 'acceptance_rate', 'selective_risk', 'mean_total_macs'):
                left = variants['P'][metric]
                right = variants['B2'][metric]
                effect[f'P-B2_{metric}'] = (
                    None if left is None or right is None else left - right)
            effect_rows.append(effect)
    seed_rows = _seed_rows([
        {
            **row,
            'windows': int(row['windows']),
        }
        for row in subject_rows
    ])
    activation = {
        item['seed']: item['metrics'].get('eefp_active') for item in loaded
    }
    for row in seed_rows:
        row['eefp_active'] = activation[row['seed']]

    bootstrap = {
        metric: _cluster_bootstrap(
            effect_rows,
            f'P-B2_{metric}',
            subject_sets[0],
            int(config['bootstrap_replications']),
            int(config['bootstrap_seed']),
        )
        for metric in (
            'accuracy', 'acceptance_rate', 'selective_risk', 'mean_total_macs')
    }
    min_positive = float(config['min_positive_seed_fraction'])
    max_accuracy_drop = float(config['max_accuracy_drop'])
    direction = {
        'acceptance_positive': sum(
            (row['P-B2_acceptance_rate'] or -math.inf) > 0 for row in seed_rows),
        'risk_negative': sum(
            row['P-B2_selective_risk'] is not None
            and row['P-B2_selective_risk'] < 0 for row in seed_rows),
        'macs_negative': sum(
            (row['P-B2_mean_total_macs'] or math.inf) < 0 for row in seed_rows),
        'accuracy_within_tolerance': sum(
            row['P-B2_accuracy'] is not None
            and row['P-B2_accuracy'] >= -max_accuracy_drop for row in seed_rows),
        'cic_nonnull_both': sum(
            row['B2_cic_null'] is False and row['P_cic_null'] is False
            for row in seed_rows),
    }
    required_positive = math.ceil(min_positive * len(seeds))
    stable = all(value >= required_positive for value in direction.values())
    summary = {
        'status': 'PASS_M3_UCI_STABILITY' if stable else 'FAIL_M3_UCI_STABILITY',
        'dataset': 'uci_har',
        'seeds': [int(seed) for seed in seeds],
        'seed_count': len(seeds),
        'test_subjects': list(subject_sets[0]),
        'paper_final_eligible': False,
        'uci_multiseed_stable': bool(stable),
        'risk_certificate': False,
        'statistical_guarantee_applicable_to_har': False,
        'success_protocol': {
            'required_positive_seeds': required_positive,
            'criteria': {
                'P-B2 acceptance > 0': direction['acceptance_positive'],
                'P-B2 selective risk < 0': direction['risk_negative'],
                'P-B2 mean MACs < 0': direction['macs_negative'],
                f'P-B2 accuracy >= -{max_accuracy_drop}': direction[
                    'accuracy_within_tolerance'],
                'B2 and P CIC non-NULL': direction['cic_nonnull_both'],
            },
        },
        'subject_cluster_bootstrap': bootstrap,
        'variant_summary': _variant_summary(seed_rows),
        'eefp_activation_count': sum(
            row['eefp_active'] is True for row in seed_rows),
        'eefp_fallback_count': sum(
            row['eefp_active'] is False for row in seed_rows),
        'seed_metrics': seed_rows,
        'runs': [
            {
                'seed': item['seed'],
                'directory': item['directory'],
                'source_commit': item['manifest'].get('commit'),
                'working_tree_dirty': item['manifest'].get('working_tree_dirty'),
                'freeze_sha256': item['manifest'].get('freeze_sha256'),
                'test_subjects': int(item['metrics']['test']['subject_count']),
                'test_windows': int(item['metrics']['test']['window_count']),
            }
            for item in loaded
        ],
    }
    return summary, subject_rows, effect_rows


def _write_csv(path, rows):
    path = Path(path)
    rows = list(rows)
    if not rows:
        raise ValueError('Cannot write an empty M3 CSV')
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(
            handle, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path, value):
    with Path(path).open('w', encoding='utf-8', newline='\n') as handle:
        handle.write(json.dumps(value, indent=2) + '\n')


def _write_summary_markdown(path, summary):
    def fmt(value, digits=4):
        return 'NULL' if value is None else f'{value:.{digits}f}'

    lines = [
        '# M3 UCI five-seed summary',
        '',
        f"Status: `{summary['status']}`",
        '',
        '| Seed | P acceptance | P risk | B2 acceptance | B2 risk | ΔMACs | CIC NULL B2/P |',
        '|---:|---:|---:|---:|---:|---:|---|',
    ]
    for row in summary['seed_metrics']:
        lines.append(
            f"| {row['seed']} | {fmt(row['P_acceptance_rate'])} | "
            f"{fmt(row['P_selective_risk'])} | "
            f"{fmt(row['B2_acceptance_rate'])} | "
            f"{fmt(row['B2_selective_risk'])} | "
            f"{fmt(row['P-B2_mean_total_macs'], 2)} | "
            f"{row['B2_cic_null']}/{row['P_cic_null']} |")
    lines.extend((
        '',
        '## Variant means across seeds',
        '',
        '| Variant | Accuracy | Acceptance | Selective risk | '
        'Mean total MACs | CIC NULL rate |',
        '|---|---:|---:|---:|---:|---:|',
    ))
    for variant in VARIANTS:
        values = summary['variant_summary'][variant]
        lines.append(
            f"| {variant} | {fmt(values['accuracy']['mean'])} | "
            f"{fmt(values['acceptance_rate']['mean'])} | "
            f"{fmt(values['selective_risk']['mean'])} | "
            f"{fmt(values['mean_total_macs']['mean'], 2)} | "
            f"{fmt(values.get('null_rate'), 2)} |")
    lines.extend((
        '',
        '## Subject-cluster P-B2 effects',
        '',
        '| Metric | Mean | 95% cluster bootstrap CI |',
        '|---|---:|---:|',
    ))
    for metric, result in summary['subject_cluster_bootstrap'].items():
        lines.append(
            f"| {metric} | {fmt(result['mean'], 6)} | "
            f"[{fmt(result['ci_low'], 6)}, {fmt(result['ci_high'], 6)}] |")
    lines.extend((
        '',
        'HAR windows are dependent. The cluster bootstrap resamples subjects, '
        'not windows, and does not create a finite-sample selective-risk guarantee.',
    ))
    with Path(path).open('w', encoding='utf-8', newline='\n') as handle:
        handle.write('\n'.join(lines) + '\n')


def write_m3_analysis(output, seeds, run_directories, config, run_records,
                      analysis_commit=None, analysis_dirty=None):
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    summary, subject_rows, effect_rows = aggregate_m3_runs(
        run_directories, seeds, config, verify=True)
    output.mkdir(parents=True, exist_ok=False)
    summary_path = output / 'summary.json'
    _write_json(summary_path, summary)
    _write_csv(output / 'seed_metrics.csv', summary['seed_metrics'])
    _write_csv(output / 'subject_metrics.csv', subject_rows)
    _write_csv(output / 'subject_cluster_effects.csv', effect_rows)
    _write_summary_markdown(output / 'summary.md', summary)
    manifest = {
        'status': 'COMPLETED',
        'stage': 'M3_UCI_FIVE_SEED_STABILITY',
        'study_id': output.name,
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'analysis_commit': analysis_commit,
        'analysis_working_tree_dirty': analysis_dirty,
        'seeds': seeds,
        'runs': run_records,
        'summary_status': summary['status'],
        'paper_final_eligible': False,
        'statistical_guarantee_applicable_to_har': False,
        'artifacts': {
            path.name: sha256(path)
            for path in output.iterdir() if path.is_file()
        },
    }
    _write_json(output / 'manifest.json', manifest)
    return summary


def run_m3_study(config, prepared, results_root, output_id,
                 training_config, m2_config):
    seeds = [int(seed) for seed in config['seeds']]
    if len(seeds) != 5 or len(set(seeds)) != 5:
        raise ValueError('M3 requires five unique seeds')
    results_root = Path(results_root).resolve()
    output = results_root / output_id
    if output.exists():
        raise FileExistsError(output)
    m2_directories = []
    run_records = []
    for seed in seeds:
        p2_id = f'{output_id}-p2-s{seed}'
        m2_id = f'{output_id}-m2-s{seed}'
        training = dict(training_config)
        training['prepared'] = str(Path(prepared).resolve())
        training['results'] = str(results_root)
        print(json.dumps({'stage': 'M3_BACKBONE', 'seed': seed, 'run_id': p2_id}),
              flush=True)
        train_experiment(training, seed=seed, run_id=p2_id)
        protocol = dict(m2_config)
        protocol['seed'] = seed
        print(json.dumps({'stage': 'M3_PROTOCOL', 'seed': seed, 'run_id': m2_id}),
              flush=True)
        metrics = run_m2_protocol(
            results_root / p2_id,
            prepared,
            results_root / m2_id,
            protocol,
            m2_id,
        )
        m2_directories.append(results_root / m2_id)
        run_records.append({
            'seed': seed,
            'backbone_run': p2_id,
            'protocol_run': m2_id,
            'paper_final_eligible': metrics['paper_final_eligible'],
        })

    try:
        analysis_commit = subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'], text=True).strip()
        analysis_dirty = bool(subprocess.check_output(
            ['git', 'status', '--porcelain'], text=True).strip())
    except (OSError, subprocess.CalledProcessError):
        analysis_commit, analysis_dirty = None, None
    return write_m3_analysis(
        output,
        seeds,
        m2_directories,
        config,
        run_records,
        analysis_commit=analysis_commit,
        analysis_dirty=analysis_dirty,
    )
