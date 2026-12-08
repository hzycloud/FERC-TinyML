"""Run one five-seed additional-dataset confirmation through the frozen protocol."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess

import yaml

from ferc_tinyml.data import sha256
from ferc_tinyml.experiment import train_experiment
from ferc_tinyml.m2_experiment import run_m2_protocol
from ferc_tinyml.m3_experiment import aggregate_m3_runs, _write_csv, _write_json


def _summary_markdown(summary):
    def fmt(value, digits=4):
        return 'NULL' if value is None else f'{value:.{digits}f}'

    lines = [
        f"# {summary['dataset']} five-seed study",
        '',
        f"Status: `{summary['status']}`",
        '',
        '| Seed | EEFP active | B2 accept | B2 risk | P accept | '
        'P risk | P-B2 MACs | CIC NULL B2/P |',
        '|---:|---|---:|---:|---:|---:|---:|---|',
    ]
    for row in summary['seed_metrics']:
        lines.append(
            f"| {row['seed']} | {row['eefp_active']} | "
            f"{fmt(row['B2_acceptance_rate'])} | "
            f"{fmt(row['B2_selective_risk'])} | "
            f"{fmt(row['P_acceptance_rate'])} | "
            f"{fmt(row['P_selective_risk'])} | "
            f"{fmt(row['P-B2_mean_total_macs'], 2)} | "
            f"{row['B2_cic_null']}/{row['P_cic_null']} |")
    lines.extend((
        '',
        '## Variant means',
        '',
        '| Variant | Accuracy | Acceptance | Selective risk | '
        'Mean total MACs | CIC NULL rate |',
        '|---|---:|---:|---:|---:|---:|',
    ))
    for variant in ('B0', 'B1', 'B2', 'P'):
        values = summary['variant_summary'][variant]
        lines.append(
            f"| {variant} | {fmt(values['accuracy']['mean'])} | "
            f"{fmt(values['acceptance_rate']['mean'])} | "
            f"{fmt(values['selective_risk']['mean'])} | "
            f"{fmt(values['mean_total_macs']['mean'], 2)} | "
            f"{fmt(values.get('null_rate'), 2)} |")
    lines.extend((
        '',
        'HAR windows overlap and remain dependent. This is an empirical '
        'subject-disjoint study, not an IID selective-risk certificate.',
    ))
    return '\n'.join(lines) + '\n'


def _git_state():
    try:
        commit = subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'], text=True).strip()
        dirty = bool(subprocess.check_output(
            ['git', 'status', '--porcelain'], text=True).strip())
        return commit, dirty
    except (OSError, subprocess.CalledProcessError):
        return None, None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--prepared', type=Path, required=True)
    parser.add_argument('--results-root', type=Path, default=Path('results'))
    parser.add_argument('--output-id', required=True)
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding='utf-8'))
    dataset = config['dataset']
    if dataset not in {'pamap2', 'mhealth', 'kuhar', 'wisdm2019', 'harth', 'har70plus', 'hhar'}:
        raise ValueError('This runner is limited to the additional datasets')
    seeds = [int(value) for value in config['seeds']]
    if len(seeds) != 5 or len(set(seeds)) != 5:
        raise ValueError('The confirmation study requires five unique seeds')

    training = yaml.safe_load(
        Path(config['training_config']).read_text(encoding='utf-8'))
    training['prepared'] = str(args.prepared.resolve())
    training['results'] = str(args.results_root.resolve())
    protocol = yaml.safe_load(
        Path(config['m2_config']).read_text(encoding='utf-8'))
    protocol.update(config['protocol_overrides'])

    output_root = args.results_root.resolve() / args.output_id
    if output_root.exists():
        raise FileExistsError(output_root)
    run_directories = []
    run_records = []
    for seed in seeds:
        p2_id = f'{args.output_id}-p2-s{seed}'
        m2_id = f'{args.output_id}-m2-s{seed}'
        print(json.dumps({
            'stage': 'ADDITIONAL_BACKBONE',
            'dataset': dataset,
            'seed': seed,
            'run_id': p2_id,
        }), flush=True)
        train_experiment(training, seed=seed, run_id=p2_id)
        protocol['seed'] = seed
        print(json.dumps({
            'stage': 'ADDITIONAL_PROTOCOL',
            'dataset': dataset,
            'seed': seed,
            'run_id': m2_id,
        }), flush=True)
        metrics = run_m2_protocol(
            args.results_root.resolve() / p2_id,
            args.prepared.resolve(),
            args.results_root.resolve() / m2_id,
            protocol,
            m2_id,
        )
        run_directories.append(args.results_root.resolve() / m2_id)
        run_records.append({
            'seed': seed,
            'backbone_run': p2_id,
            'protocol_run': m2_id,
            'eefp_active': metrics['eefp_active'],
        })

    summary, subject_rows, effect_rows = aggregate_m3_runs(
        run_directories, seeds, config, verify=True)
    stable = summary['status'] == 'PASS_M3_UCI_STABILITY'
    summary.update({
        'stage': 'ADDITIONAL_DATASET_FIVE_SEED_STUDY',
        'dataset': dataset,
        'status': (
            f'PASS_{dataset.upper()}_STABILITY'
            if stable else f'FAIL_{dataset.upper()}_STABILITY'
        ),
        'confirmatory_dataset': False,
        'paper_final_eligible': False,
        'statistical_guarantee_applicable_to_har': False,
    })

    output_root.mkdir(parents=True, exist_ok=False)
    _write_json(output_root / 'summary.json', summary)
    _write_csv(output_root / 'seed_metrics.csv', summary['seed_metrics'])
    _write_csv(output_root / 'subject_metrics.csv', subject_rows)
    _write_csv(output_root / 'subject_cluster_effects.csv', effect_rows)
    (output_root / 'summary.md').write_text(
        _summary_markdown(summary), encoding='utf-8', newline='\n')

    artifact_names = (
        'summary.json', 'summary.md', 'seed_metrics.csv',
        'subject_metrics.csv', 'subject_cluster_effects.csv',
    )
    commit, dirty = _git_state()
    manifest = {
        'status': 'COMPLETED',
        'stage': 'ADDITIONAL_DATASET_FIVE_SEED_STUDY',
        'dataset': dataset,
        'study_id': args.output_id,
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'source_commit': commit,
        'working_tree_dirty': dirty,
        'seeds': seeds,
        'runs': run_records,
        'prepared_directory': str(args.prepared.resolve()),
        'prepared_sha256': sha256(args.prepared / 'windows.npz'),
        'paper_final_eligible': False,
        'statistical_guarantee_applicable_to_har': False,
        'artifacts': {
            name: sha256(output_root / name) for name in artifact_names
        },
    }
    _write_json(output_root / 'manifest.json', manifest)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
