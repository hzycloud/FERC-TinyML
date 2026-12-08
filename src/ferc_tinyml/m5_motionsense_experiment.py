"""Five-seed MotionSense confirmation for the frozen M4C method."""
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess

from .data import sha256
from .experiment import train_experiment
from .m2_experiment import run_m2_protocol
from .m3_experiment import (
    _write_csv,
    _write_json,
    aggregate_m3_runs,
)


def _m5_status(status):
    if status == 'PASS_M3_UCI_STABILITY':
        return 'PASS_M5_MOTIONSENSE_STABILITY'
    if status == 'FAIL_M3_UCI_STABILITY':
        return 'FAIL_M5_MOTIONSENSE_STABILITY'
    raise ValueError(f'Unexpected stability status: {status}')


def _write_m5_markdown(path, summary):
    def fmt(value, digits=4):
        return 'NULL' if value is None else f'{value:.{digits}f}'

    lines = [
        '# M5 MotionSense five-seed confirmation',
        '',
        f"Status: `{summary['status']}`",
        '',
        '| Seed | EEFP | P acceptance | P risk | B2 acceptance | '
        'B2 risk | P-B2 MACs | CIC NULL B2/P |',
        '|---:|---|---:|---:|---:|---:|---:|---|',
    ]
    for row in summary['seed_metrics']:
        lines.append(
            f"| {row['seed']} | {row['eefp_active']} | "
            f"{fmt(row['P_acceptance_rate'])} | "
            f"{fmt(row['P_selective_risk'])} | "
            f"{fmt(row['B2_acceptance_rate'])} | "
            f"{fmt(row['B2_selective_risk'])} | "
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
        'MotionSense windows overlap and remain dependent. The conclusion is an '
        'empirical deployment result, not an IID selective-risk guarantee.',
    ))
    with Path(path).open('w', encoding='utf-8', newline='\n') as handle:
        handle.write('\n'.join(lines) + '\n')


def write_m5_analysis(output, seeds, run_directories, config, run_records):
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    summary, subject_rows, effect_rows = aggregate_m3_runs(
        run_directories, seeds, config, verify=True)
    summary.update({
        'status': _m5_status(summary['status']),
        'stage': 'M5_MOTIONSENSE_FIVE_SEED_CONFIRMATION',
        'dataset': 'motionsense',
        'confirmatory_dataset': True,
        'exploratory_reuse_of_uci_test': False,
        'paper_final_eligible': False,
    })
    try:
        commit = subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'], text=True).strip()
        dirty = bool(subprocess.check_output(
            ['git', 'status', '--porcelain'], text=True).strip())
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = None, None
    output.mkdir(parents=True, exist_ok=False)
    _write_json(output / 'summary.json', summary)
    _write_csv(output / 'seed_metrics.csv', summary['seed_metrics'])
    _write_csv(output / 'subject_metrics.csv', subject_rows)
    _write_csv(output / 'subject_cluster_effects.csv', effect_rows)
    _write_m5_markdown(output / 'summary.md', summary)
    names = (
        'summary.json', 'summary.md', 'seed_metrics.csv',
        'subject_metrics.csv', 'subject_cluster_effects.csv',
    )
    manifest = {
        'status': 'COMPLETED',
        'stage': 'M5_MOTIONSENSE_FIVE_SEED_CONFIRMATION',
        'study_id': output.name,
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'source_commit': commit,
        'working_tree_dirty': dirty,
        'seeds': seeds,
        'runs': run_records,
        'summary_status': summary['status'],
        'dataset': 'motionsense',
        'confirmatory_dataset': True,
        'paper_final_eligible': False,
        'statistical_guarantee_applicable_to_har': False,
        'artifacts': {
            name: sha256(output / name) for name in names
        },
    }
    _write_json(output / 'manifest.json', manifest)
    return summary


def run_m5_motionsense_study(config, prepared, results_root, output_id,
                             training_config, protocol_config):
    seeds = [int(seed) for seed in config['seeds']]
    if len(seeds) != 5 or len(set(seeds)) != 5:
        raise ValueError('M5 requires five unique seeds')
    results_root = Path(results_root).resolve()
    prepared = Path(prepared).resolve()
    run_directories = []
    run_records = []
    for seed in seeds:
        p2_id = f'{output_id}-p2-s{seed}'
        m2_id = f'{output_id}-m2-s{seed}'
        training = dict(training_config)
        training['prepared'] = str(prepared)
        training['results'] = str(results_root)
        protocol = dict(protocol_config)
        protocol.update(config['protocol_overrides'])
        protocol['seed'] = seed
        print(json.dumps({
            'stage': 'M5_BACKBONE',
            'dataset': 'motionsense',
            'seed': seed,
            'run_id': p2_id,
        }), flush=True)
        train_experiment(training, seed=seed, run_id=p2_id)
        print(json.dumps({
            'stage': 'M5_PROTOCOL',
            'dataset': 'motionsense',
            'seed': seed,
            'run_id': m2_id,
        }), flush=True)
        metrics = run_m2_protocol(
            results_root / p2_id,
            prepared,
            results_root / m2_id,
            protocol,
            m2_id,
        )
        directory = results_root / m2_id
        run_directories.append(directory)
        run_records.append({
            'seed': seed,
            'backbone_run': p2_id,
            'protocol_run': m2_id,
            'eefp_active': metrics['eefp_active'],
        })
    return write_m5_analysis(
        results_root / output_id,
        seeds,
        run_directories,
        config,
        run_records,
    )

