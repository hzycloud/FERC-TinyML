"""Exploratory M4A replay with pilot-paired EEFP activation."""
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess

from .data import sha256
from .m2_experiment import run_m2_protocol
from .m3_experiment import (
    _write_csv,
    _write_json,
    _write_summary_markdown,
    aggregate_m3_runs,
)


def _m4a_status(status, study_label='M4A'):
    if status == 'PASS_M3_UCI_STABILITY':
        return f'PASS_{study_label}_UCI_STABILITY'
    if status == 'FAIL_M3_UCI_STABILITY':
        return f'FAIL_{study_label}_UCI_STABILITY'
    raise ValueError(f'Unexpected stability status: {status}')


def write_m4a_analysis(study_output, seeds, run_directories, config,
                       run_records, study_label='M4A',
                       stage='M4A_UCI_PAIRED_PILOT_REPLAY',
                       confirmatory_experiment='WISDM_PENDING'):
    study_output = Path(study_output)
    if study_output.exists():
        raise FileExistsError(study_output)
    summary, subject_rows, effect_rows = aggregate_m3_runs(
        run_directories, seeds, config, verify=True)
    summary.update({
        'status': _m4a_status(summary['status'], study_label),
        'stage': stage,
        'exploratory_reuse_of_uci_test': True,
        'confirmatory_experiment': confirmatory_experiment,
        'paper_final_eligible': False,
    })
    try:
        analysis_commit = subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'], text=True).strip()
        analysis_dirty = bool(subprocess.check_output(
            ['git', 'status', '--porcelain'], text=True).strip())
    except (OSError, subprocess.CalledProcessError):
        analysis_commit, analysis_dirty = None, None

    study_output.mkdir(parents=True, exist_ok=False)
    _write_json(study_output / 'summary.json', summary)
    _write_csv(study_output / 'seed_metrics.csv', summary['seed_metrics'])
    _write_csv(study_output / 'subject_metrics.csv', subject_rows)
    _write_csv(study_output / 'subject_cluster_effects.csv', effect_rows)
    _write_summary_markdown(study_output / 'summary.md', summary)
    with (study_output / 'summary.md').open(
        'a', encoding='utf-8', newline='\n') as handle:
        handle.write(
            '\nThis UCI run reuses an already exposed test set. It is an '
            'exploratory mechanism check; WISDM is reserved for confirmation.\n')
    artifact_names = (
        'summary.json', 'summary.md', 'seed_metrics.csv',
        'subject_metrics.csv', 'subject_cluster_effects.csv',
    )
    manifest = {
        'status': 'COMPLETED',
        'stage': stage,
        'study_id': study_output.name,
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'analysis_commit': analysis_commit,
        'analysis_working_tree_dirty': analysis_dirty,
        'seeds': seeds,
        'runs': run_records,
        'summary_status': summary['status'],
        'exploratory_reuse_of_uci_test': True,
        'confirmatory_experiment': confirmatory_experiment,
        'paper_final_eligible': False,
        'statistical_guarantee_applicable_to_har': False,
        'artifacts': {
            name: sha256(study_output / name) for name in artifact_names
        },
    }
    _write_json(study_output / 'manifest.json', manifest)
    return summary


def run_m4a_replay(config, prepared, results_root, backbone_prefix,
                   output_id, protocol_config, study_label='M4A',
                   stage='M4A_UCI_PAIRED_PILOT_REPLAY',
                   confirmatory_experiment='WISDM_PENDING'):
    seeds = [int(seed) for seed in config['seeds']]
    if len(seeds) != 5 or len(set(seeds)) != 5:
        raise ValueError('M4A requires five unique predeclared seeds')
    results_root = Path(results_root).resolve()
    prepared = Path(prepared).resolve()
    study_output = results_root / output_id
    if study_output.exists():
        raise FileExistsError(study_output)
    m2_directories = []
    run_records = []
    for seed in seeds:
        backbone = results_root / f'{backbone_prefix}-p2-s{seed}'
        if not backbone.is_dir():
            raise FileNotFoundError(backbone)
        protocol = dict(protocol_config)
        protocol['seed'] = seed
        protocol_id = f'{output_id}-m2-s{seed}'
        print(json.dumps({
            'stage': 'M4A_PAIRED_REPLAY',
            'seed': seed,
            'backbone': backbone.name,
            'protocol_run': protocol_id,
        }), flush=True)
        metrics = run_m2_protocol(
            backbone,
            prepared,
            results_root / protocol_id,
            protocol,
            protocol_id,
        )
        m2_directories.append(results_root / protocol_id)
        run_records.append({
            'seed': seed,
            'backbone_run': backbone.name,
            'protocol_run': protocol_id,
            'eefp_active': metrics['eefp_active'],
            'corrected_route_source': metrics['corrected_route_source'],
        })

    return write_m4a_analysis(
        study_output, seeds, m2_directories, config, run_records,
        study_label=study_label, stage=stage,
        confirmatory_experiment=confirmatory_experiment)
