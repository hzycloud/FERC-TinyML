"""Render first-manuscript figures from archived observations, without fitting."""
import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
METHODS = ('full', 'B0', 'B1', 'B2', 'P')
METRICS = ('accuracy', 'acceptance_rate', 'selective_risk', 'mean_accounted_macs')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_observations(path):
    evidence = json.loads(Path(path).read_text(encoding='utf-8'))
    if evidence['status'] != 'PASS_FINAL_ONLY_COMPARISON':
        raise ValueError('Unverified final-only evidence')
    if evidence['seeds'] != list(range(42, 47)) or len(evidence['per_seed']) != 5:
        raise ValueError('All five frozen seeds are required')
    if [r['seed'] for r in evidence['per_seed']] != evidence['seeds']:
        raise ValueError('Missing, duplicate or reordered seeds')
    if evidence['unique_test_windows'] != 4698:
        raise ValueError('Expected the frozen 4698-window test cohort')
    if evidence['risk_certificate'] or evidence['new_fitting_or_selection']:
        raise ValueError('Unexpected claim or newly selected results')
    rows = []
    for run in evidence['per_seed']:
        if run['windows'] != evidence['unique_test_windows']:
            raise ValueError('Unpaired window counts')
        for method in METHODS:
            values = run['metrics'][method]
            if not all(np.isfinite(values[name]) for name in METRICS):
                raise ValueError('Missing numeric observations')
            rows.append(dict(seed=run['seed'], method=method,
                             windows=run['windows'], **{k: values[k] for k in METRICS}))
    for method in METHODS:
        for metric in METRICS:
            actual = np.mean([r[metric] for r in rows if r['method'] == method])
            if not np.isclose(actual, evidence['variant_means'][method][metric], atol=1e-12, rtol=0):
                raise ValueError('Stored mean does not match observed seeds')
    return evidence, rows


def render(source, output, qa_tools=None):
    evidence, rows = load_observations(source)
    output.mkdir(parents=True, exist_ok=True)
    csv_path = output / 'observations.csv'
    with csv_path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    plt.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': ['DejaVu Sans'],
        'font.size': 8, 'axes.labelsize': 8,
        'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7,
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
        'svg.hashsalt': 'ferc-manuscript-v1', 'axes.spines.top': False,
        'axes.spines.right': False, 'axes.linewidth': .6,
        'savefig.dpi': 600,
    })
    alignment = None
    if qa_tools:
        spec = importlib.util.spec_from_file_location('ferc_figure_alignment',
                              qa_tools / 'audit_panel_alignment.py')
        alignment = importlib.util.module_from_spec(spec)
        # Dataclasses inspect their defining module at import time.
        import sys
        sys.modules[spec.name] = alignment
        spec.loader.exec_module(alignment)
    artifacts = [csv_path]

    def save(fig, name):
        fig.canvas.draw()
        if alignment:
            alignment_path = output / f'{name}.alignment.json'
            alignment.require_matplotlib_panel_alignment(
                fig, json_out=alignment_path)
            alignment_path.write_text(alignment_path.read_text(encoding='utf-8'),
                                      encoding='utf-8', newline='\n')
        for extension in ('.svg', '.pdf', '.png'):
            target = output / f'{name}{extension}'
            metadata = {'Date': None} if extension == '.svg' else (
                {'CreationDate': None, 'ModDate': None} if extension == '.pdf' else None)
            fig.savefig(target, metadata=metadata, dpi=600)
            if extension == '.svg':
                # Git preserves paper text as LF; bind the exported bytes to
                # that representation before computing the artifact digest.
                target.write_text(target.read_text(encoding='utf-8'),
                                  encoding='utf-8', newline='\n')
            artifacts.append(target)
        plt.close(fig)

    seeds = evidence['seeds']
    colors = ['#0072B2', '#E69F00', '#009E73', '#CC79A7', '#D55E00']
    # Figure 1: the cost/accuracy trade-off and the adverse seed are both visible.
    fig, ax = plt.subplots(figsize=(5.1, 3.2), layout='constrained')
    for run, color in zip(evidence['per_seed'], colors):
        full, policy = run['metrics']['full'], run['metrics']['P']
        xs = [full['mean_accounted_macs'] / 1000, policy['mean_accounted_macs'] / 1000]
        ys = [100 * full['accuracy'], 100 * policy['accuracy']]
        ax.plot(xs, ys, color=color, linewidth=.85, alpha=.8)
        ax.scatter(xs[0], ys[0], facecolors='white', edgecolors=color, s=30, zorder=3)
        ax.scatter(xs[1], ys[1], color=color, s=30, marker='^', zorder=3)
        ax.plot([], [], color=color, label=f'Seed {run["seed"]}')
    ax.set(xlabel='Accounted MACs per input (thousands)',
           ylabel='All-input accuracy (%)', xlim=(22, 80), ylim=(79, 89))
    ax.text(.03, .97, 'Circle: final-only\nTriangle: P', transform=ax.transAxes,
            va='top', fontsize=7)
    ax.legend(loc='lower right', frameon=False, ncol=2)
    save(fig, 'fig1_final_only_tradeoff')
    # Figure 2: paired changes reveal that acceptance and risk move differently.
    fig, ax = plt.subplots(figsize=(5.1, 3.2), layout='constrained')
    ax.axhline(0, color='#999999', linewidth=.6, zorder=0)
    ax.axvline(0, color='#999999', linewidth=.6, zorder=0)
    for run, color in zip(evidence['per_seed'], colors):
        p, b = run['metrics']['P'], run['metrics']['B2']
        ax.scatter(100 * (p['acceptance_rate'] - b['acceptance_rate']),
                   100 * (p['selective_risk'] - b['selective_risk']),
                   color=color, s=34, label=f'Seed {run["seed"]}', zorder=3)
    ax.set(xlabel='P minus B2 acceptance (percentage points)',
           ylabel='P minus B2 accepted error (percentage points)',
           xlim=(-.5, 3.6), ylim=(-.5, .85))
    ax.legend(loc='upper right', frameon=False, ncol=2)
    save(fig, 'fig2_acceptance_risk_changes')
    # Figure 3: all seed-wise incremental costs; zero is the matched B2 control.
    fig, ax = plt.subplots(figsize=(5.1, 3.2), layout='constrained')
    changes = [100 * (run['metrics']['P']['mean_accounted_macs'] /
                     run['metrics']['B2']['mean_accounted_macs'] - 1)
               for run in evidence['per_seed']]
    ax.axvline(0, color='#666666', linewidth=.7)
    for y, (value, color) in enumerate(zip(changes, colors)):
        ax.plot([0, value], [y, y], color=color, linewidth=1.4)
        ax.scatter(value, y, color=color, s=35, zorder=3)
    ax.set(yticks=range(5), yticklabels=[str(s) for s in seeds],
           ylabel='Training seed', xlabel='Accounted MAC change relative to B2 (%)',
           xlim=(-15, 3), ylim=(-.6, 4.6))
    save(fig, 'fig3_incremental_cost')
    manifest = dict(
        status='RENDERED_FROM_ARCHIVED_RESULTS', source=str(source.relative_to(ROOT))
               if source.is_relative_to(ROOT) else source.name,
        source_sha256=digest(source), script_sha256=digest(Path(__file__)),
        experimental_source_commit=evidence['training_and_policy_commit'],
        comparison_source_commit=evidence['source_commit'],
        matplotlib=matplotlib.__version__, numpy=np.__version__,
        seeds=seeds, unique_windows=evidence['unique_test_windows'], observations=len(rows), excluded_rows=0,
        aggregation='All five seeds shown, no hypothesis test or IID window interval',
        cost_scope=evidence['cost_scope'],
        original_stability_status=evidence['original_stability_status'],
        hardware_latency='NOT_MEASURED_FOR_MATCHED_FINAL_ONLY', energy='NOT_MEASURED',
        alignment='External QA executed' if alignment else 'NOT_RUN',
        artifacts={p.name: digest(p) for p in artifacts})
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n',
                                         encoding='utf-8', newline='\n')
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=ROOT / 'reports/final_only_comparison.json')
    parser.add_argument('--output', type=Path, default=ROOT / 'papers/figures/manuscript')
    parser.add_argument('--qa-tools', type=Path)
    args = parser.parse_args()
    result = render(args.source.resolve(), args.output.resolve(), args.qa_tools)
    print(json.dumps({k: result[k] for k in ('status', 'observations', 'excluded_rows')}))


if __name__ == '__main__':
    main()
