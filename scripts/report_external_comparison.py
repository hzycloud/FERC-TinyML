"""Render the verified five-class comparison report and risk-cost figure."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt

from ferc_tinyml.external_comparison import verify_external_output
from ferc_tinyml.external_comparison_report import write_external_report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--results', type=Path,
        default=Path('results/external-comparison-motionsense'))
    parser.add_argument(
        '--internal', type=Path,
        default=Path('results/m5-motionsense-five-seed/summary.json'))
    parser.add_argument(
        '--report', type=Path,
        default=Path('reports/external_comparison_results.md'))
    parser.add_argument(
        '--figure-root', type=Path, default=Path('figures/external_comparison_risk_cost'))
    parser.add_argument(
        '--evidence', type=Path,
        default=Path('reports/external_comparison_evidence.json'))
    args = parser.parse_args()

    verification = verify_external_output(args.results)
    summary = json.loads(
        (args.results / 'summary.json').read_text(encoding='utf-8'))
    internal = json.loads(args.internal.read_text(encoding='utf-8'))
    write_external_report(args.report, summary, internal)

    labels = {
        'branchynet': 'BranchyNet',
        'selectivenet_adaptation': 'SelectiveNet adaptation',
        'laplace_redux_adaptation': 'Laplace adaptation',
        'eefp_correction': 'EEFP correction',
        'sgr': 'SGR',
    }
    fig, axis = plt.subplots(figsize=(8.5, 5.5))
    for method, values in summary['variant_means'].items():
        axis.scatter(
            values['mean_total_macs'],
            values['selective_risk_mean_nonnull'],
            s=65,
            label=labels[method],
        )
        axis.annotate(
            labels[method],
            (values['mean_total_macs'], values['selective_risk_mean_nonnull']),
            xytext=(5, 5),
            textcoords='offset points',
            fontsize=8,
        )
    for method in ('B2', 'P'):
        values = internal['variant_summary'][method]
        axis.scatter(
            values['mean_total_macs']['mean'],
            values['selective_risk']['mean'],
            marker='x',
            s=80,
            label=f'internal {method}',
        )
    axis.set_xlabel('Mean analytic MACs per window')
    axis.set_ylabel('Empirical selective risk')
    axis.set_title('MotionSense external comparison (five seeds)')
    axis.grid(True, alpha=.3)
    axis.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    args.figure_root.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.figure_root.with_suffix('.svg'))
    fig.savefig(args.figure_root.with_suffix('.png'), dpi=300)
    plt.close(fig)
    manifest = json.loads(
        (args.results / 'manifest.json').read_text(encoding='utf-8'))
    evidence_paths = {
        'result_summary': args.results / 'summary.json',
        'report': args.report,
        'figure_svg': args.figure_root.with_suffix('.svg'),
        'figure_png': args.figure_root.with_suffix('.png'),
        'run_log': Path('reports/external_comparison.log'),
    }
    evidence = {
        'status': 'PASS_EXTERNAL_EVIDENCE_ARCHIVED',
        'source_commit': manifest['source_commit'],
        'working_tree_dirty_at_run': manifest['working_tree_dirty'],
        'command': manifest['command'],
        'exit_code': manifest['exit_code'],
        'seeds': manifest['seeds'],
        'method_classes_executed': verification['method_classes'],
        'risk_certificate_applicable_to_har': False,
        'hardware_status': 'NOT_MEASURED',
        'energy': 'NOT_MEASURED',
        'artifact_sha256': {
            name: hashlib.sha256(path.read_bytes()).hexdigest()
            for name, path in evidence_paths.items()
        },
    }
    args.evidence.write_text(
        json.dumps(evidence, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({
        **verification,
        'report': str(args.report),
        'figure_svg': str(args.figure_root.with_suffix('.svg')),
        'figure_png': str(args.figure_root.with_suffix('.png')),
        'evidence': str(args.evidence),
    }, indent=2))


if __name__ == '__main__':
    main()
