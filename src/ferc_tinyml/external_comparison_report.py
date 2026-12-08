"""Bounded scientific report for the five-class external comparison."""
from pathlib import Path


def _fmt(value, digits=4):
    return 'NULL' if value is None else f'{value:.{digits}f}'


def render_external_report(summary, internal_summary):
    methods = summary['variant_means']
    classes = {
        row['method']: row['class']
        for row in summary['per_seed']
    }
    lines = [
        '# Five-class external ablation comparison',
        '',
        f"Source commit: `{summary['source_commit']}`",
        '',
        'The executed study covers five method classes in addition to the '
        'original B0/B1/B2/P internal ablation. These are HAR adaptations and '
        'not exact reproductions of every original paper architecture or '
        'published benchmark.',
        '',
        '| Method | Class | Accuracy | Acceptance | Selective risk | Mean MACs | NULL seeds |',
        '|---|---|---:|---:|---:|---:|---:|',
    ]
    for method, values in methods.items():
        lines.append(
            f"| {method} | {classes[method]} | "
            f"{_fmt(values['accuracy'])} | "
            f"{_fmt(values['acceptance_rate'])} | "
            f"{_fmt(values['selective_risk_mean_nonnull'])} | "
            f"{_fmt(values['mean_total_macs'], 2)} | "
            f"{values['null_seed_count']} |")
    b2 = internal_summary['variant_summary']['B2']
    p = internal_summary['variant_summary']['P']
    lines.extend((
        '',
        '## P versus B2',
        '',
        f"Internal P acceptance is {_fmt(p['acceptance_rate']['mean'])} with "
        f"empirical selective risk {_fmt(p['selective_risk']['mean'])} and "
        f"mean cost {_fmt(p['mean_total_macs']['mean'], 2)} MACs. B2 acceptance "
        f"is {_fmt(b2['acceptance_rate']['mean'])} with risk "
        f"{_fmt(b2['selective_risk']['mean'])} and mean cost "
        f"{_fmt(b2['mean_total_macs']['mean'], 2)} MACs.",
        '',
        'This comparison is a post hoc extension on the already inspected M5 '
        'test subjects. It is not a new independent confirmatory cohort.',
        '',
        '## Interpretation boundary',
        '',
        '- HAR windows overlap and are dependent; no row carries an automatic '
        'IID selective-risk certificate.',
        '- Method-specific thresholds were fixed on development subjects; '
        'test subjects were not used for fitting or selection.',
        '- Full-depth post-hoc methods include their actual analytic cost, which '
        'is not interchangeable with early-exit MACs or device latency.',
        '- Hardware and energy status: ENERGY_NOT_MEASURED and device timing '
        'NOT_MEASURED for this comparison.',
        '- No general superiority, novelty or hardware efficiency claim follows '
        'from these means.',
    ))
    return '\n'.join(lines) + '\n'


def write_external_report(path, summary, internal_summary):
    path = Path(path)
    path.write_text(
        render_external_report(summary, internal_summary), encoding='utf-8')
    return path
