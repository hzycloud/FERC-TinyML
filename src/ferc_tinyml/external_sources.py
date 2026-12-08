"""Frozen provenance for external method families used in the HAR comparison."""

EXTERNAL_METHODS = (
    {
        'id': 'branchynet',
        'class': 'heuristic_early_exit',
        'method': 'BranchyNet entropy early exit',
        'official_paper': 'https://arxiv.org/abs/1709.01686',
        'official_code': 'https://github.com/kunglab/branchynet',
        'revision': 'a33d136af511a4852715fcf189ee9405543056d7',
        'paper_sha256': 'afd580e5df49906874c104b6dcaab361a8650569126997b90146b4d27dca9613',
        'implementation_status': 'harbor_port_from_source_equations',
        'implementation_scope': (
            'Entropy threshold on the common HAR exits; no Chainer or image '
            'architecture is claimed.'),
        'exact_reproduction': False,
        'license_status': 'NO_LICENSE_FILE_NOTED',
    },
    {
        'id': 'selectivenet_adaptation',
        'class': 'coverage_constrained_selection_head',
        'method': 'SelectiveNet-style HAR adaptation',
        'official_paper': 'https://proceedings.mlr.press/v97/geifman19a.html',
        'official_code': 'https://github.com/geifmany/selectivenet',
        'revision': 'a6d0a8fd33dae61da910b61a2aae93102d2d4869',
        'paper_sha256': '121c044e3fc396f0b274a1bdbdddd1f73f016814ee76a7aed8a6898fb51388f9',
        'implementation_status': 'source_audited_port',
        'implementation_scope': (
            'Post-hoc coverage-constrained selection head over frozen HAR '
            'features; not end-to-end joint training of the original model.'),
        'exact_reproduction': False,
        'license_status': 'NO_LICENSE_FILE_NOTED',
    },
    {
        'id': 'laplace_redux_adaptation',
        'class': 'bayesian_uncertainty',
        'method': 'Last-layer Laplace Redux HAR adaptation',
        'official_paper': 'https://arxiv.org/abs/2106.14806',
        'official_code': 'https://github.com/runame/laplace-redux',
        'revision': 'ac4ee154c22509f12c692a0143c9dcd17b439bee',
        'paper_sha256': '95e2ab2742b944458208b209fed703a00593ed6ba70b1c68d9c6d3bbb92430de',
        'implementation_status': 'source_audited_port',
        'implementation_scope': (
            'Gaussian posterior over a terminal linear classifier on frozen '
            'HAR features; not the full Laplace library or paper benchmarks.'),
        'exact_reproduction': False,
        'license_status': 'NO_LICENSE_FILE_NOTED',
    },
    {
        'id': 'eefp_correction',
        'class': 'cost_aware_failure_prediction',
        'method': 'Official EEFP-motivated stopping-score correction',
        'official_paper': 'https://proceedings.mlr.press/v306/kubaty26a.html',
        'official_code': 'https://github.com/gmum/rethinking-calibration-for-eenns',
        'revision': 'c87113e7ab5a5813d0dc3c0c251bb77c859f52c0',
        'paper_sha256': 'NOT_ARCHIVED_IN_THIS_CHECKOUT',
        'implementation_status': 'source_audited_port',
        'implementation_scope': (
            'Existing project adaptation of the official correction objective; '
            'future-exit correctness is an offline target only.'),
        'exact_reproduction': False,
        'license_status': 'MIT',
    },
    {
        'id': 'sgr',
        'class': 'post_hoc_risk_control',
        'method': 'SGR selective classification',
        'official_paper': (
            'https://proceedings.neurips.cc/paper/2017/file/'
            '4a8423d5e91fda00bb7e46540e2b0cf1-Paper.pdf'),
        'official_code': None,
        'revision': None,
        'paper_sha256': '167ed5f7292edd07b90c27b2711dea70947ccb024681af020f4bfc4fbbad2e40',
        'implementation_status': 'paper_audited_port',
        'implementation_scope': (
            'Confidence-rate threshold adapted to frozen terminal predictions; '
            'correlated HAR windows carry no automatic IID guarantee.'),
        'exact_reproduction': False,
        'license_status': 'PAPER_ONLY',
    },
)


def validate_method_manifest(methods):
    """Validate and index five executable, intentionally distinct methods."""
    rows = {}
    classes = set()
    for raw in methods:
        if not isinstance(raw, dict):
            raise ValueError('Each method manifest row must be a mapping')
        missing = {
            'id', 'class', 'method', 'official_paper',
            'implementation_status', 'implementation_scope',
            'exact_reproduction', 'license_status',
        } - set(raw)
        if missing:
            raise ValueError(f"Missing method fields: {sorted(missing)}")
        method_id = raw['id']
        if method_id in rows:
            raise ValueError(f'Duplicate method ID: {method_id}')
        text = ' '.join(str(raw[key]) for key in (
            'method', 'implementation_status', 'implementation_scope')).lower()
        if 'auroc' in text and 'metric' in text:
            raise ValueError('A performance metric cannot count as a method')
        if str(raw['implementation_status']) == 'metric_only':
            raise ValueError('A metric-only row cannot count as a method')
        if not str(raw['official_paper']).startswith('https://'):
            raise ValueError('A primary source URL is required')
        if raw['license_status'] not in {
                'MIT', 'NO_LICENSE_FILE_NOTED', 'PAPER_ONLY'}:
            raise ValueError('Unrecognized source license status')
        rows[method_id] = dict(raw)
        classes.add(raw['class'])
    if len(classes) != 5:
        raise ValueError('The comparison requires five distinct method classes')
    return rows
