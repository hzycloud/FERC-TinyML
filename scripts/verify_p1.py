"""Real-data P1 acceptance check; run after installing the editable package."""
import json
from pathlib import Path
import platform
import subprocess
import sys
import tempfile

import numpy as np
import yaml

from ferc_tinyml.data import prepare, sha256


def main():
    result = {'python': platform.python_version(), 'datasets': {}}
    for name in ('uci_har', 'wisdm'):
        config = yaml.safe_load(Path(f'configs/{name}.yaml').read_text())
        prepared = Path(config['output'])
        original = json.loads((prepared / 'manifest.json').read_text())
        with tempfile.TemporaryDirectory(prefix='ferc-p1-') as tmp:
            config['output'] = tmp
            repeated = prepare(config)
            assert original['subject_split'] == repeated['subject_split']
            assert original['artifact_sha256'] == repeated['artifact_sha256']
        with np.load(prepared / 'windows.npz', allow_pickle=False) as data:
            assert np.array_equal(data['x'].shape, original['shape'])
            assert np.isfinite(data['x']).all()
            assert set(data['role']) == {'train', 'router_fit', 'model_select', 'cic_cal', 'test'}
            # Descriptive temporal-dependence diagnostic; not an IID test.
            means = data['x'].mean(axis=(1, 2))
            lag_corr = {}
            for s in np.unique(data['subject']):
                indices = np.flatnonzero(data['subject'] == s)
                adjacent = np.ones(max(0, len(indices) - 1), dtype=bool)
                if 'groups' in data:
                    adjacent &= data['groups'][indices[:-1]] == data['groups'][indices[1:]]
                a, b = means[indices[:-1]][adjacent], means[indices[1:]][adjacent]
                value = float(np.corrcoef(a, b)[0, 1]) if len(a) > 2 and a.std() > 0 and b.std() > 0 else None
                lag_corr[str(int(s))] = value
        result['datasets'][name] = dict(shape=original['shape'], counts=original['counts'],
            artifact_sha256=sha256(prepared / 'windows.npz'), deterministic_reprepare=True,
            audit=original['audit'], parse_report=original['parse_report'],
            lag_one_window_mean_correlation=lag_corr,
            absent_classes={r: [i for i, n in enumerate(counts) if not n]
                            for r, counts in original['class_counts'].items()})
    result['status'] = 'PASS_P1_PIPELINE_CHECKS_NOT_RESEARCH_READINESS'
    Path('reports/p1_validation.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
