"""Freeze metadata-only splits/configs, then prepare one real extension dataset."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import subprocess
import zipfile

import yaml

from ferc_tinyml.data import prepare, sha256
from ferc_tinyml.expanded_data import TASKS, _archive_payload, expansion_roles


PIN = 'dad2cfbe89a26f72f19770419469ac037de200df'
SOURCES = {
    'kuhar': dict(path='data/raw/kuhar.zip',
                  url='https://data.mendeley.com/public-files/datasets/45f952y38r/files/49c6120b-59fd-466c-97da-35d53a4be595/file_downloaded',
                  license='CC-BY-4.0', revision='10.17632/45f952y38r.5',
                  official_sha256='9fe5d0052f2f1d6711afac42ee4badd968116afa8ba4b8ba591f4fdd771c2ec2'),
    'wisdm2019': dict(path='data/raw/wisdm2019.zip',
                      url='https://archive.ics.uci.edu/static/public/507/wisdm+smartphone+and+smartwatch+activity+and+biometrics+dataset.zip',
                      license='CC-BY-4.0', revision='10.24432/C5HK59'),
    'harth': dict(path='data/raw/harth_v2.zip',
                  url=f'https://codeload.github.com/ntnu-ai-lab/harth-ml-experiments/zip/{PIN}',
                  license='MIT (author repository; no CC-BY claim for v2.0)', revision=PIN),
    'har70plus': dict(path='data/raw/harth_v2.zip',
                      url=f'https://codeload.github.com/ntnu-ai-lab/harth-ml-experiments/zip/{PIN}',
                      license='MIT author repository; CC-BY-4.0 UCI 780 counterpart', revision=PIN,
                      doi='https://doi.org/10.24432/C5CW3D'),
    'hhar': dict(path='data/raw/hhar.zip',
                 url='https://archive.ics.uci.edu/static/public/344/heterogeneity+activity+recognition.zip',
                 license='CC-BY-4.0', revision='10.24432/C5689X'),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=TASKS, required=True)
    parser.add_argument('--source', type=Path)
    parser.add_argument('--source-url')
    parser.add_argument('--source-revision')
    args = parser.parse_args()
    dataset, task = args.dataset, TASKS[args.dataset]
    source = dict(SOURCES[dataset])
    if args.source is not None:
        if not args.source_url or not args.source_revision:
            raise ValueError('Alternate source requires its URL and fixed revision')
        source.update(official_url=source['url'], url=args.source_url,
                      path=str(args.source).replace('\\', '/'),
                      mirror_revision=args.source_revision,
                      source_scope='Raw-data mirror; official archive comparison recorded separately')
    path = Path(source['path'])
    # Verify archive completeness before persisting any experiment config.
    with _archive_payload(path, dataset) as archive:
        names = archive.namelist()
        if dataset == 'hhar':
            subjects = list(range(1, 10))
        elif dataset == 'kuhar':
            matches = [re.fullmatch(r'(\d+)\.[^/]+/(\d+)_.*\.csv', n) for n in names]
            subjects = sorted({int(m[2]) for m in matches if m and int(m[1]) in task['codes']})
        elif dataset == 'wisdm2019':
            matches = [re.search(r'(?:^|/)raw/phone/accel/data_(\d+)_accel_phone\.txt$', n) for n in names]
            subjects = sorted({int(m[1]) for m in matches if m})
        else:
            folder = 'harth' if dataset == 'harth' else 'har70plus'
            matches = [re.fullmatch(r'(?:.*/)?'+folder+r'/(?:S)?(\d+)\.csv', n) for n in names]
            subjects = sorted({int(m[1]) for m in matches if m})
    source['sha256'] = sha256(path)
    if source.get('official_sha256') and source['sha256'] != source['official_sha256']:
        raise ValueError('Official KU-HAR SHA256 mismatch')
    for fold in (range(3) if dataset == 'hhar' else [None]):
        suffix = dataset if fold is None else f'{dataset}_f{fold}'
        roles = expansion_roles(subjects, hhar_fold=fold)
        training_path = Path(f'configs/experiment_{suffix}.yaml')
        protocol_path = Path(f'configs/m2_{suffix}.yaml')
        data_path = Path(f'configs/{suffix}.yaml')
        training = yaml.safe_load(Path('configs/experiment_pamap2.yaml').read_text(encoding='utf-8'))
        training.update(prepared=f'data/prepared/{suffix}', classes=len(task['labels']))
        protocol = yaml.safe_load(Path('configs/m2_pamap2.yaml').read_text(encoding='utf-8'))
        protocol['roles'] = roles
        config = dict(dataset=dataset, seed=20261113, window=128, stride=64,
                      classes=len(task['labels']), task=task, source=source,
                      output=f'data/prepared/{suffix}', subject_split=roles,
                      training_config=str(training_path).replace('\\', '/'),
                      m2_config=str(protocol_path).replace('\\', '/'), seeds=[42, 43, 44, 45, 46],
                      protocol_overrides={'roles': roles}, bootstrap_replications=2000,
                      bootstrap_seed=20261113, min_positive_seed_fraction=.8,
                      max_accuracy_drop=.01, hhar_fold=fold,
                      reporting_rule='Retain every outcome; no test-driven dataset filtering')
        for item, payload in ((training_path, training), (protocol_path, protocol), (data_path, config)):
            if item.exists():
                if yaml.safe_load(item.read_text(encoding='utf-8')) != payload:
                    raise ValueError(f'Refuse to change frozen config: {item}')
            else:
                item.write_text(yaml.safe_dump(payload, sort_keys=False), encoding='utf-8')
        if (Path(config['output']) / 'windows.npz').exists():
            raise FileExistsError(config['output'])
        manifest = prepare(config)
        print(json.dumps({'dataset': dataset, 'fold': fold, 'shape': manifest['shape'],
                          'counts': manifest['counts'], 'class_counts': manifest['class_counts'],
                          'sha256': manifest['artifact_sha256']}, indent=2), flush=True)
        evidence = dict(status='PREPARED_NOT_EXPERIMENTED', dataset=dataset, fold=fold,
                        created_utc=datetime.now(timezone.utc).isoformat(),
                        command=__import__('sys').argv,
                        source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                        working_tree_dirty=bool(subprocess.check_output(['git', 'status', '--porcelain'], text=True).strip()),
                        source_files_sha256={str(p).replace('\\', '/'): sha256(p) for p in
                                             [*sorted(Path('src/ferc_tinyml').glob('*.py')),
                                              Path(__file__), Path('requirements.lock')]},
                        source=source, prepared_manifest=manifest,
                        configs={str(p).replace('\\', '/'): sha256(p)
                                 for p in (training_path, protocol_path, data_path)})
        Path(f'reports/expansion_{suffix}_preparation.json').write_text(json.dumps(evidence, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
