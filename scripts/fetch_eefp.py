"""Fetch the frozen official ZIP and materialize only the three audited files."""
import json
from pathlib import Path
import zipfile

from ferc_tinyml.data import download

manifest=json.loads(Path('reports/source_manifest.json').read_text())
record=next(r for r in manifest['sources'] if r['file'].endswith('eefp.zip'))
archive=download('https://codeload.github.com/gmum/rethinking-calibration-for-eenns/zip/refs/heads/main',
                 'data/raw/eefp.zip',record['sha256'])
destination=Path('third_party/rethinking-calibration-for-eenns-main')
with zipfile.ZipFile(archive) as source:
    prefix=source.namelist()[0].split('/')[0]+'/'
    for name in ('eval.py','architectures/early_exits/meta_exits/confidence_modules.py','LICENSE'):
        target=destination/name
        if target.exists() and target.read_bytes()!=source.read(prefix+name):
            raise ValueError(f'Refusing to overwrite modified official file: {target}')
        target.parent.mkdir(parents=True,exist_ok=True)
        target.write_bytes(source.read(prefix+name))
print('Frozen source verified; three original official files ready. MIT license retained.')
