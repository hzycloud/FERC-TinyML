import hashlib,json,pathlib,urllib.request,zipfile,io
root=pathlib.Path('.')
rev='c87113e7ab5a5813d0dc3c0c251bb77c859f52c0'
url=f'https://codeload.github.com/gmum/rethinking-calibration-for-eenns/zip/{rev}'
with urllib.request.urlopen(url,timeout=50) as r: b=r.read()
with zipfile.ZipFile(io.BytesIO(b)) as pinned,zipfile.ZipFile('data/raw/eefp.zip') as current:
 a={n.split('/',1)[1]:pinned.read(n) for n in pinned.namelist() if not n.endswith('/')}
 c={n.split('/',1)[1]:current.read(n) for n in current.namelist() if not n.endswith('/')}
 assert a==c,'Main archive differs from pinned revision'
manifest=json.loads(pathlib.Path('reports/source_manifest.json').read_text())
for row in manifest['sources']:
 p=pathlib.Path(row['file'])
 assert p.stat().st_size==row['bytes'] and p.stat().st_size>0, f'Size mismatch: {p}'
 assert hashlib.sha256(p.read_bytes()).hexdigest()==row['sha256'], f'SHA256 mismatch: {p}'
assert 'def compute_meta_losses' in pathlib.Path('third_party/rethinking-calibration-for-eenns-main/eval.py').read_text()
print(f"Source artifact audit PASS: {len(manifest['sources'])} hashes verified against frozen manifest; EEFP main archive equals pinned commit; official target function present. Full upstream training NOT_RUN.")
