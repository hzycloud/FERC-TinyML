"""Verify the pinned CMSIS-NN and TFLM checkouts used by the P7 audit."""
import hashlib
import json
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / 'reports' / 'p7_official_sources_actual.json'
CHECKOUTS = {
    'cmsis_nn': ROOT / 'third_party' / 'p7_audit' / 'CMSIS-NN',
    'tflite_micro': ROOT / 'third_party' / 'p7_audit' / 'tflite-micro',
}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    manifest = json.loads(MANIFEST.read_text(encoding='utf-8'))
    checked = 0
    for key, checkout in CHECKOUTS.items():
        record = manifest[key]
        actual = subprocess.check_output(
            ['git', '-C', str(checkout), 'rev-parse', 'HEAD'],
            text=True).strip()
        assert actual == record['observed_head'], (key, actual)
        for name, expected in record['files'].items():
            path = checkout / name
            assert digest(path) == expected, path
            checked += 1
        print(f'{key}: commit and {len(record["files"])} file hashes PASS')
    print(f'P7 official source audit PASS: {checked} files')


if __name__ == '__main__':
    main()
