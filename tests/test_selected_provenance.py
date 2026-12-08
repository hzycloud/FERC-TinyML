import hashlib
import importlib
import json
from pathlib import Path

import pytest


def helpers(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    return importlib.import_module('build_selected_firmware')


def test_changed_generated_c_is_rejected(tmp_path, monkeypatch):
    build = helpers(monkeypatch)
    source = tmp_path / 'model_data.c'
    source.write_bytes(b'const int weight = 1;\n')
    manifest = {'stage': 'Q15_COMPLETE_POLICY_EXPORT',
                'artifacts': {'model_data.c': hashlib.sha256(source.read_bytes()).hexdigest()}}
    (tmp_path / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
    build.verify_generated_artifacts(tmp_path)
    source.write_bytes(b'const int weight = 2;\n')
    with pytest.raises(ValueError, match='Generated artifact changed'):
        build.verify_generated_artifacts(tmp_path)


@pytest.mark.parametrize('change', ['source', 'firmware'])
def test_stale_build_inputs_or_binary_are_rejected(tmp_path, monkeypatch, change):
    build = helpers(monkeypatch)
    source, firmware = tmp_path / 'source.c', tmp_path / 'firmware.bin'
    source.write_bytes(b'int main(void) {}')
    firmware.write_bytes(b'original image')
    report = {'status': 'PASS_SELECTED_SOFTWARE_BUILD',
              'input_sha256': {'source.c': build.digest(source)},
              'artifacts': {'firmware.bin': build.digest(firmware)}}
    path = tmp_path / 'report.json'
    path.write_text(json.dumps(report), encoding='utf-8')
    build.verify_selected_build(path, tmp_path)
    (source if change == 'source' else firmware).write_bytes(b'changed')
    with pytest.raises(ValueError, match='Selected build source/artifact changed'):
        build.verify_selected_build(path, tmp_path)
