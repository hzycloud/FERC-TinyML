from pathlib import Path
import pytest

from ferc_tinyml.official_eefp import run_official_smoke


def test_official_source_missing_fails(tmp_path):
    with pytest.raises(FileNotFoundError):
        run_official_smoke(tmp_path,tmp_path/'missing.zip')


def test_official_key_functions_when_sources_present():
    root=Path(__file__).resolve().parents[1]
    source=root/'third_party/rethinking-calibration-for-eenns-main'
    archive=root/'data/raw/eefp.zip'
    if not source.exists() or not archive.exists():
        pytest.skip('Official source audit is separate; run audit-eefp after source download')
    report=run_official_smoke(source,archive)
    assert report['stop_targets_exact'] is True
    assert report['original_mlp_optimizer_step'] is True
    assert report['official_auroc_matches'] is True
    assert report['scope']=='isolated_unmodified_official_key_functions'
