import importlib.util
import json
from pathlib import Path

import pytest
from docx import Document

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('manuscript_assets', ROOT / 'scripts/update_manuscript_assets.py')
assets = importlib.util.module_from_spec(spec)
spec.loader.exec_module(assets)

builder_spec = importlib.util.spec_from_file_location(
    "manuscript_builder",
    ROOT / "scripts/build_sci_manuscript_docx.py",
)
manuscript_builder = importlib.util.module_from_spec(builder_spec)
builder_spec.loader.exec_module(manuscript_builder)


def test_all_seeds_and_negative_outcome_are_preserved():
    evidence, rows = assets.load_observations(ROOT / 'reports/final_only_comparison.json')
    assert len(rows) == 25
    run = next(r for r in evidence['per_seed'] if r['seed'] == 44)
    assert run['metrics']['P']['accuracy'] - run['metrics']['full']['accuracy'] < -.05
    assert evidence['original_stability_status'] == 'FAIL_M5_MOTIONSENSE_STABILITY'


@pytest.mark.parametrize('change', ['drop_seed', 'duplicate_seed', 'invent_mean', 'wrong_cohort'])
def test_partial_or_inconsistent_evidence_is_rejected(tmp_path, change):
    evidence = json.loads((ROOT / 'reports/final_only_comparison.json').read_text(encoding='utf-8'))
    if change == 'drop_seed':
        evidence['per_seed'].pop()
    elif change == 'duplicate_seed':
        evidence['per_seed'][0]['seed'] = 43
    elif change == 'invent_mean':
        evidence['variant_means']['P']['accuracy'] = .99
    else:
        evidence['unique_test_windows'] = 4000
        for run in evidence['per_seed']:
            run['windows'] = 4000
    path = tmp_path / 'source.json'
    path.write_text(json.dumps(evidence), encoding='utf-8')
    with pytest.raises(ValueError):
        assets.load_observations(path)


def test_all_manuscript_table_markers_render_as_real_tables():
    doc = Document()
    manuscript_builder.configure_document(doc)
    manuscript_builder.parse_source(
        doc,
        [
            "## 4 Experiments",
            "[[TABLE:table6]]",
            "[[TABLE:table7]]",
        ],
    )
    assert len(doc.tables) == 2
    assert all("[[" not in paragraph.text for paragraph in doc.paragraphs)
