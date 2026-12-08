import csv
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import pytest


ROOT = Path(__file__).resolve().parents[1]


def read_csv(path):
    with path.open(newline='', encoding='utf-8') as handle:
        return list(csv.DictReader(handle))


def tree_hashes(root):
    return {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob('*')) if path.is_file()
    }


def test_builder_generates_paper_tables_and_preserves_null_states(tmp_path):
    from ferc_tinyml.paper_artifacts import build_paper_artifacts

    result = build_paper_artifacts(ROOT, tmp_path)
    tables = tmp_path / 'papers' / 'tables'
    main = read_csv(tables / 'main_results.csv')
    sensitivity = read_csv(tables / 'sensitivity_results.csv')
    robustness = read_csv(tables / 'robustness.csv')
    effects = read_csv(tables / 'paired_effects.csv')
    hardware = read_csv(tables / 'hardware_resources.csv')
    datasets = read_csv(tables / 'dataset_splits.csv')
    motionsense = read_csv(tables / 'motionsense_confirmation.csv')

    assert result['status'] == 'PASS_P8_ARTIFACTS'
    assert len(main) == 8
    assert {row['risk_level'] for row in main} == {'0.10'}
    assert len(sensitivity) == 16
    assert len(robustness) == 32
    assert len(effects) == 28
    assert len(datasets) == 2
    assert [row['variant'] for row in motionsense] == ['B0', 'B1', 'B2', 'P']
    assert [row['seed_count'] for row in motionsense] == ['5'] * 4
    assert [row['cic_null_count'] for row in motionsense] == [
        '', '', '0', '0',
    ]
    assert {row['dataset'] for row in datasets} == {'uci_har', 'wisdm'}
    assert all(row['subject_disjoint'] == 'true' for row in datasets)
    assert {(row['dataset'], row['variant']) for row in main
            if row['variant'] in {'B2', 'P'}} == {
                ('uci_har', 'B2'), ('uci_har', 'P'),
                ('wisdm', 'B2'), ('wisdm', 'P')}
    assert all(row['selective_risk'] == 'NULL'
               for row in main if row['variant'] in {'B2', 'P'})
    assert all(row['acceptance'] == '0.0000'
               for row in main if row['variant'] in {'B2', 'P'})
    acceptance_intervals = [row['acceptance_ci95'] for row in main]
    assert any(', 1.' in interval for interval in acceptance_intervals)
    assert any('[-0.' in interval for interval in acceptance_intervals)
    hardware_by_name = {row['resource']: row for row in hardware}
    assert hardware_by_name['flash_bytes']['value'] == '11622'
    assert hardware_by_name['static_sram_bytes']['value'] == '2873'
    assert hardware_by_name['stack_high_water']['value'] == '684'
    assert hardware_by_name['programmed']['value'] == 'YES'
    assert hardware_by_name['on_device_parity']['value'] == '23490/23490'
    assert hardware_by_name['cycles']['status'] == 'MEASURED_DWT'
    assert hardware_by_name['latency']['status'] == 'DERIVED_FROM_CLOCK'
    assert hardware_by_name[
        'p_vs_b2_mean_cycles_percent']['value'] == '0.98'
    assert hardware_by_name['energy']['value'] == 'NOT_MEASURED'
    claims = {row['claim']: row['status'] for row in
              read_csv(tables / 'claim_evidence.csv')}
    assert claims['B1 improves over B0'] == 'NOT_ESTABLISHED'
    assert claims['non-NULL B2/P CIC certification'] == 'NOT_SUPPORTED'
    assert claims[
        'MotionSense P acceptance and MAC direction'] == (
            'SUPPORTED_IN_4_OF_5_SEEDS')
    assert claims[
        'MotionSense stable relative selective-risk improvement'] == (
            'NOT_SUPPORTED')
    assert claims['STM32 independent full replay parity'] == 'SUPPORTED'
    assert claims['STM32 DWT cycles and derived latency'] == (
        'SUPPORTED_WITH_SCOPE')
    licenses = read_csv(tables / 'source_licenses.csv')
    assert len(licenses) >= 6
    assert any('unresolved' in row['license'].lower()
               for row in licenses if row['component'] == 'UCI-HAR dataset')
    assert any(row['license'] == 'Apache-2.0'
               for row in licenses if row['component'] == 'ARM CMSIS-NN')
    cic = next(row for row in licenses if row['component'] == 'CIC paper')
    assert cic['revision'] == 'Stats 9(5):109'
    main_tex = (tables / 'main_results.tex').read_text()
    for rule in (r'\toprule', r'\midrule', r'\bottomrule'):
        assert rule in main_tex
    assert r'95\% CI' in main_tex
    assert 'NULL' in main_tex

    text = (tmp_path / 'docs' / 'paper_contributions_draft.md').read_text()
    normalized = ' '.join(text.lower().split())
    assert 'conditional' in normalized
    assert 'does not establish superiority' in normalized
    assert 'risk guarantee is supported' not in normalized
    assert 'motionsense' in normalized
    assert '4/5' in normalized or 'four of five' in normalized
    summary = (tmp_path / 'reports' / 'results_summary.md').read_text()
    assert 'FAIL_M5_MOTIONSENSE_STABILITY' in summary
    assert '23,490' in summary
    assert 'P mean cycles are 0.98% higher than B2' in summary


def test_builder_is_byte_deterministic_and_indexes_hashes(tmp_path):
    from ferc_tinyml.paper_artifacts import build_paper_artifacts

    first = tmp_path / 'first'
    second = tmp_path / 'second'
    build_paper_artifacts(ROOT, first)
    build_paper_artifacts(ROOT, second)
    first_hashes = tree_hashes(first)
    second_hashes = tree_hashes(second)
    assert first_hashes == second_hashes

    index = json.loads((first / 'papers' / 'result_index.json').read_text())
    assert index['status'] == 'PASS_P8_ARTIFACTS'
    assert index['source_counts'] == {
        'main_summary_rows': 16,
        'robustness_rows': 32,
        'paired_effect_rows': 28,
        'seed_metric_rows': 80,
    }
    assert len(index['sources']) >= 8
    assert len(index['outputs']) >= 20
    for relative, digest in index['outputs'].items():
        actual = hashlib.sha256((first / relative).read_bytes()).hexdigest()
        assert actual == digest
    assert index['hardware_status'] == (
        'MEASURED_MATCHED_CYCLES_ENERGY_NOT_MEASURED')
    assert index['source_revisions']['hardware_verification'] == (
        'efe3f4a78c72efa5f48c3ecf75785be7dc29b005')
    summary = (first / 'reports' / 'results_summary.md').read_text()
    assert '## Five-class external ablation extension' in summary
    assert 'Five external classes now' in ' '.join(summary.split())


def test_index_excludes_non_p8_manuscript_files_in_output_root(tmp_path):
    from ferc_tinyml.paper_artifacts import build_paper_artifacts

    manual = tmp_path / 'papers' / 'figures' / 'manuscript'
    manual.mkdir(parents=True)
    docx_source = tmp_path / 'papers' / 'manuscript_docx'
    docx_source.mkdir(parents=True)
    (docx_source / 'manuscript_draft.md').write_text('manual\n')
    (tmp_path / 'papers' / 'manuscript_zh.md').write_text('manual\n')
    (manual / 'figure.svg').write_text('<svg/>\n')
    build_paper_artifacts(ROOT, tmp_path)
    index = json.loads((tmp_path / 'papers' / 'result_index.json').read_text())
    assert not any(
        Path(path).as_posix() == 'papers/manuscript_zh.md'
        for path in index['outputs'])
    assert not any(
        Path(path).as_posix().startswith('papers/figures/manuscript/')
        for path in index['outputs'])
    assert not any(
        Path(path).as_posix().startswith('papers/manuscript_docx/')
        for path in index['outputs'])


def test_all_publication_formats_and_svg_structure_exist(tmp_path):
    from ferc_tinyml.paper_artifacts import build_paper_artifacts

    build_paper_artifacts(ROOT, tmp_path)
    figure_root = tmp_path / 'papers' / 'figures'
    for stem in ('risk_coverage', 'accuracy_cost', 'latency_memory', 'ablation'):
        for suffix in ('svg', 'pdf', 'png'):
            assert (figure_root / f'{stem}.{suffix}').is_file()
    for stem in ('p8_method_flow', 'p8_claim_status', 'p8_hardware_resources'):
        svg = (figure_root / f'{stem}.svg')
        ET.parse(svg)
        assert svg.read_text().startswith('<svg')
        assert (
            'not_measured' in svg.read_text().lower()
            or stem != 'p8_hardware_resources'
        )


def test_check_mode_detects_tampering(tmp_path):
    from ferc_tinyml.paper_artifacts import (
        build_paper_artifacts,
        verify_paper_artifacts,
    )

    build_paper_artifacts(ROOT, tmp_path)
    assert verify_paper_artifacts(ROOT, tmp_path)['status'] == 'PASS_P8_ARTIFACTS'
    target = tmp_path / 'reports' / 'results_summary.md'
    target.write_text(target.read_text() + 'tampered\n')
    with pytest.raises(ValueError, match='stale or modified'):
        verify_paper_artifacts(ROOT, tmp_path)


def test_schema_validation_rejects_missing_columns(tmp_path):
    from ferc_tinyml.paper_artifacts import SUMMARY_HEADERS, _read_csv

    path = tmp_path / 'summary.csv'
    path.write_text('dataset,risk_level\nuci_har,0.10\n')
    with pytest.raises(ValueError, match='missing columns'):
        _read_csv(path, SUMMARY_HEADERS, 1)
