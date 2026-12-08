import pytest


def test_external_manifest_covers_five_classes_and_labels_adaptations():
    from ferc_tinyml.external_sources import EXTERNAL_METHODS, validate_method_manifest

    audited = validate_method_manifest(EXTERNAL_METHODS)
    assert set(audited) == {
        'branchynet',
        'selectivenet_adaptation',
        'laplace_redux_adaptation',
        'eefp_correction',
        'sgr',
    }
    assert len({row['class'] for row in audited.values()}) == 5
    assert audited['branchynet']['implementation_status'] == (
        'harbor_port_from_source_equations')
    assert audited['selectivenet_adaptation']['exact_reproduction'] is False
    assert audited['laplace_redux_adaptation']['exact_reproduction'] is False
    assert audited['eefp_correction']['exact_reproduction'] is False
    for row in audited.values():
        assert row['official_paper'].startswith('https://')
        assert row['license_status'] in {
            'MIT', 'NO_LICENSE_FILE_NOTED', 'PAPER_ONLY'}
        assert row['implementation_scope']


def test_manifest_rejects_metric_as_method_and_duplicate_class():
    from ferc_tinyml.external_sources import validate_method_manifest

    valid = [
        {
            'id': 'a',
            'class': 'router', 'method': 'A', 'official_paper': 'https://a',
            'implementation_status': 'source_audited',
            'implementation_scope': 'port', 'exact_reproduction': False,
            'license_status': 'MIT',
        },
        {
            'id': 'b',
            'class': 'router', 'method': 'EEFP AUROC only',
            'official_paper': 'https://b',
            'implementation_status': 'metric_only',
            'implementation_scope': 'score', 'exact_reproduction': False,
            'license_status': 'MIT',
        },
    ]
    with pytest.raises(ValueError, match='metric'):
        validate_method_manifest(valid)
    valid[1].update(method='B', implementation_status='source_audited')
    with pytest.raises(ValueError, match='five distinct'):
        validate_method_manifest(valid)
