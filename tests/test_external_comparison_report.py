def test_report_counts_five_classes_and_keeps_claims_bounded():
    from ferc_tinyml.external_comparison_report import render_external_report

    methods = [
        'branchynet', 'selectivenet_adaptation',
        'laplace_redux_adaptation', 'eefp_correction', 'sgr']
    summary = {
        'source_commit': 'abc',
        'already_inspected_test_extension': True,
        'risk_certificate_applicable_to_har': False,
        'hardware_status': 'NOT_MEASURED',
        'energy': 'NOT_MEASURED',
        'variant_means': {
            method: {
                'accuracy': .8, 'acceptance_rate': .8,
                'selective_risk_mean_nonnull': .1,
                'mean_total_macs': 1000.,
                'null_seed_count': 0,
            }
            for method in methods
        },
        'per_seed': [
            {'method': method, 'class': f'class-{method}'}
            for method in methods
        ],
    }
    internal = {
        'variant_summary': {
            'B2': {'acceptance_rate': {'mean': .79}, 'selective_risk': {'mean': .07},
                   'mean_total_macs': {'mean': 33000.}},
            'P': {'acceptance_rate': {'mean': .80}, 'selective_risk': {'mean': .073},
                  'mean_total_macs': {'mean': 31800.}},
        },
    }
    report = render_external_report(summary, internal)
    assert 'five method classes' in report
    assert 'not exact reproductions' in report
    assert 'already inspected' in report
    assert 'ENERGY_NOT_MEASURED' in report
    assert 'P versus B2' in report
