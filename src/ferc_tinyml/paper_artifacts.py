"""Deterministic P8 paper tables, summaries, figures and provenance index."""
import csv
import hashlib
import json
import re
import shutil
import tempfile
from pathlib import Path
from xml.sax.saxutils import escape


EXPECTED_COUNTS = {
    'main_summary_rows': 16,
    'robustness_rows': 32,
    'paired_effect_rows': 28,
    'seed_metric_rows': 80,
}
VARIANTS = ('B0', 'B1', 'B2', 'P')
DATASETS = ('uci_har', 'wisdm')
FIGURE_STEMS = ('risk_coverage', 'accuracy_cost', 'latency_memory', 'ablation')
FIGURE_SUFFIXES = ('svg', 'pdf', 'png')
TEXT_SUFFIXES = {'.csv', '.json', '.md', '.svg', '.tex', '.yaml', '.yml'}
SOURCE_FILES = (
    'reports/p6_summary.csv',
    'reports/p6_seed_metrics.csv',
    'reports/p6_robustness.csv',
    'reports/p6_paired_effects.csv',
    'reports/p6_acceptance.json',
    'reports/p7_acceptance.json',
    'reports/stm32_selected_device_acceptance.json',
    'reports/p1_validation.json',
    'reports/source_manifest.json',
    'reports/p2_acceptance.json',
    'reports/p3_acceptance.json',
    'reports/p5_acceptance.json',
    'reports/m5_motionsense_five_seed_acceptance.json',
    'reports/m5_motionsense_results.md',
    'reports/all_method_comparison.csv',
    'reports/external_comparison_results.md',
    'reports/external_comparison_evidence.json',
    'configs/p6.yaml',
    'requirements.lock',
    'docs/literature_audit.md',
    'docs/limitations.md',
    'docs/novelty_matrix.md',
    'docs/statistical_assumptions.md',
    'docs/p7_operator_audit.md',
    *[f'figures/{stem}.{suffix}' for stem in FIGURE_STEMS
      for suffix in FIGURE_SUFFIXES],
)
SUMMARY_HEADERS = (
    'dataset', 'risk_level', 'variant', 'seed_count', 'null_count',
    'null_rate', 'accuracy_mean', 'accuracy_std', 'accuracy_ci_low',
    'accuracy_ci_high', 'acceptance_mean', 'acceptance_std',
    'acceptance_ci_low', 'acceptance_ci_high', 'selective_risk_mean',
    'selective_risk_std', 'selective_risk_ci_low',
    'selective_risk_ci_high', 'mean_total_macs_mean', 'host_p95_ms_mean',
    'risk_violation_frequency',
)
ROBUSTNESS_HEADERS = (
    'dataset', 'risk_level', 'condition', 'variant', 'seed_count',
    'null_count', 'null_rate', 'accuracy_mean', 'accuracy_std',
    'accuracy_ci_low', 'accuracy_ci_high', 'acceptance_mean',
    'acceptance_std', 'acceptance_ci_low', 'acceptance_ci_high',
    'selective_risk_mean', 'selective_risk_std',
    'selective_risk_ci_low', 'selective_risk_ci_high', 'aurc_mean',
)
EFFECT_HEADERS = (
    'dataset', 'risk_level', 'comparison', 'metric', 'paired_n',
    'mean_difference', 'ci_low', 'ci_high', 'cohens_dz',
    'paired_t_p_value',
)
SEED_HEADERS = (
    'dataset', 'seed', 'risk_level', 'variant', 'accuracy', 'acceptance',
    'selective_risk', 'null', 'accepted_only_accuracy', 'exit_0_rate',
    'exit_1_rate', 'exit_2_rate', 'mean_total_macs', 'aurc',
    'host_mean_ms', 'host_p50_ms', 'host_p95_ms',
)
MOTIONSENSE_HEADERS = (
    'variant', 'seed_count', 'accuracy_mean', 'accuracy_std',
    'acceptance_mean', 'acceptance_std', 'selective_risk_mean',
    'selective_risk_std', 'mean_total_macs_mean', 'mean_total_macs_std',
    'cic_null_count', 'cic_null_rate',
)


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _canonical_sha256(path):
    path = Path(path)
    data = path.read_bytes()
    if path.suffix in TEXT_SUFFIXES or path.name == 'requirements.lock':
        data = data.replace(b'\r\n', b'\n')
    return hashlib.sha256(data).hexdigest()


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _matches_sha256_text_variant(path, expected):
    data = Path(path).read_bytes()
    lf = data.replace(b'\r\n', b'\n')
    candidates = {
        hashlib.sha256(data).hexdigest(),
        hashlib.sha256(lf).hexdigest(),
        hashlib.sha256(lf.replace(b'\n', b'\r\n')).hexdigest(),
    }
    return expected in candidates


def _read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _read_csv(path, required, expected_count):
    with Path(path).open(newline='', encoding='utf-8') as handle:
        reader = csv.DictReader(handle)
        fields = tuple(reader.fieldnames or ())
        missing = set(required) - set(fields)
        _require(not missing,
                 f'missing columns in {path}: {sorted(missing)}')
        rows = list(reader)
    _require(len(rows) == expected_count,
             f'unexpected row count in {path}: {len(rows)} != {expected_count}')
    return rows


def _fmt(value, digits=4):
    if value is None or str(value).strip() == '':
        return 'NULL'
    number = float(value)
    if abs(number) < 0.5 * 10 ** (-digits):
        number = 0.0
    return f'{number:.{digits}f}'


def _interval(low, high, digits=4):
    if str(low).strip() == '' or str(high).strip() == '':
        return 'NULL'
    return f'[{_fmt(low,digits)}, {_fmt(high,digits)}]'


def _risk_label(value):
    return f'{float(value):.2f}'


def _latex_escape(value):
    text = str(value)
    replacements = {
        '\\': r'\textbackslash{}',
        '&': r'\&',
        '%': r'\%',
        '$': r'\$',
        '#': r'\#',
        '_': r'\_',
        '{': r'\{',
        '}': r'\}',
    }
    return ''.join(replacements.get(character, character) for character in text)


def _write_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='\n') as handle:
        handle.write(text.rstrip() + '\n')


def _write_csv(path, headers, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=headers, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path, value):
    _write_text(path, json.dumps(value, indent=2, sort_keys=True))


def _latex_table(caption, label, headers, rows, specification):
    body = [
        r'\begin{table*}',
        r'\centering',
        f'\\caption{{{_latex_escape(caption)}}}',
        f'\\label{{{label}}}',
        f'\\begin{{tabular}}{{{specification}}}',
        r'\toprule',
        ' & '.join(_latex_escape(item) for item in headers) + r' \\',
        r'\midrule',
    ]
    body.extend(' & '.join(_latex_escape(item) for item in row) + r' \\'
                for row in rows)
    body.extend((r'\bottomrule', r'\end{tabular}', r'\end{table*}'))
    return '\n'.join(body) + '\n'


def _validate_sources(root):
    root = Path(root)
    for name in SOURCE_FILES:
        _require((root / name).is_file(), f'missing source: {name}')
    p6_acceptance = _read_json(root / 'reports/p6_acceptance.json')
    p7_acceptance = _read_json(root / 'reports/p7_acceptance.json')
    m5_acceptance = _read_json(
        root / 'reports/m5_motionsense_five_seed_acceptance.json')
    external_acceptance = _read_json(
        root / 'reports/external_comparison_evidence.json')
    hardware_acceptance = _read_json(
        root / 'reports/stm32_selected_device_acceptance.json')
    _require(p6_acceptance['status'] == 'PASS_P6_FINAL_STUDY',
             'P6 acceptance status is not final')
    _require(p6_acceptance['verification_working_tree_dirty'] is False,
             'P6 acceptance was produced from a dirty worktree')
    _require(p6_acceptance['hardware_status'] == 'NOT_MEASURED',
             'P6 unexpectedly claims hardware evidence')
    _require(p7_acceptance['status'] == 'PASS_P7_SOFTWARE_DEPLOYMENT',
             'P7 acceptance status is not software deployment')
    _require(p7_acceptance['verification_working_tree_dirty'] is False,
             'P7 acceptance was produced from a dirty worktree')
    _require(all(value == 'NOT_MEASURED' for key, value in
                 p7_acceptance['hardware'].items()
                 if key not in {'board', 'connected'}),
             'P7 hardware fields are inconsistent')
    _require(
        m5_acceptance['status'] == 'PASS_M5_MOTIONSENSE_STRUCTURAL_VERIFICATION',
        'M5 acceptance status is not structurally verified')
    _require(
        m5_acceptance['study_status'] in {
            'PASS_M5_MOTIONSENSE_STABILITY',
            'FAIL_M5_MOTIONSENSE_STABILITY',
        },
        'M5 study status is invalid')
    _require(m5_acceptance['working_tree_dirty'] is False,
             'M5 was not produced from a clean worktree')
    _require(m5_acceptance['seeds'] == [42, 43, 44, 45, 46],
             'M5 seed protocol changed')
    _require(m5_acceptance['paper_final_eligible'] is False,
             'M5 incorrectly claims paper-final eligibility')
    _require(m5_acceptance['risk_certificate'] is False,
             'M5 incorrectly claims a risk certificate')
    _require(len(m5_acceptance['seed_metrics']) == 5,
             'M5 must expose five seed rows')
    _require(len(m5_acceptance['criteria']) == 5,
             'M5 must expose five predeclared criteria')
    _require(
        external_acceptance['status'] == 'PASS_EXTERNAL_EVIDENCE_ARCHIVED',
        'External comparison evidence is not archived')
    _require(
        external_acceptance['seeds'] == [42, 43, 44, 45, 46]
        and external_acceptance['method_classes_executed'] == 5,
        'External comparison seed or method-class count changed')
    _require(
        external_acceptance['risk_certificate_applicable_to_har'] is False
        and external_acceptance['hardware_status'] == 'NOT_MEASURED'
        and external_acceptance['energy'] == 'NOT_MEASURED',
        'External comparison exceeded its evidence boundary')
    _require(
        hardware_acceptance['status'] ==
        'PASS_STM32_INDEPENDENT_FULL_REPLAY_ENERGY_NOT_MEASURED',
        'STM32 selected-variant replay did not pass')
    _require(
        hardware_acceptance['working_tree_dirty_at_run'] is False,
        'STM32 replay was produced from a dirty worktree')
    _require(
        hardware_acceptance['replay']['completed'] == 23490
        and hardware_acceptance['replay']['measurements'] == 23490
        and hardware_acceptance['replay']['decision_parity'] == 'PASS'
        and hardware_acceptance['replay']['mismatches'] == 0,
        'STM32 full replay counts or parity changed')
    _require(
        set(hardware_acceptance['replay']['modes']) ==
        {'B0', 'B1', 'B2', 'P', 'full'},
        'STM32 replay modes changed')
    _require(hardware_acceptance['energy'] == 'NOT_MEASURED',
             'STM32 energy unexpectedly has a measurement')
    for figure in SOURCE_FILES:
        if figure.startswith('figures/'):
            _require((root / figure).stat().st_size > 0,
                     f'empty figure: {figure}')
            if figure.endswith('.svg'):
                _require('<svg' in (root / figure).read_text(encoding='utf-8'),
                         f'invalid SVG: {figure}')
    p6_hashed = {
        'reports/p6_summary.csv': 'summary',
        'reports/p6_seed_metrics.csv': 'seed_metrics',
        'reports/p6_robustness.csv': 'report_robustness',
        'reports/p6_paired_effects.csv': 'report_effects',
    }
    for path, key in p6_hashed.items():
        _require(_matches_sha256_text_variant(
            root / path, p6_acceptance['hashes'][key]),
            f'P6 source hash mismatch: {path}')
    for stem in FIGURE_STEMS:
        for suffix in FIGURE_SUFFIXES:
            name = f'{stem}.{suffix}'
            _require(_matches_sha256_text_variant(
                root / 'figures' / name, p6_acceptance['hashes'][name]),
                f'P6 figure hash mismatch: {name}')
    return (
        p6_acceptance,
        p7_acceptance,
        m5_acceptance,
        hardware_acceptance,
    )


def _main_rows(summary):
    rows = []
    variants = {variant: index for index, variant in enumerate(VARIANTS)}
    for source in sorted(summary, key=lambda row: (
            DATASETS.index(row['dataset']), variants[row['variant']],
            float(row['risk_level']))):
        is_null = source['variant'] in {'B2', 'P'}
        rows.append({
            'dataset': source['dataset'],
            'risk_level': _risk_label(source['risk_level']),
            'variant': source['variant'],
            'seed_count': source['seed_count'],
            'null_count': source['null_count'],
            'null_rate': _fmt(source['null_rate']),
            'accuracy': _fmt(source['accuracy_mean']),
            'accuracy_ci95': _interval(
                source['accuracy_ci_low'], source['accuracy_ci_high']),
            'acceptance': _fmt(source['acceptance_mean']),
            'acceptance_ci95': _interval(
                source['acceptance_ci_low'], source['acceptance_ci_high']),
            'selective_risk': 'NULL' if is_null else _fmt(
                source['selective_risk_mean']),
            'selective_risk_ci95': 'NULL' if is_null else _interval(
                source['selective_risk_ci_low'],
                source['selective_risk_ci_high']),
            'mean_total_macs': _fmt(source['mean_total_macs_mean'], 1),
            'host_p95_ms': _fmt(source['host_p95_ms_mean']),
            'risk_violation_frequency': _fmt(
                source['risk_violation_frequency']),
        })
    primary = [row for row in rows if row['risk_level'] == '0.10']
    _require(len(primary) == 8, 'primary result table must contain eight rows')
    for row in primary:
        if row['variant'] in {'B2', 'P'}:
            _require(row['acceptance'] == '0.0000',
                     'NULL policy has nonzero acceptance')
            _require(row['selective_risk'] == 'NULL',
                     'NULL policy has selective risk')
            _require(row['null_rate'] == '1.0000',
                     'NULL policy does not carry a 100 percent null rate')
    return primary, rows


def _robustness_rows(source_rows):
    order = {value: index for index, value in enumerate(DATASETS)}
    variants = {value: index for index, value in enumerate(VARIANTS)}
    rows = []
    for source in source_rows:
        is_null = source['variant'] in {'B2', 'P'}
        rows.append({
            'dataset': source['dataset'],
            'risk_level': _risk_label(source['risk_level']),
            'condition': source['condition'],
            'variant': source['variant'],
            'seed_count': source['seed_count'],
            'null_count': source['null_count'],
            'null_rate': _fmt(source['null_rate']),
            'accuracy': _fmt(source['accuracy_mean']),
            'accuracy_ci95': _interval(
                source['accuracy_ci_low'], source['accuracy_ci_high']),
            'acceptance': _fmt(source['acceptance_mean']),
            'acceptance_ci95': _interval(
                source['acceptance_ci_low'], source['acceptance_ci_high']),
            'selective_risk': 'NULL' if is_null else _fmt(
                source['selective_risk_mean']),
            'selective_risk_ci95': 'NULL' if is_null else _interval(
                source['selective_risk_ci_low'],
                source['selective_risk_ci_high']),
            'aurc': _fmt(source['aurc_mean']),
        })
    return sorted(rows, key=lambda row: (
        order[row['dataset']], row['risk_level'], row['condition'],
        variants[row['variant']]))


def _effect_rows(source_rows):
    rows = []
    for source in source_rows:
        rows.append({
            'dataset': source['dataset'],
            'risk_level': _risk_label(source['risk_level']),
            'comparison': source['comparison'],
            'metric': source['metric'],
            'paired_n': source['paired_n'],
            'mean_difference': _fmt(source['mean_difference']),
            'ci95': _interval(source['ci_low'], source['ci_high']),
            'cohens_dz': _fmt(source['cohens_dz']),
            'p_value': _fmt(source['paired_t_p_value']),
        })
    return rows


def _hardware_rows(p7, hardware):
    firmware = hardware['firmware']
    replay = hardware['replay']
    sample = hardware['metrics']
    cycle_text = (
        f"B2 mean={sample['B2']['mean_cycles']:.0f}; "
        f"P mean={sample['P']['mean_cycles']:.0f}"
    )
    latency_text = (
        f"B2 mean={sample['B2']['mean_latency_ms_nominal']:.3f}; "
        f"P mean={sample['P']['mean_latency_ms_nominal']:.3f}"
    )
    observed_sram = (
        int(firmware['static_sram_bytes'])
        + int(replay['stack_high_water_max_bytes'])
    )
    values = (
        ('flash_bytes', firmware['flash_bytes'], 'bytes', 'MEASURED_FROM_ELF'),
        ('flash_limit_bytes', p7['flash_limit_bytes'], 'bytes', 'DEVICE_LIMIT'),
        ('static_sram_bytes', firmware['static_sram_bytes'], 'bytes',
         'MEASURED_FROM_ELF'),
        ('sram_limit_bytes', p7['sram_limit_bytes'], 'bytes', 'DEVICE_LIMIT'),
        ('reserved_stack_bytes', firmware['reserved_stack_bytes'], 'bytes',
         'LINKER_RESERVE'),
        ('stack_high_water', replay['stack_high_water_max_bytes'], 'bytes',
         'MEASURED_SRAM_PAINT'),
        ('observed_sram_ceiling', observed_sram, 'bytes',
         'STATIC_PLUS_STACK_HIGH_WATER'),
        ('quantized_weight_payload_bytes',
         p7['quantized_weight_payload_bytes'], 'bytes', 'MEASURED_EXPORT'),
        ('programmed', 'YES', '', 'HARDWARE_PROGRAM_VERIFY'),
        ('on_device_parity',
         f"{replay['completed']}/{replay['measurements']}", 'calls',
         'FROZEN_C_DECISION_PARITY'),
        ('clock_hz', replay['clock_hz'], 'Hz',
         'READ_FROM_FIRMWARE_RCC_STATE'),
        ('cycles', cycle_text, 'cycles', 'MEASURED_DWT'),
        ('latency', latency_text, 'ms', 'DERIVED_FROM_CLOCK'),
        ('p_vs_b2_mean_cycles_percent',
         _fmt(hardware['interpretation']['P_vs_B2_mean_cycles_percent'], 2),
         '%', 'MEASURED_DWT_RATIO'),
        ('b2_coverage', _fmt(sample['B2']['coverage']), '',
         'DEVICE_REPLAY_DESCRIPTIVE'),
        ('p_coverage', _fmt(sample['P']['coverage']), '',
         'DEVICE_REPLAY_DESCRIPTIVE'),
        ('b2_selective_risk', _fmt(sample['B2']['selective_risk']), '',
         'DEVICE_REPLAY_DESCRIPTIVE'),
        ('p_selective_risk', _fmt(sample['P']['selective_risk']), '',
         'DEVICE_REPLAY_DESCRIPTIVE'),
        ('energy', 'NOT_MEASURED', '', 'NOT_MEASURED'),
    )
    return [
        {'resource': name, 'value': str(value), 'unit': unit, 'status': status}
        for name, value, unit, status in values
    ]


def _motionsense_rows(m5):
    rows = []
    for variant in VARIANTS:
        values = m5['variant_summary'][variant]
        null_count = values.get('null_count')
        rows.append({
            'variant': variant,
            'seed_count': str(len(m5['seeds'])),
            'accuracy_mean': _fmt(values['accuracy']['mean']),
            'accuracy_std': _fmt(values['accuracy']['std']),
            'acceptance_mean': _fmt(values['acceptance_rate']['mean']),
            'acceptance_std': _fmt(values['acceptance_rate']['std']),
            'selective_risk_mean': _fmt(
                values['selective_risk']['mean']),
            'selective_risk_std': _fmt(values['selective_risk']['std']),
            'mean_total_macs_mean': _fmt(
                values['mean_total_macs']['mean'], 2),
            'mean_total_macs_std': _fmt(
                values['mean_total_macs']['std'], 2),
            'cic_null_count': '' if null_count is None else str(null_count),
            'cic_null_rate': '' if null_count is None else _fmt(
                values.get('null_rate')),
        })
    return rows


def _experiment_rows(p6, p2, p3, p5, p7, config_text):
    seed_text = ','.join(str(seed) for seed in p6['seeds'])
    risk_text = ','.join(f'{risk:.2f}' for risk in sorted(
        p6['risk_protocols'], reverse=True))
    delta_match = re.search(r'^delta:\s*([0-9.]+)', config_text, re.MULTILINE)
    thread_match = re.search(r'^threads:\s*([0-9]+)', config_text, re.MULTILINE)
    threshold_match = re.search(r'^thresholds:\s*\[([^\]]+)\]',
                                config_text, re.MULTILINE)
    _require(delta_match and thread_match and threshold_match,
             'P6 config lacks delta, threads or threshold grid')
    delta = float(delta_match.group(1))
    threads = int(thread_match.group(1))
    threshold_count = len(threshold_match.group(1).split(','))
    return [
        {'parameter': 'datasets', 'value': 'UCI-HAR, WISDM',
         'source': 'reports/p6_acceptance.json'},
        {'parameter': 'seeds', 'value': seed_text,
         'source': 'reports/p6_acceptance.json'},
        {'parameter': 'risk_levels', 'value': risk_text,
         'source': 'reports/p6_acceptance.json'},
        {'parameter': 'delta', 'value': f'{delta:.2f}',
         'source': 'configs/p6.yaml'},
        {'parameter': 'threshold_candidates', 'value': str(threshold_count),
         'source': 'configs/p6.yaml'},
        {'parameter': 'cpu_threads', 'value': str(threads),
         'source': 'configs/p6.yaml'},
        {'parameter': 'backbone_parameters',
         'value': str(p2['metrics']['parameters']),
         'source': 'reports/p2_acceptance.json'},
        {'parameter': 'router_parameters',
         'value': str(p3['metrics']['parameters']),
         'source': 'reports/p3_acceptance.json'},
        {'parameter': 'model_select_windows',
         'value': str(p5['model_select_count']),
         'source': 'reports/p5_acceptance.json'},
        {'parameter': 'cic_calibration_windows',
         'value': str(p5['cic_cal_count']),
         'source': 'reports/p5_acceptance.json'},
        {'parameter': 'firmware_scope',
         'value': p7['firmware_scope'],
         'source': 'reports/p7_acceptance.json'},
    ]


def _dataset_rows(p1):
    rows = []
    for dataset in DATASETS:
        record = p1['datasets'][dataset]
        counts = record['counts']
        absent = ','.join(str(value) for value in
                          record['absent_classes']['router_fit']) or 'none'
        rows.append({
            'dataset': dataset,
            'windows': str(record['shape'][0]),
            'channels': str(record['shape'][1]),
            'window_length': str(record['shape'][2]),
            'train': str(counts['train']),
            'router_fit': str(counts['router_fit']),
            'model_select': str(counts['model_select']),
            'cic_cal': str(counts['cic_cal']),
            'test': str(counts['test']),
            'subject_disjoint': str(
                record['audit']['subject_disjoint']).lower(),
            'missing_router_classes': absent,
        })
    return rows


def _claim_evidence_rows(p7, m5, hardware):
    criteria = m5['criteria']
    return [
        {
            'claim': 'five-seed final-test comparison',
            'status': 'SUPPORTED_WITH_LIMITS',
            'evidence': 'reports/p6_acceptance.json',
        },
        {
            'claim': 'B1 improves over B0',
            'status': 'NOT_ESTABLISHED',
            'evidence': 'reports/p6_paired_effects.csv',
        },
        {
            'claim': 'non-NULL B2/P CIC certification',
            'status': 'NOT_SUPPORTED',
            'evidence': 'reports/p6_summary.csv',
        },
        {
            'claim': 'IID risk guarantee for dependent HAR windows',
            'status': 'NOT_SUPPORTED',
            'evidence': 'docs/statistical_assumptions.md',
        },
        {
            'claim': 'deployment-grade WISDM protocol',
            'status': 'NOT_ESTABLISHED',
            'evidence': 'reports/p6_results.md',
        },
        {
            'claim': 'Cortex-M3 software compatibility and host parity',
            'status': 'SUPPORTED_SOFTWARE_ONLY',
            'evidence': 'reports/p7_acceptance.json',
        },
        {
            'claim': 'STM32 independent full replay parity',
            'status': 'SUPPORTED',
            'evidence': (
                'reports/stm32_selected_device_acceptance.json'),
        },
        {
            'claim': 'STM32 DWT cycles and derived latency',
            'status': 'SUPPORTED_WITH_SCOPE',
            'evidence': (
                'reports/stm32_selected_device_acceptance.json'),
        },
        {
            'claim': 'STM32 on-device energy',
            'status': hardware['energy'],
            'evidence': (
                'reports/stm32_selected_device_acceptance.json'),
        },
        {
            'claim': 'MotionSense P acceptance and MAC direction',
            'status': (
                'SUPPORTED_IN_4_OF_5_SEEDS'
                if criteria['P-B2 acceptance > 0'] == 4
                and criteria['P-B2 mean MACs < 0'] == 4
                else 'NOT_SUPPORTED'
            ),
            'evidence': 'reports/m5_motionsense_five_seed_acceptance.json',
        },
        {
            'claim': 'MotionSense stable relative selective-risk improvement',
            'status': (
                'SUPPORTED_IN_AT_LEAST_4_OF_5_SEEDS'
                if criteria['P-B2 selective risk < 0'] >= 4
                else 'NOT_SUPPORTED'
            ),
            'evidence': 'reports/m5_motionsense_five_seed_acceptance.json',
        },
        {
            'claim': 'MotionSense B2/P CIC non-NULL',
            'status': (
                'NON_NULL_WITHOUT_RISK_CERTIFICATE'
                if criteria['B2 and P CIC non-NULL'] == 5
                else 'INCOMPLETE'
            ),
            'evidence': 'reports/m5_motionsense_five_seed_acceptance.json',
        },
    ]


def _license_rows(source_manifest, p7):
    rows = []
    names = {
        'data/raw/eefp.zip': 'EEFP official code',
        'data/raw/eefp.pdf': 'EEFP paper',
        'data/raw/cic.pdf': 'CIC paper',
        'data/raw/uci_har.zip': 'UCI-HAR dataset',
        'data/raw/wisdm.tar.gz': 'WISDM dataset',
        'data/raw/motionsense_A_DeviceMotion_data.zip': 'MotionSense dataset',
    }
    revisions = {
        'data/raw/eefp.zip': source_manifest.get('eefp_commit', ''),
        'data/raw/eefp.pdf': 'MLR Proceedings v306',
        'data/raw/cic.pdf': 'Stats 9(5):109',
        'data/raw/uci_har.zip': '',
        'data/raw/wisdm.tar.gz': 'v1.1',
        'data/raw/motionsense_A_DeviceMotion_data.zip':
            '261cb0d60611a049ab38127738e42cc510ed50f4',
    }
    for source in source_manifest['sources']:
        normalized = source['file'].replace('\\', '/')
        rows.append({
            'component': names[normalized],
            'license': source['license'],
            'revision': revisions[normalized],
            'source': source['url'],
        })
    for key, label in (('cmsis_nn', 'ARM CMSIS-NN'),
                       ('tflite_micro', 'TensorFlow Lite Micro')):
        source = p7[key]
        rows.append({
            'component': label,
            'license': source['license'],
            'revision': source['observed_head'],
            'source': source['url'],
        })
    rows.append({
        'component': 'FERC-TinyML repository',
        'license': 'NO LICENSE FILE OR SPDX GRANT DECLARED',
        'revision': '',
        'source': 'local repository',
    })
    return rows


def _svg(title, height, body):
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" '
        f'viewBox="0 0 960 {height}" role="img" '
        f'aria-labelledby="title">\n'
        f'  <title id="title">{escape(title)}</title>\n'
        '  <rect width="960" height="100%" fill="#ffffff"/>\n'
        + '\n'.join(f'  {line}' for line in body)
        + '\n</svg>\n'
    )


def _method_svg():
    boxes = (
        (30, 75, 170, 76, 'Subject-disjoint data', '#dbeafe'),
        (235, 75, 170, 76, 'FP32 + QAT + INT8', '#e0f2fe'),
        (440, 75, 170, 76, 'EEFP route fit', '#ede9fe'),
        (645, 75, 170, 76, 'CIC calibration', '#fef3c7'),
        (30, 195, 170, 76, 'Frozen final test', '#dcfce7'),
        (235, 195, 170, 76, 'B0 / B1 / B2 / P', '#f1f5f9'),
        (440, 195, 170, 76, 'Empirical metrics', '#e2e8f0'),
        (645, 195, 170, 76, 'INT8 C export', '#fce7f3'),
        (850, 195, 80, 76, 'Cortex-M3 link', '#fee2e2'),
    )
    body = [
        '<text x="30" y="32" font-family="Arial" font-size="22" '
        'font-weight="bold">FERC-TinyML evidence flow</text>',
        '<text x="30" y="55" font-family="Arial" font-size="13" '
        'fill="#475569">Committed results are the source of paper artifacts; '
        'hardware measurements remain separate.</text>',
    ]
    for x, y, width, height, label, color in boxes:
        body.extend((
            f'<rect x="{x}" y="{y}" width="{width}" height="{height}" rx="10" '
            f'fill="{color}" stroke="#334155" stroke-width="1.5"/>',
            f'<text x="{x+width/2}" y="{y+height/2+5}" text-anchor="middle" '
            f'font-family="Arial" font-size="14">{escape(label)}</text>',
        ))
    for x1, x2, y in ((200, 235, 113), (405, 440, 113), (610, 645, 113),
                      (115, 115, 151), (200, 235, 233), (405, 440, 233),
                      (610, 645, 233), (815, 850, 233)):
        body.append(
            f'<line x1="{x1}" y1="{y}" x2="{x2}" y2="{y}" '
            'stroke="#334155" stroke-width="2" marker-end="url(#arrow)"/>')
    body.insert(
        2,
        '<defs><marker id="arrow" markerWidth="8" markerHeight="8" '
        'refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" '
        'fill="#334155"/></marker></defs>')
    body.append(
        '<text x="30" y="325" font-family="Arial" font-size="13" '
        'fill="#047857">STM32 programming, complete-policy parity, DWT '
        'cycles and stack high-water are measured; energy is '
        'NOT_MEASURED.</text>')
    return _svg('FERC-TinyML evidence flow', 350, body)


def _claim_svg(p7, m5, hardware):
    criteria = m5['criteria']
    rows = (
        ('Five-seed empirical comparison', 'SUPPORTED WITH LIMITS', '#dcfce7'),
        ('UCI dependent-window CIC guarantee', 'NOT SUPPORTED', '#fee2e2'),
        ('UCI/WISDM B2/P CIC', 'NULL IN ALL ROWS', '#fef3c7'),
        ('WISDM deployment-grade protocol', 'NOT ESTABLISHED', '#fef3c7'),
        ('MotionSense acceptance and MAC direction',
         f'{criteria["P-B2 acceptance > 0"]}/5 AND '
         f'{criteria["P-B2 mean MACs < 0"]}/5',
         '#dcfce7'),
        ('MotionSense relative risk improvement',
         f'{criteria["P-B2 selective risk < 0"]}/5',
         '#fee2e2'),
        ('MotionSense B2/P CIC non-NULL',
         f'{criteria["B2 and P CIC non-NULL"]}/5; NO RISK CERTIFICATE',
         '#dbeafe'),
        ('STM32 independent full replay',
         '23,490/23,490 FROZEN C CALLS', '#dcfce7'),
        ('STM32 execution cost',
         'P 0.98% MORE MEAN CYCLES THAN B2', '#fef3c7'),
        ('STM32 energy', hardware['energy'], '#fee2e2'),
    )
    body = [
        '<text x="30" y="34" font-family="Arial" font-size="22" '
        'font-weight="bold">Claim status matrix</text>',
    ]
    y = 62
    for claim, status, color in rows:
        body.extend((
            f'<rect x="30" y="{y}" width="900" height="46" rx="7" '
            f'fill="{color}" stroke="#64748b"/>',
            f'<text x="48" y="{y+29}" font-family="Arial" font-size="15">'
            f'{escape(claim)}</text>',
            f'<text x="910" y="{y+29}" text-anchor="end" '
            f'font-family="Arial" font-size="14" font-weight="bold">'
            f'{escape(status)}</text>',
        ))
        y += 55
    return _svg('Claim status matrix', 675, body)


def _hardware_svg(p7, hardware):
    firmware = hardware['firmware']
    replay = hardware['replay']
    sample = hardware['metrics']
    flash = firmware['flash_bytes'] / p7['flash_limit_bytes']
    sram = firmware['static_sram_bytes'] / p7['sram_limit_bytes']
    body = [
        '<text x="30" y="34" font-family="Arial" font-size="22" '
        'font-weight="bold">STM32F103C8T6 measured deployment audit</text>',
        '<text x="30" y="58" font-family="Arial" font-size="13" '
        'fill="#475569">Flash/SRAM from linked ELF; stack and execution from device.'
        '</text>',
        '<text x="30" y="116" font-family="Arial" font-size="15">Flash</text>',
        '<rect x="150" y="98" width="620" height="30" rx="5" '
        'fill="#e2e8f0" stroke="#64748b"/>',
        f'<rect x="150" y="98" width="{620*flash:.2f}" height="30" rx="5" '
        'fill="#2563eb"/>',
        f'<text x="790" y="120" font-family="Arial" font-size="14">'
        f'{firmware["flash_bytes"]} / {p7["flash_limit_bytes"]} bytes</text>',
        '<text x="30" y="190" font-family="Arial" font-size="15">'
        'Static SRAM</text>',
        '<rect x="150" y="172" width="620" height="30" rx="5" '
        'fill="#e2e8f0" stroke="#64748b"/>',
        f'<rect x="150" y="172" width="{620*sram:.2f}" height="30" rx="5" '
        'fill="#059669"/>',
        f'<text x="790" y="194" font-family="Arial" font-size="14">'
        f'{firmware["static_sram_bytes"]} / {p7["sram_limit_bytes"]} bytes</text>',
        f'<text x="30" y="240" font-family="Arial" font-size="14">'
        f'Stack high-water: {replay["stack_high_water_max_bytes"]} bytes '
        f'(reserve {firmware["reserved_stack_bytes"]} bytes)</text>',
        '<text x="30" y="274" font-family="Arial" font-size="14">'
        f'B2 mean/p95: {sample["B2"]["mean_cycles"]:.0f}/'
        f'{sample["B2"]["p95_cycles"]:.0f} cycles; '
        f'{sample["B2"]["mean_latency_ms_nominal"]:.2f}/'
        f'{sample["B2"]["p95_latency_ms_nominal"]:.2f} ms</text>',
        '<text x="30" y="303" font-family="Arial" font-size="14">'
        f'P mean/p95: {sample["P"]["mean_cycles"]:.0f}/'
        f'{sample["P"]["p95_cycles"]:.0f} cycles; '
        f'{sample["P"]["mean_latency_ms_nominal"]:.2f}/'
        f'{sample["P"]["p95_latency_ms_nominal"]:.2f} ms</text>',
        '<text x="30" y="342" font-family="Arial" font-size="14">'
        'Replay parity: '
        f'{replay["completed"]}/{replay["measurements"]} frozen C calls; '
        'zero mismatches.</text>',
        '<text x="30" y="376" font-family="Arial" font-size="15" '
        'font-weight="bold" fill="#b91c1c">Energy: NOT_MEASURED; '
        'milliseconds are derived from device-reported 72 MHz clock.</text>',
    ]
    return _svg('STM32 measured deployment audit', 400, body)


def _copy_figures(root, output_root):
    for stem in FIGURE_STEMS:
        for suffix in FIGURE_SUFFIXES:
            source = root / 'figures' / f'{stem}.{suffix}'
            target = output_root / 'papers' / 'figures' / source.name
            target.parent.mkdir(parents=True, exist_ok=True)
            if suffix == 'svg':
                target.write_bytes(source.read_bytes().replace(b'\r\n', b'\n'))
            else:
                shutil.copyfile(source, target)


def _write_summary(root, output_root, main, hardware, m5):
    def lookup(dataset, variant):
        return next(row for row in main
                    if row['dataset'] == dataset and row['variant'] == variant)
    uci_b0 = lookup('uci_har', 'B0')
    uci_b1 = lookup('uci_har', 'B1')
    wis_b0 = lookup('wisdm', 'B0')
    wis_b1 = lookup('wisdm', 'B1')
    ms = m5['variant_summary']
    ms_effects = m5['subject_cluster_bootstrap']
    ms_criteria = m5['criteria']
    hardware_text = '\n'.join(
        f"| `{row['resource']}` | {row['value']} | {row['unit']} | "
        f"{row['status']} |" for row in hardware)
    hardware_lookup = {row['resource']: row['value'] for row in hardware}
    p_vs_b2_cycles = float(
        hardware_lookup['p_vs_b2_mean_cycles_percent'])
    external_lines = (
        root / 'reports/external_comparison_results.md').read_text(
            encoding='utf-8').splitlines()
    header_index = next(
        index for index, line in enumerate(external_lines)
        if line.startswith('| Method | Class | Accuracy |'))
    external_rows = []
    for line in external_lines[header_index + 2:]:
        if not line.startswith('|'):
            break
        method, category, accuracy, acceptance, risk, macs, null_seeds = [
            value.strip() for value in line.strip('|').split('|')]
        external_rows.append({
            'method': method,
            'category': category,
            'accuracy': accuracy,
            'acceptance_rate': acceptance,
            'selective_risk': risk,
            'mean_macs': macs,
            'null_seeds': null_seeds,
        })
    external_evidence = _read_json(
        root / 'reports/external_comparison_evidence.json')
    _require(len(external_rows) == 5,
             'External comparison must contain five method classes')
    p_values = m5['variant_summary']['P']
    laplace_row = next(
        row for row in external_rows
        if row['method'] == 'laplace_redux_adaptation')
    method_display = {
        'branchynet': 'BranchyNet adaptation',
        'selectivenet_adaptation': 'SelectiveNet-style adaptation',
        'laplace_redux_adaptation': 'Last-layer Laplace adaptation',
        'eefp_correction': 'EEFP correction',
        'sgr': 'SGR',
    }
    category_display = {
        'heuristic_early_exit': 'Heuristic early exit',
        'coverage_constrained_selection_head':
            'Coverage-constrained selection',
        'bayesian_uncertainty': 'Bayesian uncertainty',
        'cost_aware_failure_prediction': 'Cost-aware failure prediction',
        'post_hoc_risk_control': 'Post-hoc risk control',
    }
    external_text = '\n'.join(
        f"| {category_display[row['category']]} | "
        f"{method_display[row['method']]} | {row['accuracy']} | "
        f"{row['acceptance_rate']} | {row['selective_risk']} | "
        f"{float(row['mean_macs']):,.2f} |"
        for row in external_rows
    )
    laplace_extra_macs = (
        float(laplace_row['mean_macs'])
        - float(p_values['mean_total_macs']['mean']))
    p_acceptance = _fmt(p_values['acceptance_rate']['mean'])
    p_risk = _fmt(p_values['selective_risk']['mean'])
    p_macs = _fmt(p_values['mean_total_macs']['mean'], 2)
    text = f'''# FERC-TinyML results summary

Generated from committed, SHA256-indexed result files. Primary risk target is
epsilon = 0.10; epsilon = 0.05 is a sensitivity analysis.

## Main final-test results

| Dataset | Variant | Accuracy | 95% CI | Acceptance | Selective risk | Null rate |
|---|---|---:|---:|---:|---:|---:|
| UCI-HAR | B0 | {uci_b0['accuracy']} | {uci_b0['accuracy_ci95']} | {uci_b0['acceptance']} | {uci_b0['selective_risk']} | {uci_b0['null_rate']} |
| UCI-HAR | B1 | {uci_b1['accuracy']} | {uci_b1['accuracy_ci95']} | {uci_b1['acceptance']} | {uci_b1['selective_risk']} | {uci_b1['null_rate']} |
| WISDM | B0 | {wis_b0['accuracy']} | {wis_b0['accuracy_ci95']} | {wis_b0['acceptance']} | {wis_b0['selective_risk']} | {wis_b0['null_rate']} |
| WISDM | B1 | {wis_b1['accuracy']} | {wis_b1['accuracy_ci95']} | {wis_b1['acceptance']} | {wis_b1['selective_risk']} | {wis_b1['null_rate']} |

B2 and P are NULL for both datasets in all five seeds. Their acceptance is
zero and selective risk is undefined, not imputed.

## MotionSense five-seed confirmation

Status: `{m5['study_status']}`. The study evaluates
{m5['test_windows']:,} dependent held-out windows across five seeds and five
subjects. B2 and P CIC are non-NULL in
{ms_criteria['B2 and P CIC non-NULL']}/5 seeds.

| Variant | Accuracy | Acceptance | Selective risk | Mean total MACs |
|---|---:|---:|---:|---:|
| B2 | {_fmt(ms['B2']['accuracy']['mean'])} | {_fmt(ms['B2']['acceptance_rate']['mean'])} | {_fmt(ms['B2']['selective_risk']['mean'])} | {_fmt(ms['B2']['mean_total_macs']['mean'], 2)} |
| P | {_fmt(ms['P']['accuracy']['mean'])} | {_fmt(ms['P']['acceptance_rate']['mean'])} | {_fmt(ms['P']['selective_risk']['mean'])} | {_fmt(ms['P']['mean_total_macs']['mean'], 2)} |

P acceptance improves versus B2 in {ms_criteria['P-B2 acceptance > 0']}/5
seeds; mean MACs improve in {ms_criteria['P-B2 mean MACs < 0']}/5 seeds.
Relative selective risk improves in only
{ms_criteria['P-B2 selective risk < 0']}/5 seeds, so the predeclared stability
gate fails. The subject-cluster P-B2 acceptance effect is
{_fmt(ms_effects['acceptance_rate']['mean'])}
({_interval(ms_effects['acceptance_rate']['ci_low'], ms_effects['acceptance_rate']['ci_high'])}),
the empirical risk effect is {_fmt(ms_effects['selective_risk']['mean'])}
({_interval(ms_effects['selective_risk']['ci_low'], ms_effects['selective_risk']['ci_high'])}),
and the MAC effect is {_fmt(ms_effects['mean_total_macs']['mean'], 2)}
({_interval(ms_effects['mean_total_macs']['ci_low'], ms_effects['mean_total_macs']['ci_high'], 2)}).
These intervals condition on five fixed seeds and remain descriptive.

## Five-class external ablation extension

Source revision `{external_evidence['source_commit']}`; dependent
MotionSense test cohort and seeds 42-46.

| Method class | Method | Accuracy | Acceptance | Empirical risk | Mean MACs |
|---|---|---:|---:|---:|---:|
{external_text}

Compared with internal P (acceptance {p_acceptance}, risk {p_risk}, {p_macs}
MACs), the Laplace adaptation has slightly higher acceptance and lower empirical risk but
executes full depth, adding {laplace_extra_macs:,.2f} analytic MACs. Five
external classes now execute, but the extension reuses already inspected test
subjects, carries no IID HAR guarantee and does not provide device timing or
energy evidence.

## Evidence boundaries

- B1 has higher mean overall accuracy than B0 on UCI-HAR, but lower acceptance.
  The paired five-seed result is descriptive and does not establish superiority.
- No B0/B1 final-test risk reaches the requested epsilon in any seed, so no
  CIC risk-control claim is supported.
- CIC returns NULL for all B2/P rows. The real dependent UCI windows do not
  receive an IID finite-sample guarantee.
- WISDM remains limited by its router-fit class support and timestamp-derived
  protocol; its result is a cross-dataset stress check.
- MotionSense supports an acceptance/computation benefit direction but not a
  stable relative selective-risk reduction. Its overlapping windows carry no
  IID finite-sample certificate.
- MCU Flash/SRAM values are link-time. Stack high-water, DWT cycles and
  clock-derived latency are device measurements. Energy remains
  `NOT_MEASURED`.

## Hardware boundary

| Resource | Value | Unit | Status |
|---|---:|---|---|
{hardware_text}

P mean cycles are {p_vs_b2_cycles:.2f}% higher than B2 on the full frozen
device replay. This device result does not support a P-over-B2 speed claim.
Device coverage and selective risk are descriptive on dependent windows and
do not constitute an IID risk guarantee.

## Sources

- `reports/p6_summary.csv`, `reports/p6_seed_metrics.csv`,
  `reports/p6_robustness.csv`, `reports/p6_paired_effects.csv`.
- `reports/m5_motionsense_five_seed_acceptance.json`,
  `reports/m5_motionsense_results.md`.
- `reports/external_comparison_results.md`,
  `reports/all_method_comparison.csv`,
  `reports/external_comparison_evidence.json`.
- `reports/p7_acceptance.json`, `reports/p7_resource_audit.log`.
- `docs/p6_method.md`, `docs/p7_method.md`, `docs/statistical_assumptions.md`.
'''
    _write_text(output_root / 'reports/results_summary.md', text)


def _write_contributions(effects, output_root, m5, hardware):
    effect = next(row for row in effects
                  if row['dataset'] == 'uci_har'
                  and row['risk_level'] == '0.10'
                  and row['comparison'] == 'B1-B0'
                  and row['metric'] == 'accuracy')
    acceptance = next(row for row in effects
                      if row['dataset'] == 'uci_har'
                      and row['risk_level'] == '0.10'
                      and row['comparison'] == 'B1-B0'
                      and row['metric'] == 'acceptance')
    risk = next(row for row in effects
                if row['dataset'] == 'uci_har'
                and row['risk_level'] == '0.10'
                and row['comparison'] == 'B1-B0'
                and row['metric'] == 'selective_risk')
    criteria = m5['criteria']
    text = f'''# Conditional paper contributions draft

This is conditional language for internal manuscript planning. It does not
establish superiority, priority or a risk guarantee.

## C1: auditable integration of existing components

We construct an auditable pipeline that combines a TinyHAR-UQ-inspired common
INT8 multi-exit backbone with an EEFP-related routing adaptation and complete
frozen-path CIC calibration. TinyHAR-UQ remains cited as inspiration because
its exact architecture and streaming controller were unavailable. EEFP and CIC
remain attributed to their original authors.

## C2: five-seed empirical comparison with explicit NULL accounting

Under subject-disjoint final-test evaluation, the UCI-HAR paired B1-B0
descriptive difference is {effect['mean_difference']} overall accuracy
(95% CI {effect['ci95']}), {acceptance['mean_difference']} acceptance
(95% CI {acceptance['ci95']}) and {risk['mean_difference']} selective risk
(95% CI {risk['ci95']}). The small five-seed sample, dependent windows and
multiple comparisons do not establish superiority.

## C3: diagnostic negative result for terminal certification

The predeclared CIC procedure returns NULL for every B2 and P run on both
datasets. We report zero acceptance and undefined selective risk rather than
retuning on final test or replacing NULL with the heuristic threshold. This
negative result isolates the gap between uncertainty ranking and finite-sample
single-label risk certification.

## C4: fresh-dataset mixed confirmation

On MotionSense, P improves acceptance versus B2 in
{criteria['P-B2 acceptance > 0']}/5 seeds and lowers mean MACs in
{criteria['P-B2 mean MACs < 0']}/5 seeds, while relative selective risk
improves in only {criteria['P-B2 selective risk < 0']}/5. Both B2/P policies
remain empirically below the 0.10 target on the five-seed mean, but the
predeclared stability gate fails. This is evidence for a budget-aware
acceptance trade-off, not evidence of stable risk superiority.

## C5: reproducible software deployment artifact

The MotionSense seed-42 complete Q15 B0/B1/B2/P policy is linked for
Cortex-M3 within the 64 KiB Flash and 20 KiB SRAM budgets. Device programming
and verification passed. All
{hardware['replay']['completed']:,}/{hardware['replay']['measurements']:,}
fixed replay calls match the host-C policy; maximum stack high-water is
{hardware['replay']['stack_high_water_max_bytes']} of
{hardware['firmware']['reserved_stack_bytes']} reserved bytes.

Average timing over all fixed windows is
{hardware['metrics']['B2']['mean_latency_ms_nominal']:.3f}
ms for B2 and
{hardware['metrics']['P']['mean_latency_ms_nominal']:.3f}
ms for P at the reported
{hardware['replay']['clock_hz'] / 1_000_000:.0f} MHz clock. P uses
{hardware['interpretation']['P_vs_B2_mean_cycles_percent']:.2f}% more mean
cycles than B2, so the device evidence does not support a P-over-B2 speed
claim. Energy remains `NOT_MEASURED`, and these device timings do not replace
the five-seed statistical result.

## Unsupported claims

- No state-of-the-art or universal TinyHAR-UQ improvement claim.
- No finite-sample risk guarantee for dependent HAR windows or OOD data.
- No on-device energy claim.
- No claim that the MotionSense selective-risk reduction is stable.
'''
    _write_text(output_root / 'docs/paper_contributions_draft.md', text)


def build_paper_artifacts(root, output_root=None):
    """Validate committed evidence and write all deterministic P8 artifacts."""
    root = Path(root).resolve()
    output_root = Path(output_root or root).resolve()
    p6, p7, m5, hardware_acceptance = _validate_sources(root)
    summary = _read_csv(
        root / 'reports/p6_summary.csv', SUMMARY_HEADERS,
        EXPECTED_COUNTS['main_summary_rows'])
    robustness = _read_csv(
        root / 'reports/p6_robustness.csv', ROBUSTNESS_HEADERS,
        EXPECTED_COUNTS['robustness_rows'])
    effects_source = _read_csv(
        root / 'reports/p6_paired_effects.csv', EFFECT_HEADERS,
        EXPECTED_COUNTS['paired_effect_rows'])
    seed_metrics = _read_csv(
        root / 'reports/p6_seed_metrics.csv', SEED_HEADERS,
        EXPECTED_COUNTS['seed_metric_rows'])
    _require({row['variant'] for row in seed_metrics} == set(VARIANTS),
             'seed metrics do not contain exactly B0/B1/B2/P')
    _require({row['dataset'] for row in seed_metrics} == set(DATASETS),
             'seed metrics do not contain exactly UCI-HAR/WISDM')

    main, sensitivity = _main_rows(summary)
    robustness_rows = _robustness_rows(robustness)
    effects = _effect_rows(effects_source)
    hardware = _hardware_rows(p7, hardware_acceptance)
    motionsense = _motionsense_rows(m5)
    p2 = _read_json(root / 'reports/p2_acceptance.json')
    p3 = _read_json(root / 'reports/p3_acceptance.json')
    p5 = _read_json(root / 'reports/p5_acceptance.json')
    p1 = _read_json(root / 'reports/p1_validation.json')
    source_manifest = _read_json(root / 'reports/source_manifest.json')
    official_sources = _read_json(
        root / 'reports/p7_official_sources_actual.json')
    config_text = (root / 'configs/p6.yaml').read_text(encoding='utf-8')
    setup = _experiment_rows(p6, p2, p3, p5, p7, config_text)
    dataset_rows = _dataset_rows(p1)
    claim_evidence = _claim_evidence_rows(p7, m5, hardware_acceptance)
    licenses = _license_rows(source_manifest, official_sources)

    table_root = output_root / 'papers' / 'tables'
    _write_csv(table_root / 'main_results.csv',
               list(main[0]), main)
    _write_csv(table_root / 'sensitivity_results.csv',
               list(sensitivity[0]), sensitivity)
    _write_csv(table_root / 'robustness.csv',
               list(robustness_rows[0]), robustness_rows)
    _write_csv(table_root / 'paired_effects.csv',
               list(effects[0]), effects)
    _write_csv(table_root / 'hardware_resources.csv',
               ('resource', 'value', 'unit', 'status'), hardware)
    _write_csv(table_root / 'experiment_setup.csv',
               ('parameter', 'value', 'source'), setup)
    _write_csv(table_root / 'dataset_splits.csv',
               tuple(dataset_rows[0]), dataset_rows)
    _write_csv(table_root / 'claim_evidence.csv',
               ('claim', 'status', 'evidence'), claim_evidence)
    _write_csv(table_root / 'source_licenses.csv',
               ('component', 'license', 'revision', 'source'), licenses)
    _write_csv(table_root / 'motionsense_confirmation.csv',
               MOTIONSENSE_HEADERS, motionsense)

    main_tex_rows = [
        (row['dataset'], row['variant'], row['accuracy'],
         row['accuracy_ci95'], row['acceptance'], row['selective_risk'],
         row['host_p95_ms'], row['null_rate']) for row in main]
    _write_text(table_root / 'main_results.tex', _latex_table(
        'Frozen final-test results at epsilon 0.10.',
        'tab:main-results',
        ('Dataset', 'Variant', 'Accuracy', '95% CI', 'Acceptance',
         'Selective risk', 'Host p95 (ms)', 'Null rate'),
        main_tex_rows, 'llrrrrrr'))
    sensitivity_tex_rows = [
        (row['dataset'], row['risk_level'], row['variant'], row['accuracy'],
         row['acceptance'], row['selective_risk'], row['null_rate'])
        for row in sensitivity]
    _write_text(table_root / 'sensitivity_results.tex', _latex_table(
        'CIC risk-target sensitivity for epsilon 0.10 and 0.05.',
        'tab:risk-sensitivity',
        ('Dataset', 'epsilon', 'Variant', 'Accuracy', 'Acceptance',
         'Selective risk', 'Null rate'),
        sensitivity_tex_rows, 'lllrrrr'))
    robustness_tex_rows = [
        (row['dataset'], row['risk_level'], row['condition'], row['variant'],
         row['accuracy'], row['acceptance'], row['selective_risk'])
        for row in robustness_rows]
    _write_text(table_root / 'robustness.tex', _latex_table(
        'Appendix robustness results; OOD rows remain empirical.',
        'tab:robustness',
        ('Dataset', 'epsilon', 'Condition', 'Variant', 'Accuracy',
         'Acceptance', 'Selective risk'),
        robustness_tex_rows, 'llllrrr'))
    effect_tex_rows = [
        (row['dataset'], row['risk_level'], row['comparison'], row['metric'],
         row['mean_difference'], row['ci95'], row['p_value'])
        for row in effects]
    _write_text(table_root / 'paired_effects.tex', _latex_table(
        'Paired five-seed descriptive effects.',
        'tab:paired-effects',
        ('Dataset', 'epsilon', 'Comparison', 'Metric', 'Difference',
         '95% CI', 'p-value'),
        effect_tex_rows, 'llllrrr'))
    hardware_tex_rows = [
        (row['resource'], row['value'], row['unit'], row['status'])
        for row in hardware]
    _write_text(table_root / 'hardware_resources.tex', _latex_table(
        'Representative Cortex-M3 link resources and measurement status.',
        'tab:hardware-resources',
        ('Resource', 'Value', 'Unit', 'Status'),
        hardware_tex_rows, 'lrrl'))
    setup_tex_rows = [
        (row['parameter'], row['value'], row['source']) for row in setup]
    _write_text(table_root / 'experiment_setup.tex', _latex_table(
        'Experiment protocol and source provenance.',
        'tab:experiment-setup',
        ('Parameter', 'Value', 'Source'), setup_tex_rows, 'lll'))
    dataset_tex_rows = [
        (row['dataset'], row['windows'], row['channels'],
         row['window_length'], row['train'], row['router_fit'],
         row['model_select'], row['cic_cal'], row['test'],
         row['subject_disjoint'], row['missing_router_classes'])
        for row in dataset_rows]
    _write_text(table_root / 'dataset_splits.tex', _latex_table(
        'Subject-disjoint prepared window counts.',
        'tab:dataset-splits',
        ('Dataset', 'Windows', 'Channels', 'Length', 'Train', 'Router fit',
         'Select', 'CIC cal', 'Test', 'Subject disjoint',
         'Missing router classes'),
        dataset_tex_rows, 'lrrrrrrrrrl'))
    claim_tex_rows = [
        (row['claim'], row['status'], row['evidence'])
        for row in claim_evidence]
    _write_text(table_root / 'claim_evidence.tex', _latex_table(
        'Claim-to-evidence boundary.',
        'tab:claim-evidence',
        ('Claim', 'Status', 'Evidence'), claim_tex_rows, 'lll'))
    license_tex_rows = [
        (row['component'], row['license'], row['revision'], row['source'])
        for row in licenses]
    _write_text(table_root / 'source_licenses.tex', _latex_table(
        'Source, license and revision audit.',
        'tab:source-licenses',
        ('Component', 'License', 'Revision', 'Source'),
        license_tex_rows, 'llll'))
    motionsense_tex_rows = [
        (row['variant'], row['accuracy_mean'], row['acceptance_mean'],
         row['selective_risk_mean'], row['mean_total_macs_mean'],
         row['cic_null_count'])
        for row in motionsense]
    _write_text(table_root / 'motionsense_confirmation.tex', _latex_table(
        'MotionSense five-seed confirmation on dependent held-out windows.',
        'tab:motionsense-confirmation',
        ('Variant', 'Accuracy', 'Acceptance', 'Selective risk',
         'Mean total MACs', 'CIC null count'),
        motionsense_tex_rows, 'lrrrrr'))

    _write_summary(root, output_root, main, hardware, m5)
    _write_contributions(effects, output_root, m5, hardware_acceptance)

    _copy_figures(root, output_root)
    figure_root = output_root / 'papers' / 'figures'
    _write_text(figure_root / 'p8_method_flow.svg', _method_svg())
    _write_text(
        figure_root / 'p8_claim_status.svg',
        _claim_svg(p7, m5, hardware_acceptance),
    )
    _write_text(
        figure_root / 'p8_hardware_resources.svg',
        _hardware_svg(p7, hardware_acceptance),
    )
    figure_manifest = {
        'status': 'PASS_P8_FIGURES',
        'quantitative_figures': {
            f'{stem}.{suffix}': _sha256(figure_root / f'{stem}.{suffix}')
            for stem in FIGURE_STEMS for suffix in FIGURE_SUFFIXES
        },
        'generated_diagrams': {
            f'{stem}.svg': _sha256(figure_root / f'{stem}.svg')
            for stem in ('p8_method_flow', 'p8_claim_status',
                         'p8_hardware_resources')
        },
    }
    _write_json(figure_root / 'manifest.json', figure_manifest)
    _write_text(figure_root / 'README.md', '''# P8 figures

The four quantitative figures are byte-copied from the validated P6 outputs;
their SVG/PDF/PNG hashes are in `manifest.json`. The three `p8_*.svg` diagrams
are generated from committed software and hardware acceptance JSON.

Device parity, DWT cycles, clock-derived latency and stack high-water are kept
separate from link-time memory values. Energy remains `NOT_MEASURED`.
''')
    _write_text(output_root / 'papers/README.md', '''# FERC-TinyML paper artifact package

Rebuild all files with:

```bash
python3 -I scripts/run_p8.py --rebuild
python3 -I scripts/run_p8.py --check
```

- `tables/`: normalized CSV and three-line LaTeX tables.
- `figures/`: P6 quantitative figures and generated P8 diagrams.
- `tables/motionsense_confirmation.*`: five-seed dependent-window confirmation,
  including its failed relative-risk stability criterion.
- `result_index.json`: source and output SHA256 hashes.
- `../reports/results_summary.md`: generated result narrative.
- `../docs/paper_contributions_draft.md`: conditional contribution draft.

The package deliberately retains `NULL`, WISDM limitations and
`NOT_MEASURED` energy fields.
''')

    source_hashes = {
        name: _canonical_sha256(root / name) for name in SOURCE_FILES
    }
    output_files = sorted(
        list((output_root / 'papers').rglob('*'))
        + [output_root / 'reports/results_summary.md',
           output_root / 'docs/paper_contributions_draft.md'])
    outputs = {
        str(path.relative_to(output_root)): _canonical_sha256(path)
        for path in output_files
        if path.is_file() and path.name != 'result_index.json'
        and Path(path).relative_to(output_root).as_posix() not in {
            'papers/manuscript_zh.md',
            'papers/manuscript_status.md',
        }
        and not Path(path).relative_to(output_root).as_posix().startswith(
            'papers/figures/manuscript/')
        and not Path(path).relative_to(output_root).as_posix().startswith(
            'papers/manuscript_docx/')
    }
    index = {
        'status': 'PASS_P8_ARTIFACTS',
        'source_revisions': {
            'p6_experiment': p6['experiment_commit'],
            'p6_verification': p6['verification_commit'],
            'p7_verification': p7['verification_commit'],
            'm5_experiment': m5['source_commit'],
            'hardware_verification': hardware_acceptance.get(
                'source_commit'),
        },
        'source_counts': EXPECTED_COUNTS,
        'datasets': [*DATASETS, 'motionsense'],
        'variants': list(VARIANTS),
        'risk_levels': [0.10, 0.05],
        'hardware_status': (
            'MEASURED_MATCHED_CYCLES_ENERGY_NOT_MEASURED'),
        'hash_mode': 'sha256_lf_for_text_raw_for_binary',
        'sources': source_hashes,
        'outputs': outputs,
    }
    _write_json(output_root / 'papers/result_index.json', index)
    return index


def verify_paper_artifacts(root, output_root=None):
    """Rebuild in a temporary directory and reject stale or modified outputs."""
    root = Path(root).resolve()
    output_root = Path(output_root or root).resolve()
    with tempfile.TemporaryDirectory(prefix='ferc-p8-check-') as temporary:
        fresh = Path(temporary)
        rebuilt = build_paper_artifacts(root, fresh)
        expected = set(rebuilt['outputs']) | {'papers/result_index.json'}
        for relative in sorted(expected):
            committed = output_root / relative
            if not committed.is_file():
                raise ValueError(f'stale or modified P8 artifact: missing {relative}')
            if committed.read_bytes() != (fresh / relative).read_bytes():
                raise ValueError(
                    f'stale or modified P8 artifact: changed {relative}')
        return rebuilt
