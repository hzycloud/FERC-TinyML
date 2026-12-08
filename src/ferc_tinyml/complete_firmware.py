"""Export and evaluate the frozen complete policy in deterministic Q15 form."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import torch

from .cic import calibrate_cic
from .data import sha256, verify_file
from .final_roles import FINAL_ROLES, pilot_candidate_thresholds
from .fixed_policy import (
    Q15_ONE,
    build_online_features_q15,
    corrected_scores_q15,
    entropy_lut,
    simulate_route_q15,
    tanh_lut_q15,
    terminal_logits_q15,
)
from .m2_experiment import _load_rows, _read_protocol_metadata
from .models import load_int8


def _text_sha256(path):
    data = Path(path).read_bytes().replace(b'\r\n', b'\n')
    return hashlib.sha256(data).hexdigest()


def _verify_completed(directory):
    directory = Path(directory)
    manifest = json.loads(
        (directory / 'manifest.json').read_text(encoding='utf-8'))
    if manifest.get('status') != 'COMPLETED':
        raise ValueError(f'Run is not complete: {directory}')
    for name, digest in manifest.get('artifacts', {}).items():
        verify_file(directory / name, digest)
    return manifest


def _checkpoint_state(path):
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    return checkpoint, {
        name: tensor.detach().cpu().numpy()
        for name, tensor in checkpoint['state_dict'].items()
    }


def _q15_array(values):
    return tuple(
        int(value)
        for value in np.rint(
            np.asarray(values, dtype=np.float64) * Q15_ONE
        ).astype(np.int64)
    )


def _policy_parameters(p2_run, m2_run):
    thresholds = json.loads(
        (m2_run / 'thresholds.json').read_text(encoding='utf-8'))
    frozen = json.loads(
        (m2_run / 'frozen_policy.json').read_text(encoding='utf-8'))
    corrector_checkpoint, corrector = _checkpoint_state(
        m2_run / 'corrector.pt')
    _, risk = _checkpoint_state(m2_run / 'risk_score.pt')
    quantization = json.loads(
        (p2_run / 'export' / 'quantization.json').read_text(
            encoding='utf-8'))
    evidence_scales = [
        quantization['layers'][f'head_{index}']['output_scale']
        for index in range(3)
    ]
    return thresholds, frozen, {
        'qhats_q15': _q15_array(thresholds['qhats']),
        'base_route_threshold_q15': int(round(
            frozen['base_route_threshold'] * Q15_ONE)),
        'corrected_route_threshold_q15': int(round(
            frozen['corrected_route_threshold'] * Q15_ONE)),
        'correction_scale_q15': int(round(
            corrector_checkpoint['spec']['scale'] * Q15_ONE)),
        'corrector_weights_q15': tuple(
            _q15_array(row)
            for row in corrector['heads.0.weight'].reshape(
                -1, corrector['heads.0.weight'].shape[-1])
        ) + tuple(
            _q15_array(row)
            for row in corrector['heads.1.weight'].reshape(
                -1, corrector['heads.1.weight'].shape[-1])
        ),
        'corrector_biases_q15': tuple(_q15_array(
            np.concatenate([
                corrector['heads.0.bias'],
                corrector['heads.1.bias'],
            ]))),
        'risk_weights_q15': _q15_array(risk['linear.weight'][0]),
        'risk_bias_q15': int(_q15_array(risk['linear.bias'])[0]),
        'evidence_scales_q15': _q15_array(evidence_scales),
    }


def _build_host_evidence_tool(output):
    root = Path(__file__).resolve().parents[2]
    firmware = root / 'firmware' / 'stm32f103'
    executable = output / 'host_evidence_batch.exe'
    command = [
        sys.executable,
        '-m',
        'ziglang',
        'cc',
        '-std=c11',
        '-O2',
        '-Wall',
        '-Wextra',
        '-Werror',
        '-I',
        str(firmware / 'include'),
        '-I',
        str(firmware / 'generated'),
        str(firmware / 'src' / 'ferc_engine.c'),
        str(firmware / 'generated' / 'model_data.c'),
        str(firmware / 'tests' / 'host_evidence_batch.c'),
        '-o',
        str(executable),
    ]
    subprocess.run(command, check=True)
    return executable


def _host_evidence(input_values, quantization, host_tool):
    input_q = np.clip(
        np.rint(
            input_values / float(quantization['input_scale'])
            + int(quantization['input_zero_point'])
        ),
        0,
        255,
    ).astype(np.uint8)
    with tempfile.TemporaryDirectory(
            prefix='ferc-host-evidence-') as temporary:
        temporary = Path(temporary)
        input_path = temporary / 'inputs.bin'
        output_path = temporary / 'evidence.bin'
        input_q.tofile(input_path)
        subprocess.run(
            [str(host_tool), str(input_path), str(output_path),
             str(len(input_q))],
            check=True,
        )
        evidence = np.fromfile(output_path, dtype=np.uint8)
    expected = len(input_q) * 3 * 6
    if len(evidence) != expected:
        raise ValueError('Host evidence batch output length mismatch')
    return evidence.reshape(len(input_q), 3, 6).transpose(1, 0, 2)


def _load_role_evidence(prepared, roles, role_names, quantization,
                        host_tool, include_test=False):
    metadata = _read_protocol_metadata(prepared, roles, roles['train'])
    row_mask = (
        np.ones(len(metadata['roles']), dtype=bool)
        if include_test else metadata['roles'] != 'test'
    )
    development = _load_rows(
        metadata, row_mask)
    result = {}
    for role in role_names:
        mask = development['role'] == role
        if not mask.any():
            raise ValueError(f'Missing role: {role}')
        result[role] = {
            'evidence': _host_evidence(
                development['x'][mask], quantization, host_tool),
            'labels': development['y'][mask],
        }
    return metadata, result


def _routes(evidence, parameters, costs, budget, eefp_active=True):
    record = build_online_features_q15(
        evidence,
        np.asarray(parameters['qhats_q15']),
        costs,
        budget,
        evidence_scales_q15=parameters['evidence_scales_q15'],
    )
    corrected = corrected_scores_q15(
        record['base_scores_q15'],
        record['features'],
        np.asarray(parameters['corrector_weights_q15']),
        np.asarray(parameters['corrector_biases_q15']),
        parameters['correction_scale_q15'],
    )
    base = simulate_route_q15(
        record['base_scores_q15'],
        record['predictions'],
        costs,
        budget,
        parameters['base_route_threshold_q15'],
    )
    corrected_route = (
        simulate_route_q15(
            corrected['scores_q15'],
            record['predictions'],
            costs,
            budget,
            parameters['corrected_route_threshold_q15'],
        )
        if eefp_active else base
    )
    base['terminal_logits_q15'] = terminal_logits_q15(
        record['features'],
        base['exits'],
        np.asarray(parameters['risk_weights_q15']),
        parameters['risk_bias_q15'],
    )
    corrected_route['terminal_logits_q15'] = terminal_logits_q15(
        record['features'],
        corrected_route['exits'],
        np.asarray(parameters['risk_weights_q15']),
        parameters['risk_bias_q15'],
    )
    return record, corrected, base, corrected_route


def _variant_metrics(route, labels, threshold):
    accepted = (
        np.ones(len(labels), dtype=bool)
        if threshold is None
        else route['terminal_logits_q15'] <= int(threshold)
    )
    errors = route['predictions'] != labels
    return {
        'accuracy': float((~errors).mean()),
        'acceptance_rate': float(accepted.mean()),
        'selective_risk': (
            float(errors[accepted].mean()) if accepted.any() else None),
        'accepted_samples': int(accepted.sum()),
        'accepted_errors': int(errors[accepted].sum()),
        'exit_counts': np.bincount(
            route['exits'], minlength=3).tolist(),
        'mean_backbone_macs': float(route['backbone_macs'].mean()),
        'mean_score_calls': float(route['score_calls'].mean()),
        'cic_threshold_q15_logit': threshold,
        'accepted': accepted,
    }


def _golden_policy_rows(p2_run, parameters, costs, budget, host_tool):
    with np.load(p2_run / 'export' / 'golden.npz', allow_pickle=False) as data:
        inputs = data['inputs'][:4].astype(np.float32)
    quantization = json.loads(
        (p2_run / 'export' / 'quantization.json').read_text(
            encoding='utf-8'))
    evidence = _host_evidence(inputs, quantization, host_tool)
    record, corrected_scores, base, corrected = _routes(
        evidence, parameters, costs, budget, eefp_active=True)
    return {
        'evidence': np.transpose(evidence, (1, 0, 2)),
        'features_q15': np.transpose(record['features'], (1, 0, 2)),
        'predictions': record['predictions'].T,
        'base_scores_q15': record['base_scores_q15'].T,
        'corrected_scores_q15': corrected_scores['scores_q15'].T,
        'corrector_logits_q15': corrected_scores['logits_q15'][:2].T,
        'base': base,
        'corrected': corrected,
    }


def _c_array(dtype, declaration, values):
    values = np.asarray(values)
    dimensions = ''.join(f'[{size}]' for size in values.shape)
    def render(array, indent):
        if array.ndim == 1:
            lines = []
            for start in range(0, len(array), 16):
                lines.append(' ' * indent + ', '.join(
                    str(int(value))
                    for value in array[start:start + 16]))
            return '{\n' + ',\n'.join(lines) + '\n' + ' ' * (indent - 2) + '}'
        rows = [
            ' ' * indent + render(row, indent + 2)
            for row in array
        ]
        return '{\n' + ',\n'.join(rows) + '\n' + ' ' * (indent - 2) + '}'
    return (
        f'{declaration}{dimensions} = '
        + render(values, 2)
        + ';\n'
    )


def _write_policy_data(output, parameters, costs, budget,
                       cic_thresholds, golden):
    header = '''#ifndef FERC_POLICY_DATA_H
#define FERC_POLICY_DATA_H
#include <stdint.h>
#define FERC_POLICY_EXITS 3
#define FERC_POLICY_CLASSES 6
#define FERC_POLICY_FEATURES 9
#define FERC_POLICY_Q15_ONE 32768
#define FERC_POLICY_BUDGET_MACS %d
#define FERC_POLICY_ENTROPY_DENOMINATOR %d
extern const int32_t ferc_policy_qhats_q15[3];
extern const int32_t ferc_policy_base_route_threshold_q15;
extern const int32_t ferc_policy_corrected_route_threshold_q15;
extern const int32_t ferc_policy_correction_scale_q15;
extern const int32_t ferc_policy_costs[3];
extern const int32_t ferc_policy_corrector_weights_q15[18];
extern const int32_t ferc_policy_corrector_biases_q15[2];
extern const int32_t ferc_policy_risk_weights_q15[12];
extern const int32_t ferc_policy_risk_bias_q15;
extern const int32_t ferc_policy_head_output_scale_q15[3];
extern const int32_t ferc_policy_cic_thresholds_logit_q15[2];
extern const uint8_t ferc_policy_cic_null[2];
extern const int32_t ferc_policy_entropy_lut[257];
extern const int16_t ferc_policy_tanh_lut_q15[161];
#define FERC_POLICY_GOLDEN_COUNT %d
extern const uint8_t ferc_policy_golden_evidence[%d][3][6];
extern const uint8_t ferc_policy_golden_prediction[%d][3];
extern const int32_t ferc_policy_golden_base_score_q15[%d][3];
extern const int32_t ferc_policy_golden_corrected_score_q15[%d][3];
extern const int32_t ferc_policy_golden_features_q15[%d][3][9];
extern const int32_t ferc_policy_golden_corrector_logits_q15[%d][2];
extern const uint8_t ferc_policy_golden_exit[4][%d];
extern const uint8_t ferc_policy_golden_label[4][%d];
extern const uint8_t ferc_policy_golden_accept[4][%d];
extern const int32_t ferc_policy_golden_terminal_score_q15[4][%d];
extern const uint32_t ferc_policy_golden_backbone_macs[4][%d];
extern const uint8_t ferc_policy_golden_score_calls[4][%d];
#endif
''' % (
        budget,
        int(round(65536 * np.log2(6))),
        golden['evidence'].shape[0],
        golden['evidence'].shape[0],
        golden['evidence'].shape[0],
        golden['evidence'].shape[0],
        golden['evidence'].shape[0],
        golden['evidence'].shape[0],
        golden['evidence'].shape[0],
        golden['evidence'].shape[0],
        golden['evidence'].shape[0],
        golden['evidence'].shape[0],
        golden['evidence'].shape[0],
        golden['evidence'].shape[0],
        golden['evidence'].shape[0],
    )
    (output / 'policy_data.h').write_text(header, encoding='utf-8')

    chunks = ['#include "policy_data.h"\n']
    chunks.append(_c_array(
        'int32_t', 'const int32_t ferc_policy_qhats_q15',
        parameters['qhats_q15']))
    chunks.append(
        'const int32_t ferc_policy_base_route_threshold_q15 = '
        f"{parameters['base_route_threshold_q15']};\n")
    chunks.append(
        'const int32_t ferc_policy_corrected_route_threshold_q15 = '
        f"{parameters['corrected_route_threshold_q15']};\n")
    chunks.append(
        'const int32_t ferc_policy_correction_scale_q15 = '
        f"{parameters['correction_scale_q15']};\n")
    chunks.append(_c_array(
        'int32_t', 'const int32_t ferc_policy_costs', costs))
    chunks.append(_c_array(
        'int32_t', 'const int32_t ferc_policy_corrector_weights_q15',
        np.asarray(parameters['corrector_weights_q15']).reshape(-1)))
    chunks.append(_c_array(
        'int32_t', 'const int32_t ferc_policy_corrector_biases_q15',
        parameters['corrector_biases_q15']))
    chunks.append(_c_array(
        'int32_t', 'const int32_t ferc_policy_risk_weights_q15',
        parameters['risk_weights_q15']))
    chunks.append(
        'const int32_t ferc_policy_risk_bias_q15 = '
        f"{parameters['risk_bias_q15']};\n")
    chunks.append(_c_array(
        'int32_t',
        'const int32_t ferc_policy_head_output_scale_q15',
        parameters['evidence_scales_q15']))
    cic_values = [
        0 if threshold is None else int(threshold)
        for threshold in cic_thresholds
    ]
    chunks.append(_c_array(
        'int32_t', 'const int32_t ferc_policy_cic_thresholds_logit_q15',
        cic_values))
    chunks.append(_c_array(
        'uint8_t', 'const uint8_t ferc_policy_cic_null',
        [int(value is None) for value in cic_thresholds]))
    chunks.append(_c_array(
        'int32_t', 'const int32_t ferc_policy_entropy_lut',
        entropy_lut()))
    chunks.append(_c_array(
        'int16_t', 'const int16_t ferc_policy_tanh_lut_q15',
        tanh_lut_q15()))
    chunks.append(_c_array(
        'uint8_t', 'const uint8_t ferc_policy_golden_evidence',
        golden['evidence']))
    chunks.append(_c_array(
        'uint8_t', 'const uint8_t ferc_policy_golden_prediction',
        golden['predictions']))
    chunks.append(_c_array(
        'int32_t', 'const int32_t ferc_policy_golden_base_score_q15',
        golden['base_scores_q15']))
    chunks.append(_c_array(
        'int32_t', 'const int32_t ferc_policy_golden_corrected_score_q15',
        golden['corrected_scores_q15']))
    chunks.append(_c_array(
        'int32_t', 'const int32_t ferc_policy_golden_features_q15',
        golden['features_q15']))
    chunks.append(_c_array(
        'int32_t', 'const int32_t ferc_policy_golden_corrector_logits_q15',
        golden['corrector_logits_q15']))
    variants = ('base', 'corrected')
    for field, suffix in (
        ('exits', 'exit'),
        ('predictions', 'label'),
        ('terminal_logits_q15', 'terminal_score_q15'),
        ('backbone_macs', 'backbone_macs'),
        ('score_calls', 'score_calls'),
    ):
        if suffix == 'terminal_score_q15':
            zeros = np.zeros_like(
                golden['base']['terminal_logits_q15'])
            values = [
                zeros,
                zeros,
                golden['base']['terminal_logits_q15'],
                golden['corrected']['terminal_logits_q15'],
            ]
        else:
            values = [
                golden['base'][field],
                golden['corrected'][field],
                golden['base'][field],
                golden['corrected'][field],
            ]
        dtype = {
            'exit': 'uint8_t',
            'label': 'uint8_t',
            'terminal_score_q15': 'int32_t',
            'backbone_macs': 'uint32_t',
            'score_calls': 'uint8_t',
        }[suffix]
        chunks.append(_c_array(
            dtype, f'const {dtype} ferc_policy_golden_{suffix}',
            np.stack(values)))
    # Accept bits are defined after CIC calibration, so callers overwrite the
    # placeholders through this separate array.
    chunks.append(_c_array(
        'uint8_t', 'const uint8_t ferc_policy_golden_accept',
        np.stack([
            np.ones(golden['evidence'].shape[0], dtype=np.uint8),
            np.ones(golden['evidence'].shape[0], dtype=np.uint8),
            golden['base'].get('accepted', np.ones(
                golden['evidence'].shape[0], dtype=np.uint8)),
            golden['corrected'].get('accepted', np.ones(
                golden['evidence'].shape[0], dtype=np.uint8)),
        ])))
    (output / 'policy_data.c').write_text(
        ''.join(chunks), encoding='utf-8')


def export_complete_policy(p2_run, m2_run, prepared, output, run_id):
    p2_run = Path(p2_run)
    m2_run = Path(m2_run)
    prepared = Path(prepared)
    output = Path(output)
    p2_manifest = _verify_completed(p2_run)
    m2_manifest = _verify_completed(m2_run)
    thresholds, frozen, parameters = _policy_parameters(p2_run, m2_run)
    if frozen.get('status') != 'FROZEN_BEFORE_TEST':
        raise ValueError('Host policy was not frozen before test')
    model = load_int8(p2_run / 'export').eval()
    quantization = json.loads(
        (p2_run / 'export' / 'quantization.json').read_text(
            encoding='utf-8'))
    host_tool = _build_host_evidence_tool(output)
    costs = np.asarray(model.cost_profile(), dtype=np.int64)
    budget = int(thresholds['budget']['per_sample_macs'])
    metadata, roles = _load_role_evidence(
        prepared,
        thresholds['roles'],
        ('router_fit', 'pilot', 'cic_cal'),
        quantization,
        host_tool,
        include_test=False,
    )
    if metadata['manifest'] != p2_manifest['source_manifest']:
        raise ValueError('Prepared data differs from P2 source manifest')

    pilot = _routes(
        roles['pilot']['evidence'], parameters, costs, budget,
        thresholds['eefp_active'])
    calibration = _routes(
        roles['cic_cal']['evidence'], parameters, costs, budget,
        thresholds['eefp_active'])
    pilot_base_route = pilot[2]
    pilot_corr_route = pilot[3]
    cal_base_route = calibration[2]
    cal_corr_route = calibration[3]
    candidate_quantiles = [.1, .2, .3, .4, .5, .6, .7, .8, .9]
    base_candidates = np.unique(np.rint(pilot_candidate_thresholds(
        pilot_base_route['terminal_logits_q15'], candidate_quantiles)
    ).astype(np.int64))
    corr_candidates = np.unique(np.rint(pilot_candidate_thresholds(
        pilot_corr_route['terminal_logits_q15'], candidate_quantiles)
    ).astype(np.int64))
    cal_labels = roles['cic_cal']['labels']
    base_cic = calibrate_cic(
        cal_base_route['terminal_logits_q15'],
        (cal_base_route['predictions'] != cal_labels).astype(np.int8),
        base_candidates,
        0.10,
        0.05,
        'cp',
    )
    corrected_cic = (
        calibrate_cic(
            cal_corr_route['terminal_logits_q15'],
            (cal_corr_route['predictions'] != cal_labels).astype(np.int8),
            corr_candidates,
            0.10,
            0.05,
            'cp',
        )
        if thresholds['eefp_active'] else base_cic
    )
    cic_thresholds = (
        base_cic['threshold'],
        corrected_cic['threshold'],
    )
    fixed_policy = {
        'status': 'FROZEN_BEFORE_TEST',
        'scope': 'Q15 complete EEFP-CIC firmware policy',
        'source_p2_run': p2_run.name,
        'source_m2_run': m2_run.name,
        'source_frozen_policy_sha256': sha256(
            m2_run / 'frozen_policy.json'),
        'source_thresholds_sha256': sha256(
            m2_run / 'thresholds.json'),
        'costs_macs': costs.tolist(),
        'per_sample_budget_macs': budget,
        'qhats_q15': list(parameters['qhats_q15']),
        'base_route_threshold_q15': parameters[
            'base_route_threshold_q15'],
        'corrected_route_threshold_q15': parameters[
            'corrected_route_threshold_q15'],
        'correction_scale_q15': parameters['correction_scale_q15'],
        'corrector_weights_q15': [
            list(row) for row in parameters['corrector_weights_q15']
        ],
        'corrector_biases_q15': list(
            parameters['corrector_biases_q15']),
        'risk_weights_q15': list(parameters['risk_weights_q15']),
        'risk_bias_q15': parameters['risk_bias_q15'],
        'evidence_scales_q15': list(parameters['evidence_scales_q15']),
        'cic_candidates_logit_q15': {
            'base': base_candidates.tolist(),
            'corrected': corr_candidates.tolist(),
        },
        'cic_calibration': {
            'base': base_cic,
            'corrected': corrected_cic,
        },
        'cic_thresholds_logit_q15': {
            'base': cic_thresholds[0],
            'corrected': cic_thresholds[1],
        },
        'eefp_active': bool(thresholds['eefp_active']),
        'risk_certificate': False,
        'statistical_guarantee_applicable_to_har': False,
    }
    output.mkdir(parents=True, exist_ok=True)
    frozen_path = output / 'fixed_policy.json'
    frozen_path.write_text(
        json.dumps(fixed_policy, indent=2) + '\n', encoding='utf-8')
    freeze_sha256 = sha256(frozen_path)

    _, test_roles = _load_role_evidence(
        prepared,
        thresholds['roles'],
        ('test',),
        quantization,
        host_tool,
        include_test=True,
    )
    test = _routes(
        test_roles['test']['evidence'], parameters, costs, budget,
        thresholds['eefp_active'])
    test_labels = test_roles['test']['labels']
    test_metrics = {
        'B0': _variant_metrics(test[2], test_labels, None),
        'B1': _variant_metrics(test[3], test_labels, None),
        'B2': _variant_metrics(test[2], test_labels, cic_thresholds[0]),
        'P': _variant_metrics(test[3], test_labels, cic_thresholds[1]),
    }
    with np.load(m2_run / 'test_routes.npz', allow_pickle=False) as float_routes:
        comparison = {
            'base_exit_agreement': float(np.mean(
                test[2]['exits'] == float_routes['base_exits'])),
            'corrected_exit_agreement': float(np.mean(
                test[3]['exits'] == float_routes['corrected_exits'])),
            'B2_acceptance_agreement': float(np.mean(
                test_metrics['B2']['accepted']
                == float_routes['B2_accepted'])),
            'P_acceptance_agreement': float(np.mean(
                test_metrics['P']['accepted']
                == float_routes['P_accepted'])),
        }
    metrics = {
        'stage': 'Q15_COMPLETE_POLICY_EXPORT',
        'freeze_sha256': freeze_sha256,
        'test_windows': len(test_labels),
        'test_metrics': {
            key: {
                name: value for name, value in row.items()
                if name != 'accepted'
            }
            for key, row in test_metrics.items()
        },
        'fixed_vs_float_test_comparison': comparison,
        'paper_final_eligible': False,
        'risk_certificate': False,
        'statistical_guarantee_applicable_to_har': False,
    }
    (output / 'fixed_test_metrics.json').write_text(
        json.dumps(metrics, indent=2) + '\n', encoding='utf-8')

    golden = _golden_policy_rows(
        p2_run, parameters, costs, budget, host_tool)
    golden['base']['accepted'] = np.ones(
        golden['evidence'].shape[0], dtype=np.uint8)
    golden['corrected']['accepted'] = np.ones(
        golden['evidence'].shape[0], dtype=np.uint8)
    if cic_thresholds[0] is not None:
        golden['base']['accepted'] = (
            golden['base']['terminal_logits_q15'] <= cic_thresholds[0]
        ).astype(np.uint8)
    if cic_thresholds[1] is not None:
        golden['corrected']['accepted'] = (
            golden['corrected']['terminal_logits_q15'] <= cic_thresholds[1]
        ).astype(np.uint8)
    _write_policy_data(
        output,
        parameters,
        costs,
        budget,
        cic_thresholds,
        golden,
    )

    backbone_manifest = json.loads(
        (output / 'manifest.json').read_text(encoding='utf-8'))
    artifact_names = tuple(sorted(
        path.name for path in output.iterdir()
        if path.is_file()
        and path.name not in {
            'manifest.json', 'host_evidence_batch.exe',
            'host_evidence_batch.pdb',
        }
    ))
    manifest = {
        **backbone_manifest,
        'status': 'COMPLETED',
        'run_id': run_id,
        'stage': 'Q15_COMPLETE_POLICY_EXPORT',
        'source_p2_commit': p2_manifest.get('commit'),
        'source_m2_commit': m2_manifest.get('commit'),
        'source_p2_manifest_sha256': sha256(p2_run / 'manifest.json'),
        'source_m2_manifest_sha256': sha256(m2_run / 'manifest.json'),
        'freeze_sha256': freeze_sha256,
        'test_metrics': metrics['test_metrics'],
        'fixed_vs_float_test_comparison': comparison,
        'hardware_status': 'NOT_MEASURED',
        'firmware_arithmetic': 'integer_only',
        'float_ops': [],
        'scope': (
            'MotionSense seed-42 shared INT8 multi-exit backbone with '
            'Q15 EEFP-CIC B0/B1/B2/P policy and UART/DWT transport'
        ),
        'artifacts': {
            name: _text_sha256(output / name) for name in artifact_names
        },
    }
    (output / 'manifest.json').write_text(
        json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    return manifest
