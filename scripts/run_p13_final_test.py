"""One-shot evaluator for an independently imported P13 cohort."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from sklearn.metrics import f1_score
import yaml

from ferc_tinyml.complete_firmware import (
    _build_host_evidence_tool,
    _host_evidence,
    _policy_parameters,
    _routes,
    _variant_metrics,
)
from ferc_tinyml.data import sha256, verify_file


ROOT = Path(__file__).resolve().parents[1]
P2_RUN = ROOT / 'results/m5-motionsense-five-seed-p2-s42'
M2_RUN = ROOT / 'results/m5-motionsense-five-seed-m2-s42'
P12_CAL = ROOT / 'results/p12/calibration_freeze.json'
P13_PROTOCOL = ROOT / 'configs/p13_final_protocol.yaml'


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + '\n',
        encoding='utf-8', newline='\n',
    )


def load_cohort(prepared):
    prepared = Path(prepared)
    manifest_path = prepared / 'manifest.json'
    data_path = prepared / 'windows.npz'
    if not manifest_path.is_file() or not data_path.is_file():
        raise ValueError('independent cohort requires manifest.json and windows.npz')
    manifest = read_json(manifest_path)
    if manifest.get('status') != 'DATA_COLLECTION_IMPORTED_NOT_EVALUATED':
        raise ValueError('cohort was not imported through the P13 data gate')
    verify_file(data_path, manifest.get('artifact_sha256'))
    with np.load(data_path, allow_pickle=False) as data:
        if 'session' not in data:
            raise ValueError('independent cohort has no session IDs')
        roles = data['role'].astype(str)
        if set(roles) != {'final_test'}:
            raise ValueError('independent cohort may contain final_test rows only')
        x = data['x'].astype(np.float32)
        labels = data['y'].astype(np.int64)
        subjects = data['subject'].astype(str)
        sessions = data['session'].astype(str)
        ids = data['ids'].astype(str)
    if len(x) != len(labels) or x.ndim != 3:
        raise ValueError('invalid independent cohort shape')
    return manifest, dict(x=x, labels=labels, subject=subjects,
                          session=sessions, ids=ids)


def macro_f1(predictions, labels):
    return float(f1_score(labels, predictions, average='macro'))


def evaluate(prepared, output):
    output = Path(output)
    if output.exists():
        raise FileExistsError('final P13 test is one-shot; output already exists')
    manifest, cohort = load_cohort(prepared)
    protocol = yaml.safe_load(P13_PROTOCOL.read_text(encoding='utf-8'))
    if protocol['status'] != 'DATA_COLLECTION_PENDING':
        raise ValueError('unexpected final protocol state')
    thresholds, frozen, parameters = _policy_parameters(P2_RUN, M2_RUN)
    calibration = read_json(P12_CAL)
    if calibration['test_read']:
        raise ValueError('deployment calibration was not frozen before test')
    if calibration['thresholds'] != {'B2': 25091.0, 'P-old': 23883.0}:
        raise ValueError('unexpected frozen deployment thresholds')
    quantization = read_json(P2_RUN / 'export/quantization.json')
    output.mkdir(parents=True)
    host_tool = _build_host_evidence_tool(output)
    evidence = _host_evidence(cohort['x'], quantization, host_tool)
    costs = np.asarray(read_json(
        ROOT / 'firmware/stm32f103/generated/fixed_policy.json'
    )['costs_macs'], dtype=np.int64)
    budget = int(thresholds['budget']['per_sample_macs'])
    routes = _routes(evidence, parameters, costs, budget, thresholds['eefp_active'])
    metrics = {
        'B0': _variant_metrics(routes[2], cohort['labels'], None),
        'B1': _variant_metrics(routes[3], cohort['labels'], None),
        'B2': _variant_metrics(routes[2], cohort['labels'],
                               calibration['thresholds']['B2']),
        'P-old': _variant_metrics(routes[3], cohort['labels'],
                                  calibration['thresholds']['P-old']),
    }
    full_predictions = routes[0]['predictions'][2]
    full_errors = full_predictions != cohort['labels']
    metrics['full'] = dict(
        accuracy=float((~full_errors).mean()),
        macro_f1=macro_f1(full_predictions, cohort['labels']),
        acceptance_rate=1.0,
        selective_risk=float(full_errors.mean()),
        accepted_samples=int(len(cohort['labels'])),
        accepted_errors=int(full_errors.sum()),
        exit_counts=[0, 0, int(len(cohort['labels']))],
        mean_backbone_macs=float(costs[2]),
        mean_score_calls=0.0,
        cic_threshold_q15_logit=None,
        accepted=np.ones(len(cohort['labels']), dtype=bool),
    )
    for name, row in list(metrics.items()):
        if name != 'full':
            row['macro_f1'] = macro_f1(
                routes[2 if name in ('B0', 'B2') else 3]['predictions'],
                cohort['labels'],
            )
    result = dict(
        status='COMPLETED_ONE_SHOT_INDEPENDENT_TEST',
        source_revision=subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True
        ).strip(),
        prepared_path=str(Path(prepared)),
        prepared_manifest_sha256=sha256(Path(prepared) / 'manifest.json'),
        windows=int(len(cohort['labels'])),
        sessions=sorted(set(cohort['session'].tolist())),
        subjects=sorted(set(cohort['subject'].tolist())),
        methods={
            name: {key: value for key, value in row.items() if key != 'accepted'}
            for name, row in metrics.items()
        },
        f4='NOT_DEPLOYED_FORMAL_CANDIDATE_IS_POLD',
        device_cycles='NOT_MEASURED_IN_HOST_EVALUATION',
        energy='NOT_MEASURED',
        individual_metrics={
            name: dict(
                ids=cohort['ids'], session=cohort['session'],
                label=cohort['labels'], prediction=route['predictions'],
                exit_index=route['exits'], accepted=metrics[name]['accepted'],
                terminal_score_q15=route['terminal_logits_q15'],
            )
            for name, route in (
                ('B0', routes[2]), ('B1', routes[3]),
                ('B2', routes[2]), ('P-old', routes[3]),
            )
        },
    )
    write_json(output / 'independent_test.json', result)
    np.savez_compressed(
        output / 'independent_predictions.npz',
        ids=cohort['ids'], subject=cohort['subject'], session=cohort['session'],
        label=cohort['labels'], **{
            f'{name}_{field}': values
            for name, values in result['individual_metrics'].items()
            for field in ('prediction', 'exit_index', 'accepted', 'terminal_score_q15')
        },
    )
    print(json.dumps({'status': result['status'], 'windows': result['windows'],
                      'methods': list(result['methods'])}, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepared', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    evaluate(args.prepared, args.output)


if __name__ == '__main__':
    main()
