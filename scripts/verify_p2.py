"""Verify two real P2 runs and archive a small reproducibility index, not weights."""
import argparse
import json
from pathlib import Path
import zipfile

import numpy as np

from ferc_tinyml.data import sha256, verify_file


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('first', type=Path)
    parser.add_argument('repeat', type=Path)
    parser.add_argument('--output', type=Path, default=Path('reports/p2_acceptance.json'))
    args = parser.parse_args()
    runs = []
    for path in (args.first, args.repeat):
        manifest = json.loads((path/'manifest.json').read_text())
        assert manifest['status'] == 'COMPLETED'
        assert manifest['working_tree_dirty'] is False, 'Acceptance needs committed-code runs'
        assert manifest['final_test_evaluated'] is False and manifest['calibration_data_used'] is False
        for name, digest in manifest['artifacts'].items():
            verify_file(path/name, digest)
        metrics = json.loads((path/'metrics.json').read_text())
        assert metrics['export_parity']['exact'] is True
        runs.append((manifest, metrics))
    a, b = (r[0] for r in runs)
    assert a['commit'] == b['commit'] and a['seed'] == b['seed'] and a['config'] == b['config']
    assert a['source_manifest']['artifact_sha256'] == b['source_manifest']['artifact_sha256']
    with zipfile.ZipFile(args.first/'source_snapshot.zip') as za, zipfile.ZipFile(args.repeat/'source_snapshot.zip') as zb:
        assert {n:za.read(n) for n in za.namelist()} == {n:zb.read(n) for n in zb.namelist()}
    with np.load(args.first/'select_outputs.npz') as za, np.load(args.repeat/'select_outputs.npz') as zb:
        assert za.files == zb.files
        assert all(np.array_equal(za[n],zb[n]) for n in za.files)
    def losses(path):
        return [(r['phase'],r['epoch'],r['train_loss']) for r in
                map(json.loads, (path/'epochs.jsonl').read_text().splitlines())]
    assert losses(args.first) == losses(args.repeat)
    summary = dict(status='PASS_P2_HOST_DEVELOPMENT', code_commit=a['commit'], seed=a['seed'],
        same_seed_training_losses_exact=True, same_seed_select_outputs_exact=True,
        source_snapshot_contents_exact=True, final_test_evaluated=False,
        hardware_status='NOT_MEASURED',
        runs=[dict(path=str(path), manifest_sha256=sha256(path/'manifest.json'), manifest=manifest)
              for path,(manifest,_) in zip((args.first,args.repeat),runs)],
        metrics=runs[0][1],
        commands=[dict(argv=r['command'], completion_status=r['status']) for r,_ in runs])
    args.output.write_text(json.dumps(summary,indent=2), encoding='utf-8')
    m = summary['metrics']
    lines = ['# P2 host development acceptance', '',
        f"Code commit: `{a['commit']}`; seed {a['seed']}; two completed clean-tree runs.",
        '', f"Dataset: {a['source_manifest']['dataset']}; "
        f"{a['source_manifest']['counts']['train']} training windows and "
        f"{a['source_manifest']['counts']['model_select']} model-select windows.",
        f"Settings: {a['config']['float_epochs']} FP32 epochs + {a['config']['qat_epochs']} QAT epochs, "
        f"batch {a['config']['batch_size']}, {a['threads']} CPU threads.",
        'No final-test or CIC-cal predictions were evaluated.', '',
        '| Exit | FP32 warmup accuracy | QAT fake accuracy | Actual INT8 accuracy | QAT/INT8 prediction agreement |',
        '|---|---:|---:|---:|---:|']
    for i in range(3):
        lines.append(f"| {i+1} | {m['per_exit']['fp32'][i]['accuracy']:.6f} | "
            f"{m['per_exit']['qat'][i]['accuracy']:.6f} | {m['per_exit']['int8'][i]['accuracy']:.6f} | "
            f"{m['qat_int8_parity'][i]['prediction_agreement']:.6f} |")
    lines += ['', 'FP32 warmup versus INT8 includes fine-tuning, not just conversion error.',
        f"Exact INT8 export/reload parity: all {m['export_parity']['compared_samples']} samples, all 3 exits.",
        'Same-seed repeated training losses and all FP32/QAT/INT8 select outputs match exactly.',
        'Every indexed artifact SHA256 and both source snapshot contents were verified.', '',
        '| Auxiliary control | Overall accuracy | Acceptance | Empirical selective risk | Mean MACs | Host p50 ms |',
        '|---|---:|---:|---:|---:|---:|']
    for name,p in m['policies'].items():
        risk = f"{p['selective_risk']:.6f}" if p['selective_risk'] is not None else 'NULL'
        lines.append(f"| {name} | {p['overall_accuracy']:.6f} | {p['acceptance_rate']:.6f} | {risk} | "
                     f"{p['mean_macs']:.2f} | {p['host_latency_ms']['p50']:.6f} |")
    lines += ['', 'All risk numbers above are empirical development metrics, without a certificate.',
        'Controllers are inspired adaptations, not the B0/B1/B2/P ablation.',
        'Host latency includes Python overhead and is not MCU timing or evidence of speedup.',
        'MACs exclude pooling, normalization, scoring and routing overhead.', '',
        f"Parameters: {m['parameters']}; raw qint8 weight payload: {m['quantized_weight_bytes']} bytes.",
        'Neither payload nor host serialization size measures total Flash/SRAM.',
        'Hardware latency, Flash, SRAM and energy: NOT_MEASURED.', '',
        'Reproduction: run the commands from README, then',
        '`python scripts/verify_p2.py <first-run-directory> <repeat-run-directory>`.',
        'See p2_acceptance.json for exact run paths, configurations, source and artifact hashes.',
        'Actual command outputs/exit-0 runs: p2_final_smoke.log, p2_repeat.log and p2_verify.log.',
        'Dependency deprecation warnings are preserved in test and training logs.',
        'P3 EEFP, P4 CIC, P5 matched variants, P6 statistics and P7/P8 remain pending.']
    args.output.with_name('p2_results.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in summary.items() if k not in ('runs','metrics')},indent=2))


if __name__ == '__main__':
    main()
