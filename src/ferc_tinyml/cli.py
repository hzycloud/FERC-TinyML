"""Phase-gated CLI. Unimplemented research phases have no fake commands."""
import argparse
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np
import yaml

from .data import prepare, sha256, verify_file


def data_sanity(prepared, output):
    prepared, output = Path(prepared), Path(output)
    manifest = json.loads((prepared / 'manifest.json').read_text(encoding='utf-8'))
    verify_file(prepared / 'windows.npz', manifest['artifact_sha256'])
    with np.load(prepared / 'windows.npz', allow_pickle=False) as data:
        train, select = data['role'] == 'train', data['role'] == 'model_select'
        if not train.any() or not select.any():
            raise ValueError('Need nonempty train and model_select')
        # Explicit data plumbing check, not a TinyML research baseline.
        def features(mask):
            x = (data['x'][mask] - data['mean']) / data['scale']
            return np.concatenate([x.mean(axis=2), x.std(axis=2)], axis=1)
        x_train, x_select = features(train), features(select)
        classes = np.unique(data['y'][train])
        centroids = np.stack([x_train[data['y'][train] == c].mean(axis=0) for c in classes])
        predicted = classes[((x_select[:, None] - centroids[None]) ** 2).sum(axis=2).argmin(axis=1)]
        metrics = dict(stage='P1_DATA_SANITY_ONLY', method='nearest_centroid_mean_std',
                       train_windows=int(train.sum()), model_select_windows=int(select.sum()),
                       model_select_accuracy=float((predicted == data['y'][select]).mean()),
                       final_test_evaluated=False, cic_cal_evaluated=False,
                       int8_model=False, hardware_status='NOT_MEASURED',
                       formal_iid_guarantee=False)
    # Refuse accidental overwrite of an existing experiment.
    output.mkdir(parents=True, exist_ok=False)
    try:
        revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
        dirty = bool(subprocess.check_output(['git', 'status', '--porcelain'], text=True).strip())
    except (OSError, subprocess.CalledProcessError):
        revision, dirty = None, None
    run = dict(created_utc=datetime.now(timezone.utc).isoformat(), commit=revision,
               working_tree_dirty=dirty, python=platform.python_version(),
               source_manifest=manifest, input_sha256=sha256(prepared / 'windows.npz'),
               command=sys.argv, metrics_sha256=None)
    (output / 'metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
    run['metrics_sha256'] = sha256(output / 'metrics.json')
    (output / 'manifest.json').write_text(json.dumps(run, indent=2), encoding='utf-8')
    return metrics


def main(argv=None):
    parser = argparse.ArgumentParser(description='FERC-TinyML reproducible research CLI')
    commands = parser.add_subparsers(dest='command', required=True)
    data = commands.add_parser('data', help='Raw dataset preparation and inspection')
    actions = data.add_subparsers(dest='action', required=True)
    prep = actions.add_parser('prepare')
    prep.add_argument(
        '--dataset',
        choices=('uci_har', 'wisdm', 'motionsense', 'pamap2', 'mhealth',
                 'kuhar', 'wisdm2019', 'harth', 'har70plus', 'hhar'),
        required=True,
    )
    prep.add_argument('--config', type=Path, required=True)
    inspect = actions.add_parser('inspect')
    inspect.add_argument('--prepared', type=Path, required=True)
    smoke = commands.add_parser('smoke', help='P1 centroid sanity check; no final test evaluation')
    smoke.add_argument('--prepared', type=Path, default=Path('data/prepared/uci_har'))
    smoke.add_argument('--output', type=Path,
                       default=Path('results') / ('p1-smoke-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')))
    train = commands.add_parser('train', help='P2 FP32 warmup, QAT, actual INT8 export; train/select only')
    train.add_argument('--config', type=Path, required=True)
    train.add_argument('--seed', type=int, required=True)
    train.add_argument('--run-id')
    fit=commands.add_parser('fit-router',help='P3 frozen-INT8 EEFP-related routing adaptation')
    fit.add_argument('--method',choices=['eefp'],required=True)
    fit.add_argument('--run-id',required=True,help='Existing P2 backbone run ID')
    fit.add_argument('--config',type=Path,default=Path('configs/router.yaml'))
    fit.add_argument('--seed',type=int,default=42)
    fit.add_argument('--router-id',help='Fresh P3 output run ID')
    audit=commands.add_parser('audit-eefp',help='Run isolated, unmodified official EEFP key functions')
    audit.add_argument('--source',type=Path,default=Path('third_party/rethinking-calibration-for-eenns-main'))
    audit.add_argument('--archive',type=Path,default=Path('data/raw/eefp.zip'))
    audit.add_argument('--output',type=Path,default=Path('reports/p3_official_audit.json'))
    calibrate=commands.add_parser('calibrate',help='P4 fixed-sequence CIC on a frozen P3 route')
    calibrate.add_argument('--method',choices=['cic_cp','cic_h'],required=True)
    calibrate.add_argument('--risk',type=float,required=True)
    calibrate.add_argument('--delta',type=float,required=True)
    calibrate.add_argument('--run-id',required=True,help='Existing completed P3 router run ID')
    calibrate.add_argument('--config',type=Path,default=Path('configs/calibration.yaml'))
    calibrate.add_argument('--calibration-id',help='Fresh P4 output run ID')
    evaluate=commands.add_parser('evaluate',help='P5 four-way matched ablation')
    evaluate.add_argument('--variant',choices=['all'],required=True)
    evaluate.add_argument('--run-id',required=True,help='Existing completed P3 router run ID')
    evaluate.add_argument('--config',type=Path,default=Path('configs/ablation.yaml'))
    evaluate.add_argument('--seed',type=int,default=42)
    evaluate.add_argument('--output-id',help='Fresh P5 aggregate output ID')
    study=commands.add_parser('study',help='P6 multi-seed final-test study')
    study.add_argument('--config',type=Path,default=Path('configs/p6.yaml'))
    study.add_argument('--dataset',choices=['all','uci_har','wisdm'],default='all')
    study.add_argument('--seeds',help='Comma-separated training seeds; default from config')
    study.add_argument('--output-id',required=True)
    recover=commands.add_parser('recover-p6',help='Rebuild P6 aggregates from completed frozen final-test runs')
    recover.add_argument('--config',type=Path,default=Path('configs/p6.yaml'))
    recover.add_argument('--dataset',choices=['all','uci_har','wisdm'],default='all')
    recover.add_argument('--seeds',help='Comma-separated existing seeds')
    recover.add_argument('--output-id',required=True)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(levelname)s %(message)s')
    try:
        if args.command == 'data' and args.action == 'prepare':
            config = yaml.safe_load(args.config.read_text(encoding='utf-8'))
            if config['dataset'] != args.dataset:
                raise ValueError('--dataset and config disagree')
            result = prepare(config)
        elif args.command == 'data':
            result = json.loads((args.prepared / 'manifest.json').read_text(encoding='utf-8'))
            actual = sha256(args.prepared / 'windows.npz')
            if actual != result['artifact_sha256']:
                raise ValueError('Prepared artifact SHA256 mismatch')
        elif args.command == 'train':
            from .experiment import train_experiment
            config = yaml.safe_load(args.config.read_text(encoding='utf-8'))
            result = train_experiment(config, args.seed, args.run_id)
        elif args.command == 'fit-router':
            from .router_experiment import fit_router_experiment
            config=yaml.safe_load(args.config.read_text(encoding='utf-8'))
            result=fit_router_experiment(config,args.run_id,args.seed,args.router_id)
        elif args.command == 'audit-eefp':
            from .official_eefp import run_official_smoke
            result=run_official_smoke(args.source,args.archive)
            args.output.parent.mkdir(parents=True,exist_ok=True)
            args.output.write_text(json.dumps(result,indent=2),encoding='utf-8')
        elif args.command == 'calibrate':
            from .calibration_experiment import calibrate_experiment
            config=yaml.safe_load(args.config.read_text(encoding='utf-8'))
            method={'cic_cp':'cp','cic_h':'hoeffding'}[args.method]
            result=calibrate_experiment(config,args.run_id,method,args.risk,args.delta,
                                        args.calibration_id)
        elif args.command == 'evaluate':
            from .p5_experiment import run_ablation
            config=yaml.safe_load(args.config.read_text(encoding='utf-8'))
            result=run_ablation(config,args.seed,args.run_id,args.output_id)
        elif args.command == 'study':
            from .p6_experiment import run_p6_study, write_p6_reports
            config=yaml.safe_load(args.config.read_text(encoding='utf-8'))
            config['training']=yaml.safe_load(Path(config['experiment_config']).read_text(encoding='utf-8'))
            config['router']=yaml.safe_load(Path(config['router_config']).read_text(encoding='utf-8'))
            config['thresholds']=yaml.safe_load(Path(config['calibration_config']).read_text(encoding='utf-8'))['thresholds']
            datasets=list(config['datasets']) if args.dataset=='all' else [args.dataset]
            seeds=([int(value) for value in args.seeds.split(',')]
                   if args.seeds else config['seeds'])
            result=run_p6_study(config,datasets,seeds,args.output_id)
            result['reports']=write_p6_reports(config,Path(config['output_root'])/args.output_id)
        elif args.command == 'recover-p6':
            from .p6_experiment import recover_p6_study, write_p6_reports
            config=yaml.safe_load(args.config.read_text(encoding='utf-8'))
            config['training']=yaml.safe_load(Path(config['experiment_config']).read_text(encoding='utf-8'))
            config['router']=yaml.safe_load(Path(config['router_config']).read_text(encoding='utf-8'))
            config['thresholds']=yaml.safe_load(Path(config['calibration_config']).read_text(encoding='utf-8'))['thresholds']
            datasets=list(config['datasets']) if args.dataset=='all' else [args.dataset]
            seeds=([int(value) for value in args.seeds.split(',')]
                   if args.seeds else config['seeds'])
            result=recover_p6_study(config,datasets,seeds,args.output_id)
            result['reports']=write_p6_reports(config,Path(config['output_root'])/args.output_id)
        else:
            result = data_sanity(args.prepared, args.output)
        print(json.dumps(result, indent=2))
        return 0
    except Exception:
        logging.exception('Command failed; no synthetic fallback was used')
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
