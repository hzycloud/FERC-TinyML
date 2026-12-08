"""Apply CIC to final scores of a frozen P2+P3 complete route."""
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import re
import subprocess
import sys
import zipfile

import numpy as np
import torch
import yaml

from .cic import calibrate_cic
from .data import sha256, verify_file
from .models import load_int8
from .router_experiment import load_router
from .routing import route_failure


def _verify_run(directory):
    manifest = json.loads((directory/'manifest.json').read_text())
    if manifest.get('status') != 'COMPLETED':
        raise ValueError(f'Incomplete run: {directory}')
    for name,digest in manifest.get('artifacts',{}).items():
        verify_file(directory/name,digest)
    return manifest


def load_calibration_data(directory):
    """Load only the frozen CIC-cal role, using train-only normalization."""
    directory = Path(directory)
    manifest = json.loads((directory/'manifest.json').read_text())
    verify_file(directory/'windows.npz',manifest['artifact_sha256'])
    with np.load(directory/'windows.npz',allow_pickle=False) as data:
        roles,subjects = data['role'],data['subject']
        if set(roles) != {'train','router_fit','model_select','cic_cal','test'}:
            raise ValueError('Five data roles required')
        for role,cohort in manifest['subject_split'].items():
            if set(subjects[roles == role].tolist()) != set(cohort):
                raise ValueError('Subject manifest and data disagree')
        for subject in np.unique(subjects):
            if len(set(roles[subjects == subject].tolist())) != 1:
                raise ValueError('Subject leakage')
        mask = roles == 'cic_cal'
        if not mask.any():
            raise ValueError('CIC calibration split is empty')
        mean,scale = data['mean'],data['scale']
        if not np.isfinite(mean).all() or not np.isfinite(scale).all() or np.any(scale <= 0):
            raise ValueError('Invalid train normalization')
        x = ((data['x'][mask]-mean)/scale).astype(np.float32)
        y = data['y'][mask].astype(np.int64)
        selected_subjects = subjects[mask].astype(np.int64)
        ids = data['ids'][mask].astype(str)
    if not np.isfinite(x).all() or not np.isin(y,np.arange(6)).all():
        raise ValueError('Invalid CIC-calibration data')
    return dict(x=x,y=y,subject=selected_subjects,ids=ids,manifest=manifest,
        normalizer=dict(mean=mean.reshape(-1).tolist(),scale=scale.reshape(-1).tolist(),
                        fit_split='train'))


def _validate_settings(method,risk,delta,thresholds):
    if method not in ('cp','hoeffding'):
        raise ValueError('Unknown CIC method')
    if not np.isfinite(risk) or not 0 < risk < 1:
        raise ValueError('risk must be in (0,1)')
    if not np.isfinite(delta) or not 0 < delta < 1:
        raise ValueError('delta must be in (0,1)')
    values = np.asarray(thresholds,dtype=float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all() or np.any(np.diff(values) <= 0):
        raise ValueError('thresholds must be a finite strictly increasing sequence')


def calibrate_experiment(config,router_id,method,risk,delta,calibration_id=None):
    _validate_settings(method,risk,delta,config['thresholds'])
    valid_id = lambda value: bool(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,100}',value))
    if not valid_id(router_id):
        raise ValueError('Invalid router ID')
    calibration_id = calibration_id or (
        f'p4-{method}-r{risk:.2f}-d{delta:.2f}-' +
        datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
    if not valid_id(calibration_id):
        raise ValueError('Invalid calibration ID')
    if not isinstance(config['threads'],int) or config['threads'] < 1:
        raise ValueError('threads must be a positive integer')

    root = Path(config['results'])
    router_dir = root/router_id
    output = root/calibration_id
    if output.exists():
        raise FileExistsError(output)
    router_manifest = _verify_run(router_dir)
    parent_p2 = root/router_manifest['parent_id']
    parent_manifest = _verify_run(parent_p2)
    verify_file(parent_p2/'manifest.json',router_manifest['parent_manifest_sha256'])
    if parent_manifest['status'] != 'COMPLETED':
        raise ValueError('P2 parent incomplete')

    prepared = Path(parent_manifest['config']['prepared'])
    data = load_calibration_data(prepared)
    if data['manifest'] != parent_manifest['source_manifest']:
        raise ValueError('Calibration data manifest changed since backbone training')
    quant_info = json.loads((parent_p2/'export'/'quantization.json').read_text())
    if quant_info['normalization'] != data['normalizer']:
        raise ValueError('Calibration normalization differs from frozen export')
    router_metrics = json.loads((router_dir/'metrics.json').read_text())
    policy = router_metrics['policies']['eefp']
    if policy is None:
        raise ValueError('Frozen P3 router has no selected EEFP route')
    router, router_manifest_again = load_router(router_dir)
    if router_manifest_again != router_manifest:
        raise ValueError('Router manifest changed during verification')
    model = load_int8(parent_p2/'export').eval()

    torch.set_num_threads(config['threads'])
    torch.use_deterministic_algorithms(True)
    threshold = float(policy['threshold'])
    budget = float(router_metrics['per_sample_backbone_macs_budget'])
    accept_mass = float(router_manifest['config']['accept_mass'])
    predictions,uncertainty,errors,exits,ids = [],[],[],[],[]
    for x,y,identifier in zip(data['x'],data['y'],data['ids']):
        row = route_failure(model,router,torch.from_numpy(x[None]),'eefp',
                            threshold,budget,accept_mass)
        predictions.append(row['prediction'])
        uncertainty.append(row['uncertainty'])
        errors.append(int(row['prediction'] != int(y)))
        exits.append(row['exit'])
        ids.append(identifier)
    predictions = np.asarray(predictions,dtype=np.int64)
    uncertainty = np.asarray(uncertainty,dtype=np.float64)
    errors = np.asarray(errors,dtype=np.int8)
    exits = np.asarray(exits,dtype=np.int8)
    result = calibrate_cic(uncertainty,errors,config['thresholds'],risk,delta,method)
    accepted = np.zeros(len(errors),dtype=bool) if result['threshold'] is None else uncertainty <= result['threshold']
    descriptive = dict(scope='CIC-calibration-set description only; not held-out validation',
        sample_count=len(errors),overall_accuracy=float(1-errors.mean()),
        acceptance_rate=float(accepted.mean()),
        selective_risk=float(errors[accepted].mean()) if accepted.any() else None,
        exit_counts=np.bincount(exits,minlength=3).tolist(),
        subject_counts={str(s):int((data['subject']==s).sum()) for s in np.unique(data['subject'])})

    output.mkdir(parents=True,exist_ok=False)
    (output/'config.yaml').write_text(yaml.safe_dump(dict(config,method=method,risk=risk,
        delta=delta,router_id=router_id,calibration_id=calibration_id)))
    np.savez_compressed(output/'calibration_pairs.npz',ids=np.asarray(ids),
        subject=data['subject'],labels=data['y'],prediction=predictions,
        uncertainty=uncertainty,error=errors,exit=exits,
        accepted_by_cic=accepted,is_test=np.zeros(len(errors),dtype=bool))
    project = Path(__file__).resolve().parents[2]
    with zipfile.ZipFile(output/'source_snapshot.zip','w',zipfile.ZIP_DEFLATED) as archive:
        files = sorted((project/'src/ferc_tinyml').rglob('*.py'))
        files += [project/name for name in ('pyproject.toml','requirements.lock','AGENTS.md',
                                             'reports/source_manifest.json')]
        for path in files:
            archive.writestr(str(path.relative_to(project)).replace('\\','/'),path.read_bytes())
    metrics = dict(
        status='COMPLETED',stage='P4_COMPLETE_ROUTE_CIC',method=method,
        risk=float(risk),delta=float(delta),result=result,
        frozen_route=dict(method='eefp',stop_threshold=threshold,
            router_id=router_id,backbone_id=router_manifest['parent_id'],
            per_sample_backbone_macs_budget=budget,accept_mass_ignored_for_cic=accept_mass),
        calibration_set_descriptive=descriptive,
        candidate_thresholds_fixed_independently=True,
        calibration_data_used=True,test_data_used=False,final_test_evaluated=False,
        statistical_guarantee_applicable_to_har=False,
        assumption_note='HAR windows are dependent; no finite-sample HAR guarantee is claimed',
        hardware_status='NOT_MEASURED')
    (output/'metrics.json').write_text(json.dumps(metrics,indent=2))
    manifest = dict(
        status='RUNNING',stage='P4_COMPLETE_ROUTE_CIC',calibration_id=calibration_id,
        commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        working_tree_dirty=bool(subprocess.check_output(['git','status','--porcelain'],text=True).strip()),
        router_id=router_id,router_manifest_sha256=sha256(router_dir/'manifest.json'),
        backbone_id=str(parent_p2),backbone_manifest_sha256=sha256(parent_p2/'manifest.json'),
        input_sha256=data['manifest']['artifact_sha256'],config=config,method=method,
        risk=risk,delta=delta,command=sys.argv,python=platform.python_version(),
        torch=torch.__version__,numpy=np.__version__,host=platform.platform(),
        threads=config['threads'],source_snapshot_sha256=sha256(output/'source_snapshot.zip'),
        calibration_data_used=True,test_data_used=False,final_test_evaluated=False,
        artifacts={})
    path = output/'manifest.json'
    path.write_text(json.dumps(manifest,indent=2))
    try:
        _verify_run(router_dir)
        _verify_run(parent_p2)
        verify_file(parent_p2/'manifest.json',router_manifest['parent_manifest_sha256'])
        if sha256(router_dir/'manifest.json') != manifest['router_manifest_sha256']:
            raise ValueError('Router manifest changed during calibration')
        if sha256(parent_p2/'manifest.json') != manifest['backbone_manifest_sha256']:
            raise ValueError('Backbone manifest changed during calibration')
        manifest['status'] = 'COMPLETED'
        manifest['artifacts'] = {str(p.relative_to(output)).replace('\\','/'):sha256(p)
            for p in output.rglob('*') if p.is_file() and p != path}
        path.write_text(json.dumps(manifest,indent=2))
        return metrics
    except Exception as error:
        manifest.update(status='FAILED',error=repr(error))
        path.write_text(json.dumps(manifest,indent=2))
        raise
