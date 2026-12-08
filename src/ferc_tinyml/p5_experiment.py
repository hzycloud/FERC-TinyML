"""P5 matched 2x2 ablation over one frozen P2+P3 system."""
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import re
import subprocess
import sys
import time
import zipfile

import numpy as np
import pandas as pd
import torch
import yaml

from .ablation import apply_terminal_decision, summarize_predictions
from .calibration_experiment import load_calibration_data
from .cic import calibrate_cic
from .data import sha256, verify_file
from .models import load_int8
from .router_experiment import load_router, load_router_data
from .routing import route_failure

VARIANTS = {
    'B0': ('evidential_mass','mass_heuristic'),
    'B1': ('eefp','mass_heuristic'),
    'B2': ('evidential_mass','cic'),
    'P': ('eefp','cic'),
}


def _verify_run(directory):
    manifest=json.loads((directory/'manifest.json').read_text())
    if manifest.get('status')!='COMPLETED':
        raise ValueError(f'Incomplete run: {directory}')
    for name,digest in manifest.get('artifacts',{}).items():
        verify_file(directory/name,digest)
    return manifest


def _validate(config,seed):
    if config.get('cic_method','cp')!='cp':
        raise ValueError('P5 B2/P terminal calibration is fixed to CIC-CP')
    if not np.isfinite(config['risk']) or not 0<config['risk']<1:
        raise ValueError('risk must be in (0,1)')
    if not np.isfinite(config['delta']) or not 0<config['delta']<1:
        raise ValueError('delta must be in (0,1)')
    if not np.isfinite(config['terminal_mass']) or not 0<=config['terminal_mass']<=1:
        raise ValueError('terminal_mass must be in [0,1]')
    if not isinstance(config['threads'],int) or config['threads']<1:
        raise ValueError('threads must be a positive integer')
    thresholds=np.asarray(config['thresholds'],dtype=float)
    if thresholds.ndim!=1 or not len(thresholds) or not np.isfinite(thresholds).all() or np.any(np.diff(thresholds)<=0):
        raise ValueError('thresholds must be finite and strictly increasing')
    if not isinstance(seed,int):
        raise ValueError('seed must be an integer')


def _route(model,router,x,method,threshold,budget,accept_mass):
    rows,timings=[],[]
    for sample in x:
        sample=torch.as_tensor(sample,dtype=torch.float32)
        start=time.perf_counter_ns()
        rows.append(route_failure(model,router,sample[None],method,threshold,
                                  budget,accept_mass))
        timings.append((time.perf_counter_ns()-start)/1e6)
    prediction=np.array([row['prediction'] for row in rows],dtype=np.int64)
    uncertainty=np.array([row['uncertainty'] for row in rows],dtype=np.float64)
    exit_index=np.array([row['exit'] for row in rows],dtype=np.int8)
    backbone=np.array([row['macs'] for row in rows],dtype=np.int64)
    gate=np.array([row['gate_macs'] for row in rows],dtype=np.int64)
    stop_score=np.array([np.nan if row['stop_score'] is None else row['stop_score']
                         for row in rows],dtype=np.float64)
    return dict(prediction=prediction,uncertainty=uncertainty,exit=exit_index,
                backbone_macs=backbone,gate_macs=gate,stop_score=stop_score,
                timings_ms=np.asarray(timings,dtype=np.float64))


def _select_metadata(prepared, manifest):
    prepared=Path(prepared)
    verify_file(prepared/'windows.npz',manifest['artifact_sha256'])
    with np.load(prepared/'windows.npz',allow_pickle=False) as data:
        roles=data['role']
        mask=roles=='model_select'
        ids=data['ids'][mask].astype(str)
        subjects=data['subject'][mask].astype(np.int64)
        labels=data['y'][mask].astype(np.int64)
    if len(ids)!=len(set(ids.tolist())):
        raise ValueError('Duplicate model-select IDs')
    return ids,subjects,labels


def _write_group(directory, variant, config, seed, run_id, route_method,
                 terminal_mode, terminal_threshold, null, routed, select,
                 route_threshold, budget, cost_profile, parent_hashes, source_snapshot_sha256,
                 calibration_result):
    accepted=apply_terminal_decision(routed['uncertainty'],terminal_mode,
                                     terminal_threshold)
    labels=select['labels']
    errors=(routed['prediction']!=labels).astype(np.int8)
    if not np.array_equal(routed['backbone_macs'],
                          np.asarray(cost_profile)[routed['exit']]):
        raise ValueError('Routed backbone cost disagrees with cost profile')
    metrics=summarize_predictions(labels,routed['prediction'],errors,accepted,
        routed['exit'],np.asarray(cost_profile),routed['gate_macs'],null)
    metrics.update(
        stage='P5_MATCHED_ABLATION',variant=variant,seed=seed,
        evaluated_split='model_select',final_test_evaluated=False,
        route_method=route_method,route_threshold=route_threshold,
        route_threshold_role='model_select',
        terminal_mode=terminal_mode,
        terminal_threshold=(None if terminal_threshold is None else float(terminal_threshold)),
        calibration_role=('cic_cal' if terminal_mode=='cic' else None),
        per_sample_backbone_macs_budget=budget,
        cost_profile_macs=list(cost_profile),
        calibration_data_used=terminal_mode=='cic',
        test_data_used=False,risk_certificate=False,
        statistical_guarantee_applicable_to_har=False,
        hardware_status='NOT_MEASURED',
        baseline_scope=('TinyHAR-UQ-inspired reconstruction; original streaming CP unavailable'
                        if variant=='B0' else None),
        calibration_result=calibration_result)
    frame=pd.DataFrame(dict(
        sample_id=select['ids'],subject=select['subjects'],label=labels,
        prediction=routed['prediction'],error=errors,
        exit=routed['exit'],uncertainty=routed['uncertainty'],
        stop_score=routed['stop_score'],accepted=accepted,
        backbone_macs=routed['backbone_macs'],gate_macs=routed['gate_macs'],
        total_macs=routed['backbone_macs']+routed['gate_macs'],
        route_method=route_method,terminal_mode=terminal_mode,
        terminal_threshold=metrics['terminal_threshold'],
        variant=variant))
    frame.to_parquet(directory/'predictions.parquet',index=False,
                    compression='zstd')
    (directory/'metrics.json').write_text(json.dumps(metrics,indent=2))
    group_config=dict(config,seed=seed,run_id=run_id,variant=variant,
                      route_method=route_method,terminal_mode=terminal_mode,
                      route_threshold=route_threshold,
                      route_threshold_role='model_select',
                      calibration_role=('cic_cal' if terminal_mode=='cic' else None),
                      cost_profile_macs=list(cost_profile),
                      per_sample_backbone_macs_budget=budget)
    (directory/'config.yaml').write_text(yaml.safe_dump(group_config))
    manifest=dict(status='RUNNING',stage='P5_MATCHED_ABLATION',variant=variant,
        seed=seed,run_id=run_id,commit=parent_hashes['commit'],
        command=sys.argv,python=platform.python_version(),
        torch=torch.__version__,numpy=np.__version__,host=platform.platform(),
        working_tree_dirty=parent_hashes['working_tree_dirty'],
        parent_router_id=parent_hashes['router_id'],
        parent_router_manifest_sha256=parent_hashes['router_manifest_sha256'],
        parent_backbone_id=parent_hashes['backbone_id'],
        parent_backbone_manifest_sha256=parent_hashes['backbone_manifest_sha256'],
        data_sha256=parent_hashes['data_sha256'],
        source_snapshot_sha256=source_snapshot_sha256,
        evaluated_split='model_select',final_test_evaluated=False,
        route_threshold_role='model_select',
        calibration_role=('cic_cal' if terminal_mode=='cic' else None),
        config=group_config,
        artifacts={})
    (directory/'manifest.json').write_text(json.dumps(manifest,indent=2))
    manifest['status']='COMPLETED'
    manifest['artifacts']={name:sha256(directory/name) for name in
        ('metrics.json','predictions.parquet','config.yaml')}
    (directory/'manifest.json').write_text(json.dumps(manifest,indent=2))
    return metrics


def run_ablation(config,seed,parent_router_id,output_id=None):
    _validate(config,seed)
    valid_id=lambda value: bool(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,100}',value))
    if not valid_id(parent_router_id):
        raise ValueError('Invalid parent router ID')
    output_id=output_id or ('p5-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')+f'-s{seed}')
    if not valid_id(output_id):
        raise ValueError('Invalid output ID')
    root=Path(config['results'])
    router_dir=root/parent_router_id
    output=root/output_id
    if output.exists():
        raise FileExistsError(output)

    router_manifest=_verify_run(router_dir)
    if seed!=router_manifest['seed']:
        raise ValueError('Requested seed differs from frozen P3 seed')
    if not np.isclose(config['terminal_mass'],router_manifest['config']['accept_mass']):
        raise ValueError('Terminal heuristic differs from frozen P3 mass rule')
    backbone_dir=root/router_manifest['parent_id']
    backbone_manifest=_verify_run(backbone_dir)
    verify_file(backbone_dir/'manifest.json',router_manifest['parent_manifest_sha256'])
    prepared=Path(backbone_manifest['config']['prepared'])
    router_data=load_router_data(prepared)
    calibration_data=load_calibration_data(prepared)
    if router_data['manifest']!=backbone_manifest['source_manifest'] or calibration_data['manifest']!=backbone_manifest['source_manifest']:
        raise ValueError('Data manifest changed since backbone training')
    quant=json.loads((backbone_dir/'export'/'quantization.json').read_text())
    if quant['normalization']!=router_data['normalizer'] or quant['normalization']!=calibration_data['normalizer']:
        raise ValueError('Normalization differs from frozen export')
    router,manifest_again=load_router(router_dir)
    if manifest_again!=router_manifest:
        raise ValueError('Router manifest changed during loading')
    model=load_int8(backbone_dir/'export').eval()
    router_metrics=json.loads((router_dir/'metrics.json').read_text())
    budget=float(router_metrics['per_sample_backbone_macs_budget'])
    route_thresholds={}
    for method in ('evidential_mass','eefp'):
        policy=router_metrics['policies'][method]
        if policy is None:
            raise ValueError(f'No frozen selected route for {method}')
        route_thresholds[method]=float(policy['threshold'])
    ids,subjects,labels=_select_metadata(prepared,backbone_manifest['source_manifest'])
    calibration_ids=set(calibration_data['ids'].tolist())
    if set(ids.tolist()) & calibration_ids:
        raise ValueError('Model-select and CIC-cal sample IDs overlap')
    if set(subjects.tolist()) & set(calibration_data['subject'].tolist()):
        raise ValueError('Model-select and CIC-cal subjects overlap')
    x_select,y_select=router_data['model_select']
    if len(ids)!=len(y_select) or not np.array_equal(labels,y_select.numpy()):
        raise ValueError('Model-select metadata alignment failed')
    torch.set_num_threads(config['threads'])
    torch.use_deterministic_algorithms(True)
    routed={}
    calibration={}
    for method in ('evidential_mass','eefp'):
        routed[method]=_route(model,router,x_select,method,
            route_thresholds[method],budget,config['terminal_mass'])
        cal=_route(model,router,calibration_data['x'],method,
            route_thresholds[method],budget,config['terminal_mass'])
        cal_errors=cal['prediction']!=calibration_data['y']
        calibration[method]=calibrate_cic(
            cal['uncertainty'],cal_errors,config['thresholds'],
            config['risk'],config['delta'],'cp')

    commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    dirty=bool(subprocess.check_output(['git','status','--porcelain'],text=True).strip())
    aggregate=dict(status='RUNNING',stage='P5_MATCHED_ABLATION',seed=seed,
        run_id=output_id,commit=commit,working_tree_dirty=dirty,
        command=sys.argv,python=platform.python_version(),
        torch=torch.__version__,numpy=np.__version__,host=platform.platform(),
        evaluated_split='model_select',final_test_evaluated=False,
        variants=list(VARIANTS),config=config,
        route_threshold_role='model_select',
        calibration_role='cic_cal',
        data_counts=dict(model_select=len(ids),
                         cic_cal=len(calibration_data['ids'])),
        route_thresholds=route_thresholds,
        per_sample_backbone_macs_budget=budget,
        cost_profile_macs=list(model.cost_profile()),
        parent_router_manifest_sha256=sha256(router_dir/'manifest.json'),
        parent_backbone_manifest_sha256=sha256(backbone_dir/'manifest.json'),
        source_snapshot_sha256=None,artifacts={})
    output.mkdir(parents=True,exist_ok=False)
    manifest_path=output/'manifest.json'
    manifest_path.write_text(json.dumps(aggregate,indent=2))
    try:
        project=Path(__file__).resolve().parents[2]
        with zipfile.ZipFile(output/'source_snapshot.zip','w',zipfile.ZIP_DEFLATED) as archive:
            files=sorted((project/'src/ferc_tinyml').rglob('*.py'))
            files += [project/name for name in ('pyproject.toml','requirements.lock',
                                                 'AGENTS.md','reports/source_manifest.json')]
            for path in files:
                archive.writestr(str(path.relative_to(project)).replace('\\','/'),path.read_bytes())
        source_sha=sha256(output/'source_snapshot.zip')
        parent_hashes=dict(commit=commit,working_tree_dirty=dirty,
            router_id=parent_router_id,router_manifest_sha256=aggregate['parent_router_manifest_sha256'],
            backbone_id=router_manifest['parent_id'],
            backbone_manifest_sha256=aggregate['parent_backbone_manifest_sha256'],
            data_sha256=backbone_manifest['source_manifest']['artifact_sha256'])
        select=dict(ids=ids,subjects=subjects,labels=labels)
        results={}
        for variant,(method,terminal) in VARIANTS.items():
            directory=output/variant
            directory.mkdir()
            cic_threshold=(calibration[method]['threshold'] if terminal=='cic' else config['terminal_mass'])
            null=(terminal=='cic' and cic_threshold is None)
            results[variant]=_write_group(directory,variant,config,seed,output_id,
                method,terminal,cic_threshold,null,routed[method],select,
                route_thresholds[method],budget,model.cost_profile(),parent_hashes,source_sha,
                calibration[method] if terminal=='cic' else None)
        aggregate.update(status='COMPLETED',source_snapshot_sha256=source_sha,artifacts={})
        for path in output.rglob('*'):
            if path.is_file() and path!=manifest_path:
                aggregate['artifacts'][str(path.relative_to(output)).replace('\\','/')]=sha256(path)
        manifest_path.write_text(json.dumps(aggregate,indent=2))
        return results
    except Exception as error:
        aggregate.update(status='FAILED',error=repr(error))
        manifest_path.write_text(json.dumps(aggregate,indent=2))
        raise
