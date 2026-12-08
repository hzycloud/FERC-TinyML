"""Frozen-backbone EEFP-related routing experiments; no calibration/test fitting."""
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
import torch
import yaml

from .data import sha256, verify_file
from .experiment import predictions
from .models import evidence_stats, load_int8
from .routing import FailureRouter, METHODS, route_failure, stopping_score, stop_targets, score_auc


def load_router_data(directory):
    directory=Path(directory)
    manifest=json.loads((directory/'manifest.json').read_text())
    verify_file(directory/'windows.npz',manifest['artifact_sha256'])
    result={'manifest':manifest}
    with np.load(directory/'windows.npz',allow_pickle=False) as data:
        roles,subjects=data['role'],data['subject']
        for role,cohort in manifest['subject_split'].items():
            if set(subjects[roles==role].tolist())!=set(cohort):
                raise ValueError('Data and subject manifest disagree')
        if set(roles)!={'train','router_fit','model_select','cic_cal','test'}:
            raise ValueError('Five roles required')
        for s in np.unique(subjects):
            if len(set(roles[subjects==s].tolist()))!=1:
                raise ValueError('Subject leakage')
        mean,scale=data['mean'],data['scale']
        if not np.isfinite(mean).all() or not np.isfinite(scale).all() or np.any(scale<=0):
            raise ValueError('Invalid normalizer')
        result['normalizer']=dict(mean=mean.reshape(-1).tolist(),scale=scale.reshape(-1).tolist(),fit_split='train')
        for role in ('router_fit','model_select'):
            mask=roles==role
            x=((data['x'][mask]-mean)/scale).astype(np.float32)
            y=data['y'][mask]
            if not len(y) or not np.isfinite(x).all() or not np.issubdtype(y.dtype,np.integer) or not np.isin(y,np.arange(6)).all():
                raise ValueError('Invalid router data')
            result[role]=(torch.from_numpy(x),torch.from_numpy(y.astype(np.int64)))
    return result


def choose_candidate(rows,mean_limit):
    feasible=[row for row in rows if row['mean_total_macs']<=mean_limit]
    return min(feasible,key=lambda r:(-r['overall_accuracy'],r['mean_total_macs'],r['threshold'])) if feasible else None


def _summarize(exits,predicted,uncertainty,labels,costs,router,method,accept_mass):
    accepted=uncertainty<=accept_mass
    correct=predicted==labels.numpy()
    backbone=np.asarray(costs)[exits]
    gates=(router.gate_macs(0)+(exits>=1)*router.gate_macs(1)) if method=='eefp' else np.zeros(len(exits),dtype=int)
    return dict(overall_accuracy=float(correct.mean()),acceptance_rate=float(accepted.mean()),
        selective_risk=float(1-correct[accepted].mean()) if accepted.any() else None,
        exit_counts=np.bincount(exits,minlength=3).tolist(),
        mean_backbone_macs=float(backbone.mean()),mean_gate_macs=float(gates.mean()),
        mean_total_macs=float((backbone+gates).mean()))


@torch.inference_mode()
def _candidate(router,outputs,labels,method,threshold,budget,costs,accept_mass):
    probs=[evidence_stats(e)['probabilities'] for e in outputs]
    exits=np.full(len(labels),2,dtype=int)
    active=np.ones(len(labels),dtype=bool)
    for i in range(2):
        score=stopping_score(outputs[i],probs[:i+1],method,router).numpy()
        stop=active & ((score>threshold) | (costs[i+1]>budget))
        exits[stop]=i
        active[stop]=False
    row_index=np.arange(len(labels))
    predicted=torch.stack([e.argmax(1) for e in outputs],dim=1).numpy()[row_index,exits]
    uncertainty=torch.stack([evidence_stats(e)['mass'] for e in outputs],dim=1).numpy()[row_index,exits]
    summary=_summarize(exits,predicted,uncertainty,labels,costs,router,method,accept_mass)
    summary['threshold']=threshold
    return summary,dict(exits=exits,predicted=predicted,uncertainty=uncertainty,
                        accepted=uncertainty<=accept_mass)


def _verify_parent(directory):
    manifest=json.loads((directory/'manifest.json').read_text())
    if manifest['status']!='COMPLETED' or manifest['evaluated_split']!='model_select':
        raise ValueError('Require completed P2 development run')
    for name,digest in manifest['artifacts'].items():
        verify_file(directory/name,digest)
    return manifest


def fit_router_experiment(config,parent_id,seed,router_id=None):
    valid_id=lambda value: bool(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,100}',value))
    if not valid_id(parent_id):
        raise ValueError('Invalid parent run ID')
    router_id=router_id or 'p3-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')+f'-s{seed}'
    if not valid_id(router_id):
        raise ValueError('Invalid router ID')
    for key in ('epochs','threads','hidden','top_k'):
        if not isinstance(config[key],int) or isinstance(config[key],bool) or config[key]<1:
            raise ValueError(f'{key} must be a positive integer')
    thresholds=config['thresholds']
    if not thresholds or any(not np.isfinite(t) or not 0<=t<=1 for t in thresholds) or thresholds!=sorted(set(thresholds)):
        raise ValueError('Require strictly increasing finite thresholds in [0,1]')
    if not np.isfinite(config['learning_rate']) or config['learning_rate']<=0 or not 0<=config['accept_mass']<=1:
        raise ValueError('Invalid learning rate or acceptance mass')
    if config['budget_exit'] not in (0,1,2) or config['mean_cost_exit'] not in (0,1,2):
        raise ValueError('Invalid budget exit')
    root=Path(config['results'])
    parent,out=root/parent_id,root/router_id
    if out.exists():
        raise FileExistsError(out)
    parent_manifest=_verify_parent(parent)
    data=load_router_data(parent_manifest['config']['prepared'])
    if data['manifest']!=parent_manifest['source_manifest']:
        raise ValueError('Data manifest changed since backbone training')
    quant_info=json.loads((parent/'export/quantization.json').read_text())
    if quant_info['normalization']!=data['normalizer']:
        raise ValueError('Normalizer changed since quantization')
    torch.set_num_threads(config['threads'])
    torch.use_deterministic_algorithms(True)
    model=load_int8(parent/'export').eval()
    x,y=data['router_fit']
    select_x,select_y=data['model_select']
    fit_outputs=predictions(model,x,128)
    select_outputs=predictions(model,select_x,128)
    targets=stop_targets(fit_outputs,y)
    fit_probs=[evidence_stats(e)['probabilities'].detach().clone() for e in fit_outputs]
    torch.manual_seed(seed)
    router=FailureRouter(classes=model.spec['classes'],top_k=config['top_k'],hidden=config['hidden'])
    out.mkdir(parents=True,exist_ok=False)
    (out/'config.yaml').write_text(yaml.safe_dump(dict(config,seed=seed,parent_id=parent_id,router_id=router_id)))
    project=Path(__file__).resolve().parents[2]
    with zipfile.ZipFile(out/'source_snapshot.zip','w',zipfile.ZIP_DEFLATED) as archive:
        files=sorted((project/'src/ferc_tinyml').rglob('*.py'))
        files += [project/name for name in ('pyproject.toml','requirements.lock','AGENTS.md','reports/source_manifest.json')]
        for path in files:
            archive.writestr(str(path.relative_to(project)).replace('\\','/'),path.read_bytes())
    manifest=dict(status='RUNNING',stage='P3_ROUTER_ADAPTATION',seed=seed,run_id=router_id,
        commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        working_tree_dirty=bool(subprocess.check_output(['git','status','--porcelain'],text=True).strip()),
        parent_id=parent_id,parent_manifest_sha256=sha256(parent/'manifest.json'),
        parent_source_sha256=parent_manifest['source_manifest']['artifact_sha256'],
        config=config,command=sys.argv,python=platform.python_version(),torch=torch.__version__,
        numpy=np.__version__,host=platform.platform(),source_snapshot_sha256=sha256(out/'source_snapshot.zip'),
        data_counts=dict(router_fit=len(y),model_select=len(select_y)),
        calibration_data_used=False,final_test_evaluated=False,artifacts={})
    path=out/'manifest.json'
    path.write_text(json.dumps(manifest,indent=2))
    try:
        optimizer=torch.optim.Adam(router.parameters(),lr=config['learning_rate'])
        for epoch in range(config['epochs']):
            router.train()
            optimizer.zero_grad(set_to_none=True)
            loss=torch.stack([torch.nn.functional.binary_cross_entropy_with_logits(
                router(fit_probs[:i+1]),targets[:,i]) for i in range(2)]).mean()
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite router loss')
            loss.backward()
            optimizer.step()
            with (out/'epochs.jsonl').open('a') as log:
                log.write(json.dumps(dict(epoch=epoch+1,router_fit_loss=float(loss.detach())))+'\n')
        router.eval()
        torch.save(dict(spec=router.spec,state_dict=router.state_dict()),out/'router.pt')
        costs=model.cost_profile()
        budget,mean_limit=costs[config['budget_exit']],costs[config['mean_cost_exit']]
        select_probs=[evidence_stats(e)['probabilities'] for e in select_outputs]
        select_targets=stop_targets(select_outputs,select_y)
        metrics=dict(stage='P3_ROUTING_ONLY',label='EEFP-related HAR adaptation, terminal mass heuristic',
            parameters=sum(p.numel() for p in router.parameters()),router_weight_bytes=sum(p.numel()*p.element_size() for p in router.parameters()),
            backbone_frozen=True,mean_total_macs_limit=mean_limit,per_sample_backbone_macs_budget=budget,
            candidates={},policies={},target_auroc={},correctness_auroc={},offline_online_parity=False,
            offline_online_verified_methods=[],offline_online_verified_samples=0,
            fit_stop_positive_rates=targets.mean(0).tolist(),
            select_stop_positive_rates=select_targets.mean(0).tolist(),
            calibration_data_used=False,final_test_evaluated=False,risk_certificate=False,
            hardware_status='NOT_MEASURED',router_arithmetic='FP32 host MLP; backbone remains INT8')
        archive_arrays={'labels':select_y.numpy(),'stop_targets':select_targets.numpy()}
        for method in METHODS:
            metrics['target_auroc'][method]=[]
            metrics['correctness_auroc'][method]=[]
            for i in range(2):
                with torch.inference_mode():
                    score=stopping_score(select_outputs[i],select_probs[:i+1],method,router)
                metrics['target_auroc'][method].append(score_auc(score,select_targets[:,i]))
                metrics['correctness_auroc'][method].append(score_auc(score,select_outputs[i].argmax(1)==select_y))
                archive_arrays[f'{method}_stopscore_{i}']=score.numpy()
            candidates=[_candidate(router,select_outputs,select_y,method,t,budget,costs,config['accept_mass'])[0] for t in thresholds]
            metrics['candidates'][method]=candidates
            selected=choose_candidate(candidates,mean_limit)
            if selected is None:
                metrics['policies'][method]=None
                continue
            _,expected=_candidate(router,select_outputs,select_y,method,selected['threshold'],budget,costs,config['accept_mass'])
            rows,latencies,gate_ns,calls=[],[],[],0
            for sample in select_x:
                start=time.perf_counter_ns()
                row=route_failure(model,router,sample[None],method,selected['threshold'],budget,config['accept_mass'])
                latencies.append((time.perf_counter_ns()-start)/1e6)
                gate_ns.append(row['scoring_ns'])
                calls+=row['gate_calls']
                rows.append(row)
            actual=dict(exits=np.array([r['exit'] for r in rows]),predicted=np.array([r['prediction'] for r in rows]),
                        uncertainty=np.array([r['uncertainty'] for r in rows],dtype=np.float32),
                        accepted=np.array([r['accepted'] for r in rows]))
            if not all(np.array_equal(actual[k],expected[k]) for k in actual):
                raise ValueError(f'Offline/online route mismatch: {method}')
            metrics['offline_online_verified_methods'].append(method)
            metrics['offline_online_verified_samples']+=len(select_y)
            metrics['offline_online_parity']=True
            policy=dict(selected,host_latency_ms=dict(mean=float(np.mean(latencies)),p50=float(np.quantile(latencies,.5)),p95=float(np.quantile(latencies,.95))),
                host_scoring_ns_per_sample=float(np.mean(gate_ns)),
                host_scoring_ns_per_learned_gate=float(sum(gate_ns)/calls) if calls else None,
                learned_gate_calls=calls,scoring_scope='Feature construction and stop scoring, excluding backbone and base Dirichlet normalization',
                risk_certificate=False)
            metrics['policies'][method]=policy
            archive_arrays.update({f'{method}_{k}':v for k,v in actual.items()})
        np.savez_compressed(out/'select_routes.npz',**archive_arrays)
        with torch.inference_mode():
            np.savez_compressed(out/'fit_targets_scores.npz',targets=targets.numpy(),
                score_0=torch.sigmoid(router(fit_probs[:1])).numpy(),score_1=torch.sigmoid(router(fit_probs[:2])).numpy())
        # Verify sealed backbone artifacts were not modified during fitting/evaluation.
        _verify_parent(parent)
        after=predictions(model,select_x,128)
        if not all(torch.equal(a,b) for a,b in zip(select_outputs,after)):
            raise ValueError('Backbone outputs changed during router fitting')
        metrics['backbone_outputs_unchanged']=True
        (out/'metrics.json').write_text(json.dumps(metrics,indent=2))
        manifest['status']='COMPLETED'
        manifest['artifacts']={str(p.relative_to(out)).replace('\\','/'):sha256(p) for p in out.rglob('*') if p.is_file() and p!=path}
        path.write_text(json.dumps(manifest,indent=2))
        return metrics
    except Exception as error:
        manifest.update(status='FAILED',error=repr(error))
        path.write_text(json.dumps(manifest,indent=2))
        raise


def load_router(directory):
    directory=Path(directory)
    manifest=json.loads((directory/'manifest.json').read_text())
    if manifest['status']!='COMPLETED':
        raise ValueError('Router run incomplete')
    for name,digest in manifest['artifacts'].items():
        verify_file(directory/name,digest)
    checkpoint=torch.load(directory/'router.pt',map_location='cpu',weights_only=True)
    model=FailureRouter(**checkpoint['spec'])
    model.load_state_dict(checkpoint['state_dict'])
    return model.eval(),manifest
