"""P6 frozen-policy final-test evaluation and robustness transforms."""
import json
from pathlib import Path
import platform
import subprocess
import sys
import zipfile

import numpy as np
import pandas as pd
import torch
import yaml

from .ablation import apply_terminal_decision, summarize_predictions
from .calibration_experiment import load_calibration_data
from .cic import calibrate_cic
from .data import sha256, verify_file
from .experiment import train_experiment
from .models import load_int8
from .p5_experiment import VARIANTS, _route, _verify_run
from .router_experiment import fit_router_experiment, load_router
from .study_metrics import aurc
from .study_metrics import aggregate_seed_metrics, paired_effect
from .study_metrics import risk_coverage_curve
from .study_metrics import summarize_values


def load_test_data(prepared, manifest):
    prepared=Path(prepared)
    verify_file(prepared/'windows.npz',manifest['artifact_sha256'])
    with np.load(prepared/'windows.npz',allow_pickle=False) as data:
        roles=data['role']
        if set(roles)!={'train','router_fit','model_select','cic_cal','test'}:
            raise ValueError('Five roles required')
        for role,cohort in manifest['subject_split'].items():
            mask=roles==role
            if set(data['subject'][mask].tolist())!=set(cohort):
                raise ValueError('Subject manifest and data disagree')
        test=roles=='test'
        if not test.any():
            raise ValueError('Test split is empty')
        mean,scale=data['mean'],data['scale']
        x=((data['x'][test]-mean)/scale).astype(np.float32)
        y=data['y'][test].astype(np.int64)
        subject=data['subject'][test].astype(np.int64)
        ids=data['ids'][test].astype(str)
        calibration_subjects=set(data['subject'][roles=='cic_cal'].tolist())
        calibration_ids=set(data['ids'][roles=='cic_cal'].tolist())
    if set(subject.tolist()) & calibration_subjects:
        raise ValueError('Test and CIC-cal subjects overlap')
    if set(ids.tolist()) & calibration_ids:
        raise ValueError('Test and CIC-cal IDs overlap')
    if not np.isfinite(x).all() or not np.isin(y,np.arange(6)).all() or len(set(ids.tolist()))!=len(ids):
        raise ValueError('Invalid test data')
    return dict(x=x,y=y,subject=subject,ids=ids,
        normalizer=dict(mean=mean.reshape(-1).tolist(),scale=scale.reshape(-1).tolist(),
                        fit_split='train'))


def _calibration_pairs(model,router,data,method,route_threshold,budget,mass):
    routed=_route(model,router,data['x'],method,route_threshold,budget,mass)
    errors=routed['prediction']!=data['y']
    return routed['uncertainty'],errors


def _condition_batch(x, condition, seed):
    if condition=='reference':
        return x.copy()
    if condition.startswith('noise_'):
        sigma=float(condition.removeprefix('noise_'))
        rng=np.random.default_rng(seed)
        return (x+rng.normal(0,sigma,size=x.shape)).astype(np.float32)
    if condition.startswith('axis_drop_'):
        channel=int(condition.removeprefix('axis_drop_'))
        if not 0<=channel<x.shape[1]:
            raise ValueError('Axis-drop channel outside input')
        result=x.copy()
        result[:,channel,:]=0.
        return result
    raise ValueError(f'Unknown robustness condition: {condition}')


def _evaluate_condition(model,router,data,condition,seed,calibrations,
                        route_thresholds,budget,config,risk_level):
    x=_condition_batch(data['x'],condition,seed)
    routed={
        method:_route(model,router,x,method,route_thresholds[method],budget,
                      config['terminal_mass'])
        for method in ('evidential_mass','eefp')
    }
    results={}
    frames=[]
    for variant,(method,terminal) in VARIANTS.items():
        threshold=(calibrations[method]['threshold'] if terminal=='cic'
                   else config['terminal_mass'])
        null=terminal=='cic' and threshold is None
        accepted=apply_terminal_decision(routed[method]['uncertainty'],terminal,threshold)
        errors=(routed[method]['prediction']!=data['y']).astype(np.int8)
        summary=summarize_predictions(data['y'],routed[method]['prediction'],errors,
            accepted,routed[method]['exit'],np.array(model.cost_profile()),
            routed[method]['gate_macs'],null)
        summary.update(variant=variant,condition=condition,
            risk_level=float(risk_level),
            terminal_threshold=(None if threshold is None else float(threshold)),
            terminal_mode=terminal,route_method=method,
            route_threshold=route_thresholds[method],
            aurc=aurc(routed[method]['uncertainty'],errors),
            host_latency_ms=dict(
                mean=float(routed[method]['timings_ms'].mean()),
                p50=float(np.quantile(routed[method]['timings_ms'],.5)),
                p95=float(np.quantile(routed[method]['timings_ms'],.95))),
            latency_scope='HOST_ONLY Python and oneDNN; not MCU')
        results[variant]=summary
        frames.append(pd.DataFrame(dict(
            condition=condition,sample_id=data['ids'],subject=data['subject'],
            risk_level=float(risk_level),
            label=data['y'],prediction=routed[method]['prediction'],
            error=errors,exit=routed[method]['exit'],
            uncertainty=routed[method]['uncertainty'],
            stop_score=routed[method]['stop_score'],accepted=accepted,
            backbone_macs=routed[method]['backbone_macs'],
            gate_macs=routed[method]['gate_macs'],
            total_macs=routed[method]['backbone_macs']+routed[method]['gate_macs'],
            route_method=method,terminal_mode=terminal,
            terminal_threshold=(None if threshold is None else float(threshold)),
            variant=variant)))
    return results,pd.concat(frames,ignore_index=True)


def evaluate_frozen_seed(prepared,root,seed,config,p2_id,p3_id,output_id='evaluation'):
    root=Path(root)
    output=root/output_id
    if output.exists():
        raise FileExistsError(output)
    router_dir=root/p3_id
    p2_dir=root/p2_id
    router_manifest=_verify_run(router_dir)
    p2_manifest=_verify_run(p2_dir)
    verify_file(p2_dir/'manifest.json',router_manifest['parent_manifest_sha256'])
    if seed!=router_manifest['seed']:
        raise ValueError('Evaluation seed differs from frozen router seed')
    if not np.isclose(config['terminal_mass'],router_manifest['config']['accept_mass']):
        raise ValueError('Terminal heuristic differs from frozen mass rule')
    router,again=load_router(router_dir)
    if again!=router_manifest:
        raise ValueError('Router changed during load')
    model=load_int8(p2_dir/'export').eval()
    if p2_manifest['source_manifest']!=json.loads((Path(prepared)/'manifest.json').read_text()):
        raise ValueError('Prepared data manifest changed')
    router_metrics=json.loads((router_dir/'metrics.json').read_text())
    route_thresholds={method:float(router_metrics['policies'][method]['threshold'])
                      for method in ('evidential_mass','eefp')}
    budget=float(router_metrics['per_sample_backbone_macs_budget'])
    calibration_data=load_calibration_data(prepared)
    risk_levels=[float(value) for value in config.get('risk_levels',[config['risk']])]
    if not risk_levels or len(set(risk_levels))!=len(risk_levels):
        raise ValueError('risk_levels must be nonempty and unique')
    calibrations={}
    for risk_level in risk_levels:
        calibrations[risk_level]={}
        for method in ('evidential_mass','eefp'):
            scores,errors=_calibration_pairs(model,router,calibration_data,method,
                route_thresholds[method],budget,config['terminal_mass'])
            calibrations[risk_level][method]=calibrate_cic(
                scores,errors,config['thresholds'],risk_level,config['delta'],'cp')
    # The test role is intentionally loaded only after all policies are frozen.
    test=load_test_data(prepared,p2_manifest['source_manifest'])
    conditions=['reference']
    conditions += [f'noise_{value}' for value in config['robustness']['noise_std']]
    conditions += [f'axis_drop_{value}' for value in config['robustness']['drop_channels']]
    evaluations={}
    frames=[]
    for risk_level in risk_levels:
        reference={}
        robustness={}
        for condition in conditions:
            result,frame=_evaluate_condition(model,router,test,condition,seed,
                calibrations[risk_level],route_thresholds,budget,config,risk_level)
            frames.append(frame)
            if condition=='reference':
                reference=result
            else:
                robustness[condition]=result
        evaluations[str(risk_level)]=dict(variants=reference,robustness=robustness)
    primary=evaluations[str(risk_levels[0])]
    output.mkdir(parents=True,exist_ok=False)
    pd.concat(frames,ignore_index=True).to_parquet(output/'predictions.parquet',
        index=False,compression='zstd')
    metrics=dict(status='COMPLETED',stage='P6_FINAL_TEST',seed=seed,
        dataset=p2_manifest['source_manifest']['dataset'],
        evaluated_split='test',test_data_used=True,final_test_evaluated=True,
        test_read_after_frozen_calibration=True,
        test_sample_count=len(test['y']),risk_levels=risk_levels,
        calibration_results={str(level):value for level,value in calibrations.items()},
        evaluations=evaluations,variants=primary['variants'],
        robustness=primary['robustness'],
        route_thresholds=route_thresholds,
        per_sample_backbone_macs_budget=budget,
        hardware_status='NOT_MEASURED',risk_certificate=False,
        statistical_guarantee_applicable_to_har=False)
    (output/'metrics.json').write_text(json.dumps(metrics,indent=2))
    (output/'config.yaml').write_text(yaml.safe_dump(dict(config,seed=seed,
        p2_id=p2_id,p3_id=p3_id,output_id=output_id)))
    project=Path(__file__).resolve().parents[2]
    with zipfile.ZipFile(output/'source_snapshot.zip','w',zipfile.ZIP_DEFLATED) as archive:
        for path in sorted((project/'src/ferc_tinyml').rglob('*.py')):
            archive.writestr(str(path.relative_to(project)).replace('\\','/'),path.read_bytes())
        for name in ('pyproject.toml','requirements.lock','AGENTS.md',
                     'reports/source_manifest.json'):
            archive.write(project/name,name)
    manifest=dict(status='COMPLETED',stage='P6_FINAL_TEST',seed=seed,
        commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        working_tree_dirty=bool(subprocess.check_output(['git','status','--porcelain'],text=True).strip()),
        p2_id=p2_id,p2_manifest_sha256=sha256(p2_dir/'manifest.json'),
        p3_id=p3_id,p3_manifest_sha256=sha256(router_dir/'manifest.json'),
        data_sha256=p2_manifest['source_manifest']['artifact_sha256'],
        evaluated_split='test',test_data_used=True,final_test_evaluated=True,
        config=config,command=sys.argv,python=platform.python_version(),
        torch=torch.__version__,numpy=np.__version__,host=platform.platform(),
        artifacts={})
    manifest['artifacts']={path.name:sha256(path) for path in output.iterdir()
                           if path.is_file()}
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2))
    return metrics


def _flatten_seed_metrics(dataset,seed,metrics):
    reference,robustness=[],[]
    for risk_key,evaluation in metrics['evaluations'].items():
        risk_level=float(risk_key)
        for variant,row in evaluation['variants'].items():
            exit_rates=np.asarray(row['exit_counts'],dtype=float)/max(1,sum(row['exit_counts']))
            reference.append(dict(
                dataset=dataset,seed=seed,risk_level=risk_level,variant=variant,
                accuracy=row['overall_accuracy'],acceptance=row['acceptance_rate'],
                selective_risk=row['selective_risk'],null=row['null'],
                accepted_only_accuracy=(None if row['selective_risk'] is None
                                        else 1-row['selective_risk']),
                exit_0_rate=exit_rates[0],exit_1_rate=exit_rates[1],
                exit_2_rate=exit_rates[2],
                mean_total_macs=row['mean_total_macs'],
                aurc=row['aurc'],host_mean_ms=row['host_latency_ms']['mean'],
                host_p50_ms=row['host_latency_ms']['p50'],
                host_p95_ms=row['host_latency_ms']['p95']))
        for condition,condition_results in evaluation['robustness'].items():
            for variant,row in condition_results.items():
                robustness.append(dict(
                    dataset=dataset,seed=seed,risk_level=risk_level,
                    condition=condition,variant=variant,
                    accuracy=row['overall_accuracy'],
                    acceptance=row['acceptance_rate'],
                    selective_risk=row['selective_risk'],null=row['null'],
                    mean_total_macs=row['mean_total_macs'],aurc=row['aurc']))
    return reference,robustness


def _summaries(seed_frame, risk_levels):
    rows=[]
    for (dataset,risk_level,variant),group in seed_frame.groupby(
            ['dataset','risk_level','variant'],sort=True):
        if float(risk_level) not in risk_levels:
            continue
        summary=aggregate_seed_metrics(group.to_dict('records'),float(risk_level))
        row=dict(dataset=dataset,risk_level=float(risk_level),variant=variant,
                 seed_count=summary['seed_count'],null_count=summary['null_count'],
                 null_rate=summary['null_rate'],
                 selective_risk_nonnull_count=summary['nonnull_count'],
                 risk_violation_count=summary['risk_violation_count'],
                 risk_violation_frequency=summary['risk_violation_frequency'])
        for name in ('accuracy','acceptance','selective_risk'):
            values=summary[name]
            if values is None:
                row.update({f'{name}_mean':None,f'{name}_std':None,
                            f'{name}_ci_low':None,f'{name}_ci_high':None})
            else:
                for key,value in values.items():
                    row[f'{name}_{key}']=value
        for name in ('mean_total_macs','aurc','host_mean_ms','host_p50_ms','host_p95_ms'):
            values=np.asarray(group[name],dtype=np.float64)
            if not np.isfinite(values).all():
                raise ValueError(f'Non-finite seed metric: {name}')
            summary_values=summarize_values(values)
            for key,value in summary_values.items():
                row[f'{name}_{key}']=value
        for rate in ('exit_0_rate','exit_1_rate','exit_2_rate'):
            row[f'{rate}_mean']=float(group[rate].mean())
        rows.append(row)
    return pd.DataFrame(rows)


def _robustness_summary(robustness_frame,risk_levels):
    rows=[]
    for (dataset,risk_level,condition,variant),group in robustness_frame.groupby(
            ['dataset','risk_level','condition','variant'],sort=True):
        if float(risk_level) not in risk_levels:
            continue
        summary=aggregate_seed_metrics(group.to_dict('records'),float(risk_level))
        row=dict(dataset=dataset,risk_level=float(risk_level),
                 condition=condition,variant=variant,
                 seed_count=summary['seed_count'],null_count=summary['null_count'],
                 null_rate=summary['null_rate'],
                 selective_risk_nonnull_count=summary['nonnull_count'],
                 risk_violation_count=summary['risk_violation_count'],
                 risk_violation_frequency=summary['risk_violation_frequency'])
        for name in ('accuracy','acceptance','selective_risk'):
            values=summary[name]
            if values is None:
                row.update({f'{name}_mean':None,f'{name}_std':None,
                            f'{name}_ci_low':None,f'{name}_ci_high':None})
            else:
                for key,value in values.items():
                    row[f'{name}_{key}']=value
        for name in ('mean_total_macs','aurc'):
            values=summarize_values(np.asarray(group[name],dtype=np.float64))
            for key,value in values.items():
                row[f'{name}_{key}']=value
        rows.append(row)
    columns=['dataset','risk_level','condition','variant','seed_count',
             'null_count','null_rate','selective_risk_nonnull_count',
             'risk_violation_count','risk_violation_frequency',
             'accuracy_mean','accuracy_std','accuracy_ci_low','accuracy_ci_high',
             'acceptance_mean','acceptance_std','acceptance_ci_low','acceptance_ci_high',
             'selective_risk_mean','selective_risk_std','selective_risk_ci_low',
             'selective_risk_ci_high','mean_total_macs_mean','mean_total_macs_std',
             'mean_total_macs_ci_low','mean_total_macs_ci_high','aurc_mean',
             'aurc_std','aurc_ci_low','aurc_ci_high']
    return pd.DataFrame(rows,columns=columns)


def _paired_effects(seed_frame,risk_levels):
    rows=[]
    for dataset in sorted(seed_frame['dataset'].unique()):
        for risk_level in risk_levels:
            subset=seed_frame[(seed_frame['dataset']==dataset)&
                              (seed_frame['risk_level']==risk_level)]
            for left,right in (('B0','B1'),('B2','P')):
                a=subset[subset['variant']==left].sort_values('seed')
                b=subset[subset['variant']==right].sort_values('seed')
                if len(a)<2 or a['seed'].tolist()!=b['seed'].tolist():
                    continue
                for metric in ('accuracy','acceptance','selective_risk','aurc'):
                    aa=a[metric].to_numpy(dtype=float)
                    bb=b[metric].to_numpy(dtype=float)
                    if not np.isfinite(aa).all() or not np.isfinite(bb).all():
                        continue
                    effect=paired_effect(aa,bb)
                    rows.append(dict(dataset=dataset,risk_level=risk_level,
                        comparison=f'{right}-{left}',metric=metric,**effect))
    columns=['dataset','risk_level','comparison','metric','paired_n',
             'mean_difference','ci_low','ci_high','cohens_dz',
             'paired_t_p_value']
    return pd.DataFrame(rows,columns=columns)


def run_p6_study(config,datasets,seeds,output_id):
    if not datasets or not seeds or len(set(seeds))!=len(seeds):
        raise ValueError('datasets and unique seeds are required')
    if any(name not in config['datasets'] for name in datasets):
        raise ValueError('Unknown dataset')
    output=Path(config['output_root'])/output_id
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True,exist_ok=False)
    commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    dirty=bool(subprocess.check_output(['git','status','--porcelain'],text=True).strip())
    manifest=dict(status='RUNNING',stage='P6_STUDY',run_id=output_id,
        commit=commit,working_tree_dirty=dirty,datasets=list(datasets),
        seeds=list(seeds),config=config,artifacts={})
    path=output/'manifest.json'
    path.write_text(json.dumps(manifest,indent=2))
    try:
        all_reference,all_robustness=[],[]
        dataset_results={}
        for dataset in datasets:
            prepared=Path(config['datasets'][dataset])
            seed_items=[]
            for seed in seeds:
                seed_root=output/dataset/f'seed-{seed}'
                if seed_root.exists():
                    raise FileExistsError(seed_root)
                seed_root.mkdir(parents=True)
                training=dict(config['training'],prepared=str(prepared),
                    results=str(seed_root),threads=config['threads'])
                train_experiment(training,seed,'p2')
                router_config=dict(config['router'],results=str(seed_root),
                                   threads=config['threads'])
                fit_router_experiment(router_config,'p2',seed,'p3')
                evaluation=dict(config,results=str(seed_root),
                    risk=float(config['risk_levels'][0]),
                    thresholds=config['thresholds'],
                    robustness=config['robustness'])
                metrics=evaluate_frozen_seed(prepared,seed_root,seed,evaluation,
                    'p2','p3','evaluation')
                seed_items.append(dict(seed=seed,metrics=metrics,
                                       root=str(seed_root)))
            reference_rows,robustness_rows=[],[]
            for item in seed_items:
                a,b=_flatten_seed_metrics(dataset,item['seed'],item['metrics'])
                reference_rows.extend(a)
                robustness_rows.extend(b)
            all_reference.extend(reference_rows)
            all_robustness.extend(robustness_rows)
            dataset_results[dataset]=dict(
                seeds=seed_items,seed_metrics=reference_rows,
                robustness_metrics=robustness_rows)
        seed_frame=pd.DataFrame(all_reference)
        robustness_frame=pd.DataFrame(all_robustness)
        if seed_frame.empty:
            raise ValueError('No seed metrics')
        if robustness_frame.empty:
            robustness_frame=pd.DataFrame(columns=[
                'dataset','seed','risk_level','condition','variant','accuracy',
                'acceptance','selective_risk','null','mean_total_macs','aurc'])
        risk_levels=[float(value) for value in config['risk_levels']]
        summary=_summaries(seed_frame,risk_levels)
        robustness_summary=_robustness_summary(robustness_frame,risk_levels)
        effects=_paired_effects(seed_frame,risk_levels)
        seed_frame.to_csv(output/'seed_metrics.csv',index=False)
        summary.to_csv(output/'summary.csv',index=False)
        robustness_frame.to_csv(output/'robustness.csv',index=False)
        robustness_summary.to_csv(output/'robustness_summary.csv',index=False)
        effects.to_csv(output/'paired_effects.csv',index=False)
        manifest.update(status='COMPLETED',seed_summary_sha256=sha256(output/'summary.csv'),
            artifacts={str(p.relative_to(output)).replace('\\','/'):sha256(p)
                       for p in output.rglob('*') if p.is_file() and p!=path})
        path.write_text(json.dumps(manifest,indent=2))
        return dict(status='COMPLETED',run_id=output_id,root=str(output),
            datasets=dataset_results,summary=summary.to_dict('records'),
            robustness_summary=robustness_summary.to_dict('records'),
            paired_effects=effects.to_dict('records'),manifest=manifest)
    except Exception as error:
        manifest.update(status='FAILED',error=repr(error))
        path.write_text(json.dumps(manifest,indent=2))
        raise


def recover_p6_study(config,datasets,seeds,output_id):
    """Recompute P6 aggregates from completed evaluations without test inference."""
    output=Path(config['output_root'])/output_id
    path=output/'manifest.json'
    if not path.exists():
        raise FileNotFoundError(path)
    manifest=json.loads(path.read_text())
    all_reference,all_robustness=[],[]
    dataset_results={}
    for dataset in datasets:
        seed_items=[]
        for seed in seeds:
            root=output/dataset/f'seed-{seed}'
            _verify_run(root/'p2')
            _verify_run(root/'p3')
            evaluation=_verify_run(root/'evaluation')
            if evaluation['evaluated_split']!='test' or not evaluation['final_test_evaluated']:
                raise ValueError('Evaluation is not a completed final test')
            metrics=json.loads((root/'evaluation'/'metrics.json').read_text())
            if not metrics.get('test_read_after_frozen_calibration'):
                raise ValueError('Missing frozen-test read marker')
            reference,robustness=_flatten_seed_metrics(dataset,seed,metrics)
            all_reference.extend(reference)
            all_robustness.extend(robustness)
            seed_items.append(dict(seed=seed,metrics=metrics,root=str(root)))
        dataset_results[dataset]=dict(seeds=seed_items)
    seed_frame=pd.DataFrame(all_reference)
    robustness_frame=pd.DataFrame(all_robustness)
    if seed_frame.empty:
        raise ValueError('No completed evaluations')
    if robustness_frame.empty:
        robustness_frame=pd.DataFrame(columns=[
            'dataset','seed','risk_level','condition','variant','accuracy',
            'acceptance','selective_risk','null','mean_total_macs','aurc'])
    risk_levels=[float(value) for value in config['risk_levels']]
    summary=_summaries(seed_frame,risk_levels)
    robustness_summary=_robustness_summary(robustness_frame,risk_levels)
    effects=_paired_effects(seed_frame,risk_levels)
    seed_frame.to_csv(output/'seed_metrics.csv',index=False)
    summary.to_csv(output/'summary.csv',index=False)
    robustness_frame.to_csv(output/'robustness.csv',index=False)
    robustness_summary.to_csv(output/'robustness_summary.csv',index=False)
    effects.to_csv(output/'paired_effects.csv',index=False)
    manifest.update(status='COMPLETED',recovered_from_completed_evaluations=True,
        artifacts={str(p.relative_to(output)).replace('\\','/'):sha256(p)
                   for p in output.rglob('*') if p.is_file() and p!=path})
    path.write_text(json.dumps(manifest,indent=2))
    return dict(status='COMPLETED',run_id=output_id,root=str(output),
        datasets=dataset_results,summary=summary.to_dict('records'),
        robustness_summary=robustness_summary.to_dict('records'),
        paired_effects=effects.to_dict('records'),manifest=manifest)


def write_p6_reports(config,study_root):
    """Aggregate completed datasets and generate publication artifacts."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    study_root=Path(study_root)
    report_dir=Path(config.get('reports','reports'))
    figure_dir=Path(config.get('figures','figures'))
    report_dir.mkdir(parents=True,exist_ok=True)
    figure_dir.mkdir(parents=True,exist_ok=True)
    required=('summary.csv','robustness.csv','robustness_summary.csv',
              'paired_effects.csv','seed_metrics.csv')
    if not all((study_root/name).exists() for name in required):
        raise ValueError('No completed dataset summaries')
    summary=pd.read_csv(study_root/'summary.csv')
    robustness=pd.read_csv(study_root/'robustness.csv')
    robustness_summary=pd.read_csv(study_root/'robustness_summary.csv')
    effects=pd.read_csv(study_root/'paired_effects.csv')
    seed_metrics=pd.read_csv(study_root/'seed_metrics.csv')
    summary.to_csv(report_dir/'p6_summary.csv',index=False)
    robustness.to_csv(report_dir/'p6_robustness_raw.csv',index=False)
    robustness_summary.to_csv(report_dir/'p6_robustness.csv',index=False)
    effects.to_csv(report_dir/'p6_paired_effects.csv',index=False)
    seed_metrics.to_csv(report_dir/'p6_seed_metrics.csv',index=False)

    main=summary[np.isclose(summary['risk_level'],.10)]
    colors={'B0':'#767676','B1':'#0F4D92','B2':'#B64342','P':'#42949E'}
    plt.rcParams.update({
        'font.family':'sans-serif',
        'font.sans-serif':['Arial','DejaVu Sans','Liberation Sans'],
        'font.size':7.5,
        'svg.fonttype':'none',
        'pdf.fonttype':42,
        'axes.spines.right':False,
        'axes.spines.top':False,
        'axes.linewidth':.8,
        'legend.frameon':False,
    })

    def save_figure(fig,base):
        fig.tight_layout(pad=.8)
        saved=[]
        for suffix in ('svg','pdf','png'):
            path=base.with_suffix('.'+suffix)
            fig.savefig(path,dpi=300 if suffix=='png' else None)
            saved.append(path)
        plt.close(fig)
        return saved

    fig,ax=plt.subplots(figsize=(7.2,4.0))
    grid=np.linspace(0,1,101)
    datasets=sorted(seed_metrics['dataset'].unique())
    for dataset_index,dataset in enumerate(datasets):
        for variant in ('B0','B1'):
            curves=[]
            for path in sorted((study_root/dataset).glob('seed-*/evaluation/predictions.parquet')):
                frame=pd.read_parquet(path)
                frame=frame[(frame['condition']=='reference')&
                            np.isclose(frame['risk_level'],.10)&
                            (frame['variant']==variant)]
                coverage,risk=risk_coverage_curve(frame['uncertainty'],frame['error'])
                curves.append(np.interp(grid,coverage,risk))
            if curves:
                mean=np.mean(curves,axis=0)
                ax.plot(grid,mean,label=f'{dataset} {variant}',color=colors[variant],
                        linestyle='-' if dataset_index==0 else '--',linewidth=1.5)
    ax.set(xlabel='Acceptance coverage',ylabel='Empirical selective risk')
    ax.set_ylim(bottom=0)
    ax.grid(alpha=.22)
    ax.legend(fontsize=6.8,ncol=2,loc='upper left')
    risk_paths=save_figure(fig,figure_dir/'risk_coverage')

    fig,ax=plt.subplots(figsize=(7.2,4.0))
    for dataset in sorted(main['dataset'].unique()):
        subset=main[main['dataset']==dataset]
        for _,row in subset.iterrows():
            yerr=None
            if np.isfinite(row['accuracy_ci_low']) and np.isfinite(row['accuracy_ci_high']):
                yerr=[[row['accuracy_mean']-row['accuracy_ci_low']],
                      [row['accuracy_ci_high']-row['accuracy_mean']]]
            ax.errorbar(row['mean_total_macs_mean'],row['accuracy_mean'],yerr=yerr,
                        xerr=[[row['mean_total_macs_mean']-row['mean_total_macs_ci_low']],
                              [row['mean_total_macs_ci_high']-row['mean_total_macs_mean']]],
                        fmt='o',capsize=2.5,color=colors[row['variant']],markersize=4,
                        label=f'{dataset} {row["variant"]}')
    ax.set(xlabel='Mean analytic MACs per window',ylabel='Overall test accuracy')
    ax.grid(alpha=.22)
    ax.legend(fontsize=6.8,ncol=2)
    cost_paths=save_figure(fig,figure_dir/'accuracy_cost')

    fig,ax=plt.subplots(figsize=(7.2,4.4))
    labels=[f'{row.dataset}:{row.variant}' for row in main.itertuples()]
    positions=np.arange(len(main))[::-1]
    for position,(_,row) in zip(positions,main.iterrows()):
        ax.errorbar(row['acceptance_mean'],position,
            xerr=[[row['acceptance_mean']-row['acceptance_ci_low']],
                  [row['acceptance_ci_high']-row['acceptance_mean']]],
            fmt='o',color=colors[row['variant']],capsize=2.5,markersize=4)
    ax.set_yticks(positions)
    ax.set_yticklabels(labels)
    ax.set(xlabel='Acceptance rate (mean and 95% seed t interval)')
    ax.set_xlim(0,1.02)
    ax.grid(axis='x',alpha=.22)
    ablation_paths=save_figure(fig,figure_dir/'ablation')

    fig,ax=plt.subplots(figsize=(7.2,4.4))
    ax.barh(positions,main['host_p95_ms_mean'],
            color=[colors[v] for v in main['variant']])
    ax.set_yticks(positions)
    ax.set_yticklabels(labels)
    ax.set(xlabel='Host p95 route latency (ms)')
    ax.grid(axis='x',alpha=.22)
    ax.text(.99,.02,'Host Python/oneDNN timing\nMCU Flash, SRAM and energy: NOT_MEASURED',
            transform=ax.transAxes,ha='right',va='bottom',fontsize=6.5)
    latency_paths=save_figure(fig,figure_dir/'latency_memory')

    lines=['# P6 final-test results','',
        'Five training seeds per dataset. Test subjects are evaluated only after frozen route and CIC thresholds.','',
        '| Dataset | Variant | Accuracy | Acceptance | Emp. risk | Null rate | Mean MACs | Host p95 ms |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for row in main.itertuples():
        risk='NULL' if not np.isfinite(row.selective_risk_mean) else f'{row.selective_risk_mean:.4f}'
        lines.append(f'| {row.dataset} | {row.variant} | {row.accuracy_mean:.4f} | '
            f'{row.acceptance_mean:.4f} | {risk} | {row.null_rate:.2f} | '
            f'{row.mean_total_macs_mean:.1f} | {row.host_p95_ms_mean:.3f} |')
    lines += ['',
        'These are final-test empirical results with five seeds; they are not evidence of',
        'statistical superiority. B0 is an inspired evidence-mass proxy, not exact TinyHAR-UQ.',
        'NULL variants reject every row; selective risk is undefined and is not imputed.',
        'WISDM retains the recorded router-fit class-support limitation. UCI windows are',
        'dependent, so no HAR IID risk guarantee is claimed. All MCU metrics are NOT_MEASURED.',
        '', '## Paired seed effects', '',
        '| Dataset | epsilon | Comparison | Metric | Mean difference | 95% CI | p |',
        '|---|---:|---|---|---:|---|---:|']
    for row in effects.itertuples():
        lines.append(f'| {row.dataset} | {row.risk_level:.2f} | {row.comparison} | '
            f'{row.metric} | {row.mean_difference:.4f} | '
            f'[{row.ci_low:.4f}, {row.ci_high:.4f}] | {row.paired_t_p_value:.4f} |')
    lines += ['', '## Robustness', '',
        'Empirical means over five seeds; these transformations carry no CIC guarantee.', '',
        '| Dataset | Condition | Variant | Accuracy | Acceptance | Risk | Null rate |',
        '|---|---|---|---:|---:|---:|---:|']
    primary_robustness=robustness_summary[
        np.isclose(robustness_summary['risk_level'],.10)&
        (robustness_summary['condition']!='reference')]
    for row in primary_robustness.itertuples():
        risk='NULL' if not np.isfinite(row.selective_risk_mean) else f'{row.selective_risk_mean:.4f}'
        lines.append(f'| {row.dataset} | {row.condition} | {row.variant} | '
            f'{row.accuracy_mean:.4f} | {row.acceptance_mean:.4f} | {risk} | '
            f'{row.null_rate:.2f} |')
    lines += ['', 'Figures: `risk_coverage`, `accuracy_cost`, `latency_memory`, `ablation`;',
              'each is supplied as editable SVG, PDF and 300-dpi PNG.']
    (report_dir/'p6_results.md').write_text('\n'.join(lines)+'\n')
    generated=risk_paths+cost_paths+latency_paths+ablation_paths+[
        report_dir/'p6_summary.csv',report_dir/'p6_robustness.csv',
        report_dir/'p6_robustness_raw.csv',report_dir/'p6_paired_effects.csv',
        report_dir/'p6_seed_metrics.csv',report_dir/'p6_results.md']
    return {str(path):sha256(path) for path in generated if path.exists()}
