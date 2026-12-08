"""Prospectively sealed final finite P15 software experiment; no history writes."""
import argparse
import itertools
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import torch

import run_p10 as old
from run_p9_diagnosis import infer_role, csv_rows
from p15_hardware import OUT, ROOT, sha, write, verify_protocol
from ferc_tinyml.p15_routing import targets, route, candidate_specs, quantize_weights
from ferc_tinyml.p10_routing import fit_heads, match_gates, mixture_point
from ferc_tinyml.final_roles import validate_subject_roles, pilot_candidate_thresholds
from ferc_tinyml.cic import calibrate_cic
from ferc_tinyml.study_metrics import aurc
from ferc_tinyml.p15_deployment import (
    FAMILY_ORDER,
    decode_results,
    decision_parity,
    pack_parameters,
    selected_metrics,
)

CONFIG=ROOT/'configs/p15_final.json'
REFERENCE_METHODS=('B0','B1','B2','P-old','Full')
RESULT_OFFSET=11912
RESULT_BYTES=24


def require_new(path):
    if Path(path).exists(): raise FileExistsError('Refusing overwrite: '+str(path))


def context(seed,with_arrays=True):
    config=json.loads(CONFIG.read_text()); source=ROOT/f'results/m5-motionsense-five-seed-m2-s{seed}'
    if sha(source/'manifest.json')!=config['source_manifest_sha256'][str((source/'manifest.json').relative_to(ROOT)).replace('\\','/')]:
        raise ValueError('Registered parent changed')
    if with_arrays:
        ctx=old.source_context('motionsense',seed)
        observed=np.unique(ctx[2]['subject'])
    else:
        manifest=old.verify_manifest(source)
        old.verify_manifest(Path(manifest['parent_p2']))
        costs=np.array([23088,43664,74528],dtype=np.int64)
        frozen,thresholds,base_route,candidates,native,_=old.modern_context(source,manifest,costs)
        ctx=(source,manifest,None,None,costs,frozen,thresholds,base_route,candidates,native,None)
        observed={v for values in frozen['roles'].values() for v in values}
    validate_subject_roles(ctx[5]['roles'],observed)
    if ctx[6]['budget']['per_sample_macs']!=74528 or list(ctx[4])!=[23088,43664,74528]:
        raise ValueError('Registered backbone budget/cost invariant changed')
    return ctx


def components():
    p=json.loads((OUT/'component_profile.json').read_text())
    if p['status']!='PASS_MEASURED_COMPONENT_PROFILE' or sha(p['report'])!=p['report_sha256']:
        raise ValueError('Real component profile prerequisite failed')
    a=np.asarray(p['mean_by_exit'],float)
    if a.shape!=(3,9) or not np.isfinite(a).all() or np.any(a[:,:5]<=0):
        raise ValueError('Invalid component measurements')
    return a


def modeled_cycles(record, exits, a, spec=None, old_mode='B2', base_threshold=None):
    n=len(exits); result=np.zeros(n)
    b=a[:,:3].sum(axis=1); d=a[:,3]; f=a[:,4]; h=a[:,6]; r=a[:,7]+a[:,8]
    for k in range(3):
        visited=exits>=k; terminal=exits==k
        result[visited]+=b[k]
        if spec is not None:
            result[visited]+=f[k]
            if spec['conservative']:
                result[visited]+=d[k]
                if k<2: result[visited & (record['base_scores'][k]>base_threshold)]+=h[k]
            elif k<2: result[visited]+=h[k]
        elif old_mode in ('B0','B2'):
            result[visited]+=d[k]
            if old_mode=='B2': result[terminal]+=f[k]
        else:
            result[visited]+=f[k]+a[k,5]
        if spec is not None or old_mode in ('B2','P-old'): result[terminal]+=r[k]
    return result


def forecasts(destination, a, costs):
    b=a[:,:3].sum(axis=1); f=a[:,4]; h=a[:,6]; r=a[:,7]+a[:,8]
    reference=float((b+f).sum()+h[:2].sum()+r[-1])
    mac=[]; mcu=[]; conservative=[]
    for k in range(2):
        mac.append(float(np.mean((costs[destination[k]]-costs[k])/(costs[-1]-costs[0]))))
        per=[]
        for j in destination[k]:
            per.append(sum(b[l]+f[l]+(h[l] if l<2 else 0) for l in range(k+1,int(j)+1))+r[j])
        mcu.append(float(np.mean(per)/reference))
        conservative.append(float(np.mean([sum(b[l]+f[l]+a[l,3]+(h[l] if l<int(j) else 0) for l in range(k+1,int(j)+1))+r[j] for j in destination[k]])/reference))
    return {'MAC':mac,'MCU':mcu,'MCU_CONSERVATIVE':conservative}


def new_route(record,spec,base_threshold):
    exits,calls=route(record['features'],record['base_scores'],spec['weights'],spec['incremental_cost'],spec['lam'],base_threshold,
                      conservative=spec['conservative'],margin=spec['margin'])
    rows=np.arange(len(exits))
    return dict(exits=exits,predictions=record['predictions'][exits,rows],scores=record['all_risk'][exits,rows],head_calls=calls)


def metrics(record, routed, threshold):
    accepted=np.zeros(len(record['labels']),bool) if threshold is None else routed['scores']<=threshold
    error=routed['predictions']!=record['labels']; n=int(accepted.sum())
    return dict(n=len(error),accepted=n,accepted_errors=int((accepted & error).sum()),acceptance=float(accepted.mean()),
                risk=float(error[accepted].mean()) if n else None,correct_acceptance=float((accepted & ~error).mean()),
                wrong_acceptance=float((accepted & error).mean()),accuracy=float((~error).mean()),aurc=float(aurc(routed['scores'],error)),
                mean_exit_depth=float((routed['exits']+1).mean()))


def development():
    verify_protocol(); config=json.loads(CONFIG.read_text()); a=components()
    require_new(OUT/'development_freeze.json')
    summary=[]; selected={}; candidates=candidate_specs(config)
    if len(candidates)!=24: raise ValueError('Registered candidate count changed')
    for seed in config['seeds']:
        directory=OUT/f'seed-{seed}'; directory.mkdir(exist_ok=False)
        ctx=context(seed,with_arrays=False); source,_,arrays,model,costs,frozen,thresholds,base_route,_,native,risk_model=ctx
        old_directory=ROOT/f'results/p10-risk-cost-routing/motionsense-s{seed}'
        old_meta=json.loads((old_directory/'stage_a.json').read_text())
        records={}
        for role in ('router_fit','pilot','model_select'):
            path=old_directory/(role+'.npz')
            if sha(path)!=old_meta['provenance']['caches'][role]: raise ValueError('Development cache changed')
            records[role]=old.load_record(path)
            if set(records[role]['subject'])!=set(frozen['roles'][role]): raise ValueError('Cache role mismatch')
        pilot_base=base_route(records['pilot'])[0]['B2']
        reference=pilot_candidate_thresholds(pilot_base['risk_scores'],config['quantiles'])
        fit=records['router_fit']; dev=records['model_select']; pilot=records['pilot']; theta=frozen['base_route_threshold']
        acc,ca,destination=targets(fit['predictions'],fit['labels'],fit['all_risk'],reference,fit['base_scores'],theta)
        forecast=forecasts(destination,a,costs)
        weights={(kind,ridge):fit_heads(fit['features'],target,ridge,'router_fit') for kind,target in [('ACC',acc),('CA',ca)] for ridge in config['ridge']}
        searched=[]; specs=[]
        for candidate in candidates:
            spec=dict(candidate,weights=weights[(candidate['target'],candidate['ridge'])].tolist(),incremental_cost=forecast['MCU_CONSERVATIVE' if candidate['conservative'] else candidate['cost_kind']])
            routed=new_route(dev,spec,theta); pilot_r=new_route(pilot,spec,theta)
            gates=pilot_candidate_thresholds(pilot_r['scores'],config['quantiles']).tolist()
            cycles=float(modeled_cycles(dev,routed['exits'],a,spec,base_threshold=theta).mean())
            points=[dict(threshold=t,**metrics(dev,routed,t)) for t in [None]+gates]
            feasible=[p for p in points if p['risk'] is not None and p['risk']<=.1]
            best=min(feasible,key=lambda p:(-p['correct_acceptance'],cycles,p['risk'],p['threshold'])) if feasible else points[0]
            key=[-best['correct_acceptance'],cycles,best['risk'] if best['risk'] is not None else 1.,spec['id']]
            spec.update(gates=gates,development_points=points,selection_key=key,feasible=bool(feasible),modeled_mean_cycles=cycles)
            specs.append(spec)
            searched.append(dict(seed=seed,**candidate,feasible=bool(feasible),correct_acceptance=best['correct_acceptance'],risk=best['risk'],acceptance=best['acceptance'],modeled_mean_cycles=cycles))
        family_specs={}
        for family in config['families']:
            choices=[s for s in specs if s['family']==family]; feasible=[s for s in choices if s['feasible']]
            chosen=min(feasible,key=lambda s:s['selection_key']) if feasible else min(choices,key=lambda s:s['id'])
            chosen['development_status']='FEASIBLE_DEV_POINT' if feasible else 'NO_FEASIBLE_DEV_POINT'
            chosen['matching']=[dict(criterion=c,target=t,**match_gates(chosen['development_points'],c,t,'model_select')) for c,ts in [('acceptance',config['acceptance_targets']),('risk',config['risk_targets'])] for t in ts]
            family_specs[family]=chosen
        freeze=dict(seed=seed,source=str(source),roles=frozen['roles'],base_threshold=theta,reference_grid=reference.tolist(),forecast=forecast,families=family_specs,
                    config_sha256=sha(CONFIG),profile_sha256=sha(OUT/'component_profile.json'),source_manifest_sha256=sha(source/'manifest.json'),
                    status='SELECTED_BEFORE_CIC_AND_TEST',cost_scope='MEASURED_SEED42_COMPONENT_MODEL_ESTIMATE',candidates=searched)
        write(directory/'selection.json',freeze); selected[str(seed)]=sha(directory/'selection.json'); summary+=searched
        print(json.dumps(dict(seed=seed,candidates=len(searched),status=freeze['status'])),flush=True)
    csv_rows(ROOT/'reports/p15/development_candidates.csv',summary)
    write(OUT/'development_freeze.json',dict(status='FROZEN_BEFORE_CIC_AND_TEST',selected_sha256=selected,config_sha256=sha(CONFIG),source_commit=old.revision(),
        source_sha256={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),ROOT/'src/ferc_tinyml/p15_routing.py',CONFIG]},policy_candidates=120,fitted_weight_sets=20))


def evaluation():
    verify_protocol(); config=json.loads(CONFIG.read_text()); a=components(); df=json.loads((OUT/'development_freeze.json').read_text())
    require_new(OUT/'evaluation.json'); rows=[]; matches=[]
    for seed in config['seeds']:
        directory=OUT/f'seed-{seed}'; path=directory/'selection.json'
        if sha(path)!=df['selected_sha256'][str(seed)]: raise ValueError('Selected policy changed')
        selected=json.loads(path.read_text()); ctx=context(seed)
        source,_,arrays,model,costs,frozen,thresholds,base_route,_,native,risk_model=ctx
        cal=old.score_record(infer_role(model,arrays,frozen['roles']['cic_cal'],frozen['qhats'],costs,thresholds['budget']['per_sample_macs'],128),risk_model)
        certified={}
        for family,spec in selected['families'].items():
            r=new_route(cal,spec,selected['base_threshold'])
            certified[family]=calibrate_cic(r['scores'],r['predictions']!=cal['labels'],spec['gates'],.1,.05)
        require_new(directory/'cic_freeze.json'); write(directory/'cic_freeze.json',dict(selection_sha256=sha(path),policies=certified,status='CIC_FROZEN_BEFORE_EXPOSED_TEST'))
        test=old.score_record(infer_role(model,arrays,frozen['roles']['test'],frozen['qhats'],costs,thresholds['budget']['per_sample_macs'],128),risk_model)
        base_routes=base_route(test)[0]; outcomes={}
        for name in ['B0','B1','B2','P-old','Full',*config['families']]:
            if name in config['families']:
                spec=selected['families'][name]; r=new_route(test,spec,selected['base_threshold']); threshold=certified[name]['threshold']
                estimate=modeled_cycles(test,r['exits'],a,spec,base_threshold=selected['base_threshold'])
                null=threshold is None
                for match in spec['matching']:
                    matches.append(dict(seed=seed,method=name,criterion=match['criterion'],target=match['target'],development_matched=match['matched'],**mixture_point(r['scores'],r['predictions']!=test['labels'],match)))
            else:
                if name=='Full':
                    ex=np.full(len(test['labels']),2,dtype=int); r=dict(exits=ex,predictions=test['predictions'][2],scores=test['all_risk'][2]); estimate=np.full(len(ex),np.nan)
                else:
                    raw=base_routes['P' if name in ('B1','P-old') else 'B2']; r=dict(exits=raw['exits'],predictions=raw['route_predictions'],scores=raw['risk_scores'])
                    estimate=modeled_cycles(test,r['exits'],a,old_mode=name)
                threshold=float('inf') if name in ('B0','B1','Full') else native['P' if name=='P-old' else 'B2']; null=threshold is None
            m=metrics(test,r,threshold)
            row=dict(seed=seed,method=name,**m,cic_null=null,mean_cycles_estimated=float(np.mean(estimate)) if np.isfinite(estimate).all() else None,
                     p95_cycles_estimated=float(np.quantile(estimate,.95)) if np.isfinite(estimate).all() else None,measured_mean_cycles=None,measured_p95_cycles=None,
                     energy_proxy=None,flash_bytes=None,sram_bytes=None,stack_bytes=None,scope='EXPLORATORY_ALREADY_EXPOSED')
            rows.append(row); outcomes[name]=row
            np.savez_compressed(directory/(name+'-test.npz'),ids=test['ids'],subject=test['subject'],labels=test['labels'],exits=r['exits'],predictions=r['predictions'],scores=r['scores'],accepted=np.zeros(len(test['labels']),bool) if threshold is None else r['scores']<=threshold)
        write(directory/'evaluation.json',dict(seed=seed,selection_sha256=sha(path),cic_sha256=sha(directory/'cic_freeze.json'),methods=outcomes))
        print(json.dumps(dict(seed=seed,status='EVALUATED_EXPOSED_TEST')),flush=True)
    csv_rows(ROOT/'reports/p15/software_metrics.csv',rows); csv_rows(ROOT/'reports/p15/matching.csv',matches)
    write(OUT/'evaluation.json',dict(status='COMPLETED_EXPLORATORY_SOFTWARE',development_freeze_sha256=sha(OUT/'development_freeze.json'),rows=rows,matching=matches,
        independent_final='BLOCKED_NO_UNEXPOSED_COHORT',new_energy='NOT_MEASURED'))


def _host_replay(host, inputs, parameters, directory, label):
    input_path=directory/(label+'-inputs.u8')
    parameter_path=directory/(label+'-parameters.bin')
    output_path=directory/(label+'-results.bin')
    log_path=directory/(label+'.log')
    input_path.write_bytes(np.ascontiguousarray(inputs,dtype=np.uint8).tobytes())
    parameter_path.write_bytes(parameters)
    command=[str(host),'replay',str(input_path),str(output_path),str(len(inputs)),str(parameter_path)]
    completed=subprocess.run(command,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    log_path.write_bytes(completed.stdout)
    if completed.returncode:
        raise RuntimeError(f'{label} Host-C replay failed with {completed.returncode}')
    return decode_results(output_path.read_bytes(),len(inputs)),dict(
        command=command,
        exit_code=completed.returncode,
        log=str(log_path),
        log_sha256=sha(log_path),
        input_sha256=sha(input_path),
        output_sha256=sha(output_path),
    )


def _role_quantized_inputs(arrays, role, quantization):
    mask=np.isin(arrays['subject'],role)
    if not mask.any():
        raise ValueError('Registered deployment role is empty')
    values=((arrays['x'][mask]-arrays['mean'])/arrays['scale']).astype(np.float32)
    inputs=np.clip(
        np.rint(values/float(quantization['input_scale'])+int(quantization['input_zero_point'])),
        0,255,
    ).astype(np.uint8)
    return inputs.reshape(len(inputs),-1),dict(
        ids=arrays['ids'][mask].astype(str),
        labels=arrays['y'][mask].astype(np.int64),
        subject=arrays['subject'][mask].astype(np.int64),
    )


def deployment():
    verify_protocol(); config=json.loads(CONFIG.read_text())
    if config['hardware_seed']!=42 or list(config['families'])!=list(FAMILY_ORDER):
        raise ValueError('Registered deployment scope changed')
    if (OUT/'final_freeze.json').exists():
        raise ValueError('P15 is already closed')
    directory=OUT/'deployment'; directory.mkdir(parents=True,exist_ok=False)
    selected_path=OUT/'seed-42/selection.json'
    development=json.loads((OUT/'development_freeze.json').read_text())
    expected=development['selected_sha256']['42']
    if sha(selected_path)!=expected:
        raise ValueError('Selected seed-42 policies changed')
    selected=json.loads(selected_path.read_text())
    specs=selected['families']
    ctx=context(42)
    source,manifest,arrays,model,costs,frozen,thresholds,_,_,_,_=ctx
    if sha(source/'manifest.json')!=config['source_manifest_sha256'][
        str((source/'manifest.json').relative_to(ROOT)).replace('\\','/')]:
        raise ValueError('Deployment source manifest changed')
    p2=Path(manifest['parent_p2'])
    generated=json.loads((ROOT/'firmware/stm32f103/generated/manifest.json').read_text())
    expected_p2=(p2/'manifest.json').resolve()
    if Path(generated['source_run']).name not in str(expected_p2.parent):
        raise ValueError('Generated firmware is not the seed-42 parent')
    if generated['source_p2_manifest_sha256']!=sha(p2/'manifest.json'):
        raise ValueError('Generated firmware P2 manifest changed')
    if generated['source_m2_manifest_sha256']!=sha(source/'manifest.json'):
        raise ValueError('Generated firmware M2 manifest changed')
    build=json.loads((OUT/'build.json').read_text())
    if build['status']!='PASS_BUILD':
        raise ValueError('P15 host/device build has not passed')
    for path,digest in build['artifacts'].items():
        if sha(path)!=digest:
            raise ValueError('P15 build artifact changed: '+path)
    quantization=json.loads((p2/'export/quantization.json').read_text())
    roles={
        role:_role_quantized_inputs(arrays,frozen['roles'][role],quantization)
        for role in ('pilot','cic_cal','test')
    }
    initial=pack_parameters(specs)
    commands={}
    pilot_initial,pilot_command=_host_replay(build['host'],roles['pilot'][0],initial,directory,'pilot-initial')
    cal_initial,cal_command=_host_replay(build['host'],roles['cic_cal'][0],initial,directory,'cic-cal-initial')
    commands.update(pilot_initial=pilot_command,cic_cal_initial=cal_command)
    certificates={}
    threshold_map={}
    for offset,family in enumerate(FAMILY_ORDER,5):
        pilot_rows=pilot_initial[:,offset]
        cal_rows=cal_initial[:,offset]
        candidates=np.unique(np.rint(pilot_candidate_thresholds(
            np.asarray([row['terminal_score_q15'] for row in pilot_rows],dtype=np.int64),
            config['quantiles'],
        )).astype(np.int64))
        if not len(candidates) or np.any(np.diff(candidates)<=0):
            raise ValueError('Q15 pilot grid is empty or not strictly increasing')
        certificate=calibrate_cic(
            np.asarray([row['terminal_score_q15'] for row in cal_rows],dtype=np.int64),
            np.asarray([row['prediction'] for row in cal_rows],dtype=np.int64)!=roles['cic_cal'][1]['labels'],
            candidates,.10,.05,'cp',
        )
        certificates[family]=dict(certificate,candidates=candidates.tolist(),null=certificate['threshold'] is None)
        threshold_map[family]=certificate['threshold']
    write(directory/'q15-cic.json',dict(
        status='Q15_CIC_FROZEN_BEFORE_DEVICE',
        selection_sha256=sha(selected_path),
        source_manifest_sha256=sha(source/'manifest.json'),
        pilot_role='pilot',
        calibration_role='cic_cal',
        risk=.10,
        delta=.05,
        method='cp',
        families=certificates,
        threshold_rule='accept iff non-NULL and terminal_score_q15 <= threshold',
    ))
    final_parameters=pack_parameters(specs,threshold_map)
    (directory/'parameters.bin').write_bytes(final_parameters)
    test_inputs=roles['test'][0]
    (directory/'test-inputs.u8').write_bytes(test_inputs.tobytes())
    np.savez_compressed(
        directory/'test-meta.npz',
        ids=roles['test'][1]['ids'],
        labels=roles['test'][1]['labels'],
        subject=roles['test'][1]['subject'],
    )
    pilot_final,_=_host_replay(build['host'],roles['pilot'][0],final_parameters,directory,'pilot-final')
    cal_final,_=_host_replay(build['host'],roles['cic_cal'][0],final_parameters,directory,'cic-cal-final')
    test_final,test_command=_host_replay(build['host'],test_inputs,final_parameters,directory,'test-final')
    commands.update(test_final=test_command)
    for role,before,after in [('pilot',pilot_initial,pilot_final),('cic_cal',cal_initial,cal_final)]:
        for offset in range(10):
            for index in range(before.shape[0]):
                for field in ('exit_index','prediction','terminal_score_q15','backbone_macs'):
                    if before[index,offset][field]!=after[index,offset][field]:
                        raise ValueError(f'{role} decision changed while adding CIC: {field}')
    metrics={}
    labels=roles['test'][1]['labels']
    for slot,name in enumerate(REFERENCE_METHODS):
        metrics[name]=selected_metrics(test_final[:,slot],labels)
    for offset,family in enumerate(FAMILY_ORDER,5):
        metrics[family]=selected_metrics(test_final[:,offset],labels)
    float_comparison={}
    for family in FAMILY_ORDER:
        path=OUT/f'seed-42/{family}-test.npz'
        with np.load(path,allow_pickle=False) as reference:
            q15=np.asarray([row['exit_index'] for row in test_final[:,5+FAMILY_ORDER.index(family)]])
            p=np.asarray([row['prediction'] for row in test_final[:,5+FAMILY_ORDER.index(family)]])
            float_comparison[family]=dict(
                exit_agreement=float(np.mean(q15==reference['exits'])),
                prediction_agreement=float(np.mean(p==reference['predictions'])),
                q15_null=bool(certificates[family]['null']),
                test_used_for_selection=False,
            )
    write(directory/'q15-test-metrics.json',dict(
        status='EXPLORATORY_EXPOSED_TEST_Q15_HOST',
        test_count=len(labels),
        methods=metrics,
        float_q15_comparison=float_comparison,
        test_used_for_threshold_or_policy_selection=False,
    ))
    artifacts={
        name:sha(directory/name)
        for name in ('q15-cic.json','parameters.bin','test-inputs.u8','test-meta.npz','q15-test-metrics.json')
    }
    freeze=dict(
        status='FROZEN_BEFORE_DEVICE_REPLAY',
        source_commit=old.revision(),
        selection_sha256=sha(selected_path),
        development_freeze_sha256=sha(OUT/'development_freeze.json'),
        config_sha256=sha(CONFIG),
        profile_sha256=sha(OUT/'component_profile.json'),
        source_manifest_sha256=sha(source/'manifest.json'),
        build_report_sha256=sha(OUT/'build.json'),
        families=list(FAMILY_ORDER),
        test_count=int(len(labels)),
        threshold_rule='accept iff non-NULL and terminal_score_q15 <= threshold',
        artifacts=artifacts,
        commands=commands,
    )
    write(directory/'freeze.json',freeze)
    write(directory/'seal.json',dict(
        status='DEPLOYMENT_FROZEN',
        freeze_sha256=sha(directory/'freeze.json'),
        artifacts=artifacts,
        device_replay_allowed=True,
    ))
    print(json.dumps(dict(
        status='FROZEN_BEFORE_DEVICE_REPLAY',
        thresholds={family:value for family,value in threshold_map.items()},
        test_count=int(len(labels)),
    )))


def analyze_replay():
    deployment=json.loads((OUT/'deployment/freeze.json').read_text())
    if sha(OUT/'deployment/freeze.json')!=json.loads((OUT/'deployment/seal.json').read_text())['freeze_sha256']:
        raise ValueError('Deployment freeze changed')
    for name,digest in deployment['artifacts'].items():
        if sha(OUT/'deployment'/name)!=digest: raise ValueError('Deployment artifact changed: '+name)
    if sha(OUT/'deployment/test-final-results.bin')!=deployment['commands']['test_final']['output_sha256']:
        raise ValueError('Sealed Host-C results changed')
    report=json.loads((OUT/'replay/latest.json').read_text())
    if report['status']!='PASS_REAL_MCU_REPLAY' or not report.get('flash_restored_byte_exact'):
        raise ValueError('Device replay has not passed')
    if sha(OUT/'build.json')!=deployment['build_report_sha256'] or sha(OUT/'build.json')!=report['build_report_sha256']:
        raise ValueError('Measured image build changed')
    frozen_inputs=(OUT/'deployment/test-inputs.u8').read_bytes()
    frozen_parameters=(OUT/'deployment/parameters.bin').read_bytes()
    cursor=0
    instances=[]
    for index,capture in enumerate(report['captures']):
        if sha(capture['capture'])!=capture['capture_sha256']: raise ValueError('Device capture changed')
        data=Path(capture['capture']).read_bytes()
        count=int(capture['count'])
        from p15_hardware import decode_header,MAILBOX_BYTES,INPUT_OFFSET
        if len(data)!=MAILBOX_BYTES:
            raise ValueError('Device capture length/header/count changed')
        header=decode_header(data[:64])
        if header['count']!=count:
            raise ValueError('Device capture length/header/count changed')
        if header['stack']!=int(capture['stack']):
            raise ValueError('Device capture stack metadata changed')
        import hashlib
        expected=frozen_inputs[cursor:cursor+count*1152]
        if capture['index']!=index or len(expected)!=count*1152 or hashlib.sha256(expected).hexdigest()!=capture['input_sha256']:
            raise ValueError('Device replay input order/hash changed')
        if data[INPUT_OFFSET:INPUT_OFFSET+len(expected)]!=expected or data[64:584]!=frozen_parameters:
            raise ValueError('Device captured input/parameter bytes changed')
        cursor+=len(expected)
        raw=data[RESULT_OFFSET:RESULT_OFFSET+count*10*RESULT_BYTES]
        instances.append(decode_results(raw,count))
    device=np.concatenate(instances,axis=0)
    if cursor!=len(frozen_inputs): raise ValueError('Incomplete input queue')
    with np.load(OUT/'deployment/test-meta.npz',allow_pickle=False) as meta:
        labels=meta['labels'].astype(np.int64)
        ids=meta['ids']
        subjects=meta['subject']
    if len(device)!=deployment['test_count'] or len(labels)!=len(device):
        raise ValueError('Replay count changed')
    host=np.concatenate([
        decode_results(
            (OUT/'deployment/test-final-results.bin').read_bytes(),
            deployment['test_count'],
        )
    ],axis=0)
    parity=decision_parity(device,host)
    if parity['status']!='PASS':
        raise ValueError('Actual device/Host-C parity failed')
    rows=[]
    slots={name:index for index,name in enumerate((*REFERENCE_METHODS,*FAMILY_ORDER))}
    for method,slot in slots.items():
        row=selected_metrics(device[:,slot],labels)
        rows.append(dict(method=method,**row,stack_bytes=max(int(c['stack']) for c in report['captures']),
                         flash_bytes=int(json.loads((OUT/'build.json').read_text())['flash_bytes']),
                         static_sram_bytes=int(json.loads((OUT/'build.json').read_text())['static_sram_bytes']),
                         energy_proxy=None,energy_status='NOT_MEASURED'))
    csv_rows(ROOT/'reports/p15/device_metrics.csv',rows)
    write(OUT/'replay_metrics.json',dict(
        status='PASS_REAL_MCU_REPLAY_ANALYZED',
        device=report['hardware'],test_count=int(len(device)),parity=parity,methods=rows,
        cohort='same 4698-window exposed replay cohort',
        cycle_scope='actual DWT cycles of ten complete policy calls per input',
        energy_status='NOT_MEASURED_FOR_P15',
        capture_hashes=[row['capture_sha256'] for row in report['captures']],
    ))
    print(json.dumps(dict(status='PASS_REAL_MCU_REPLAY_ANALYZED',methods=len(rows),parity=parity['status'])))


if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('stage',choices=['develop','evaluate','deploy','analyze-replay']); args=parser.parse_args()
    torch.set_num_threads(2); torch.use_deterministic_algorithms(True)
    if args.stage=='develop': development()
    elif args.stage=='evaluate': evaluation()
    elif args.stage=='deploy': deployment()
    else: analyze_replay()
