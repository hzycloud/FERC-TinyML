"""Read-only verification of frozen P15 outputs; never fits or selects a model."""
import json
from pathlib import Path
import struct
import subprocess
import numpy as np
import run_p15 as experiment
from p15_hardware import ROOT,OUT,sha,write,logged
from ferc_tinyml.fixed_policy import build_online_features_q15,linear_q15,terminal_logits_q15
from ferc_tinyml.p15_deployment import FAMILY_ORDER,decode_results
from ferc_tinyml.final_roles import pilot_candidate_thresholds
from ferc_tinyml.p10_routing import match_gates,mixture_point
from ferc_tinyml.cic import calibrate_cic
from run_p9_diagnosis import csv_rows


def audit():
    directory=OUT/'audit-v2'; directory.mkdir(parents=True,exist_ok=False)
    deployment=json.loads((OUT/'deployment/freeze.json').read_text())
    seal=json.loads((OUT/'deployment/seal.json').read_text())
    assert sha(OUT/'deployment/freeze.json')==seal['freeze_sha256']
    for name,digest in deployment['artifacts'].items(): assert sha(OUT/'deployment'/name)==digest
    history=json.loads((OUT/'history_before.json').read_text())
    changed=[name for name,digest in history['sha256'].items() if sha(ROOT/name)!=digest]
    assert not changed,changed
    protocol=json.loads((ROOT/'reports/p15/protocol_seal.json').read_text())
    assert sha(ROOT/'docs/P15_PreRegistered_Protocol.md')==protocol['protocol_sha256']
    assert sha(ROOT/'configs/p15_final.json')==protocol['config_sha256']
    fixed=json.loads((ROOT/'firmware/stm32f103/generated/fixed_policy.json').read_text())
    build=json.loads((OUT/'build.json').read_text())
    report={'commands':[]}
    source=OUT/'deployment/test-inputs.u8'; trace=directory/'test-trace.bin'
    logged([build['host'],'trace',source,trace,deployment['test_count']],directory,'test-trace',report)
    raw=trace.read_bytes(); n=deployment['test_count']
    assert len(raw)==n*264
    evidence=np.stack([np.frombuffer(raw,dtype='u1',count=18,offset=i*264+108).reshape(3,6) for i in range(n)],axis=1)
    py=build_online_features_q15(evidence,fixed['qhats_q15'],fixed['costs_macs'],fixed['per_sample_budget_macs'],fixed['evidence_scales_q15'])
    features=np.stack([np.frombuffer(raw,dtype='<i4',count=27,offset=i*264+132).reshape(3,9) for i in range(n)],axis=1)
    assert np.array_equal(py['features'],features)
    host=decode_results((OUT/'deployment/test-final-results.bin').read_bytes(),n)
    params=(OUT/'deployment/parameters.bin').read_bytes(); comparisons={}
    for m,family in enumerate(FAMILY_ORDER):
        values=struct.unpack_from('<26i',params,m*104)
        weights=np.array(values[:20],dtype=np.int64).reshape(2,10)
        penalties=values[20:22]; margin,conservative,threshold,is_null=values[22:]
        exits=np.zeros(n,dtype=np.int64); calls=np.zeros(n,dtype=np.int64)
        for i in range(n):
            for k in range(3):
                continuing=False
                if k<2:
                    continuing=py['base_scores_q15'][k,i]>fixed['base_route_threshold_q15'] if conservative else True
                    if continuing:
                        gain=linear_q15(features[k,i],weights[k,:9],weights[k,9])-penalties[k]
                        calls[i]+=1
                        continuing=gain>=-margin if conservative else gain>0
                if not continuing:
                    exits[i]=k; break
        scores=terminal_logits_q15(features,exits,fixed['risk_weights_q15'],fixed['risk_bias_q15'])
        pred=py['predictions'][exits,np.arange(n)]
        expected=dict(exit_index=exits,prediction=pred,accepted=(~np.full(n,bool(is_null)))&(scores<=threshold),score_calls=calls,terminal_score_q15=scores,backbone_macs=np.asarray(fixed['costs_macs'])[exits])
        mismatch={key:int(sum(int(host[i,m+5][key])!=int(value[i]) for i in range(n))) for key,value in expected.items()}
        assert not any(mismatch.values()),(family,mismatch)
        assert all(np.array_equal(host[i,m+5]['evidence'],evidence[exits[i],i]) for i in range(n))
        comparisons[family]=mismatch
    candidates=json.loads((OUT/'deployment/q15-cic.json').read_text())
    pilot_input=OUT/'deployment/pilot-initial-inputs.u8'
    pilot_count=pilot_input.stat().st_size//1152
    pilot=decode_results((OUT/'deployment/pilot-initial-results.bin').read_bytes(),pilot_count)
    grids={}
    cal_count=(OUT/'deployment/cic-cal-initial-inputs.u8').stat().st_size//1152
    cal=decode_results((OUT/'deployment/cic-cal-initial-results.bin').read_bytes(),cal_count)
    ctx=experiment.context(42)
    cal_labels=ctx[2]['y'][np.isin(ctx[2]['subject'],ctx[5]['roles']['cic_cal'])]
    for m,family in enumerate(FAMILY_ORDER):
        q=np.unique(np.rint(pilot_candidate_thresholds(np.array([r['terminal_score_q15'] for r in pilot[:,m+5]]),np.arange(1,10)/10)).astype(np.int64)).tolist()
        assert q==candidates['families'][family]['candidates']
        grids[family]=q
        check=calibrate_cic(np.array([r['terminal_score_q15'] for r in cal[:,m+5]]),np.array([r['prediction'] for r in cal[:,m+5]])!=cal_labels,q,.1,.05)
        assert all(check[key]==candidates['families'][family][key] for key in check)
    for role,count,initial in [('pilot',pilot_count,pilot),('cic-cal',cal_count,cal)]:
        final=decode_results((OUT/f'deployment/{role}-final-results.bin').read_bytes(),count)
        for i in range(count):
            for m in range(10):
                for key in ['exit_index','prediction','score_calls','terminal_score_q15','backbone_macs']:
                    assert initial[i,m][key]==final[i,m][key]
                assert np.array_equal(initial[i,m]['evidence'],final[i,m]['evidence'])
    pin_names=['pilot-initial-results.bin','cic-cal-initial-results.bin','pilot-final-results.bin','cic-cal-final-results.bin','pilot-initial-parameters.bin','parameters.bin','q15-cic.json','freeze.json']
    report.update(status='PASS_INDEPENDENT_PYTHON_Q15_AND_HISTORY',history_files=len(history['sha256']),history_changed=changed,
                  feature_values=n*27,family_decisions=n*5,mismatches=comparisons,pilot_only_grids=grids,
                  deployment_freeze_sha256=sha(OUT/'deployment/freeze.json'),source_commit=experiment.old.revision(),source_sha256=sha(__file__),
                  access_order_deviation='Original exporter quantized test rows before calibration and generated pilot grids after reading cal outputs. No labels/scores from cal/test enter grid or policy selection. This audit establishes functional pilot-only grids, not retrospective access-order compliance.',
                  host_cycles='NOT_MEASURED; original frozen Host-C cycle fields are zero placeholders, never real timing')
    report['original_artifact_sha256']={name:sha(OUT/'deployment'/name) for name in pin_names}
    write(directory/'verification.json',report)
    # Complete the already declared matching targets for the two frozen references.
    rows=[]; config=json.loads(experiment.CONFIG.read_text())
    for seed in config['seeds']:
        selection=json.loads((OUT/f'seed-{seed}/selection.json').read_text())
        ctx=experiment.context(seed,with_arrays=False)
        source,_,_,_,costs,frozen,thresholds,base_route,_,native,_=ctx
        olddir=ROOT/f'results/p10-risk-cost-routing/motionsense-s{seed}'
        dev=experiment.old.load_record(olddir/'model_select.npz')
        routes=base_route(dev)[0]
        for name,key in [('B2','B2'),('P-old','P')]:
            raw_route=routes[key]
            routed=dict(exits=raw_route['exits'],predictions=raw_route['route_predictions'],scores=raw_route['risk_scores'])
            gates=thresholds['cic_candidate_thresholds_from_pilot']['base' if name=='B2' else 'corrected']
            points=[dict(threshold=t,**experiment.metrics(dev,routed,t)) for t in [None]+gates]
            historical_freeze=olddir/'routing_freeze.json'
            historical=json.loads(historical_freeze.read_text())['policies'][name]
            assert historical['old_key']==key and historical['gates']==gates
            with np.load(OUT/f'seed-{seed}/{name}-test.npz',allow_pickle=False) as test:
                for criterion,targets in [('acceptance',config['acceptance_targets']),('risk',config['risk_targets'])]:
                    for target in targets:
                        match=next(p for p in historical['matching'] if p['criterion']==criterion and p['target']==target)
                        rows.append(dict(seed=seed,method=name,criterion=criterion,target=target,development_matched=match['matched'],
                            **mixture_point(test['scores'],test['predictions']!=test['labels'],match),
                            scope='AUDIT_OF_HISTORICALLY_FROZEN_REFERENCE_MIXTURES',reference_freeze_sha256=sha(historical_freeze),frozen_mixture=json.dumps(match)))
    csv_rows(ROOT/'reports/p15/reference_matching_verified.csv',rows)
    # Inventory every formal stage report, preserving original snapshots.
    files=sorted(set((ROOT/'reports').glob('P[89]*.md')) | set((ROOT/'reports').glob('P1[0-5]*.md')) | {ROOT/'reports/p8_results.md'})
    inventory=[]
    for path in files:
        content=path.read_text(encoding='utf-8')
        inventory.append(dict(path=str(path.relative_to(ROOT)).replace('\\','/'),sha256=sha(path),bytes=path.stat().st_size,
            headings=[line for line in content.splitlines() if line.startswith('#')],numeric_lines=[line for line in content.splitlines() if line.startswith('|')]))
    write(ROOT/'reports/p15/formal_report_inventory.json',dict(status='READ_ALL_CURRENT_FORMAL_REPORT_TEXTS',reports=inventory))
    print(json.dumps(dict(status=report['status'],history_files=report['history_files'],decisions=n*5,formal_reports=len(inventory))))


if __name__=='__main__': audit()
