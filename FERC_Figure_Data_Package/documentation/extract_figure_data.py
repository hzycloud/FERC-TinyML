"""Read-only extraction of already frozen FERC figure evidence. Never run models/devices."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import platform
import re
import shutil
import struct
import sys
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET
import numpy as np

METHODS = ['B0','B1','B2','P-old','Full','P15-Control','P15-A','P15-B','P15-C','P15-Final']
ROLES = ['train','router_fit','pilot','model_select','cp_cal','cic_cal','test']
COMPONENTS = ['convolution','pool','head','base_decision','features','old_correction','new_linear','terminal_risk','accept_gate']
RESULT = np.dtype([('exit','u1'),('prediction','u1'),('accepted','u1'),('calls','u1'),('score','<i4'),('macs','<u4'),('cycles','<u4'),('evidence','u1',(6,)),('padding','u1',(2,))])
assert RESULT.itemsize == 24
MISSING = 'missing'
NA = 'not_applicable'
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--project-root',type=Path,default=Path(__file__).resolve().parents[2])
parser.add_argument('--output',type=Path)
args = parser.parse_args()
ROOT = args.project_root.resolve()
OUT = (args.output or ROOT/'FERC_Figure_Data_Package').resolve()
OUT.mkdir(parents=True,exist_ok=True)
sources, exports, checks, conflicts, gaps = {}, {}, [], [], []

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()

def path_of(path):
    p=Path(path)
    return p if p.is_absolute() else ROOT/p

def source(path,stage='P15',revision=MISSING):
    p=path_of(path).resolve(); key=str(p)
    if key not in sources:
        if not p.is_file(): raise FileNotFoundError(p)
        sources[key]={'source_id':f'S{len(sources)+1:04d}','source_file_path':key,'sha256':digest(p),
                      'bytes':p.stat().st_size,'original_experiment_stage':stage,'source_code_revision':revision}
    return sources[key]['source_id']

def read_json(path,stage='P15',revision=MISSING):
    source(path,stage,revision)
    return json.loads(path_of(path).read_text(encoding='utf-8'))

def normalized(v):
    if isinstance(v,np.ndarray): return v.tolist()
    if isinstance(v,np.generic): return v.item()
    if isinstance(v,Path): return str(v)
    raise TypeError(type(v).__name__)

def register(name,src,stage,kind,formula='',limitations='',revision=MISSING,seed='42'):
    ids=[]
    for p in src:
        ids.append(source(p,stage,revision))
    exports[name]={'source_ids':list(dict.fromkeys(ids)),'original_experiment_stage':stage,
                  'source_code_revision':revision,'random_seed':seed,'dataset':'MotionSense',
                  'source_code_revision_scope':'original own revision not independently recorded; see Archive_Readme and missing report' if revision==MISSING else 'revision declared by the original execution report, not the introduction commit of every input file',
                  'hardware_target':'STM32F103C8T6' if 'MCU' in kind or 'COMPONENT' in kind else 'host / code specification',
                  'measurement_type':kind,'raw_or_derived':'raw' if kind.endswith('_RAW') else 'derived_or_specification',
                  'calculation_formula':formula or 'not_applicable: code specification, copied record or count; see per-file fields',
                  'data_freeze_status':'READ_ONLY_FROZEN_INPUTS',
                  'known_limitations':limitations or 'See figure-specific JSON and validation/missing_data_report.md; no independent-data, energy or original-runner guarantee is inferred.'}

def write_json(name,obj,src=(),stage='P15',kind='SPECIFICATION',**kw):
    p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=normalized,allow_nan=False)+'\n',encoding='utf-8')
    register(name,src,stage,kind,**kw)

def write_csv(name,rows,src=(),stage='P15',kind='DERIVED',fields=None,**kw):
    rows=list(rows);p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True)
    if fields is None: fields=list(dict.fromkeys(k for r in rows for k in r))
    with p.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for r in rows:
            w.writerow({k:(('NULL' if ('risk' in k or 'threshold' in k) else MISSING) if v is None else json.dumps(v,ensure_ascii=False,default=normalized) if isinstance(v,(list,dict)) else normalized(v) if isinstance(v,np.generic) else v) for k,v in r.items()})
    register(name,src,stage,kind,**kw)

def write_md(name,text,src=(),stage='P15',**kw):
    p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(text.rstrip()+'\n',encoding='utf-8')
    register(name,src,stage,'DOCUMENTATION',**kw)

def check(name,passed,detail=''):
    checks.append({'check':name,'passed':bool(passed),'detail':str(detail)})
    if not passed: conflicts.append({'type':'VALIDATION_FAILURE','location':name,'observed':str(detail)})

def c_value(name):
    text=path_of('firmware/stm32f103/generated/policy_data.c').read_text()
    m=re.search(r'\b'+re.escape(name)+r'(?:\[[^;=]*\])*\s*=\s*(\{[^}]*\}|[-\d]+)\s*;',text,re.S)
    if not m: raise ValueError(name)
    values=[int(x) for x in re.findall(r'-?\d+',m.group(1))]
    return values if m.group(1).startswith('{') else values[0]

def counts(labels,predictions,accepted):
    accepted=np.asarray(accepted,bool);err=np.asarray(predictions)!=labels
    n=len(labels);ac=int(accepted.sum());wa=int((accepted & err).sum());ca=ac-wa
    return dict(total_samples=n,accepted=ac,correct_accepted=ca,wrong_accepted=wa,rejected=n-ac,
                coverage_pct=100*ac/n,correct_acceptance_pct=100*ca/n,selective_risk_pct=100*wa/ac if ac else None)

def close(actual,expected,tol=1e-8):
    return actual is None and expected is None or actual is not None and expected is not None and abs(float(actual)-float(expected))<=tol

def main():
    import subprocess
    revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    archive=read_json('reports/p15/delivery_manifest.json','P15_ARCHIVE')
    before={name:digest(ROOT/name) for name in archive['files'] if (ROOT/name).is_file()}
    archive_mismatches=[name for name,item in archive['files'].items() if name not in before or before[name]!=item['sha256']]
    history=read_json('results/p15/history_before.json','P8_P14_PROTECTION')
    check('archived_input_bindings',not archive_mismatches,archive_mismatches)
    check('P8_P14_history_bindings',all(digest(ROOT/p)==h for p,h in history['sha256'].items()),len(history['sha256']))
    final=read_json('reports/p15/final_freeze.json','P15_FINAL_FREEZE')
    check('P15_is_frozen',final['status']=='P15_FROZEN_OPTIMIZATION_CLOSED')
    for name,h in final['core_sha256'].items(): check('final_binding:'+name,digest(ROOT/'results/p15'/name)==h)
    dm=read_json('data/prepared/motionsense/manifest.json','PREPARED_DATA')
    source('data/prepared/motionsense/windows.npz','PREPARED_DATA')
    with np.load(ROOT/'data/prepared/motionsense/windows.npz',allow_pickle=False) as a:
        data={k:a[k] for k in ['y','subject','ids','role','mean','scale','starts']}
        input_shape=list(a['x'].shape)
    check('prepared_data_hash',digest(ROOT/'data/prepared/motionsense/windows.npz')==dm['artifact_sha256'])
    qpath='results/m5-motionsense-five-seed-p2-s42/export/quantization.json'
    wpath='results/m5-motionsense-five-seed-p2-s42/export/weights.npz'
    q=read_json(qpath,'PARENT_BACKBONE_EXPORT');source(wpath,'PARENT_BACKBONE_EXPORT')
    spec=q['spec']; layer_rows=[]
    with np.load(ROOT/wpath,allow_pickle=False) as weights:
        width=128;cin=9
        for k,cout in enumerate(spec['channels']):
            ow=(width+1)//2
            for typ in ['stage','head']:
                wn=typ+f'_{k}_int8';bn=typ+f'_{k}_bias_fp32'
                nw=int(weights[wn].size);nb=int(weights[bn].size)
                layer_rows.append(dict(module=f'{typ}_{k}',exit=k+1,input_shape=[cin,1,width] if typ=='stage' else [cout,1,ow],
                    output_shape=[cout,1,ow] if typ=='stage' else [6],kernel=[1,5] if typ=='stage' else 'GAP then linear',
                    stride=[1,2] if typ=='stage' else NA,padding=[0,2] if typ=='stage' else NA,activation='ReLU',
                    weights=nw,biases=nb,parameters=nw+nb,weight_dtype='int8',activation_dtype='uint8',
                    adaptation='TinyHAR-UQ-inspired reconstruction',runs_on_mcu=True))
            cin,width=cout,ow
    features=[
      ('base','1-max_c p_c','current exit evidence'),
      ('normalized_entropy','-sum p_c log(p_c)/log(6); MCU Q8 largest-remainder probabilities + entropy LUT','current exit evidence'),
      ('ignorance','min(1,6/sum_c(e_c+1))','current exit evidence'),
      ('set_size_fraction','count(1-p_c <= frozen qhat_k)/6','current evidence + frozen CP-cal qhat'),
      ('singleton','1 if prediction-set size == 1 else 0','current prediction set'),
      ('probability_margin','max(p)-second_max(p)','current exit evidence'),
      ('previous_base','previous visited exit base; zero at first exit','already computed previous exit'),
      ('next_incremental_mac','(MAC[k+1]-MAC[k])/(MAC[2]-MAC[0]); zero at final exit','static known cost table'),
      ('remaining_budget','clip((budget-MAC[k])/(MAC[2]-MAC[0]),0,1)','static known budget and cost table')]
    feature_spec=[dict(index=i,name=n,definition=f,available_from=a,uses_future_exit_data=False) for i,(n,f,a) in enumerate(features)]
    selection=read_json('results/p15/seed-42/selection.json','P15_SOFTWARE_SELECTION')
    param_path='results/p15/deployment/parameters.bin';source(param_path,'P15_Q15_DEPLOYMENT')
    params=np.fromfile(ROOT/param_path,dtype='<i4').reshape(5,26)
    policy_params={name:dict(weights_q15=params[i,:20].reshape(2,10),penalty_q15=params[i,20:22],margin_q15=int(params[i,22]),
                           conservative=bool(params[i,23]),threshold_q15=int(params[i,24]),null_threshold=bool(params[i,25]),
                           selected_candidate_id=selection['families'][name]['id'],lambda_value=selection['families'][name]['lam'])
                   for i,name in enumerate(METHODS[5:])}
    code_sources=['src/ferc_tinyml/models.py','src/ferc_tinyml/p15_routing.py','src/ferc_tinyml/p15_deployment.py',
        'firmware/stm32f103/p15/p15_policy.c','firmware/stm32f103/p15/p15_main.c','firmware/stm32f103/src/ferc_policy.c',
        'firmware/stm32f103/generated/policy_data.c','firmware/stm32f103/generated/model_data.h',qpath,wpath,param_path,
        'results/p15/seed-42/selection.json','results/p15/component_profile.json','results/p15/deployment/q15-cic.json',
        'data/prepared/motionsense/manifest.json']
    architecture=dict(name='Overall Architecture of FERC-TinyML',scope='frozen seed42 Q15 deployment; software backbone family shared across five seeds',
      input=dict(host_shape=[1,9,128],internal_shape=[1,9,1,128],mcu_input_shape=[9,128],mcu_bytes=1152,
                 sensor_channels=dm['parse_report']['channels'],normalization='HOST: train-only (x-mean)/scale, then uint8 quantization; NOT MCU sensor preprocessing',
                 quantization_formula='clip(rint(normalized/input_scale + input_zero_point),0,255)',
                 scale=q['input_scale'],zero_point=q['input_zero_point']),
      backbone=dict(stages=3,layers=layer_rows,parameters=sum(r['parameters'] for r in layer_rows),
                    evidence='nonnegative quantized ReLU linear outputs; alpha=evidence+1 after scale conversion',
                    weights='int8',activations='uint8',integer_bias_accumulation='int32'),
      routing=dict(feature_count=9,features=feature_spec,continue_heads=2,coefficients_per_head=10,
                   target='offline terminal correct-acceptance utility adaptation; not a new EEFP theorem',
                   conservative_rule='B2 base stop/budget has priority; otherwise continue iff gain_q15-penalty_q15 >= -margin_q15',
                   unrestricted_rule='continue iff gain_q15-penalty_q15 > 0 and budget permits',
                   no_future_information=True,params_by_family=policy_params),
      terminal=dict(structure='12 input linear logit: nine features + exit one-hot(3), with one bias = 13 parameters',
                    weights_q15=c_value('ferc_policy_risk_weights_q15'),bias_q15=c_value('ferc_policy_risk_bias_q15'),
                    acceptance='non-NULL certificate AND terminal_logit_q15 <= frozen threshold_q15; otherwise REJECT',
                    online_sigmoid=False,online_cic_fitting=False,cic=dict(epsilon=.10,delta=.05,candidate_order='strictly increasing',
                    rule='stop at first uncertified candidate; return last passed threshold; NULL if none',
                    unit='complete frozen policy final single-label decision',har_scope='empirical diagnostics; window IID not established')),
      historical_reference_gates=dict(base_route_threshold_q15=c_value('ferc_policy_base_route_threshold_q15'),
                    corrected_route_threshold_q15=c_value('ferc_policy_corrected_route_threshold_q15'),
                    B2_and_Pold_terminal_thresholds_q15=c_value('ferc_policy_cic_thresholds_logit_q15'),
                    B2_and_Pold_null=c_value('ferc_policy_cic_null'),
                    B0_B1_Full='no selective terminal gate; threshold not_applicable'),
      added_runtime_cost=dict(feature_construction='measured per-visited-exit feature spans: see profiling/fig08_component_costs.csv',
                    new_linear_heads='2428 cycles only for measured zero-runtime-coefficient configuration at exits 1/2; exit3 NOT_CALLED',
                    complete_policy='use actual matched policy totals in mcu_results/fig07_mcu_cycles_summary.csv; components are not additive policy totals'),
      deployment=dict(target='STM32F103C8T6',reported_clock_hz=72000000,fpu=False,flash_budget_bytes=65536,sram_budget_bytes=20480,
                      q15_storage='signed int32 coefficients, scale 32768; int64 dot accumulation',
                      host_coefficient_rounding='numpy rint, ties-to-even',mcu_signed_division='nearest, half-away-from-zero',
                      bytes_per_new_policy=104,route_weights_bytes=80,normalization_on_mcu=False,sensor_acquisition_on_mcu=False),
      implemented_and_excluded=dict(adapted=['INT8 temporal multi-exit backbone','EEFP-related causal routing motivation','CIC fixed sequence'],
          integrated=['terminal utility targets','causal continuation versus terminal acceptance','fixed Q15 complete-policy export and measured cost audit'],
          actual_mcu=['integer backbone','frozen evidence/qhat features','Q15 route heads','Q15 terminal linear score','frozen acceptance comparison'],
          not_implemented_in_this_deployment=['live IMU sampling/preprocessing','online training','online streaming recalibration','cloud offloading','energy-based online control']),
      sources=code_sources)
    write_json('architecture/fig01_architecture.json',architecture,code_sources)
    module_rows=layer_rows+[dict(module='feature_'+str(f['index']),definition=f['definition'],available_from=f['available_from'],runs_on_mcu=True) for f in feature_spec]
    module_rows += [dict(module='continue_heads',parameters=20,runs_on_mcu=True),dict(module='terminal_score',parameters=13,runs_on_mcu=True),
                    dict(module='normalization',runs_on_mcu=False,definition='host only; frozen training statistics'),dict(module='CIC calibration',runs_on_mcu=False,definition='offline only')]
    write_csv('architecture/fig01_module_spec.csv',module_rows,code_sources)
    pipe_sources=['scripts/run_p15.py','scripts/p15_hardware.py','src/ferc_tinyml/p15_routing.py','src/ferc_tinyml/cic.py',
                  'firmware/stm32f103/p15/p15_policy.c','reports/P15_Protocol_Audit_Addendum.md','docs/P15_PreRegistered_Protocol.md']
    offline_data=[
      ('load_frozen_model','parent INT8 backbone, historical risk scorer, CP qhats','immutable model and policy context',False,False,'prior fitting only; no P15 backbone/risk refit'),
      ('load_subject_roles','prepared windows and seven subject lists','role-isolated records',False,False,'normalizer fitted on train only'),
      ('offline_all_exit_traces','router_fit / pilot / model_select historical inputs','all-exit evidence/features/scores/predictions',False,True,'offline only; no inference is rerun in this extraction'),
      ('measure_components','first32 router_fit inputs, four warmup, three repeats','measured frozen component cost table',False,False,'actual historical MCU profiling; zero runtime coefficients for new linear kernel'),
      ('routing_supervision','router_fit labels, offline future trajectories; pilot unlabeled B2 risk quantiles','ACC or correct-acceptance utility difference to forced-continue B2 destination',True,True,'labels router_fit only; baseline destination is not a label-selected oracle'),
      ('fit_two_linear_heads','router_fit features and targets','two ridge linear continuation heads',True,False,'two registered ridge values; already executed, not rerun'),
      ('pilot_candidate_grid','pilot complete-policy terminal scores','strictly increasing candidate threshold grid',False,False,'per pre-existing finite candidate; no calibration/test terms'),
      ('model_select','finite candidate grid and model_select labels','one preselected candidate per family',True,False,'120 total candidates / five seeds, no test reselection'),
      ('software_CIC','frozen software route and cic_cal labels','software certificate or NULL',True,False,'complete policy, epsilon .10 delta .05'),
      ('Q15_parameter_quantization','frozen seed42 selected weights, penalties and margins','five 104-byte Q15 parameter slots before Q15 terminal recalibration',False,False,'host converts coefficients using scale 32768 and numpy rint; no refit or new selection'),
      ('Q15_materialize_roles','pilot + cic_cal + test arrays and frozen selected parameters','all three quantized input arrays plus initial Q15 parameters',False,False,'actual chronology: test array materialized early'),
      ('Q15_initial_traces','pilot and cic_cal quantized arrays','pilot_initial and cal_initial Host-C complete-policy traces',False,False,'actual chronology: calibration inference precedes grid file seal'),
      ('Q15_grid_then_CIC','pilot-only score quantiles, then cic_cal labels','Q15 grid and certificate',True,False,'grid function does not use cal/test; chronological pre-cal file seal was missed'),
      ('freeze_and_replay','Q15 parameters + thresholds and frozen exposed test queue','frozen deployment and actual-device decision/cycle captures',True,False,'test labels for metrics only, not model/threshold selection')]
    offline=[dict(order=i+1,step=s,inputs=inp,outputs=out,uses_labels=lab,uses_future_exit_information=fut,
                  runs_on_mcu=s=='measure_components',additional_online_cost=False,notes=note)
             for i,(s,inp,out,lab,fut,note) in enumerate(offline_data)]
    offline[-1]['runs_on_mcu']=True;offline[-1]['label_use_scope']='metric computation on host only; device does not read test labels'
    online_data=[
      ('receive_quantized_window','host-normalized uint8[9,128]','1152-byte input','outside timed policy call'),
      ('stage_1_and_exit_head','current stage input','current evidence and class','convolution + pooling + evidence head'),
      ('B2_priority_if_conservative','current evidence, frozen budget/threshold','base stop permission','base decision'),
      ('causal_features','current evidence, previous base, known cost/budget and qhat','nine Q15 features','full feature construction at every visited P15 exit'),
      ('continue_or_stop','features, selected frozen head/penalty/margin','next-exit or terminal decision','head only if nonterminal, budget allows and B2 permits when conservative'),
      ('next_stage_if_needed','already computed stage output','next visited exit evidence','only visited stages/heads execute'),
      ('terminal_linear_score','terminal nine features + exit one-hot','Q15 signed terminal logit','12 multiply inputs + bias; no sigmoid'),
      ('frozen_acceptance','terminal logit, frozen threshold, NULL flag','ACCEPT / REJECT','comparison and null check'),
      ('return','class, exit, acceptance and diagnostic fields','class if accepted, otherwise REJECT','result construction included in complete-call timer')]
    online=[dict(order=i+1,step=s,inputs=inp,outputs=out,uses_labels=False,uses_future_exit_information=False,
                 runs_on_mcu=i!=0,additional_runtime_cost=cost,notes='stage repeats only when continuation is authorized')
            for i,(s,inp,out,cost) in enumerate(online_data)]
    write_json('pipeline/fig02_offline_pipeline.json',dict(steps=offline,chronology_deviation=True,
        exact_original_development_runner_snapshot='missing',no_new_execution=True),pipe_sources)
    write_json('pipeline/fig02_online_pipeline.json',dict(steps=online,final_is_conservative=True,final_selected_lambda=selection['families']['P15-Final']['lam'],
        original_code_priority='base stop has priority, then gain test, then terminal gate'),pipe_sources)
    write_md('pipeline/fig02_decision_rules.md',
      '# 决策规则与实际先后顺序\n\n'
      '在线：预算不允许或到最后出口时停止；Final 首先服从冻结 B2 停止条件。否则新头净收益 >= -margin 才继续；非保守族为 >0。'
      '只读取当前和已访问出口，未来成本是静态已知表，不是未来出口特征。终端将九维特征与三维出口 one-hot 输入线性 logit，'
      '仅在非 NULL 且 score<=threshold 时接受；不在 MCU 上拟合或运行 CIC。\n\n'
      '离线可使用 router-fit 标签与全出口轨迹形成监督。pilot 不用标签构造分位数；model-select 独立选型；cic-cal 仅认证冻结完整策略。'
      '本次只解析已有文件，不重新执行上述步骤。\n\n'
      '实际 Q15 顺序偏差：先同时物化 pilot/cal/test 数组，运行 pilot 与 cal Host-C 推理，再写 pilot-only 网格并计算 CIC；'
      'test Host-C 推理在证书写出之后。独立审计证实网格计算只依赖 pilot，但不能追溯补造缺失的事前文件封存。'
      '原开发 runner 的精确完整快照缺失，当前代码不被冒充为原执行时字节。\n',pipe_sources)
    role_names=['Backbone-train','Router-fit','Pilot','Model-select','CP-cal','CIC-cal','Exposed test']
    uses=['frozen backbone and train normalization','continuation/risk targets and new heads; component profile','unlabeled candidate quantiles',
          'candidate selection','prediction-set qhats','complete-policy terminal acceptance','development-exposed fixed final evaluation']
    role_rows=[];subject_rows=[]
    for role,label,use in zip(ROLES,role_names,uses):
        mask=data['role']==role;subs=sorted(int(x) for x in np.unique(data['subject'][mask]));n=int(mask.sum())
        check('role_count:'+role,n==dm['counts'][role],n)
        check('role_subjects:'+role,subs==sorted(dm['subject_split'][role]),subs)
        role_rows.append(dict(role=role,label=label,subject_ids=subs,subject_count=len(subs),window_count=n,purpose=use,
             uses_labels=role!='pilot',model_selection_allowed=role=='model_select',calibration_allowed=role in ('cp_cal','cic_cal'),
             final_evaluation=role=='test',development_exposed=role=='test',normalizer_fit_allowed=role=='train'))
        for sub in subs:subject_rows.append(dict(subject_id=sub,role=role,window_count=int((data['subject']==sub).sum())))
    dataset_sources=['data/prepared/motionsense/windows.npz','data/prepared/motionsense/manifest.json','configs/motionsense.yaml','src/ferc_tinyml/data/__init__.py',qpath]
    check('total_windows_and_subjects',sum(r['window_count'] for r in role_rows)==21539 and len(subject_rows)==24 and len(set(r['subject_id'] for r in subject_rows))==24)
    write_csv('dataset/fig03_data_roles.csv',role_rows,dataset_sources,stage='PREPARED_DATA')
    write_csv('dataset/fig03_subject_partition.csv',subject_rows,dataset_sources,stage='PREPARED_DATA')
    write_json('dataset/fig03_preprocessing.json',dict(total_windows=21539,input_shape=input_shape,sampling_rate_hz=50,window=128,stride=64,
      class_order=['downstairs','upstairs','walking','jogging','sitting','standing'],class_codes=['dws','ups','wlk','jog','sit','std'],
      channels=dm['parse_report']['channels'],normalization=dict(mean=data['mean'].reshape(-1),scale=data['scale'].reshape(-1),fit_role='train',
      formula='(x-mean)/max(population_std,1e-6)',host_only_in_device_replay=True),quantization=dict(input_scale=q['input_scale'],zero_point=q['input_zero_point']),
      raw_source=dm['config']['source'],window_dependence='128 window / 64 stride; subject-disjoint does not establish IID',
      exact_block_audit=dm['audit'],test_scope='P9-P15 development-exposed test; not a new independent cohort'),dataset_sources,stage='PREPARED_DATA')
    check('normalizer_agrees_with_export',np.array_equal(data['mean'].reshape(-1),np.array(q['normalization']['mean'],np.float32)) and np.array_equal(data['scale'].reshape(-1),np.array(q['normalization']['scale'],np.float32)))
    extract_results(data,layer_rows,before,archive_mismatches,revision)

def extract_results(data,layer_rows,before,archive_mismatches,revision):
    profile=read_json('results/p15/component_profile.json','P15_COMPONENT_PROFILE')
    sw_rows=[];selected_rows=[];all_candidates=[];sw_sources=['reports/p15/software_metrics.csv','reports/p15/development_candidates.csv','results/p15/component_profile.json']
    selectors={}
    aggregate=read_json('results/p15/evaluation.json','P15_SOFTWARE_EVALUATION')
    aggregated={(int(r['seed']),r['method']):r for r in aggregate['rows']}
    with (ROOT/'reports/p15/software_metrics.csv').open(encoding='utf8',newline='') as f: reported_sw={(int(r['seed']),r['method']):r for r in csv.DictReader(f)}
    for seed in range(42,47):
        base=f'results/p15/seed-{seed}'
        sel=read_json(base+'/selection.json','P15_SOFTWARE_SELECTION');selectors[str(seed)]=sel
        ev=read_json(base+'/evaluation.json','P15_SOFTWARE_EVALUATION')
        cert=read_json(base+'/cic_freeze.json','P15_SOFTWARE_CIC')
        sw_sources.extend([base+'/selection.json',base+'/evaluation.json',base+'/cic_freeze.json'])
        parent_policy=f'results/m5-motionsense-five-seed-m2-s{seed}/frozen_policy.json'
        frozen=read_json(parent_policy,'PARENT_FROZEN_REFERENCE');sw_sources.append(parent_policy)
        for candidate in sel['candidates']:
            all_candidates.append(dict(candidate,selected=any(p['id']==candidate['id'] for p in sel['families'].values())))
        for method in METHODS:
            f=base+'/'+method+'-test.npz';sw_sources.append(f);source(f,'P15_SOFTWARE_EVALUATION')
            with np.load(ROOT/f,allow_pickle=False) as a:
                ct=counts(a['labels'],a['predictions'],a['accepted'])
                check(f'software_ids:{seed}:{method}',np.array_equal(a['ids'],data['ids'][data['role']=='test']))
                check(f'software_subjects:{seed}:{method}',np.array_equal(a['subject'],data['subject'][data['role']=='test']))
            r=ev['methods'][method]
            for field,key in [('n','total_samples'),('accepted','accepted'),('accepted_errors','wrong_accepted')]:
                check(f'software_count:{seed}:{method}:{field}',r[field]==ct[key],f'{r[field]} / {ct[key]}')
            for field,key in [('acceptance','coverage_pct'),('risk','selective_risk_pct'),('correct_acceptance','correct_acceptance_pct')]:
                v=None if ct[key] is None else ct[key]/100
                check(f'software_ratio:{seed}:{method}:{field}',close(r[field],v))
            check(f'software_aggregate:{seed}:{method}',r==aggregated[(seed,method)])
            for field in ['n','accepted','accepted_errors','acceptance','risk','correct_acceptance','mean_cycles_estimated','p95_cycles_estimated']:
                v=reported_sw[(seed,method)][field];w=r[field]
                check(f'software_csv:{seed}:{method}:{field}',(v=='' and w is None) or (v!='' and w is not None and close(float(v),w)))
            sp=sel['families'].get(method)
            if sp:
                threshold=cert['policies'][method]['threshold']
                selected=dict(seed=seed,method=method,selected_candidate_id=sp['id'],selected_cost_coefficient=sp['lam'],
                   selected_margin=sp['margin'],selected_ridge=sp['ridge'],target=sp['target'],cost_kind=sp['cost_kind'],
                   conservative=sp['conservative'],software_calibration_threshold=threshold,null_calibration=threshold is None,
                   selected_before_test=True,selection_source=base+'/selection.json')
            else:
                threshold=NA if method in ('B0','B1','Full') else frozen['base_cic_threshold' if method=='B2' else 'corrected_cic_threshold']
                selected=dict(seed=seed,method=method,selected_candidate_id=NA+'_frozen_reference',selected_cost_coefficient=NA,
                   selected_margin=NA,selected_ridge=NA,target=NA,cost_kind=NA,conservative=NA,
                   software_calibration_threshold=threshold,null_calibration=threshold is None,selected_before_test=True,
                   selection_source=f'results/m5-motionsense-five-seed-m2-s{seed}/frozen_policy.json')
            selected_rows.append(selected)
            sw_rows.append(dict(seed=seed,method=method,**ct,estimated_mean_cycles=r['mean_cycles_estimated'],
                estimated_p95_cycles=r['p95_cycles_estimated'],null_calibration=r['cic_null'],
                selected_candidate_id=selected['selected_candidate_id'],selected_cost_coefficient=selected['selected_cost_coefficient'],
                selected_margin=selected['selected_margin'],cycle_measurement_type='SOFTWARE_COMPONENT_MODEL_ESTIMATE',
                cycle_status='not_estimated_final_only' if method=='Full' else 'component_model_estimate',
                source_evaluation=base+'/evaluation.json',source_decisions=f))
    formulas='Coverage=100*Accepted/Total; CorrectAcceptRate=100*(Accepted-Wrong)/Total; SelectiveRisk=100*Wrong/Accepted, NULL if Accepted=0; Rejected=Total-Accepted'
    limits='Same fixed exposed test subjects across seeds; cycles are seed42 measured-component model transfers, not five MCUs. Full software cycles not estimated. Exact original evaluation runner snapshot/revision is missing.'
    write_csv('software_results/fig04_five_seed_metrics.csv',sw_rows,sw_sources,stage='P15_SOFTWARE',kind='SOFTWARE_ESTIMATE',formula=formulas,limitations=limits,seed='42,43,44,45,46')
    write_csv('software_results/fig04_selected_candidates.csv',selected_rows,sw_sources,stage='P15_SOFTWARE',kind='FROZEN_SELECTION',limitations=limits,seed='42,43,44,45,46')
    write_csv('software_results/fig04_all_candidates.csv',all_candidates,['reports/p15/development_candidates.csv']+[f'results/p15/seed-{s}/selection.json' for s in range(42,47)],
              stage='P15_DEVELOPMENT_ONLY',kind='FROZEN_CANDIDATE_RECORDS',seed='42,43,44,45,46',limitations='Original finite candidates only; not rerun or selected again.')
    write_json('software_results/fig04_selected_policy_parameters.json',selectors,[f'results/p15/seed-{s}/selection.json' for s in range(42,47)],stage='P15_SOFTWARE_SELECTION',seed='42,43,44,45,46')
    check('software_roster',len(sw_rows)==50 and len({(r['seed'],r['method']) for r in sw_rows})==50)
    check('original_candidate_roster',len(all_candidates)==120 and sum(r['selected'] for r in all_candidates)==25)
    paired=[]
    for seed in range(42,47):
        b=next(r for r in sw_rows if r['seed']==seed and r['method']=='B2')
        p=next(r for r in sw_rows if r['seed']==seed and r['method']=='P15-Final')
        paired.append(dict(seed=seed,reference='B2',method='P15-Final',
          correct_acceptance_difference_pp=p['correct_acceptance_pct']-b['correct_acceptance_pct'],
          selective_risk_difference_pp=p['selective_risk_pct']-b['selective_risk_pct'],
          estimated_mean_cycles_relative_change_pct=100*(p['estimated_mean_cycles']/b['estimated_mean_cycles']-1),
          b2_correct_accepted=b['correct_accepted'],final_correct_accepted=p['correct_accepted'],
          b2_wrong_accepted=b['wrong_accepted'],final_wrong_accepted=p['wrong_accepted'],
          b2_total=b['total_samples'],final_total=p['total_samples'],
          b2_estimated_mean_cycles=b['estimated_mean_cycles'],final_estimated_mean_cycles=p['estimated_mean_cycles']))
    write_csv('software_results/fig04_paired_differences.csv',paired,sw_sources,stage='P15_SOFTWARE',kind='SOFTWARE_ESTIMATE',
       formula='difference_pp=Final_pct-B2_pct; relative_change_pct=100*(Final_estimated_mean_cycles/B2_estimated_mean_cycles-1)',limitations=limits,seed='42,43,44,45,46')
    replay=read_json('results/p15/replay/latest.json','P15_MCU_REPLAY')
    frozen_device=read_json('results/p15/replay_metrics.json','P15_MCU_REPLAY')
    dep=read_json('results/p15/deployment/freeze.json','P15_Q15_DEPLOYMENT')
    build=read_json('results/p15/build.json','P15_BUILD')
    all_source=['results/p15/replay/latest.json','results/p15/replay_metrics.json','results/p15/deployment/freeze.json',
                'results/p15/deployment/seal.json','results/p15/build.json','results/p15/deployment/test-meta.npz',
                'results/p15/deployment/test-inputs.u8','results/p15/deployment/parameters.bin','results/p15/deployment/q15-cic.json',
                'results/p15/deployment/test-final-results.bin','firmware/stm32f103/generated/policy_data.c']
    for f in all_source:source(f,'P15_MCU_REPLAY',replay['source_commit'])
    for f,h in dep['artifacts'].items():check('deployment_binding:'+f,digest(ROOT/'results/p15/deployment'/f)==h)
    source(build['binary'],'P15_BUILD',build['source_commit']);source(build['elf'],'P15_BUILD',build['source_commit'])
    all_source += [build['binary'],build['elf']]
    with np.load(ROOT/'results/p15/deployment/test-meta.npz',allow_pickle=False) as a:meta={k:a[k] for k in a.files}
    check('device_test_ids_match_data',np.array_equal(meta['ids'],data['ids'][data['role']=='test']))
    input_bytes=(ROOT/'results/p15/deployment/test-inputs.u8').read_bytes()
    parameters=(ROOT/'results/p15/deployment/parameters.bin').read_bytes()
    matrices=[];capture_for_input=[];cursor=0;capture_ledger=[]
    for idx,c in enumerate(replay['captures']):
        f=c['capture'];sid=source(f,'P15_MCU_REPLAY',replay['source_commit']);all_source.append(f)
        raw=Path(f).read_bytes();h=struct.unpack_from('<16I',raw);n=c['count']
        check('capture_hash:'+str(idx),digest(f)==c['capture_sha256'])
        check('capture_header:'+str(idx),len(raw)==13832 and h[:4]==(0x50313542,1,2,0) and h[4]==n and h[5]==0 and h[6]==72000000 and h[7]==c['stack'])
        chunk=input_bytes[cursor*1152:(cursor+n)*1152]
        check('capture_input_and_params:'+str(idx),raw[584:584+n*1152]==chunk and hashlib.sha256(chunk).hexdigest()==c['input_sha256'] and raw[64:584]==parameters)
        check('capture_order:'+str(idx),c['index']==idx)
        matrices.append(np.frombuffer(raw,dtype=RESULT,count=n*10,offset=11912).reshape(n,10).copy())
        capture_for_input += [sid]*n
        capture_ledger.append(dict(index=idx,source_id=sid,source_path=f,sha256=c['capture_sha256'],first_global_input_index=cursor,
                                   input_count=n,clock_hz=h[6],observed_stack=h[7],timer_overhead_cycles=h[8]))
        cursor+=n
    device=np.concatenate(matrices,axis=0)
    check('complete_MCU_roster',cursor==4698 and len(matrices)==588 and device.shape==(4698,10))
    raw_host=(ROOT/'results/p15/deployment/test-final-results.bin').read_bytes()
    host=np.frombuffer(raw_host,dtype=RESULT).reshape(4698,10)
    for field in ['exit','prediction','accepted','calls','score','macs','evidence']:
        check('all_device_host_parity:'+field,np.array_equal(device[field],host[field]))
    check('host_cycle_fields_not_measured',np.all(host['cycles']==0))
    cert=read_json('results/p15/deployment/q15-cic.json','P15_Q15_CALIBRATION')
    pvalues=np.frombuffer(parameters,dtype='<i4').reshape(5,26)
    points=[];cycles=[];decomposition=[]
    frozen_methods={r['method']:r for r in frozen_device['methods']}
    for j,method in enumerate(METHODS):
        r=device[:,j];ct=counts(meta['labels'],r['prediction'],r['accepted'])
        if method in ('B0','B1','Full'):threshold=NA;null=False;gate=False
        elif method in ('B2','P-old'):
            ix=0 if method=='B2' else 1;threshold=c_value('ferc_policy_cic_thresholds_logit_q15')[ix];null=bool(c_value('ferc_policy_cic_null')[ix]);gate=True
        else:
            threshold=int(pvalues[j-5,24]);null=bool(pvalues[j-5,25]);gate=True
            check('Q15_certificate_threshold:'+method,threshold==cert['families'][method]['threshold'] and null==cert['families'][method]['null'])
        if gate: check('recorded_acceptance:'+method,np.array_equal(r['accepted'].astype(bool),np.zeros(4698,bool) if null else r['score']<=threshold))
        points.append(dict(method=method,seed=42,**ct,calibration_threshold_q15=threshold,null_calibration=null,
            gate_applied=gate,threshold_source='P15 Q15 certificate' if j>=5 else 'frozen historical Q15 policy' if gate else NA,
            operating_point='fixed_frozen_policy_not_threshold_sweep',measurement_type='ACTUAL_MCU_DWT',test_cohort='same_4698_development_exposed_windows'))
        decomposition.append(dict(method=method,total_samples=ct['total_samples'],correct_accepted=ct['correct_accepted'],wrong_accepted=ct['wrong_accepted'],rejected=ct['rejected']))
        c=r['cycles'].astype(np.float64)
        cycle=dict(method=method,seed=42,mean_cycles=float(c.mean()),median_cycles=float(np.quantile(c,.5,method='linear')),
           p90_cycles=float(np.quantile(c,.9,method='linear')),p95_cycles=float(np.quantile(c,.95,method='linear')),
           p99_cycles=float(np.quantile(c,.99,method='linear')),maximum_cycles=int(c.max()),minimum_cycles=int(c.min()),
           standard_deviation_cycles=float(c.std(ddof=0)),sample_count=len(c),standard_deviation_ddof=0,
           measurement_type='ACTUAL_MCU_DWT',quantile_method='numpy linear, q*(n-1) interpolation within ordered actual observations')
        cycles.append(cycle);fr=frozen_methods[method]
        check('MCU_frozen_counts:'+method,ct['accepted']==fr['accepted'] and ct['wrong_accepted']==fr['accepted_errors'] and ct['total_samples']==fr['n'])
        check('MCU_frozen_cycles:'+method,close(cycle['mean_cycles'],fr['mean_cycles']) and close(cycle['p95_cycles'],fr['p95_cycles']))
    raw_rows=(dict(global_input_index=i,window_id=str(meta['ids'][i]),subject_id=int(meta['subject'][i]),label=int(meta['labels'][i]),
                  method=method,seed=42,exit_index=int(device[i,j]['exit']),prediction=int(device[i,j]['prediction']),
                  accepted=int(device[i,j]['accepted']),wrong_accepted=int(bool(device[i,j]['accepted']) and device[i,j]['prediction']!=meta['labels'][i]),
                  terminal_score_q15=int(device[i,j]['score']),score_head_calls=int(device[i,j]['calls']),backbone_macs=int(device[i,j]['macs']),
                  cycles=int(device[i,j]['cycles']),capture_source_id=capture_for_input[i],measurement_type='ACTUAL_MCU_DWT')
              for i in range(4698) for j,method in enumerate(METHODS))
    dev_limits='Seed42 on one device, one complete call per policy/window. Sequential ten-policy order, no independent board repeats. Host-normalized replay; no sensor or communications in timed call. No energy or IID/generalization guarantee.'
    write_csv('mcu_results/fig07_mcu_cycles_raw.csv',raw_rows,all_source,stage='P15_Q15_MCU',kind='MCU_RAW',limitations=dev_limits,revision=replay['source_commit'])
    write_csv('mcu_results/fig05_risk_coverage_points.csv',points,all_source,stage='P15_Q15_MCU',kind='MCU_DERIVED',formula=formulas,limitations=dev_limits,revision=replay['source_commit'])
    write_csv('mcu_results/fig06_decision_decomposition.csv',decomposition,all_source,stage='P15_Q15_MCU',kind='MCU_DERIVED',formula=formulas,limitations=dev_limits,revision=replay['source_commit'])
    write_csv('mcu_results/fig07_mcu_cycles_summary.csv',cycles,all_source,stage='P15_Q15_MCU',kind='MCU_DERIVED',formula='mean=sum(cycles)/n; quantile=numpy linear(q); SD=sqrt(sum((cycles-mean)^2)/n), ddof=0',limitations=dev_limits,revision=replay['source_commit'])
    measurement=dict(target='STM32F103C8T6',device_id='0x20036410 recorded in backup log; not a unique board serial number',
      observed_header_clock_hz=sorted(set(c['clock_hz'] for c in capture_ledger)),firmware_binary=build['binary'],firmware_sha256=digest(build['binary']),
      firmware_elf=build['elf'],firmware_elf_sha256=digest(build['elf']),build_source_commit=build['source_commit'],replay_source_commit=replay['source_commit'],
      analysis_source_commit=revision,build_flags=build['flags'],DWT_register='0xE0001004 (CYCCNT)',
      timer_scope='entry of ferc_policy_run_selected / p15_run_selected to final decision.cycles assignment; includes executed backbone, selected heads, routing/features, terminal risk/gate and result construction',
      timer_read_overhead='inclusive; no subtraction',interrupts_disabled=True,includes_communication=False,includes_sensor_sampling=False,includes_normalization=False,
      host_preprocessing='train-normalized and uint8-quantized window written before policy call',
      input_windows=4698,policy_calls=46980,methods=METHODS,technical_repeats_per_window_policy=1,independent_boards=1,
      quantile_definition='numpy.quantile(method=linear): rank=(n-1)*q; derived statistic, not synthetic experimental samples',
      standard_deviation_definition='population descriptive SD ddof=0; not SEM/CI',
      flash_bytes=build['flash_bytes'],static_sram_bytes=build['static_sram_bytes'],observed_stack_bytes=max(c['observed_stack'] for c in capture_ledger),reserved_stack_bytes=build['reserved_stack_bytes'],
      resource_scope='shared ten-mode diagnostic image, not isolated policy production minima',
      raw_captures=capture_ledger,host_parity='all 46980 decisions and evidence; host zero cycles never used as measurements',
      interruptions='only complete authenticated 588 captures; resumed prefix and input order retained; interrupted partial batches excluded',energy='NOT_MEASURED',limitations=dev_limits)
    write_json('mcu_results/fig07_measurement_metadata.json',measurement,all_source+['firmware/stm32f103/p15/p15_main.c','firmware/stm32f103/p15/p15_policy.c','firmware/stm32f103/src/ferc_policy.c'],stage='P15_Q15_MCU',kind='MCU_METADATA',revision=replay['source_commit'])
    b2=points[2];fin=points[9]
    check('requested_B2_counts',b2['correct_accepted']==3670 and b2['wrong_accepted']==275 and b2['accepted']==3945,b2)
    check('requested_Final_counts',fin['correct_accepted']==3670 and fin['wrong_accepted']==256 and fin['accepted']==3926,fin)
    check('requested_decomposition_difference',fin['correct_accepted']==b2['correct_accepted'] and fin['wrong_accepted']-b2['wrong_accepted']==-19 and fin['rejected']-b2['rejected']==19)
    expected={'B0':1287443.08,'B2':1367132.02,'P15-Final':1353065.82,'Full':2839885.53}
    for c in cycles:
        if c['method'] in expected:check('requested_cycle_reference:'+c['method'],abs(c['mean_cycles']-expected[c['method']])<.005)
    check('requested_B2_p95',cycles[2]['p95_cycles']==2980059.0)
    check('requested_Final_p95',cycles[9]['p95_cycles']==3111804.25)
    comp_rows=extract_components(profile)
    finalize(data,layer_rows,sw_rows,points,cycles,comp_rows,before,archive_mismatches,revision)

def extract_components(profile):
    report=read_json('results/p15/components/latest.json','P15_COMPONENT_PROFILE')
    check('component_report_binding',digest(profile['report'])==profile['report_sha256'])
    ids_path=Path(profile['report']).parent/'input-ids.json'
    ids=read_json(ids_path,'P15_COMPONENT_PROFILE')
    raw_rows=[];samples=[];src=['results/p15/component_profile.json','results/p15/components/latest.json',str(ids_path),
       'firmware/stm32f103/p15/p15_policy.c','firmware/stm32f103/p15/p15_main.c','reports/P15_Protocol_Audit_Addendum.md']
    cursors={};warmup=0;overheads=[];capture_specs=[]
    for c in report['captures']:
        f=c['capture'];src.append(f);sid=source(f,'P15_COMPONENT_PROFILE',report['source_commit'])
        b=Path(f).read_bytes();h=struct.unpack_from('<16I',b);n=int(c['count'])
        check('component_capture_hash:'+str(c['index']),digest(f)==c['capture_sha256'])
        check('component_capture_header:'+str(c['index']),len(b)==13832 and h[:4]==(0x50313542,1,2,0) and h[4]==n and h[6]==72000000)
        check('component_zero_coefficients:'+str(c['index']),set(b[64:64+80])=={0})
        overheads.append(h[8]);kind=c['kind'];rep=int(c['repetition']);start=cursors.get((kind,rep),0)
        decoded=[]
        for i in range(n):
            values=np.frombuffer(b,dtype='<u4',count=27,offset=9800+i*264).reshape(3,9).copy()
            decoded.append(values.tolist())
            if kind=='profile':samples.append(values)
            else:warmup+=1
            for exit_idx in range(3):
                for component_idx,component in enumerate(COMPONENTS):
                    called=not(exit_idx==2 and component=='new_linear')
                    raw_rows.append(dict(input_order_index=start+i,window_id=ids[start+i],repetition=rep,kind=kind,
                       included_in_summary=kind=='profile' and called,exit=exit_idx+1,component=component,
                       raw_stored_cycles=int(values[exit_idx,component_idx]),cycles=int(values[exit_idx,component_idx]) if called else None,
                       actual_function_called=called,status='MEASURED' if called else 'NOT_CALLED',
                       timer_overhead_cycles=h[8],capture_source_id=sid,measurement_type='ACTUAL_COMPONENT_DWT'))
        check('component_binary_vs_stored_arrays:'+str(c['index']),decoded==c['components'])
        capture_specs.append(dict(source_id=sid,kind=kind,repetition=rep,input_count=n))
        cursors[(kind,rep)]=start+n
    a=np.asarray(samples,dtype=np.float64)
    check('component_sample_roster',a.shape==(96,3,9) and warmup==4 and len(ids)==32)
    check('component_means_match_frozen',np.array_equal(a.mean(axis=0),np.asarray(profile['mean_by_exit'])))
    rows=[]
    for k in range(3):
        for j,name in enumerate(COMPONENTS):
            called=not(k==2 and name=='new_linear');v=a[:,k,j]
            note='zero-runtime-coefficient new linear kernel; do not infer selected nonzero-head timing' if name=='new_linear' and called else 'not called; raw stored zero is a placeholder' if not called else 'final-exit old correction function returns base; no old linear/tanh head executed' if name=='old_correction' and k==2 else ''
            rows.append(dict(exit=k+1,component=name,mean_cycles=float(v.mean()) if called else None,
               standard_deviation_cycles=float(v.std(ddof=0)) if called else None,standard_deviation_ddof=0 if called else NA,
               measurement_count=len(v) if called else 0,unique_input_count=32,warmup_input_count=warmup,technical_repeat_count=3,
               minimum_cycles=int(v.min()) if called else None,maximum_cycles=int(v.max()) if called else None,
               actually_called=called,status='MEASURED' if called else 'NOT_CALLED',timer_read_overhead_included=called,
               scope='one TIMED macro surrounding named component in p15_profile_input; not a policy-exclusive decomposition',notes=note))
    check('requested_feature_exit1',close(rows[4]['mean_cycles'],73474.19,.005))
    check('requested_feature_exit2',close(rows[13]['mean_cycles'],78576.25,.005))
    check('requested_new_linear_cost',rows[6]['mean_cycles']==2428 and rows[15]['mean_cycles']==2428 and rows[24]['mean_cycles'] is None)
    limit='Development router-fit 32 windows × 3 technical repeats; zero runtime route-head coefficients. Components are separately timed inclusive spans, not additive proof of complete policy runtime.'
    write_csv('profiling/fig08_component_costs.csv',rows,src,stage='P15_COMPONENT_PROFILE',kind='COMPONENT_DERIVED',
              formula='mean/sd from 96 non-warmup stored measurements per called exit/component; SD population ddof=0',limitations=limit,revision=report['source_commit'])
    write_csv('profiling/fig08_component_raw.csv',raw_rows,src,stage='P15_COMPONENT_PROFILE',kind='COMPONENT_RAW',limitations=limit,revision=report['source_commit'])
    write_json('profiling/fig08_component_metadata.json',dict(unique_inputs=32,warmup_inputs=4,technical_repeats=3,non_warmup_profile_samples=96,
       input_role='router_fit',input_ids=ids,hardware='STM32F103C8T6',clock_hz=72000000,
       new_linear_configuration='all twenty route coefficients in measured slot zero, verified from capture mailbox bytes',
       empty_DWT_timer_overhead_cycles=sorted(set(overheads)),timer_read_overhead_subtracted=False,
       statistics='descriptive mean and population SD across 96 technical readings, not 96 independent people',
       zero_component_status='new_linear at exit3 NOT_CALLED, no measured zero cost',
       complete_policy_component_traces='missing: no per-component instrumentation for each deployed policy across all 4698 windows; only development full-exit profiling and total-policy timers',
       sources=capture_specs,limitations=limit),src,stage='P15_COMPONENT_PROFILE',kind='COMPONENT_METADATA',revision=report['source_commit'])
    gaps.append(dict(figure='Fig08',field='full_test_per_policy_component_trace',reason='Recorded profile uses development router-fit inputs and all-exit diagnostic calls, not ten-policy component timers for 4698 test windows.',expected_source='would require new instrumentation; not executed',impact='Cannot stack component means and call their sum the actual complete-policy mean.'))
    return rows

def manuscript_audit(sw,points,cycles,components,layers):
    ns={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
    rows=[];point_map={r['method']:r for r in points};cycle_map={r['method']:r for r in cycles}
    means={m:{k:float(np.mean([r[k] for r in sw if r['method']==m])) for k in ['coverage_pct','correct_acceptance_pct','selective_risk_pct']} for m in METHODS}
    for m in METHODS:
        for name in ['estimated_mean_cycles','estimated_p95_cycles']:
            values=[r[name] for r in sw if r['method']==m];means[m][name]=float(np.mean(values)) if all(v is not None for v in values) else None
    def compare(file,table,row,col,printed,actual):
        clean=str(printed).replace(',','').strip()
        match=re.fullmatch(r'[-+]?\d+(?:\.\d+)?',clean)
        if match is None:
            ok=actual is None or str(printed).strip() not in ('','missing')
            return
        digits=len(clean.split('.')[1]) if '.' in clean else 0
        tolerance=0 if digits==0 else .50001*10**(-digits)
        ok=actual is not None and abs(float(clean)-actual)<=tolerance+1e-8
        record=dict(source_file=str(file),table=table,row=row,column=col,reported_value=printed,verified_value=actual,
                    tolerance=tolerance,status='MATCH' if ok else 'CONFLICT')
        rows.append(record)
        if not ok:conflicts.append(dict(type='MANUSCRIPT_OR_TABLE_CONFLICT',**record))
    for file in sorted((ROOT/'初稿').glob('*.docx')):
        sid=source(file,'CURRENT_MANUSCRIPT')
        with zipfile.ZipFile(file) as z: xml=ET.fromstring(z.read('word/document.xml'))
        tables=[[[''.join(t.text or '' for t in cell.findall('.//w:t',ns)) for cell in row.findall('w:tc',ns)]
                 for row in tb.findall('w:tr',ns)] for tb in xml.findall('.//w:tbl',ns)]
        if len(tables)!=8:continue
        # Current supplied drafts: role table, five-seed means, device points, components, supplemental device table.
        role_counts=read_json('data/prepared/motionsense/manifest.json','PREPARED_DATA')['counts']
        for role,row in zip(ROLES,tables[1][1:]):compare(file,'2 role partition',row[0],row[0],row[2],role_counts[role])
        for row in tables[3][1:]:
            m=row[0]
            if m not in METHODS:continue
            for col,key in enumerate(['coverage_pct','selective_risk_pct','correct_acceptance_pct','estimated_mean_cycles','estimated_p95_cycles'],1):
                compare(file,'4 five-seed software means',m,col,row[col],means[m][key])
        for ti,keys in [(4,['accepted','correct_accepted','wrong_accepted','coverage_pct','selective_risk_pct','mean_cycles','p95_cycles']),
                        (7,['accepted','wrong_accepted','coverage_pct','selective_risk_pct','mean_cycles','p95_cycles'])]:
            for row in tables[ti][1:]:
                m=row[0]
                if m not in METHODS:continue
                merged={**point_map[m],**cycle_map[m]}
                for col,key in enumerate(keys,1):compare(file,f'{ti+1} MCU',m,col,row[col],merged[key])
        for j,row in enumerate(tables[5][1:]):
            if j>=9:break
            for k in range(3):
                value=components[k*9+j]['mean_cycles']
                if value is None:
                    check(f'manuscript_NOT_CALLED_label:{file.name}',('not called' in row[k+1] or '未调用' in row[k+1]))
                else:compare(file,'6 component profile',row[0],k+1,row[k+1],value)
    aux=ROOT/'papers/tables_v2/Table_1_Backbone.csv'
    if aux.exists():
        source(aux,'PREEXISTING_GENERATED_TABLE')
        with aux.open(encoding='utf8',newline='') as f:
            table=list(csv.DictReader(f))
        row=next((r for r in table if str(r.get('Layer / exit','')).replace(' ','')=='Exit3'),None)
        if row:
            head=next(r for r in layers if r['module']=='head_2')
            for col,key in [('Bias','biases'),('Parameters','parameters')]:compare(aux,'Table_1_Backbone','Exit3',col,row[col],head[key])
    write_csv('validation/manuscript_consistency_checks.csv',rows,[p for p in sources if '初稿' in p or p.endswith('Table_1_Backbone.csv')],
              stage='MANUSCRIPT_VALIDATION',kind='CONSISTENCY_AUDIT',seed='42-46 / device42',
              limitations='Current Chinese/English DOCX numerical tables checked at displayed rounding. This is not a claim that every prose number or page layout was audited.')
    return rows

def finalize(data,layers,sw,points,cycles,components,before,archive_mismatches,revision):
    manuscript_rows=manuscript_audit(sw,points,cycles,components,layers)
    check('no_missing_software_seeds',sorted(set(r['seed'] for r in sw))==list(range(42,47)))
    for r in points:check('decision_sum:'+r['method'],r['correct_accepted']+r['wrong_accepted']+r['rejected']==r['total_samples'])
    cross=[]
    for m in METHODS:
        a=next(r for r in sw if r['seed']==42 and r['method']==m);b=next(r for r in points if r['method']==m)
        cross.append(dict(method=m,software_seed42_accepted=a['accepted'],Q15_MCU_seed42_accepted=b['accepted'],
          software_seed42_wrong=a['wrong_accepted'],Q15_MCU_seed42_wrong=b['wrong_accepted'],
          interpretation='different frozen float-score software versus Q15 complete-policy protocols; never pool or overwrite'))
    write_csv('validation/cross_protocol_differences.csv',cross,['reports/p15/software_metrics.csv','reports/p15/device_metrics.csv'],
              stage='P15_PROTOCOL_COMPARISON',kind='CONSISTENCY_AUDIT')
    gaps.extend([
      dict(figure='Fig02',field='exact_original_development_runner_snapshot',reason='P15 archive discloses original untracked runner snapshot not retained.',expected_source='original development/evaluation source snapshot; not recoverable by labelling current code as original',impact='Exact execution-source chronology cannot be reconstructed byte-for-byte; audit and source hashes retained.'),
      dict(figure='Fig04',field='evaluation_own_source_revision',reason='Per-seed evaluation records do not independently pin a new runner revision; parent/selection/CIC bindings exist.',expected_source='original software evaluation command/source manifest',impact='Metrics are fully available; exact original execution environment/source snapshot provenance is partial.'),
      dict(figure='Fig04',field='Full_software_estimated_cycles',reason='Not estimated in frozen protocol; final-only path cannot be replaced with sum of all-exit components.',expected_source='not part of existing software estimate protocol',impact='Full remains in metrics with cycle status not_estimated_final_only; no guessed values.'),
      dict(figure='Fig08',field='selected_nonzero_coefficient_linear_profile',reason='Actual new-linear component profile used zero runtime mailbox coefficients.',expected_source='new matched profiling would be required to claim selected nonzero-weight kernel time; not executed',impact='Plot 2428 only as conditional zero-coefficient measured kernel, not universal policy-head overhead.'),
      dict(figure='ALL',field='independent_test_people_and_multiboard_energy',reason='Existing test subjects were exposed; one device; no P15 absolute Joule or live IMU measurement.',expected_source='new independent subjects/sessions/instruments; no optimization permitted',impact='Does not block descriptive plots; blocks IID/generalization, multiple-device and energy claims.')])
    statuses={f'Fig{i:02d}':'READY' for i in range(1,9)}
    statuses['Fig02']='PARTIALLY_READY';statuses['Fig04']='PARTIALLY_READY';statuses['Fig08']='PARTIALLY_READY'
    if any(not c['passed'] for c in checks):
        # Never certify an affected data family after a failed source/metric check.
        for fig in statuses:statuses[fig]='PARTIALLY_READY'
    existing_sources=['reports/p15/environment.json','reports/p15/Archive_Readme.md','reports/P15_Protocol_Audit_Addendum.md',
        'reports/P15_Project_Closure.md','reports/P15_Final_Recommendation.md','reports/p15/protocol_seal.json','configs/p15_final.json',
        'results/p15/build.json','results/p15/replay/latest.json','results/p15/components/latest.json','reports/p15/software_metrics.csv','reports/p15/device_metrics.csv']
    env=read_json('reports/p15/environment.json','P15_ARCHIVE_ENVIRONMENT')
    write_json('documentation/original_execution_records.json',dict(
      build=read_json('results/p15/build.json','P15_BUILD'),replay=read_json('results/p15/replay/latest.json','P15_MCU_REPLAY'),
      component_profile=read_json('results/p15/components/latest.json','P15_COMPONENT_PROFILE'),
      software_development=read_json('results/p15/development_freeze.json','P15_SOFTWARE_SELECTION'),
      original_software_evaluation_command_and_own_revision='missing; see Archive_Readme, no reconstructed command represented as original',
      protocol=read_json('reports/p15/protocol_seal.json','P15_PROTOCOL')),
      existing_sources,stage='ORIGINAL_EXECUTION_PROVENANCE',seed='42-46 / hardware42',
      limitations='Copied existing command/exit/log/artifact records; these commands were NOT executed by this extraction.')
    write_md('documentation/experiment_environment.md',
      '# 环境与测量单位\n\n原执行环境（封存记录）：\n```json\n'+json.dumps(env,ensure_ascii=False,indent=2)+'\n```\n\n'
      f'本轮提取环境：Python {sys.version}; numpy {np.__version__}; {platform.platform()}; 当前仓库 {revision}。'
      '提取环境不是原实验环境，不混写版本。原始构建标志、命令、退出码、日志路径/散列见 original_execution_records.json。'
      '软件重复单位为同一固定主体集合上的五个模型 seed；设备为一块板、每窗口/策略一次调用；组件为32个 router-fit 窗口各3次技术重复。'
      '所有周期为 cycles，平均值/分位数从已有整数周期导出，不将它们换算成焦耳。',existing_sources,seed='42-46 / hardware42')
    write_md('documentation/frozen_artifacts.md',
      '# 冻结来源与真实性边界\n\nP15 是最后优化轮次，本轮未访问板卡、执行推理、训练、拟合、重新校准或重选策略。'
      '原始文件逐项 SHA256 见 validation/source_registry.json；所有输出到来源的映射见 validation/data_provenance.csv。'
      'P8–P14 1804项保护与 P15交付清单4700项按现存文件检查；缺失与变更另列，不自动修复。'
      '记录当前源版本与原 build/replay/development版本的差异；归档当前代码不创造缺失的原 runner 快照。\n\n'
      'P9–P11 是历史机制诊断，P13 是另一固件设备协议，P14 是另一256输入的相对功率代理，P15软件是五seed组件成本模型，'
      'P15 Q15是seed42十策略4698窗口设备回放。本包图4只用P15软件，图5–7只用P15 Q15设备，图8只用P15 router-fit组件剖析；'
      '不拼接P13/P14作为P15风险—能耗联合数据。',existing_sources)
    write_md('documentation/figure_reproduction_guide.md',
      '# 数据重现与后续绘图\n\n1. 解压 ZIP，先读 README、验证报告和缺失报告。\n'
      '2. 图1/2按JSON中实际模块、当前/历史/静态特征与实际先后顺序绘制，不加入在线训练或实时传感器管线。\n'
      '3. 图3使用role与subject两张CSV。图4逐seed绘制，并用paired CSV成对比较；不把seed当板卡。\n'
      '4. 图5仅绘固定操作点；本包没有阈值扫描，禁止插值平滑曲线。图6三部分之和等于4698。\n'
      '5. 图7从raw CSV按method重算，分位数用linear，SD为ddof=0。分位数的统计插值不是补造观测。\n'
      '6. 图8排除warmup和NOT_CALLED；2428需标注零系数配置；不能把独立计时组件简单堆叠称总策略实测。\n\n'
      '仅重现提取（需要原项目文件；不会执行模型/板卡）：\n'
      '```powershell\npython -X utf8 FERC_Figure_Data_Package/documentation/extract_figure_data.py --project-root .\n'
      '```\n独立验证可只用已解压数据包：`python documentation/validate_figure_data.py --package <package-directory>`。'
      '本次不绘制最终图片，不生成模拟结果，不进行显著性检验或未经请求的新统计模型。',existing_sources)
    gap_text='# 缺失数据与不适用字段\n\nCSV中 missing 表示没有可提供的值；not_applicable表示不适用；NOT_CALLED表示未实际调用，不能解释为测得零成本。NULL表示无认证阈值或接受数为0时未定义的风险，绝不写成0；JSON相应数值为null。本轮50条软件和10条设备记录均有非零接受数，所有需CIC的冻结策略均非NULL。\n\n'
    for g in gaps:gap_text+=f"- **{g['figure']} / {g['field']}**：{g['reason']}\n  预期来源：{g['expected_source']}\n  影响：{g['impact']}\n\n"
    gap_text+='现有原始周期均已找到，因此图7的median/p90/p99/min/max/SD不是缺失项。没有为补齐图而运行任何新实验。若只制作限定范围内的八图，不需要新实验；若另主张非零系数完整策略的组件分解、独立泛化、绝对能量或实时IMU表现，需要另行真实测量，未执行。\n'
    write_md('validation/missing_data_report.md',gap_text,existing_sources)
    source_names=[p for p in sources]
    changed=[name for name,h in before.items() if not (ROOT/name).is_file() or digest(ROOT/name)!=h]
    check('no_frozen_source_changed_during_extraction',not changed,changed)
    history_after=[p for p,h in read_json('results/p15/history_before.json')['sha256'].items() if digest(ROOT/p)!=h]
    check('history_after_extraction',not history_after,history_after)
    integrity=dict(archive_files_checked=len(before),archive_expected_files=4700,history_files_checked=1804,
         preexisting_archive_mismatches=archive_mismatches,changed_during_extraction=changed,history_changed=history_after,
         archive_sha256_before=before,all_passed=not archive_mismatches and not changed and not history_after)
    write_json('validation/frozen_input_integrity.json',integrity,['reports/p15/delivery_manifest.json','results/p15/history_before.json'],stage='SOURCE_INTEGRITY')
    write_json('validation/numeric_checks.json',dict(checks=checks,failed=sum(not c['passed'] for c in checks),conflicts=conflicts),existing_sources,stage='VALIDATION')
    write_json('validation/figure_readiness.json',dict(figures=statuses,definition='READY means data sufficient for the bounded requested plot; it is not an IID certificate or publication acceptance. PARTIALLY_READY retains explicit provenance or measurement-scope gaps.',new_experiments_executed=False),existing_sources,stage='VALIDATION')
    labels=['Overall Architecture','Offline / Online Workflow','Subject-Disjoint Partition','Five-Seed Comparison','Fixed Risk–Coverage Points','Decision Decomposition','Actual MCU Cycles','Component Profile']
    lines=['# Figure data validation / 插图数据独立核对','',f'提取日期：2026-11-21；原始源仓库 {revision}。没有训练、推理或新硬件实验。','',
       '|图|状态|说明|','|---|---|---|']
    for fig,label in zip(statuses,labels):
        note='数据完整，可按说明绘制；保留既有研究限制' if statuses[fig]=='READY' else '数据已导出，需保留原执行快照/来源缺口或条件测量说明；见缺失报告'
        lines.append(f'|{fig} {label}|{statuses[fig]}|{note}|')
    lines += ['',f'检查数：{len(checks)}；数值/来源检查失败：{sum(not c["passed"] for c in checks)}；检测到的稿件/表格冲突：{sum(c["type"]=="MANUSCRIPT_OR_TABLE_CONFLICT" for c in conflicts)}。',
      '',f'逐表单元核对记录：{len(manuscript_rows)}项，见 manuscript_consistency_checks.csv。核对包括用户提供的中英文DOCX表2/4/5/6及补充设备表。',
      '', '## 冲突与协议差异']
    if conflicts:
        for c in conflicts:lines.append('- '+json.dumps(c,ensure_ascii=False,default=normalized))
    else:lines.append('- 已核对范围内没有冲突。')
    lines += ['', '软件seed42与Q15设备点的计数差异见 cross_protocol_differences.csv，属于不同冻结评分/执行协议，不覆盖彼此。'
      '已核对的正文主表不得与旧表格生成脚本混为同一版本。图5只有十个固定操作点，不能声称同覆盖率严格优势或画伪造连续曲线。',
      '', '## 重点核对', '- 角色窗口和为21539；24个互斥主体；测试4698窗口，开发历史已暴露。',
      '- 五seed × 十策略=50条软件记录；所有原候选120条，保留25个预选家族方案。',
      '- 588份完整设备捕获 × 累计4698输入，十模式共46980次决策；Host-C各决策字段及证据一致，主机零周期不作为测量。',
      '- B2/Final正确接受均3670，错误275/256，拒绝753/772；错误少19且正确不变，但接受率下降。',
      '- 平均周期下降与p95上升均保留；风险为依赖窗口上的经验值，不是IID风险保证。',
      '- 组件32输入、4warmup、3技术重复，第三出口新头未调用；已调用2428周期只对应零系数配置。',
      '', '## 阶段混用与新实验',
      '本包没有将P13周期、P14代理或软件估计混入P15设备图。P13/P14只作为文档中的协议边界；'
      '本次没有发现中英文主稿核心设备/软件/组件表把这些阶段混用。源字段与表格比对明细优先于本段概括。'
      '八图的有限描述性数据可交付；不需要为了出图而重跑。外部科学主张缺口仍然存在。']
    write_md('validation/figure_data_validation.md','\n'.join(lines),existing_sources,stage='VALIDATION')
    readme='# FERC-TinyML Figure Data Package\n\n'
    readme+='本包准备八张正文图的数据，不含最终图片。原始值优先；不重训、不重跑推理、不重选阈值，不修改P15。\n\n'
    readme+='| Figure | Status | Files |\n|---|---|---|\n'
    families=['architecture','pipeline','dataset','software_results','mcu_results','mcu_results','mcu_results','profiling']
    for i,(fig,status) in enumerate(statuses.items()):readme+=f'|{fig}|{status}|{families[i]}/fig{i+1:02d}_*|\n'
    readme+='\n先看 validation/figure_data_validation.md 和 missing_data_report.md。原始 MCU CSV 有46980行，组件CSV保留warmup与未调用标记；'
    readme+='以 included_in_summary / actual_function_called 控制组件统计。CSV使用UTF-8，百分比单位是%，pp差值另列。'
    readme+='软件Full周期为missing且status=not_estimated_final_only。\n\n'
    readme+='图4五seed共享固定主体；图5–7仅为seed42真实单板Q15回放；图8为router-fit组件剖析。'
    readme+='禁止把图5固定点连成阈值扫描曲线，或把图8组件均值相加叫作图7的真实策略成本。'
    readme+='图1/2清楚区分host预处理、离线学习/校准及MCU实际执行。'
    readme+='所有来源/源版本/散列/公式/限制见validation/data_provenance.csv与source_registry.json。'
    readme+='documentation中附只读提取器和独立CSV验证器。复核和绘图时请参照上述证据范围。\n'
    write_md('README.md',readme,existing_sources)
    # A stable registry maps short raw-row capture identifiers to exact original paths and hashes.
    registry=list(sources.values())
    p=OUT/'validation/source_registry.json';p.write_text(json.dumps(registry,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    prov=[];by_id={v['source_id']:v for v in registry}
    for name,info in exports.items():
        for sid in info['source_ids']:
            s=by_id[sid]
            prov.append(dict(export_file=name,source_id=sid,source_file_path=s['source_file_path'],source_sha256=s['sha256'],**{k:v for k,v in info.items() if k!='source_ids'}))
    p=OUT/'validation/data_provenance.csv'
    fields=list(prov[0])
    with p.open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(prov)
    metadata=dict(date='2026-11-21',project_root=str(ROOT),extraction_source_revision=revision,figure_status=statuses,
         outputs=exports,checks_failed=sum(not c['passed'] for c in checks),manuscript_table_checks=len(manuscript_rows),
         conflict_count=len(conflicts),no_new_experiment=True,source_registry='validation/source_registry.json',
         self_hash_rule='figures_manifest.json and archive_checksums.json excluded from their own digest maps',files={})
    (OUT/'validation/figures_manifest.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print(json.dumps(dict(status='EXTRACTED',figures=statuses,software_rows=len(sw),MCU_raw_rows=46980,component_raw_rows=2700,
         validation_failures=metadata['checks_failed'],conflicts=len(conflicts),output=str(OUT)),ensure_ascii=False))
    if metadata['checks_failed']:raise SystemExit(1)

if __name__=='__main__':main()


