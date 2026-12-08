"""Independently verify the exported figure CSVs using Python's standard library.

No model, original experiment runner, hardware, fitting, or plotting is invoked.
By default this command prints a report only; --report explicitly saves one.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--package', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--report', type=Path)
    parser.add_argument('--require-seal', action='store_true')
    args = parser.parse_args()
    root = args.package.resolve()
    checks = []
    methods = {'B0','B1','B2','P-old','Full','P15-Control','P15-A','P15-B','P15-C','P15-Final'}

    def check(name, condition, detail=''):
        checks.append(dict(check=name, passed=bool(condition), detail=detail))

    def read(name):
        with (root/name).open(encoding='utf-8-sig', newline='') as handle:
            return list(csv.DictReader(handle))

    def number(value):
        return None if value in ('missing','NULL','null','not_applicable','') else float(value)

    def equal(a, b, atol=1e-8):
        a, b = number(a) if isinstance(a,str) else a, number(b) if isinstance(b,str) else b
        return a is None and b is None if a is None or b is None else math.isclose(a,b,rel_tol=1e-12,abs_tol=atol)

    def percentile(values, q):
        ordered = sorted(values)
        rank = (len(ordered)-1)*q
        lo, hi = math.floor(rank), math.ceil(rank)
        return ordered[lo] + (rank-lo)*(ordered[hi]-ordered[lo])

    def sha(path):
        h = hashlib.sha256()
        with path.open('rb') as handle:
            for block in iter(lambda:handle.read(1048576), b''): h.update(block)
        return h.hexdigest()

    def counts(row, label):
        n, accepted, wrong, correct, rejected = (int(row[k]) for k in ('total_samples','accepted','wrong_accepted','correct_accepted','rejected'))
        check(label+':count_identity', accepted==wrong+correct and n==accepted+rejected and 0<=wrong<=accepted<=n)
        for key, expected in [('coverage_pct',100*accepted/n),('correct_acceptance_pct',100*correct/n),
                              ('selective_risk_pct',100*wrong/accepted if accepted else None)]:
            check(label+':'+key,equal(row[key],expected))

    roles = read('dataset/fig03_data_roles.csv')
    subjects = read('dataset/fig03_subject_partition.csv')
    check('roles_exact_seven',{r['role'] for r in roles}=={'train','router_fit','pilot','model_select','cp_cal','cic_cal','test'})
    check('role_total_windows',sum(int(r['window_count']) for r in roles)==21539)
    check('subject_disjoint',len(subjects)==24 and len({r['subject_id'] for r in subjects})==24)
    for r in roles:
        subrows=[s for s in subjects if s['role']==r['role']]
        check('subject_role:'+r['role'],len(subrows)==int(r['subject_count']) and
              sorted(int(s['subject_id']) for s in subrows)==json.loads(r['subject_ids']) and
              sum(int(s['window_count']) for s in subrows)==int(r['window_count']))

    sw=read('software_results/fig04_five_seed_metrics.csv')
    check('software_roster',len(sw)==50 and {(int(r['seed']),r['method']) for r in sw}=={(s,m) for s in range(42,47) for m in methods})
    smap={(r['seed'],r['method']):r for r in sw}
    for r in sw:
        counts(r,'software:'+r['seed']+':'+r['method'])
        check('software_cycle_scope:'+r['seed']+':'+r['method'],r['cycle_measurement_type']=='SOFTWARE_COMPONENT_MODEL_ESTIMATE')
    paired=read('software_results/fig04_paired_differences.csv')
    check('paired_seed_roster',len(paired)==5 and {int(r['seed']) for r in paired}==set(range(42,47)))
    for r in paired:
        b,p=smap[(r['seed'],'B2')],smap[(r['seed'],'P15-Final')]
        values={'correct_acceptance_difference_pp':float(p['correct_acceptance_pct'])-float(b['correct_acceptance_pct']),
                'selective_risk_difference_pp':float(p['selective_risk_pct'])-float(b['selective_risk_pct']),
                'estimated_mean_cycles_relative_change_pct':100*(float(p['estimated_mean_cycles'])/float(b['estimated_mean_cycles'])-1)}
        for field,value in values.items():check('paired:'+r['seed']+':'+field,equal(r[field],value))
    candidates=read('software_results/fig04_all_candidates.csv')
    selected=read('software_results/fig04_selected_candidates.csv')
    check('all_original_candidates',len(candidates)==120 and sum(r['selected']=='True' for r in candidates)==25)
    check('selected_roster',len(selected)==50)
    for r in selected:
        m=smap[(r['seed'],r['method'])]
        check('selected_metric_binding:'+r['seed']+':'+r['method'],m['selected_candidate_id']==r['selected_candidate_id'])
        if r['method'].startswith('P15-'):
            match=[c for c in candidates if c['seed']==r['seed'] and c['id']==r['selected_candidate_id'] and c['selected']=='True']
            check('selected_original_candidate:'+r['seed']+':'+r['method'],len(match)==1 and
                  equal(match[0]['lam'],r['selected_cost_coefficient']) and equal(match[0]['margin'],r['selected_margin']))

    raw=read('mcu_results/fig07_mcu_cycles_raw.csv')
    check('device_raw_count',len(raw)==46980)
    check('device_unique_policy_calls',len({(r['global_input_index'],r['method']) for r in raw})==46980)
    grouped=defaultdict(list)
    cohort=defaultdict(set)
    for r in raw:
        grouped[r['method']].append(r)
        cohort[r['method']].add((r['global_input_index'],r['window_id'],r['subject_id'],r['label']))
    check('device_roster',set(grouped)==methods and all(len(v)==4698 for v in grouped.values()))
    check('device_same_cohort',all(cohort[m]==cohort['B2'] for m in methods))
    points={r['method']:r for r in read('mcu_results/fig05_risk_coverage_points.csv')}
    decomposition={r['method']:r for r in read('mcu_results/fig06_decision_decomposition.csv')}
    summaries={r['method']:r for r in read('mcu_results/fig07_mcu_cycles_summary.csv')}
    check('fixed_point_roster',set(points)==set(decomposition)==set(summaries)==methods)
    for m,rows in grouped.items():
        n=len(rows); accepted=sum(int(r['accepted']) for r in rows)
        wrong=sum(int(r['accepted'])*(r['prediction']!=r['label']) for r in rows)
        check('raw_wrong_flags:'+m,all(int(r['wrong_accepted'])==int(r['accepted'])*(r['prediction']!=r['label']) for r in rows))
        p=points[m];counts(p,'device:'+m)
        for key,value in dict(total_samples=n,accepted=accepted,wrong_accepted=wrong,correct_accepted=accepted-wrong,rejected=n-accepted).items():
            check('device_counts:'+m+':'+key,int(p[key])==value)
            if key in decomposition[m]:check('decomposition:'+m+':'+key,int(decomposition[m][key])==value)
        check('device_scope:'+m,all(r['measurement_type']=='ACTUAL_MCU_DWT' and r['seed']=='42' and int(r['cycles'])>0 for r in rows))
        if p['gate_applied']=='True':
            threshold=int(p['calibration_threshold_q15']); null=p['null_calibration']=='True'
            check('acceptance_gate:'+m,all(bool(int(r['accepted']))==(not null and int(r['terminal_score_q15'])<=threshold) for r in rows))
        v=[int(r['cycles']) for r in rows]
        stats=dict(mean_cycles=math.fsum(v)/n,median_cycles=statistics.median(v),p90_cycles=percentile(v,.90),
                   p95_cycles=percentile(v,.95),p99_cycles=percentile(v,.99),maximum_cycles=max(v),minimum_cycles=min(v),
                   standard_deviation_cycles=statistics.pstdev(v),sample_count=n)
        for field,value in stats.items():check('raw_cycle_stat:'+m+':'+field,equal(summaries[m][field],value,atol=1e-6))
    check('requested_count_difference',int(points['B2']['correct_accepted'])==int(points['P15-Final']['correct_accepted'])==3670 and
          int(points['B2']['wrong_accepted'])==275 and int(points['P15-Final']['wrong_accepted'])==256 and
          int(points['B2']['accepted'])==3945 and int(points['P15-Final']['accepted'])==3926)

    craw=read('profiling/fig08_component_raw.csv')
    csum=read('profiling/fig08_component_costs.csv')
    check('component_raw_roster',len(craw)==2700 and len(csum)==27)
    check('warmup_profile_technical_units',len({(r['window_id'],r['repetition']) for r in craw if r['kind']=='warmup'})==4 and
          len({(r['window_id'],r['repetition']) for r in craw if r['kind']=='profile'})==96)
    for r in csum:
        key=r['exit']+':'+r['component']
        readings=[v for v in craw if v['exit']==r['exit'] and v['component']==r['component'] and v['included_in_summary']=='True']
        if r['actually_called']=='False':
            check('not_called:'+key,r['status']=='NOT_CALLED' and number(r['mean_cycles']) is None and int(r['measurement_count'])==0 and not readings)
        else:
            v=[int(x['cycles']) for x in readings]
            check('component_count:'+key,len(v)==int(r['measurement_count'])==96 and all(x['kind']=='profile' for x in readings))
            for field,value in dict(mean_cycles=math.fsum(v)/len(v),standard_deviation_cycles=statistics.pstdev(v),minimum_cycles=min(v),maximum_cycles=max(v)).items():
                check('component_stat:'+key+':'+field,equal(r[field],value,atol=1e-6))
    meta=json.loads((root/'profiling/fig08_component_metadata.json').read_text(encoding='utf8'))
    check('zero_coefficient_scope','zero' in meta['new_linear_configuration'])
    arch=json.loads((root/'architecture/fig01_architecture.json').read_text(encoding='utf8'))
    check('backbone_parameter_sum',sum(r['weights']+r['biases'] for r in arch['backbone']['layers'])==arch['backbone']['parameters']==3274)
    check('no_future_information',len(arch['routing']['features'])==9 and all(not r['uses_future_exit_data'] for r in arch['routing']['features']))
    online=json.loads((root/'pipeline/fig02_online_pipeline.json').read_text(encoding='utf8'))
    check('online_label_and_future_isolation',all(not r['uses_labels'] and not r['uses_future_exit_information'] for r in online['steps']))
    original=json.loads((root/'validation/numeric_checks.json').read_text(encoding='utf8'))
    integrity=json.loads((root/'validation/frozen_input_integrity.json').read_text(encoding='utf8'))
    check('extraction_checks_all_passed',original['failed']==0 and all(r['passed'] for r in original['checks']))
    check('frozen_inputs_unchanged',integrity['all_passed'] and integrity['archive_files_checked']==4700 and integrity['history_files_checked']==1804)
    manuscript=read('validation/manuscript_consistency_checks.csv')
    check('current_draft_numeric_tables',all(r['status']!='CONFLICT' for r in manuscript if r['source_file'].endswith('.docx')))
    known_conflicts=[r for r in manuscript if r['status']=='CONFLICT']
    check('old_table_conflicts_preserved',len(known_conflicts)==2 and all('Table_1_Backbone.csv' in r['source_file'] for r in known_conflicts))
    manifest=json.loads((root/'validation/figures_manifest.json').read_text(encoding='utf8'))
    if args.require_seal:
        check('sealed_manifest_present',bool(manifest['files']))
        for name,record in manifest['files'].items():
            p=root/name
            check('sealed_file:'+name,p.is_file() and sha(p)==record['sha256'] and p.stat().st_size==record['bytes'])
        files={p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file()}
        check('all_package_files_sealed',files==set(manifest['files'])|{'validation/figures_manifest.json'})
        prov=read('validation/data_provenance.csv')
        check('all_package_files_have_provenance',files<={r['export_file'] for r in prov})
    failures=[r for r in checks if not r['passed']]
    report=dict(status='PASS' if not failures else 'FAIL',scope='Independent stdlib recomputation from exported CSV, not new experimental evidence',
                command=[sys.executable,*sys.argv],checks=checks,check_count=len(checks),failed=len(failures),
                numpy_or_original_runner_imported=False,new_experiments_executed=False)
    if args.report:
        args.report.parent.mkdir(parents=True,exist_ok=True)
        args.report.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print(json.dumps({k:report[k] for k in ('status','check_count','failed','new_experiments_executed')},ensure_ascii=False))
    for failure in failures:print(json.dumps(failure,ensure_ascii=False))
    return int(bool(failures))


if __name__=='__main__':
    raise SystemExit(main())
