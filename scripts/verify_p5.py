"""Verify repeated clean P5 four-way ablation artifacts and regenerate report."""
import argparse
import json
from pathlib import Path
import subprocess
import zipfile

import numpy as np
import pandas as pd

from ferc_tinyml.ablation import apply_terminal_decision
from ferc_tinyml.data import sha256, verify_file

VARIANTS=('B0','B1','B2','P')


def _verify_manifest(directory):
    manifest=json.loads((directory/'manifest.json').read_text())
    assert manifest['status']=='COMPLETED'
    for name,digest in manifest['artifacts'].items():
        verify_file(directory/name,digest)
    return manifest


def _load_run(directory):
    aggregate=_verify_manifest(directory)
    assert aggregate['working_tree_dirty'] is False
    assert aggregate['evaluated_split']=='model_select'
    assert aggregate['final_test_evaluated'] is False
    groups={}
    for variant in VARIANTS:
        group_dir=directory/variant
        manifest=_verify_manifest(group_dir)
        metrics=json.loads((group_dir/'metrics.json').read_text())
        frame=pd.read_parquet(group_dir/'predictions.parquet')
        assert manifest['status']=='COMPLETED' and manifest['working_tree_dirty'] is False
        assert manifest['final_test_evaluated'] is False
        assert manifest['seed']==aggregate['seed']
        assert metrics['sample_count']==len(frame)
        assert metrics['variant']==variant
        assert metrics['evaluated_split']=='model_select'
        assert metrics['route_threshold_role']=='model_select'
        assert metrics['final_test_evaluated'] is False
        assert metrics['test_data_used'] is False
        assert metrics['hardware_status']=='NOT_MEASURED'
        assert metrics['cost_profile_macs']==aggregate['cost_profile_macs']
        assert metrics['per_sample_backbone_macs_budget']==aggregate['per_sample_backbone_macs_budget']
        assert np.array_equal(frame['error'].to_numpy(),
                              (frame['prediction']!=frame['label']).to_numpy())
        expected_accepted=apply_terminal_decision(
            frame['uncertainty'].to_numpy(),metrics['terminal_mode'],
            metrics['terminal_threshold'])
        assert np.array_equal(frame['accepted'].to_numpy(),expected_accepted)
        assert metrics['null'] == (metrics['terminal_threshold'] is None)
        assert metrics['accepted_count']==int(expected_accepted.sum())
        if expected_accepted.any():
            assert np.isclose(metrics['selective_risk'],
                              frame.loc[expected_accepted,'error'].mean())
        else:
            assert metrics['selective_risk'] is None
        if variant in ('B2','P'):
            assert metrics['calibration_data_used'] is True
            assert metrics['calibration_role']=='cic_cal'
            assert metrics['calibration_result']['candidate_thresholds']==aggregate['config']['thresholds']
        else:
            assert metrics['calibration_data_used'] is False
            assert metrics['calibration_role'] is None
            assert metrics['calibration_result'] is None
        groups[variant]=(manifest,metrics,frame)
    return aggregate,groups


def _assert_fair(first):
    base=first['B0'][2]
    budget=first['B0'][1]['per_sample_backbone_macs_budget']
    cost_profile=first['B0'][1]['cost_profile_macs']
    for variant in VARIANTS:
        frame=first[variant][2]
        metrics=first[variant][1]
        assert frame['sample_id'].tolist()==base['sample_id'].tolist()
        assert frame['label'].tolist()==base['label'].tolist()
        assert frame['subject'].tolist()==base['subject'].tolist()
        assert metrics['per_sample_backbone_macs_budget']==budget
        assert metrics['cost_profile_macs']==cost_profile
    for left,right in (('B0','B2'),('B1','P')):
        a,b=first[left][2],first[right][2]
        for column in ('prediction','exit','uncertainty','stop_score',
                       'backbone_macs','gate_macs'):
            assert np.array_equal(a[column].to_numpy(),b[column].to_numpy(),
                                  equal_nan=column=='stop_score')
    assert first['B0'][2]['route_method'].unique().tolist()==['evidential_mass']
    assert first['B1'][2]['route_method'].unique().tolist()==['eefp']
    assert first['B2'][2]['route_method'].unique().tolist()==['evidential_mass']
    assert first['P'][2]['route_method'].unique().tolist()==['eefp']


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('first',type=Path)
    parser.add_argument('repeat',type=Path)
    parser.add_argument('--output',type=Path,default=Path('reports/p5_acceptance.json'))
    args=parser.parse_args()
    first=_load_run(args.first)
    repeat=_load_run(args.repeat)
    _assert_fair(first[1])
    a,b=first[0],repeat[0]
    assert a['commit']==b['commit'] and a['seed']==b['seed']
    assert a['parent_router_manifest_sha256']==b['parent_router_manifest_sha256']
    assert a['parent_backbone_manifest_sha256']==b['parent_backbone_manifest_sha256']
    with zipfile.ZipFile(args.first/'source_snapshot.zip') as za,zipfile.ZipFile(args.repeat/'source_snapshot.zip') as zb:
        assert {n:za.read(n) for n in za.namelist()}=={n:zb.read(n) for n in zb.namelist()}
    for variant in VARIANTS:
        ma,ga,fa=first[1][variant]
        mb,gb,fb=repeat[1][variant]
        assert ga==gb
        pd.testing.assert_frame_equal(fa,fb,check_like=False)
        assert ma['parent_router_manifest_sha256']==mb['parent_router_manifest_sha256']
    verification_commit=subprocess.check_output(
        ['git','rev-parse','HEAD'],text=True).strip()
    summary=dict(status='PASS_P5_MATCHED_ABLATION',code_commit=a['commit'],
        verification_commit=verification_commit,
        seed=a['seed'],repeated_outputs_exact=True,same_model_and_budget=True,
        same_model_select_ids=True,required_artifacts=True,
        final_test_evaluated=False,hardware_status='NOT_MEASURED',
        model_select_count=a['data_counts']['model_select'],
        cic_cal_count=a['data_counts']['cic_cal'],
        nonnull_cic_variants=[variant for variant in ('B2','P')
                              if not first[1][variant][1]['null']],
        null_cic_variants=[variant for variant in ('B2','P')
                           if first[1][variant][1]['null']],
        first_manifest_sha256=sha256(args.first/'manifest.json'),
        repeat_manifest_sha256=sha256(args.repeat/'manifest.json'),
        first_parent_router_sha256=a['parent_router_manifest_sha256'],
        first_parent_backbone_sha256=a['parent_backbone_manifest_sha256'],
        variants={variant:first[1][variant][1] for variant in VARIANTS})
    args.output.write_text(json.dumps(summary,indent=2))
    lines=['# P5 four-way matched ablation acceptance','',
        f"Experiment commit: `{a['commit']}`; verification commit: `{verification_commit}`.",
        f"Seed {a['seed']}; model-select development results.", '',
        '| Group | Route | Terminal | Accuracy | Acceptance | Empirical selective risk | Mean total MACs | Exits |',
        '|---|---|---|---:|---:|---:|---:|---|']
    descriptions={
        'B0':('TinyHAR-UQ-inspired evidence-mass proxy','mass heuristic'),
        'B1':('EEFP-related adaptation','mass heuristic'),
        'B2':('evidence-mass proxy','CIC-CP'),
        'P':('EEFP-related adaptation','CIC-CP')}
    for variant in VARIANTS:
        m=first[1][variant][1]
        risk='NULL' if m['selective_risk'] is None else f"{m['selective_risk']:.6f}"
        lines.append(f"| {variant} | {descriptions[variant][0]} | {descriptions[variant][1]} | "
            f"{m['overall_accuracy']:.6f} | {m['acceptance_rate']:.6f} | {risk} | "
            f"{m['mean_total_macs']:.2f} | {m['exit_counts']} |")
    null_variants=summary['null_cic_variants']
    nonnull_variants=summary['nonnull_cic_variants']
    lines += ['',
        'B0 and B1 use the fixed terminal mass threshold .4. B2 and P use their',
        f"separately calibrated CIC-CP thresholds on CIC-cal. NULL variants: {null_variants or 'none'}; "
        f"non-NULL variants: {nonnull_variants or 'none'}. A NULL policy rejects every",
        'model-select row and is never replaced with the heuristic threshold.','',
        'All groups share the frozen P2 INT8 weights, P3 router weights, subject split,',
        'cost profile and per-sample route budget. B0/B2 share the same',
        'route; B1/P share the same EEFP route. The B0 label is an inspired proxy, not',
        'original TinyHAR-UQ streaming-CP reproduction.','',
        'B0/B1 route thresholds were selected on model-select, so their development',
        'metrics are optimistic. B2/P calibrate on independent CIC-cal, but also share',
        'model-select route selection. These results are a plumbing/ablation gate, not',
        'final-test performance, statistical superiority, or a risk certificate.','',
        'Every variant contains metrics.json, predictions.parquet, config.yaml and a',
        'SHA256-indexed manifest. Two clean-tree runs reproduce metrics, rows and source',
        'snapshots exactly. Hardware latency, Flash, SRAM and energy remain NOT_MEASURED.',
        '', 'Regenerate with `python scripts/verify_p5.py <first-run> <repeat-run>`.']
    args.output.with_name('p5_results.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({key:summary[key] for key in
        ('status','code_commit','seed','repeated_outputs_exact',
         'verification_commit','same_model_and_budget','final_test_evaluated')},indent=2))


if __name__=='__main__':
    main()
