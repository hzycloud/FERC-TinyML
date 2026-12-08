"""Verify the one-shot P6 five-seed final-test study without rerunning test."""
import argparse
import json
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

from ferc_tinyml.data import sha256, verify_file


def _verified_manifest(directory):
    manifest=json.loads((directory/'manifest.json').read_text())
    assert manifest['status']=='COMPLETED'
    for name,digest in manifest['artifacts'].items():
        verify_file(directory/name,digest)
    return manifest


def _assert_route_pairing(directory,variant_left,variant_right,risk_level):
    frames={name:pd.read_parquet(directory/'predictions.parquet')
            for name in (variant_left,variant_right)}
    for condition in frames[variant_left]['condition'].unique():
        left=frames[variant_left][(frames[variant_left]['condition']==condition)&
            np.isclose(frames[variant_left]['risk_level'],risk_level)]
        right=frames[variant_right][(frames[variant_right]['condition']==condition)&
            np.isclose(frames[variant_right]['risk_level'],risk_level)]
        assert left['sample_id'].tolist()==right['sample_id'].tolist()
        for column in ('prediction','exit','uncertainty','backbone_macs','gate_macs'):
            assert np.array_equal(left[column].to_numpy(),right[column].to_numpy(),
                                  equal_nan=column=='stop_score')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('study',type=Path)
    parser.add_argument('--output',type=Path,default=Path('reports/p6_acceptance.json'))
    args=parser.parse_args()
    manifest=_verified_manifest(args.study)
    assert manifest['working_tree_dirty'] is False
    assert set(manifest['datasets'])=={'uci_har','wisdm'}
    assert manifest['seeds']==[0,1,2,3,4]
    for dataset in manifest['datasets']:
        for seed in manifest['seeds']:
            root=args.study/dataset/f'seed-{seed}'
            p2=_verified_manifest(root/'p2')
            p3=_verified_manifest(root/'p3')
            evaluation=_verified_manifest(root/'evaluation')
            assert p2['seed']==seed and p3['seed']==seed and evaluation['seed']==seed
            assert evaluation['evaluated_split']=='test'
            assert evaluation['test_data_used'] is True
            assert evaluation['final_test_evaluated'] is True
            metrics=json.loads((root/'evaluation'/'metrics.json').read_text())
            assert metrics['test_read_after_frozen_calibration'] is True
            assert metrics['risk_levels']==[.1,.05]
            for risk_level in (.1,.05):
                assert metrics['evaluations'][str(risk_level)]['variants']['B2']['null'] is True
                assert metrics['evaluations'][str(risk_level)]['variants']['P']['null'] is True
                _assert_route_pairing(root/'evaluation','B0','B2',risk_level)
                _assert_route_pairing(root/'evaluation','B1','P',risk_level)
    seed_metrics=pd.read_csv(args.study/'seed_metrics.csv')
    summary=pd.read_csv(args.study/'summary.csv')
    robustness=pd.read_csv(args.study/'robustness.csv')
    effects=pd.read_csv(args.study/'paired_effects.csv')
    assert len(seed_metrics)==2*5*2*4
    assert len(summary)==2*2*4
    assert len(robustness)==2*5*2*2*4
    assert set(seed_metrics['dataset'])=={'uci_har','wisdm'}
    assert set(seed_metrics['seed'])=={0,1,2,3,4}
    assert set(seed_metrics['variant'])=={'B0','B1','B2','P'}
    assert set(summary['risk_level'])=={.1,.05}
    reports=Path('reports')
    figures=Path('figures')
    figure_paths=[figures/f'{name}.{suffix}' for name in
        ('risk_coverage','accuracy_cost','latency_memory','ablation')
        for suffix in ('svg','pdf','png')]
    assert all(path.exists() for path in figure_paths)
    for path in figure_paths:
        if path.suffix=='.svg':
            ET.parse(path)
    hashed=dict(
        study_manifest=sha256(args.study/'manifest.json'),
        seed_metrics=sha256(args.study/'seed_metrics.csv'),
        summary=sha256(args.study/'summary.csv'),
        robustness=sha256(args.study/'robustness.csv'),
        paired_effects=sha256(args.study/'paired_effects.csv'),
        report_summary=sha256(reports/'p6_summary.csv'),
        report_robustness=sha256(reports/'p6_robustness.csv'),
        report_effects=sha256(reports/'p6_paired_effects.csv'),
        report_seed_metrics=sha256(reports/'p6_seed_metrics.csv'),
        results_markdown=sha256(reports/'p6_results.md'),
        **{path.name:sha256(path) for path in figure_paths})
    verification_commit=subprocess.check_output(
        ['git','rev-parse','HEAD'],text=True).strip()
    verification_dirty=bool(subprocess.check_output(
        ['git','status','--porcelain'],text=True).strip())
    acceptance=dict(status='PASS_P6_FINAL_STUDY',
        experiment_commit=manifest['commit'],verification_commit=verification_commit,
        verification_working_tree_dirty=verification_dirty,
        study_path=str(args.study),datasets=manifest['datasets'],seeds=manifest['seeds'],
        seed_metric_rows=len(seed_metrics),summary_rows=len(summary),
        robustness_rows=len(robustness),effect_rows=len(effects),
        final_test_used=True,risk_protocols=[.10,.05],robustness=['noise_0.1','axis_drop_0'],
        hardware_status='NOT_MEASURED',hashes=hashed)
    args.output.write_text(json.dumps(acceptance,indent=2))
    print(json.dumps({key:acceptance[key] for key in
        ('status','experiment_commit','verification_commit','seed_metric_rows',
         'summary_rows','robustness_rows')},indent=2))


if __name__=='__main__':
    main()
