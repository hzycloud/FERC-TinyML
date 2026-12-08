import json

import pandas as pd
import pytest

from ferc_tinyml.p6_experiment import (evaluate_frozen_seed, load_test_data,
                                       recover_p6_study, run_p6_study,
                                       write_p6_reports)
from test_experiment import fixture_data
from test_p5_experiment import make_parents


def test_test_loader_returns_only_sealed_test_role(tmp_path):
    make_parents(tmp_path)
    manifest=json.loads((tmp_path/'base'/'manifest.json').read_text())
    data=load_test_data(tmp_path/'data',manifest['source_manifest'])
    assert set(data)=={'x','y','subject','ids','normalizer'}
    assert data['x'].shape==(2,9,128)
    assert data['y'].tolist()==[0,1]
    assert data['ids'].tolist()==['18','19']


def test_frozen_evaluation_uses_all_four_variants_and_robustness(tmp_path):
    make_parents(tmp_path)
    before=(tmp_path/'router'/'manifest.json').read_bytes()
    config=dict(results=str(tmp_path),risk=.10,delta=.05,
        thresholds=[0.,.99],terminal_mass=.4,threads=1,
        robustness=dict(noise_std=[.05],drop_channels=[0]))
    metrics=evaluate_frozen_seed(tmp_path/'data',tmp_path,42,config,
                                 p2_id='base',p3_id='router',output_id='eval')
    assert metrics['final_test_evaluated'] is True
    assert metrics['test_data_used'] is True
    assert set(metrics['variants'])=={'B0','B1','B2','P'}
    assert set(metrics['variants'])=={'B0','B1','B2','P'}
    assert set(metrics['robustness'])=={'noise_0.05','axis_drop_0'}
    assert metrics['variants']['B2']['null'] is True
    assert metrics['variants']['P']['null'] is True
    frame=pd.read_parquet(tmp_path/'eval'/'predictions.parquet')
    assert len(frame)==4*2*3
    for condition in ('reference','noise_0.05','axis_drop_0'):
        subset=frame[frame['condition']==condition]
        expected=subset[subset['variant']=='B0']['sample_id'].tolist()
        for variant in ('B1','B2','P'):
            assert subset[subset['variant']==variant]['sample_id'].tolist()==expected
    assert (frame.loc[frame['variant'].isin(['B2','P']),'accepted']==False).all()
    assert (tmp_path/'router'/'manifest.json').read_bytes()==before


def test_existing_evaluation_is_not_overwritten(tmp_path):
    make_parents(tmp_path)
    config=dict(results=str(tmp_path),risk=.10,delta=.05,
        thresholds=[0.,.99],terminal_mass=.4,threads=1,
        robustness=dict(noise_std=[],drop_channels=[]))
    evaluate_frozen_seed(tmp_path/'data',tmp_path,42,config,
                         p2_id='base',p3_id='router',output_id='eval')
    with pytest.raises(FileExistsError):
        evaluate_frozen_seed(tmp_path/'data',tmp_path,42,config,
                             p2_id='base',p3_id='router',output_id='eval')


def test_one_seed_study_writes_summary_and_seed_artifacts(tmp_path):
    fixture_data(tmp_path/'data')
    config=dict(
        output_root=str(tmp_path/'runs'),
        datasets={'fixture':str(tmp_path/'data')},
        training=dict(
            channels=[8,16,24],classes=6,window=128,float_epochs=1,
            qat_epochs=1,batch_size=4,learning_rate=.003,
            qat_learning_rate=.0005,threads=1,backend='onednn',
            confidence_threshold=.8,mass_threshold=.4,budget_exit=1),
        router=dict(top_k=3,hidden=8,epochs=2,learning_rate=.01,
                    thresholds=[.1,.9],budget_exit=2,mean_cost_exit=2,
                    accept_mass=.4,threads=1),
        thresholds=[0.,.99],terminal_mass=.4,delta=.05,
        risk_levels=[.10],robustness=dict(noise_std=[],drop_channels=[]),
        threads=1)
    result=run_p6_study(config,['fixture'],[0],'study')
    root=tmp_path/'runs'/'study'
    assert (root/'summary.csv').exists()
    assert (root/'seed_metrics.csv').exists()
    assert len(result['datasets']['fixture']['seed_metrics'])==4
    evaluation=root/'fixture'/'seed-0'/'evaluation'
    metrics=json.loads((evaluation/'metrics.json').read_text())
    assert metrics['final_test_evaluated'] is True
    assert metrics['test_data_used'] is True
    manifest_path=root/'manifest.json'
    manifest=json.loads(manifest_path.read_text())
    manifest['status']='FAILED'
    manifest['error']='synthetic aggregation failure'
    manifest_path.write_text(json.dumps(manifest))
    for name in ('summary.csv','seed_metrics.csv','robustness.csv',
                 'robustness_summary.csv','paired_effects.csv','seed_metrics.csv'):
        (root/name).unlink(missing_ok=True)
    recovered=recover_p6_study(config,['fixture'],[0],'study')
    assert recovered['status']=='COMPLETED'
    assert json.loads(manifest_path.read_text())['status']=='COMPLETED'
    config.update(reports=str(tmp_path/'reports'),figures=str(tmp_path/'figures'))
    generated=write_p6_reports(config,root)
    assert (tmp_path/'reports'/'p6_results.md').exists()
    assert (tmp_path/'figures'/'risk_coverage.svg').exists()
    assert (tmp_path/'figures'/'accuracy_cost.svg').exists()
    assert (tmp_path/'figures'/'latency_memory.svg').exists()
    assert (tmp_path/'figures'/'ablation.svg').exists()
    assert len(generated)>=9
