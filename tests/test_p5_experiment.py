from pathlib import Path
import json

import pandas as pd
import pytest

from ferc_tinyml.experiment import train_experiment
from ferc_tinyml.p5_experiment import run_ablation
from ferc_tinyml.router_experiment import fit_router_experiment
from test_experiment import fixture_data


def make_parents(root):
    prepared = root/'data'
    fixture_data(prepared)
    base = dict(
        prepared=str(prepared), results=str(root), channels=[8,16,24],
        classes=6, window=128, float_epochs=1, qat_epochs=1, batch_size=4,
        learning_rate=.003, qat_learning_rate=.0005, threads=1,
        backend='onednn', confidence_threshold=.8, mass_threshold=.4,
        budget_exit=1)
    train_experiment(base,42,'base')
    router = dict(
        results=str(root), top_k=3, hidden=8, epochs=2, learning_rate=.01,
        thresholds=[.1,.9], budget_exit=2, mean_cost_exit=2,
        accept_mass=.4, threads=1)
    fit_router_experiment(router,'base',42,'router')


def test_four_variants_share_inputs_and_have_required_artifacts(tmp_path):
    make_parents(tmp_path)
    config = dict(results=str(tmp_path), risk=.10, delta=.05,
                  thresholds=[0.,.99], terminal_mass=.4, threads=1)
    first = run_ablation(config,42,'router','ablation-a')
    second = run_ablation(config,42,'router','ablation-b')
    assert set(first)=={'B0','B1','B2','P'}
    frames={}
    for name in ('B0','B1','B2','P'):
        directory=tmp_path/'ablation-a'/name
        for required in ('metrics.json','predictions.parquet','config.yaml','manifest.json'):
            assert (directory/required).exists()
        frames[name]=pd.read_parquet(directory/'predictions.parquet')
        manifest=json.loads((directory/'manifest.json').read_text())
        metrics=json.loads((directory/'metrics.json').read_text())
        assert manifest['status']=='COMPLETED'
        assert manifest['seed']==42 and manifest['final_test_evaluated'] is False
        assert metrics['sample_count']==4
        assert metrics['final_test_evaluated'] is False
        assert metrics['test_data_used'] is False
        assert metrics['route_threshold_role']=='model_select'
        assert metrics['cost_profile_macs']==first['B0']['cost_profile_macs']
        assert metrics['per_sample_backbone_macs_budget']==first['B0']['per_sample_backbone_macs_budget']
        assert len(frames[name])==4
    reference=frames['B0']['sample_id'].tolist()
    assert all(frame['sample_id'].tolist()==reference for frame in frames.values())
    assert frames['B0']['route_method'].unique().tolist()==['evidential_mass']
    assert frames['B1']['route_method'].unique().tolist()==['eefp']
    assert frames['B2']['route_method'].unique().tolist()==['evidential_mass']
    assert frames['P']['route_method'].unique().tolist()==['eefp']
    assert frames['B0']['terminal_mode'].unique().tolist()==['mass_heuristic']
    assert frames['B2']['terminal_mode'].unique().tolist()==['cic']
    assert not frames['B2']['accepted'].any()
    assert not frames['P']['accepted'].any()
    assert first==second
    aggregate=json.loads((tmp_path/'ablation-a'/'manifest.json').read_text())
    assert isinstance(aggregate['working_tree_dirty'], bool)
    assert aggregate['data_counts']=={'model_select':4,'cic_cal':3}
    assert aggregate['cost_profile_macs']==first['B0']['cost_profile_macs']
    assert aggregate['route_threshold_role']=='model_select'
    assert aggregate['calibration_role']=='cic_cal'
    assert 'source_snapshot.zip' in aggregate['artifacts']
    with pytest.raises(FileExistsError):
        run_ablation(config,42,'router','ablation-a')


def test_changed_parent_is_rejected_before_new_run(tmp_path):
    make_parents(tmp_path)
    with (tmp_path/'router'/'router.pt').open('ab') as output:
        output.write(b'changed')
    with pytest.raises(ValueError,match='SHA256'):
        run_ablation(dict(results=str(tmp_path),risk=.1,delta=.05,
                          thresholds=[0.,.99],terminal_mass=.4,threads=1),
                     42,'router','bad-output')
    assert not (tmp_path/'bad-output').exists()


def test_existing_output_and_non_cp_terminal_method_are_rejected(tmp_path):
    make_parents(tmp_path)
    output=tmp_path/'existing'
    output.mkdir()
    base=dict(results=str(tmp_path),risk=.1,delta=.05,
              thresholds=[0.,.99],terminal_mass=.4,threads=1)
    with pytest.raises(FileExistsError):
        run_ablation(base,42,'router','existing')
    with pytest.raises(ValueError,match='CIC-CP'):
        run_ablation(dict(base,cic_method='hoeffding'),42,'router','bad-method')
    assert not (tmp_path/'bad-method').exists()
