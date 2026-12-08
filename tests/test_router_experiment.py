import json
from pathlib import Path
import numpy as np
import pytest

from test_experiment import fixture_data
from ferc_tinyml.experiment import train_experiment
from ferc_tinyml.router_experiment import load_router_data, fit_router_experiment, load_router, choose_candidate


def test_router_loader_only_exposes_fit_and_select(tmp_path):
    fixture_data(tmp_path,100.)
    a=load_router_data(tmp_path)
    fixture_data(tmp_path,-999.)
    b=load_router_data(tmp_path)
    # In this fixture router-fit is intentionally varied; select remains invariant.
    np.testing.assert_array_equal(a['model_select'][0],b['model_select'][0])
    assert set(a)=={'router_fit','model_select','manifest','normalizer'}
    assert a['router_fit'][0].shape[0]==3


def test_constraint_never_relaxes_and_stable_ties():
    rows=[dict(threshold=.9,overall_accuracy=.95,mean_total_macs=101),
          dict(threshold=.5,overall_accuracy=.8,mean_total_macs=90),
          dict(threshold=.3,overall_accuracy=.8,mean_total_macs=80)]
    assert choose_candidate(rows,100)['threshold']==.3
    assert choose_candidate(rows,50) is None


def test_router_fit_frozen_parent_and_repeated_seed(tmp_path):
    prepared=tmp_path/'data'
    fixture_data(prepared)
    base=dict(prepared=str(prepared),results=str(tmp_path),channels=[8,16,24],classes=6,window=128,
              float_epochs=1,qat_epochs=1,batch_size=4,learning_rate=.003,qat_learning_rate=.0005,
              threads=1,backend='onednn',confidence_threshold=.8,mass_threshold=.4,budget_exit=1)
    train_experiment(base,42,'base')
    before=(tmp_path/'base'/'manifest.json').read_bytes()
    config=dict(results=str(tmp_path),top_k=3,hidden=8,epochs=2,learning_rate=.01,
                thresholds=[.1,.9],budget_exit=2,mean_cost_exit=1,accept_mass=.4,threads=1)
    a=fit_router_experiment(config,'base',42,'ra')
    b=fit_router_experiment(config,'base',42,'rb')
    assert a['parameters']==106 and a['final_test_evaluated'] is False
    assert a['offline_online_parity'] is True
    assert a['backbone_outputs_unchanged'] is True
    assert a['target_auroc']==b['target_auroc']
    assert a['candidates']==b['candidates']
    assert (tmp_path/'base'/'manifest.json').read_bytes()==before
    with np.load(tmp_path/'ra'/'select_routes.npz') as routes:
        assert 'stop_targets' in routes.files and 'eefp_stopscore_0' in routes.files
    router,manifest=load_router(tmp_path/'ra')
    assert manifest['status']=='COMPLETED'
    assert router.spec['top_k']==3
    with pytest.raises(FileExistsError):
        fit_router_experiment(config,'base',42,'ra')
