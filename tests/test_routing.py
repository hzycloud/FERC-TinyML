import torch
import pytest

from ferc_tinyml.routing import stop_targets, history_features, FailureRouter, score_auc, route_failure
from ferc_tinyml.models import TinyMultiExit, evidence_stats


def test_stop_target_all_patterns_and_all_wrong():
    correct = torch.tensor([[False,False,False], [False,True,False],
                            [True,False,True], [False,False,True], [True,True,True]])
    y = torch.zeros(5,dtype=torch.long)
    outputs = [torch.stack([c.float(),(~c).float()],1) for c in correct.T]
    targets = stop_targets(outputs,y)
    assert targets.tolist() == [[1,1,1], [0,1,1], [1,0,1], [0,0,1], [1,1,1]]


def test_history_features_use_current_indices_on_past_only():
    past = torch.tensor([[.1,.2,.7]])
    current = torch.tensor([[.7,.2,.1]])
    features = history_features([past,current],top_k=2)
    torch.testing.assert_close(features,torch.tensor([[.1,.2,.7,.2]]))
    router = FailureRouter(classes=6,top_k=3,hidden=8)
    assert sum(p.numel() for p in router.parameters()) == 106


def test_auc_ties_and_single_class_null():
    assert score_auc(torch.tensor([.2,.2,.8,.8]),torch.tensor([0,1,0,1])) == .5
    assert score_auc(torch.tensor([.2,.8]),torch.tensor([0,1])) == 1.
    assert score_auc(torch.tensor([.2,.8]),torch.tensor([1,1])) is None


def test_router_cannot_compute_future_exit():
    torch.manual_seed(1)
    model = TinyMultiExit().eval()
    router = FailureRouter().eval()
    x = torch.randn(1,9,128)
    calls=[]
    handle = model.stages[1].register_forward_hook(lambda *a:calls.append('future'))
    result = route_failure(model,router,x,'eefp',threshold=0.,budget=model.cost_profile()[-1])
    handle.remove()
    assert result['exit'] == 0 and calls == []
    torch.testing.assert_close(result['evidence'],model(x)[0])
    assert result['uncertainty'] == float(evidence_stats(result['evidence'])['mass'].item())
    assert result['gate_macs'] == 32


def test_budget_forces_exit_without_future_or_final_gate():
    model,router = TinyMultiExit().eval(),FailureRouter().eval()
    x=torch.randn(1,9,128)
    result=route_failure(model,router,x,'eefp',threshold=1.,budget=model.cost_profile()[0])
    assert result['exit']==0
    assert result['gate_calls']==1
    result=route_failure(model,router,x,'eefp',threshold=1.,budget=model.cost_profile()[-1])
    assert result['exit']==2 and result['gate_calls']==2
    with pytest.raises(ValueError,match='budget'):
        route_failure(model,router,x,'eefp',threshold=.5,budget=1)
