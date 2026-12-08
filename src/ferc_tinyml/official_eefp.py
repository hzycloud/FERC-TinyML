"""Execute isolated original EEFP definitions, verified against frozen source ZIP.

Avoid importing the upstream accelerator/ImageNet/Slurm dependency stack. No
function bodies are rewritten; this is not a full upstream experiment replay.
"""
import ast
from abc import ABC, abstractmethod
import importlib.util
import itertools
import json
from pathlib import Path
from typing import List, Optional
import zipfile

import numpy as np
import torch

from .data import sha256, verify_file
from .routing import score_auc, stop_targets


def run_official_smoke(source, archive):
    from sklearn.metrics import auc, roc_curve
    import sklearn
    source,archive=Path(source),Path(archive)
    if not source.is_dir() or not archive.is_file():
        raise FileNotFoundError('Official source directory and frozen source ZIP are required')
    root=Path(__file__).resolve().parents[2]
    manifest=json.loads((root/'reports/source_manifest.json').read_text())
    record=next(r for r in manifest['sources'] if r['file'].endswith('eefp.zip'))
    verify_file(archive,record['sha256'])
    names=['eval.py','architectures/early_exits/meta_exits/confidence_modules.py','LICENSE']
    with zipfile.ZipFile(archive) as z:
        prefix=z.namelist()[0].split('/')[0]+'/'
        for name in names:
            if (source/name).read_bytes()!=z.read(prefix+name):
                raise ValueError(f'Official source modified: {name}')
    definitions={'meta_head_loss','meta_pl_head_loss','compute_meta_losses',
                 'MultiExitPerformanceScore','exit_share_averaging','auroc_on_exit_decision',
                 'ComputeSavingAUROCScore'}
    parsed=ast.parse((source/'eval.py').read_text())
    selected=[node for node in parsed.body if isinstance(node,(ast.FunctionDef,ast.ClassDef))
              and node.name in definitions]
    if {node.name for node in selected}!=definitions:
        raise ValueError('Official definition set differs from audited revision')
    ns=dict(torch=torch,np=np,List=List,Optional=Optional,ABC=ABC,abstractmethod=abstractmethod,
            auc=auc,roc_curve=roc_curve)
    exec(compile(ast.Module(body=selected,type_ignores=[]),str(source/'eval.py'),'exec'),ns)
    patterns=torch.tensor(list(itertools.product([False,True],repeat=3)))
    labels=torch.zeros(8,dtype=torch.long)
    outputs=[torch.stack([c.float(),(~c).float()],dim=1) for c in patterns.T]
    logits=[torch.zeros(8,requires_grad=True) for _ in range(3)]
    official=ns['compute_meta_losses'](torch.nn.BCEWithLogitsLoss(),list(zip(outputs,logits)),labels,True)
    torch.stack(official).sum().backward()
    recovered=torch.stack([.5-v.grad*8 for v in logits],dim=1)
    expected=stop_targets(outputs,labels)
    torch.testing.assert_close(recovered,expected,rtol=0,atol=0)
    confidence=torch.tensor([.1,.2,.3,.4,.4,.6,.8,.9])
    for i in range(2):
        actual=ns['ComputeSavingAUROCScore']().compute(outputs,labels,
            torch.full((8,),i,dtype=torch.long),[confidence]*3,[1,2,3])
        if abs(float(actual)-score_auc(confidence,expected[:,i]))>1e-7:
            raise AssertionError('Official AUROC differs from adaptation metric')
    mixed=ns['ComputeSavingAUROCScore']().compute(outputs,labels,torch.arange(8)%3,None,[1,2,3])
    assert np.isnan(float(mixed)), 'Official mixed-exit metric behavior changed'
    file=source/names[1]
    spec=importlib.util.spec_from_file_location('official_eefp_confidence_modules',file)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with torch.random.fork_rng():
        torch.manual_seed(42)
        model=module.EEFlattenMLP(K=3,H=1,hidden_dim=8,depth=2,dropout=None)
        before=[p.detach().clone() for p in model.parameters()]
        optimizer=torch.optim.Adam(model.parameters(),lr=.01)
        optimizer.zero_grad()
        prediction=model(torch.rand(8,3,1)).squeeze(1)
        loss=torch.nn.functional.binary_cross_entropy_with_logits(prediction,expected[:,0])
        loss.backward()
        optimizer.step()
        changed=any(not torch.equal(a,b) for a,b in zip(before,model.parameters()))
        assert changed and torch.isfinite(loss)
    return dict(status='PASS',scope='isolated_unmodified_official_key_functions',
        official_commit=manifest['eefp_commit'],archive_sha256=sha256(archive),
        source_hashes={n:sha256(source/n) for n in names},license='MIT',
        definitions=sorted(definitions),stop_patterns=8,stop_targets_exact=True,
        official_auroc_matches=True,original_mlp_optimizer_step=changed,
        original_mlp_loss=float(loss.detach()),official_mixed_exit_auroc='NaN by original design',
        torch=torch.__version__,sklearn=sklearn.__version__,
        full_upstream_training='NOT_RUN',hardware='NOT_MEASURED')
