import json
import re

import numpy as np
import torch

from ferc_tinyml.experiment import train_experiment
from ferc_tinyml.firmware_export import _load_quantized, export_firmware
from ferc_tinyml.models import load_int8
from test_experiment import fixture_data


def make_p2(tmp_path):
    prepared=tmp_path/'data'; fixture_data(prepared)
    config=dict(prepared=str(prepared),results=str(tmp_path),channels=[8,16,24],
        classes=6,window=128,float_epochs=1,qat_epochs=1,batch_size=4,
        learning_rate=.003,qat_learning_rate=.0005,threads=1,backend='onednn',
        confidence_threshold=.8,mass_threshold=.4,budget_exit=1)
    train_experiment(config,42,'p2')
    return tmp_path/'p2'


def test_export_is_deterministic_and_has_integer_tensors(tmp_path):
    p2=make_p2(tmp_path)
    first=export_firmware(p2,tmp_path/'c1',golden_count=3)
    second=export_firmware(p2,tmp_path/'c2',golden_count=3)
    assert first['max_reference_error']<=3
    assert first['golden_count']==3
    assert first['tensor_bytes']>0
    for name in ('model_data.h','model_data.c','golden_data.h','golden_data.c','manifest.json'):
        assert (tmp_path/'c1'/name).exists()
        assert (tmp_path/'c1'/name).read_bytes()==(tmp_path/'c2'/name).read_bytes()
    with np.load(p2/'export'/'golden.npz') as golden:
        assert first['golden_input_shape']==[3,9,1,128]
        assert golden['inputs'].shape[1:]==(9,128)
    manifest=json.loads((tmp_path/'c1'/'manifest.json').read_text())
    assert manifest['source_revision']
    assert manifest['firmware_arithmetic']=='integer_only'
    assert manifest['float_ops']==[]
    assert manifest['golden_prediction_agreement']==1.
    header=(tmp_path/'c1'/'model_data.h').read_text()
    counts=[int(value) for value in re.findall(
        r'#define FERC_(?:STAGE|HEAD)\d_WEIGHT_COUNT (\d+)',header)]
    assert len(counts)==6
    assert sum(counts)==manifest['tensor_bytes']


def test_export_rejects_missing_parent(tmp_path):
    try:
        export_firmware(tmp_path/'missing',tmp_path/'out')
    except FileNotFoundError:
        pass
    else:
        raise AssertionError('missing P2 parent must fail')


def test_firmware_uses_the_same_sealed_int8_graphs_as_the_experiment(tmp_path):
    p2 = make_p2(tmp_path)
    reconstructed = _load_quantized(p2)
    sealed = load_int8(p2 / 'export')
    with np.load(p2 / 'export' / 'golden.npz') as golden:
        inputs = torch.from_numpy(golden['inputs'][:4])
    with torch.inference_mode():
        reconstructed_outputs = reconstructed(inputs)
        sealed_outputs = sealed(inputs)
    for reconstructed_output, sealed_output in zip(
            reconstructed_outputs, sealed_outputs):
        assert torch.equal(reconstructed_output, sealed_output)
