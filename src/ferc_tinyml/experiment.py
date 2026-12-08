"""P2 real training/QAT, with held-out test and risk-calibration data sealed."""
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import random
import re
import subprocess
import sys
import time
import zipfile

import numpy as np
import torch
from torch.ao import quantization as tq
import yaml

from .data import sha256, verify_file
from .models import (TinyMultiExit, evidence_stats, evidential_loss,
                     prepare_qat_model, convert_int8, export_int8, load_int8, route_one)


def load_development(directory):
    """Only return train/select tensors; loading an archive is not fitting on it."""
    directory = Path(directory)
    manifest = json.loads((directory / 'manifest.json').read_text(encoding='utf-8'))
    verify_file(directory / 'windows.npz', manifest['artifact_sha256'])
    result = {'manifest': manifest}
    with np.load(directory / 'windows.npz', allow_pickle=False) as data:
        roles, subjects = data['role'], data['subject']
        observed_roles = set(roles)
        allowed_roles = {
            frozenset({'train', 'router_fit', 'model_select', 'cic_cal', 'test'}),
            frozenset({'train', 'router_fit', 'pilot', 'model_select',
                       'cp_cal', 'cic_cal', 'test'}),
        }
        if frozenset(observed_roles) not in allowed_roles:
            raise ValueError('Expected a supported five- or seven-role data set')
        for role, cohort in manifest['subject_split'].items():
            if set(subjects[roles == role].tolist()) != set(cohort):
                raise ValueError('Subject manifest disagrees with data')
        for subject in np.unique(subjects):
            if len(set(roles[subjects == subject].tolist())) != 1:
                raise ValueError('Subject leakage')
        mean, scale = data['mean'], data['scale']
        if not np.isfinite(mean).all() or not np.isfinite(scale).all() or np.any(scale <= 0):
            raise ValueError('Invalid normalization parameters')
        result['normalizer'] = dict(mean=mean.reshape(-1).tolist(), scale=scale.reshape(-1).tolist(),
                                    fit_split='train')
        for role in ('train', 'model_select'):
            mask = roles == role
            x = ((data['x'][mask] - mean) / scale).astype(np.float32)
            y = data['y'][mask].astype(np.int64)
            if not len(y) or not np.isfinite(x).all():
                raise ValueError(f'Invalid {role} data')
            result[role] = (torch.from_numpy(x), torch.from_numpy(y))
    return result


@torch.inference_mode()
def predictions(model, x, batch_size):
    model.eval()
    collected = [[] for _ in range(3)]
    for batch in x.split(batch_size):
        for i, evidence in enumerate(model(batch)):
            collected[i].append(evidence)
    return [torch.cat(parts) for parts in collected]


def exit_metrics(outputs, y):
    return [dict(accuracy=float((e.argmax(1) == y).float().mean()),
                 mean_evidential_mass=float(evidence_stats(e)['mass'].mean())) for e in outputs]


def parity_metrics(a, b):
    return [dict(prediction_agreement=float((u.argmax(1) == v.argmax(1)).float().mean()),
                 evidence_max_abs_error=float((u-v).abs().max()),
                 probability_max_abs_error=float((evidence_stats(u)['probabilities'] -
                                                  evidence_stats(v)['probabilities']).abs().max()),
                 evidence_mean_abs_error=float((u-v).abs().mean())) for u, v in zip(a, b)]


def _train_epochs(model, x, y, epochs, lr, batch_size, seed, phase, history, path):
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x, y),
        batch_size=batch_size, shuffle=True, num_workers=0,
        generator=torch.Generator().manual_seed(seed))
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    for epoch in range(epochs):
        model.train()
        total = 0.
        started = time.perf_counter()
        for batch_x, batch_y in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = torch.stack([evidential_loss(e, batch_y) for e in model(batch_x)]).mean()
            if not torch.isfinite(loss):
                raise ValueError('Non-finite training loss')
            loss.backward()
            optimizer.step()
            total += loss.item() * len(batch_y)
        record = dict(phase=phase, epoch=epoch+1, train_loss=total/len(y),
                      seconds=time.perf_counter()-started)
        history.append(record)
        with path.open('a', encoding='utf-8') as out:
            out.write(json.dumps(record) + '\n')
        print(json.dumps(record), flush=True)


@torch.inference_mode()
def _policy_metrics(model, x, y, config):
    result = {}
    costs = model.cost_profile()
    for policy in ('full', 'confidence', 'budget'):
        entries, timings = [], []
        kwargs = dict(confidence=config['confidence_threshold'], mass=config['mass_threshold'],
                      budget=costs[config['budget_exit']])
        # Warm up host kernels; no observer exists in this actual INT8 model.
        route_one(model, x[:1], policy, **kwargs)
        for sample, label in zip(x, y):
            start = time.perf_counter_ns()
            row = route_one(model, sample[None], policy, **kwargs)
            timings.append((time.perf_counter_ns()-start)/1e6)
            entries.append((row['exit'], row['macs'], row['accepted'], row['prediction'] == int(label)))
        exits, macs, accepted, correct = np.array(entries).T
        accepted = accepted.astype(bool)
        result[policy] = dict(overall_accuracy=float(correct.mean()),
            acceptance_rate=float(accepted.mean()),
            selective_risk=float(1-correct[accepted].mean()) if accepted.any() else None,
            exit_counts=np.bincount(exits.astype(int), minlength=3).tolist(),
            mean_macs=float(macs.mean()), host_latency_ms=dict(mean=float(np.mean(timings)),
                p50=float(np.quantile(timings,.5)), p95=float(np.quantile(timings,.95))),
            latency_scope='CPU single-sample wall time including Python controller; not MCU',
            risk_certificate=False)
    return result


def train_experiment(config, seed, run_id=None):
    if run_id is None:
        run_id = 'p2-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ') + f'-s{seed}'
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,100}', run_id):
        raise ValueError('Invalid run ID')
    for name in ('float_epochs', 'qat_epochs', 'batch_size', 'threads'):
        if not isinstance(config[name], int) or isinstance(config[name], bool) or config[name] < 1:
            raise ValueError(f'{name} must be a positive integer')
    if config['backend'] not in torch.backends.quantized.supported_engines:
        raise ValueError('Configured INT8 backend unavailable')
    if (not isinstance(config['classes'], int) or isinstance(config['classes'], bool)
            or config['classes'] < 2 or config['window'] != 128
            or config['budget_exit'] not in (0, 1, 2)):
        raise ValueError('Require >=2 classes, 128 samples and a valid budget exit')
    for name in ('learning_rate', 'qat_learning_rate'):
        if not np.isfinite(config[name]) or config[name] <= 0:
            raise ValueError('Learning rates must be finite and positive')
    for name in ('confidence_threshold', 'mass_threshold'):
        if not 0 <= config[name] <= 1:
            raise ValueError('Thresholds must be in [0,1]')
    out = Path(config['results']) / run_id
    if out.exists():
        raise FileExistsError(out)
    development = load_development(config['prepared'])
    x, y = development['train']
    select_x, select_y = development['model_select']
    if x.shape[2] != 128 or not ((y >= 0) & (y < config['classes'])).all():
        raise ValueError('Invalid training dimensions/labels')
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(config['threads'])
    torch.use_deterministic_algorithms(True)
    model = TinyMultiExit(in_channels=x.shape[1], channels=config['channels'],
                          classes=config['classes'], window=config['window'])
    out.mkdir(parents=True, exist_ok=False)
    (out / 'config.yaml').write_text(yaml.safe_dump(dict(config, seed=seed, run_id=run_id)), encoding='utf-8')
    root = Path(__file__).resolve().parents[2]
    source_files = sorted((root / 'src' / 'ferc_tinyml').rglob('*.py'))
    source_files += [root / name for name in ('pyproject.toml', 'requirements.lock', 'AGENTS.md')]
    with zipfile.ZipFile(out / 'source_snapshot.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
        for path in source_files:
            archive.writestr(str(path.relative_to(root)).replace('\\', '/'), path.read_bytes())
    revision = subprocess.check_output(['git','rev-parse','HEAD'], text=True).strip()
    dirty = bool(subprocess.check_output(['git','status','--porcelain'], text=True).strip())
    manifest = dict(status='RUNNING', run_id=run_id, seed=seed, commit=revision,
        working_tree_dirty=dirty, command=sys.argv, config=config,
        source_manifest=development['manifest'], python=platform.python_version(),
        torch=torch.__version__, numpy=np.__version__, backend=config['backend'],
        host=platform.platform(), threads=config['threads'],
        evaluated_split='model_select', final_test_evaluated=False,
        calibration_data_used=False, artifacts={},
        source_snapshot_sha256=sha256(out / 'source_snapshot.zip'))
    manifest_path = out / 'manifest.json'
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    try:
        history = []
        _train_epochs(model, x, y, config['float_epochs'], config['learning_rate'],
                      config['batch_size'], seed, 'fp32', history, out/'epochs.jsonl')
        fp_outputs = predictions(model, select_x, config['batch_size'])
        torch.save(dict(spec=model.spec, state_dict=model.state_dict()), out/'fp32.pt')
        qat = prepare_qat_model(model, config['backend'])
        _train_epochs(qat, x, y, config['qat_epochs'], config['qat_learning_rate'],
                      config['batch_size'], seed+1, 'qat', history, out/'epochs.jsonl')
        qat.apply(tq.disable_observer)
        qat.eval()
        qat_outputs = predictions(qat, select_x, config['batch_size'])
        torch.save(dict(spec=qat.spec, state_dict=qat.state_dict()), out/'qat.pt')
        quant = convert_int8(qat)
        int_outputs = predictions(quant, select_x, config['batch_size'])
        export = export_int8(quant, out/'export', select_x[:min(16,len(select_x))],
                             normalization=development['normalizer'])
        restored = load_int8(out/'export')
        restored_outputs = predictions(restored, select_x, config['batch_size'])
        exact = all(torch.equal(a,b) for a,b in zip(int_outputs, restored_outputs))
        if not exact:
            raise ValueError('INT8 export/reload mismatch')
        policies = _policy_metrics(restored, select_x, select_y, config)
        quant_weight_bytes = sum(int(np.prod(layer['weight_shape'])) for layer in export['layers'].values())
        metrics = dict(stage='P2_DEVELOPMENT_ONLY', model='TinyHAR-UQ-inspired reconstruction',
            evaluated_split='model_select', final_test_evaluated=False, calibration_data_used=False,
            per_exit=dict(fp32=exit_metrics(fp_outputs,select_y), qat=exit_metrics(qat_outputs,select_y),
                          int8=exit_metrics(int_outputs,select_y)),
            fp32_int8_difference=parity_metrics(fp_outputs,int_outputs),
            qat_int8_parity=parity_metrics(qat_outputs,int_outputs),
            export_parity=dict(exact=exact, compared_samples=len(select_y), exits=3),
            policies=policies, parameters=sum(p.numel() for p in model.parameters()),
            visited_exit_macs=model.cost_profile(), quantized_weight_bytes=quant_weight_bytes,
            host_export_bytes=sum((out/'export'/name).stat().st_size for name in export['artifacts']),
            hardware=dict(status='NOT_MEASURED', flash_bytes=None, sram_bytes=None, energy_j=None),
            integer_scope='Actual qint8 weights/quint8 activations; float normalization, biases/scoring; host backend',
            formal_risk_guarantee=False)
        np.savez_compressed(out/'select_outputs.npz', labels=select_y.numpy(),
            **{f'{name}_{i}': e.numpy() for name, outputs in
               [('fp32',fp_outputs),('qat',qat_outputs),('int8',int_outputs)] for i,e in enumerate(outputs)})
        (out/'metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
        manifest['status'] = 'COMPLETED'
        manifest['artifacts'] = {str(path.relative_to(out)).replace('\\','/'): sha256(path)
            for path in out.rglob('*') if path.is_file() and path != manifest_path}
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
        return metrics
    except Exception as error:
        manifest.update(status='FAILED', error=repr(error))
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
        raise
