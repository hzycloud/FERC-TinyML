"""Replay P3 artifact checks and regenerate the development-only phase report."""
import argparse
import json
from pathlib import Path
import zipfile

import numpy as np
import torch

from ferc_tinyml.data import sha256, verify_file
from ferc_tinyml.routing import score_auc


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('first',type=Path)
    parser.add_argument('repeat',type=Path)
    parser.add_argument('--official',type=Path,default=Path('results/p3-official-clean.json'))
    parser.add_argument('--output',type=Path,default=Path('reports/p3_acceptance.json'))
    args=parser.parse_args()
    official=json.loads(args.official.read_text())
    assert official['status']=='PASS' and official['stop_targets_exact']
    assert official['original_mlp_optimizer_step'] and official['official_auroc_matches']
    runs=[]
    for directory in (args.first,args.repeat):
        manifest=json.loads((directory/'manifest.json').read_text())
        assert manifest['status']=='COMPLETED' and manifest['working_tree_dirty'] is False
        assert manifest['final_test_evaluated'] is False and manifest['calibration_data_used'] is False
        for name,digest in manifest['artifacts'].items():
            verify_file(directory/name,digest)
        parent=directory.parent/manifest['parent_id']
        verify_file(parent/'manifest.json',manifest['parent_manifest_sha256'])
        metrics=json.loads((directory/'metrics.json').read_text())
        assert metrics['backbone_outputs_unchanged'] and metrics['offline_online_parity']
        assert metrics['policies']['eefp'] is not None, 'P3 route gate not demonstrated: no feasible learned policy'
        with np.load(directory/'select_routes.npz') as arrays:
            for method,aucs in metrics['target_auroc'].items():
                for i,value in enumerate(aucs):
                    computed=score_auc(torch.from_numpy(arrays[f'{method}_stopscore_{i}']),
                                       torch.from_numpy(arrays['stop_targets'][:,i]))
                    assert computed==value
        for policy in metrics['policies'].values():
            if policy is not None:
                assert policy['mean_total_macs']<=metrics['mean_total_macs_limit']
        runs.append((manifest,metrics))
    a,b=(r[0] for r in runs)
    assert a['seed']==b['seed'] and a['commit']==b['commit'] and a['config']==b['config']
    assert a['parent_manifest_sha256']==b['parent_manifest_sha256']
    with zipfile.ZipFile(args.first/'source_snapshot.zip') as za,zipfile.ZipFile(args.repeat/'source_snapshot.zip') as zb:
        assert {n:za.read(n) for n in za.namelist()}=={n:zb.read(n) for n in zb.namelist()}
    for name in ('select_routes.npz','fit_targets_scores.npz'):
        with np.load(args.first/name) as za,np.load(args.repeat/name) as zb:
            assert za.files==zb.files and all(np.array_equal(za[n],zb[n]) for n in za.files)
    wa=torch.load(args.first/'router.pt',weights_only=True,map_location='cpu')['state_dict']
    wb=torch.load(args.repeat/'router.pt',weights_only=True,map_location='cpu')['state_dict']
    assert wa.keys()==wb.keys() and all(torch.equal(wa[k],wb[k]) for k in wa)
    assert (args.first/'epochs.jsonl').read_bytes()==(args.repeat/'epochs.jsonl').read_bytes()
    for key in ('candidates','target_auroc','correctness_auroc'):
        assert runs[0][1][key]==runs[1][1][key]
    summary=dict(status='PASS_P3_ROUTING_COMPONENT',code_commit=a['commit'],seed=a['seed'],
        same_seed_router_weights_exact=True,same_seed_losses_exact=True,same_seed_outputs_exact=True,
        all_candidate_metrics_exact=True,backbone_unchanged=True,official_audit=official,
        official_audit_sha256=sha256(args.official),final_test_evaluated=False,risk_certificate=False,
        runs=[dict(path=str(path),manifest_sha256=sha256(path/'manifest.json'),manifest=manifest)
              for path,(manifest,_) in zip((args.first,args.repeat),runs)],metrics=runs[0][1])
    args.output.write_text(json.dumps(summary,indent=2))
    m=runs[0][1]
    lines=['# P3 EEFP-related HAR router acceptance','',f"Code: `{a['commit']}`; seed {a['seed']}.",
        f"Frozen parent: `{a['parent_id']}`; {a['data_counts']['router_fit']} router-fit / "
        f"{a['data_counts']['model_select']} model-select windows.",
        'Two clean-tree runs reproduce weights, losses, all candidates, scores and trajectories exactly.',
        'Parent artifacts and backbone outputs remain unchanged; no calibration/test predictions.',
        f"Official scope: {official['scope']}; full upstream training NOT_RUN.",
        f"Adapter: {m['parameters']} FP32 parameters / {m['router_weight_bytes']} parameter bytes.",
        f"Shared mean analytic MAC ceiling: {m['mean_total_macs_limit']}, including learned linear gates.",'',
        '| Score | Chosen threshold | Accuracy | Acceptance | Empirical risk | Mean backbone + gate MACs | Host scoring us/sample |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for name,policy in m['policies'].items():
        if policy is None:
            lines.append(f'| {name} | NULL | — | — | — | — | — |')
            continue
        risk=f"{policy['selective_risk']:.6f}" if policy['selective_risk'] is not None else 'NULL'
        lines.append(f"| {name} | {policy['threshold']} | {policy['overall_accuracy']:.6f} | "
            f"{policy['acceptance_rate']:.6f} | {risk} | {policy['mean_total_macs']:.2f} | "
            f"{policy['host_scoring_ns_per_sample']/1000:.2f} |")
    lines += ['', '| Score | Stop-target AUROC exit 1 | Stop-target AUROC exit 2 |',
              '|---|---:|---:|']
    for name,values in m['target_auroc'].items():
        formatted=[f'{v:.6f}' if v is not None else 'NULL' for v in values]
        lines.append(f'| {name} | {formatted[0]} | {formatted[1]} |')
    comparisons=[(u,v) for u,v in zip(m['target_auroc']['eefp'],m['target_auroc']['max_probability'])
                 if u is not None and v is not None]
    auc_note=('The learned stop AUROC does not outperform max probability at either measured exit.'
              if comparisons and all(u<=v for u,v in comparisons)
              else 'Per-exit stop AUROCs differ; the table does not establish statistical superiority.')
    learned_risk=m['policies']['eefp']['selective_risk']
    risk_note=(f'Learned-route empirical selective risk: {learned_risk:.6f}; no risk certificate.'
               if learned_risk is not None else 'Learned-route empirical risk is NULL: no accepted cases.')
    lines += ['',auc_note,
        'No superiority conclusion follows from selected model-select accuracy; thresholds were selected on it.',
        'Stop-target AUROC and correctness AUROC are different; both raw score types/labels are archived.',
        risk_note,
        'Mass-based terminal acceptance is a heuristic. This is the runnable B1 routing component,',
        'not a completed original-streaming-CP B1 or the four-way P5 comparison.',
        'The per-sample cap is backbone-only; mean feasibility includes linear gate MACs but excludes nonlinear overhead.',
        'Scoring timing excludes base Dirichlet normalization; full host latency and per-gate timing are in JSON.',
        'Host FP32 router and host timing are not MCU deployment, SRAM/Flash or energy measurements.',
        'P4 next: frozen complete-route CIC-CP/H calibration and statistical validation.',
        '', 'Regenerate with `python scripts/verify_p3.py <first-run> <repeat-run>`.']
    args.output.with_name('p3_results.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k not in ('runs','metrics','official_audit')},indent=2))


if __name__=='__main__':
    main()
