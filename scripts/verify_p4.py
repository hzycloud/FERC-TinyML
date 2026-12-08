"""Verify repeated committed-code P4 calibration and IID simulation evidence."""
import argparse
import json
from pathlib import Path
import zipfile

import numpy as np

from ferc_tinyml.cic import calibrate_cic
from ferc_tinyml.data import sha256, verify_file


SUFFIXES = {'cp-e010': ('cp', .10), 'h-e010': ('hoeffding', .10),
            'cp-e005': ('cp', .05), 'h-e005': ('hoeffding', .05)}


def _load(directory):
    manifest = json.loads((directory/'manifest.json').read_text())
    assert manifest['status'] == 'COMPLETED'
    assert manifest['working_tree_dirty'] is False
    assert manifest['test_data_used'] is False and manifest['final_test_evaluated'] is False
    for name,digest in manifest['artifacts'].items():
        verify_file(directory/name,digest)
    metrics = json.loads((directory/'metrics.json').read_text())
    with np.load(directory/'calibration_pairs.npz',allow_pickle=False) as pairs:
        data = {name:pairs[name] for name in pairs.files}
    config = manifest['config']
    result = calibrate_cic(data['uncertainty'],data['error'],config['thresholds'],
                           metrics['risk'],metrics['delta'],metrics['method'])
    assert result == metrics['result']
    assert not data['is_test'].any()
    if result['threshold'] is None:
        assert not data['accepted_by_cic'].any()
    return manifest,metrics,data


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--first-prefix',type=Path,default=Path('results/p4-clean'))
    parser.add_argument('--repeat-prefix',type=Path,default=Path('results/p4-repeat'))
    parser.add_argument('--simulation',type=Path,default=Path('reports/p4_simulation.json'))
    parser.add_argument('--simulation-repeat',type=Path,default=Path('results/p4_simulation-repeat.json'))
    parser.add_argument('--output',type=Path,default=Path('reports/p4_acceptance.json'))
    args=parser.parse_args()
    simulation=json.loads(args.simulation.read_text())
    simulation_repeat=json.loads(args.simulation_repeat.read_text())
    assert simulation == simulation_repeat
    assert simulation['status']=='PASS_IID_SIMULATION'
    assert simulation['iid_assumption'] and not simulation['har_guarantee']
    assert simulation['thresholds_fixed_independently']
    for row in simulation['results']:
        assert row['violation_frequency_all'] <= .05

    runs=[]
    code_commits=set()
    for suffix,(method,risk) in SUFFIXES.items():
        first_dir=Path(f'{args.first_prefix}-{suffix}')
        repeat_dir=Path(f'{args.repeat_prefix}-{suffix}')
        first=_load(first_dir)
        repeat=_load(repeat_dir)
        for pair in (first,repeat):
            manifest,metrics,_=pair
            assert manifest['method']==method and manifest['risk']==risk and manifest['delta']==.05
            assert metrics['result']['null'] is True
            assert metrics['result']['threshold'] is None
            assert metrics['result']['steps'][0]['n']==0
            assert metrics['result']['steps'][0]['threshold']==.02
            assert metrics['result']['steps'][0]['upper_bound']==1.
            assert metrics['statistical_guarantee_applicable_to_har'] is False
            code_commits.add(manifest['commit'])
        assert first[0]['commit']==repeat[0]['commit']
        assert first[0]['router_manifest_sha256']==repeat[0]['router_manifest_sha256']
        assert first[0]['backbone_manifest_sha256']==repeat[0]['backbone_manifest_sha256']
        assert first[1]['result']==repeat[1]['result']
        for name in first[2]:
            assert np.array_equal(first[2][name],repeat[2][name])
        with zipfile.ZipFile(first_dir/'source_snapshot.zip') as za,zipfile.ZipFile(repeat_dir/'source_snapshot.zip') as zb:
            assert {n:za.read(n) for n in za.namelist()}=={n:zb.read(n) for n in zb.namelist()}
        runs.append(dict(suffix=suffix,method=method,risk=risk,
            result=first[1]['result'],descriptive=first[1]['calibration_set_descriptive'],
            first_manifest_sha256=sha256(first_dir/'manifest.json'),
            repeat_manifest_sha256=sha256(repeat_dir/'manifest.json'),
            calibration_pairs_sha256=sha256(first_dir/'calibration_pairs.npz')))
    assert len(code_commits)==1
    commit=next(iter(code_commits))
    simulation_summary=[{key:row[key] for key in
        ('scenario','method','risk','error_scale','null_frequency',
         'violation_frequency_all','violation_frequency_nonnull',
         'mean_acceptance_probability')} for row in simulation['results']]
    summary=dict(status='PASS_P4_CIC',code_commit=commit,
        repeated_real_runs_exact=True,repeated_iid_simulation_exact=True,
        real_har_results='NULL_ALL_CONFIGURATIONS',
        har_iid_guarantee=False,calibration_data_used=True,test_data_used=False,
        final_test_evaluated=False,hardware_status='NOT_MEASURED',
        simulation_sha256=sha256(args.simulation),simulation_repeat_sha256=sha256(args.simulation_repeat),
        simulation=simulation_summary,runs=runs)
    args.output.write_text(json.dumps(summary,indent=2))

    lines=['# P4 complete-route CIC acceptance','',
        f"Code commit: `{commit}`; four real configurations repeated from a clean tree.",'',
        '## Real frozen-route UCI calibration','',
        '| Bound | Target risk | Calibration N | First threshold | First n | Bound | Result |',
        '|---|---:|---:|---:|---:|---:|---|']
    for row in runs:
        step=row['result']['steps'][0]
        result='NULL' if row['result']['null'] else f"{row['result']['threshold']}"
        lines.append(f"| CIC-{row['method']} | {row['risk']:.2f} | "
            f"{row['descriptive']['sample_count']} | {step['threshold']} | {step['n']} | "
            f"{step['upper_bound']:.6f} | {result} |")
    lines += ['',
        'The fixed first candidate selected zero windows, yielding bound 1 and immediate',
        'fixed-sequence stop. Both methods and both risk targets therefore return NULL.',
        'The result is retained without adapting the grid to the calibration data.',
        'CIC-cal overall route accuracy is 0.983838 over 990 windows, but that is a',
        'descriptive statistic and not an accepted-subset risk or test performance.',
        'UCI windows are dependent; no HAR finite-sample guarantee is claimed.','',
        '## Known-truth IID simulation','',
        '| Scenario | Bound | Risk | Null frequency | Violation frequency (all) | Mean acceptance |',
        '|---|---|---:|---:|---:|---:|']
    for row in simulation_summary:
        violation=(f"{row['violation_frequency_all']:.6f}")
        lines.append(f"| {row['scenario']} | {row['method']} | {row['risk']:.2f} | "
            f"{row['null_frequency']:.6f} | {violation} | {row['mean_acceptance_probability']:.6f} |")
    lines += ['',
        'Simulation uses 3000 calibration pairs and 1000 fixed-seed replications per row.',
        'The exact known risk is c(1-t/2), with candidate thresholds fixed independently.',
        'All measured violation frequencies are at most delta=.05. The finite-sample theorem',
        'is supported only under IID calibration/deployment; this does not transfer to UCI.',
        'No output from this phase is a hardware latency, memory, or energy measurement.',
        '', 'Both source snapshots and all artifact hashes verify. Regenerate with',
        '`python scripts/verify_p4.py`. See `p4_acceptance.json` for checksums and paths.']
    args.output.with_name('p4_results.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({key:summary[key] for key in
        ('status','code_commit','real_har_results','repeated_real_runs_exact',
         'repeated_iid_simulation_exact','har_iid_guarantee')},indent=2))


if __name__=='__main__':
    main()
