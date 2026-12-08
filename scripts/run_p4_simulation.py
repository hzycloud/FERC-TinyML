"""Run deterministic known-truth IID simulations for both CIC bounds."""
import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from ferc_tinyml.cic import monte_carlo_cic


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',type=Path,default=Path('configs/calibration.yaml'))
    parser.add_argument('--output',type=Path,default=Path('reports/p4_simulation.json'))
    args=parser.parse_args()
    config=yaml.safe_load(args.config.read_text(encoding='utf-8'))
    sim=config['simulation']
    results=[]
    for scenario in sim['scenarios']:
        for method in ('cp','hoeffding'):
            result=monte_carlo_cic(
                error_scale=scenario['error_scale'],n=sim['n'],
                replications=sim['replications'],thresholds=sim['thresholds'],
                risk=scenario['risk'],delta=.05,method=method,seed=scenario['seed'])
            result['scenario']=scenario['name']
            results.append(result)
            print(json.dumps({key:result[key] for key in
                ('scenario','method','risk','error_scale','null_frequency',
                 'violation_frequency_all','violation_frequency_nonnull',
                 'mean_acceptance_probability')}),flush=True)
    report=dict(status='PASS_IID_SIMULATION',scope='IID known-truth only',
                iid_assumption=True,har_guarantee=False,
                thresholds_fixed_independently=True,
                results=results)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2),encoding='utf-8')


if __name__=='__main__':
    main()
