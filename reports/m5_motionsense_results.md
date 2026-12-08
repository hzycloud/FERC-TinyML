# M5 MotionSense five-seed confirmation

## Status

The complete frozen M4C policy was trained and evaluated for seeds
`42,43,44,45,46` from clean commit
`ecb9450aef0043f3d63d705c80ab0fb87c8050e6`. The execution completed with exit
code 0, but the predeclared stability gate returned
`FAIL_M5_MOTIONSENSE_STABILITY`.

The mixed result is retained: P improves acceptance and mean MACs versus B2 in
four of five seeds, while relative selective risk improves in only one of five.
All B2/P CIC calibrations are non-NULL, but this is not a risk certificate for
dependent HAR windows.

## Data

- official repository commit
  `261cb0d60611a049ab38127738e42cc510ed50f4`, MIT licensed;
- 24 subjects, 360 official activity-trial files;
- 21,539 windows at 50 Hz, 128 samples and stride 64;
- nine model channels: user acceleration, gravity and rotation rate;
- seven disjoint subject roles, each containing all six activities;
- no exact aligned cross-role 64-sample blocks.

Prepared artifact SHA256:
`053ca01734ec26aebf33e49fb8653a8ba2548af731c51326e0fe4ead7bbc2eb8`.

The five fixed test subjects are `10,16,17,19,20`. Each seed evaluates 4,698
windows, for 23,490 dependent held-out evaluations in total.

## Five-seed result

| Seed | EEFP | P acceptance | P risk | B2 acceptance | B2 risk | P-B2 MACs |
|---:|---:|---:|---:|---:|---:|---:|
| 42 | active | 0.8484 | 0.0780 | 0.8457 | 0.0722 | -194.25 |
| 43 | active | 0.8329 | 0.0708 | 0.8223 | 0.0660 | -1848.86 |
| 44 | active | 0.6484 | 0.0348 | 0.6492 | 0.0341 | -335.73 |
| 45 | active | 0.8570 | 0.0989 | 0.8463 | 0.0926 | +327.57 |
| 46 | active | 0.8467 | 0.0855 | 0.8146 | 0.0888 | -5021.87 |

| Variant | Accuracy | Acceptance | Selective risk | Mean total MACs | CIC NULL |
|---|---:|---:|---:|---:|---:|
| B0 | 0.8384 | 1.0000 | 0.1616 | 33,288.41 | n/a |
| B1 | 0.8428 | 1.0000 | 0.1572 | 31,873.78 | n/a |
| B2 | 0.8384 | 0.7956 | 0.0707 | 33,288.41 | 0/5 |
| P | 0.8428 | 0.8067 | 0.0736 | 31,873.78 | 0/5 |

P versus B2 has a mean empirical selective-risk difference of `+0.00231`
with a five-subject cluster bootstrap interval `[-0.00076,+0.00576]`. Its
acceptance difference is `+0.01075` `[+0.00509,+0.01596]`, and its mean total
MAC difference is `-1370.88` `[-1952.81,-798.15]`. The intervals condition on
five fixed seeds and describe this subject sample; they do not create an IID
risk guarantee.

## Predeclared stability gate

Required: at least four positive seeds in every category.

| Criterion | Positive seeds | Outcome |
|---|---:|---|
| P-B2 acceptance > 0 | 4/5 | pass |
| P-B2 selective risk < 0 | 1/5 | fail |
| P-B2 mean MACs < 0 | 4/5 | pass |
| P-B2 accuracy >= -0.01 | 5/5 | pass |
| B2 and P CIC non-NULL | 5/5 | pass |

The supported result is a budget-aware acceptance trade-off. A stable
relative selective-risk reduction is not supported.

## Seed-42 conformal diagnostic

At `alpha=0.10`, seed-42 CP calibration coverage is
`0.9007/0.9012/0.9067`. On model-select subjects, coverage is
`0.9516/0.9704/0.9733` and mean set size is
`1.4175/1.4306/1.4886`. The sets are not consistently close to singleton.

## Verification and commands

The experiment ran from a detached worktree at the committed revision:

```powershell
$env:PYTHONPATH=(Resolve-Path src).Path
& .\.venv\Scripts\python.exe scripts\run_m5_motionsense.py `
  --config configs\m4c_motionsense.yaml `
  --prepared .\data\prepared\motionsense `
  --results-root .\results `
  --output-id m5-motionsense-five-seed
```

Exit code: 0. Evidence: `reports/m5_motionsense_five_seed.log`.

```powershell
$env:PYTHONPATH=(Resolve-Path src).Path
& .\.venv\Scripts\python.exe scripts\verify_m5_motionsense.py `
  .\results\m5-motionsense-five-seed `
  --output .\reports\m5_motionsense_five_seed_acceptance.json
```

Exit code: 0. Evidence:
`reports/m5_motionsense_five_seed_verify.log` and
`reports/m5_motionsense_five_seed_acceptance.json`.

The structural verifier confirms five child runs from one clean source
revision, five unique seeds, the exact MotionSense test-subject set, five
4,698-window test evaluations, and matching summary artifact hashes.

Hardware latency, cycles and energy remain `NOT_MEASURED`;
`paper_final_eligible=false` and `risk_certificate=false`.
