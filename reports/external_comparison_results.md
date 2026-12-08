# Five-class external ablation comparison

Source commit: `28207a7a25fd28d376cd6b3c109296384e757249`

The executed study covers five method classes in addition to the original B0/B1/B2/P internal ablation. These are HAR adaptations and not exact reproductions of every original paper architecture or published benchmark.

| Method | Class | Accuracy | Acceptance | Selective risk | Mean MACs | NULL seeds |
|---|---|---:|---:|---:|---:|---:|
| branchynet | heuristic_early_exit | 0.8257 | 1.0000 | 0.1743 | 28062.07 | 0 |
| selectivenet_adaptation | coverage_constrained_selection_head | 0.8447 | 0.8291 | 0.1338 | 74528.00 | 0 |
| laplace_redux_adaptation | bayesian_uncertainty | 0.8476 | 0.8116 | 0.0588 | 74528.00 | 0 |
| eefp_correction | cost_aware_failure_prediction | 0.8428 | 1.0000 | 0.1572 | 31873.78 | 0 |
| sgr | post_hoc_risk_control | 0.8447 | 0.9354 | 0.1225 | 74528.00 | 0 |

## P versus B2

Internal P acceptance is 0.8067 with empirical selective risk 0.0736 and mean cost 31873.78 MACs. B2 acceptance is 0.7956 with risk 0.0707 and mean cost 33288.41 MACs.

This comparison is a post hoc extension on the already inspected M5 test subjects. It is not a new independent confirmatory cohort.

## Interpretation boundary

- HAR windows overlap and are dependent; no row carries an automatic IID selective-risk certificate.
- Method-specific thresholds were fixed on development subjects; test subjects were not used for fitting or selection.
- Full-depth post-hoc methods include their actual analytic cost, which is not interchangeable with early-exit MACs or device latency.
- Hardware and energy status: ENERGY_NOT_MEASURED and device timing NOT_MEASURED for this comparison.
- No general superiority, novelty or hardware efficiency claim follows from these means.
