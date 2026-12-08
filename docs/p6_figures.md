# P6 publication figure contract

**Core conclusion:** The frozen final-test study can be audited across five seeds,
and any observed difference is reported with uncertainty, NULL policies, route
cost and robustness rather than as an unconditional performance claim.

**Results-level question:** How do the four matched route/terminal policies behave
on subject-disjoint test subjects when all models and thresholds are frozen first?

**Figure archetype:** quantitative grid, delivered as four focused single-panel
figures.

**Backend and export:** Python/Matplotlib; editable SVG and PDF text; 300-dpi
PNG previews; approximately 183 mm final width. Source data comes from
`p6_seed_metrics.csv`, `p6_summary.csv`, `p6_paired_effects.csv` and
`p6_robustness.csv`.

**Evidence roles:**

- `risk_coverage`: empirical score ranking across the five available seeds.
- `accuracy_cost`: accuracy against analytic route MACs, with 95% seed t
  intervals on both axes.
- `latency_memory`: host-only p95 latency. MCU Flash, SRAM and energy are marked
  `NOT_MEASURED` and are never inferred from host values.
- `ablation`: acceptance for B0/B1/B2/P with 95% seed t intervals. A NULL policy
  remains visible as zero acceptance.

No figure reports prediction-set coverage, an IID guarantee for dependent HAR
windows, an OOD risk certificate, MCU memory or energy.
