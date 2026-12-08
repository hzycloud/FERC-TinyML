# M4B cost-aware correction target

## Goal

M4A showed that pilot pairing controls cost but does not teach the corrector
which future repairs are worth their extra computation. M4B changes only the
offline correction target. Backbone, CP, route threshold grid, pilot pairing,
CIC and test protocol remain unchanged.

## Target

For current exit `i` and each future exit `j>i`:

```text
accuracy_j = 1[prediction_j == label]
relative_cost_ij = (MAC_j - MAC_i) / (MAC_last - MAC_first)
utility_ij = accuracy_j - lambda * relative_cost_ij
```

The offline continuation target is:

```text
z_i = 1[max_j utility_ij > accuracy_i]
```

The study evaluates the fixed grid
`lambda in {0.5, 1.0, 2.0, 4.0}`. For each weight, one bounded corrector is
trained on router-fit data. The weight is selected using only the pilot paired
accuracy/cost gate. If no weight activates, the frozen corrected route falls
back to B2. The final exit has no continuation target.

This target still uses future exits only offline. Online features and decisions
remain restricted to the current and previous exits.

## Preserved controls

- the common INT8 backbone is unchanged;
- M4A pilot pairing remains active:
  `A_P >= A_B2 - 0.01` and `M_P <= M_B2`;
- fallback to B2 remains mandatory when no corrected candidate qualifies;
- CIC candidate thresholds still come from pilot terminal scores;
- CIC is calibrated after the complete B2/P route is frozen;
- `epsilon=0.10`, `delta=0.05` remain unchanged.

## Evidence boundary

The UCI test cohort was exposed in M3 and M4A. M4B UCI results are therefore an
exploratory mechanism replay. WISDM remains reserved for the confirmatory
five-seed evaluation of the revised target.
