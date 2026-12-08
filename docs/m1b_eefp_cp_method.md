# M1B EEFP-inspired correction of conformal scores

## Role in the final method

M1B adds the online stop/continue controller between the exit-specific
conformal prediction sets and the terminal CIC gate. It is an
**EEFP-inspired HAR adaptation**, not the original EEFP model. The common INT8
backbone, Dirichlet probabilities and CIC implementation remain unchanged.

At a nonfinal exit `i`, the online inputs are limited to:

- evidence and probabilities observed at exits `0..i`;
- the current conformal set `Gamma_i(x)` and its size;
- the current `qhat_i`;
- cumulative backbone cost and the remaining per-sample budget.

No future-exit output, future prediction or test label enters online inference.

## Base score and correction

The base nonconformity score is

```text
b_i(x) = 1 - max_y p_i(y | x).
```

A high value means that the current predicted label remains far from the
conformal threshold. M1B learns a bounded correction

```text
g_i(x) = P(a later exit fixes the current error | current and past inputs)
delta_i(x) = s * tanh(f_i(phi_i(x)))
r_i(x) = clip(b_i(x) + delta_i(x), 0, 1)
```

where `s=0.25` is fixed before the smoke, `f_i` is one linear head per nonfinal
exit and `phi_i(x)` contains nine explicit features. Positive correction makes
continuation more attractive; negative correction makes stopping more
attractive. A route continues only when

```text
r_i(x) > threshold and cost_{i+1} <= per_sample_budget.
```

The last exit always returns a terminal prediction.

## Feature vector

The nine features are:

1. base nonconformity;
2. normalized probability entropy;
3. Dirichlet ignorance mass, `K / sum(alpha)`;
4. conformal set size divided by `K`;
5. singleton-set indicator;
6. top-one minus top-two probability margin;
7. previous-exit base nonconformity;
8. relative incremental backbone cost;
9. relative remaining budget.

The current set is constructed with the exit-specific `qhat`. Set size and
singleton status therefore describe the existing CP object instead of creating
a second uncertainty definition.

## Offline target

For router-fit observations only:

```text
z_i(x, y) = 1[current prediction is wrong and at least one later exit is correct].
```

The final exit has no continuation target. Future labels and predictions are
used only to construct this offline target; they are unavailable to the online
feature builder.

Each head is trained with binary cross entropy. The positive weight is computed
from router-fit data and clipped to `[0.25, 10]`. The resulting corrector has
20 FP32 parameters (80 bytes) and 18 linear multiply-adds across both learned
gates.

## Selection and roles

The development smoke uses subject-disjoint groups:

- router-fit: train the correction heads;
- CP-fit: derive development-only per-exit conformal thresholds;
- threshold-tune: select one global stop threshold under a mean-MAC limit;
- evaluation: one untouched development subject.

Threshold selection maximizes route accuracy among candidates whose mean total
MACs do not exceed the cumulative cost of the second exit. Ties prefer lower
cost and then the lower threshold. The thresholds are frozen before evaluation.

These are development roles. The final protocol still requires independent
`pilot` and `cp_cal` roles and a fresh `cic_cal` role.

## Metric boundary

M1B reports route accuracy, exit distribution and backbone/gate MACs. It does
not report accepted-only risk or a risk certificate because CIC is not applied
in this stage. Prediction-set coverage is reported separately and remains an
empirical subject-shift diagnostic. The gate-MAC field includes only linear
corrector arithmetic, not CP feature construction.
