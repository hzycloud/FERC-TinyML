# M1A split conformal prediction-set method

## Definition

M1A implements the base set-valued layer needed before EEFP score correction.
For Dirichlet evidence `e(x)`, the class probabilities are

```text
p(y | x) = (e_y(x) + 1) / sum_k(e_k(x) + 1).
```

For labeled calibration data, the class nonconformity score is
`s(x,y) = 1 - p(y|x)`. The finite-sample split conformal threshold is the
`ceil((n+1)(1-alpha))`-th ordered calibration score. If that index exceeds the
calibration size, `qhat=1` and every class is included. Prediction sets are

```text
Gamma(x) = { y | 1 - p(y|x) <= qhat }.
```

Threshold ties are included. Empty sets are retained as an observable outcome
for the future EEFP/continue/reject controller.

## Role enforcement

Final-protocol fitting accepts only `calibration_role='cp_cal'`. Any other role
requires `development_only=True` and produces `protocol_eligible=false`.

M1A uses the existing CIC-cal subjects only because the final seven-role
partition is not implemented yet. The smoke further splits those subjects into
development CP-fit and CP-evaluation sets. It does not access test data, update
the route, update CIC or create final evidence.

## Metrics

The implementation reports:

- empirical prediction-set coverage;
- mean, median, singleton, empty and all-class rates;
- per-exit and per-alpha qhat;
- explicit CP-versus-CIC separation.

Prediction-set coverage is not selective risk. The current results carry no
IID or distribution-shift guarantee.
