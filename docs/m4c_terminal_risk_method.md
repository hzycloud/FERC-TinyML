# M4C learned terminal risk score

## Goal

M4A stabilised cost but acceptance remained unstable. M4B improved cost and risk
directions but still failed acceptance. M4C replaces the terminal CIC score
`1 - p_max` with a lightweight cross-exit error-risk classifier.

## Risk model

The model is one linear layer over:

- the nine current/online features from M1B;
- a three-dimensional exit one-hot vector.

It predicts the probability that the terminal predicted label is wrong:

```text
u_i(x) = sigmoid(w^T [phi_i(x), onehot(i)])
```

Training uses router-fit labels only and never uses future exits at inference.
The model has 13 FP32 parameters.

## Protocol

- train the common INT8 backbone;
- train the cost-aware EEFP correction on router-fit;
- train the terminal risk model on all router-fit exits;
- select EEFP cost weight and route threshold on pilot;
- generate CIC candidate thresholds from pilot terminal risk scores;
- certify B2 and P separately on `cic_cal`;
- freeze route, EEFP, risk-score weights and CIC thresholds;
- evaluate test once.

The CIC rule, `epsilon=0.10`, `delta=0.05`, tie handling and first-failure stop
remain unchanged.

## Evidence boundary

UCI test has already been exposed in M3/M4A/M4B. M4C UCI is an exploratory
mechanism replay. WISDM remains the confirmatory dataset.
