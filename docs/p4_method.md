# P4 complete-route CIC calibration

## Statistical implementation

`src/ferc_tinyml/cic.py` implements confidence-interval calibration from
Dong et al., *Fixed-Sequence Confidence-Interval Calibration for
Finite-Sample Selective Risk Control* (Stats 2026), DOI
`10.3390/stats9050109`. The source PDF is pinned by SHA256
`e8ae2c6e13cf1bee44aef53f03ae9a1e0e82fd1924e38d3c576c8d2bed6d4bd0`
and carries CC BY 4.0.

For threshold t, accepted samples use `U <= t`; `n` counts them and `m`
counts final single-label errors. Clopper–Pearson uses
`BetaInv(1-delta; m+1, n-m)`, with 1 for n=0 or m=n. Hoeffding uses
`min(1, m/n + sqrt(log(1/delta)/(2n)))`, with 1 for n=0. A candidate is
certified when its upper bound is at most alpha. Thresholds are finite and
strictly increasing. The first failure stops evaluation and the previous
certified threshold is returned; no previous certified candidate gives NULL.
The returned threshold is the most permissive member of the certified prefix,
not a global scan for the safest later region.

Tests cover publisher literal bounds, empty selections, all correct/all wrong,
`m=n`, ties, invalid data, and a manual nonmonotone case where a later safe
region must be skipped after the first failure. The known-truth simulator uses
scores `U~Uniform(0,1)` and error probability
`P(E=1|U=u)=c(1-u)`, so the exact conditional risk at t is `c(1-t/2)`.
Monte Carlo uses fixed seeds, reports NULL frequency, known-risk violation
frequency and mean acceptance, and only supports the theorem's IID scope.

The publisher theorem requires IID calibration/deployment pairs and fixed
model, prediction/decoding mechanism, score, evaluation rule and threshold
grid. It certifies population selective risk, not prediction-set coverage.
The UCI windows are overlapping and dependent, so no finite-sample HAR
guarantee follows from subject-disjoint partitions.

## Frozen route and real experiment

The full route is P2 INT8 backbone plus the selected P3 EEFP-related router:
stop threshold, per-sample MAC budget, router weights and parent hashes are
read from a sealed P3 run and verified. CIC-cal subjects alone are routed one
window at a time. Each record stores the final predicted label, final
evidential mass, binary error and exit index. The router's stop score is not a
terminal reliability score: all-wrong future predictions can legitimately raise
stop confidence while the current prediction is wrong.

Only these complete-route final pairs, never per-exit certificates, enter CIC.
The route stop threshold was already fixed on model-select. CIC then chooses a
final mass operating threshold on CIC-cal. No gradient/update, hyperparameter
selection or route change occurs. The final test and model-select rows do not
enter the calibration record. Parent P2/P3 hashes are verified before and after,
and every P4 artifact has a SHA256 in its run manifest.

The real fixed grid was
`[.02,.05,.1,.2,.3,.4,.5,.6,.7,.8,.9,.95,1.0]`, declared in
`configs/calibration.yaml` before calibration. Both CP/H and target risks
`.10` and `.05` returned NULL: threshold `.02` selected none of 990 CIC-cal
windows, so n=0 gave upper bound 1 and fixed-sequence testing stopped there.
The CIC-cal route has 98.3838% overall accuracy and route exits 106 at exit 1,
884 at exit 2 and none at exit 3. Its empirical all-window error is only
described; no accepted-subset risk exists for a NULL policy.

We do not lower the candidate threshold or derive a replacement grid from this
calibration sample. Such adaptation would violate the fixed-grid assumption.
P5/P6 may test a pre-registered pilot-derived grid only with a fresh,
independent calibration cohort and explicit protocol versioning.

## Reproducibility and boundaries

`calibrate` creates a new P4 run and refuses overwrite. Its source/config/
parent/data hashes, CIC pairs, exact evaluated steps, summary and source
snapshot are retained. Failed runs retain FAILED manifests. The same accepted
inputs and committed code must reproduce every pair and result exactly.

IID simulation validation does not convert the HAR NULL into a guarantee.
Neither simulation nor UCI provides hardware latency, Flash, SRAM or energy
measurements. P4 does not claim B0/B1/B2/P superiority or novelty.
