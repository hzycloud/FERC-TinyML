# Statistical and sampling boundaries

## HAR is not automatically IID

UCI-HAR uses 128-sample preprocessed inertial windows at 50 Hz with 50% overlap.
We preserve the original nine official test subjects, splitting development
subjects into train/router-fit/model-select/CIC-cal using seed 42. No subject
can cross sets; every overlapping recording from a subject stays in that set.
Known 64-sample boundary overlaps are hashed jointly across all channels.
Zero cross-set matches excludes those exact overlaps, not arbitrary similar
signals. Recording/session identities are absent in this window release; we
do not fabricate them. Subject separation does not remove within-set temporal
dependence or establish equality of subject distributions.

WISDM v1.1 contains 3-axis accelerometer samples, not gyroscope channels. Its
128-sample windows are therefore not duration-matched to UCI (nominally ~20 Hz
versus 50 Hz). No result may imply identical sensors or frequency. The default
parser breaks sequences on subject/activity changes, malformed/nonpositive
timestamps, nonincreasing time or gaps >150 ms. Window length, stride and gap
limit are predeclared in config, not selected using test accuracy. Overlap is
allowed within a segment only. Original sample record offsets, segment ID and
start/end timestamps are saved. Segment ID is an inferred continuity group,
not a verified session identifier.

These choices are conservative: many WISDM records cannot produce a complete
window, and some partition/class combinations are absent. This configuration
is a data pipeline smoke configuration, not a validated final WISDM protocol.
Before P6, pre-register a defensible handling of timestamp anomalies and
subject/class support on development data; freeze a new data version and
retrain every compared method. Do not silently change the test cohort.

P1 diagnostics report repeated exact within-split blocks and within-subject
lag-one window-mean correlation. Neither proves independence. Formal HAR IID
risk claims remain disabled. Later CIC experiments on HAR are empirical
unless an appropriate independent sampling unit/design is established.

## CIC definition checked against publisher Algorithm 1 and Theorem 2

Source: [Dong et al., Stats 2026](https://www.mdpi.com/2571-905x/9/5/109),
sections 3.1–3.5, equations 10–14, Algorithm 1, Theorem 1 and Theorem 2. The
version-of-record PDF is pinned by SHA256 in `reports/source_manifest.json`.
Use a finite strictly increasing threshold grid independent of calibration.
For each threshold count final accepted cases n and errors m after a complete
frozen route. CP upper bound: Beta quantile at 1-delta with parameters
(m+1,n-m); bound 1 when n=0 or m=n. Hoeffding: minimum of 1 and
m/n + sqrt(log(1/delta)/(2n)), with n=0 bound 1. Compare bound <= epsilon,
stop immediately on first failure, retain last passing threshold or NULL.
Tied scores use <= consistently. No implementation/guarantee is claimed in P1.

IID calibration and deployment pairs and an independently frozen model,
route, scoring rule and candidate sequence are required for the cited risk
argument. Nonmonotone risk can reduce acceptance without justifying skipping a
failed candidate. Recalibrate after policy/model/quantization changes. Multiple
budget selection needs its own selection accounting. A prediction set's
marginal coverage does not certify the error of a selected single label.

The retrieved proof conditions on the number accepted at a fixed threshold,
which yields a Binomial error count. Clopper–Pearson is an exact one-sided
binomial upper confidence bound; Hoeffding is the distribution-free alternative.
Theorem 2 permits nonmonotone population risk and dependent confidence bounds
across candidates. Its guarantee says that with probability at least 1-delta
the random calibration sample yields NULL or a threshold whose future population
selective risk is at most alpha. Fixed-sequence testing obtains this from the
first unsafe candidate: it can only be passed if that unsafe fixed threshold is
incorrectly certified. Scanning a later apparently safe region therefore cannot
start until every earlier candidate passes.

The UCI CIC-cal windows overlap and remain dependent; subject isolation does not
make them IID. The real UCI CIC output is consequently reported as an empirical
calibration outcome only. The 1-delta finite-sample statement is validated on
known-truth IID simulations. A NULL is a valid expected result and is never
treated as evidence that the model is safe.

The real fixed HAR grid was declared before observing CIC-cal responses. Its
first candidate was 0.02 and selected zero of 990 calibration windows, so both
bounds returned 1 and fixed-sequence testing stopped immediately for both
methods and both targets. We do not change that grid after seeing this result.
A future phase may pre-register a quantile grid on an independent pilot before
examining a fresh calibration cohort; reuse of the current calibration set to
repair a NULL would not be an independent P4 calibration.
