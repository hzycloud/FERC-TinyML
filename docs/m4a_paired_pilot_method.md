# M4A paired-pilot EEFP activation

## Goal

M4A fixes the failure exposed by M3 without retraining the five backbones. The
base route is selected on pilot first. A corrected route may be activated only
when it satisfies a paired accuracy/cost constraint relative to that base route.

## Activation rule

Let the selected B2 pilot route be `(A_B2, M_B2)` and a corrected candidate be
`(A_P, M_P)`. With a predeclared tolerance `delta_acc=0.01`, the corrected
candidate is eligible only when:

```text
A_P >= A_B2 - 0.01
M_P <= M_B2
```

Among eligible candidates, the policy maximizes accuracy, then minimizes MACs,
then uses the lower threshold as the final deterministic tie-break.

If no candidate is eligible:

```text
EEFP active = false
P route = B2 route
P CIC threshold = B2 CIC threshold
```

The fallback is frozen before test. It is not selected using test performance.

## Route behaviour

- activated seed: B1/P use corrected scores at the paired threshold;
- fallback seed: B1 equals B0 and P equals B2 at the executable route level;
- CIC is recalibrated for the final frozen route, whichever branch is chosen.

## Experimental status

The five existing M3 backbones can be replayed without retraining. UCI test was
already observed in M3, so this M4A replay is exploratory. It validates that the
pairing mechanism runs and prevents known pilot harm. WISDM remains the next
confirmatory dataset.
