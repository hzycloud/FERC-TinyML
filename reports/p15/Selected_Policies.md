# P15 selected policy roster

Derived only from the already frozen five selection.json files; no reselection.
All 25 selected families have FEASIBLE_DEV_POINT and non-NULL software CIC.
The full 120-candidate table remains development_candidates.csv.

|Seed|Family|Selected ID|Ridge|Lambda|Margin|
|---|---|---|---:|---:|---:|
|42|P15-Control|P15-Control_r1_l0_m0|1|0|0|
|42|P15-A|P15-A_r1_l0.05_m0|1|0.05|0|
|42|P15-B|P15-B_r0.1_l0_m0|0.1|0|0|
|42|P15-C|P15-C_r0.1_l0_m0|0.1|0|0|
|42|P15-Final|P15-Final_r0.1_l0_m0.02|0.1|0|0.02|
|43|P15-Control|P15-Control_r0.1_l0.05_m0|0.1|0.05|0|
|43|P15-A|P15-A_r1_l0_m0|1|0|0|
|43|P15-B|P15-B_r0.1_l0_m0|0.1|0|0|
|43|P15-C|P15-C_r0.1_l0_m0|0.1|0|0|
|43|P15-Final|P15-Final_r0.1_l0.05_m0.02|0.1|0.05|0.02|
|44|P15-Control|P15-Control_r1_l0_m0|1|0|0|
|44|P15-A|P15-A_r1_l0_m0|1|0|0|
|44|P15-B|P15-B_r0.1_l0_m0|0.1|0|0|
|44|P15-C|P15-C_r0.1_l0_m0|0.1|0|0|
|44|P15-Final|P15-Final_r0.1_l0_m0.05|0.1|0|0.05|
|45|P15-Control|P15-Control_r1_l0_m0|1|0|0|
|45|P15-A|P15-A_r1_l0_m0|1|0|0|
|45|P15-B|P15-B_r1_l0_m0|1|0|0|
|45|P15-C|P15-C_r1_l0_m0|1|0|0|
|45|P15-Final|P15-Final_r0.1_l0.05_m0.02|0.1|0.05|0.02|
|46|P15-Control|P15-Control_r1_l0.05_m0|1|0.05|0|
|46|P15-A|P15-A_r0.1_l0.05_m0|0.1|0.05|0|
|46|P15-B|P15-B_r0.1_l0_m0|0.1|0|0|
|46|P15-C|P15-C_r0.1_l0_m0|0.1|0|0|
|46|P15-Final|P15-Final_r0.1_l0.05_m0.02|0.1|0.05|0.02|

The deployed seed-42 Final has lambda=0; the explicit runtime cost penalty
therefore vanishes for this selected point. MCU profiling still informed the
finite candidate construction and modeled-cost tie-break, but this device
result cannot isolate a benefit of a nonzero cost penalty. B/C also select
lambda=0 at every seed. Final uses a nonzero penalty only at seeds43/45/46.
No candidate is changed to remove these degeneracies.
