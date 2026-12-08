# P15 prospective final-optimization protocol

Date: 2026-11-19 (Asia/Shanghai). This protocol is prospective from its first
Git commit and SHA256 seal, not a retrospective preregistration of P8–P14.
Paper title: **面向资源受限微控制器的失败感知早退与风险校准选择性推理方法**.

## 1. Scope and immutable stopping rule

P15 is the last algorithm-optimization round. Complete the finite experiment
below, preserve every result including NULL/failure, freeze it, then permit
only writing, evidence checks, statistics and independently collected
validation without model reselection. No P16 or renamed optimization round.
Historical P8–P14 reports, data, policies, firmware and hashes are read-only.
The formal references remain B0, B1, B2, P-old and Full. Never overwrite P-old.
Keep the INT8 backbone, evidence heads, nine-feature definition, terminal
13-parameter risk scorer and CIC implementation unchanged. Epsilon=.10,
delta=.05, ascending independent candidates, first failure stops, NULL valid.

The new round is restricted to MotionSense seeds 42–46, whose architecture
matches the available six-class, nine-channel STM32 implementation. Other
datasets retain their historical evidence; there is no unregistered extension
to further datasets. Software seed repeats and the seed-42 MCU deployment are
different protocols and must be tabulated separately. Existing test subjects
are exposed: all old-cohort evaluation is exploratory, never independent final.

## 2. Data roles and access ordering

Preserve each seed's original subject-disjoint train/router_fit/pilot/
model_select/cp_cal/cic_cal/test map and train-fitted normalization. Validate
nonempty roles and pairwise-disjoint subject sets before inference. No new
backbone or risk-score fitting. Use router_fit labels only for new head fits;
pilot is used to construct score grids without using its labels; model_select
alone chooses policies/diagnostic operating points. Freeze all choices and
candidate grids before loading cic_cal. Freeze CIC before exposed test replay.
There is no new independent subject/session cohort in the existing allocation;
the independent final evaluation remains BLOCKED unless new data is supplied.

Hardware profiling inputs: first 32 router_fit windows in original prepared-row
order, seed 42, without label filtering; use all available if fewer than 32.
Four warmup inputs, then three repetitions in unchanged order. Save quantized
input bytes, row IDs, counts, firmware/compiler/clock and binary SHA256.
No component cost is estimated from the historical test or P14 energy rows.

## 3. P15-A hardware component work (distinct from the A ablation)

Before fitting the new policies, measure on the connected STM32F103C8T6:
each convolution stage, each exit pooling/head, base decision, nine-feature
construction, old correction, terminal risk linear score and accept comparison.
Record empty-timer read overhead separately; retain raw unsigned DWT differences
and report inclusive measurements without clipping/subtracting favorable values.
Also record independent complete B0/B1/B2/P-old/Full calls. Interrupts disabled;
72 MHz must be observed, not assumed. No UART or SWD polling during active work.

Use a separate diagnostic translation unit/image; do not edit old inference
sources. Back up all 65536 Flash bytes before programming. Restore and compare
the complete image in a finally/recovery path; reset-run only after equality.
Preserve unsuccessful attempts. Missing hardware/clock/build/restore/parity
blocks dependent steps; MAC counts may never impersonate MCU measurements.

For exit j, let b_j be measured mean stage+pool+head cost, f_j full feature cost,
d_j base-decision cost, h_j linear route-head cost, r_j terminal score/gate cost.
Directly time the new 9-input linear kernel with runtime-mailbox coefficients.
Cumulative backbone B_k is sum_{j<=k} b_j. Freeze this operation ledger:
unrestricted routes execute b+f at each visited exit, h only at nonterminal
exits and r only at their terminal exit; conservative routes first execute b+d,
execute f+h only if B2 would continue, and otherwise execute f for the terminal
risk score, followed by r. The terminal route head costs zero. Do not add d
to f on unrestricted paths: feature construction already computes base scores.
Full is separately measured with the existing final-only kernel and skips
early pooling/heads. Continuation costs sum the corresponding future operations
for the baseline destination. Use the all-exit unrestricted sum as C_ref, a
normalization reference, not a measured Full-policy cost. The MAC arm uses
(MAC_j-MAC_k)/(MAC_last-MAC_first). All raw components and aggregation code
are archived. The profile is measured on seed 42; transfer to other seed weights
of the same architecture is a COST_MODEL_ESTIMATE, not their real execution.

## 4. Final correct-acceptance supervision

For input x and exit k, C_k=1[pred_k=y], s_k is the unchanged terminal error
score evaluated offline at k. On pilot inputs, collect the terminal scores
under the frozen B2 route. Let T be their distinct .1,.2,...,.9 quantiles;
strict increasing order, no extra endpoint, labels unused.

For each reference threshold t in T:

    a_k(t)=1[s_k <= t]
    U_k(t) = a_k(t) * (C_k - 9*(1-C_k)) / 9
    U_k = mean_{t in T} U_k(t)

Thus a correct acceptance receives +1/9, a wrong acceptance -1 and rejection 0.
The wrong/correct penalty ratio is fixed at (1-epsilon)/epsilon=9. This is
a development surrogate, not a CIC certificate or a new risk theorem.

For k=0,1, define j0(x,k) by forcing continuation to k+1 and thereafter using
the frozen B2 base stopping rule under the same per-input backbone budget.
It is the terminal destination of a baseline continuation, not just the next
exit and not a label-selected Oracle. Offline future exits/labels may form
targets, but never appear in online feature inputs.

Correct-acceptance target: Y_CA,k=U_j0-U_k.
Matched accuracy-target control: Y_ACC,k=C_j0-C_k.
Both fit the same two linear heads with the existing nine causal features:

    w_k = argmin_w sum_i (w^T [phi_k(x_i);1] - Y_k(x_i))^2
                          + ridge * ||w_without_bias||_2^2

No intercept penalty; squared sum, not mean. Twenty coefficients total for two
9-to-1 heads, exported as 20 int32 Q15 coefficients (80 bytes). No new terminal
risk-score parameters. Training labels belong only to router_fit.

## 5. Finite candidate set and conservative decision

Auxiliary P15-Control is necessary because P-old uses a different binary
training target and tanh correction: it is not a matched regression control.
Do not attribute P15-A minus P-old entirely to the cost model.

| Family | Target | Route penalty | Decision |
|---|---|---|---|
| P15-Control | Y_ACC | MAC fraction | unrestricted |
| P15-A | Y_ACC | measured-component cycle fraction | unrestricted |
| P15-B | Y_CA | MAC fraction | unrestricted |
| P15-C | Y_CA | measured-component cycle fraction | unrestricted |
| P15-Final | Y_CA | measured-component cycle fraction | conservative |

At reached exit k, predict gain g_k=w_k^T[phi_k;1]. Predict a causal remaining
continuation cost using the mean j0 distribution in router_fit for that exit,
never the current input's future destination. Freeze this per-exit two-entry
cost table before model selection. Net gain v_k=g_k-lambda*c_k.

Unrestricted: continue iff v_k>0 and the original backbone budget allows it.
Conservative: if the frozen B2 would stop, stop without evaluating the new head;
if B2 would continue, stop only when v_k < -margin, otherwise continue.
This cannot extend depth beyond B2 for the same evidence path. It does not
guarantee fewer cycles, because feature/head overhead remains real.

Grid, fixed before execution:

- ridge in {.1,1.0}; lambda in {0,.05}; Final margin in {.02,.05}.
- Four candidates each for Control/A/B/C, eight Final = 24 policies per seed.
- Targets and ridge yield four fitted weight sets per seed, shared where valid.
- Five seeds = 20 fitted weight sets and exactly 120 policy candidates maximum.
- No extra seeds, margins, quantiles, penalty ratios, features, fallback family
  search or repeated test-guided revisions. Numerical repair may fix a bug only;
  retain the failed attempt, explain it, rerun the same registered set.

## 6. Selection, matching and CIC

For each policy, form nine terminal-score quantiles on its own pilot route.
On model_select only, consider the reject-all point plus those thresholds.
Feasible points have nonzero acceptance and empirical selective risk <=.10.
Select the point with greatest correct-acceptance rate, then lower modeled
mean cycles, then lower risk, then lexical threshold/policy ID. Choose one
candidate per family using that same lexicographic order. If none is feasible,
freeze the first lexical candidate with a declared NO_FEASIBLE_DEV_POINT;
do not invent a safe threshold or replace its family after CIC failure.
No calibration or test value participates in choosing weights or candidate IDs.

For descriptive matched analyses, predefine acceptance targets {.5,.75} and
risk targets {.05,.10}. Use existing model_select-only threshold mixing code,
freeze weights before CIC/test, and display actual test residuals. Expected
mixture accounting is descriptive, not a new deterministic risk certificate.
Report actual modeled budget differences; do not assert exact test matching.

Independently run unchanged CIC for every frozen family on its complete
cic_cal terminal decisions and its already frozen pilot grid. No endpoint
addition after NULL, no skipping failed candidates, no weakening epsilon/delta.
For all five selected seed-42 P15 families, generate pilot and cic_cal scores using
the actual quantized complete policy, freeze its pilot grid, recalibrate once,
then replay test once. Float/Q15 disagreements are reported, not tuned away.
Existing B0/B1/B2/P-old/Full keep historical parameters for reference comparisons.

## 7. Online and Q15 contract

Only current/past evidence, base scores, prediction-set properties, remaining
backbone budget and frozen cost/weight tables are accessible at inference.
Do not use labels, future features, future terminal risk scores or j0 online.
Retain the original terminal risk feature definition even though routing
penalties use measured cycles. Convert coefficients and the precomputed
lambda*cost penalties with unclipped np.rint (ties to even); do not use the
project's +/-1 clipping helper for regression weights. Dot products accumulate
in int64, followed by signed nearest division with ties away from zero, as in
the existing C primitive. Use
explicit checked int32 bounds, the original 64KiB/20KiB memory limits.
Preserve <= acceptance and strict routing inequalities at boundaries.

## 8. Endpoints, measurement and reporting

Primary endpoints: correct acceptance, selective risk and mean MCU cycles.
Secondary: acceptance, p95 cycles, energy proxy, NULL, Flash/static SRAM/stack.
Software cost-model means are labeled ESTIMATED; measured full-policy cycles
come only from executed device calls. AURC/AUROC cannot alone establish success.
For each seed list every family, chosen candidate ID, NULL and exposure status.
No IID confidence interval over windows; five seeds reuse fixed test subjects.

MCU deployment uses the seed-42 frozen six-class backbone and all five selected
families (Control/A/B/C/Final), plus all five unchanged reference modes. Replay the complete
same 4698-window cohort for every deployed family/reference if available;
otherwise explicitly record actual input count and blocked remainder. Host/device
exit, prediction, accept and score parity must pass before a timing claim.
Resource/map and stack claims refer to each actual image, not the old P13 build.
Energy proxy for a new P15 policy remains NOT_MEASURED unless the complete
P14-style sensor/zero/reference protocol is actually repeated for that image.
Do not copy P14's numbers into P15 or equate the 256 and 4698 cohorts.

Descriptive success requires no worse observed risk, no lower correct acceptance
and no higher measured mean cycles than B2, with at least one strict gain, in
the actually matched protocol. This does not establish significance or
independent final superiority. Report all trade-offs if this condition fails.

## 9. Freeze and archive

Required reports: P15_Final_Report, P15_Component_Cost, P15_Matched_Ablation,
P15_STM32_Validation, P15_Final_Recommendation and P15_Project_Closure.
Archive commands, exit codes/logs, seeds/config, data roles/leak checks, software
and hardware tests, raw measurements, figures, SHA256 and Git revisions.
Seal this document and config before measurements. Seal selected policies
before CIC, and final results before paper interpretation. Refuse overwrites.
Missing hardware or independent data must read BLOCKED, never fabricated PASS.
After the registered currently executable work is exhausted, freeze P15,
retain unresolved external verification as such, build the P8–P15 evidence
index and complete the Chinese SCI manuscript (English when feasible).
