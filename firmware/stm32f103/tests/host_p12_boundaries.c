#include "ferc_policy.h"
#include "policy_data.h"

#include <stdio.h>

int main(void) {
    const int32_t base = ferc_policy_base_route_threshold_q15;
    const int32_t corrected = ferc_policy_corrected_route_threshold_q15;
    const int32_t base_cic = ferc_policy_cic_thresholds_logit_q15[0];
    const int32_t corrected_cic = ferc_policy_cic_thresholds_logit_q15[1];

    if (ferc_policy_continue_q15(0, 0, base)) return 1;
    if (ferc_policy_continue_q15(0, 0, base + 1) !=
        ferc_policy_can_continue_q15(0)) return 2;
    if (ferc_policy_continue_q15(1, 0, corrected)) return 3;
    if (ferc_policy_continue_q15(1, 0, corrected - 1)) return 4;
    if (ferc_policy_continue_q15(0, FERC_EXITS - 1, base + 1)) return 5;
    if (ferc_policy_can_continue_q15(FERC_EXITS - 1)) return 6;

    if (ferc_policy_accept_q15(0, base_cic) !=
        (uint8_t)!ferc_policy_cic_null[0]) return 7;
    if (ferc_policy_accept_q15(1, corrected_cic) !=
        (uint8_t)!ferc_policy_cic_null[1]) return 8;
    if (!ferc_policy_cic_null[0] &&
        ferc_policy_accept_q15(0, base_cic + 1)) return 9;
    if (!ferc_policy_cic_null[1] &&
        ferc_policy_accept_q15(1, corrected_cic + 1)) return 10;

    puts("PASS: P12 threshold equality, rejection, budget and deepest-exit boundaries");
    return 0;
}
