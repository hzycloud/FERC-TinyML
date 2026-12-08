#ifndef FERC_POLICY_H
#define FERC_POLICY_H

#include <stdint.h>

#include "ferc_engine.h"
#include "policy_data.h"

typedef struct {
    uint8_t exit_index;
    uint8_t prediction;
    uint8_t accepted;
    uint8_t score_calls;
    int32_t terminal_score_q15;
    uint32_t backbone_macs;
    uint32_t cycles;
} ferc_variant_result;

typedef struct {
    uint8_t status;
    uint8_t evidence[FERC_EXITS][FERC_CLASSES];
    uint8_t predictions[FERC_EXITS];
    int32_t base_scores_q15[FERC_EXITS];
    int32_t corrected_scores_q15[FERC_EXITS];
    int32_t corrector_logits_q15[FERC_EXITS - 1];
    int32_t features_q15[FERC_EXITS][FERC_POLICY_FEATURES];
    uint32_t prefix_cycles[FERC_EXITS];
    uint32_t clock_hz;
    ferc_variant_result B0;
    ferc_variant_result B1;
    ferc_variant_result B2;
    ferc_variant_result P;
} ferc_policy_result;

int ferc_policy_run(const uint8_t *input_q, ferc_policy_result *result);

/* Deployment-decision primitives shared by firmware and host boundary tests. */
uint8_t ferc_policy_can_continue_q15(uint8_t exit_index);
uint8_t ferc_policy_continue_q15(uint8_t corrected, uint8_t exit_index,
                                 int32_t score);
uint8_t ferc_policy_accept_q15(uint8_t corrected, int32_t terminal_score);

enum {
    FERC_MODE_B0 = 0, FERC_MODE_B1 = 1, FERC_MODE_B2 = 2,
    FERC_MODE_P = 3, FERC_MODE_FULL = 4
};
typedef struct {
    ferc_variant_result decision;
    uint8_t evidence[FERC_CLASSES];
} ferc_selected_result;

/* Independent timing path. UART/preprocessing are outside this call.
   The legacy shared trace above remains for diagnostics, not matched timing. */
int ferc_policy_run_selected(const uint8_t *input_q, uint8_t mode,
                             ferc_selected_result *result);

#endif
