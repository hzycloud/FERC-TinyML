#include "ferc_policy.h"
#include "golden_data.h"
#include <stdio.h>
#include <string.h>

static int compare(const uint8_t *input) {
    ferc_policy_result trace;
    ferc_selected_result selected;
    uint8_t expected[FERC_EXITS][FERC_CLASSES];
    ferc_forward_all(input, expected);
    ferc_debug_reset();
    if (ferc_forward_final(input, selected.evidence) != 0) return 1;
    if (memcmp(selected.evidence, expected[2], FERC_CLASSES)) return 2;
    for (unsigned i=0; i<FERC_STAGE0_CHANNELS; ++i)
        if (ferc_debug_pooled(0)[i]) return 3;
    for (unsigned i=0; i<FERC_STAGE1_CHANNELS; ++i)
        if (ferc_debug_pooled(1)[i]) return 4;
    if (ferc_sequence_exit(1, selected.evidence) == 0) return 5;
    if (ferc_policy_run(input, &trace) != 0) return 6;
    const ferc_variant_result *variants[] = {
        &trace.B0, &trace.B1, &trace.B2, &trace.P
    };
    for (uint8_t mode=0; mode<5; ++mode) {
        if (ferc_policy_run_selected(input, mode, &selected)) return 7;
        const ferc_variant_result *v = &selected.decision;
        if (mode < 4) {
            const ferc_variant_result *e = variants[mode];
            if (v->exit_index != e->exit_index ||
                v->prediction != e->prediction ||
                v->accepted != e->accepted ||
                v->score_calls != e->score_calls ||
                v->terminal_score_q15 != e->terminal_score_q15 ||
                v->backbone_macs != e->backbone_macs) return 8;
        } else {
            uint8_t best = 0;
            for (uint8_t i=1; i<FERC_CLASSES; ++i)
                if (expected[2][i] > expected[2][best]) best=i;
            if (v->exit_index != 2 || v->prediction != best ||
                v->accepted != 1 || v->score_calls != 0 ||
                v->terminal_score_q15 != 0 || v->backbone_macs != 74384)
                return 9;
        }
        if (memcmp(selected.evidence, expected[v->exit_index], FERC_CLASSES))
            return 10;
    }
    return 0;
}

int main(void) {
    ferc_selected_result result;
    uint8_t input[FERC_INPUT_VALUES] = {0};
    if (ferc_forward_final(0, result.evidence) == 0 ||
        ferc_forward_final(input, 0) == 0 ||
        ferc_policy_run_selected(0, FERC_MODE_FULL, &result) == 0 ||
        ferc_policy_run_selected(input, FERC_MODE_FULL, 0) == 0 ||
        ferc_policy_run_selected(input, 5, &result) == 0) return 11;
    for (unsigned i=0; i<FERC_GOLDEN_COUNT; ++i) {
        int code = compare(&ferc_golden_inputs[i * FERC_INPUT_VALUES]);
        if (code) { printf("golden %u failed: %d\n", i, code); return code; }
    }
    /* Deterministic stress inputs cover repeat calls and changing exit paths;
       they are implementation checks, not dataset accuracy experiments. */
    uint32_t state = 42;
    for (unsigned sample=0; sample<32; ++sample) {
        for (unsigned i=0; i<FERC_INPUT_VALUES; ++i) {
            state = 1664525U * state + 1013904223U;
            input[i] = (uint8_t)(state >> 24);
        }
        int code = compare(input);
        if (code) { printf("stress %u failed: %d\n", sample, code); return code; }
    }
    puts("PASS: 4 golden + 32 stress inputs, five independent modes");
    return 0;
}
