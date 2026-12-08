#include "ferc_engine.h"
#include "ferc_policy.h"
#include "golden_data.h"
#include <stdio.h>
#include <stdint.h>

static int same(const uint8_t *a,const uint8_t *b,uint32_t n) {
    for (uint32_t i=0;i<n;i++) if (a[i]!=b[i]) return 0;
    return 1;
}

static int same_i32(const int32_t *a,const int32_t *b,uint32_t n) {
    for (uint32_t i=0;i<n;i++) if (a[i]!=b[i]) return 0;
    return 1;
}

int main(void) {
    uint8_t chosen[FERC_CLASSES];
    static const uint16_t stage_lengths[3] = {
        FERC_STAGE0_CHANNELS*FERC_STAGE0_WIDTH,
        FERC_STAGE1_CHANNELS*FERC_STAGE1_WIDTH,
        FERC_STAGE2_CHANNELS*FERC_STAGE2_WIDTH
    };
    const uint8_t *golden_stages[3] = {
        ferc_golden_stage0,ferc_golden_stage1,ferc_golden_stage2
    };
    const uint8_t *golden_heads[3] = {
        ferc_golden_head0,ferc_golden_head1,ferc_golden_head2
    };
    if (ferc_debug_requantize(1, 1<<30, 127) != 128) return 1;
    if (ferc_debug_requantize(-1, 1<<30, 127) != 126) return 2;
    if (ferc_debug_requantize(INT32_MAX, INT32_MAX, 127) != 255) return 3;
    if (ferc_debug_requantize(INT32_MIN, INT32_MAX, 127) != 0) return 4;
    for (uint16_t n=0;n<FERC_GOLDEN_COUNT;n++) {
        uint8_t outputs[FERC_EXITS][FERC_CLASSES];
        const uint8_t *input=&ferc_golden_inputs[n*FERC_INPUT_VALUES];
        ferc_forward_all(input,outputs);
        for (uint8_t e=0;e<FERC_EXITS;e++) {
            if (!same(ferc_debug_stage(e),&golden_stages[e][n*stage_lengths[e]],stage_lengths[e])) return 10+e;
            if (!same(outputs[e],&golden_heads[e][n*FERC_CLASSES],FERC_CLASSES)) return 20+e;
        }
        for (uint8_t e=0;e<FERC_EXITS;e++) {
            if (ferc_forward_exit(input,e,chosen)!=0) return 30+e;
            if (!same(chosen,&golden_heads[e][n*FERC_CLASSES],FERC_CLASSES)) return 40+e;
        }
    }
    if (ferc_forward_exit(0,0,chosen) != -1) return 50;
    if (ferc_forward_exit(ferc_golden_inputs,3,chosen) != -1) return 51;
    for (uint16_t n=0;n<FERC_GOLDEN_COUNT;n++) {
        ferc_policy_result result;
        const uint8_t *input=&ferc_golden_inputs[n*FERC_INPUT_VALUES];
        if (ferc_policy_run(input,&result) != 0) return 60;
        const ferc_variant_result *variants[4] = {
            &result.B0,&result.B1,&result.B2,&result.P
        };
        for (uint8_t v=0;v<4;v++) {
            if (variants[v]->exit_index !=
                ferc_policy_golden_exit[v][n]) {
                printf("exit mismatch sample=%u variant=%u actual=%u "
                       "expected=%u\n",
                       n, v, variants[v]->exit_index,
                       ferc_policy_golden_exit[v][n]);
                return 90 + n * 10 + v;
            }
            if (variants[v]->prediction !=
                ferc_policy_golden_label[v][n]) return 66;
            uint8_t expected_exit=ferc_policy_golden_exit[v][n];
            if (!same_i32(
                    result.features_q15[expected_exit],
                    ferc_policy_golden_features_q15[n][expected_exit],9)) {
                printf("feature mismatch sample=%u variant=%u exit=%u\n",
                       n,v,expected_exit);
                for (uint8_t f=0;f<9;f++) {
                    printf("f%u=%ld/%ld\n",f,
                        (long)result.features_q15[expected_exit][f],
                        (long)ferc_policy_golden_features_q15[n][expected_exit][f]);
                }
                return 71;
            }
            if ((v == 1 || v == 3) && expected_exit < 2 &&
                result.corrector_logits_q15[expected_exit] !=
                    ferc_policy_golden_corrector_logits_q15[n][expected_exit]) {
                printf("logit mismatch sample=%u variant=%u exit=%u "
                       "actual=%ld expected=%ld\n",
                       n, v, expected_exit,
                       (long)result.corrector_logits_q15[expected_exit],
                       (long)ferc_policy_golden_corrector_logits_q15[
                           n][expected_exit]);
                return 70;
            }
            int32_t expected_score=(v==0 || v==2)
                ? ferc_policy_golden_base_score_q15[n][expected_exit]
                : ferc_policy_golden_corrected_score_q15[n][expected_exit];
            int32_t actual_score=(v==0||v==2)
                ? result.base_scores_q15[expected_exit]
                : result.corrected_scores_q15[expected_exit];
            if (actual_score != expected_score) {
                printf("score mismatch sample=%u variant=%u exit=%u actual=%ld "
                       "expected=%ld base=%ld expected_base=%ld logit=%ld\n",
                       n, v, expected_exit, (long)actual_score,
                       (long)expected_score,
                       (long)result.base_scores_q15[expected_exit],
                       (long)ferc_policy_golden_base_score_q15[n][expected_exit],
                       (long)result.corrector_logits_q15[expected_exit]);
                return 180 + n * 10 + v;
            }
            if (variants[v]->accepted !=
                ferc_policy_golden_accept[v][n]) return 67;
            if (variants[v]->terminal_score_q15 !=
                ferc_policy_golden_terminal_score_q15[v][n]) {
                return 130 + n * 10 + v;
            }
            if (variants[v]->backbone_macs !=
                ferc_policy_golden_backbone_macs[v][n]) return 69;
            if (variants[v]->score_calls !=
                ferc_policy_golden_score_calls[v][n]) return 70;
        }
    }
    ferc_debug_reset();
    return 0;
}
