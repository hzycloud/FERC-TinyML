#include "ferc_policy.h"

#include <stddef.h>

static uint64_t divmod_u64(uint64_t numerator, uint64_t denominator,
                           uint64_t *remainder) {
    if (denominator == 0) {
        *remainder = 0;
        return 0;
    }
    uint64_t quotient = 0;
    uint64_t running = 0;
    for (int8_t bit=63; bit>=0; --bit) {
        running = (running << 1) | ((numerator >> bit) & 1U);
        if (running >= denominator) {
            running -= denominator;
            quotient |= (1ULL << bit);
        }
    }
    *remainder = running;
    return quotient;
}

static int32_t round_div_i64(int64_t numerator, int32_t denominator) {
    if (denominator <= 0) return 0;
    uint64_t magnitude;
    if (numerator >= 0) {
        magnitude = (uint64_t)numerator;
    } else {
        magnitude = (uint64_t)(-(numerator + 1)) + 1U;
    }
    magnitude += (uint32_t)denominator / 2U;
    uint64_t remainder;
    uint64_t quotient = divmod_u64(
        magnitude, (uint32_t)denominator, &remainder);
    (void)remainder;
    return numerator >= 0 ? (int32_t)quotient : -(int32_t)quotient;
}

static int32_t linear_q15(const int32_t *features, const int32_t *weights,
                          uint8_t count, int32_t bias) {
    int64_t accumulator = (int64_t)bias * FERC_POLICY_Q15_ONE;
    for (uint8_t i=0; i<count; ++i) {
        accumulator += (int64_t)features[i] * weights[i];
    }
    return round_div_i64(accumulator, FERC_POLICY_Q15_ONE);
}

static int32_t tanh_q15(int32_t value) {
    const int32_t limit = 10 * FERC_POLICY_Q15_ONE;
    const int32_t step = FERC_POLICY_Q15_ONE / 8;
    if (value <= -limit) return -FERC_POLICY_Q15_ONE;
    if (value >= limit) return FERC_POLICY_Q15_ONE;
    int32_t index = round_div_i64(
        (int64_t)value + limit, step);
    return ferc_policy_tanh_lut_q15[index];
}

static int32_t entropy_q15(const uint8_t *evidence, int32_t scale_q15) {
    int64_t alpha[FERC_CLASSES];
    int64_t raw[FERC_CLASSES];
    int32_t q8[FERC_CLASSES];
    uint8_t used[FERC_CLASSES] = {0,0,0,0,0,0};
    int64_t total = 0;
    for (uint8_t i=0; i<FERC_CLASSES; ++i) {
        alpha[i] = (
            (int64_t)evidence[i] * scale_q15
            + FERC_POLICY_Q15_ONE);
        raw[i] = alpha[i] * 256;
        total += alpha[i];
    }
    int32_t assigned = 0;
    for (uint8_t i=0; i<FERC_CLASSES; ++i) {
        uint64_t remainder;
        q8[i] = (int32_t)divmod_u64(
            (uint64_t)raw[i], (uint64_t)total, &remainder);
        assigned += q8[i];
    }
    while (assigned < 256) {
        uint8_t best = 0;
        uint64_t best_remainder = 0;
        for (uint8_t i=0; i<FERC_CLASSES; ++i) {
            uint64_t quotient;
            uint64_t remainder;
            quotient = divmod_u64(
                (uint64_t)raw[i], (uint64_t)total, &remainder);
            (void)quotient;
            if (!used[i] && (best_remainder == 0 ||
                             remainder > best_remainder)) {
                best = i;
                best_remainder = remainder;
            }
        }
        q8[best]++;
        used[best] = 1;
        assigned++;
    }
    int64_t sum = 0;
    for (uint8_t i=0; i<FERC_CLASSES; ++i) {
        sum += ferc_policy_entropy_lut[q8[i]];
    }
    return round_div_i64(
        sum * FERC_POLICY_Q15_ONE,
        FERC_POLICY_ENTROPY_DENOMINATOR);
}

static void base_decision(const uint8_t *evidence, uint8_t exit_index,
                           int32_t *base_score, uint8_t *prediction) {
    int64_t total = 0;
    for (uint8_t i=0; i<FERC_CLASSES; ++i)
        total += (int64_t)evidence[i] *
            ferc_policy_head_output_scale_q15[exit_index] + FERC_POLICY_Q15_ONE;
    int32_t best = -1;
    uint8_t best_index = 0;
    for (uint8_t i=0; i<FERC_CLASSES; ++i) {
        int64_t alpha = (int64_t)evidence[i] *
            ferc_policy_head_output_scale_q15[exit_index] + FERC_POLICY_Q15_ONE;
        int32_t probability = round_div_i64(alpha * FERC_POLICY_Q15_ONE, total);
        if (probability > best) { best=probability; best_index=i; }
    }
    *base_score = FERC_POLICY_Q15_ONE - best;
    *prediction = best_index;
}

static void build_features(const uint8_t *evidence, uint8_t exit_index,
                           int32_t previous_base, int32_t *features,
                           int32_t *base_score, uint8_t *prediction) {
    int32_t probability[FERC_CLASSES];
    int64_t alpha[FERC_CLASSES];
    int64_t total = 0;
    for (uint8_t i=0; i<FERC_CLASSES; ++i) {
        alpha[i] = (
            (int64_t)evidence[i] *
            ferc_policy_head_output_scale_q15[exit_index]
            + FERC_POLICY_Q15_ONE);
        total += alpha[i];
    }
    uint8_t best_index = 0;
    int32_t best = -1;
    int32_t second = 0;
    uint8_t set_size = 0;
    for (uint8_t i=0; i<FERC_CLASSES; ++i) {
        probability[i] = round_div_i64(
            alpha[i] * FERC_POLICY_Q15_ONE,
            total);
        if (probability[i] > best) {
            second = best;
            best = probability[i];
            best_index = i;
        } else if (probability[i] > second) {
            second = probability[i];
        }
        int32_t nonconformity = FERC_POLICY_Q15_ONE - probability[i];
        if (nonconformity <= ferc_policy_qhats_q15[exit_index]) set_size++;
    }
    int32_t base = FERC_POLICY_Q15_ONE - best;
    int32_t ignorance = round_div_i64(
        (int64_t)FERC_POLICY_CLASSES *
        FERC_POLICY_Q15_ONE * FERC_POLICY_Q15_ONE,
        total);
    if (ignorance > FERC_POLICY_Q15_ONE) {
        ignorance = FERC_POLICY_Q15_ONE;
    }
    int32_t cost_span = ferc_policy_costs[2] - ferc_policy_costs[0];
    int32_t continuation = 0;
    if (exit_index < 2) {
        continuation = round_div_i64(
            (int64_t)(ferc_policy_costs[exit_index + 1] -
                      ferc_policy_costs[exit_index]) *
            FERC_POLICY_Q15_ONE,
            cost_span);
    }
    int32_t remaining = round_div_i64(
        (int64_t)(FERC_POLICY_BUDGET_MACS -
                  ferc_policy_costs[exit_index]) *
        FERC_POLICY_Q15_ONE,
        cost_span);
    if (remaining < 0) remaining = 0;
    if (remaining > FERC_POLICY_Q15_ONE) {
        remaining = FERC_POLICY_Q15_ONE;
    }
    features[0] = base;
    features[1] = entropy_q15(
        evidence, ferc_policy_head_output_scale_q15[exit_index]);
    features[2] = ignorance;
    features[3] = round_div_i64(
        (int64_t)set_size * FERC_POLICY_Q15_ONE,
        FERC_POLICY_CLASSES);
    features[4] = set_size == 1 ? FERC_POLICY_Q15_ONE : 0;
    features[5] = best - second;
    features[6] = previous_base;
    features[7] = continuation;
    features[8] = remaining;
    *base_score = base;
    *prediction = best_index;
}

static int32_t correction_q15(uint8_t exit_index,
                              const int32_t *features,
                              int32_t base_score,
                              int32_t *logit_out) {
    if (exit_index >= 2) {
        *logit_out = 0;
        return base_score;
    }
    int32_t logit = linear_q15(
        features,
        &ferc_policy_corrector_weights_q15[exit_index * 9],
        9,
        ferc_policy_corrector_biases_q15[exit_index]);
    *logit_out = logit;
    int32_t delta = round_div_i64(
        (int64_t)tanh_q15(logit) * ferc_policy_correction_scale_q15,
        FERC_POLICY_Q15_ONE);
    int32_t corrected = base_score + delta;
    if (corrected < 0) corrected = 0;
    if (corrected > FERC_POLICY_Q15_ONE) {
        corrected = FERC_POLICY_Q15_ONE;
    }
    return corrected;
}

static int32_t terminal_logit_q15(const int32_t *features,
                                  uint8_t exit_index) {
    int32_t augmented[12];
    for (uint8_t i=0; i<9; ++i) augmented[i] = features[i];
    augmented[9] = 0;
    augmented[10] = 0;
    augmented[11] = 0;
    augmented[9 + exit_index] = FERC_POLICY_Q15_ONE;
    return linear_q15(
        augmented, ferc_policy_risk_weights_q15, 12,
        ferc_policy_risk_bias_q15);
}

uint8_t ferc_policy_can_continue_q15(uint8_t exit_index) {
    return exit_index + 1U < FERC_EXITS &&
        ferc_policy_costs[exit_index + 1U] <= FERC_POLICY_BUDGET_MACS;
}

uint8_t ferc_policy_continue_q15(uint8_t corrected, uint8_t exit_index,
                                 int32_t score) {
    int32_t threshold = corrected
        ? ferc_policy_corrected_route_threshold_q15
        : ferc_policy_base_route_threshold_q15;
    return ferc_policy_can_continue_q15(exit_index) && score > threshold;
}

uint8_t ferc_policy_accept_q15(uint8_t corrected, int32_t terminal_score) {
    uint8_t index = corrected ? 1U : 0U;
    return !ferc_policy_cic_null[index] &&
        terminal_score <= ferc_policy_cic_thresholds_logit_q15[index];
}

__attribute__((weak)) uint32_t ferc_policy_cycles(void) {
    return 0;
}

static void fill_variant(ferc_variant_result *variant,
                         uint8_t exit_index, uint8_t prediction,
                         uint8_t accepted, uint8_t score_calls,
                         int32_t terminal_score, uint32_t cycles) {
    variant->exit_index = exit_index;
    variant->prediction = prediction;
    variant->accepted = accepted;
    variant->score_calls = score_calls;
    variant->terminal_score_q15 = terminal_score;
    variant->backbone_macs = ferc_policy_costs[exit_index];
    variant->cycles = cycles;
}

int ferc_policy_run_selected(const uint8_t *input_q, uint8_t mode,
                             ferc_selected_result *result) {
    if (input_q == NULL || result == NULL || mode > FERC_MODE_FULL) return -1;
    uint32_t start = ferc_policy_cycles();
    if (mode == FERC_MODE_FULL) {
        if (ferc_forward_final(input_q, result->evidence)) return -2;
        uint8_t best = 0;
        for (uint8_t i=1; i<FERC_CLASSES; ++i) {
            if (result->evidence[i] > result->evidence[best]) best=i;
        }
        fill_variant(&result->decision, 2, best, 1, 0, 0, 0);
        result->decision.backbone_macs -=
            FERC_CLASSES * (FERC_STAGE0_CHANNELS + FERC_STAGE1_CHANNELS);
    } else {
        uint8_t corrected = mode == FERC_MODE_B1 || mode == FERC_MODE_P;
        uint8_t gated = mode == FERC_MODE_B2 || mode == FERC_MODE_P;
        int32_t previous_base = 0;
        int32_t features[FERC_POLICY_FEATURES];
        ferc_sequence_begin(input_q);
        for (uint8_t exit_index=0; exit_index<FERC_EXITS; ++exit_index) {
            if (ferc_sequence_exit(exit_index, result->evidence)) return -2;
            int32_t base, correction_logit;
            uint8_t prediction;
            int32_t history_base = previous_base;
            if (corrected) {
                build_features(result->evidence, exit_index, history_base,
                               features, &base, &prediction);
            } else {
                base_decision(result->evidence, exit_index, &base, &prediction);
            }
            previous_base = base;
            int32_t score = corrected
                ? correction_q15(exit_index, features, base, &correction_logit)
                : base;
            if (ferc_policy_continue_q15(corrected, exit_index, score))
                continue;
            /* A base route needs the full feature vector only for its CIC gate.
               Do not charge unused EEFP feature construction to B0/B2 exits. */
            if (gated && !corrected)
                build_features(result->evidence, exit_index, history_base,
                               features, &base, &prediction);
            int32_t terminal = gated ? terminal_logit_q15(features, exit_index) : 0;
            uint8_t accepted = !gated ||
                ferc_policy_accept_q15(corrected, terminal);
            fill_variant(&result->decision, exit_index, prediction, accepted,
                         exit_index + 1, terminal, 0);
            break;
        }
    }
    /* Include routing, final risk score, gate and result construction. */
    result->decision.cycles = ferc_policy_cycles() - start;
    return 0;
}

int ferc_policy_run(const uint8_t *input_q, ferc_policy_result *result) {
    if (input_q == NULL || result == NULL) return -1;
    result->status = 1;
    for (uint8_t i=0; i<FERC_EXITS; ++i) {
        result->predictions[i] = 0;
        result->base_scores_q15[i] = 0;
        result->corrected_scores_q15[i] = 0;
        result->prefix_cycles[i] = 0;
        for (uint8_t j=0; j<FERC_CLASSES; ++j) {
            result->evidence[i][j] = 0;
        }
        for (uint8_t j=0; j<FERC_POLICY_FEATURES; ++j) {
            result->features_q15[i][j] = 0;
        }
    }
    result->corrector_logits_q15[0] = 0;
    result->corrector_logits_q15[1] = 0;
    uint32_t window_start = ferc_policy_cycles();
    uint8_t base_exit = 2;
    uint8_t corrected_exit = 2;
    uint8_t base_active = 1;
    uint8_t corrected_active = 1;
    uint8_t base_calls = 0;
    uint8_t corrected_calls = 0;
    int32_t base_terminal = 0;
    int32_t corrected_terminal = 0;
    int32_t correction_logit_sink = 0;
    uint32_t base_route_cycles = 0;
    uint32_t corrected_route_cycles = 0;
    uint32_t base_gate_cycles = 0;
    uint32_t corrected_gate_cycles = 0;
    int32_t previous_base = 0;

    ferc_sequence_begin(input_q);
    for (uint8_t exit_index=0; exit_index<3; ++exit_index) {
        if (ferc_sequence_exit(exit_index, result->evidence[exit_index]) != 0) {
            return -2;
        }
        result->prefix_cycles[exit_index] =
            ferc_policy_cycles() - window_start;
        build_features(
            result->evidence[exit_index], exit_index, previous_base,
            result->features_q15[exit_index],
            &result->base_scores_q15[exit_index],
            &result->predictions[exit_index]);
        result->corrected_scores_q15[exit_index] = correction_q15(
            exit_index,
            result->features_q15[exit_index],
            result->base_scores_q15[exit_index],
            exit_index < 2
                ? &result->corrector_logits_q15[exit_index]
                : &correction_logit_sink);
        previous_base = result->base_scores_q15[exit_index];

        uint8_t can_continue = ferc_policy_can_continue_q15(exit_index);
        if (base_active) {
            base_calls++;
            if (!can_continue ||
                result->base_scores_q15[exit_index] <=
                    ferc_policy_base_route_threshold_q15) {
                base_exit = exit_index;
                base_active = 0;
                base_route_cycles = ferc_policy_cycles() - window_start;
                base_terminal = terminal_logit_q15(
                    result->features_q15[exit_index], exit_index);
                base_gate_cycles = ferc_policy_cycles() - window_start;
            }
        }
        if (corrected_active) {
            corrected_calls++;
            if (!can_continue ||
                result->corrected_scores_q15[exit_index] <=
                    ferc_policy_corrected_route_threshold_q15) {
                corrected_exit = exit_index;
                corrected_active = 0;
                corrected_route_cycles = ferc_policy_cycles() - window_start;
                corrected_terminal = terminal_logit_q15(
                    result->features_q15[exit_index], exit_index);
                corrected_gate_cycles = ferc_policy_cycles() - window_start;
            }
        }
        if (!base_active && !corrected_active) break;
    }

    uint8_t base_predictions = result->predictions[base_exit];
    uint8_t corrected_predictions = result->predictions[corrected_exit];
    uint8_t base_accept = ferc_policy_accept_q15(0, base_terminal);
    uint8_t corrected_accept = ferc_policy_accept_q15(1, corrected_terminal);
    fill_variant(
        &result->B0, base_exit, base_predictions, 1, base_calls,
        0, base_route_cycles);
    fill_variant(
        &result->B1, corrected_exit, corrected_predictions, 1,
        corrected_calls, 0, corrected_route_cycles);
    fill_variant(
        &result->B2, base_exit, base_predictions, base_accept, base_calls,
        base_terminal, base_gate_cycles);
    fill_variant(
        &result->P, corrected_exit, corrected_predictions,
        corrected_accept, corrected_calls, corrected_terminal,
        corrected_gate_cycles);
    result->status = 0;
    return 0;
}
