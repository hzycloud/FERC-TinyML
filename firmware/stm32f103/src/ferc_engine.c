#include "ferc_engine.h"

static uint8_t stage0[FERC_STAGE0_CHANNELS * FERC_STAGE0_WIDTH];
static uint8_t stage1[FERC_STAGE1_CHANNELS * FERC_STAGE1_WIDTH];
static uint8_t stage2[FERC_STAGE2_CHANNELS * FERC_STAGE2_WIDTH];
static uint8_t pooled0[FERC_STAGE0_CHANNELS];
static uint8_t pooled1[FERC_STAGE1_CHANNELS];
static uint8_t pooled2[FERC_STAGE2_CHANNELS];
static uint8_t evidence0[FERC_CLASSES];
static uint8_t evidence1[FERC_CLASSES];
static uint8_t evidence2[FERC_CLASSES];
static const uint8_t *sequence_input;
static int8_t sequence_next_exit;

int ferc_debug_requantize(int64_t accumulator, int32_t multiplier,
                          uint8_t output_zero) {
    int64_t product = accumulator * (int64_t)multiplier;
    int64_t value;
    if (product >= 0) {
        value = (product + (1LL << 30)) >> 31;
    } else {
        value = -(((-product) + (1LL << 30)) >> 31);
    }
    value += output_zero;
    if (value < 0) return 0;
    if (value > 255) return 255;
    return (uint8_t)value;
}

static void conv5_stride2(const uint8_t *input, uint8_t input_channels,
                          uint16_t input_width, uint8_t input_zero,
                          const int8_t *weight, const int32_t *bias,
                          const int32_t *multiplier, uint8_t output_channels,
                          uint8_t output_zero, uint8_t *output) {
    uint16_t output_width = (input_width - 1) / 2 + 1;
    for (uint8_t oc = 0; oc < output_channels; ++oc) {
        for (uint16_t ox = 0; ox < output_width; ++ox) {
            int64_t acc = bias[oc];
            for (uint8_t ic = 0; ic < input_channels; ++ic) {
                for (uint8_t k = 0; k < 5; ++k) {
                    int32_t ix = (int32_t)(2 * ox + k) - 2;
                    if (ix < 0 || ix >= (int32_t)input_width) continue;
                    int32_t q = (int32_t)input[ic * input_width + ix] - input_zero;
                    int32_t w = weight[(oc * input_channels + ic) * 5 + k];
                    acc += (int64_t)q * (int64_t)w;
                }
            }
            output[oc * output_width + ox] =
                (uint8_t)ferc_debug_requantize(acc, multiplier[oc], output_zero);
        }
    }
}

static void average_pool(const uint8_t *input, uint8_t channels,
                         uint16_t width, uint8_t *output) {
    for (uint8_t c = 0; c < channels; ++c) {
        uint32_t sum = 0;
        for (uint16_t x = 0; x < width; ++x) sum += input[c * width + x];
        output[c] = (uint8_t)((sum + width / 2) / width);
    }
}

static void quantized_linear_relu(const uint8_t *input, uint8_t input_channels,
                                  uint8_t input_zero, const int8_t *weight,
                                  const int32_t *bias,
                                  const int32_t *multiplier,
                                  uint8_t output_zero, uint8_t *output) {
    for (uint8_t oc = 0; oc < FERC_CLASSES; ++oc) {
        int64_t acc = bias[oc];
        for (uint8_t ic = 0; ic < input_channels; ++ic) {
            int32_t q = (int32_t)input[ic] - input_zero;
            int32_t w = weight[oc * input_channels + ic];
            acc += (int64_t)q * (int64_t)w;
        }
        output[oc] = (uint8_t)ferc_debug_requantize(
            acc, multiplier[oc], output_zero);
    }
}

void ferc_debug_reset(void) {
    for (uint16_t i=0; i<sizeof(stage0); ++i) stage0[i]=0;
    for (uint16_t i=0; i<sizeof(stage1); ++i) stage1[i]=0;
    for (uint16_t i=0; i<sizeof(stage2); ++i) stage2[i]=0;
    for (uint8_t i=0; i<FERC_STAGE0_CHANNELS; ++i) pooled0[i]=0;
    for (uint8_t i=0; i<FERC_STAGE1_CHANNELS; ++i) pooled1[i]=0;
    for (uint8_t i=0; i<FERC_STAGE2_CHANNELS; ++i) pooled2[i]=0;
    for (uint8_t i=0; i<FERC_CLASSES; ++i) evidence0[i]=evidence1[i]=evidence2[i]=0;
    sequence_input=0;
    sequence_next_exit=-1;
}

void ferc_sequence_begin(const uint8_t *input_q) {
    sequence_input=input_q;
    sequence_next_exit=0;
}

int ferc_sequence_exit(uint8_t exit_index,
                       uint8_t evidence[FERC_CLASSES]) {
    if (sequence_input == 0 || evidence == 0 ||
        exit_index >= FERC_EXITS || exit_index != sequence_next_exit) {
        return -1;
    }
    if (exit_index == 0) {
        conv5_stride2(sequence_input, FERC_INPUT_CHANNELS, FERC_INPUT_WIDTH,
                      FERC_INPUT_ZERO_POINT, ferc_stage0_weight,
                      ferc_stage0_bias, ferc_stage0_multiplier,
                      FERC_STAGE0_CHANNELS, 0, stage0);
        average_pool(stage0, FERC_STAGE0_CHANNELS, FERC_STAGE0_WIDTH, pooled0);
        quantized_linear_relu(pooled0, FERC_STAGE0_CHANNELS, 0,
                              ferc_head0_weight, ferc_head0_bias,
                              ferc_head0_multiplier,
                              ferc_head_output_zero[0], evidence0);
        for (uint8_t i=0; i<FERC_CLASSES; ++i) evidence[i]=evidence0[i];
    } else if (exit_index == 1) {
        conv5_stride2(stage0, FERC_STAGE0_CHANNELS, FERC_STAGE0_WIDTH, 0,
                      ferc_stage1_weight, ferc_stage1_bias,
                      ferc_stage1_multiplier, FERC_STAGE1_CHANNELS, 0,
                      stage1);
        average_pool(stage1, FERC_STAGE1_CHANNELS, FERC_STAGE1_WIDTH, pooled1);
        quantized_linear_relu(pooled1, FERC_STAGE1_CHANNELS, 0,
                              ferc_head1_weight, ferc_head1_bias,
                              ferc_head1_multiplier,
                              ferc_head_output_zero[1], evidence1);
        for (uint8_t i=0; i<FERC_CLASSES; ++i) evidence[i]=evidence1[i];
    } else {
        conv5_stride2(stage1, FERC_STAGE1_CHANNELS, FERC_STAGE1_WIDTH, 0,
                      ferc_stage2_weight, ferc_stage2_bias,
                      ferc_stage2_multiplier, FERC_STAGE2_CHANNELS, 0,
                      stage2);
        average_pool(stage2, FERC_STAGE2_CHANNELS, FERC_STAGE2_WIDTH, pooled2);
        quantized_linear_relu(pooled2, FERC_STAGE2_CHANNELS, 0,
                              ferc_head2_weight, ferc_head2_bias,
                              ferc_head2_multiplier,
                              ferc_head_output_zero[2], evidence2);
        for (uint8_t i=0; i<FERC_CLASSES; ++i) evidence[i]=evidence2[i];
    }
    sequence_next_exit++;
    return 0;
}

int ferc_forward_exit(const uint8_t *input_q, uint8_t exit_index,
                      uint8_t evidence[FERC_CLASSES]) {
    if (input_q == 0 || evidence == 0 || exit_index >= FERC_EXITS) return -1;
    ferc_sequence_begin(input_q);
    uint8_t current[FERC_CLASSES];
    for (uint8_t i=0; i<=exit_index; ++i) {
        if (ferc_sequence_exit(i,current) != 0) return -1;
    }
    for (uint8_t i=0; i<FERC_CLASSES; ++i) evidence[i]=current[i];
    return 0;
}

void ferc_forward_all(const uint8_t *input_q,
                      uint8_t evidence[FERC_EXITS][FERC_CLASSES]) {
    ferc_sequence_begin(input_q);
    for (uint8_t exit_index=0; exit_index<FERC_EXITS; ++exit_index) {
        if (ferc_sequence_exit(exit_index,evidence[exit_index]) != 0) {
            for (uint8_t i=0; i<FERC_EXITS; ++i) {
                for (uint8_t j=0; j<FERC_CLASSES; ++j) evidence[i][j]=0;
            }
            return;
        }
    }
}

int ferc_forward_final(const uint8_t *input_q,
                       uint8_t evidence[FERC_CLASSES]) {
    sequence_input = 0;
    sequence_next_exit = -1;
    if (input_q == 0 || evidence == 0) return -1;
    conv5_stride2(input_q, FERC_INPUT_CHANNELS, FERC_INPUT_WIDTH,
                  FERC_INPUT_ZERO_POINT, ferc_stage0_weight,
                  ferc_stage0_bias, ferc_stage0_multiplier,
                  FERC_STAGE0_CHANNELS, 0, stage0);
    conv5_stride2(stage0, FERC_STAGE0_CHANNELS, FERC_STAGE0_WIDTH, 0,
                  ferc_stage1_weight, ferc_stage1_bias,
                  ferc_stage1_multiplier, FERC_STAGE1_CHANNELS, 0, stage1);
    conv5_stride2(stage1, FERC_STAGE1_CHANNELS, FERC_STAGE1_WIDTH, 0,
                  ferc_stage2_weight, ferc_stage2_bias,
                  ferc_stage2_multiplier, FERC_STAGE2_CHANNELS, 0, stage2);
    average_pool(stage2, FERC_STAGE2_CHANNELS, FERC_STAGE2_WIDTH, pooled2);
    quantized_linear_relu(pooled2, FERC_STAGE2_CHANNELS, 0,
                          ferc_head2_weight, ferc_head2_bias,
                          ferc_head2_multiplier, ferc_head_output_zero[2],
                          evidence);
    return 0;
}

const uint8_t *ferc_debug_stage(uint8_t exit_index) {
    if (exit_index == 0) return stage0;
    if (exit_index == 1) return stage1;
    if (exit_index == 2) return stage2;
    return 0;
}

const uint8_t *ferc_debug_pooled(uint8_t exit_index) {
    if (exit_index == 0) return pooled0;
    if (exit_index == 1) return pooled1;
    if (exit_index == 2) return pooled2;
    return 0;
}
