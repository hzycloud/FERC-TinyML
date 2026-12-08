#ifndef FERC_MODEL_DATA_H
#define FERC_MODEL_DATA_H
#include <stdint.h>
#define FERC_INPUT_CHANNELS 9
#define FERC_INPUT_WIDTH 128
#define FERC_INPUT_VALUES 1152
#define FERC_CLASSES 6
#define FERC_EXITS 3
#define FERC_STAGE0_CHANNELS 8
#define FERC_STAGE0_WIDTH 64
#define FERC_STAGE1_CHANNELS 16
#define FERC_STAGE1_WIDTH 32
#define FERC_STAGE2_CHANNELS 24
#define FERC_STAGE2_WIDTH 16
#define FERC_INPUT_ZERO_POINT 132
#define FERC_STAGE0_WEIGHT_COUNT 360
#define FERC_HEAD0_WEIGHT_COUNT 48
#define FERC_STAGE1_WEIGHT_COUNT 640
#define FERC_HEAD1_WEIGHT_COUNT 96
#define FERC_STAGE2_WEIGHT_COUNT 1920
#define FERC_HEAD2_WEIGHT_COUNT 144
extern const int8_t ferc_stage0_weight[]; extern const int32_t ferc_stage0_bias[];
extern const int32_t ferc_stage0_multiplier[];
extern const int8_t ferc_stage1_weight[]; extern const int32_t ferc_stage1_bias[];
extern const int32_t ferc_stage1_multiplier[];
extern const int8_t ferc_stage2_weight[]; extern const int32_t ferc_stage2_bias[];
extern const int32_t ferc_stage2_multiplier[];
extern const int8_t ferc_head0_weight[]; extern const int32_t ferc_head0_bias[];
extern const int32_t ferc_head0_multiplier[];
extern const int8_t ferc_head1_weight[]; extern const int32_t ferc_head1_bias[];
extern const int32_t ferc_head1_multiplier[];
extern const int8_t ferc_head2_weight[]; extern const int32_t ferc_head2_bias[];
extern const int32_t ferc_head2_multiplier[];
extern const uint8_t ferc_head_output_zero[3];
#endif
