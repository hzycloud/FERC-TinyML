#ifndef FERC_POLICY_DATA_H
#define FERC_POLICY_DATA_H
#include <stdint.h>
#define FERC_POLICY_EXITS 3
#define FERC_POLICY_CLASSES 6
#define FERC_POLICY_FEATURES 9
#define FERC_POLICY_Q15_ONE 32768
#define FERC_POLICY_BUDGET_MACS 74528
#define FERC_POLICY_ENTROPY_DENOMINATOR 169408
extern const int32_t ferc_policy_qhats_q15[3];
extern const int32_t ferc_policy_base_route_threshold_q15;
extern const int32_t ferc_policy_corrected_route_threshold_q15;
extern const int32_t ferc_policy_correction_scale_q15;
extern const int32_t ferc_policy_costs[3];
extern const int32_t ferc_policy_corrector_weights_q15[18];
extern const int32_t ferc_policy_corrector_biases_q15[2];
extern const int32_t ferc_policy_risk_weights_q15[12];
extern const int32_t ferc_policy_risk_bias_q15;
extern const int32_t ferc_policy_head_output_scale_q15[3];
extern const int32_t ferc_policy_cic_thresholds_logit_q15[2];
extern const uint8_t ferc_policy_cic_null[2];
extern const int32_t ferc_policy_entropy_lut[257];
extern const int16_t ferc_policy_tanh_lut_q15[161];
#define FERC_POLICY_GOLDEN_COUNT 4
extern const uint8_t ferc_policy_golden_evidence[4][3][6];
extern const uint8_t ferc_policy_golden_prediction[4][3];
extern const int32_t ferc_policy_golden_base_score_q15[4][3];
extern const int32_t ferc_policy_golden_corrected_score_q15[4][3];
extern const int32_t ferc_policy_golden_features_q15[4][3][9];
extern const int32_t ferc_policy_golden_corrector_logits_q15[4][2];
extern const uint8_t ferc_policy_golden_exit[4][4];
extern const uint8_t ferc_policy_golden_label[4][4];
extern const uint8_t ferc_policy_golden_accept[4][4];
extern const int32_t ferc_policy_golden_terminal_score_q15[4][4];
extern const uint32_t ferc_policy_golden_backbone_macs[4][4];
extern const uint8_t ferc_policy_golden_score_calls[4][4];
#endif
