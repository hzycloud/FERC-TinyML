#ifndef FERC_ENGINE_H
#define FERC_ENGINE_H

#include <stdint.h>

#include "model_data.h"

/*
 * Inputs are already train-normalized and quantized by the host/application.
 * This engine performs integer-only inference and writes one evidence vector
 * per visited exit. It intentionally contains no FP operations or allocation.
 */
int ferc_forward_exit(const uint8_t *input_q, uint8_t exit_index,
                      uint8_t evidence[FERC_CLASSES]);
void ferc_forward_all(const uint8_t *input_q,
                      uint8_t evidence[FERC_EXITS][FERC_CLASSES]);
/* Same backbone, final pool/head only; invalidates any incremental sequence. */
int ferc_forward_final(const uint8_t *input_q,
                       uint8_t evidence[FERC_CLASSES]);
void ferc_sequence_begin(const uint8_t *input_q);
int ferc_sequence_exit(uint8_t exit_index,
                       uint8_t evidence[FERC_CLASSES]);

/* Debug accessors are used by host golden-vector tests. */
void ferc_debug_reset(void);
const uint8_t *ferc_debug_stage(uint8_t exit_index);
const uint8_t *ferc_debug_pooled(uint8_t exit_index);
int ferc_debug_requantize(int64_t accumulator, int32_t multiplier,
                          uint8_t output_zero);

#endif
