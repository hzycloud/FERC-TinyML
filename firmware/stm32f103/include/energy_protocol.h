#ifndef P14_ENERGY_PROTOCOL_H
#define P14_ENERGY_PROTOCOL_H
#include <stddef.h>
#include "ferc_policy.h"

#define P14_MAGIC 0x42343150U
#define P14_INPUT_COUNT 8U
#define P14_SAMPLE_COUNT 128U
#define P14_SAMPLE_MS 50U
enum { P14_READY=0, P14_BUSY=1, P14_DONE=2, P14_ERROR=3 };
typedef struct {
    uint32_t begin_cycles, end_cycles;
    uint16_t shunt, bus, mask, reserved;
} p14_sample;
typedef struct {
    uint32_t magic, version, state, command;
    uint32_t mode, input_count, target_ms, expected_input_fnv;
    uint32_t clock_hz, error, calls, sample_count, elapsed_cycles;
    uint32_t inference_cycles_low, inference_cycles_high, acquisition_cycles;
    uint32_t decision_fnv, input_fnv, stack_high_water, sample_capacity;
    uint32_t sample_interval_cycles, config, manufacturer, die;
    uint32_t rounds, accepted, exit_count[3], reserved[3];
    uint8_t inputs[P14_INPUT_COUNT * FERC_INPUT_VALUES];
    ferc_selected_result first_results[P14_INPUT_COUNT];
    p14_sample samples[P14_SAMPLE_COUNT];
} p14_mailbox;
_Static_assert(sizeof(ferc_selected_result)==24, "Selected-result ABI changed");
_Static_assert(offsetof(p14_mailbox,inputs)==128, "Mailbox header ABI");
_Static_assert(offsetof(p14_mailbox,first_results)==9344, "Mailbox result ABI");
_Static_assert(offsetof(p14_mailbox,samples)==9536, "Mailbox sample ABI");
_Static_assert(sizeof(p14_mailbox)==11584, "Mailbox size ABI");

uint32_t p14_fnv(const uint8_t *data, uint32_t size, uint32_t hash);
uint32_t p14_decision_fnv(const ferc_variant_result *decision, uint32_t hash);
int p14_request_valid(uint32_t mode, uint32_t count, uint32_t target_ms);
#endif
