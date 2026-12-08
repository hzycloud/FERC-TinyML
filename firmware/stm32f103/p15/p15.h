#ifndef P15_H
#define P15_H
#include "ferc_policy.h"
#define P15_BATCH 8
#define P15_COMPONENTS 9
typedef struct {
    int32_t weights[2][10];
    int32_t penalty[2];
    int32_t margin;
    uint32_t conservative;
    int32_t threshold;
    uint32_t null_threshold;
} p15_parameters;
typedef struct {
    uint8_t evidence[3][6];
    uint8_t predictions[3];
    uint8_t reserved[3];
    int32_t features[3][9];
    int32_t base[3];
    int32_t risk[3];
} p15_trace;
typedef struct {
    uint32_t cycles[3][P15_COMPONENTS];
    p15_trace trace;
} p15_profile;
typedef struct {
    uint32_t magic, version, state, command, count, error, clock_hz, stack;
    uint32_t timer_overhead, reserved[7];
    p15_parameters parameters[5];
    uint8_t inputs[P15_BATCH][FERC_INPUT_VALUES];
    p15_profile profiles[P15_BATCH];
    ferc_selected_result results[P15_BATCH][10];
} p15_mailbox;
void p15_profile_input(const uint8_t *, const p15_parameters *, p15_profile *);
int p15_run_selected(const uint8_t *, const p15_parameters *, ferc_selected_result *);
#endif
