#include "energy_protocol.h"

uint32_t p14_fnv(const uint8_t *data, uint32_t size, uint32_t hash) {
    for (uint32_t i=0; i<size; ++i) hash=(hash^data[i])*16777619U;
    return hash;
}
uint32_t p14_decision_fnv(const ferc_variant_result *d, uint32_t hash) {
    uint8_t bytes[12]={d->exit_index,d->prediction,d->accepted,d->score_calls};
    uint32_t score=(uint32_t)d->terminal_score_q15;
    for (unsigned i=0; i<4; ++i) {
        bytes[4+i]=(uint8_t)(score>>(8*i));
        bytes[8+i]=(uint8_t)(d->backbone_macs>>(8*i));
    }
    return p14_fnv(bytes,12,hash);
}
int p14_request_valid(uint32_t mode, uint32_t count, uint32_t target_ms) {
    return mode<=FERC_MODE_FULL && count>0 && count<=P14_INPUT_COUNT && target_ms<=3000;
}
