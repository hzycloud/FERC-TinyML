#include <assert.h>
#include <stdio.h>
#include "energy_protocol.h"

int main(void) {
    assert(sizeof(p14_mailbox)==11584 && sizeof(p14_sample)==16);
    assert(p14_fnv((const uint8_t *)"hello",5,2166136261U)==0x4f9f2cabU);
    assert(p14_request_valid(0,1,0) && p14_request_valid(4,8,3000));
    assert(!p14_request_valid(5,1,0) && !p14_request_valid(0,0,0));
    assert(!p14_request_valid(0,9,0) && !p14_request_valid(0,1,3001));
    ferc_variant_result d={1,2,1,2,-3,456,0};
    uint8_t encoded[12]={1,2,1,2,253,255,255,255,200,1,0,0};
    assert(p14_decision_fnv(&d,2166136261U)==p14_fnv(encoded,12,2166136261U));
    puts("PASS_P14_LAYOUT_FNV_REQUEST_BOUNDS");
    return 0;
}
