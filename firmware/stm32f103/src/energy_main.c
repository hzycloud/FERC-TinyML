#include "energy_protocol.h"
#include "i2c_probe.h"

#define REG(a) (*(volatile uint32_t *)(a))
#define NOW REG(0xE0001004U)
#define STACK_PATTERN 0xDEADBEEFU
extern uint32_t _ebss, _estack;
volatile p14_mailbox p14_box;

uint32_t ferc_policy_cycles(void) { return NOW; }

/* Same clock setup as frozen mcu_main.c; the inference sources are unmodified. */
static uint32_t clock_init(void) {
    REG(0x40021000U)|=1U<<16;
    uint32_t guard=500000U;
    while (!(REG(0x40021000U)&(1U<<17)) && guard) guard--;
    if (!guard) return 8000000;
    REG(0x40022000U)=(REG(0x40022000U)&~7U)|2U|(1U<<4);
    REG(0x40021004U)&=~((15U<<18)|(1U<<16)|(7U<<8)|3U);
    REG(0x40021004U)|=(7U<<18)|(1U<<16)|(4U<<8);
    REG(0x40021000U)|=1U<<24;
    guard=500000;
    while (!(REG(0x40021000U)&(1U<<25)) && guard) guard--;
    if (!guard) return 8000000;
    REG(0x40021004U)=(REG(0x40021004U)&~3U)|2U;
    guard=500000;
    while (((REG(0x40021004U)>>2)&3U)!=2U && guard) guard--;
    return guard ? 72000000 : 8000000;
}
static uint32_t stack_used(void) {
    uintptr_t at=((uintptr_t)&_ebss+3U)&~(uintptr_t)3U;
    for (; at<(uintptr_t)&_estack; at+=4)
        if (*(volatile uint32_t *)at!=STACK_PATTERN) return (uint32_t)((uintptr_t)&_estack-at);
    return 0;
}
static void pause_bus(void) {
    uint32_t start=NOW;
    while ((uint32_t)(NOW-start)<144U) __asm volatile("nop");
}
static void scl(uint8_t released) { REG(0x40010C10U)=1U<<(released?6:22); }
static void sda(uint8_t released) { REG(0x40010C10U)=1U<<(released?7:23); }
static uint8_t read_scl(void) { return (REG(0x40010C08U)>>6)&1U; }
static uint8_t read_sda(void) { return (REG(0x40010C08U)>>7)&1U; }
static const probe_i2c_bus bus={scl,sda,read_scl,read_sda,pause_bus};

static int sensor_identity(void) {
    uint16_t manufacturer=0,die=0,config=0;
    if (probe_i2c_read16(&bus,0x44,0xFE,&manufacturer) ||
        probe_i2c_read16(&bus,0x44,0xFF,&die) ||
        probe_i2c_read16(&bus,0x44,0x00,&config)) return -1;
    p14_box.manufacturer=manufacturer; p14_box.die=die; p14_box.config=config;
    return manufacturer==0x5449 && (die==0x2260 || die==0x2261) && config==0x4127 ? 0 : -1;
}
static int observe(uint32_t start) {
    uint32_t index=p14_box.sample_count, begin=NOW;
    if (index>=P14_SAMPLE_COUNT) return -1;
    uint16_t shunt=0,voltage=0,mask=0;
    unsigned guard=0;
    for (; guard<64; ++guard) {
        if (probe_i2c_read16(&bus,0x44,0x06,&mask)) return -2;
        if (mask&8U) break;
    }
    if (guard==64 || (mask&4U) ||
        probe_i2c_read16(&bus,0x44,0x01,&shunt) ||
        probe_i2c_read16(&bus,0x44,0x02,&voltage) || (voltage&0x8000)) return -3;
    uint32_t end=NOW;
    p14_box.samples[index].begin_cycles=begin-start;
    p14_box.samples[index].end_cycles=end-start;
    p14_box.samples[index].shunt=shunt;
    p14_box.samples[index].bus=voltage;
    p14_box.samples[index].mask=mask;
    p14_box.samples[index].reserved=0;
    p14_box.acquisition_cycles+=end-begin;
    p14_box.sample_count=index+1;
    return 0;
}
static int run_batch(void) {
    uint32_t mode=p14_box.mode, count=p14_box.input_count, ms=p14_box.target_ms;
    if (!p14_request_valid(mode,count,ms) || p14_box.clock_hz!=72000000) return 1;
    p14_box.input_fnv=p14_fnv((const uint8_t *)p14_box.inputs,count*FERC_INPUT_VALUES,2166136261U);
    if (p14_box.input_fnv!=p14_box.expected_input_fnv) return 2;
    if (sensor_identity()) return 3;
    p14_box.calls=p14_box.sample_count=p14_box.acquisition_cycles=0;
    p14_box.rounds=p14_box.accepted=0;
    for (unsigned i=0; i<3; ++i) p14_box.exit_count[i]=0;
    p14_box.decision_fnv=2166136261U;
    p14_box.sample_capacity=P14_SAMPLE_COUNT;
    p14_box.sample_interval_cycles=3600000U;
    uint32_t start=NOW, next=3600000U;
    uint64_t inference=0;
    if (observe(start)) return 4;
    do {
        for (uint32_t i=0; i<count; ++i) {
            ferc_selected_result result;
            for (unsigned byte=0; byte<sizeof(result); ++byte)
                ((volatile uint8_t *)&result)[byte]=0;
            if (ferc_policy_run_selected((const uint8_t *)&p14_box.inputs[i*FERC_INPUT_VALUES],
                                         (uint8_t)mode,&result)) return 5;
            inference+=result.decision.cycles;
            if (!p14_box.rounds)
                for (unsigned byte=0; byte<sizeof(result); ++byte)
                    ((volatile uint8_t *)&p14_box.first_results[i])[byte]=((uint8_t *)&result)[byte];
            p14_box.decision_fnv=p14_decision_fnv(&result.decision,p14_box.decision_fnv);
            p14_box.calls++;
            p14_box.accepted+=result.decision.accepted;
            p14_box.exit_count[result.decision.exit_index]++;
            if (NOW-start>=next) {
                if (observe(start)) return 6;
                next=(NOW-start)+3600000U;
            }
            if (NOW-start>360000000U) return 7; /* independent 5 s device bound */
        }
        p14_box.rounds++;
    } while (NOW-start<ms*72000U);
    if (observe(start)) return 8;
    p14_box.elapsed_cycles=NOW-start;
    p14_box.inference_cycles_low=(uint32_t)inference;
    p14_box.inference_cycles_high=(uint32_t)(inference>>32);
    return 0;
}
int main(void) {
    __asm volatile("cpsid i");
    p14_box.clock_hz=clock_init();
    REG(0xE000EDFCU)|=1U<<24;
    NOW=0; REG(0xE0001000U)|=1U;
    REG(0x40021018U)|=1U<<3;
    scl(1); sda(1);
    REG(0x40010C00U)=(REG(0x40010C00U)&~0xFF000000U)|0x66000000U;
    p14_box.magic=P14_MAGIC; p14_box.version=1; p14_box.state=P14_READY;
    for (;;) {
        if (p14_box.command!=1) continue;
        p14_box.command=0; p14_box.state=P14_BUSY;
        p14_box.error=(uint32_t)run_batch();
        p14_box.stack_high_water=stack_used();
        __asm volatile("dmb" ::: "memory");
        p14_box.state=p14_box.error ? P14_ERROR : P14_DONE;
    }
}
