#include "p15.h"
#define REG(a) (*(volatile uint32_t *)(a))
#define NOW REG(0xE0001004U)
volatile p15_mailbox p15_box;
extern uint32_t _ebss,_estack;
uint32_t ferc_policy_cycles(void) { return NOW; }
static uint32_t clock_init(void) {
    REG(0x40021000U)|=1U<<16;
    uint32_t guard=500000;
    while(!(REG(0x40021000U)&(1U<<17)) && guard) guard--;
    if(!guard) return 8000000;
    REG(0x40022000U)=(REG(0x40022000U)&~7U)|2U|(1U<<4);
    REG(0x40021004U)&=~((15U<<18)|(1U<<16)|(7U<<8)|3U);
    REG(0x40021004U)|=(7U<<18)|(1U<<16)|(4U<<8);
    REG(0x40021000U)|=1U<<24; guard=500000;
    while(!(REG(0x40021000U)&(1U<<25)) && guard) guard--;
    if(!guard) return 8000000;
    REG(0x40021004U)=(REG(0x40021004U)&~3U)|2U; guard=500000;
    while(((REG(0x40021004U)>>2)&3U)!=2U && guard) guard--;
    return guard?72000000:8000000;
}
static uint32_t stack_used(void) {
    uintptr_t at=((uintptr_t)&_ebss+3U)&~(uintptr_t)3U;
    for(;at<(uintptr_t)&_estack;at+=4)
        if(*(volatile uint32_t *)at!=0xDEADBEEFU) return (uint32_t)((uintptr_t)&_estack-at);
    return 0;
}
int main(void) {
    __asm volatile("cpsid i");
    p15_box.clock_hz=clock_init();
    REG(0xE000EDFCU)|=1U<<24; NOW=0; REG(0xE0001000U)|=1;
    p15_box.magic=0x50313542; p15_box.version=1;
    for(;;) {
        if(!p15_box.command) continue;
        uint32_t cmd=p15_box.command; p15_box.command=0; p15_box.state=1; p15_box.error=0;
        if(p15_box.clock_hz!=72000000 || !p15_box.count || p15_box.count>8 || cmd>2) p15_box.error=1;
        else {
            uint32_t t=NOW; p15_box.timer_overhead=NOW-t;
            for(uint32_t i=0;i<p15_box.count;i++) {
                const uint8_t *input=(const uint8_t *)p15_box.inputs[i];
                if(cmd==1) p15_profile_input(input,(const p15_parameters *)&p15_box.parameters[0],(p15_profile *)&p15_box.profiles[i]);
                for(uint8_t m=0;m<(cmd==1?5:10);m++) {
                    ferc_selected_result *r=(ferc_selected_result *)&p15_box.results[i][m];
                    int status=m<5?ferc_policy_run_selected(input,m,r):p15_run_selected(input,(const p15_parameters *)&p15_box.parameters[m-5],r);
                    if(status) p15_box.error=2;
                }
            }
        }
        p15_box.stack=stack_used(); __asm volatile("dmb" ::: "memory");
        p15_box.state=p15_box.error?3:2;
    }
}
