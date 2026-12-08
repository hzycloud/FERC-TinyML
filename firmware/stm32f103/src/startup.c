#include <stdint.h>

extern uint32_t _estack;
extern uint32_t _sidata;
extern uint32_t _sdata;
extern uint32_t _edata;
extern uint32_t _sbss;
extern uint32_t _ebss;
extern uint32_t _estack;
int main(void);

__attribute__((noreturn,used))
void Reset_Handler_C(void) {
    uintptr_t src=(uintptr_t)&_sidata;
    for (uintptr_t dst=(uintptr_t)&_sdata;
         dst<(uintptr_t)&_edata; dst+=sizeof(uint32_t)) {
        *(volatile uint32_t *)dst=*(const uint32_t *)src;
        src+=sizeof(uint32_t);
    }
    for (uintptr_t dst=(uintptr_t)&_sbss;
         dst<(uintptr_t)&_ebss; dst+=sizeof(uint32_t)) {
        *(volatile uint32_t *)dst=0;
    }
    (void)main();
    for (;;) {}
}

__attribute__((naked,noreturn))
void Reset_Handler(void) {
    __asm volatile(
        "ldr r0, =_ebss\n"
        "ldr r1, =_estack\n"
        "ldr r2, =0xDEADBEEF\n"
        "adds r0, r0, #3\n"
        "bic r0, r0, #3\n"
        "1:\n"
        "cmp r0, r1\n"
        "bhs 2f\n"
        "str r2, [r0]\n"
        "adds r0, r0, #4\n"
        "b 1b\n"
        "2:\n"
        "ldr r0, =_estack\n"
        "mov sp, r0\n"
        "bl Reset_Handler_C\n"
        "b .\n"
    );
}

__attribute__((section(".isr_vector"),used))
void (* const vector_table[2])(void) = {
    (void (*)(void))(&_estack),
    Reset_Handler
};
