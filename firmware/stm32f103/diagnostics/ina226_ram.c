#include <stdint.h>
#include "i2c_probe.h"
#include "uart.h"
#ifndef FERC_INA226_ANALOG
#define FERC_INA226_ANALOG 0
#endif
#define REG(address) (*(volatile uint32_t *)(address))
#define GPIOB_CRL REG(0x40010C00U)
#define GPIOB_IDR REG(0x40010C08U)
#define GPIOB_BSRR REG(0x40010C10U)

static void pause_bus(void) {
    for (volatile unsigned i=0; i<60; ++i) __asm volatile("nop");
}
static void scl(uint8_t released) { GPIOB_BSRR=1U<<(released ? 6 : 22); }
static void sda(uint8_t released) { GPIOB_BSRR=1U<<(released ? 7 : 23); }
static uint8_t read_scl(void) { return (GPIOB_IDR>>6)&1; }
static uint8_t read_sda(void) { return (GPIOB_IDR>>7)&1; }
static const probe_i2c_bus bus={scl, sda, read_scl, read_sda, pause_bus};
static void output(const char *s) { while (*s) uart_write_byte((uint8_t)*s++); }
static void hex(uint16_t value, unsigned nibbles) {
    const char *digits="0123456789ABCDEF";
    for (int shift=(int)(nibbles*4)-4; shift>=0; shift-=4)
        uart_write_byte((uint8_t)digits[(value>>shift)&15]);
}
static void decimal(unsigned value) {
    if (value>=10) uart_write_byte((uint8_t)('0'+value/10));
    uart_write_byte((uint8_t)('0'+value%10));
}
/* OpenOCD reset-halt leaves HSI at 8 MHz; no Flash startup is called. */
__attribute__((noreturn,section(".entry"))) void ina226_diag_entry(void) {
    __asm volatile("cpsid i");
    uart_init(8000000U);
    REG(0x40021018U)|=(1U<<3); /* GPIOB clock */
    scl(1); sda(1); /* preload released before enabling output mode */
    GPIOB_CRL=(GPIOB_CRL&~0xFF000000U)|0x66000000U;
    /* CNF=01, MODE=10: general-purpose 2 MHz open drain, never push-pull. */
    pause_bus();
    output("INA226_DIAG_V1\nBUS PB6_SCL="); decimal(read_scl());
    output(" PB7_SDA="); decimal(read_sda()); output("\n");
    unsigned devices=0, error=0;
    if (!read_scl() || !read_sda()) error=1;
    for (uint8_t address=0x40; !error && address<=0x4F; ++address) {
        int status=probe_i2c_address(&bus, address);
        if (status<0) { error=1; break; }
        if (status) continue;
        uint16_t manufacturer, die, config;
        if (probe_i2c_read16(&bus, address, 0xFE, &manufacturer) ||
            probe_i2c_read16(&bus, address, 0xFF, &die) ||
            probe_i2c_read16(&bus, address, 0x00, &config)) {
            error=1; break;
        }
        devices++;
        output("DEVICE addr=0x"); hex(address, 2);
        output(" manufacturer=0x"); hex(manufacturer, 4);
        output(" die=0x"); hex(die, 4);
        output(" config=0x"); hex(config, 4); output("\n");
#if FERC_INA226_ANALOG
        if (manufacturer!=0x5449 || (die!=0x2260 && die!=0x2261)) continue;
        if (address!=0x44 || config!=0x4127) { error=1; break; }
        for (unsigned index=0; index<32 && !error; ++index) {
            uint16_t mask=0, shunt=0, voltage=0;
            unsigned guard=0;
            /* Reading 06h clears CVRF. Bound retries; never write config/cal. */
            for (; guard<64; ++guard) {
                if (probe_i2c_read16(&bus, address, 0x06, &mask)) {
                    error=1; break;
                }
                if (mask&8U) break;
            }
            if (error || guard==64 ||
                probe_i2c_read16(&bus, address, 0x01, &shunt) ||
                probe_i2c_read16(&bus, address, 0x02, &voltage)) {
                error=1; break;
            }
            output("ANALOG addr=0x"); hex(address, 2);
            output(" index=");
            if (index<10) output("0");
            decimal(index);
            output(" shunt=0x"); hex(shunt, 4);
            output(" bus=0x"); hex(voltage, 4);
            output(" mask=0x"); hex(mask, 4); output("\n");
        }
#endif
    }
    scl(1); sda(1);
    output("INA226_DONE devices="); decimal(devices);
    output(" bus_error="); decimal(error); output("\n");
    for (;;) __asm volatile("nop");
}
