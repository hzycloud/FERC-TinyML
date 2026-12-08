#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include "i2c_probe.h"
#ifdef NDEBUG
#error "Host checks require enabled assertions"
#endif

static uint8_t scl, sda, stuck_clock;
static unsigned samples, sample_index, rises, starts, stops, clock_reads;
static uint8_t script[64], edge[128];
static void set_scl(uint8_t value) {
    if (!scl && value) edge[rises++] = sda;
    scl = value;
}
static void set_sda(uint8_t value) {
    if (scl && sda && !value) starts++;
    if (scl && !sda && value) stops++;
    sda = value;
}
static uint8_t get_scl(void) { clock_reads++; return !stuck_clock; }
static uint8_t get_sda(void) { assert(sample_index < samples); return script[sample_index++]; }
static void pause_bus(void) {}
static const probe_i2c_bus bus = {set_scl, set_sda, get_scl, get_sda, pause_bus};
static void reset(void) {
    scl=0; sda=1; stuck_clock=0;
    samples=sample_index=rises=starts=stops=clock_reads=0;
}
static void push(uint8_t bit) { script[samples++]=bit; }
static void push_byte(uint8_t value) {
    for (int bit=7; bit>=0; --bit) push((value>>bit)&1);
}
static uint8_t sent(unsigned at) {
    uint8_t value=0;
    for (unsigned i=0; i<8; ++i) value=(uint8_t)((value<<1)|edge[at+i]);
    return value;
}
int main(void) {
    uint16_t value=0;
    reset();
    push(1); push(0); push(0); /* start idle, address ACK, pointer ACK */
    push(1); push(0); /* repeated-start idle, read address ACK */
    push_byte(0x54); push_byte(0x49);
    assert(probe_i2c_read16(&bus, 0x40, 0xFE, &value)==0);
    assert(value==0x5449 && sample_index==samples);
    assert(rises==48 && starts==2 && stops==1);
    assert(sent(1)==0x80 && sent(10)==0xFE && sent(20)==0x81);
    assert(edge[37]==0 && edge[46]==1); /* ACK first, NACK last byte */
    reset(); push(1); push(1);
    assert(probe_i2c_address(&bus, 0x40)==1);
    assert(stops==1 && sample_index==samples);
    reset(); push(0);
    assert(probe_i2c_address(&bus, 0x40)<0); /* SDA held low */
    reset(); stuck_clock=1;
    assert(probe_i2c_address(&bus, 0x40)<0);
    assert(clock_reads>0 && clock_reads<250); /* bounded clock wait */
    reset();
    assert(probe_i2c_address(&bus, 0x20)<0 && clock_reads==0);
    assert(probe_i2c_read16(&bus, 0x40, 0xFE, 0)<0);
    puts("PASS I2C repeated-start/read16/MSB/ACK/NACK/absent/stuck/invalid");
    return 0;
}
