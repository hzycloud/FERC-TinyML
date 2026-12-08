#include "i2c_probe.h"

static int high(const probe_i2c_bus *b) {
    b->scl(1);
    for (unsigned guard=0; guard<100; ++guard) {
        if (b->read_scl()) { b->pause(); return 0; }
        b->pause();
    }
    return -1;
}
static int start(const probe_i2c_bus *b) {
    b->sda(1); b->pause();
    if (high(b)) return -1;
    if (!b->read_sda()) return -2;
    b->sda(0); b->pause(); b->scl(0); b->pause();
    return 0;
}
static int finish(const probe_i2c_bus *b, int status) {
    b->scl(0); b->sda(0); b->pause();
    int stop_status=high(b);
    b->sda(1); b->pause();
    return status ? status : stop_status;
}
static int write_byte(const probe_i2c_bus *b, uint8_t value) {
    for (int bit=7; bit>=0; --bit) {
        b->sda((value>>bit)&1); b->pause();
        if (high(b)) return -1;
        b->scl(0); b->pause();
    }
    b->sda(1); b->pause();
    if (high(b)) return -1;
    uint8_t nack=b->read_sda();
    b->scl(0); b->pause();
    return nack ? 1 : 0;
}
static int read_byte(const probe_i2c_bus *b, uint8_t last, uint8_t *value) {
    uint8_t result=0;
    b->sda(1);
    for (unsigned bit=0; bit<8; ++bit) {
        b->pause();
        if (high(b)) return -1;
        result=(uint8_t)((result<<1)|b->read_sda());
        b->scl(0); b->pause();
    }
    b->sda(last); b->pause(); /* ACK first byte, NACK last byte. */
    if (high(b)) return -1;
    b->scl(0); b->pause(); b->sda(1);
    *value=result;
    return 0;
}
int probe_i2c_address(const probe_i2c_bus *b, uint8_t address) {
    if (!b || address<0x40 || address>0x4F) return -3;
    int status=start(b);
    if (!status) status=write_byte(b, (uint8_t)(address<<1));
    return finish(b, status);
}
int probe_i2c_read16(const probe_i2c_bus *b, uint8_t address,
                     uint8_t pointer, uint16_t *value) {
    if (!b || !value || address<0x40 || address>0x4F) return -3;
    uint8_t msb=0, lsb=0;
    int status=start(b);
    if (!status) status=write_byte(b, (uint8_t)(address<<1));
    if (!status) status=write_byte(b, pointer);
    if (!status) status=start(b);
    if (!status) status=write_byte(b, (uint8_t)((address<<1)|1));
    if (!status) status=read_byte(b, 0, &msb);
    if (!status) status=read_byte(b, 1, &lsb);
    status=finish(b, status);
    if (!status) *value=(uint16_t)(((uint16_t)msb<<8)|lsb);
    return status;
}
