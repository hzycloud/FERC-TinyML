#ifndef FERC_I2C_PROBE_H
#define FERC_I2C_PROBE_H
#include <stdint.h>
typedef struct {
    void (*scl)(uint8_t released);
    void (*sda)(uint8_t released);
    uint8_t (*read_scl)(void);
    uint8_t (*read_sda)(void);
    void (*pause)(void);
} probe_i2c_bus;
/* Zero: success; one: NACK; negative: bus/argument fault. */
int probe_i2c_address(const probe_i2c_bus *bus, uint8_t address);
int probe_i2c_read16(const probe_i2c_bus *bus, uint8_t address,
                     uint8_t pointer, uint16_t *value);
#endif
