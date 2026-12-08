#ifndef INA226_SWD_LOG_H
#define INA226_SWD_LOG_H
#include <stdint.h>

#define INA226_SWD_LOG_ADDRESS 0x20003000U
#define INA226_SWD_LOG_MAGIC 0x31414E49U
#define INA226_SWD_LOG_CAPACITY 4096U

typedef struct {
    uint32_t magic, version, length, overflow;
    uint8_t data[INA226_SWD_LOG_CAPACITY];
} ina226_swd_log;

void swd_log_init(volatile ina226_swd_log *log);
void swd_log_append(volatile ina226_swd_log *log, uint8_t value);
#endif
