#include <stddef.h>
#include "swd_log.h"
#include "uart.h"

_Static_assert(offsetof(ina226_swd_log, data) == 16, "SWD header layout");
_Static_assert(sizeof(ina226_swd_log) == 4112, "SWD capture layout");
_Static_assert(INA226_SWD_LOG_ADDRESS + sizeof(ina226_swd_log) <= 0x20004800U,
               "SWD log must not overlap the reserved stack");

void swd_log_init(volatile ina226_swd_log *log) {
    log->magic = 0;
    log->version = 1;
    log->length = 0;
    log->overflow = 0;
    log->magic = INA226_SWD_LOG_MAGIC;
}

void swd_log_append(volatile ina226_swd_log *log, uint8_t value) {
    uint32_t at = log->length;
    if (at >= INA226_SWD_LOG_CAPACITY) {
        log->overflow = 1;
        return;
    }
    log->data[at] = value;
    log->length = at + 1;
}

/* Link-time replacement: no USART or UART pin is enabled in this mode. */
void uart_init(uint32_t pclk2_hz) {
    (void)pclk2_hz;
    swd_log_init((volatile ina226_swd_log *)INA226_SWD_LOG_ADDRESS);
}

void uart_write_byte(uint8_t value) {
    swd_log_append((volatile ina226_swd_log *)INA226_SWD_LOG_ADDRESS, value);
}
