#include <assert.h>
#include <stdio.h>
#include "swd_log.h"

int main(void) {
    struct { ina226_swd_log log; uint32_t guard; } buffer;
    buffer.guard = 0x12345678U;
    swd_log_init(&buffer.log);
    assert(buffer.log.magic == INA226_SWD_LOG_MAGIC);
    assert(buffer.log.version == 1 && buffer.log.length == 0);
    assert(buffer.log.overflow == 0);
    for (uint32_t i = 0; i < INA226_SWD_LOG_CAPACITY; ++i)
        swd_log_append(&buffer.log, (uint8_t)i);
    assert(buffer.log.length == INA226_SWD_LOG_CAPACITY);
    assert(buffer.log.overflow == 0);
    for (uint32_t i = 0; i < INA226_SWD_LOG_CAPACITY; ++i)
        assert(buffer.log.data[i] == (uint8_t)i);
    swd_log_append(&buffer.log, 42);
    assert(buffer.log.length == INA226_SWD_LOG_CAPACITY);
    assert(buffer.log.overflow == 1 && buffer.guard == 0x12345678U);
    swd_log_init(&buffer.log);
    assert(buffer.log.length == 0 && buffer.log.overflow == 0);
    puts("PASS_SWD_LOG_BOUNDS_AND_OVERFLOW");
    return 0;
}
