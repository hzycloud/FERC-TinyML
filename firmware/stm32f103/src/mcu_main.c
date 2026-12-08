#include "ferc_policy.h"
#include "uart.h"

#define INPUT_BYTES FERC_INPUT_VALUES
#define RESULT_BYTES 238
#define DWT_CTRL (*(volatile uint32_t *)0xE0001000U)
#define DWT_CYCCNT (*(volatile uint32_t *)0xE0001004U)
#define CORE_DEBUG_DEMCR (*(volatile uint32_t *)0xE000EDFCU)
#define STACK_PATTERN 0xDEADBEEFU
#define RCC_CR (*(volatile uint32_t *)0x40021000U)
#define RCC_CFGR (*(volatile uint32_t *)0x40021004U)
#define FLASH_ACR (*(volatile uint32_t *)0x40022000U)

extern uint32_t _ebss;
extern uint32_t _estack;

static uint8_t input_q[INPUT_BYTES];
static uint8_t payload[RESULT_BYTES];
static uint8_t request_version;
static uint8_t request_mode;

uint32_t ferc_policy_cycles(void) {
    return DWT_CYCCNT;
}

static void dwt_init(void) {
    CORE_DEBUG_DEMCR |= (1U << 24);
    DWT_CYCCNT = 0;
    DWT_CTRL |= 1U;
}

static uint32_t clock_init(void) {
    RCC_CR |= (1U << 16);
    uint32_t guard = 500000U;
    while ((RCC_CR & (1U << 17)) == 0 && guard > 0) guard--;
    if (guard == 0) return 8000000U;

    FLASH_ACR = (FLASH_ACR & ~0x7U) | 0x2U | (1U << 4);
    RCC_CFGR &= ~((0xFU << 18) | (1U << 16) | (0x7U << 8) | 0x3U);
    RCC_CFGR |= (0x7U << 18) | (1U << 16) | (0x4U << 8);
    RCC_CR |= (1U << 24);
    guard = 500000U;
    while ((RCC_CR & (1U << 25)) == 0 && guard > 0) guard--;
    if (guard == 0) {
        RCC_CR &= ~(1U << 24);
        return 8000000U;
    }
    RCC_CFGR = (RCC_CFGR & ~0x3U) | 0x2U;
    guard = 500000U;
    while (((RCC_CFGR >> 2) & 0x3U) != 0x2U && guard > 0) guard--;
    return guard == 0 ? 8000000U : 72000000U;
}

static uint32_t stack_high_water_bytes(void) {
    uintptr_t start = ((uintptr_t)&_ebss + 3U) & ~(uintptr_t)3U;
    uintptr_t top = (uintptr_t)&_estack;
    for (uintptr_t address=start; address<top; address+=4U) {
        if (*(volatile uint32_t *)address != STACK_PATTERN) {
            return (uint32_t)(top - address);
        }
    }
    return 0;
}

static uint16_t put_u32(uint8_t *target, uint32_t value) {
    for (uint8_t i=0; i<4; ++i) {
        target[i] = (uint8_t)(value >> (8 * i));
    }
    return 4;
}

static uint16_t serialize_result(const ferc_policy_result *result) {
    uint16_t offset = 0;
    payload[offset++] = result->status;
    for (uint8_t i=0; i<FERC_EXITS; ++i) {
        for (uint8_t j=0; j<FERC_CLASSES; ++j) {
            payload[offset++] = result->evidence[i][j];
        }
    }
    for (uint8_t i=0; i<FERC_EXITS; ++i) {
        payload[offset++] = result->predictions[i];
    }
    for (uint8_t i=0; i<FERC_EXITS; ++i) {
        offset += put_u32(&payload[offset],
                          (uint32_t)result->base_scores_q15[i]);
    }
    for (uint8_t i=0; i<FERC_EXITS; ++i) {
        offset += put_u32(&payload[offset],
                          (uint32_t)result->corrected_scores_q15[i]);
    }
    for (uint8_t i=0; i<FERC_EXITS; ++i) {
        for (uint8_t j=0; j<FERC_POLICY_FEATURES; ++j) {
            offset += put_u32(&payload[offset],
                              (uint32_t)result->features_q15[i][j]);
        }
    }
    for (uint8_t i=0; i<FERC_EXITS; ++i) {
        offset += put_u32(&payload[offset], result->prefix_cycles[i]);
    }
    offset += put_u32(&payload[offset], stack_high_water_bytes());
    offset += put_u32(&payload[offset], result->clock_hz);
    const ferc_variant_result *variants[4] = {
        &result->B0, &result->B1, &result->B2, &result->P
    };
    for (uint8_t v=0; v<4; ++v) {
        payload[offset++] = variants[v]->exit_index;
        payload[offset++] = variants[v]->prediction;
        payload[offset++] = variants[v]->accepted;
        payload[offset++] = variants[v]->score_calls;
        offset += put_u32(
            &payload[offset], (uint32_t)variants[v]->terminal_score_q15);
        offset += put_u32(&payload[offset], variants[v]->backbone_macs);
        offset += put_u32(&payload[offset], variants[v]->cycles);
    }
    return offset;
}

static void send_result(const ferc_policy_result *result) {
    uint16_t length = serialize_result(result);
    const uint8_t magic[4] = {'F','E','R','C'};
    uart_write(magic, 4);
    uart_write_byte(1);
    uart_write_u16(length);
    uart_write_u32(uart_checksum(payload, length));
    uart_write(payload, length);
}

static int read_request(void) {
    for (uint8_t i=0; i<4; ++i) {
        if (uart_read_byte() != "FERC"[i]) return -1;
    }
    request_version = uart_read_byte();
    if (request_version != 1 && request_version != 2) return -2;
    uint16_t length = INPUT_BYTES + (request_version == 2);
    if (uart_read_u16() != length) return -3;
    uint32_t expected = uart_read_u32();
    request_mode = request_version == 2 ? uart_read_byte() : 0;
    for (uint16_t i=0; i<INPUT_BYTES; ++i) input_q[i] = uart_read_byte();
    uint32_t sum = uart_checksum(input_q, INPUT_BYTES);
    if (request_version == 2) sum += request_mode;
    if (sum != expected || request_mode > FERC_MODE_FULL) return -4;
    return 0;
}

static void send_selected(uint8_t status, const ferc_selected_result *result,
                           uint32_t clock_hz) {
    const ferc_variant_result *v = &result->decision;
    payload[0] = status;
    payload[1] = request_mode;
    payload[2] = v->exit_index;
    payload[3] = v->prediction;
    payload[4] = v->accepted;
    payload[5] = v->score_calls;
    for (uint8_t i=0; i<FERC_CLASSES; ++i) payload[6+i] = result->evidence[i];
    put_u32(&payload[12], (uint32_t)v->terminal_score_q15);
    put_u32(&payload[16], v->backbone_macs);
    put_u32(&payload[20], v->cycles);
    put_u32(&payload[24], clock_hz);
    put_u32(&payload[28], stack_high_water_bytes());
    uart_write((const uint8_t *)"FERC", 4);
    uart_write_byte(2);
    uart_write_u16(32);
    uart_write_u32(uart_checksum(payload, 32));
    uart_write(payload, 32);
}

int main(void) {
    static const uint8_t ready[] = "FERC_READY\n";
    uint32_t clock_hz = clock_init();
    uart_init(clock_hz);
    dwt_init();
    uart_write(ready, sizeof(ready) - 1);
    for (;;) {
        if (read_request() != 0) {
            uart_write(ready, sizeof(ready) - 1);
            continue;
        }
        if (request_version == 2) {
            ferc_selected_result selected;
            /* Volatile stores avoid an implicit freestanding libc memclr. */
            for (uint8_t i=0; i<sizeof(selected); ++i)
                ((volatile uint8_t *)&selected)[i] = 0;
            int status = ferc_policy_run_selected(input_q, request_mode, &selected);
            send_selected(status ? 0xFF : 0, &selected, clock_hz);
            continue;
        }
        ferc_policy_result result;
        result.clock_hz = clock_hz;
        if (ferc_policy_run(input_q, &result) != 0) {
            result.status = 0xFF;
        }
        send_result(&result);
    }
}
