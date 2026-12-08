#include "uart.h"

#define REG32(address) (*(volatile uint32_t *)(address))

#define RCC_APB2ENR REG32(0x40021018U)
#define GPIOA_CRH REG32(0x40010804U)
#define USART1_SR REG32(0x40013800U)
#define USART1_DR REG32(0x40013804U)
#define USART1_BRR REG32(0x40013808U)
#define USART1_CR1 REG32(0x4001380CU)

#define USART_SR_RXNE (1U << 5)
#define USART_SR_TXE (1U << 7)

void uart_init(uint32_t pclk2_hz) {
    RCC_APB2ENR |= (1U << 2) | (1U << 14);
    GPIOA_CRH &= ~((0xFU << 4) | (0xFU << 8));
    GPIOA_CRH |= (0xBU << 4) | (0x4U << 8);
    uint32_t divisor = (pclk2_hz + 57600U) / 115200U;
    if (divisor == 0) divisor = 1;
    USART1_BRR = divisor;
    USART1_CR1 = (1U << 13) | (1U << 3) | (1U << 2);
}

void uart_write_byte(uint8_t value) {
    while ((USART1_SR & USART_SR_TXE) == 0) {
    }
    USART1_DR = value;
}

uint8_t uart_read_byte(void) {
    while ((USART1_SR & USART_SR_RXNE) == 0) {
    }
    return (uint8_t)(USART1_DR & 0xFFU);
}

void uart_write(const uint8_t *data, uint16_t length) {
    for (uint16_t i=0; i<length; ++i) uart_write_byte(data[i]);
}

uint16_t uart_read_u16(void) {
    uint16_t low = uart_read_byte();
    uint16_t high = uart_read_byte();
    return (uint16_t)(low | (high << 8));
}

uint32_t uart_read_u32(void) {
    uint32_t value = 0;
    for (uint8_t i=0; i<4; ++i) {
        value |= (uint32_t)uart_read_byte() << (8 * i);
    }
    return value;
}

void uart_write_u16(uint16_t value) {
    uart_write_byte((uint8_t)(value & 0xFFU));
    uart_write_byte((uint8_t)(value >> 8));
}

void uart_write_u32(uint32_t value) {
    for (uint8_t i=0; i<4; ++i) {
        uart_write_byte((uint8_t)(value >> (8 * i)));
    }
}

uint32_t uart_checksum(const uint8_t *data, uint16_t length) {
    uint32_t value = 0;
    for (uint16_t i=0; i<length; ++i) value += data[i];
    return value;
}
