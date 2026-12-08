#ifndef FERC_UART_H
#define FERC_UART_H

#include <stdint.h>

void uart_init(uint32_t pclk2_hz);
void uart_write_byte(uint8_t value);
uint8_t uart_read_byte(void);
void uart_write(const uint8_t *data, uint16_t length);
uint16_t uart_read_u16(void);
uint32_t uart_read_u32(void);
void uart_write_u16(uint16_t value);
void uart_write_u32(uint32_t value);
uint32_t uart_checksum(const uint8_t *data, uint16_t length);

#endif
