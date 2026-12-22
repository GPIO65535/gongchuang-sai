#ifndef HOST_CHASSIS_USART_H
#define HOST_CHASSIS_USART_H

#include "tim.h"

typedef struct { uint32_t ISR, RDR; } USART_TypeDef;
typedef struct { USART_TypeDef *Instance; } UART_HandleTypeDef;
extern UART_HandleTypeDef huart1;

#define UART_FLAG_PE  (1U << 0)
#define UART_FLAG_FE  (1U << 1)
#define UART_FLAG_NE  (1U << 2)
#define UART_FLAG_ORE (1U << 3)
#define UART_FLAG_RXNE (1U << 5)
#define UART_CLEAR_PEF UART_FLAG_PE
#define UART_CLEAR_FEF UART_FLAG_FE
#define UART_CLEAR_NEF UART_FLAG_NE
#define UART_CLEAR_OREF UART_FLAG_ORE
#define UART_RXDATA_FLUSH_REQUEST 0U
#define __HAL_UART_CLEAR_FLAG(uart, flags) ((uart)->Instance->ISR &= ~(flags))
#define __HAL_UART_SEND_REQ(uart, request) ((uart)->Instance->ISR &= ~UART_FLAG_RXNE)
HAL_StatusTypeDef HAL_UART_Transmit(UART_HandleTypeDef *uart, const uint8_t *data,
                                   uint16_t length, uint32_t timeout);

#endif
