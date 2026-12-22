#ifndef STAGE1_HOST_USART_H
#define STAGE1_HOST_USART_H

#include "tim.h"

typedef struct { uint32_t ISR, TDR; } USART_TypeDef;
typedef struct { USART_TypeDef *Instance; } UART_HandleTypeDef;

extern UART_HandleTypeDef huart1;

#define UART_FLAG_TXE (1U << 7)
#define UART_FLAG_TXFNF UART_FLAG_TXE
#define __HAL_UART_GET_FLAG(uart, flag) (((uart)->Instance->ISR & (flag)) != 0U)

#endif
