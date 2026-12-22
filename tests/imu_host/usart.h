#ifndef TEST_IMU_USART_H
#define TEST_IMU_USART_H

#include <stddef.h>
#include <stdint.h>

typedef enum { HAL_OK, HAL_ERROR, HAL_BUSY, HAL_TIMEOUT } HAL_StatusTypeDef;
typedef struct { uint32_t ISR; uint32_t RDR; } USART_TypeDef;
typedef struct
{
    USART_TypeDef *Instance;
    uint32_t RxState;
    uint32_t ErrorCode;
} UART_HandleTypeDef;

extern USART_TypeDef test_uart_regs[3];
#define UART4 (&test_uart_regs[0])
#define UART5 (&test_uart_regs[1])
#define USART1 (&test_uart_regs[2])
#define HAL_UART_STATE_READY 0U
#define HAL_UART_STATE_BUSY_RX 1U
#define USART_ISR_PE (1U << 0)
#define USART_ISR_FE (1U << 1)
#define USART_ISR_NE (1U << 2)
#define USART_ISR_ORE (1U << 3)
#define USART_ISR_RXNE_RXFNE (1U << 5)
#define READ_REG(reg) (reg)

HAL_StatusTypeDef HAL_UART_Receive_IT(UART_HandleTypeDef *huart, uint8_t *data, uint16_t size);
void HAL_UART_IRQHandler(UART_HandleTypeDef *huart);
void HAL_UART_RxCpltCallback(UART_HandleTypeDef *huart);
void HAL_UART_ErrorCallback(UART_HandleTypeDef *huart);
uint32_t HAL_GetTick(void);
uint32_t __get_PRIMASK(void);
void __disable_irq(void);
void __set_PRIMASK(uint32_t value);

#endif
