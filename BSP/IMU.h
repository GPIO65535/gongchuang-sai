#ifndef __IMU_H
#define __IMU_H

#include "usart.h"
#include <stdbool.h>
#include <stdint.h>

typedef struct
{
    float roll;
    float pitch;
    float yaw;
    uint32_t frame_count;
} IMU_Angles_t;

typedef struct
{
    uint32_t rx_bytes;
    uint32_t frame_count;
    uint32_t checksum_errors;
    uint32_t ore_errors;
    uint32_t fe_errors;
    uint32_t ne_errors;
    uint32_t pe_errors;
    uint32_t rearm_errors;
    uint32_t last_byte_ms;
    uint32_t last_frame_ms;
} IMU_Diagnostics_t;

/* Updated by the UART interrupt. Use IMU_GetAngles for a coherent snapshot. */
extern volatile float Roll;
extern volatile float Pitch;
extern volatile float Yaw;

/* Call after initializing UART4 or UART5 at the IMU baud rate (115200 8N1 by default). */
HAL_StatusTypeDef IMU_Init(UART_HandleTypeDef *huart);
/* Feed a byte from the UART receive interrupt; do not call concurrently. */
void IMU_ProcessByte(uint8_t byte);
/* Returns false until the first valid angle frame has been received. */
bool IMU_GetAngles(IMU_Angles_t *angles);
/* Copies live reception counters and timestamps without clearing them. */
void IMU_GetDiagnostics(IMU_Diagnostics_t *out);
/* Call before HAL_UART_IRQHandler(), which clears error flags and may rearm RX. */
void IMU_RecordUartIrq(UART_HandleTypeDef *huart);

#endif
