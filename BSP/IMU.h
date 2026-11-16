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

/* Updated by the UART interrupt. Use IMU_GetAngles for a coherent snapshot. */
extern volatile float Roll;
extern volatile float Pitch;
extern volatile float Yaw;

/* Call after MX_UART5_Init(); UART5 must use 115200 8N1. */
HAL_StatusTypeDef IMU_Init(UART_HandleTypeDef *huart);
/* Feed a byte from the UART receive interrupt; do not call concurrently. */
void IMU_ProcessByte(uint8_t byte);
/* Returns false until the first valid angle frame has been received. */
bool IMU_GetAngles(IMU_Angles_t *angles);

#endif
