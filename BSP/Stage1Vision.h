#ifndef STAGE1_VISION_H
#define STAGE1_VISION_H

#include "usart.h"
#include <stdbool.h>
#include <stdint.h>

#define STAGE1_VISION_SYNC0           0xAAU
#define STAGE1_VISION_SYNC1           0x55U
#define STAGE1_VISION_TYPE_TURN       0x01U
#define STAGE1_VISION_TYPE_CTRL       0x02U
#define STAGE1_VISION_FRAME_SIZE      12U
#define STAGE1_VISION_SERVO_KEEP      255U

#define STAGE1_VISION_FLAG_VALID      (1U << 0)
#define STAGE1_VISION_FLAG_TURN_READY (1U << 1)

typedef enum
{
    STAGE1_CTRL_MODE_STOP = 0U,
    STAGE1_CTRL_MODE_DRIVE_YAW = 1U,
    STAGE1_CTRL_MODE_TURN_YAW = 2U,
    STAGE1_CTRL_MODE_SERVO_ONLY = 3U
} Stage1Vision_CtrlMode_t;

typedef struct
{
    uint8_t seq;
    uint8_t flags;
    uint16_t width_px;
    uint16_t ybot_px;
    int16_t cx_err_px;
    uint32_t frame_count;
} Stage1Vision_Obs_t;

typedef struct
{
    uint8_t seq;
    uint8_t mode;
    int16_t speed_pwm;
    int16_t target_yaw10;
    uint8_t plow_deg;
    uint8_t cam_deg;
    uint32_t frame_count;
} Stage1Vision_Ctrl_t;

typedef struct
{
    uint32_t rx_bytes;
    uint32_t frame_count;
    uint32_t ctrl_frame_count;
    uint32_t crc_errors;
    uint32_t ore_errors;
    uint32_t fe_errors;
    uint32_t ne_errors;
    uint32_t pe_errors;
    uint32_t rearm_errors;
    uint32_t last_byte_ms;
    uint32_t last_frame_ms;
    uint32_t last_ctrl_ms;
} Stage1Vision_Diagnostics_t;

/* Call after MX_USART1_UART_Init() or MX_UART5_Init() (115200 8N1). */
HAL_StatusTypeDef Stage1Vision_Init(UART_HandleTypeDef *huart);
/* Compute CRC-8/SMBUS (poly 0x07, init 0x00) over payload bytes [2..10]. */
uint8_t Stage1Vision_Crc8(const uint8_t *data, uint8_t len);
/* Feed one byte from UART RX interrupt or host test; do not call concurrently. */
void Stage1Vision_ProcessByte(uint8_t byte);
/* Returns false until the first valid vision frame (type=0x01) has been received. */
bool Stage1Vision_GetLatest(Stage1Vision_Obs_t *out);
/* Returns false until the first valid Stage-2 control frame (type=0x02) has been received. */
bool Stage1Vision_GetLatestCtrl(Stage1Vision_Ctrl_t *out);
/* Copies live reception counters and timestamps atomically. */
void Stage1Vision_GetDiagnostics(Stage1Vision_Diagnostics_t *out);
/* Call before HAL_UART_IRQHandler(&huart5) so hardware error flags are observed first. */
void Stage1Vision_RecordUartIrq(UART_HandleTypeDef *huart);
/* Dispatched from HAL_UART_RxCpltCallback / HAL_UART_ErrorCallback. */
void Stage1Vision_RxCpltCallback(UART_HandleTypeDef *huart);
void Stage1Vision_ErrorCallback(UART_HandleTypeDef *huart);

#endif
