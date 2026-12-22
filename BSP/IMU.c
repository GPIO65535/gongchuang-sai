#include "IMU.h"
#include "Stage1Vision.h"

#define IMU_FRAME_SIZE 11U
#define IMU_FRAME_HEADER 0x55U
#define IMU_ANGLE_TYPE 0x53U
#define IMU_ANGLE_SCALE (180.0f / 32768.0f)

static UART_HandleTypeDef *imu_uart;
static uint8_t imu_rx_byte;
static uint8_t imu_frame[IMU_FRAME_SIZE];
static uint8_t imu_index;
static volatile uint32_t imu_frame_count;
static volatile IMU_Diagnostics_t imu_diagnostics;

volatile float Roll;
volatile float Pitch;
volatile float Yaw;

static HAL_StatusTypeDef ReceiveByte(UART_HandleTypeDef *huart)
{
    const HAL_StatusTypeDef status = HAL_UART_Receive_IT(huart, &imu_rx_byte, 1U);
    if (status != HAL_OK)
    {
        ++imu_diagnostics.rearm_errors;
    }
    return status;
}

HAL_StatusTypeDef IMU_Init(UART_HandleTypeDef *huart)
{
    if (huart == NULL || (huart->Instance != UART4 && huart->Instance != UART5))
    {
        return HAL_ERROR;
    }

    imu_uart = huart;
    imu_index = 0U;
    imu_frame_count = 0U;
    imu_diagnostics = (IMU_Diagnostics_t){0};
    Roll = 0.0f;
    Pitch = 0.0f;
    Yaw = 0.0f;

    /* GPIO, clock and IRQ are configured by MX_UART4_Init() or MX_UART5_Init(). */
    return ReceiveByte(huart);
}

void IMU_ProcessByte(uint8_t byte)
{
    uint8_t checksum = 0U;
    uint8_t i;
    uint16_t raw;

    if (imu_index == 0U)
    {
        if (byte == IMU_FRAME_HEADER)
        {
            imu_frame[0] = byte;
            imu_index = 1U;
        }
        return;
    }

    if (imu_index == 1U)
    {
        if (byte == IMU_ANGLE_TYPE)
        {
            imu_frame[1] = byte;
            imu_index = 2U;
        }
        else if (byte != IMU_FRAME_HEADER)
        {
            imu_index = 0U;
        }
        return;
    }

    imu_frame[imu_index++] = byte;
    if (imu_index < IMU_FRAME_SIZE)
    {
        return;
    }

    for (i = 0U; i < IMU_FRAME_SIZE - 1U; ++i)
    {
        checksum = (uint8_t)(checksum + imu_frame[i]);
    }

    if (checksum == imu_frame[IMU_FRAME_SIZE - 1U])
    {
        raw = (uint16_t)imu_frame[2] | ((uint16_t)imu_frame[3] << 8);
        Roll = (float)(int16_t)raw * IMU_ANGLE_SCALE;
        raw = (uint16_t)imu_frame[4] | ((uint16_t)imu_frame[5] << 8);
        Pitch = (float)(int16_t)raw * IMU_ANGLE_SCALE;
        raw = (uint16_t)imu_frame[6] | ((uint16_t)imu_frame[7] << 8);
        Yaw = (float)(int16_t)raw * IMU_ANGLE_SCALE;
        ++imu_frame_count;
        imu_diagnostics.last_frame_ms = HAL_GetTick();
    }
    else
    {
        ++imu_diagnostics.checksum_errors;
    }

    /* The last byte may also be the next frame's header after data loss. */
    imu_index = (byte == IMU_FRAME_HEADER) ? 1U : 0U;
    if (imu_index == 1U)
    {
        imu_frame[0] = IMU_FRAME_HEADER;
    }
}

bool IMU_GetAngles(IMU_Angles_t *angles)
{
    uint32_t primask;
    bool valid;

    if (angles == NULL)
    {
        return false;
    }

    primask = __get_PRIMASK();
    __disable_irq();
    valid = (imu_frame_count != 0U);
    if (valid)
    {
        angles->roll = Roll;
        angles->pitch = Pitch;
        angles->yaw = Yaw;
        angles->frame_count = imu_frame_count;
    }
    __set_PRIMASK(primask);
    return valid;
}

void IMU_GetDiagnostics(IMU_Diagnostics_t *out)
{
    uint32_t primask;
    if (out == NULL)
    {
        return;
    }
    primask = __get_PRIMASK();
    __disable_irq();
    *out = imu_diagnostics;
    out->frame_count = imu_frame_count;
    __set_PRIMASK(primask);
}

void IMU_RecordUartIrq(UART_HandleTypeDef *huart)
{
    uint32_t flags;
    if (huart == NULL || huart != imu_uart)
    {
        return;
    }
    flags = READ_REG(huart->Instance->ISR);
    if ((flags & USART_ISR_ORE) != 0U) ++imu_diagnostics.ore_errors;
    if ((flags & USART_ISR_FE) != 0U) ++imu_diagnostics.fe_errors;
    if ((flags & USART_ISR_NE) != 0U) ++imu_diagnostics.ne_errors;
    if ((flags & USART_ISR_PE) != 0U) ++imu_diagnostics.pe_errors;
}

void HAL_UART_RxCpltCallback(UART_HandleTypeDef *huart)
{
    if (huart == imu_uart)
    {
        ++imu_diagnostics.rx_bytes;
        imu_diagnostics.last_byte_ms = HAL_GetTick();
        IMU_ProcessByte(imu_rx_byte);
        (void)ReceiveByte(huart);
    }
    else
    {
        Stage1Vision_RxCpltCallback(huart);
    }
}

void HAL_UART_ErrorCallback(UART_HandleTypeDef *huart)
{
    if (huart == imu_uart)
    {
        imu_index = 0U;
        if (huart->RxState == HAL_UART_STATE_READY)
        {
            (void)ReceiveByte(huart);
        }
    }
    else
    {
        Stage1Vision_ErrorCallback(huart);
    }
}
