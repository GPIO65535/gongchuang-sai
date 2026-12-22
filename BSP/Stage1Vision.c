#include "Stage1Vision.h"

static UART_HandleTypeDef *vision_uart;
static uint8_t vision_rx_byte;
static uint8_t vision_frame[STAGE1_VISION_FRAME_SIZE];
static uint8_t vision_index;
static volatile Stage1Vision_Obs_t vision_latest;
static volatile Stage1Vision_Ctrl_t vision_ctrl_latest;
static volatile Stage1Vision_Diagnostics_t vision_diagnostics;

static HAL_StatusTypeDef ReceiveByte(UART_HandleTypeDef *huart)
{
    const HAL_StatusTypeDef status = HAL_UART_Receive_IT(huart, &vision_rx_byte, 1U);
    if (status != HAL_OK)
    {
        ++vision_diagnostics.rearm_errors;
    }
    return status;
}

uint8_t Stage1Vision_Crc8(const uint8_t *data, uint8_t len)
{
    uint8_t crc = 0U;
    uint8_t i;
    uint8_t bit;

    for (i = 0U; i < len; ++i)
    {
        crc ^= data[i];
        for (bit = 0U; bit < 8U; ++bit)
        {
            if ((crc & 0x80U) != 0U)
            {
                crc = (uint8_t)((crc << 1) ^ 0x07U);
            }
            else
            {
                crc = (uint8_t)(crc << 1);
            }
        }
    }
    return crc;
}

HAL_StatusTypeDef Stage1Vision_Init(UART_HandleTypeDef *huart)
{
    if (huart == NULL || (huart->Instance != USART1 && huart->Instance != UART5))
    {
        return HAL_ERROR;
    }

    vision_uart = huart;
    vision_index = 0U;
    vision_latest = (Stage1Vision_Obs_t){0};
    vision_ctrl_latest = (Stage1Vision_Ctrl_t){0};
    vision_diagnostics = (Stage1Vision_Diagnostics_t){0};

    return ReceiveByte(huart);
}

void Stage1Vision_ProcessByte(uint8_t byte)
{
    uint8_t crc;
    uint16_t raw_w;
    uint16_t raw_yb;
    uint16_t raw_cx;

    if (vision_index == 0U)
    {
        if (byte == STAGE1_VISION_SYNC0)
        {
            vision_frame[0] = byte;
            vision_index = 1U;
        }
        return;
    }

    if (vision_index == 1U)
    {
        if (byte == STAGE1_VISION_SYNC1)
        {
            vision_frame[1] = byte;
            vision_index = 2U;
        }
        else if (byte != STAGE1_VISION_SYNC0)
        {
            vision_index = 0U;
        }
        return;
    }

    if (vision_index == 2U)
    {
        if (byte == STAGE1_VISION_TYPE_TURN || byte == STAGE1_VISION_TYPE_CTRL)
        {
            vision_frame[2] = byte;
            vision_index = 3U;
        }
        else if (byte == STAGE1_VISION_SYNC0)
        {
            vision_frame[0] = byte;
            vision_index = 1U;
        }
        else
        {
            vision_index = 0U;
        }
        return;
    }

    vision_frame[vision_index++] = byte;
    if (vision_index < STAGE1_VISION_FRAME_SIZE)
    {
        return;
    }

    crc = Stage1Vision_Crc8(&vision_frame[2], STAGE1_VISION_FRAME_SIZE - 3U);
    if (crc == vision_frame[STAGE1_VISION_FRAME_SIZE - 1U])
    {
        if (vision_frame[2] == STAGE1_VISION_TYPE_TURN)
        {
            raw_w = (uint16_t)vision_frame[5] | ((uint16_t)vision_frame[6] << 8);
            raw_yb = (uint16_t)vision_frame[7] | ((uint16_t)vision_frame[8] << 8);
            raw_cx = (uint16_t)vision_frame[9] | ((uint16_t)vision_frame[10] << 8);
            vision_latest.seq = vision_frame[3];
            vision_latest.flags = vision_frame[4];
            vision_latest.width_px = raw_w;
            vision_latest.ybot_px = raw_yb;
            vision_latest.cx_err_px = (int16_t)raw_cx;
            ++vision_latest.frame_count;
            vision_diagnostics.frame_count = vision_latest.frame_count;
            vision_diagnostics.last_frame_ms = HAL_GetTick();
        }
        else if (vision_frame[2] == STAGE1_VISION_TYPE_CTRL)
        {
            raw_w = (uint16_t)vision_frame[5] | ((uint16_t)vision_frame[6] << 8);
            raw_yb = (uint16_t)vision_frame[7] | ((uint16_t)vision_frame[8] << 8);
            vision_ctrl_latest.seq = vision_frame[3];
            vision_ctrl_latest.mode = vision_frame[4];
            vision_ctrl_latest.speed_pwm = (int16_t)raw_w;
            vision_ctrl_latest.target_yaw10 = (int16_t)raw_yb;
            vision_ctrl_latest.plow_deg = vision_frame[9];
            vision_ctrl_latest.cam_deg = vision_frame[10];
            ++vision_ctrl_latest.frame_count;
            vision_diagnostics.ctrl_frame_count = vision_ctrl_latest.frame_count;
            vision_diagnostics.last_ctrl_ms = HAL_GetTick();
        }
    }
    else
    {
        ++vision_diagnostics.crc_errors;
    }

    /* Resync immediately if the last byte happens to be the next sync byte. */
    vision_index = (byte == STAGE1_VISION_SYNC0) ? 1U : 0U;
    if (vision_index == 1U)
    {
        vision_frame[0] = STAGE1_VISION_SYNC0;
    }
}

bool Stage1Vision_GetLatest(Stage1Vision_Obs_t *out)
{
    uint32_t primask;
    bool valid;

    if (out == NULL)
    {
        return false;
    }

    primask = __get_PRIMASK();
    __disable_irq();
    valid = (vision_latest.frame_count != 0U);
    if (valid)
    {
        *out = vision_latest;
    }
    __set_PRIMASK(primask);
    return valid;
}

bool Stage1Vision_GetLatestCtrl(Stage1Vision_Ctrl_t *out)
{
    uint32_t primask;
    bool valid;

    if (out == NULL)
    {
        return false;
    }

    primask = __get_PRIMASK();
    __disable_irq();
    valid = (vision_ctrl_latest.frame_count != 0U);
    if (valid)
    {
        *out = vision_ctrl_latest;
    }
    __set_PRIMASK(primask);
    return valid;
}

void Stage1Vision_GetDiagnostics(Stage1Vision_Diagnostics_t *out)
{
    uint32_t primask;

    if (out == NULL)
    {
        return;
    }

    primask = __get_PRIMASK();
    __disable_irq();
    *out = vision_diagnostics;
    out->frame_count = vision_latest.frame_count;
    out->ctrl_frame_count = vision_ctrl_latest.frame_count;
    __set_PRIMASK(primask);
}

void Stage1Vision_RecordUartIrq(UART_HandleTypeDef *huart)
{
    uint32_t flags;

    if (huart == NULL || huart != vision_uart)
    {
        return;
    }

    flags = READ_REG(huart->Instance->ISR);
    if ((flags & USART_ISR_ORE) != 0U) ++vision_diagnostics.ore_errors;
    if ((flags & USART_ISR_FE) != 0U) ++vision_diagnostics.fe_errors;
    if ((flags & USART_ISR_NE) != 0U) ++vision_diagnostics.ne_errors;
    if ((flags & USART_ISR_PE) != 0U) ++vision_diagnostics.pe_errors;
}

void Stage1Vision_RxCpltCallback(UART_HandleTypeDef *huart)
{
    if (huart != NULL && huart == vision_uart)
    {
        ++vision_diagnostics.rx_bytes;
        vision_diagnostics.last_byte_ms = HAL_GetTick();
        Stage1Vision_ProcessByte(vision_rx_byte);
        (void)ReceiveByte(huart);
    }
}

void Stage1Vision_ErrorCallback(UART_HandleTypeDef *huart)
{
    if (huart != NULL && huart == vision_uart)
    {
        vision_index = 0U;
        if (huart->RxState == HAL_UART_STATE_READY)
        {
            (void)ReceiveByte(huart);
        }
    }
}
