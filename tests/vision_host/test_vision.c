#include <math.h>
#include <stdio.h>
#include <string.h>

#include "main.h"
#include "IMU.h"
#include "Stage1Vision.h"
#include "stm32h7xx_it.h"

USART_TypeDef test_uart_regs[3];
UART_HandleTypeDef huart1 = { USART1, HAL_UART_STATE_READY, 0U };
UART_HandleTypeDef huart4 = { UART4, HAL_UART_STATE_READY, 0U };
UART_HandleTypeDef huart5 = { UART5, HAL_UART_STATE_READY, 0U };
TIM_HandleTypeDef htim6;

static uint8_t *armed_data[3];
static HAL_StatusTypeDef next_receive_status;
static uint32_t tick, primask;
static unsigned checks, failures, receive_calls, masked_sections;

#define CHECK(condition) do { ++checks; if (!(condition)) { \
    ++failures; printf("FAIL line %u: %s\n", __LINE__, #condition); } } while (0)

uint32_t HAL_GetTick(void) { return tick; }
uint32_t __get_PRIMASK(void) { return primask; }
void __disable_irq(void) { primask = 1U; ++masked_sections; }
void __set_PRIMASK(uint32_t value) { primask = value; }
void HAL_TIM_IRQHandler(TIM_HandleTypeDef *timer) { (void)timer; }

HAL_StatusTypeDef HAL_UART_Receive_IT(UART_HandleTypeDef *huart, uint8_t *data, uint16_t size)
{
    HAL_StatusTypeDef result = next_receive_status;
    ++receive_calls;
    next_receive_status = HAL_OK;
    CHECK(size == 1U && data != NULL);
    if (result != HAL_OK) return result;
    if (huart->RxState != HAL_UART_STATE_READY) return HAL_BUSY;
    armed_data[huart->Instance - test_uart_regs] = data;
    huart->RxState = HAL_UART_STATE_BUSY_RX;
    huart->ErrorCode = 0U;
    return HAL_OK;
}

void HAL_UART_IRQHandler(UART_HandleTypeDef *huart)
{
    const uint32_t flags = huart->Instance->ISR;
    const uint32_t errors = flags & (USART_ISR_ORE | USART_ISR_FE | USART_ISR_NE | USART_ISR_PE);
    huart->Instance->ISR = 0U;
    huart->ErrorCode = errors;
    if ((flags & USART_ISR_RXNE_RXFNE) && huart->RxState == HAL_UART_STATE_BUSY_RX)
    {
        *armed_data[huart->Instance - test_uart_regs] = (uint8_t)huart->Instance->RDR;
        huart->RxState = HAL_UART_STATE_READY;
        HAL_UART_RxCpltCallback(huart);
    }
    if (errors != 0U)
    {
        if ((huart->ErrorCode & USART_ISR_ORE) != 0U)
        {
            huart->RxState = HAL_UART_STATE_READY;
        }
        HAL_UART_ErrorCallback(huart);
    }
}

static void reset_both(UART_HandleTypeDef *vis_huart)
{
    memset(test_uart_regs, 0, sizeof(test_uart_regs));
    memset(armed_data, 0, sizeof(armed_data));
    huart1.RxState = huart4.RxState = huart5.RxState = HAL_UART_STATE_READY;
    tick = 0U;
    primask = 0U;
    next_receive_status = HAL_OK;
    receive_calls = 0U;
    CHECK(IMU_Init(&huart4) == HAL_OK);
    CHECK(Stage1Vision_Init(vis_huart) == HAL_OK);
    CHECK(receive_calls == 2U);
    CHECK(huart4.RxState == HAL_UART_STATE_BUSY_RX && vis_huart->RxState == HAL_UART_STATE_BUSY_RX);
}

static void irq_byte(UART_HandleTypeDef *huart, uint32_t flags, uint8_t byte)
{
    huart->Instance->ISR = flags;
    huart->Instance->RDR = byte;
    if (huart == &huart4) UART4_IRQHandler();
    else if (huart == &huart1) USART1_IRQHandler();
    else UART5_IRQHandler();
}

static void build_vision_frame(uint8_t out[STAGE1_VISION_FRAME_SIZE], uint8_t seq, uint8_t flags,
                               uint16_t width_px, uint16_t ybot_px, int16_t cx_err_px)
{
    const uint16_t raw_cx = (uint16_t)cx_err_px;
    out[0] = STAGE1_VISION_SYNC0;
    out[1] = STAGE1_VISION_SYNC1;
    out[2] = STAGE1_VISION_TYPE_TURN;
    out[3] = seq;
    out[4] = flags;
    out[5] = (uint8_t)(width_px & 0xFFU);
    out[6] = (uint8_t)(width_px >> 8);
    out[7] = (uint8_t)(ybot_px & 0xFFU);
    out[8] = (uint8_t)(ybot_px >> 8);
    out[9] = (uint8_t)(raw_cx & 0xFFU);
    out[10] = (uint8_t)(raw_cx >> 8);
    out[11] = Stage1Vision_Crc8(&out[2], STAGE1_VISION_FRAME_SIZE - 3U);
}

static void send_vision_frame(UART_HandleTypeDef *huart, uint8_t seq, uint8_t flags,
                              uint16_t w, uint16_t yb, int16_t cx, bool corrupt)
{
    uint8_t frame[STAGE1_VISION_FRAME_SIZE];
    unsigned i;
    build_vision_frame(frame, seq, flags, w, yb, cx);
    if (corrupt) frame[STAGE1_VISION_FRAME_SIZE - 1U] ^= 0xFFU;
    for (i = 0U; i < STAGE1_VISION_FRAME_SIZE; ++i)
    {
        ++tick;
        irq_byte(huart, USART_ISR_RXNE_RXFNE, frame[i]);
    }
}

static void build_ctrl_frame(uint8_t out[STAGE1_VISION_FRAME_SIZE], uint8_t seq, uint8_t mode,
                             int16_t speed_pwm, int16_t target_yaw10, uint8_t plow_deg, uint8_t cam_deg)
{
    const uint16_t raw_spd = (uint16_t)speed_pwm;
    const uint16_t raw_yaw = (uint16_t)target_yaw10;
    out[0] = STAGE1_VISION_SYNC0;
    out[1] = STAGE1_VISION_SYNC1;
    out[2] = STAGE1_VISION_TYPE_CTRL;
    out[3] = seq;
    out[4] = mode;
    out[5] = (uint8_t)(raw_spd & 0xFFU);
    out[6] = (uint8_t)(raw_spd >> 8);
    out[7] = (uint8_t)(raw_yaw & 0xFFU);
    out[8] = (uint8_t)(raw_yaw >> 8);
    out[9] = plow_deg;
    out[10] = cam_deg;
    out[11] = Stage1Vision_Crc8(&out[2], STAGE1_VISION_FRAME_SIZE - 3U);
}

static void send_ctrl_frame(UART_HandleTypeDef *huart, uint8_t seq, uint8_t mode,
                            int16_t speed_pwm, int16_t target_yaw10, uint8_t plow_deg, uint8_t cam_deg,
                            bool corrupt)
{
    uint8_t frame[STAGE1_VISION_FRAME_SIZE];
    unsigned i;
    build_ctrl_frame(frame, seq, mode, speed_pwm, target_yaw10, plow_deg, cam_deg);
    if (corrupt) frame[STAGE1_VISION_FRAME_SIZE - 1U] ^= 0xFFU;
    for (i = 0U; i < STAGE1_VISION_FRAME_SIZE; ++i)
    {
        ++tick;
        irq_byte(huart, USART_ISR_RXNE_RXFNE, frame[i]);
    }
}

static void send_imu_frame(void)
{
    uint8_t frame[] = { 0x55, 0x53, 0x00, 0x20, 0x00, 0xE0, 0x00, 0x40, 0, 0, 0 };
    unsigned i;
    for (i = 0U; i < 10U; ++i) frame[10] = (uint8_t)(frame[10] + frame[i]);
    for (i = 0U; i < sizeof(frame); ++i)
    {
        ++tick;
        irq_byte(&huart4, USART_ISR_RXNE_RXFNE, frame[i]);
    }
}

static void test_parser_and_resync(UART_HandleTypeDef *vis_huart)
{
    Stage1Vision_Obs_t obs;
    Stage1Vision_Diagnostics_t diag;
    const uint8_t noise[] = { 0x00, 0xAA, 0xAA, 0x12, 0xAA, 0x55, 0x99, 0xAA, 0x55, 0xAA };
    unsigned i;

    reset_both(vis_huart);
    CHECK(!Stage1Vision_GetLatest(&obs));
    CHECK(!Stage1Vision_GetLatest(NULL));
    Stage1Vision_GetDiagnostics(NULL);

    for (i = 0U; i < sizeof(noise); ++i)
    {
        ++tick;
        irq_byte(vis_huart, USART_ISR_RXNE_RXFNE, noise[i]);
    }
    CHECK(!Stage1Vision_GetLatest(&obs));

    send_vision_frame(vis_huart, 7U, STAGE1_VISION_FLAG_VALID | STAGE1_VISION_FLAG_TURN_READY,
                      189U, 260U, -49, false);
    CHECK(Stage1Vision_GetLatest(&obs));
    CHECK(obs.seq == 7U);
    CHECK(obs.flags == (STAGE1_VISION_FLAG_VALID | STAGE1_VISION_FLAG_TURN_READY));
    CHECK(obs.width_px == 189U && obs.ybot_px == 260U && obs.cx_err_px == -49);
    CHECK(obs.frame_count == 1U);

    send_vision_frame(vis_huart, 8U, STAGE1_VISION_FLAG_VALID, 338U, 342U, 55, true);
    Stage1Vision_GetDiagnostics(&diag);
    CHECK(diag.frame_count == 1U && diag.crc_errors == 1U);
    CHECK(Stage1Vision_GetLatest(&obs) && obs.seq == 7U && obs.width_px == 189U);

    /* Corrupted last byte == 0xAA immediately starts the next sync sequence. */
    uint8_t bad_tail[STAGE1_VISION_FRAME_SIZE];
    build_vision_frame(bad_tail, 9U, 0U, 100U, 200U, 10);
    bad_tail[STAGE1_VISION_FRAME_SIZE - 1U] = STAGE1_VISION_SYNC0;
    for (i = 0U; i < STAGE1_VISION_FRAME_SIZE; ++i)
    {
        ++tick;
        irq_byte(vis_huart, USART_ISR_RXNE_RXFNE, bad_tail[i]);
    }
    /* Follow with remaining 11 bytes (starting at SYNC1) to test resync on tail 0xAA. */
    uint8_t next_frame[STAGE1_VISION_FRAME_SIZE];
    build_vision_frame(next_frame, 10U, STAGE1_VISION_FLAG_VALID, 147U, 255U, 58);
    for (i = 1U; i < STAGE1_VISION_FRAME_SIZE; ++i)
    {
        ++tick;
        irq_byte(vis_huart, USART_ISR_RXNE_RXFNE, next_frame[i]);
    }
    CHECK(Stage1Vision_GetLatest(&obs));
    CHECK(obs.seq == 10U && obs.width_px == 147U && obs.ybot_px == 255U && obs.cx_err_px == 58);
    CHECK(obs.frame_count == 2U);

    /* Stage-2 control frame (type=0x02) parses alongside type=0x01 without overwriting obs. */
    Stage1Vision_Ctrl_t ctrl;
    CHECK(!Stage1Vision_GetLatestCtrl(&ctrl));
    CHECK(!Stage1Vision_GetLatestCtrl(NULL));
    send_ctrl_frame(vis_huart, 42U, STAGE1_CTRL_MODE_DRIVE_YAW, -9500, -1350, 120U, 255U, false);
    CHECK(Stage1Vision_GetLatestCtrl(&ctrl));
    CHECK(ctrl.seq == 42U && ctrl.mode == STAGE1_CTRL_MODE_DRIVE_YAW);
    CHECK(ctrl.speed_pwm == -9500 && ctrl.target_yaw10 == -1350);
    CHECK(ctrl.plow_deg == 120U && ctrl.cam_deg == 255U && ctrl.frame_count == 1U);
    send_ctrl_frame(vis_huart, 43U, STAGE1_CTRL_MODE_TURN_YAW, 0, 1800, 60U, 90U, true);
    Stage1Vision_GetDiagnostics(&diag);
    CHECK(diag.ctrl_frame_count == 1U && diag.frame_count == 2U);
    CHECK(Stage1Vision_GetLatest(&obs) && obs.seq == 10U);
}

static void test_concurrent_imu_and_vision_and_errors(UART_HandleTypeDef *vis_huart)
{
    IMU_Angles_t angles;
    IMU_Diagnostics_t imu_diag;
    Stage1Vision_Obs_t obs;
    Stage1Vision_Diagnostics_t vis_diag;

    reset_both(vis_huart);
    send_imu_frame();
    send_vision_frame(vis_huart, 1U, STAGE1_VISION_FLAG_VALID, 165U, 250U, -12, false);
    CHECK(IMU_GetAngles(&angles) && angles.frame_count == 1U && fabsf(angles.yaw - 90.0f) < 0.01f);
    CHECK(Stage1Vision_GetLatest(&obs) && obs.frame_count == 1U && obs.width_px == 165U);

    /* Hardware errors on vision UART must NOT contaminate UART4 IMU counters, and vice versa. */
    irq_byte(vis_huart, USART_ISR_ORE | USART_ISR_FE, 0U);
    irq_byte(vis_huart, USART_ISR_NE | USART_ISR_PE, 0U);
    irq_byte(&huart4, USART_ISR_ORE, 0U);

    IMU_GetDiagnostics(&imu_diag);
    Stage1Vision_GetDiagnostics(&vis_diag);
    CHECK(imu_diag.ore_errors == 1U && imu_diag.fe_errors == 0U && imu_diag.ne_errors == 0U);
    CHECK(vis_diag.ore_errors == 1U && vis_diag.fe_errors == 1U &&
          vis_diag.ne_errors == 1U && vis_diag.pe_errors == 1U);
    CHECK(huart4.RxState == HAL_UART_STATE_BUSY_RX && vis_huart->RxState == HAL_UART_STATE_BUSY_RX);

    /* Rearm failure accounting + recovery. */
    next_receive_status = HAL_BUSY;
    irq_byte(vis_huart, USART_ISR_RXNE_RXFNE, 0x00U);
    Stage1Vision_GetDiagnostics(&vis_diag);
    CHECK(vis_diag.rearm_errors == 1U);
    HAL_UART_ErrorCallback(vis_huart);
    CHECK(vis_huart->RxState == HAL_UART_STATE_BUSY_RX);

    /* Tick wraparound + PRIMASK preservation. */
    tick = UINT32_MAX;
    irq_byte(vis_huart, USART_ISR_RXNE_RXFNE, 0x00U);
    primask = 1U;
    const unsigned before = masked_sections;
    Stage1Vision_GetDiagnostics(&vis_diag);
    CHECK(masked_sections == before + 1U && primask == 1U && vis_diag.last_byte_ms == UINT32_MAX);
    primask = 0U;

    /* Invalid handle rejection. */
    CHECK(Stage1Vision_Init(NULL) == HAL_ERROR);
    CHECK(Stage1Vision_Init(&huart4) == HAL_ERROR);
}

int main(void)
{
    test_parser_and_resync(&huart1);
    test_concurrent_imu_and_vision_and_errors(&huart1);
    test_parser_and_resync(&huart5);
    test_concurrent_imu_and_vision_and_errors(&huart5);
    printf("Vision host: %u checks, %u failures\n", checks, failures);
    return failures == 0U ? 0 : 1;
}
