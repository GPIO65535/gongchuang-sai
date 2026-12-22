#include <math.h>
#include <stdio.h>
#include <string.h>

#include "main.h"
#include "IMU.h"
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
    /* The real HAL resets ErrorCode on every successful rearm. */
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

static void reset_imu(UART_HandleTypeDef *huart)
{
    memset(test_uart_regs, 0, sizeof(test_uart_regs));
    memset(armed_data, 0, sizeof(armed_data));
    huart4.RxState = huart5.RxState = HAL_UART_STATE_READY;
    tick = 0U;
    primask = 0U;
    next_receive_status = HAL_OK;
    receive_calls = 0U;
    CHECK(IMU_Init(huart) == HAL_OK);
    CHECK(receive_calls == 1U && huart->RxState == HAL_UART_STATE_BUSY_RX);
}

static void interrupt(UART_HandleTypeDef *huart, uint32_t flags, uint8_t byte)
{
    huart->Instance->ISR = flags;
    huart->Instance->RDR = byte;
    if (huart == &huart4) UART4_IRQHandler();
    else UART5_IRQHandler();
}

static void send_frame(bool corrupt)
{
    uint8_t frame[] = { 0x55, 0x53, 0x00, 0x20, 0x00, 0xE0, 0x00, 0x40, 0, 0, 0 };
    for (unsigned i = 0U; i < 10U; ++i) frame[10] = (uint8_t)(frame[10] + frame[i]);
    if (corrupt) ++frame[10];
    for (unsigned i = 0U; i < sizeof(frame); ++i)
    {
        ++tick;
        interrupt(&huart4, USART_ISR_RXNE_RXFNE, frame[i]);
    }
}

static void test_frames_and_snapshot(void)
{
    IMU_Diagnostics_t diag;
    IMU_Angles_t angles;
    reset_imu(&huart4);
    memset(&diag, 0xFF, sizeof(diag));
    IMU_GetDiagnostics(&diag);
    CHECK(diag.rx_bytes == 0U && diag.frame_count == 0U && diag.checksum_errors == 0U);
    CHECK(diag.ore_errors == 0U && diag.fe_errors == 0U && diag.ne_errors == 0U);
    CHECK(diag.pe_errors == 0U && diag.rearm_errors == 0U);
    CHECK(diag.last_byte_ms == 0U && diag.last_frame_ms == 0U);
    CHECK(!IMU_GetAngles(&angles));
    send_frame(false);
    CHECK(IMU_GetAngles(&angles));
    CHECK(fabsf(angles.roll - 45.0f) < 0.001f && fabsf(angles.pitch + 45.0f) < 0.001f);
    CHECK(fabsf(angles.yaw - 90.0f) < 0.001f && angles.frame_count == 1U);
    send_frame(true);
    primask = 1U;
    const unsigned before = masked_sections;
    IMU_GetDiagnostics(&diag);
    CHECK(masked_sections == before + 1U && primask == 1U);
    CHECK(diag.rx_bytes == 22U && diag.frame_count == 1U && diag.checksum_errors == 1U);
    CHECK(diag.last_byte_ms == 22U && diag.last_frame_ms == 11U);
    CHECK(receive_calls == 23U && huart4.RxState == HAL_UART_STATE_BUSY_RX);
    primask = 0U;
    IMU_GetDiagnostics(&diag);
    CHECK(primask == 0U);
    IMU_GetDiagnostics(NULL);
    CHECK(primask == 0U);
    tick = UINT32_MAX;
    interrupt(&huart4, USART_ISR_RXNE_RXFNE, 0U);
    IMU_GetDiagnostics(&diag);
    CHECK(diag.rx_bytes == 23U && diag.last_byte_ms == UINT32_MAX && diag.last_frame_ms == 11U);
    tick = 0U;
    interrupt(&huart4, USART_ISR_RXNE_RXFNE, 0U);
    IMU_GetDiagnostics(&diag);
    CHECK(diag.last_byte_ms == 0U && diag.rx_bytes == 24U);
    send_frame(false);
    IMU_GetDiagnostics(&diag);
    CHECK(diag.frame_count == 2U && diag.checksum_errors == 1U);
}

static void test_irq_errors_and_filtering(void)
{
    IMU_Diagnostics_t diag;
    reset_imu(&huart4);
    IMU_RecordUartIrq(NULL);
    interrupt(&huart5, USART_ISR_ORE | USART_ISR_FE | USART_ISR_NE | USART_ISR_PE, 0U);
    interrupt(&huart4, USART_ISR_ORE, 0U);
    interrupt(&huart4, USART_ISR_FE, 0U);
    interrupt(&huart4, USART_ISR_NE, 0U);
    interrupt(&huart4, USART_ISR_PE, 0U);
    CHECK(huart4.RxState == HAL_UART_STATE_BUSY_RX && receive_calls == 2U);
    /* RXNE invokes RxCplt and rearms first, clearing ErrorCode before ErrorCallback. */
    tick = 100U;
    interrupt(&huart4, USART_ISR_RXNE_RXFNE | USART_ISR_ORE | USART_ISR_FE | USART_ISR_NE | USART_ISR_PE, 0U);
    IMU_GetDiagnostics(&diag);
    CHECK(diag.ore_errors == 2U && diag.fe_errors == 2U && diag.ne_errors == 2U && diag.pe_errors == 2U);
    CHECK(diag.rx_bytes == 1U && diag.last_byte_ms == 100U && diag.frame_count == 0U);
    CHECK(diag.rearm_errors == 0U && huart4.RxState == HAL_UART_STATE_BUSY_RX);
    CHECK(receive_calls == 3U);
    HAL_UART_RxCpltCallback(&huart5);
    HAL_UART_ErrorCallback(&huart5);
    IMU_GetDiagnostics(&diag);
    CHECK(diag.rx_bytes == 1U && receive_calls == 3U);
    send_frame(false);
    IMU_GetDiagnostics(&diag);
    CHECK(diag.frame_count == 1U && diag.rx_bytes == 12U && diag.last_frame_ms == 111U);
    CHECK(diag.ore_errors == 2U && diag.fe_errors == 2U && diag.rearm_errors == 0U);
    reset_imu(&huart5);
    interrupt(&huart4, USART_ISR_ORE, 0U);
    interrupt(&huart5, USART_ISR_FE, 0U);
    IMU_GetDiagnostics(&diag);
    CHECK(diag.ore_errors == 0U && diag.fe_errors == 1U && diag.ne_errors == 0U);
    CHECK(diag.rx_bytes == 0U && diag.frame_count == 0U && diag.checksum_errors == 0U);
}

static void test_rearm_failures(void)
{
    IMU_Diagnostics_t diag;
    reset_imu(&huart4);
    next_receive_status = HAL_BUSY;
    interrupt(&huart4, USART_ISR_RXNE_RXFNE, 0U);
    IMU_GetDiagnostics(&diag);
    CHECK(diag.rearm_errors == 1U && diag.rx_bytes == 1U);
    next_receive_status = HAL_ERROR;
    HAL_UART_ErrorCallback(&huart4);
    IMU_GetDiagnostics(&diag);
    CHECK(diag.rearm_errors == 2U);
    HAL_UART_ErrorCallback(&huart4);
    CHECK(huart4.RxState == HAL_UART_STATE_BUSY_RX);
    huart4.RxState = HAL_UART_STATE_READY;
    next_receive_status = HAL_TIMEOUT;
    CHECK(IMU_Init(&huart4) == HAL_TIMEOUT);
    IMU_GetDiagnostics(&diag);
    CHECK(diag.rearm_errors == 1U && diag.rx_bytes == 0U && diag.frame_count == 0U);
    CHECK(diag.last_byte_ms == 0U && diag.last_frame_ms == 0U);
    CHECK(IMU_Init(NULL) == HAL_ERROR);
    UART_HandleTypeDef unsupported = { USART1, HAL_UART_STATE_READY, 0U };
    CHECK(IMU_Init(&unsupported) == HAL_ERROR);
}

int main(void)
{
    test_frames_and_snapshot();
    test_irq_errors_and_filtering();
    test_rearm_failures();
    printf("IMU host: %u checks, %u failures\n", checks, failures);
    return failures == 0U ? 0 : 1;
}
