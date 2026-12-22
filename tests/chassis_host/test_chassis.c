#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "ChassisTest.h"
#include "tim.h"
#include "usart.h"

TIM_HandleTypeDef htim1, htim2, htim3, htim8;
static TIM_TypeDef pwm[4];
TIM_HandleTypeDef htim5 = { .Instance = &pwm[0] };
TIM_HandleTypeDef htim4 = { .Instance = &pwm[1] };
TIM_HandleTypeDef htim15 = { .Instance = &pwm[2] };
TIM_HandleTypeDef htim12 = { .Instance = &pwm[3] };
static USART_TypeDef serial;
UART_HandleTypeDef huart1 = { &serial };

static uint32_t tick;
static unsigned int encoders_started;
static unsigned int drive_starts;
static float drive[4];
static char output[512];
static char pwm_output[128];

static void expect_drive(float m1, float m2, float m3, float m4)
{
    assert(drive[0] == m1 && drive[1] == m2 && drive[2] == m3 && drive[3] == m4);
}

HAL_StatusTypeDef HAL_TIM_Encoder_Start(TIM_HandleTypeDef *timer, uint32_t channels)
{
    assert(channels == TIM_CHANNEL_ALL);
    if (timer == &htim2) encoders_started |= 1U;
    if (timer == &htim3) encoders_started |= 2U;
    if (timer == &htim1) encoders_started |= 4U;
    if (timer == &htim8) encoders_started |= 8U;
    return HAL_OK;
}

uint32_t HAL_GetTick(void) { return tick; }
void Error_Handler(void) { assert(!"unexpected Error_Handler"); }
void Motor_Start(void)
{
    ++drive_starts;
    for (unsigned int i = 0; i < 4U; ++i)
    {
        pwm[i].ARR = 23999U;
        pwm[i].CR1 = TIM_CR1_CEN;
        pwm[i].CCER = i < 2U ? TIM_CCER_CC3E : TIM_CCER_CC1E;
    }
    pwm[2].BDTR = TIM_BDTR_MOE;
}
void Motor1_Control(float counts) { drive[0] = counts; pwm[0].CCR3 = counts < 0 ? 0U : (uint32_t)counts; }
void Motor2_Control(float counts) { drive[1] = counts; pwm[1].CCR3 = counts < 0 ? 0U : (uint32_t)counts; }
void Motor3_Control(float counts) { drive[2] = counts; pwm[2].CCR1 = counts < 0 ? 0U : (uint32_t)counts; }
void Motor4_Control(float counts) { drive[3] = counts; pwm[3].CCR1 = counts < 0 ? 0U : (uint32_t)counts; }

HAL_StatusTypeDef HAL_UART_Transmit(UART_HandleTypeDef *uart, const uint8_t *data,
                                   uint16_t length, uint32_t timeout)
{
    assert(uart == &huart1 && timeout > 0U && timeout <= 50U);
    expect_drive(0, 0, 0, 0);
    assert(length < sizeof output);
    char *destination = length >= 4U && memcmp(data, "PWM ", 4U) == 0 ? pwm_output : output;
    assert(destination == output || length < sizeof pwm_output);
    memcpy(destination, data, length);
    destination[length] = '\0';
    return HAL_OK;
}

static void send(const char *command)
{
    while (*command != '\0')
    {
        serial.RDR = (unsigned char)*command++;
        serial.ISR = UART_FLAG_RXNE;
        ChassisTest_Poll();
        serial.ISR = 0U;
    }
}

int main(void)
{
    ChassisTest_Init();
    assert(encoders_started == 15U && drive_starts == 1U);
    expect_drive(0, 0, 0, 0);

    send("f\r");
    assert(strstr(output, "map") != NULL);
    expect_drive(0, 0, 0, 0);

    htim2.counter = 65534U;
    htim3.counter = 2U;
    htim1.counter = 100U;
    htim8.counter = 200U;
    send("1+");
    expect_drive(0, 0, 0, 0);
    send("\r\n");
    expect_drive(3600, 0, 0, 0);
    htim2.counter = 3U;
    htim3.counter = 65534U;
    htim1.counter = 103U;
    htim8.counter = 194U;
    tick = 499U;
    ChassisTest_Poll();
    expect_drive(3600, 0, 0, 0);
    tick = 500U;
    ChassisTest_Poll();
    expect_drive(0, 0, 0, 0);
    assert(strstr(output, "delta=5,-4,3,-6") != NULL);

    send("2-\r");
    expect_drive(0, -3600, 0, 0);
    send("3+\r");
    expect_drive(0, -3600, 0, 0);
    send("x");
    expect_drive(0, 0, 0, 0);

    send("\re\r");
    assert(strcmp(output, "raw=3,65534,103,194\r\n") == 0);

    send("a\r");
    expect_drive(3600, 3600, 3600, 3600);
    tick += 499U;
    ChassisTest_Poll();
    expect_drive(3600, 3600, 3600, 3600);
    ++tick;
    ChassisTest_Poll();
    expect_drive(0, 0, 0, 0);
    assert(strstr(output, "timeout") != NULL);

    send("b\r");
    expect_drive(6000, 6000, 6000, 6000);
    tick += 1999U;
    ChassisTest_Poll();
    expect_drive(6000, 6000, 6000, 6000);
    ++tick;
    ChassisTest_Poll();
    expect_drive(0, 0, 0, 0);
    assert(strstr(output, "timeout") != NULL);
    assert(strstr(pwm_output, "CCR=6000,6000,6000,6000 ARR=23999,23999,23999,23999 CEN=F CCEN=F TIM15_MOE=1") != NULL);
    send("b\r");
    expect_drive(6000, 6000, 6000, 6000);
    send("x\r");
    expect_drive(0, 0, 0, 0);
    send("a\r");
    expect_drive(3600, 3600, 3600, 3600);
    send("x\r");

    send("m +2 -4 +3 -1\r");
    send("p 20\r");
    send("f\r");
    expect_drive(-4800, 4800, 4800, -4800);
    send("x\r");
    send("l\r");
    expect_drive(-4800, -4800, 4800, 4800);
    send("x\r");
    send("r\r");
    expect_drive(4800, 4800, -4800, -4800);
    serial.ISR = UART_FLAG_ORE | UART_FLAG_RXNE;
    ChassisTest_Poll();
    assert(serial.ISR == 0U);
    expect_drive(0, 0, 0, 0);
    send("\r");

    send("p 99\r");
    send("m +1 +1 +3 +4\r");
    send("f\r");
    expect_drive(0, 0, 0, 0);
    send("junk junk junk junk junk 4+\r");
    expect_drive(0, 0, 0, 0);

    tick = UINT32_MAX - 99U;
    send("4+\r");
    expect_drive(0, 0, 0, 4800);
    send("2+");
    tick += 500U;
    ChassisTest_Poll();
    send("\r");
    expect_drive(0, 0, 0, 0);

    puts("Chassis test: startup, commands, mapping, PWM limit, encoders, timeout and UART fault passed");
    return 0;
}
