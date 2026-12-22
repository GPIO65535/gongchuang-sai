#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define MOTOR_POWER_ON_TEST 1
#define MOTOR_TEST_ENCODERS 1
#define CHASSIS_TEST_MODE 1
#define HAL_OK 0
#define TIM_CHANNEL_ALL 0x3cU
typedef struct { uint32_t CR1, SMCR, CCMR1, CCER, PSC, ARR; } TIM_TypeDef;
static TIM_TypeDef tim1 = {1, 3, 0x101, 0x11, 0, 65535};
static struct { uint16_t counter; TIM_TypeDef *Instance; } htim1 = {0, &tim1};
static unsigned huart1, drive_calls;
static float drive;
static bool encoder_started;
static uint32_t tick;
static char output[256];
#define __HAL_TIM_SET_COUNTER(h,v) ((h)->counter=(v))
static void Error_Handler(void) { assert(!"HAL failure"); }
static int HAL_TIM_Encoder_Start(void *timer, uint32_t channels)
{
    assert(timer==&htim1 && channels==TIM_CHANNEL_ALL);
    encoder_started = true;
    return HAL_OK;
}
static void Motor_Start(void) { drive=0; }
static void Motor3_Control(float pwm) { drive=pwm; ++drive_calls; }
static void HAL_Delay(uint32_t ms)
{
    tick += ms;
}
static void MX_USART1_UART_Init(void) { assert(drive==0.0f && tick>=4000U); }
static uint16_t MOTOR3_GerEncoderCounter(void) { return htim1.counter; }
static int HAL_UART_Transmit(unsigned *uart, const uint8_t *data, uint16_t size, uint32_t timeout)
{
    assert(uart==&huart1 && drive==0.0f && timeout>0);
    assert(strlen(output)+size<sizeof output);
    strncat(output,(const char *)data,size); return HAL_OK;
}
int main(void)
{
#include "startup.inc"

    assert(encoder_started && drive == 0.0f && drive_calls == 1U);
    assert(htim1.counter == 0U);
    assert(strstr(output, "[GC-M3-ENC-IDLE] M3 PWM=0") != NULL);
    assert(strstr(output, "TIM1 CR1=0001 SMCR=0003 CCMR1=0101 CCER=0011 PSC=0 ARR=65535") != NULL);

    const uint16_t samples[] = { 0U, 65530U, 65520U, 65530U, 4U, 4U };
    const char *const expected[] = {
        "M3 encoder=0 delta=0",
        "M3 encoder=65530 delta=-6",
        "M3 encoder=65520 delta=-10",
        "M3 encoder=65530 delta=10",
        "M3 encoder=4 delta=10",
        "M3 encoder=4 delta=0"
    };
    for (unsigned int i = 0; i < sizeof samples / sizeof samples[0]; ++i)
    {
        htim1.counter = samples[i];
        output[0] = '\0';
#include "poll.inc"
        assert(strstr(output, expected[i]) != NULL);
    }

    assert(drive == 0.0f && drive_calls == 1U);
    puts("M3 idle host: zero drive, TIM1 state and signed count across both wraps passed");
    return EXIT_SUCCESS;
}
