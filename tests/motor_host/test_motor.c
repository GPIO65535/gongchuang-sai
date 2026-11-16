#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "Motor.h"

TIM_HandleTypeDef htim1, htim4, htim5, htim12, htim15;
static GPIO_PinState direction[5];
static unsigned errors, checks, failures, pwmn_calls;
static TIM_HandleTypeDef *const pwm[4] = { &htim5, &htim4, &htim15, &htim12 };
static const uint32_t channel[4] = { TIM_CHANNEL_3, TIM_CHANNEL_3, TIM_CHANNEL_1, TIM_CHANNEL_1 };
static void (*const control[4])(float) = { Motor1_Control, Motor2_Control, Motor3_Control, Motor4_Control };
static void check(int ok, const char *name, unsigned motor)
{
    ++checks;
    if (!ok) { ++failures; printf("FAIL M%u %s\n", motor, name); }
}
void Error_Handler(void) { ++errors; }
HAL_StatusTypeDef HAL_TIM_PWM_Start(TIM_HandleTypeDef *h, uint32_t c)
{ h->started |= 1U << c; return HAL_OK; }
HAL_StatusTypeDef HAL_TIMEx_PWMN_Start(TIM_HandleTypeDef *h, uint32_t c)
{ ++pwmn_calls; h->started |= 1U << c; return HAL_OK; }
void HAL_GPIO_WritePin(int port, uint32_t pin, GPIO_PinState state)
{
    static const uint32_t expected[5] = { 0U, 3U, 15U, 6U, 15U };
    if (port < 1 || port > 4 || pin != expected[port]) { ++errors; return; }
    direction[port] = state;
}
int main(void)
{
    const float inputs[] = { 0, 1, 12000, 24000, 30000, -1, -12000, -24000, -30000, 0.5f, -0.5f, NAN, INFINITY, -INFINITY };
    unsigned m, i;
    htim1.arr = 65535U;
    for (m = 0; m < 4; ++m) {
        pwm[m]->arr = 23999U;
        pwm[m]->ccr[channel[m]] = 777U;
        direction[m+1] = GPIO_PIN_SET;
    }
    Motor_Start();
    for (m = 0; m < 4; ++m) {
        check(pwm[m]->ccr[channel[m]] == 0U && direction[m+1] == GPIO_PIN_RESET, "startup must coast", m+1);
        check(pwm[m]->started == (1U << channel[m]), "correct PWM channel", m+1);
    }
    check(pwmn_calls == 0U && htim1.started == 0U, "encoder TIM1 must not start as PWM", 2);
    for (m = 0; m < 4; ++m) for (i = 0; i < sizeof inputs / sizeof inputs[0]; ++i) {
        float speed = inputs[i];
        uint32_t ticks, expected;
        GPIO_PinState dir;
        uint32_t before[4];
        unsigned n;
        for (n = 0; n < 4; ++n) before[n] = pwm[n]->ccr[channel[n]];
        if (isnan(speed)) speed = 0;
        if (speed > 24000) speed = 24000;
        if (speed < -24000) speed = -24000;
        ticks = (uint32_t)fabsf(speed);
        dir = (ticks && speed < 0) ? GPIO_PIN_SET : GPIO_PIN_RESET;
        expected = (dir == GPIO_PIN_SET) ? 24000U - ticks : ticks;
        control[m](inputs[i]);
        check(pwm[m]->ccr[channel[m]] == expected && direction[m+1] == dir, "DRV8870 duty/direction", m+1);
        for (n = 0; n < 4; ++n) if (n != m)
            check(pwm[n]->ccr[channel[n]] == before[n], "other motor unchanged", m+1);
    }
    check(errors == 0, "HAL initialization", 0);
    printf("Motor host checks: %u, failures: %u\n", checks, failures);
    return failures ? EXIT_FAILURE : EXIT_SUCCESS;
}
