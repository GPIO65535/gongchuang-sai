#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "Motor.h"

TIM_HandleTypeDef htim4, htim5, htim12, htim15;
GPIO_TypeDef motor_ports[4];
static TIM_TypeDef timer_regs[4];

static TIM_HandleTypeDef *const pwm[4] = { &htim5, &htim4, &htim15, &htim12 };
static const uint32_t input1[4] = { TIM_CHANNEL_3, TIM_CHANNEL_3, TIM_CHANNEL_1, TIM_CHANNEL_1 };
static const uint32_t input2[4] = { TIM_CHANNEL_4, TIM_CHANNEL_4, TIM_CHANNEL_2, TIM_CHANNEL_2 };
static const uint16_t pins[4] = { MOTOR1_DIR_Pin, MOTOR2_DIR_Pin, MOTOR3_DIR_Pin, MOTOR4_DIR_Pin };
static const uint32_t alternate[4] = { GPIO_AF2_TIM5, GPIO_AF2_TIM4, GPIO_AF4_TIM15, GPIO_AF2_TIM12 };
static void (*const control[4])(float) = { Motor1_Control, Motor2_Control, Motor3_Control, Motor4_Control };
static const float inputs[] = { 0, 1, 12000, 24000, 30000, -1, -12000, -24000, -30000,
                                0.5f, -0.5f, NAN, INFINITY, -INFINITY };

static TIM_HandleTypeDef *fail_config;
static TIM_HandleTypeDef *fail_start;
static unsigned errors;
static unsigned checks;
static unsigned failures;
static unsigned masked_writes;

static void check(int ok, const char *name, unsigned motor)
{
    ++checks;
    if (!ok)
    {
        ++failures;
        printf("FAIL M%u %s\n", motor, name);
    }
}

static unsigned motor_index(const TIM_HandleTypeDef *h)
{
    for (unsigned m = 0; m < 4; ++m)
    {
        if (h == pwm[m])
        {
            return m;
        }
    }
    ++errors;
    return 0;
}

void Error_Handler(void)
{
    ++errors;
}

void MockSetCompare(TIM_HandleTypeDef *h, uint32_t channel, uint32_t value)
{
    const unsigned m = motor_index(h);
    if (motor_ports[m].multiplexed)
    {
        check((h->Instance->CR1 & TIM_CR1_UDIS) != 0U, "paired compare write masks timer update", m + 1);
        ++masked_writes;
    }
    h->ccr[channel] = value;
}

HAL_StatusTypeDef HAL_TIM_PWM_ConfigChannel(TIM_HandleTypeDef *h, const TIM_OC_InitTypeDef *config,
                                            uint32_t channel)
{
    const unsigned m = motor_index(h);
    check(channel == input2[m], "configure correct second channel", m + 1);
    check(config->OCMode == TIM_OCMODE_PWM1 && config->OCPolarity == TIM_OCPOLARITY_HIGH &&
          config->Pulse == 0U, "secondary PWM starts at zero, PWM1 active high", m + 1);
    check(!motor_ports[m].multiplexed && motor_ports[m].output == GPIO_PIN_RESET,
          "configure while second input remains GPIO low", m + 1);
    if (h == fail_config)
    {
        return HAL_ERROR;
    }
    h->ccr[channel] = config->Pulse;
    h->configured |= 1U << channel;
    return HAL_OK;
}

HAL_StatusTypeDef HAL_TIM_PWM_Start(TIM_HandleTypeDef *h, uint32_t channel)
{
    const unsigned m = motor_index(h);
    check(channel == input1[m] || channel == input2[m], "start correct timer channel", m + 1);
    check(h->ccr[channel] == 0U && (h->started & (1U << channel)) == 0U,
          "start a previously idle channel at zero", m + 1);
    if (channel == input2[m])
    {
        check((h->configured & (1U << channel)) != 0U, "configure before second-channel start", m + 1);
        if (h == fail_start)
        {
            return HAL_ERROR;
        }
    }
    h->started |= 1U << channel;
    return HAL_OK;
}

HAL_StatusTypeDef HAL_TIM_PWM_Stop(TIM_HandleTypeDef *h, uint32_t channel)
{
    const unsigned m = motor_index(h);
    check(channel == input2[m], "unwind only the secondary timer channel", m + 1);
    h->started &= ~(1U << channel);
    return HAL_OK;
}

void HAL_GPIO_WritePin(GPIO_TypeDef *port, uint16_t pin, GPIO_PinState state)
{
    if (port->motor >= 4 || pin != pins[port->motor] || port->multiplexed)
    {
        ++errors;
        return;
    }
    port->output = state;
}

void HAL_GPIO_Init(GPIO_TypeDef *port, GPIO_InitTypeDef *config)
{
    const unsigned m = port->motor;

    check(config->Pin == pins[m] && config->Alternate == alternate[m] && config->Mode == GPIO_MODE_AF_PP,
          "map second input to the same timer's spare channel", m + 1);
    for (unsigned n = 0; n < 4; ++n)
    {
        check(pwm[n]->started == ((1U << input1[n]) | (1U << input2[n])) &&
              pwm[n]->ccr[input1[n]] == 0U && pwm[n]->ccr[input2[n]] == 0U,
              "all eight channels started in coast before pin mux", n + 1);
    }
    check(!port->multiplexed, "pin mux switched once", m + 1);
    port->multiplexed = 1;
}

static void expect_outputs(unsigned m, uint32_t first, uint32_t second, const char *message)
{
    check(pwm[m]->ccr[input1[m]] == first && pwm[m]->ccr[input2[m]] == second, message, m + 1);
    check((pwm[m]->Instance->CR1 & TIM_CR1_UDIS) == 0U, "timer update unmasked after writes", m + 1);
}

static void check_legacy_coast(const char *message)
{
    for (unsigned m = 0; m < 4; ++m)
    {
        check(pwm[m]->ccr[input1[m]] == 0U && motor_ports[m].output == GPIO_PIN_RESET &&
              !motor_ports[m].multiplexed && pwm[m]->started == (1U << input1[m]), message, m + 1);
    }
}

static void check_drive_commands(unsigned symmetric)
{
    for (unsigned m = 0; m < 4; ++m)
    {
        for (unsigned i = 0; i < sizeof inputs / sizeof inputs[0]; ++i)
        {
            const float speed = inputs[i];
            const float limited = fminf(fabsf(speed), 24000.0f);
            const uint32_t ticks = isnan(speed) ? 0U : (uint32_t)limited;
            const int reverse = speed < 0.0f && ticks != 0U;
            uint32_t prior_in1[4];
            uint32_t prior_in2[4];
            for (unsigned n = 0; n < 4; ++n)
            {
                prior_in1[n] = pwm[n]->ccr[input1[n]];
                prior_in2[n] = pwm[n]->ccr[input2[n]];
            }
            control[m](speed);
            if (symmetric)
            {
                const uint32_t first = ticks == 0U ? 0U : (reverse ? 24000U - ticks : 24000U);
                const uint32_t second = ticks == 0U ? 0U : (reverse ? 24000U : 24000U - ticks);
                expect_outputs(m, first, second, "symmetric DRV8870 drive/brake waveform");
            }
            else
            {
                const uint32_t expected = reverse ? 24000U - ticks : ticks;
                check(pwm[m]->ccr[input1[m]] == expected &&
                      motor_ports[m].output == (reverse ? GPIO_PIN_SET : GPIO_PIN_RESET),
                      "legacy DRV8870 duty and direction", m + 1);
            }
            for (unsigned n = 0; n < 4; ++n)
            {
                if (n != m)
                {
                    check(pwm[n]->ccr[input1[n]] == prior_in1[n] && pwm[n]->ccr[input2[n]] == prior_in2[n],
                          "other motor untouched", n + 1);
                }
            }
        }
    }
}

int main(void)
{
    for (unsigned m = 0; m < 4; ++m)
    {
        pwm[m]->Instance = &timer_regs[m];
        pwm[m]->arr = 23999U;
        pwm[m]->ccr[input1[m]] = 777U;
        motor_ports[m].motor = m;
        motor_ports[m].output = GPIO_PIN_SET;
    }
    Motor_Start();
    check_legacy_coast("legacy startup coasts");
    check_drive_commands(0);
    Motor_BrakeAll();
    check_legacy_coast("legacy braking request falls back to coast");

    fail_config = &htim15;
    check(Motor_EnableSymmetricPwm() == HAL_ERROR, "report secondary channel configuration failure", 0);
    check_legacy_coast("configuration failure leaves all motors coasting with no remux");
    fail_config = NULL;

    fail_start = &htim12;
    check(Motor_EnableSymmetricPwm() == HAL_ERROR, "report secondary PWM start failure", 0);
    check_legacy_coast("start failure leaves all motors coasting with no remux");
    fail_start = NULL;

    check(Motor_EnableSymmetricPwm() == HAL_OK, "enable all paired PWM outputs", 0);
    check(Motor_EnableSymmetricPwm() == HAL_OK, "paired PWM enable is idempotent", 0);
    check_drive_commands(1);
    for (unsigned m = 0; m < 4; ++m)
    {
        control[m](12000.0f);
    }
    Motor_BrakeAll();
    for (unsigned m = 0; m < 4; ++m)
    {
        expect_outputs(m, 24000U, 24000U, "active brake drives both inputs high");
    }
    Motor_CoastAll();
    for (unsigned m = 0; m < 4; ++m)
    {
        expect_outputs(m, 0U, 0U, "coast drives both inputs low");
    }

    check(masked_writes == 2U * (4U * (sizeof inputs / sizeof inputs[0]) + 12U),
          "both compares written for every symmetric drive, brake and coast", 0);
    check(errors == 0, "HAL startup and pin mode calls", 0);
    printf("Motor host checks: %u, failures: %u\n", checks, failures);
    return failures ? EXIT_FAILURE : EXIT_SUCCESS;
}
