#include "Servo.h"

/* Both timers count in microseconds, with a 20 ms PWM period. */
static uint32_t Servo_AngleToPulse(float angle)
{
    if (!(angle >= 0.0f)) angle = 0.0f;
    if (angle > 180.0f) angle = 180.0f;
    return 500U + (uint32_t)(angle * (2000.0f / 180.0f) + 0.5f);
}

/* Servo 1: U7 signal, PB8 / TIM16_CH1. */
void Servo_Start(void)
{
    if (HAL_TIM_PWM_Start(&htim16, TIM_CHANNEL_1) != HAL_OK)
    {
        Error_Handler();
    }
}

void Servo_Control(float angle)
{
    __HAL_TIM_SET_COMPARE(&htim16, TIM_CHANNEL_1, Servo_AngleToPulse(angle));
}

/* Servo 2: U8 signal, PB9 / TIM17_CH1. */
void Servo2_Start(void)
{
    if (HAL_TIM_PWM_Start(&htim17, TIM_CHANNEL_1) != HAL_OK)
    {
        Error_Handler();
    }
}

void Servo2_Control(float angle)
{
    __HAL_TIM_SET_COMPARE(&htim17, TIM_CHANNEL_1, Servo_AngleToPulse(angle));
}
