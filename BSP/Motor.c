#include "Motor.h"

void Motor_Start(void)
{
    __HAL_TIM_SET_COMPARE(&htim4, TIM_CHANNEL_3, 0U);
    __HAL_TIM_SET_COMPARE(&htim5, TIM_CHANNEL_3, 0U);
    __HAL_TIM_SET_COMPARE(&htim15, TIM_CHANNEL_1, 0U);
    __HAL_TIM_SET_COMPARE(&htim12, TIM_CHANNEL_1, 0U);

    HAL_GPIO_WritePin(MOTOR1_DIR_GPIO_Port, MOTOR1_DIR_Pin, GPIO_PIN_RESET);
    HAL_GPIO_WritePin(MOTOR2_DIR_GPIO_Port, MOTOR2_DIR_Pin, GPIO_PIN_RESET);
    HAL_GPIO_WritePin(MOTOR3_DIR_GPIO_Port, MOTOR3_DIR_Pin, GPIO_PIN_RESET);
    HAL_GPIO_WritePin(MOTOR4_DIR_GPIO_Port, MOTOR4_DIR_Pin, GPIO_PIN_RESET);

    if (HAL_TIM_PWM_Start(&htim5, TIM_CHANNEL_3) != HAL_OK ||
        HAL_TIM_PWM_Start(&htim4, TIM_CHANNEL_3) != HAL_OK ||
        HAL_TIM_PWM_Start(&htim15, TIM_CHANNEL_1) != HAL_OK ||
        HAL_TIM_PWM_Start(&htim12, TIM_CHANNEL_1) != HAL_OK)
    {
        Error_Handler();
    }
}

void Motor1_Control(float speed)
{
    const uint32_t period = __HAL_TIM_GET_AUTORELOAD(&htim5) + 1U;
    uint32_t drive_ticks;
    if (!(speed >= 0.0f || speed < 0.0f))
    {
        speed = 0.0f;
    }
    if (speed > (float)period)
    {
        speed = (float)period;
    }
    else if (speed < -(float)period)
    {
        speed = -(float)period;
    }

    drive_ticks = (uint32_t)((speed >= 0.0f) ? speed : -speed);
    if (drive_ticks == 0U)
    {
        HAL_GPIO_WritePin(MOTOR1_DIR_GPIO_Port, MOTOR1_DIR_Pin, GPIO_PIN_RESET);
        __HAL_TIM_SET_COMPARE(&htim5, TIM_CHANNEL_3, 0U);
    }
    else if (speed > 0.0f)
    {
        
        HAL_GPIO_WritePin(MOTOR1_DIR_GPIO_Port, MOTOR1_DIR_Pin, GPIO_PIN_RESET);
        __HAL_TIM_SET_COMPARE(&htim5, TIM_CHANNEL_3, drive_ticks);
    }
    else
    {
       
        HAL_GPIO_WritePin(MOTOR1_DIR_GPIO_Port, MOTOR1_DIR_Pin, GPIO_PIN_SET);
        __HAL_TIM_SET_COMPARE(&htim5, TIM_CHANNEL_3, period - drive_ticks);
    }
}

void Motor2_Control(float speed)
{
    const uint32_t period = __HAL_TIM_GET_AUTORELOAD(&htim4) + 1U;
    uint32_t drive_ticks;
    if (!(speed >= 0.0f || speed < 0.0f))
    {
        speed = 0.0f;
    }
    if (speed > (float)period)
    {
        speed = (float)period;
    }
    else if (speed < -(float)period)
    {
        speed = -(float)period;
    }

    drive_ticks = (uint32_t)((speed >= 0.0f) ? speed : -speed);
    if (drive_ticks == 0U)
    {
        HAL_GPIO_WritePin(MOTOR2_DIR_GPIO_Port, MOTOR2_DIR_Pin, GPIO_PIN_RESET);
        __HAL_TIM_SET_COMPARE(&htim4, TIM_CHANNEL_3, 0U);
    }
    else if (speed > 0.0f)
    {
        
        HAL_GPIO_WritePin(MOTOR2_DIR_GPIO_Port, MOTOR2_DIR_Pin, GPIO_PIN_RESET);
        __HAL_TIM_SET_COMPARE(&htim4, TIM_CHANNEL_3, drive_ticks);
    }
    else
    {
       
        HAL_GPIO_WritePin(MOTOR2_DIR_GPIO_Port, MOTOR2_DIR_Pin, GPIO_PIN_SET);
        __HAL_TIM_SET_COMPARE(&htim4, TIM_CHANNEL_3, period - drive_ticks);
    }
}

void Motor3_Control(float speed)
{
    const uint32_t period = __HAL_TIM_GET_AUTORELOAD(&htim15) + 1U;
    uint32_t drive_ticks;

    if (!(speed >= 0.0f || speed < 0.0f))
    {
        speed = 0.0f;
    }
    if (speed > (float)period)
    {
        speed = (float)period;
    }
    else if (speed < -(float)period)
    {
        speed = -(float)period;
    }

    drive_ticks = (uint32_t)((speed >= 0.0f) ? speed : -speed);
    if (drive_ticks == 0U)
    {
        HAL_GPIO_WritePin(MOTOR3_DIR_GPIO_Port, MOTOR3_DIR_Pin, GPIO_PIN_RESET);
        __HAL_TIM_SET_COMPARE(&htim15, TIM_CHANNEL_1, 0U);
    }
    else if (speed > 0.0f)
    {
        HAL_GPIO_WritePin(MOTOR3_DIR_GPIO_Port, MOTOR3_DIR_Pin, GPIO_PIN_RESET);
        __HAL_TIM_SET_COMPARE(&htim15, TIM_CHANNEL_1, drive_ticks);
    }
    else
    {
        HAL_GPIO_WritePin(MOTOR3_DIR_GPIO_Port, MOTOR3_DIR_Pin, GPIO_PIN_SET);
        __HAL_TIM_SET_COMPARE(&htim15, TIM_CHANNEL_1, period - drive_ticks);
    }
}

void Motor4_Control(float speed)
{
    const uint32_t period = __HAL_TIM_GET_AUTORELOAD(&htim12) + 1U;
    uint32_t drive_ticks;

    if (!(speed >= 0.0f || speed < 0.0f))
    {
        speed = 0.0f;
    }
    if (speed > (float)period)
    {
        speed = (float)period;
    }
    else if (speed < -(float)period)
    {
        speed = -(float)period;
    }

    drive_ticks = (uint32_t)((speed >= 0.0f) ? speed : -speed);
    if (drive_ticks == 0U)
    {
        HAL_GPIO_WritePin(MOTOR4_DIR_GPIO_Port, MOTOR4_DIR_Pin, GPIO_PIN_RESET);
        __HAL_TIM_SET_COMPARE(&htim12, TIM_CHANNEL_1, 0U);
    }
    else if (speed > 0.0f)
    {
        HAL_GPIO_WritePin(MOTOR4_DIR_GPIO_Port, MOTOR4_DIR_Pin, GPIO_PIN_RESET);
        __HAL_TIM_SET_COMPARE(&htim12, TIM_CHANNEL_1, drive_ticks);
    }
    else
    {
        HAL_GPIO_WritePin(MOTOR4_DIR_GPIO_Port, MOTOR4_DIR_Pin, GPIO_PIN_SET);
        __HAL_TIM_SET_COMPARE(&htim12, TIM_CHANNEL_1, period - drive_ticks);
    }
}
