#include "Motor.h"
#include <stdbool.h>

typedef struct
{
    TIM_HandleTypeDef *timer;
    uint32_t in1_channel;
    uint32_t in2_channel;
    GPIO_TypeDef *in2_port;
    uint16_t in2_pin;
    uint32_t in2_af;
} MotorOutput;

static const MotorOutput s_outputs[] = {
    { &htim5, TIM_CHANNEL_3, TIM_CHANNEL_4, MOTOR1_DIR_GPIO_Port, MOTOR1_DIR_Pin, GPIO_AF2_TIM5 },
    { &htim4, TIM_CHANNEL_3, TIM_CHANNEL_4, MOTOR2_DIR_GPIO_Port, MOTOR2_DIR_Pin, GPIO_AF2_TIM4 },
    { &htim15, TIM_CHANNEL_1, TIM_CHANNEL_2, MOTOR3_DIR_GPIO_Port, MOTOR3_DIR_Pin, GPIO_AF4_TIM15 },
    { &htim12, TIM_CHANNEL_1, TIM_CHANNEL_2, MOTOR4_DIR_GPIO_Port, MOTOR4_DIR_Pin, GPIO_AF2_TIM12 }
};

#define MOTOR_COUNT (sizeof(s_outputs) / sizeof(s_outputs[0]))

static bool s_symmetric_pwm;

static void SetInputs(const MotorOutput *output, uint32_t in1, uint32_t in2)
{
    TIM_HandleTypeDef *timer = output->timer;

    /* Both preloaded compares must take effect on the same PWM update. */
    SET_BIT(timer->Instance->CR1, TIM_CR1_UDIS);
    __HAL_TIM_SET_COMPARE(timer, output->in1_channel, in1);
    __HAL_TIM_SET_COMPARE(timer, output->in2_channel, in2);
    CLEAR_BIT(timer->Instance->CR1, TIM_CR1_UDIS);
}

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

HAL_StatusTypeDef Motor_EnableSymmetricPwm(void)
{
    TIM_OC_InitTypeDef pwm = {0};
    GPIO_InitTypeDef gpio = {0};
    HAL_StatusTypeDef status;
    unsigned int i;

    if (s_symmetric_pwm)
    {
        return HAL_OK;
    }

    Motor_CoastAll();
    pwm.OCMode = TIM_OCMODE_PWM1;
    pwm.OCPolarity = TIM_OCPOLARITY_HIGH;

    /* Start all secondary channels at zero before muxing any input to PWM. */
    for (i = 0U; i < MOTOR_COUNT; ++i)
    {
        const MotorOutput *output = &s_outputs[i];
        status = HAL_TIM_PWM_ConfigChannel(output->timer, &pwm, output->in2_channel);
        if (status == HAL_OK)
        {
            status = HAL_TIM_PWM_Start(output->timer, output->in2_channel);
        }
        if (status != HAL_OK)
        {
            while (i > 0U)
            {
                --i;
                (void)HAL_TIM_PWM_Stop(s_outputs[i].timer, s_outputs[i].in2_channel);
            }
            return status;
        }
    }

    gpio.Mode = GPIO_MODE_AF_PP;
    gpio.Pull = GPIO_NOPULL;
    gpio.Speed = GPIO_SPEED_FREQ_MEDIUM;
    for (i = 0U; i < MOTOR_COUNT; ++i)
    {
        gpio.Pin = s_outputs[i].in2_pin;
        gpio.Alternate = s_outputs[i].in2_af;
        HAL_GPIO_Init(s_outputs[i].in2_port, &gpio);
    }

    s_symmetric_pwm = true;
    return HAL_OK;
}

static void ControlMotor(const MotorOutput *output, float speed)
{
    const uint32_t period = __HAL_TIM_GET_AUTORELOAD(output->timer) + 1U;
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
    if (s_symmetric_pwm)
    {
        /* DRV8870: drive with one input high, brake when both are high. */
        if (drive_ticks == 0U)
        {
            SetInputs(output, 0U, 0U);
        }
        else if (speed > 0.0f)
        {
            SetInputs(output, period, period - drive_ticks);
        }
        else
        {
            SetInputs(output, period - drive_ticks, period);
        }
    }
    else
    {
        const bool reverse = (drive_ticks != 0U) && (speed < 0.0f);
        HAL_GPIO_WritePin(output->in2_port, output->in2_pin,
                          reverse ? GPIO_PIN_SET : GPIO_PIN_RESET);
        __HAL_TIM_SET_COMPARE(output->timer, output->in1_channel,
                              reverse ? period - drive_ticks : drive_ticks);
    }
}

void Motor1_Control(float speed)
{
    ControlMotor(&s_outputs[0], speed);
}

void Motor2_Control(float speed)
{
    ControlMotor(&s_outputs[1], speed);
}

void Motor3_Control(float speed)
{
    ControlMotor(&s_outputs[2], speed);
}

void Motor4_Control(float speed)
{
    ControlMotor(&s_outputs[3], speed);
}

void Motor_CoastAll(void)
{
    unsigned int i;

    for (i = 0U; i < MOTOR_COUNT; ++i)
    {
        ControlMotor(&s_outputs[i], 0.0f);
    }
}

void Motor_BrakeAll(void)
{
    unsigned int i;

    if (!s_symmetric_pwm)
    {
        Motor_CoastAll();
        return;
    }

    for (i = 0U; i < MOTOR_COUNT; ++i)
    {
        const uint32_t period = __HAL_TIM_GET_AUTORELOAD(s_outputs[i].timer) + 1U;
        SetInputs(&s_outputs[i], period, period);
    }
}

