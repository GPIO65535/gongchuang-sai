#include "ChassisTest.h"

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "Motor.h"
#include "usart.h"

#define WHEEL_COUNT 4U
#define PWM_PERIOD_COUNTS 24000
#define MOTION_MS 500U
#define COMPARISON_DUTY_PERCENT 25
#define COMPARISON_MOTION_MS 2000U
#define TX_TIMEOUT_MS 30U

static TIM_HandleTypeDef *const encoders[WHEEL_COUNT] = {
    &htim2, &htim3, &htim1, &htim8
};
static void (*const motor_control[WHEEL_COUNT])(float) = {
    Motor1_Control, Motor2_Control, Motor3_Control, Motor4_Control
};

/* Signed motor numbers in left-front, left-rear, right-front, right-rear order. */
static int wheel_map[WHEEL_COUNT];
static bool map_valid;
static int duty_percent = 15;
static bool moving;
static uint32_t motion_start;
static uint32_t motion_duration;
static uint16_t start_count[WHEEL_COUNT];
static char line[13];
static unsigned int line_size;
static bool discard_line;

static void Reply(const char *message)
{
    (void)HAL_UART_Transmit(&huart1, (const uint8_t *)message,
                            (uint16_t)strlen(message), TX_TIMEOUT_MS);
}

static void ReadEncoders(uint16_t counts[WHEEL_COUNT])
{
    for (unsigned int i = 0; i < WHEEL_COUNT; ++i)
    {
        counts[i] = (uint16_t)__HAL_TIM_GET_COUNTER(encoders[i]);
    }
}

/* All four counters wrap at 65536. A pulse must move fewer than 32768 counts. */
static int EncoderDelta(uint16_t current, uint16_t previous)
{
    const uint16_t difference = (uint16_t)(current - previous);
    return difference <= INT16_MAX ? (int)difference : (int)difference - 65536;
}

static void PrintEncoders(const char *reason)
{
    uint16_t counts[WHEEL_COUNT];
    char message[112];

    ReadEncoders(counts);
    if (reason != NULL)
    {
        (void)snprintf(message, sizeof message,
                       "%s raw=%u,%u,%u,%u delta=%d,%d,%d,%d\r\n", reason,
                       (unsigned int)counts[0], (unsigned int)counts[1],
                       (unsigned int)counts[2], (unsigned int)counts[3],
                       EncoderDelta(counts[0], start_count[0]),
                       EncoderDelta(counts[1], start_count[1]),
                       EncoderDelta(counts[2], start_count[2]),
                       EncoderDelta(counts[3], start_count[3]));
    }
    else
    {
        (void)snprintf(message, sizeof message, "raw=%u,%u,%u,%u\r\n",
                       (unsigned int)counts[0], (unsigned int)counts[1],
                       (unsigned int)counts[2], (unsigned int)counts[3]);
    }
    Reply(message);
}

typedef struct
{
    unsigned long compare[WHEEL_COUNT];
    unsigned long period[WHEEL_COUNT];
    unsigned int running, enabled, tim15_moe;
} PwmSnapshot;

static void ReadPwm(PwmSnapshot *snapshot)
{
    const TIM_TypeDef *const timers[WHEEL_COUNT] = {
        htim5.Instance, htim4.Instance, htim15.Instance, htim12.Instance
    };

    for (unsigned int i = 0U; i < WHEEL_COUNT; ++i)
    {
        const uint32_t channel_enable = i < 2U ? TIM_CCER_CC3E : TIM_CCER_CC1E;

        snapshot->compare[i] = (unsigned long)(i < 2U ? timers[i]->CCR3 : timers[i]->CCR1);
        snapshot->period[i] = (unsigned long)timers[i]->ARR;
        if ((timers[i]->CR1 & TIM_CR1_CEN) != 0U)
            snapshot->running |= 1U << i;
        if ((timers[i]->CCER & channel_enable) != 0U)
            snapshot->enabled |= 1U << i;
    }
    snapshot->tim15_moe = (timers[2]->BDTR & TIM_BDTR_MOE) != 0U;
}

static void PrintPwm(const PwmSnapshot *snapshot)
{
    char message[128];

    (void)snprintf(message, sizeof message,
                   "PWM CCR=%lu,%lu,%lu,%lu ARR=%lu,%lu,%lu,%lu CEN=%X CCEN=%X TIM15_MOE=%u\r\n",
                   snapshot->compare[0], snapshot->compare[1], snapshot->compare[2], snapshot->compare[3],
                   snapshot->period[0], snapshot->period[1], snapshot->period[2], snapshot->period[3],
                   snapshot->running, snapshot->enabled, snapshot->tim15_moe);
    Reply(message);
}

static void Stop(const char *reason)
{
    const bool report_pwm = motion_duration == COMPARISON_MOTION_MS;
    PwmSnapshot snapshot = { 0 };

    if (report_pwm)
    {
        ReadPwm(&snapshot);
    }
    for (unsigned int i = 0; i < WHEEL_COUNT; ++i)
    {
        motor_control[i](0.0f);
    }
    moving = false;
    PrintEncoders(reason);
    if (report_pwm)
    {
        PrintPwm(&snapshot);
    }
}

static void Move(const int directions[WHEEL_COUNT], int percent, uint32_t duration)
{
    const int pwm = percent * PWM_PERIOD_COUNTS / 100;
    ReadEncoders(start_count);
    motion_start = HAL_GetTick();
    motion_duration = duration;
    for (unsigned int i = 0; i < WHEEL_COUNT; ++i)
    {
        motor_control[i]((float)(pwm * directions[i]));
    }
    moving = true;
}

static bool SetWheelMap(void)
{
    unsigned int seen = 0U;

    if (line_size != sizeof line)
    {
        return false;
    }
    for (unsigned int i = 0; i < WHEEL_COUNT; ++i)
    {
        const unsigned int offset = 1U + 3U * i;
        const char sign = line[offset + 1U];
        const int motor = line[offset + 2U] - '0';

        if (line[offset] != ' ' || (sign != '+' && sign != '-') ||
            motor < 1 || motor > (int)WHEEL_COUNT)
        {
            return false;
        }

        const unsigned int bit = 1U << (motor - 1);
        if ((seen & bit) != 0U)
        {
            return false;
        }
        seen |= bit;
        wheel_map[i] = sign == '+' ? motor : -motor;
    }
    return true;
}

static void MoveChassis(char command)
{
    int directions[WHEEL_COUNT] = { 0 };
    const int side_direction[2] = { command == 'l' ? -1 : 1,
                                    command == 'r' ? -1 : 1 };

    if (!map_valid)
    {
        Reply("ERR set wheel map first\r\n");
        return;
    }
    for (unsigned int i = 0; i < WHEEL_COUNT; ++i)
    {
        const int motor = wheel_map[i];
        const unsigned int index = (unsigned int)((motor > 0 ? motor : -motor) - 1);
        directions[index] = (motor > 0 ? 1 : -1) * side_direction[i / 2U];
    }
    Move(directions, duty_percent, MOTION_MS);
}

static void RunCommand(void)
{
    const char command = line[0];

    if (line_size == 2U && command >= '1' && command <= '4' &&
        (line[1] == '+' || line[1] == '-'))
    {
        int directions[WHEEL_COUNT] = { 0 };
        directions[command - '1'] = line[1] == '+' ? 1 : -1;
        Move(directions, duty_percent, MOTION_MS);
    }
    else if (line_size == 1U && (command == 'a' || command == 'b'))
    {
        const int directions[WHEEL_COUNT] = { 1, 1, 1, 1 };
        if (command == 'b')
        {
            Move(directions, COMPARISON_DUTY_PERCENT, COMPARISON_MOTION_MS);
        }
        else
        {
            Move(directions, duty_percent, MOTION_MS);
        }
    }
    else if (command == 'm')
    {
        map_valid = SetWheelMap();
        Reply(map_valid ? "OK wheel map\r\n" : "ERR use m +1 -2 +3 -4 (example)\r\n");
    }
    else if (command == 'p' && line_size == 4U && line[1] == ' ' &&
             line[2] >= '1' && line[2] <= '2' && line[3] >= '0' && line[3] <= '9')
    {
        const int new_duty = 10 * (line[2] - '0') + (line[3] - '0');
        if (new_duty <= 25)
        {
            duty_percent = new_duty;
            Reply("OK PWM duty\r\n");
        }
        else
        {
            Reply("ERR PWM duty 10..25\r\n");
        }
    }
    else if (line_size == 1U && (command == 'f' || command == 'l' || command == 'r'))
    {
        MoveChassis(command);
    }
    else if (line_size == 1U && command == 'e')
    {
        PrintEncoders(NULL);
    }
    else if (line_size == 1U && command == 'x')
    {
        Reply("STOP idle\r\n");
    }
    else
    {
        Reply("ERR command: 1+..4-, a/b, e, m, p 10..25, f/l/r, x\r\n");
    }
}

void ChassisTest_Init(void)
{
    for (unsigned int i = 0; i < WHEEL_COUNT; ++i)
    {
        if (HAL_TIM_Encoder_Start(encoders[i], TIM_CHANNEL_ALL) != HAL_OK)
        {
            Error_Handler();
            return;
        }
    }
    Motor_Start();
    Reply("Chassis ready (PWM diag). Commands: 1+..4-, a/b, e, m, p 10..25, f/l/r, x\r\n");
}

void ChassisTest_Poll(void)
{
    if (moving && (uint32_t)(HAL_GetTick() - motion_start) >= motion_duration)
    {
        Stop("timeout");
    }

    /* A framing or overrun error may have removed part of a command. */
    const uint32_t uart_status = huart1.Instance->ISR;
    if ((uart_status & (UART_FLAG_PE | UART_FLAG_FE | UART_FLAG_NE | UART_FLAG_ORE)) != 0U)
    {
        __HAL_UART_CLEAR_FLAG(&huart1, UART_CLEAR_PEF | UART_CLEAR_FEF |
                                      UART_CLEAR_NEF | UART_CLEAR_OREF);
        __HAL_UART_SEND_REQ(&huart1, UART_RXDATA_FLUSH_REQUEST);
        discard_line = true;
        if (moving)
        {
            Stop("UART error");
        }
        return;
    }
    if ((uart_status & UART_FLAG_RXNE) == 0U)
    {
        return;
    }

    const char byte = (char)(uint8_t)huart1.Instance->RDR;
    if (byte == '\r' || byte == '\n')
    {
        if (!discard_line && !moving && line_size > 0U)
        {
            RunCommand();
        }
        line_size = 0U;
        discard_line = false;
    }
    else if (moving && byte == 'x')
    {
        discard_line = true;
        Stop("manual stop");
    }
    else if (moving || line_size == sizeof line || byte < ' ' || byte > '~')
    {
        discard_line = true;
    }
    else if (!discard_line)
    {
        line[line_size++] = byte;
    }
}
