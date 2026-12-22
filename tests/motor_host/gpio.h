#ifndef HOST_GPIO_H
#define HOST_GPIO_H

#include <stdint.h>

typedef enum { GPIO_PIN_RESET = 0, GPIO_PIN_SET = 1 } GPIO_PinState;

typedef struct
{
    unsigned motor;
    GPIO_PinState output;
    unsigned multiplexed;
} GPIO_TypeDef;

typedef struct
{
    uint32_t Pin;
    uint32_t Mode;
    uint32_t Pull;
    uint32_t Speed;
    uint32_t Alternate;
} GPIO_InitTypeDef;

extern GPIO_TypeDef motor_ports[4];

#define MOTOR1_DIR_GPIO_Port (&motor_ports[0])
#define MOTOR2_DIR_GPIO_Port (&motor_ports[1])
#define MOTOR3_DIR_GPIO_Port (&motor_ports[2])
#define MOTOR4_DIR_GPIO_Port (&motor_ports[3])
#define MOTOR1_DIR_Pin (1U << 3)
#define MOTOR2_DIR_Pin (1U << 15)
#define MOTOR3_DIR_Pin (1U << 6)
#define MOTOR4_DIR_Pin (1U << 15)
#define GPIO_MODE_AF_PP 2U
#define GPIO_NOPULL 0U
#define GPIO_SPEED_FREQ_MEDIUM 1U
#define GPIO_AF2_TIM4 2U
#define GPIO_AF2_TIM5 2U
#define GPIO_AF4_TIM15 4U
#define GPIO_AF2_TIM12 2U

void HAL_GPIO_WritePin(GPIO_TypeDef *, uint16_t, GPIO_PinState);
void HAL_GPIO_Init(GPIO_TypeDef *, GPIO_InitTypeDef *);

#endif
