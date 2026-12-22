#ifndef HOST_TIM_H
#define HOST_TIM_H

#include <stdint.h>

typedef enum { HAL_OK = 0, HAL_ERROR = 1 } HAL_StatusTypeDef;

typedef struct
{
    uint32_t CR1;
} TIM_TypeDef;

typedef struct
{
    TIM_TypeDef *Instance;
    uint32_t arr;
    uint32_t ccr[4];
    uint32_t started;
    uint32_t configured;
} TIM_HandleTypeDef;

typedef struct
{
    uint32_t OCMode;
    uint32_t OCPolarity;
    uint32_t Pulse;
} TIM_OC_InitTypeDef;

extern TIM_HandleTypeDef htim4, htim5, htim12, htim15;

#define TIM_CHANNEL_1 0U
#define TIM_CHANNEL_2 1U
#define TIM_CHANNEL_3 2U
#define TIM_CHANNEL_4 3U
#define TIM_CR1_UDIS 2U
#define TIM_OCMODE_PWM1 6U
#define TIM_OCPOLARITY_HIGH 0U
#define SET_BIT(reg, bit) ((reg) |= (bit))
#define CLEAR_BIT(reg, bit) ((reg) &= ~(bit))
#define __HAL_TIM_GET_AUTORELOAD(h) ((h)->arr)
#define __HAL_TIM_SET_COMPARE(h, c, v) MockSetCompare((h), (c), (v))

void MockSetCompare(TIM_HandleTypeDef *, uint32_t, uint32_t);
HAL_StatusTypeDef HAL_TIM_PWM_ConfigChannel(TIM_HandleTypeDef *, const TIM_OC_InitTypeDef *, uint32_t);
HAL_StatusTypeDef HAL_TIM_PWM_Start(TIM_HandleTypeDef *, uint32_t);
HAL_StatusTypeDef HAL_TIM_PWM_Stop(TIM_HandleTypeDef *, uint32_t);
void Error_Handler(void);

#endif
