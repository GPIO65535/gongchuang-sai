#ifndef HOST_CHASSIS_TIM_H
#define HOST_CHASSIS_TIM_H

#include <stdint.h>

typedef enum { HAL_OK, HAL_ERROR } HAL_StatusTypeDef;
typedef struct
{
    uint32_t ARR, CCR1, CCR3, CR1, CCER, BDTR;
} TIM_TypeDef;
typedef struct
{
    uint16_t counter;
    TIM_TypeDef *Instance;
} TIM_HandleTypeDef;
#define TIM_CR1_CEN   0x0001U
#define TIM_CCER_CC1E 0x0001U
#define TIM_CCER_CC3E 0x0100U
#define TIM_BDTR_MOE  0x8000U
extern TIM_HandleTypeDef htim4, htim5, htim12, htim15;
extern TIM_HandleTypeDef htim1, htim2, htim3, htim8;

#define TIM_CHANNEL_ALL 0x3cU
#define __HAL_TIM_GET_COUNTER(timer) ((timer)->counter)
HAL_StatusTypeDef HAL_TIM_Encoder_Start(TIM_HandleTypeDef *timer, uint32_t channels);
uint32_t HAL_GetTick(void);
void Error_Handler(void);

#endif
