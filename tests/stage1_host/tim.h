#ifndef STAGE1_HOST_TIM_H
#define STAGE1_HOST_TIM_H

#include <stdint.h>

typedef enum { HAL_OK, HAL_ERROR } HAL_StatusTypeDef;
typedef struct { uint32_t PSC, EGR; } TIM_TypeDef;
typedef struct { TIM_TypeDef *Instance; } TIM_HandleTypeDef;

extern TIM_HandleTypeDef htim4, htim5, htim12, htim15;

#define TIM_EGR_UG 1U
#define __HAL_TIM_SET_PRESCALER(timer, value) ((timer)->Instance->PSC = (value))

uint32_t HAL_GetTick(void);
void HAL_Delay(uint32_t ms);

#endif
