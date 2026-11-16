#ifndef HOST_TIM_H
#define HOST_TIM_H
#include <stdint.h>
typedef enum { HAL_OK = 0, HAL_ERROR = 1 } HAL_StatusTypeDef;
typedef struct { uint32_t arr; uint32_t ccr[4]; uint32_t started; } TIM_HandleTypeDef;
extern TIM_HandleTypeDef htim1, htim4, htim5, htim12, htim15;
#define TIM_CHANNEL_1 0U
#define TIM_CHANNEL_2 1U
#define TIM_CHANNEL_3 2U
#define __HAL_TIM_GET_AUTORELOAD(h) ((h)->arr)
#define __HAL_TIM_SET_COMPARE(h,c,v) ((h)->ccr[c] = (v))
HAL_StatusTypeDef HAL_TIM_PWM_Start(TIM_HandleTypeDef *, uint32_t);
HAL_StatusTypeDef HAL_TIMEx_PWMN_Start(TIM_HandleTypeDef *, uint32_t);
void Error_Handler(void);
#endif
