#ifndef TEST_IMU_MAIN_H
#define TEST_IMU_MAIN_H

#include "usart.h"
typedef struct { unsigned unused; } TIM_HandleTypeDef;
void HAL_TIM_IRQHandler(TIM_HandleTypeDef *timer);

#endif
