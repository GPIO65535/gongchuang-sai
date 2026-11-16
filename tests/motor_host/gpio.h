#ifndef HOST_GPIO_H
#define HOST_GPIO_H
#include <stdint.h>
typedef enum { GPIO_PIN_RESET = 0, GPIO_PIN_SET = 1 } GPIO_PinState;
#define MOTOR1_DIR_GPIO_Port 1
#define MOTOR2_DIR_GPIO_Port 2
#define MOTOR3_DIR_GPIO_Port 3
#define MOTOR4_DIR_GPIO_Port 4
#define MOTOR1_DIR_Pin 3U
#define MOTOR2_DIR_Pin 15U
#define MOTOR3_DIR_Pin 6U
#define MOTOR4_DIR_Pin 15U
void HAL_GPIO_WritePin(int, uint32_t, GPIO_PinState);
#endif
