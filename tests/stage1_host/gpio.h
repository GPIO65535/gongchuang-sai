#ifndef STAGE1_HOST_GPIO_H
#define STAGE1_HOST_GPIO_H

#include <stdint.h>

typedef enum { GPIO_PIN_RESET, GPIO_PIN_SET } GPIO_PinState;
typedef struct { unsigned id; } GPIO_TypeDef;

extern GPIO_TypeDef gpio_c, gpio_e;

#define GPIOC (&gpio_c)
#define GPIOE (&gpio_e)
#define GPIO_PIN_3 (1U << 3)
#define GPIO_PIN_5 (1U << 5)

GPIO_PinState HAL_GPIO_ReadPin(GPIO_TypeDef *port, uint16_t pin);

#endif
