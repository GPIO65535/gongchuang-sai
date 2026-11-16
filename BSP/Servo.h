#ifndef __SERVO_H
#define __SERVO_H
#include"tim.h"
/* Servo 1: PB8 / TIM16_CH1, 0..180 deg maps to 500..2500 us. */
void Servo_Control(float angle);
void Servo_Start(void);
/* Servo 2: PB9 / TIM17_CH1, same angle and pulse mapping. */
void Servo2_Control(float angle);
void Servo2_Start(void);
#endif
