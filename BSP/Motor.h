#ifndef __MOTOR_H
#define __MOTOR_H

#include"tim.h"
#include"gpio.h"

void Motor_Start(void);
void Motor1_Control(float speed);
void Motor2_Control(float speed);
void Motor3_Control(float speed);
void Motor4_Control(float speed);

#endif
