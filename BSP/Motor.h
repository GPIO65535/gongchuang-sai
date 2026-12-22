#ifndef __MOTOR_H
#define __MOTOR_H

#include"tim.h"
#include"gpio.h"

void Motor_Start(void);
/* Opt in after Motor_Start and before commanding motion. */
HAL_StatusTypeDef Motor_EnableSymmetricPwm(void);
/* Dynamic braking in symmetric PWM mode. Falls back to coasting otherwise. */
void Motor_BrakeAll(void);
void Motor_CoastAll(void);
void Motor1_Control(float speed);
void Motor2_Control(float speed);
void Motor3_Control(float speed);
void Motor4_Control(float speed);
uint16_t MOTOR1_GerEncoderCounter(void);
uint16_t MOTOR2_GerEncoderCounter(void);
uint16_t MOTOR3_GerEncoderCounter(void);
uint16_t MOTOR4_GerEncoderCounter(void);

#endif
