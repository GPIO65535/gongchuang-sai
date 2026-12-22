#ifndef STAGE1_MOTION_H
#define STAGE1_MOTION_H

#include "Stage1Nav.h"

typedef struct
{
    float left;
    float right;
    bool brake;
    bool saturated;
} Stage1Motion_Command_t;

typedef struct
{
    float yaw_integral;
    float lateral_proxy;
    uint32_t launch_ms;
} Stage1Motion_Straight_t;

typedef enum
{
    STAGE1_TURN_INACTIVE = 0,
    STAGE1_TURN_PRE_BRAKE,
    STAGE1_TURN_DRIVE,
    STAGE1_TURN_PULSE,
    STAGE1_TURN_BRAKE,
    STAGE1_TURN_SETTLE
} Stage1Motion_TurnPhase_t;

typedef struct
{
    Stage1Motion_TurnPhase_t phase;
    uint32_t phase_ms;
    uint32_t start_ms;
    uint32_t progress_ms;
    uint32_t pulse_count;
    float direction;
    float goal;
    float previous_yaw;
    float progress;
    float high_water;
} Stage1Motion_Turn_t;

float Stage1Motion_WrapYaw(float degrees);
void Stage1Motion_StartStraight(Stage1Motion_Straight_t *straight, uint32_t now_ms);
Stage1Motion_Command_t Stage1Motion_Straight(Stage1Motion_Straight_t *straight,
    const Stage1_Config_t *cfg, float pwm, float error, float yaw_rate,
    float dt_s, uint32_t now_ms);
Stage1Motion_Command_t Stage1Motion_DriveSigned(Stage1Motion_Straight_t *straight,
    const Stage1_Config_t *cfg, float pwm, float error, float yaw_rate,
    float dt_s, uint32_t now_ms);
void Stage1Motion_StartTurn(Stage1Motion_Turn_t *turn, float target, float yaw, uint32_t now_ms);
void Stage1Motion_StartTurnTo(Stage1Motion_Turn_t *turn, float target_yaw, float current_yaw, uint32_t now_ms);
Stage1_Fault_t Stage1Motion_Turn(Stage1Motion_Turn_t *turn, const Stage1_Config_t *cfg,
    float yaw, float yaw_rate, uint32_t now_ms, Stage1Motion_Command_t *command, bool *done);

#endif
