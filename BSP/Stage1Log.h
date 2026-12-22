#ifndef STAGE1_LOG_H
#define STAGE1_LOG_H

#include "Stage1Nav.h"
#include "IMU.h"
#include "Stage1Vision.h"

typedef struct
{
    uint32_t now_ms;
    uint32_t frame;
    Stage1_State_t state;
    Stage1_Fault_t fault;
    Stage1_Zone_t zone;
    float yaw;
    float target;
    float yaw_rate;
    float roll;
    float pitch;
    float left;
    float right;
    unsigned phase;
} Stage1Log_Status_t;

typedef struct
{
    Stage1_Zone_t zone;
    float straight_min_yaw;
    float straight_max_yaw;
    float straight_end_yaw;
    float turn_peak_yaw;
    float turn_end_yaw;
    float launch_shift_yaw;
    float max_tilt;
    uint32_t turn_ms;
    uint32_t imu_gap_ms;
    uint32_t frames;
    uint32_t sat_ticks;
    uint32_t turn_pulses;
    uint32_t leg1_ms;
    Stage1_Leg1Trigger_t leg1_trigger;
    uint16_t vis_trigger_width;
} Stage1Log_Summary_t;

/* All calls run in the foreground. Call Service on each main-loop pass. */
void Stage1Log_Init(bool enabled);
void Stage1Log_Service(void);
void Stage1Log_Boot(const Stage1_Config_t *cfg);
void Stage1Log_Status(const Stage1Log_Status_t *status);
void Stage1Log_Summary(const Stage1Log_Summary_t *summary);
void Stage1Log_Imu(uint32_t now_ms, const IMU_Diagnostics_t *diagnostics);
void Stage1Log_Vision(uint32_t now_ms, const Stage1Vision_Obs_t *obs,
                      const Stage1Vision_Ctrl_t *ctrl, uint8_t plow_deg,
                      uint8_t cam_deg, const Stage1Vision_Diagnostics_t *diagnostics);

#endif
