#ifndef STAGE1_NAV_H
#define STAGE1_NAV_H

#include <stdbool.h>
#include <stdint.h>

/* M1 right rear, M2 right front, M3 left front, M4 left rear. */
#define STAGE1_SIGN_M1              (1.0f)
#define STAGE1_SIGN_M2              (1.0f)
#define STAGE1_SIGN_M3              (-1.0f)
#define STAGE1_SIGN_M4              (-1.0f)

#define STAGE1_PWM_PSC              4U   /* 240 MHz / 5 / 24000 = 2 kHz */
#define STAGE1_CALIB_WAIT_MS         3000U
#define STAGE1_CALIB_RUN_MS          2000U
#define STAGE1_CALIB_PWM             12000.0f
#define STAGE1_CALIB_M1              STAGE1_SIGN_M1
#define STAGE1_CALIB_M2              STAGE1_SIGN_M2
#define STAGE1_CALIB_M3              STAGE1_SIGN_M3
#define STAGE1_CALIB_M4              STAGE1_SIGN_M4

#define STAGE1_USE_IMU               1U
#define STAGE1_USE_VISION            1U
#define STAGE1_USE_PLOW_SERVO        1U
#define STAGE1_USE_CAM_SERVO         1U
#define STAGE1_USE_DEBUG_UART        1U
#define STAGE1_START_ON_K1           1U
#define STAGE1_IMU_YAW_LEFT_POS      1
#define STAGE1_DEFAULT_ZONE          STAGE1_ZONE_1
#define STAGE1_AUTOSTART_WAIT_MS     3000U
#define STAGE1_PRE_MOVE_DELAY_MS     500U
#define STAGE1_CTRL_PERIOD_MS        20U
#define STAGE1_IMU_STALE_MS          120U
#define STAGE1_TILT_LIMIT_DEG        35.0f

/* Vision guidance on USART1 (center-pile stop/steer in diagonal mode; fallback to timed IMU). */
#define STAGE1_VISION_STALE_MS       200U
#define STAGE1_CTRL_STALE_MS         250U
#define STAGE1_PLOW_INIT_DEG         63U
#define STAGE1_CAM_INIT_DEG          255U /* 255 = keep PWM idle at boot until calibrated/commanded */
#define STAGE1_VISION_MIN_LEG1_MS    200U
#define STAGE1_VISION_MAX_LEG1_MS    1600U
#define STAGE1_VISION_TURN_WIDTH_PX  165U
#define STAGE1_VISION_STOP_YBOT_PX   460U
#define STAGE1_VISION_CONSEC_FRAMES  3U
#define STAGE1_VISION_STEER_GAIN     0.02f
#define STAGE1_VISION_STEER_MAX_DEG  8.0f

/* Route order: 1 = turn +-45 deg in departure zone then drive diagonally to center. */
#define STAGE1_TURN_FIRST            1U

/* PWM and travel times are ground-test starting values for dual-PWM drive. */
#define STAGE1_MAX_PWM               16800.0f
#define STAGE1_LEAVE_START_PWM       13200.0f
#define STAGE1_LEAVE_START_MS        800U
#define STAGE1_CRUISE_PWM            12000.0f
#define STAGE1_RIGHT_FWD_TRIM_PWM    (-1500.0f)
#define STAGE1_EDGE_INWARD_DEG       2.5f
#define STAGE1_LAUNCH_RAMP_MS         160U
#define STAGE1_LEG1_MS               450U
#define STAGE1_ZONE3_LEG1_MS         1000U
#define STAGE1_LEG2_MS               750U
#define STAGE1_ZONE3_LEG2_MS         750U
#define STAGE1_YAW_KP                240.0f
#define STAGE1_YAW_KI                80.0f

#define STAGE1_TURN_PWM              12800.0f
#define STAGE1_TURN_MIN_PWM          9600.0f
#define STAGE1_TURN_TOL_DEG          6.0f
#define STAGE1_TURN_TIMEOUT_MS       5000U
#define STAGE1_ZONE1_TURN_DEG        45.0f
#define STAGE1_ZONE2_TURN_DEG        (-45.0f)
#define STAGE1_ZONE3_TURN_DEG        (-45.0f)
#define STAGE1_ZONE4_TURN_DEG        45.0f

typedef enum
{
    STAGE1_ZONE_1 = 1,
    STAGE1_ZONE_2,
    STAGE1_ZONE_3,
    STAGE1_ZONE_4
} Stage1_Zone_t;

typedef enum
{
    STAGE1_STATE_WAIT_START = 0,
    STAGE1_STATE_PRE_MOVE_WAIT,
    STAGE1_STATE_LEAVE_START,
    STAGE1_STATE_CRUISE_LEG1,
    STAGE1_STATE_TURN_TO_TARGET,
    STAGE1_STATE_CRUISE_LEG2,
    STAGE1_STATE_ARRIVED_STOP,
    STAGE1_STATE_FAULT_STOP,
    STAGE1_STATE_STAGE2_PILOT
} Stage1_State_t;

typedef enum
{
    STAGE1_FAULT_NONE = 0,
    STAGE1_FAULT_MANUAL_STOP,
    STAGE1_FAULT_IMU_STALE,
    STAGE1_FAULT_TILT,
    STAGE1_FAULT_TIMEOUT,
    STAGE1_FAULT_BAD_CONFIG,
    STAGE1_FAULT_TURN_STALL,
    STAGE1_FAULT_TURN_OVERSHOOT,
    STAGE1_FAULT_MOTOR_INIT
} Stage1_Fault_t;

typedef enum
{
    STAGE1_LEG1_TRIG_NONE = 0,
    STAGE1_LEG1_TRIG_TIMED,
    STAGE1_LEG1_TRIG_VISION,
    STAGE1_LEG1_TRIG_MAX_TIMEOUT,
    STAGE1_LEG1_TRIG_VISION_LOST
} Stage1_Leg1Trigger_t;

typedef struct
{
    float sign_m1;
    float sign_m2;
    float sign_m3;
    float sign_m4;
    float max_pwm;
    float leave_start_pwm;
    uint32_t leave_start_ms;
    float cruise_pwm;
    float right_fwd_trim_pwm;
    float edge_inward_deg;
    uint32_t launch_ramp_ms;
    uint32_t leg1_ms;
    uint32_t zone3_leg1_ms;
    uint32_t leg2_ms;
    uint32_t zone3_leg2_ms;
    float turn_pwm;
    float turn_min_pwm;
    float turn_tol_deg;
    uint32_t turn_timeout_ms;
    float zone_turn_deg[4];
    Stage1_Zone_t default_zone;
    float yaw_kp;
    float yaw_ki;
    uint32_t autostart_wait_ms;
    uint32_t pre_move_delay_ms;
    uint32_t imu_stale_ms;
    float tilt_limit_deg;
    uint32_t vision_stale_ms;
    uint32_t ctrl_stale_ms;
    uint32_t vision_min_leg1_ms;
    uint32_t vision_max_leg1_ms;
    uint16_t vision_turn_width_px;
    uint16_t vision_stop_ybot_px;
    uint8_t vision_consec_frames;
    float vision_steer_gain;
    float vision_steer_max_deg;
    bool turn_first;
    bool start_on_k1;
    bool use_imu;
    bool use_vision;
    bool use_debug_uart;
} Stage1_Config_t;

void Stage1_LoadDefaultConfig(Stage1_Config_t *cfg);
void Stage1_StopAllMotors(void);
void Stage1_RunDirCalibrationOnce(void);
void Stage1_Init(const Stage1_Config_t *cfg);
void Stage1_Step(uint32_t now_ms);
Stage1_State_t Stage1_GetState(void);
Stage1_Fault_t Stage1_GetFault(void);
Stage1_Zone_t Stage1_GetZone(void);

#endif
