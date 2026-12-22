#include "Stage1Nav.h"

#include <math.h>
#include <string.h>

#include "IMU.h"
#include "Motor.h"
#include "Servo.h"
#include "Stage1Log.h"
#include "Stage1Motion.h"
#include "Stage1Vision.h"
#include "gpio.h"

#define KEY_DEBOUNCE_MS 30U
#define STOP_BRAKE_MS 180U
#define STATUS_MOTION_MS 120U
#define STATUS_WAIT_MS 1000U
#define IMU_DIAGNOSTIC_MS 1000U
#define VISION_DIAGNOSTIC_MS 1000U
#define IMU_RATE_FILTER_S 0.035f
#define EDGE_TAPER_MS 200U

typedef struct
{
    bool raw_low;
    bool stable_low;
    uint32_t changed_ms;
} Stage1Key_t;

typedef struct
{
    IMU_Angles_t angles;
    bool seen;
    uint32_t frame_ms;
    float yaw;
    float rate;
} Stage1Imu_t;

typedef struct
{
    Stage1Vision_Obs_t obs;
    bool seen;
    uint32_t frame_ms;
    uint8_t turn_hits;
} Stage1VisionState_t;

typedef struct
{
    Stage1Vision_Ctrl_t cmd;
    bool seen;
    uint32_t frame_ms;
    uint8_t active_mode;
    int8_t drive_sign;
    bool turn_done;
    float turn_target;
    uint32_t stop_ms;
    uint8_t plow_deg;
    uint8_t cam_deg;
    bool cam_started;
} Stage1CtrlState_t;

static Stage1_Config_t s_cfg;
static Stage1_State_t s_state;
static Stage1_Fault_t s_fault;
static Stage1_Zone_t s_zone;
static Stage1Key_t s_k1, s_k2;
static Stage1Imu_t s_imu;
static Stage1VisionState_t s_vision;
static Stage1CtrlState_t s_ctrl;
static Stage1Motion_Straight_t s_straight;
static Stage1Motion_Turn_t s_turn;
static Stage1Motion_Command_t s_command;
static Stage1Log_Summary_t s_summary;

static bool s_motor_ready;
static bool s_log_due;
static bool s_vis_log_due;
static bool s_vision_seen_in_run;
static uint32_t s_state_ms;
static uint32_t s_last_ctrl_ms;
static uint32_t s_last_poll_ms;
static uint32_t s_last_log_ms;
static uint32_t s_last_imu_log_ms;
static uint32_t s_last_vis_log_ms;
static uint32_t s_launch_frame;
static float s_yaw_zero;
static float s_target_yaw;

static bool KeyPress(Stage1Key_t *key, bool low, uint32_t now_ms)
{
    if (low != key->raw_low)
    {
        key->raw_low = low;
        key->changed_ms = now_ms;
    }
    if (low != key->stable_low && (now_ms - key->changed_ms) >= KEY_DEBOUNCE_MS)
    {
        key->stable_low = low;
        return low;
    }
    return false;
}

static bool IsTerminal(void)
{
    return s_state == STAGE1_STATE_ARRIVED_STOP || s_state == STAGE1_STATE_FAULT_STOP;
}

static float RelativeYaw(void)
{
    return Stage1Motion_WrapYaw(s_imu.yaw - s_yaw_zero);
}

static float ZoneTurnAngleDeg(void)
{
    return s_cfg.zone_turn_deg[(unsigned)s_zone - 1U];
}

static uint32_t ActiveLeg1Ms(void)
{
    if (s_zone == STAGE1_ZONE_3 && s_cfg.leg1_ms == STAGE1_LEG1_MS && s_cfg.zone3_leg1_ms > 0U)
    {
        return s_cfg.zone3_leg1_ms;
    }
    return s_cfg.leg1_ms;
}

static uint32_t ActiveLeg2Ms(void)
{
    if (s_zone == STAGE1_ZONE_3 && s_cfg.leg2_ms == STAGE1_LEG2_MS && s_cfg.zone3_leg2_ms > 0U)
    {
        return s_cfg.zone3_leg2_ms;
    }
    return s_cfg.leg2_ms;
}

static float Tilt(void)
{
    return fmaxf(fabsf(s_imu.angles.roll), fabsf(s_imu.angles.pitch));
}

static void UpdateImu(uint32_t now_ms)
{
    IMU_Angles_t sample;
    float yaw;
    if (!s_cfg.use_imu || !IMU_GetAngles(&sample) ||
        (s_imu.seen && sample.frame_count == s_imu.angles.frame_count))
    {
        return;
    }

    yaw = STAGE1_IMU_YAW_LEFT_POS ? sample.yaw : -sample.yaw;
    if (s_imu.seen)
    {
        const uint32_t gap_ms = now_ms - s_imu.frame_ms;
        if (s_state >= STAGE1_STATE_LEAVE_START && !IsTerminal() && gap_ms > s_summary.imu_gap_ms)
        {
            s_summary.imu_gap_ms = gap_ms;
        }
        if (gap_ms > 0U && gap_ms < s_cfg.imu_stale_ms)
        {
            const float dt_s = 0.001f * (float)gap_ms;
            const float measured = Stage1Motion_WrapYaw(yaw - s_imu.yaw) / dt_s;
            s_imu.rate += (dt_s / (IMU_RATE_FILTER_S + dt_s)) * (measured - s_imu.rate);
        }
        else
        {
            s_imu.rate = 0.0f;
        }
    }
    s_imu.yaw = yaw;
    s_imu.angles = sample;
    s_imu.frame_ms = now_ms;
    s_imu.seen = true;
}

static bool ImuFresh(uint32_t now_ms)
{
    return !s_cfg.use_imu || (s_imu.seen && (now_ms - s_imu.frame_ms) < s_cfg.imu_stale_ms);
}

static void UpdateVision(uint32_t now_ms)
{
    Stage1Vision_Obs_t sample;
    bool qualify;

    if (!s_cfg.use_vision || !Stage1Vision_GetLatest(&sample) ||
        (s_vision.seen && sample.frame_count == s_vision.obs.frame_count))
    {
        return;
    }

    s_vision.obs = sample;
    s_vision.frame_ms = now_ms;
    s_vision.seen = true;

    qualify = ((sample.flags & STAGE1_VISION_FLAG_VALID) != 0U) &&
              (((sample.flags & STAGE1_VISION_FLAG_TURN_READY) != 0U) ||
               (s_cfg.turn_first ?
                    (s_cfg.vision_stop_ybot_px > 0U && sample.ybot_px >= s_cfg.vision_stop_ybot_px) :
                    (s_cfg.vision_turn_width_px > 0U && sample.width_px >= s_cfg.vision_turn_width_px)));
    if (qualify)
    {
        if (s_vision.turn_hits < 255U)
        {
            ++s_vision.turn_hits;
        }
    }
    else
    {
        s_vision.turn_hits = 0U;
    }
}

static bool VisionFresh(uint32_t now_ms)
{
    return s_cfg.use_vision && s_vision.seen && (now_ms - s_vision.frame_ms) < s_cfg.vision_stale_ms;
}

static void ApplyPlowServo(uint8_t deg)
{
    if (deg <= 180U && deg != s_ctrl.plow_deg)
    {
        s_ctrl.plow_deg = deg;
#if STAGE1_USE_PLOW_SERVO
        Servo2_Control((float)deg);
#endif
    }
}

static void ApplyCamServo(uint8_t deg)
{
    if (deg <= 180U && (!s_ctrl.cam_started || deg != s_ctrl.cam_deg))
    {
        s_ctrl.cam_deg = deg;
#if STAGE1_USE_CAM_SERVO
        if (!s_ctrl.cam_started)
        {
            Servo_Start();
            s_ctrl.cam_started = true;
        }
        Servo_Control((float)deg);
#else
        s_ctrl.cam_started = true;
#endif
    }
}

static void UpdateCtrl(uint32_t now_ms)
{
    Stage1Vision_Ctrl_t sample;

    if (!s_cfg.use_vision || !Stage1Vision_GetLatestCtrl(&sample) ||
        (s_ctrl.seen && sample.frame_count == s_ctrl.cmd.frame_count))
    {
        return;
    }

    s_ctrl.cmd = sample;
    s_ctrl.frame_ms = now_ms;
    s_ctrl.seen = true;
}

static bool CtrlFresh(uint32_t now_ms)
{
    return s_cfg.use_vision && s_ctrl.seen && s_cfg.ctrl_stale_ms > 0U &&
           (now_ms - s_ctrl.frame_ms) < s_cfg.ctrl_stale_ms;
}

static void EmitLogs(uint32_t now_ms)
{
    const bool fault_edge = s_log_due && s_state == STAGE1_STATE_FAULT_STOP;
    const uint32_t period_ms = (s_state >= STAGE1_STATE_LEAVE_START && !IsTerminal()) ?
        STATUS_MOTION_MS : STATUS_WAIT_MS;

    if (s_cfg.use_debug_uart && (s_log_due || (now_ms - s_last_log_ms) >= period_ms))
    {
        const Stage1Log_Status_t status = {
            .now_ms = now_ms,
            .frame = s_imu.angles.frame_count,
            .state = s_state,
            .fault = s_fault,
            .zone = s_zone,
            .yaw = RelativeYaw(),
            .target = (s_state == STAGE1_STATE_TURN_TO_TARGET) ? ZoneTurnAngleDeg() : s_target_yaw,
            .yaw_rate = s_imu.rate,
            .roll = s_imu.angles.roll,
            .pitch = s_imu.angles.pitch,
            .left = s_command.left,
            .right = s_command.right,
            .phase = (s_state == STAGE1_STATE_TURN_TO_TARGET ||
                      (s_state == STAGE1_STATE_STAGE2_PILOT &&
                       s_ctrl.active_mode == STAGE1_CTRL_MODE_TURN_YAW)) ?
                     (unsigned)s_turn.phase : (unsigned)s_ctrl.active_mode
        };
        Stage1Log_Status(&status);
        if (IsTerminal())
        {
            Stage1Log_Summary(&s_summary);
        }
        s_last_log_ms = now_ms;
        s_log_due = false;
    }
    if (s_cfg.use_debug_uart && s_cfg.use_imu &&
        (fault_edge || (now_ms - s_last_imu_log_ms) >= IMU_DIAGNOSTIC_MS))
    {
        IMU_Diagnostics_t diagnostics;
        IMU_GetDiagnostics(&diagnostics);
        /* Snapshot first so an IRQ cannot give an age from the next tick. */
        Stage1Log_Imu(HAL_GetTick(), &diagnostics);
        s_last_imu_log_ms = now_ms;
    }
    if (s_cfg.use_debug_uart && s_cfg.use_vision &&
        (fault_edge || s_vis_log_due || (now_ms - s_last_vis_log_ms) >= VISION_DIAGNOSTIC_MS))
    {
        Stage1Vision_Diagnostics_t vis_diag;
        Stage1Vision_GetDiagnostics(&vis_diag);
        Stage1Log_Vision(HAL_GetTick(), &s_vision.obs, &s_ctrl.cmd, s_ctrl.plow_deg, s_ctrl.cam_deg, &vis_diag);
        s_last_vis_log_ms = now_ms;
        s_vis_log_due = false;
    }
    Stage1Log_Service();
}

static void EnterState(Stage1_State_t state, uint32_t now_ms)
{
    s_state = state;
    s_state_ms = now_ms;
    s_log_due = true;
}

void Stage1_StopAllMotors(void)
{
    Motor_CoastAll();
    s_command = (Stage1Motion_Command_t){0};
}

static void ApplyBrake(void)
{
    if (!s_command.brake)
    {
        Motor_BrakeAll();
        s_command = (Stage1Motion_Command_t){ .brake = true };
    }
}

static void ApplyMotion(Stage1Motion_Command_t command)
{
    if (command.brake)
    {
        ApplyBrake();
        return;
    }
    Motor1_Control(s_cfg.sign_m1 * command.right);
    Motor2_Control(s_cfg.sign_m2 * command.right);
    Motor3_Control(s_cfg.sign_m3 * command.left);
    Motor4_Control(s_cfg.sign_m4 * command.left);
    s_command = command;
}

static void Stop(Stage1_Fault_t fault, uint32_t now_ms)
{
    if (s_state == STAGE1_STATE_TURN_TO_TARGET)
    {
        s_summary.turn_ms = now_ms - s_turn.start_ms;
        s_summary.turn_end_yaw = RelativeYaw();
    }
    s_summary.zone = s_zone;
    if (s_state >= STAGE1_STATE_LEAVE_START)
    {
        s_summary.frames = s_imu.angles.frame_count - s_launch_frame;
        if (s_motor_ready) ApplyBrake();
    }
    else
    {
        Stage1_StopAllMotors();
    }
    s_fault = fault;
    EnterState(fault == STAGE1_FAULT_NONE ? STAGE1_STATE_ARRIVED_STOP : STAGE1_STATE_FAULT_STOP, now_ms);
}

static void StartLeg2(uint32_t now_ms, bool stopped)
{
    s_target_yaw = ZoneTurnAngleDeg();
    if (ActiveLeg2Ms() == 0U)
    {
        Stop(STAGE1_FAULT_NONE, now_ms);
        return;
    }
    if (stopped) Stage1Motion_StartStraight(&s_straight, now_ms);
    EnterState(STAGE1_STATE_CRUISE_LEG2, now_ms);
}

static void FinishLeg1(uint32_t now_ms, float yaw)
{
    const float target = ZoneTurnAngleDeg();
    s_summary.straight_end_yaw = yaw;
    if (fabsf(target) < 1.0f)
    {
        StartLeg2(now_ms, false);
        return;
    }
    ApplyBrake();
    s_summary.turn_peak_yaw = yaw;
    Stage1Motion_StartTurn(&s_turn, target, yaw, now_ms);
    EnterState(STAGE1_STATE_TURN_TO_TARGET, now_ms);
}

static float FirstLegHeading(uint32_t now_ms)
{
    const float turn = ZoneTurnAngleDeg();
    const float elapsed = (float)(now_ms - s_straight.launch_ms);
    const float ramp = s_cfg.launch_ramp_ms == 0U ? 1.0f :
        fminf(elapsed / (float)s_cfg.launch_ramp_ms, 1.0f);
    float scale = ramp;

    if (fabsf(turn) < 1.0f) return 0.0f;
    if (s_state == STAGE1_STATE_CRUISE_LEG1)
    {
        const uint32_t elapsed_leg1 = now_ms - s_state_ms;
        const uint32_t leg1_budget = ActiveLeg1Ms();
        const uint32_t remaining_ms = elapsed_leg1 < leg1_budget ? (leg1_budget - elapsed_leg1) : 0U;
        scale = fminf(scale, (float)remaining_ms / (float)EDGE_TAPER_MS);
    }
    /* The turn direction also points away from the exterior line. */
    return (turn > 0.0f ? 1.0f : -1.0f) * s_cfg.edge_inward_deg * scale;
}

static float DiagonalHeading(uint32_t now_ms)
{
    const float base = ZoneTurnAngleDeg();
    if (s_state == STAGE1_STATE_CRUISE_LEG2 && s_cfg.use_vision && VisionFresh(now_ms) &&
        (s_vision.obs.flags & STAGE1_VISION_FLAG_VALID) != 0U && s_cfg.vision_steer_gain > 0.0f)
    {
        /* Positive cx_err_px means target is to image right -> steer right (negative yaw). */
        float trim = -s_cfg.vision_steer_gain * (float)s_vision.obs.cx_err_px;
        if (trim > s_cfg.vision_steer_max_deg) trim = s_cfg.vision_steer_max_deg;
        if (trim < -s_cfg.vision_steer_max_deg) trim = -s_cfg.vision_steer_max_deg;
        return Stage1Motion_WrapYaw(base + trim);
    }
    return base;
}

static void DriveStraight(float pwm, float yaw, float dt_s, uint32_t now_ms)
{
    if (s_cfg.turn_first)
    {
        s_target_yaw = DiagonalHeading(now_ms);
    }
    else if (s_state != STAGE1_STATE_CRUISE_LEG2)
    {
        s_target_yaw = FirstLegHeading(now_ms);
    }
    ApplyMotion(Stage1Motion_Straight(&s_straight, &s_cfg, pwm,
                Stage1Motion_WrapYaw(s_target_yaw - yaw), s_imu.rate, dt_s, now_ms));
    if (s_command.saturated) ++s_summary.sat_ticks;
    if (s_cfg.turn_first || s_state != STAGE1_STATE_CRUISE_LEG2)
    {
        s_summary.straight_min_yaw = fminf(yaw, s_summary.straight_min_yaw);
        s_summary.straight_max_yaw = fmaxf(yaw, s_summary.straight_max_yaw);
        s_summary.straight_end_yaw = yaw;
    }
}

static void RunTurn(float yaw, uint32_t now_ms)
{
    Stage1Motion_Command_t command;
    bool done;
    const Stage1Motion_TurnPhase_t previous_phase = s_turn.phase;
    const Stage1_Fault_t fault = Stage1Motion_Turn(&s_turn, &s_cfg, yaw, s_imu.rate,
                                                  now_ms, &command, &done);
    if (s_turn.direction * Stage1Motion_WrapYaw(yaw - s_summary.turn_peak_yaw) > 0.0f)
    {
        s_summary.turn_peak_yaw = yaw;
    }
    s_summary.turn_pulses = s_turn.pulse_count;
    if (fault != STAGE1_FAULT_NONE)
    {
        Stop(fault, now_ms);
        return;
    }
    ApplyMotion(command);
    s_log_due = s_log_due || (s_turn.phase != previous_phase);
    if (done)
    {
        s_summary.turn_ms = now_ms - s_turn.start_ms;
        s_summary.turn_end_yaw = yaw;
        if (s_cfg.turn_first)
        {
            s_target_yaw = ZoneTurnAngleDeg();
            s_summary.straight_min_yaw = yaw;
            s_summary.straight_max_yaw = yaw;
            s_summary.straight_end_yaw = yaw;
            s_vision.turn_hits = 0U;
            Stage1Motion_StartStraight(&s_straight, now_ms);
            if (s_cfg.leave_start_ms > 0U)
            {
                EnterState(STAGE1_STATE_LEAVE_START, now_ms);
            }
            else
            {
                StartLeg2(now_ms, false);
            }
        }
        else
        {
            StartLeg2(now_ms, true);
        }
    }
}

static void RunMotion(uint32_t now_ms, uint32_t dt_ms)
{
    const uint32_t age_ms = now_ms - s_state_ms;
    const float yaw = RelativeYaw();
    const float dt_s = 0.001f * (float)dt_ms;

    switch (s_state)
    {
    case STAGE1_STATE_LEAVE_START:
        if (age_ms >= s_cfg.leave_start_ms)
        {
            if (s_cfg.turn_first)
            {
                s_vision.turn_hits = 0U;
                StartLeg2(now_ms, false);
                if (s_state == STAGE1_STATE_CRUISE_LEG2)
                {
                    DriveStraight(s_cfg.cruise_pwm, yaw, dt_s, now_ms);
                }
                break;
            }
            if (ActiveLeg1Ms() == 0U && !(s_cfg.use_vision && VisionFresh(now_ms)))
            {
                FinishLeg1(now_ms, yaw);
                break;
            }
            s_vision.turn_hits = 0U;
            EnterState(STAGE1_STATE_CRUISE_LEG1, now_ms);
            DriveStraight(s_cfg.cruise_pwm, yaw, dt_s, now_ms);
            break;
        }
        DriveStraight(s_cfg.leave_start_pwm, yaw, dt_s, now_ms);
        break;

    case STAGE1_STATE_CRUISE_LEG1:
        if (s_cfg.use_vision && VisionFresh(now_ms))
        {
            s_vision_seen_in_run = true;
            if (age_ms >= s_cfg.vision_min_leg1_ms &&
                s_vision.turn_hits >= s_cfg.vision_consec_frames)
            {
                s_summary.leg1_ms = age_ms;
                s_summary.leg1_trigger = STAGE1_LEG1_TRIG_VISION;
                s_summary.vis_trigger_width = s_vision.obs.width_px;
                s_vis_log_due = true;
                FinishLeg1(now_ms, yaw);
                break;
            }
            if (age_ms >= s_cfg.vision_max_leg1_ms)
            {
                s_summary.leg1_ms = age_ms;
                s_summary.leg1_trigger = STAGE1_LEG1_TRIG_MAX_TIMEOUT;
                s_summary.vis_trigger_width = s_vision.obs.width_px;
                s_vis_log_due = true;
                FinishLeg1(now_ms, yaw);
                break;
            }
            DriveStraight(s_cfg.cruise_pwm, yaw, dt_s, now_ms);
            break;
        }
        s_vision.turn_hits = 0U;
        if (age_ms >= ActiveLeg1Ms())
        {
            s_summary.leg1_ms = age_ms;
            s_summary.leg1_trigger = s_vision_seen_in_run ?
                STAGE1_LEG1_TRIG_VISION_LOST : STAGE1_LEG1_TRIG_TIMED;
            s_summary.vis_trigger_width = s_vision.obs.width_px;
            FinishLeg1(now_ms, yaw);
        }
        else
        {
            DriveStraight(s_cfg.cruise_pwm, yaw, dt_s, now_ms);
        }
        break;

    case STAGE1_STATE_TURN_TO_TARGET:
        RunTurn(yaw, now_ms);
        break;

    case STAGE1_STATE_CRUISE_LEG2:
        if (s_cfg.turn_first)
        {
            if (s_cfg.use_vision && VisionFresh(now_ms))
            {
                s_vision_seen_in_run = true;
                if (age_ms >= s_cfg.vision_min_leg1_ms &&
                    s_vision.turn_hits >= s_cfg.vision_consec_frames)
                {
                    s_summary.leg1_ms = age_ms;
                    s_summary.leg1_trigger = STAGE1_LEG1_TRIG_VISION;
                    s_summary.vis_trigger_width = s_vision.obs.ybot_px;
                    s_vis_log_due = true;
                    Stop(STAGE1_FAULT_NONE, now_ms);
                    break;
                }
                if (age_ms >= s_cfg.vision_max_leg1_ms)
                {
                    s_summary.leg1_ms = age_ms;
                    s_summary.leg1_trigger = STAGE1_LEG1_TRIG_MAX_TIMEOUT;
                    s_summary.vis_trigger_width = s_vision.obs.ybot_px;
                    s_vis_log_due = true;
                    Stop(STAGE1_FAULT_NONE, now_ms);
                    break;
                }
                DriveStraight(s_cfg.cruise_pwm, yaw, dt_s, now_ms);
                break;
            }
            s_vision.turn_hits = 0U;
            if (age_ms >= ActiveLeg2Ms())
            {
                s_summary.leg1_ms = age_ms;
                s_summary.leg1_trigger = s_vision_seen_in_run ?
                    STAGE1_LEG1_TRIG_VISION_LOST : STAGE1_LEG1_TRIG_TIMED;
                s_summary.vis_trigger_width = s_vision.obs.ybot_px;
                Stop(STAGE1_FAULT_NONE, now_ms);
            }
            else
            {
                DriveStraight(s_cfg.cruise_pwm, yaw, dt_s, now_ms);
            }
            break;
        }
        if (age_ms >= ActiveLeg2Ms()) Stop(STAGE1_FAULT_NONE, now_ms);
        else DriveStraight(s_cfg.cruise_pwm, yaw, dt_s, now_ms);
        break;

    case STAGE1_STATE_STAGE2_PILOT:
    {
        const bool fresh = CtrlFresh(now_ms);
        const uint8_t mode = fresh ? s_ctrl.cmd.mode : (uint8_t)STAGE1_CTRL_MODE_STOP;

        if (fresh)
        {
            ApplyPlowServo(s_ctrl.cmd.plow_deg);
            ApplyCamServo(s_ctrl.cmd.cam_deg);
        }

        if (mode == STAGE1_CTRL_MODE_DRIVE_YAW)
        {
            const float speed = (float)s_ctrl.cmd.speed_pwm;
            const int8_t sign = (speed > 0.0f) ? 1 : ((speed < 0.0f) ? -1 : 0);
            if (sign == 0)
            {
                if (s_ctrl.active_mode != STAGE1_CTRL_MODE_STOP)
                {
                    ApplyBrake();
                    s_ctrl.stop_ms = now_ms;
                    s_ctrl.active_mode = STAGE1_CTRL_MODE_STOP;
                }
                else if (s_command.brake && (now_ms - s_ctrl.stop_ms) >= STOP_BRAKE_MS)
                {
                    Stage1_StopAllMotors();
                }
                break;
            }
            if (s_ctrl.active_mode != STAGE1_CTRL_MODE_DRIVE_YAW || s_ctrl.drive_sign != sign)
            {
                Stage1Motion_StartStraight(&s_straight, now_ms);
                s_ctrl.active_mode = STAGE1_CTRL_MODE_DRIVE_YAW;
                s_ctrl.drive_sign = sign;
                s_log_due = true;
            }
            s_target_yaw = 0.1f * (float)s_ctrl.cmd.target_yaw10;
            ApplyMotion(Stage1Motion_DriveSigned(&s_straight, &s_cfg, speed,
                        Stage1Motion_WrapYaw(s_target_yaw - yaw), s_imu.rate, dt_s, now_ms));
            break;
        }

        if (mode == STAGE1_CTRL_MODE_TURN_YAW)
        {
            const float want_yaw = 0.1f * (float)s_ctrl.cmd.target_yaw10;
            const bool retarget = (s_ctrl.active_mode != STAGE1_CTRL_MODE_TURN_YAW) ||
                                  (fabsf(Stage1Motion_WrapYaw(want_yaw - s_ctrl.turn_target)) > 2.0f);
            if (retarget)
            {
                s_ctrl.active_mode = STAGE1_CTRL_MODE_TURN_YAW;
                s_ctrl.turn_target = want_yaw;
                s_target_yaw = want_yaw;
                s_log_due = true;
                if (fabsf(Stage1Motion_WrapYaw(want_yaw - yaw)) <= s_cfg.turn_tol_deg)
                {
                    s_ctrl.turn_done = true;
                    ApplyBrake();
                    s_ctrl.stop_ms = now_ms;
                }
                else
                {
                    s_ctrl.turn_done = false;
                    ApplyBrake();
                    Stage1Motion_StartTurnTo(&s_turn, want_yaw, yaw, now_ms);
                }
            }
            if (!s_ctrl.turn_done)
            {
                Stage1Motion_Command_t command;
                bool done = false;
                const Stage1_Fault_t fault = Stage1Motion_Turn(&s_turn, &s_cfg, yaw, s_imu.rate,
                                                               now_ms, &command, &done);
                if (fault != STAGE1_FAULT_NONE || done)
                {
                    s_ctrl.turn_done = true;
                    ApplyBrake();
                    s_ctrl.stop_ms = now_ms;
                    s_log_due = true;
                }
                else
                {
                    ApplyMotion(command);
                }
            }
            else if (s_command.brake && (now_ms - s_ctrl.stop_ms) >= STOP_BRAKE_MS)
            {
                Stage1_StopAllMotors();
            }
            break;
        }

        /* STOP, SERVO_ONLY, or stale heartbeat (>250 ms): brake then coast safely. */
        if (s_ctrl.active_mode != STAGE1_CTRL_MODE_STOP)
        {
            ApplyBrake();
            s_ctrl.stop_ms = now_ms;
            s_ctrl.active_mode = STAGE1_CTRL_MODE_STOP;
            s_ctrl.drive_sign = 0;
            s_log_due = true;
        }
        else if (s_command.brake && (now_ms - s_ctrl.stop_ms) >= STOP_BRAKE_MS)
        {
            Stage1_StopAllMotors();
        }
        break;
    }

    default:
        break;
    }
}

static void HandleWait(bool k1_pressed, bool k2_low, uint32_t now_ms)
{
    const bool start = s_cfg.start_on_k1 ? k1_pressed :
        (now_ms - s_state_ms) >= s_cfg.autostart_wait_ms;
    if (!start || k2_low || !ImuFresh(now_ms) ||
        (s_cfg.use_imu && Tilt() >= s_cfg.tilt_limit_deg))
    {
        return;
    }
    if (!s_cfg.use_imu && fabsf(ZoneTurnAngleDeg()) >= 1.0f)
    {
        Stop(STAGE1_FAULT_BAD_CONFIG, now_ms);
        return;
    }
    s_yaw_zero = s_imu.yaw;
    EnterState(STAGE1_STATE_PRE_MOVE_WAIT, now_ms);
}

static void Launch(uint32_t now_ms)
{
    const float target = ZoneTurnAngleDeg();
    memset(&s_summary, 0, sizeof(s_summary));
    s_summary.leg1_trigger = STAGE1_LEG1_TRIG_NONE;
    s_summary.launch_shift_yaw = RelativeYaw();
    s_summary.max_tilt = Tilt();
    s_launch_frame = s_imu.angles.frame_count;
    s_vision.turn_hits = 0U;
    s_vision_seen_in_run = VisionFresh(now_ms);
    s_yaw_zero = s_imu.yaw;
    s_target_yaw = 0.0f;
    s_last_ctrl_ms = now_ms;
    if (s_cfg.turn_first && fabsf(target) >= 1.0f)
    {
        ApplyBrake();
        s_summary.turn_peak_yaw = 0.0f;
        Stage1Motion_StartTurn(&s_turn, target, 0.0f, now_ms);
        EnterState(STAGE1_STATE_TURN_TO_TARGET, now_ms);
        return;
    }
    Stage1Motion_StartStraight(&s_straight, now_ms);
    EnterState(STAGE1_STATE_LEAVE_START, now_ms);
}

static void ApplyMotorPwmPrescaler(uint16_t psc)
{
    __HAL_TIM_SET_PRESCALER(&htim4, psc);
    __HAL_TIM_SET_PRESCALER(&htim5, psc);
    __HAL_TIM_SET_PRESCALER(&htim12, psc);
    __HAL_TIM_SET_PRESCALER(&htim15, psc);
    htim4.Instance->EGR = TIM_EGR_UG;
    htim5.Instance->EGR = TIM_EGR_UG;
    htim12.Instance->EGR = TIM_EGR_UG;
    htim15.Instance->EGR = TIM_EGR_UG;
}

void Stage1_LoadDefaultConfig(Stage1_Config_t *cfg)
{
    if (cfg == NULL) return;
    *cfg = (Stage1_Config_t){
        .sign_m1 = STAGE1_SIGN_M1,
        .sign_m2 = STAGE1_SIGN_M2,
        .sign_m3 = STAGE1_SIGN_M3,
        .sign_m4 = STAGE1_SIGN_M4,
        .max_pwm = STAGE1_MAX_PWM,
        .leave_start_pwm = STAGE1_LEAVE_START_PWM,
        .leave_start_ms = STAGE1_LEAVE_START_MS,
        .cruise_pwm = STAGE1_CRUISE_PWM,
        .right_fwd_trim_pwm = STAGE1_RIGHT_FWD_TRIM_PWM,
        .edge_inward_deg = STAGE1_EDGE_INWARD_DEG,
        .launch_ramp_ms = STAGE1_LAUNCH_RAMP_MS,
        .leg1_ms = STAGE1_LEG1_MS,
        .zone3_leg1_ms = STAGE1_ZONE3_LEG1_MS,
        .leg2_ms = STAGE1_LEG2_MS,
        .zone3_leg2_ms = STAGE1_ZONE3_LEG2_MS,
        .turn_pwm = STAGE1_TURN_PWM,
        .turn_min_pwm = STAGE1_TURN_MIN_PWM,
        .turn_tol_deg = STAGE1_TURN_TOL_DEG,
        .turn_timeout_ms = STAGE1_TURN_TIMEOUT_MS,
        .zone_turn_deg = { STAGE1_ZONE1_TURN_DEG, STAGE1_ZONE2_TURN_DEG,
                           STAGE1_ZONE3_TURN_DEG, STAGE1_ZONE4_TURN_DEG },
        .default_zone = STAGE1_DEFAULT_ZONE,
        .yaw_kp = STAGE1_YAW_KP,
        .yaw_ki = STAGE1_YAW_KI,
        .autostart_wait_ms = STAGE1_AUTOSTART_WAIT_MS,
        .pre_move_delay_ms = STAGE1_PRE_MOVE_DELAY_MS,
        .imu_stale_ms = STAGE1_IMU_STALE_MS,
        .tilt_limit_deg = STAGE1_TILT_LIMIT_DEG,
        .vision_stale_ms = STAGE1_VISION_STALE_MS,
        .ctrl_stale_ms = STAGE1_CTRL_STALE_MS,
        .vision_min_leg1_ms = STAGE1_VISION_MIN_LEG1_MS,
        .vision_max_leg1_ms = STAGE1_VISION_MAX_LEG1_MS,
        .vision_turn_width_px = STAGE1_VISION_TURN_WIDTH_PX,
        .vision_stop_ybot_px = STAGE1_VISION_STOP_YBOT_PX,
        .vision_consec_frames = STAGE1_VISION_CONSEC_FRAMES,
        .vision_steer_gain = STAGE1_VISION_STEER_GAIN,
        .vision_steer_max_deg = STAGE1_VISION_STEER_MAX_DEG,
        .turn_first = STAGE1_TURN_FIRST != 0U,
        .start_on_k1 = STAGE1_START_ON_K1 != 0U,
        .use_imu = STAGE1_USE_IMU != 0U,
        .use_vision = STAGE1_USE_VISION != 0U,
        .use_debug_uart = STAGE1_USE_DEBUG_UART != 0U
    };
}

static bool IsValidSign(float sign)
{
    return sign == 1.0f || sign == -1.0f;
}

static bool IsValidConfig(void)
{
    const float trim = 0.5f * fabsf(s_cfg.right_fwd_trim_pwm);
    unsigned i;
    if (!(IsValidSign(s_cfg.sign_m1) && IsValidSign(s_cfg.sign_m2) &&
          IsValidSign(s_cfg.sign_m3) && IsValidSign(s_cfg.sign_m4) &&
          s_cfg.max_pwm > 0.0f && s_cfg.max_pwm <= STAGE1_MAX_PWM &&
          s_cfg.leave_start_pwm > trim && s_cfg.leave_start_pwm + trim <= s_cfg.max_pwm &&
          s_cfg.cruise_pwm > trim && s_cfg.cruise_pwm + trim <= s_cfg.max_pwm &&
          s_cfg.edge_inward_deg >= 0.0f && s_cfg.edge_inward_deg <= 5.0f &&
          s_cfg.turn_min_pwm > 0.0f && s_cfg.turn_min_pwm <= s_cfg.turn_pwm &&
          s_cfg.turn_pwm <= s_cfg.max_pwm && s_cfg.turn_tol_deg >= 1.0f && s_cfg.turn_tol_deg <= 10.0f &&
          s_cfg.turn_timeout_ms > 0U && s_cfg.imu_stale_ms > 0U &&
          s_cfg.tilt_limit_deg > 0.0f && s_cfg.tilt_limit_deg <= 90.0f &&
          s_cfg.yaw_kp >= 0.0f && s_cfg.yaw_kp <= STAGE1_MAX_PWM &&
          s_cfg.yaw_ki >= 0.0f && s_cfg.yaw_ki <= STAGE1_MAX_PWM))
    {
        return false;
    }
    if (s_cfg.use_vision &&
        !(s_cfg.vision_stale_ms > 0U && s_cfg.vision_consec_frames > 0U &&
          s_cfg.vision_max_leg1_ms > 0U && s_cfg.vision_min_leg1_ms <= s_cfg.vision_max_leg1_ms &&
          s_cfg.vision_steer_gain >= 0.0f && s_cfg.vision_steer_gain <= 1.0f &&
          s_cfg.vision_steer_max_deg >= 0.0f && s_cfg.vision_steer_max_deg <= 20.0f))
    {
        return false;
    }
    for (i = 0U; i < 4U; ++i)
    {
        if (!(fabsf(s_cfg.zone_turn_deg[i]) <= 180.0f)) return false;
    }
    return true;
}

void Stage1_RunDirCalibrationOnce(void)
{
    Stage1_StopAllMotors();
    ApplyMotorPwmPrescaler(STAGE1_PWM_PSC);
    HAL_Delay(STAGE1_CALIB_WAIT_MS);
    Motor1_Control(STAGE1_CALIB_M1 * STAGE1_CALIB_PWM);
    Motor2_Control(STAGE1_CALIB_M2 * STAGE1_CALIB_PWM);
    Motor3_Control(STAGE1_CALIB_M3 * STAGE1_CALIB_PWM);
    Motor4_Control(STAGE1_CALIB_M4 * STAGE1_CALIB_PWM);
    HAL_Delay(STAGE1_CALIB_RUN_MS);
    Stage1_StopAllMotors();
}

void Stage1_Init(const Stage1_Config_t *cfg)
{
    const uint32_t now_ms = HAL_GetTick();
    const bool k1_low = HAL_GPIO_ReadPin(GPIOE, GPIO_PIN_3) == GPIO_PIN_RESET;
    const bool k2_low = HAL_GPIO_ReadPin(GPIOC, GPIO_PIN_5) == GPIO_PIN_RESET;

    Stage1_StopAllMotors();
    ApplyMotorPwmPrescaler(STAGE1_PWM_PSC);
    if (cfg == NULL) Stage1_LoadDefaultConfig(&s_cfg);
    else s_cfg = *cfg;

    s_zone = s_cfg.default_zone >= STAGE1_ZONE_1 && s_cfg.default_zone <= STAGE1_ZONE_4 ?
        s_cfg.default_zone : STAGE1_ZONE_1;
    s_k1 = (Stage1Key_t){ k1_low, k1_low, now_ms };
    s_k2 = (Stage1Key_t){ k2_low, k2_low, now_ms };
    s_fault = STAGE1_FAULT_NONE;
    s_imu = (Stage1Imu_t){0};
    s_vision = (Stage1VisionState_t){0};
    s_ctrl = (Stage1CtrlState_t){
        .plow_deg = STAGE1_PLOW_INIT_DEG,
        .cam_deg = STAGE1_CAM_INIT_DEG,
        .cam_started = (STAGE1_CAM_INIT_DEG <= 180U)
    };
    s_summary = (Stage1Log_Summary_t){ .zone = s_zone, .leg1_trigger = STAGE1_LEG1_TRIG_NONE };
    s_turn = (Stage1Motion_Turn_t){ .phase = STAGE1_TURN_INACTIVE };
    s_yaw_zero = 0.0f;
    s_target_yaw = 0.0f;
    s_last_poll_ms = now_ms - 1U;
    s_last_log_ms = now_ms;
    s_last_imu_log_ms = now_ms;
    s_last_vis_log_ms = now_ms;
    s_vis_log_due = false;
    s_vision_seen_in_run = false;
    s_motor_ready = false;
    EnterState(STAGE1_STATE_WAIT_START, now_ms);
    Stage1Log_Init(s_cfg.use_debug_uart);
    if (!IsValidConfig())
    {
        Stop(STAGE1_FAULT_BAD_CONFIG, now_ms);
        return;
    }
    s_motor_ready = Motor_EnableSymmetricPwm() == HAL_OK;
    if (!s_motor_ready)
    {
        Stop(STAGE1_FAULT_MOTOR_INIT, now_ms);
        return;
    }
    Stage1Log_Boot(&s_cfg);
}

void Stage1_Step(uint32_t now_ms)
{
    const bool k2_low = HAL_GPIO_ReadPin(GPIOC, GPIO_PIN_5) == GPIO_PIN_RESET;
    if (IsTerminal())
    {
        if (s_command.brake && (now_ms - s_state_ms) >= STOP_BRAKE_MS)
        {
            Stage1_StopAllMotors();
        }
        /* Observe reception recovery without clearing the latched FAULT_STOP. */
        if (now_ms != s_last_poll_ms)
        {
            s_last_poll_ms = now_ms;
            UpdateImu(now_ms);
            UpdateVision(now_ms);
            UpdateCtrl(now_ms);
            /* Only ARRIVED_STOP (never FAULT_STOP) can hand off to Stage-2 pilot on fresh 0x02 ctrl. */
            if (s_state == STAGE1_STATE_ARRIVED_STOP && CtrlFresh(now_ms))
            {
                if (s_ctrl.cmd.mode == STAGE1_CTRL_MODE_SERVO_ONLY)
                {
                    ApplyPlowServo(s_ctrl.cmd.plow_deg);
                    ApplyCamServo(s_ctrl.cmd.cam_deg);
                }
                else if ((s_ctrl.cmd.mode == STAGE1_CTRL_MODE_DRIVE_YAW ||
                          s_ctrl.cmd.mode == STAGE1_CTRL_MODE_TURN_YAW) &&
                         !k2_low && ImuFresh(now_ms) &&
                         (!s_cfg.use_imu || Tilt() < s_cfg.tilt_limit_deg))
                {
                    s_ctrl.active_mode = STAGE1_CTRL_MODE_STOP;
                    s_ctrl.drive_sign = 0;
                    s_ctrl.turn_done = false;
                    s_last_ctrl_ms = now_ms;
                    EnterState(STAGE1_STATE_STAGE2_PILOT, now_ms);
                }
            }
        }
        EmitLogs(now_ms);
        return;
    }

    /* K2 is inspected before the sample/20 ms control gates, including PRE_MOVE. */
    if (s_state != STAGE1_STATE_WAIT_START && k2_low)
    {
        Stop(STAGE1_FAULT_MANUAL_STOP, now_ms);
        EmitLogs(now_ms);
        return;
    }
    if (now_ms == s_last_poll_ms)
    {
        Stage1Log_Service();
        return;
    }
    s_last_poll_ms = now_ms;
    UpdateImu(now_ms);
    UpdateVision(now_ms);
    UpdateCtrl(now_ms);
    if (s_state == STAGE1_STATE_WAIT_START)
    {
        const bool k1_low = HAL_GPIO_ReadPin(GPIOE, GPIO_PIN_3) == GPIO_PIN_RESET;
        const bool k1_pressed = KeyPress(&s_k1, k1_low, now_ms);
        if (CtrlFresh(now_ms) && s_ctrl.cmd.mode == STAGE1_CTRL_MODE_SERVO_ONLY)
        {
            ApplyPlowServo(s_ctrl.cmd.plow_deg);
            ApplyCamServo(s_ctrl.cmd.cam_deg);
        }
        if (KeyPress(&s_k2, k2_low, now_ms))
        {
            s_zone = (Stage1_Zone_t)((unsigned)s_zone % 4U + 1U);
            s_log_due = true;
        }
        HandleWait(k1_pressed, k2_low, now_ms);
    }
    else if (!ImuFresh(now_ms))
    {
        Stop(STAGE1_FAULT_IMU_STALE, now_ms);
    }
    else if (s_cfg.use_imu && Tilt() >= s_cfg.tilt_limit_deg)
    {
        s_summary.max_tilt = Tilt();
        Stop(STAGE1_FAULT_TILT, now_ms);
    }
    else if (s_state == STAGE1_STATE_PRE_MOVE_WAIT)
    {
        if ((now_ms - s_state_ms) >= s_cfg.pre_move_delay_ms &&
            HAL_GPIO_ReadPin(GPIOE, GPIO_PIN_3) != GPIO_PIN_RESET)
        {
            Launch(now_ms);
        }
    }
    else
    {
        const uint32_t dt_ms = now_ms - s_last_ctrl_ms;
        s_summary.max_tilt = fmaxf(Tilt(), s_summary.max_tilt);
        if (dt_ms >= STAGE1_CTRL_PERIOD_MS)
        {
            s_last_ctrl_ms = now_ms;
            RunMotion(now_ms, dt_ms);
        }
    }
    EmitLogs(now_ms);
}

Stage1_State_t Stage1_GetState(void)
{
    return s_state;
}

Stage1_Fault_t Stage1_GetFault(void)
{
    return s_fault;
}

Stage1_Zone_t Stage1_GetZone(void)
{
    return s_zone;
}
