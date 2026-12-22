#include "Stage1Motion.h"

#include <math.h>

#define STRAIGHT_RATE_GAIN      10.0f
#define LATERAL_PROXY_GAIN      28.0f
#define LATERAL_TARGET_LIMIT    4.0f
#define YAW_INTEGRAL_LIMIT      20.0f

#define TURN_PRE_BRAKE_MS        150U
#define TURN_BRAKE_MS            120U
#define TURN_SETTLE_MS           140U
#define TURN_STALL_MS            260U
#define TURN_PULSE_MS            120U
#define TURN_MAX_PULSES          1U
#define TURN_PROGRESS_DEG        1.25f
#define TURN_SETTLED_DPS         10.0f
#define TURN_STOP_MARGIN_DEG     1.5f
#define TURN_STOP_LOOKAHEAD_S    0.14f
#define TURN_FORWARD_FRACTION    0.15f
#define TURN_RATE_MIN_DPS        18.0f
#define TURN_RATE_MAX_DPS        85.0f
#define TURN_PWM_PER_DPS         100.0f
#define TURN_ACCEL_MS            140U

static float Clamp(float value, float low, float high)
{
    if (value < low) return low;
    if (value > high) return high;
    return value;
}

float Stage1Motion_WrapYaw(float degrees)
{
    /* All inputs are differences of angles already in [-180, 180]. */
    if (degrees > 180.0f) return degrees - 360.0f;
    if (degrees <= -180.0f) return degrees + 360.0f;
    return degrees;
}

void Stage1Motion_StartStraight(Stage1Motion_Straight_t *straight, uint32_t now_ms)
{
    straight->yaw_integral = 0.0f;
    straight->lateral_proxy = 0.0f;
    straight->launch_ms = now_ms;
}

Stage1Motion_Command_t Stage1Motion_Straight(Stage1Motion_Straight_t *straight,
    const Stage1_Config_t *cfg, float pwm, float error, float yaw_rate,
    float dt_s, uint32_t now_ms)
{
    const float ramp = cfg->launch_ramp_ms == 0U ? 1.0f :
        Clamp((float)(now_ms - straight->launch_ms) / (float)cfg->launch_ramp_ms, 0.0f, 1.0f);
    const float left_base = ramp * (pwm - 0.5f * cfg->right_fwd_trim_pwm);
    const float right_base = ramp * (pwm + 0.5f * cfg->right_fwd_trim_pwm);
    const float low = fmaxf(left_base - cfg->max_pwm, -right_base);
    const float high = fminf(left_base, cfg->max_pwm - right_base);
    float turn = 0.0f;
    Stage1Motion_Command_t command = {0};

    if (cfg->use_imu)
    {
        float heading_error;
        float proportional;
        float integral;
        float requested;
        /* Integrate signed heading relative to the intended line, weighted by
         * commanded forward speed. This estimates drift only while driving. */
        straight->lateral_proxy = Clamp(straight->lateral_proxy +
            sinf(error * 0.0174532925f) * (ramp * pwm / cfg->max_pwm) * dt_s,
            -LATERAL_TARGET_LIMIT / LATERAL_PROXY_GAIN, LATERAL_TARGET_LIMIT / LATERAL_PROXY_GAIN);
        heading_error = error + LATERAL_PROXY_GAIN * straight->lateral_proxy;
        proportional = (heading_error * cfg->yaw_kp - yaw_rate * STRAIGHT_RATE_GAIN) * ramp;
        integral = Clamp(straight->yaw_integral + heading_error * dt_s * ramp,
                         -YAW_INTEGRAL_LIMIT, YAW_INTEGRAL_LIMIT);
        requested = proportional + integral * cfg->yaw_ki;
        if ((requested >= low && requested <= high) ||
            (requested > high && heading_error < 0.0f) ||
            (requested < low && heading_error > 0.0f))
        {
            straight->yaw_integral = integral;
        }
        requested = proportional + straight->yaw_integral * cfg->yaw_ki;
        turn = Clamp(requested, low, high);
        command.saturated = (turn != requested);
    }
    command.left = Clamp(left_base - turn, 0.0f, cfg->max_pwm);
    command.right = Clamp(right_base + turn, 0.0f, cfg->max_pwm);
    return command;
}

Stage1Motion_Command_t Stage1Motion_DriveSigned(Stage1Motion_Straight_t *straight,
    const Stage1_Config_t *cfg, float pwm, float error, float yaw_rate,
    float dt_s, uint32_t now_ms)
{
    Stage1Motion_Command_t command = {0};
    float mag;
    float ramp;
    float base;
    float low;
    float high;
    float turn = 0.0f;

    if (pwm >= 0.0f)
    {
        return Stage1Motion_Straight(straight, cfg, Clamp(pwm, 0.0f, cfg->max_pwm),
                                     error, yaw_rate, dt_s, now_ms);
    }

    mag = Clamp(-pwm, 0.0f, cfg->max_pwm);
    ramp = cfg->launch_ramp_ms == 0U ? 1.0f :
        Clamp((float)(now_ms - straight->launch_ms) / (float)cfg->launch_ramp_ms, 0.0f, 1.0f);
    base = -ramp * mag;
    /* Keep both wheels in [-max_pwm, 0] during reverse so neither wheel flips forward. */
    low = fmaxf(-cfg->max_pwm - base, base);
    high = fminf(-base, cfg->max_pwm + base);

    if (cfg->use_imu)
    {
        float proportional = (error * cfg->yaw_kp - yaw_rate * STRAIGHT_RATE_GAIN) * ramp;
        float integral = Clamp(straight->yaw_integral + error * dt_s * ramp,
                               -YAW_INTEGRAL_LIMIT, YAW_INTEGRAL_LIMIT);
        float requested = proportional + integral * cfg->yaw_ki;
        if ((requested >= low && requested <= high) ||
            (requested > high && error < 0.0f) ||
            (requested < low && error > 0.0f))
        {
            straight->yaw_integral = integral;
        }
        requested = proportional + straight->yaw_integral * cfg->yaw_ki;
        turn = Clamp(requested, low, high);
        command.saturated = (turn != requested);
    }
    /* Positive (right - left) differential torque always produces +Yaw (CCW/left). */
    command.left = Clamp(base - turn, -cfg->max_pwm, 0.0f);
    command.right = Clamp(base + turn, -cfg->max_pwm, 0.0f);
    return command;
}

static void SetPhase(Stage1Motion_Turn_t *turn, Stage1Motion_TurnPhase_t phase, uint32_t now_ms)
{
    turn->phase = phase;
    turn->phase_ms = now_ms;
}

void Stage1Motion_StartTurn(Stage1Motion_Turn_t *turn, float target, float yaw, uint32_t now_ms)
{
    turn->start_ms = now_ms;
    turn->progress_ms = now_ms;
    turn->pulse_count = 0U;
    turn->direction = target > 0.0f ? 1.0f : -1.0f;
    turn->goal = fabsf(target);
    turn->previous_yaw = yaw;
    turn->progress = turn->direction * yaw;
    turn->high_water = turn->progress;
    SetPhase(turn, STAGE1_TURN_PRE_BRAKE, now_ms);
}

void Stage1Motion_StartTurnTo(Stage1Motion_Turn_t *turn, float target_yaw, float current_yaw, uint32_t now_ms)
{
    const float delta = Stage1Motion_WrapYaw(target_yaw - current_yaw);
    turn->start_ms = now_ms;
    turn->progress_ms = now_ms;
    turn->pulse_count = 0U;
    turn->direction = delta >= 0.0f ? 1.0f : -1.0f;
    turn->goal = fabsf(delta);
    turn->previous_yaw = current_yaw;
    turn->progress = 0.0f;
    turn->high_water = 0.0f;
    SetPhase(turn, STAGE1_TURN_PRE_BRAKE, now_ms);
}

Stage1_Fault_t Stage1Motion_Turn(Stage1Motion_Turn_t *turn, const Stage1_Config_t *cfg,
    float yaw, float yaw_rate, uint32_t now_ms, Stage1Motion_Command_t *command, bool *done)
{
    const uint32_t phase_age = now_ms - turn->phase_ms;
    const float speed = turn->direction * yaw_rate;
    float remaining;
    float pwm;
    float forward;
    float differential;

    *done = false;
    *command = (Stage1Motion_Command_t){0};
    command->brake = true;
    turn->progress += turn->direction * Stage1Motion_WrapYaw(yaw - turn->previous_yaw);
    turn->previous_yaw = yaw;
    remaining = turn->goal - turn->progress;

    if ((now_ms - turn->start_ms) >= cfg->turn_timeout_ms) return STAGE1_FAULT_TIMEOUT;
    if (remaining < -cfg->turn_tol_deg) return STAGE1_FAULT_TURN_OVERSHOOT;

    if (turn->phase == STAGE1_TURN_SETTLE)
    {
        if (remaining > cfg->turn_tol_deg || fabsf(yaw_rate) > TURN_SETTLED_DPS)
        {
            SetPhase(turn, STAGE1_TURN_BRAKE, now_ms);
        }
        else
        {
            *done = phase_age >= TURN_SETTLE_MS;
        }
        return STAGE1_FAULT_NONE;
    }

    if (turn->phase == STAGE1_TURN_PRE_BRAKE || turn->phase == STAGE1_TURN_BRAKE)
    {
        const uint32_t brake_ms = turn->phase == STAGE1_TURN_PRE_BRAKE ? TURN_PRE_BRAKE_MS : TURN_BRAKE_MS;
        if (phase_age < brake_ms || fabsf(yaw_rate) > TURN_SETTLED_DPS) return STAGE1_FAULT_NONE;
        if (remaining <= cfg->turn_tol_deg)
        {
            SetPhase(turn, STAGE1_TURN_SETTLE, now_ms);
            return STAGE1_FAULT_NONE;
        }
        turn->high_water = fmaxf(turn->progress, turn->high_water);
        turn->progress_ms = now_ms;
        SetPhase(turn, STAGE1_TURN_DRIVE, now_ms);
    }

    if (remaining <= TURN_STOP_MARGIN_DEG + fmaxf(speed, 0.0f) * TURN_STOP_LOOKAHEAD_S)
    {
        SetPhase(turn, STAGE1_TURN_BRAKE, now_ms);
        return STAGE1_FAULT_NONE;
    }

    if (turn->progress >= turn->high_water + TURN_PROGRESS_DEG)
    {
        turn->high_water = turn->progress;
        turn->progress_ms = now_ms;
    }
    if (turn->phase == STAGE1_TURN_PULSE && phase_age >= TURN_PULSE_MS)
    {
        if (turn->progress_ms == turn->phase_ms) return STAGE1_FAULT_TURN_STALL;
        SetPhase(turn, STAGE1_TURN_DRIVE, now_ms);
    }
    if (turn->phase == STAGE1_TURN_DRIVE && (now_ms - turn->progress_ms) >= TURN_STALL_MS)
    {
        if (turn->pulse_count >= TURN_MAX_PULSES || remaining <= cfg->turn_tol_deg)
        {
            if (remaining <= cfg->turn_tol_deg)
            {
                SetPhase(turn, STAGE1_TURN_BRAKE, now_ms);
                return STAGE1_FAULT_NONE;
            }
            return STAGE1_FAULT_TURN_STALL;
        }
        ++turn->pulse_count;
        turn->progress_ms = now_ms;
        SetPhase(turn, STAGE1_TURN_PULSE, now_ms);
    }

    if (turn->phase == STAGE1_TURN_PULSE)
    {
        pwm = cfg->max_pwm;
    }
    else
    {
        const float want_rate = Clamp(3.0f * remaining, TURN_RATE_MIN_DPS, TURN_RATE_MAX_DPS);
        const float ramp = Clamp((float)(now_ms - turn->phase_ms) / (float)TURN_ACCEL_MS, 0.0f, 1.0f);
        const float ceiling = cfg->turn_min_pwm + ramp * (cfg->turn_pwm - cfg->turn_min_pwm);
        pwm = Clamp(cfg->turn_min_pwm + (want_rate - speed) * TURN_PWM_PER_DPS,
                    cfg->turn_min_pwm, ceiling);
    }

    /* Use a small forward component while keeping the turn's direction fixed. */
    forward = pwm * TURN_FORWARD_FRACTION;
    differential = turn->direction * (pwm - forward);
    command->left = forward - differential;
    command->right = forward + differential;
    command->brake = false;
    return STAGE1_FAULT_NONE;
}
