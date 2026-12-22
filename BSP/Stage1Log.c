#include "Stage1Log.h"

#include <stdarg.h>
#include <stdio.h>

#include "usart.h"

#define STAGE1_LOG_QUEUE_SIZE 1024U
#define STAGE1_LOG_LINE_SIZE 224U

static char s_queue[STAGE1_LOG_QUEUE_SIZE];
static unsigned s_head;
static unsigned s_count;
static unsigned long s_dropped;
static bool s_enabled;

static void QueueLine(const char *format, ...)
{
    char line[STAGE1_LOG_LINE_SIZE];
    va_list args;
    int length;
    unsigned tail;
    int index;

    if (!s_enabled)
    {
        return;
    }

    va_start(args, format);
    length = vsnprintf(line, sizeof(line), format, args);
    va_end(args);
    if (length < 0 || (unsigned)length >= sizeof(line) ||
        (unsigned)length > sizeof(s_queue) - s_count)
    {
        ++s_dropped;
        return;
    }

    tail = (s_head + s_count) % STAGE1_LOG_QUEUE_SIZE;
    for (index = 0; index < length; ++index)
    {
        s_queue[tail] = line[index];
        tail = (tail + 1U) % STAGE1_LOG_QUEUE_SIZE;
    }
    s_count += (unsigned)length;
}

static long RoundToLong(float value)
{
    if (!(value >= -1000000.0f && value <= 1000000.0f))
    {
        return 0L;
    }
    return (long)(value >= 0.0f ? (value + 0.5f) : (value - 0.5f));
}

static const char *StateName(Stage1_State_t state)
{
    switch (state)
    {
    case STAGE1_STATE_WAIT_START:     return "WAIT_START";
    case STAGE1_STATE_PRE_MOVE_WAIT:  return "PRE_MOVE";
    case STAGE1_STATE_LEAVE_START:    return "LEAVE_START";
    case STAGE1_STATE_CRUISE_LEG1:    return "LEG1";
    case STAGE1_STATE_TURN_TO_TARGET: return "TURN";
    case STAGE1_STATE_CRUISE_LEG2:    return "LEG2";
    case STAGE1_STATE_ARRIVED_STOP:  return "ARRIVED_STOP";
    case STAGE1_STATE_FAULT_STOP:    return "FAULT_STOP";
    case STAGE1_STATE_STAGE2_PILOT:  return "STAGE2_PILOT";
    default:                         return "UNKNOWN";
    }
}

void Stage1Log_Init(bool enabled)
{
    s_head = 0U;
    s_count = 0U;
    s_dropped = 0UL;
    s_enabled = enabled;
}

void Stage1Log_Service(void)
{
    /* Stage1 owns USART1 TX. The single TDR write never waits for the UART. */
    if (s_count != 0U && __HAL_UART_GET_FLAG(&huart1, UART_FLAG_TXE))
    {
        huart1.Instance->TDR = (uint8_t)s_queue[s_head];
        s_head = (s_head + 1U) % STAGE1_LOG_QUEUE_SIZE;
        --s_count;
    }
}

static const char *TriggerName(Stage1_Leg1Trigger_t trigger)
{
    switch (trigger)
    {
    case STAGE1_LEG1_TRIG_TIMED:       return "tmo";
    case STAGE1_LEG1_TRIG_VISION:      return "vis";
    case STAGE1_LEG1_TRIG_MAX_TIMEOUT: return "max";
    case STAGE1_LEG1_TRIG_VISION_LOST: return "lost";
    default:                           return "none";
    }
}

void Stage1Log_Boot(const Stage1_Config_t *cfg)
{
    QueueLine("[S1] BOOT v=ref8b tf=%u leave=%lu@%ld leg1=%lu leg2=%lu cruise=%ld ramp=%lu trim=%ld turn10=%ld/%ld\r\n",
              cfg->turn_first ? 1U : 0U, (unsigned long)cfg->leave_start_ms, RoundToLong(cfg->leave_start_pwm),
              (unsigned long)cfg->leg1_ms, (unsigned long)cfg->leg2_ms, RoundToLong(cfg->cruise_pwm),
              (unsigned long)cfg->launch_ramp_ms, RoundToLong(cfg->right_fwd_trim_pwm),
              RoundToLong(cfg->zone_turn_deg[0] * 10.0f), RoundToLong(cfg->zone_turn_deg[1] * 10.0f));
    QueueLine("[S1] CFG max=%ld kp=%ld ki=%ld turn=%ld..%ld tmax=%lu tol10=%ld vis=%u/%u/%lu..%lu\r\n",
              RoundToLong(cfg->max_pwm), RoundToLong(cfg->yaw_kp), RoundToLong(cfg->yaw_ki),
              RoundToLong(cfg->turn_min_pwm), RoundToLong(cfg->turn_pwm),
              (unsigned long)cfg->turn_timeout_ms, RoundToLong(cfg->turn_tol_deg * 10.0f),
              cfg->use_vision ? 1U : 0U,
              (unsigned)(cfg->turn_first ? cfg->vision_stop_ybot_px : cfg->vision_turn_width_px),
              (unsigned long)cfg->vision_min_leg1_ms, (unsigned long)cfg->vision_max_leg1_ms);
}

/* Angles and angular rates with a 10 suffix use tenths of a degree or degree/s. */
void Stage1Log_Status(const Stage1Log_Status_t *status)
{
    QueueLine("[S1] t=%lu z=%u st=%s flt=%u ph=%u yaw10=%ld tgt10=%ld dps10=%ld r10=%ld p10=%ld L=%ld R=%ld frm=%lu\r\n",
              (unsigned long)status->now_ms, (unsigned)status->zone, StateName(status->state),
              (unsigned)status->fault, status->phase, RoundToLong(status->yaw * 10.0f),
              RoundToLong(status->target * 10.0f), RoundToLong(status->yaw_rate * 10.0f),
              RoundToLong(status->roll * 10.0f), RoundToLong(status->pitch * 10.0f),
              RoundToLong(status->left), RoundToLong(status->right), (unsigned long)status->frame);
}

void Stage1Log_Summary(const Stage1Log_Summary_t *summary)
{
    QueueLine("[S1] SUM z=%u y110=%ld..%ld->%ld tpk10=%ld tend10=%ld tms=%lu pulse=%lu sat=%lu tilt10=%ld gap=%lums pm10=%ld frm=%lu l1=%lu(%s) vw=%u drop=%lu\r\n",
              (unsigned)summary->zone, RoundToLong(summary->straight_min_yaw * 10.0f),
              RoundToLong(summary->straight_max_yaw * 10.0f),
              RoundToLong(summary->straight_end_yaw * 10.0f),
              RoundToLong(summary->turn_peak_yaw * 10.0f), RoundToLong(summary->turn_end_yaw * 10.0f),
              (unsigned long)summary->turn_ms, (unsigned long)summary->turn_pulses,
              (unsigned long)summary->sat_ticks, RoundToLong(summary->max_tilt * 10.0f),
              (unsigned long)summary->imu_gap_ms, RoundToLong(summary->launch_shift_yaw * 10.0f),
              (unsigned long)summary->frames, (unsigned long)summary->leg1_ms,
              TriggerName(summary->leg1_trigger), (unsigned)summary->vis_trigger_width, s_dropped);
}

void Stage1Log_Imu(uint32_t now_ms, const IMU_Diagnostics_t *diagnostics)
{
    const uint32_t byte_age = diagnostics->rx_bytes == 0U ? UINT32_MAX :
        now_ms - diagnostics->last_byte_ms;
    const uint32_t frame_age = diagnostics->frame_count == 0U ? UINT32_MAX :
        now_ms - diagnostics->last_frame_ms;

    QueueLine("[S1] IMU t=%lu rx=%lu frm=%lu bad=%lu ore=%lu fe=%lu ne=%lu pe=%lu arm=%lu bage=%lu fage=%lu\r\n",
              (unsigned long)now_ms, (unsigned long)diagnostics->rx_bytes,
              (unsigned long)diagnostics->frame_count, (unsigned long)diagnostics->checksum_errors,
              (unsigned long)diagnostics->ore_errors, (unsigned long)diagnostics->fe_errors,
              (unsigned long)diagnostics->ne_errors, (unsigned long)diagnostics->pe_errors,
              (unsigned long)diagnostics->rearm_errors, (unsigned long)byte_age,
              (unsigned long)frame_age);
}

void Stage1Log_Vision(uint32_t now_ms, const Stage1Vision_Obs_t *obs,
                      const Stage1Vision_Ctrl_t *ctrl, uint8_t plow_deg,
                      uint8_t cam_deg, const Stage1Vision_Diagnostics_t *diagnostics)
{
    const uint32_t frame_age = diagnostics->frame_count == 0U ? UINT32_MAX :
        now_ms - diagnostics->last_frame_ms;
    const unsigned long hw_err = (unsigned long)diagnostics->ore_errors +
        (unsigned long)diagnostics->fe_errors + (unsigned long)diagnostics->ne_errors +
        (unsigned long)diagnostics->pe_errors + (unsigned long)diagnostics->rearm_errors;

    QueueLine("[S1] VIS t=%lu rx=%lu frm=%lu bad=%lu err=%lu v=%u tr=%u w=%u yb=%u cx=%d age=%lu cfrm=%lu cm=%u plow=%u cam=%u\r\n",
              (unsigned long)now_ms, (unsigned long)diagnostics->rx_bytes,
              (unsigned long)diagnostics->frame_count, (unsigned long)diagnostics->crc_errors,
              hw_err, (obs->flags & STAGE1_VISION_FLAG_VALID) != 0U ? 1U : 0U,
              (obs->flags & STAGE1_VISION_FLAG_TURN_READY) != 0U ? 1U : 0U,
              (unsigned)obs->width_px, (unsigned)obs->ybot_px, (int)obs->cx_err_px,
              (unsigned long)frame_age, (unsigned long)diagnostics->ctrl_frame_count,
              (unsigned)ctrl->mode, (unsigned)plow_deg, (unsigned)cam_deg);
}
