#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "IMU.h"
#include "Motor.h"
#include "Stage1Nav.h"
#include "Stage1Vision.h"

#define CHECK(condition) do { \
    if (!(condition)) { \
        fprintf(stderr, "%s:%d: %s (t=%lu state=%d fault=%d)\n", \
                __func__, __LINE__, #condition, (unsigned long)tick, \
                Stage1_GetState(), Stage1_GetFault()); \
        exit(EXIT_FAILURE); \
    } \
} while (0)

static TIM_TypeDef pwm_timers[4];
TIM_HandleTypeDef htim4 = { &pwm_timers[0] };
TIM_HandleTypeDef htim5 = { &pwm_timers[1] };
TIM_HandleTypeDef htim12 = { &pwm_timers[2] };
TIM_HandleTypeDef htim15 = { &pwm_timers[3] };
GPIO_TypeDef gpio_c = { 0 }, gpio_e = { 1 };
static USART_TypeDef serial = { .ISR = UART_FLAG_TXE };
UART_HandleTypeDef huart1 = { &serial };

static uint32_t tick;
static bool k1, k2;
static bool imu_available;
static IMU_Angles_t imu;
static IMU_Diagnostics_t imu_diagnostics;
static bool vision_available;
static Stage1Vision_Obs_t vision_obs;
static bool ctrl_available;
static Stage1Vision_Ctrl_t vision_ctrl;
static Stage1Vision_Diagnostics_t vision_diagnostics;
static float last_plow_deg;
static unsigned plow_calls;
static float last_cam_deg;
static unsigned cam_calls;
static unsigned cam_start_calls;
static float wheel[4];
static bool braking;
static unsigned symmetric_enables;
static unsigned brake_entries;
static HAL_StatusTypeDef symmetric_enable_status;
static char serial_output[8192];
static size_t serial_output_length;

uint32_t HAL_GetTick(void) { return tick; }
void HAL_Delay(uint32_t ms) { tick += ms; }

GPIO_PinState HAL_GPIO_ReadPin(GPIO_TypeDef *port, uint16_t pin)
{
    if (port == GPIOE && pin == GPIO_PIN_3)
    {
        return k1 ? GPIO_PIN_RESET : GPIO_PIN_SET;
    }
    CHECK(port == GPIOC && pin == GPIO_PIN_5);
    return k2 ? GPIO_PIN_RESET : GPIO_PIN_SET;
}

bool IMU_GetAngles(IMU_Angles_t *out)
{
    if (imu_available)
    {
        *out = imu;
    }
    return imu_available;
}

void IMU_GetDiagnostics(IMU_Diagnostics_t *out)
{
    *out = imu_diagnostics;
    out->frame_count = imu.frame_count;
}

bool Stage1Vision_GetLatest(Stage1Vision_Obs_t *out)
{
    if (vision_available)
    {
        *out = vision_obs;
    }
    return vision_available;
}

bool Stage1Vision_GetLatestCtrl(Stage1Vision_Ctrl_t *out)
{
    if (ctrl_available)
    {
        *out = vision_ctrl;
    }
    return ctrl_available;
}

void Stage1Vision_GetDiagnostics(Stage1Vision_Diagnostics_t *out)
{
    *out = vision_diagnostics;
    out->frame_count = vision_obs.frame_count;
    out->ctrl_frame_count = vision_ctrl.frame_count;
}

void Servo_Start(void)
{
    ++cam_start_calls;
}

void Servo_Control(float angle)
{
    last_cam_deg = angle;
    ++cam_calls;
}

void Servo2_Control(float angle)
{
    last_plow_deg = angle;
    ++plow_calls;
}

HAL_StatusTypeDef Motor_EnableSymmetricPwm(void)
{
    ++symmetric_enables;
    return symmetric_enable_status;
}
void Motor_CoastAll(void)
{
    memset(wheel, 0, sizeof(wheel));
    braking = false;
}

void Motor_BrakeAll(void)
{
    if (!braking)
    {
        ++brake_entries;
    }
    memset(wheel, 0, sizeof(wheel));
    braking = true;
}

static void set_wheel(unsigned index, float pwm)
{
    CHECK(isfinite(pwm) && fabsf(pwm) <= STAGE1_MAX_PWM);
    wheel[index] = pwm;
    braking = false;
}

void Motor1_Control(float pwm) { set_wheel(0U, pwm); }
void Motor2_Control(float pwm) { set_wheel(1U, pwm); }
void Motor3_Control(float pwm) { set_wheel(2U, pwm); }
void Motor4_Control(float pwm) { set_wheel(3U, pwm); }

static bool driven(void)
{
    return wheel[0] != 0.0f || wheel[1] != 0.0f ||
           wheel[2] != 0.0f || wheel[3] != 0.0f;
}

static void step_ms(unsigned ms, bool fresh_imu)
{
    while (ms-- != 0U)
    {
        ++tick;
        if (fresh_imu && tick % 10U == 0U)
        {
            ++imu.frame_count;
        }
        serial.TDR = UINT32_MAX;
        Stage1_Step(tick);
        if (serial.TDR != UINT32_MAX && serial_output_length < sizeof(serial_output) - 1U)
        {
            serial_output[serial_output_length++] = (char)serial.TDR;
            serial_output[serial_output_length] = '\0';
        }
    }
}

static void init_at(uint32_t start, float heading, const Stage1_Config_t *config)
{
    tick = start;
    k1 = false;
    k2 = false;
    imu_available = true;
    imu = (IMU_Angles_t){ .yaw = heading, .frame_count = 1U };
    imu_diagnostics = (IMU_Diagnostics_t){0};
    vision_available = false;
    vision_obs = (Stage1Vision_Obs_t){0};
    ctrl_available = false;
    vision_ctrl = (Stage1Vision_Ctrl_t){0};
    last_plow_deg = -1.0f;
    plow_calls = 0U;
    last_cam_deg = -1.0f;
    cam_calls = 0U;
    cam_start_calls = 0U;
    vision_diagnostics = (Stage1Vision_Diagnostics_t){0};
    symmetric_enables = 0U;
    brake_entries = 0U;
    symmetric_enable_status = HAL_OK;
    serial.ISR = UART_FLAG_TXE;
    serial_output_length = 0U;
    serial_output[0] = '\0';
    Motor_CoastAll();
    Stage1_Init(config);
    CHECK(Stage1_GetState() == STAGE1_STATE_WAIT_START);
    CHECK(!driven());
    step_ms(60U, true);
}

static void wait_for_state(Stage1_State_t state, unsigned max_ms)
{
    while (Stage1_GetState() != state && max_ms-- != 0U)
    {
        CHECK(Stage1_GetState() != STAGE1_STATE_FAULT_STOP);
        step_ms(1U, true);
    }
    CHECK(Stage1_GetState() == state);
}

static void arm(void)
{
    k1 = true;
    wait_for_state(STAGE1_STATE_PRE_MOVE_WAIT, 100U);
    k1 = false;
}

static void select_zone(Stage1_Zone_t zone)
{
    unsigned presses;
    for (presses = 0U; Stage1_GetZone() != zone && presses < 4U; ++presses)
    {
        k2 = true;
        step_ms(60U, true);
        k2 = false;
        step_ms(60U, true);
        CHECK(Stage1_GetState() == STAGE1_STATE_WAIT_START && !driven());
    }
    CHECK(Stage1_GetZone() == zone);
}

static void check_forward(void)
{
    CHECK(wheel[0] == wheel[1] && wheel[2] == wheel[3]);
    CHECK(wheel[0] >= 0.0f && wheel[2] <= 0.0f);
}

static void check_turn_direction(int direction)
{
    CHECK(wheel[0] == wheel[1] && wheel[2] == wheel[3]);
    if (driven())
    {
        CHECK((wheel[0] + wheel[2]) * (float)direction > 0.0f);
    }
}

static void test_keys_and_launch(void)
{
    unsigned i;
    Stage1_Config_t config;
    float first_drive = 0.0f;
    float peak_drive = 0.0f;

    Stage1_LoadDefaultConfig(&config);
    config.turn_first = false;
    config.edge_inward_deg = 0.0f;
    config.right_fwd_trim_pwm = 0.0f;
    init_at(UINT32_MAX - 950U, 178.0f, &config);
    CHECK(Stage1_GetZone() == STAGE1_ZONE_1);
    CHECK(symmetric_enables == 1U);
    CHECK(strstr(serial_output, "[S1] BOOT v=ref8b") != NULL);
    for (i = 0U; i < 4U; ++i)
    {
        CHECK(pwm_timers[i].PSC == STAGE1_PWM_PSC);
        CHECK(pwm_timers[i].EGR == TIM_EGR_UG);
    }

    k2 = true;
    step_ms(8U, true);
    k2 = false;
    step_ms(60U, true);
    CHECK(Stage1_GetZone() == STAGE1_ZONE_1);
    for (i = 0U; i < 4U; ++i)
    {
        k2 = true;
        step_ms(100U, true);
        CHECK(Stage1_GetZone() == (Stage1_Zone_t)(((i + 1U) % 4U) + 1U));
        k2 = false;
        step_ms(60U, true);
    }

    k1 = true;
    step_ms(8U, true);
    k1 = false;
    step_ms(60U, true);
    CHECK(Stage1_GetState() == STAGE1_STATE_WAIT_START && !driven());
    arm();
    step_ms(config.pre_move_delay_ms - 1U, true);
    CHECK(Stage1_GetState() == STAGE1_STATE_PRE_MOVE_WAIT && !driven());
    wait_for_state(STAGE1_STATE_LEAVE_START, 40U);
    CHECK(tick < config.pre_move_delay_ms);

    for (i = 0U; i < config.launch_ramp_ms + 40U; ++i)
    {
        step_ms(1U, true);
        check_forward();
        if (driven() && first_drive == 0.0f)
        {
            first_drive = wheel[0];
        }
        if (wheel[0] > peak_drive)
        {
            peak_drive = wheel[0];
        }
    }
    CHECK(first_drive > 0.0f && first_drive < peak_drive);

    /* 178 to -176 degrees is a 6 degree leftward heading error. */
    imu.yaw = -176.0f;
    for (i = 0; i < 80U; ++i)
    {
        step_ms(1U, true);
        check_forward();
    }
    CHECK(driven() && wheel[0] + wheel[2] < 0.0f);
}

typedef struct
{
    float ramp;
    float leave;
    float leg1;
    float end_leg1;
} EdgeDrive;

static EdgeDrive sample_edge_drive(Stage1_Zone_t zone, const Stage1_Config_t *config,
                                  uint32_t expected_leg1_ms)
{
    EdgeDrive result;
    uint32_t leg1_start;

    init_at(0U, 0.0f, config);
    select_zone(zone);
    arm();
    wait_for_state(STAGE1_STATE_LEAVE_START, 600U);
    step_ms(config->launch_ramp_ms / 2U, true);
    result.ramp = wheel[0] + wheel[2];
    step_ms(config->launch_ramp_ms, true);
    check_forward();
    result.leave = wheel[0] + wheel[2];
    wait_for_state(STAGE1_STATE_CRUISE_LEG1, 1000U);
    leg1_start = tick;
    step_ms(80U, true);
    result.leg1 = wheel[0] + wheel[2];
    step_ms(expected_leg1_ms - 120U, true);
    CHECK(Stage1_GetState() == STAGE1_STATE_CRUISE_LEG1);
    check_forward();
    result.end_leg1 = wheel[0] + wheel[2];
    wait_for_state(STAGE1_STATE_TURN_TO_TARGET, 40U + STAGE1_CTRL_PERIOD_MS);
    CHECK(tick - leg1_start >= expected_leg1_ms);
    CHECK(tick - leg1_start < expected_leg1_ms + STAGE1_CTRL_PERIOD_MS);
    return result;
}

static void test_first_straight_inward_bias(void)
{
    static const float direction[] = {1.0f, -1.0f, -1.0f, 1.0f};
    Stage1_Config_t config;
    Stage1_Config_t neutral;
    EdgeDrive baseline;
    char zone3_boot_parameter[32];
    unsigned zone;

    Stage1_LoadDefaultConfig(&config);
    config.turn_first = false;
    CHECK(config.edge_inward_deg == 2.5f);
    CHECK(config.right_fwd_trim_pwm == -1500.0f);
    CHECK(config.leg1_ms == 450U);
    CHECK(config.zone3_leg1_ms == STAGE1_ZONE3_LEG1_MS);
    CHECK(config.zone3_leg1_ms > config.leg1_ms);
    /* Isolate the bias schedule from the straight controller's integral. */
    config.yaw_ki = 0.0f;
    neutral = config;
    neutral.edge_inward_deg = 0.0f;
    baseline = sample_edge_drive(STAGE1_ZONE_1, &neutral, neutral.leg1_ms);
    CHECK(baseline.leave == config.right_fwd_trim_pwm);
    CHECK(baseline.leg1 == config.right_fwd_trim_pwm);
    (void)zone3_boot_parameter;
    CHECK(strstr(serial_output, "v=ref8b") != NULL);

    for (zone = 1U; zone <= 4U; ++zone)
    {
        const uint32_t leg1_ms = zone == STAGE1_ZONE_3 ? config.zone3_leg1_ms : config.leg1_ms;
        const EdgeDrive drive = sample_edge_drive((Stage1_Zone_t)zone, &config, leg1_ms);
        const float sign = direction[zone - 1U];
        const float ramp_bias = sign * (drive.ramp - baseline.ramp);
        const float leave_bias = sign * (drive.leave - baseline.leave);
        const float leg1_bias = sign * (drive.leg1 - baseline.leg1);
        const float ending_bias = sign * (drive.end_leg1 - baseline.end_leg1);

        CHECK(ramp_bias > 0.0f && ramp_bias < leave_bias);
        CHECK(leg1_bias > 0.0f && ending_bias >= 0.0f && ending_bias < leg1_bias);
    }

    /* A caller's explicit shared timing or zero override uses the shared timing. */
    neutral.leg1_ms = 320U;
    (void)sample_edge_drive(STAGE1_ZONE_3, &neutral, neutral.leg1_ms);
    neutral.leg1_ms = config.leg1_ms;
    neutral.zone3_leg1_ms = 0U;
    (void)sample_edge_drive(STAGE1_ZONE_3, &neutral, neutral.leg1_ms);
}

static void test_emergency_stop(void)
{
    init_at(0U, 0.0f, NULL);
    arm();
    k2 = true;
    step_ms(1U, true);
    CHECK(Stage1_GetState() == STAGE1_STATE_FAULT_STOP);
    CHECK(Stage1_GetFault() == STAGE1_FAULT_MANUAL_STOP && !driven());

    init_at(0U, 0.0f, NULL);
    arm();
    wait_for_state(STAGE1_STATE_TURN_TO_TARGET, 600U);
    step_ms(220U, true);
    CHECK(driven());

    serial.ISR = 0U; /* A busy debug UART must never delay emergency stop. */
    k2 = true;
    step_ms(1U, true);
    CHECK(Stage1_GetState() == STAGE1_STATE_FAULT_STOP);
    CHECK(Stage1_GetFault() == STAGE1_FAULT_MANUAL_STOP);
    CHECK(!driven());
    k2 = false;
    k1 = true;
    step_ms(1000U, true);
    CHECK(Stage1_GetState() == STAGE1_STATE_FAULT_STOP && !driven());
}

static void test_imu_faults(void)
{
    Stage1_Config_t config;

    Stage1_LoadDefaultConfig(&config);
    init_at(0U, 0.0f, &config);
    arm();
    wait_for_state(STAGE1_STATE_TURN_TO_TARGET, 600U);
    step_ms(220U, true);
    CHECK(driven());
    /* A cached IMU snapshot stays readable after frames stop arriving. */
    step_ms(config.imu_stale_ms + 20U, false);
    CHECK(Stage1_GetState() == STAGE1_STATE_FAULT_STOP);
    CHECK(Stage1_GetFault() == STAGE1_FAULT_IMU_STALE && !driven());

    init_at(0U, 0.0f, &config);
    arm();
    wait_for_state(STAGE1_STATE_TURN_TO_TARGET, 600U);
    step_ms(220U, true);
    imu.pitch = config.tilt_limit_deg + 1.0f;
    step_ms(20U, true);
    CHECK(Stage1_GetState() == STAGE1_STATE_FAULT_STOP);
    CHECK(Stage1_GetFault() == STAGE1_FAULT_TILT && !driven());
}

static void test_imu_recovery_observed_after_fault(void)
{
    init_at(0U, 0.0f, NULL);
    arm();
    wait_for_state(STAGE1_STATE_TURN_TO_TARGET, 600U);
    step_ms(220U, true);
    step_ms(STAGE1_IMU_STALE_MS + 20U, false);
    CHECK(Stage1_GetFault() == STAGE1_FAULT_IMU_STALE && !driven());

    /* Recovery is visible in telemetry while the fault remains latched. */
    imu.frame_count = 12345U;
    imu_diagnostics.rx_bytes = 54321U;
    imu_diagnostics.checksum_errors = 7U;
    imu_diagnostics.ore_errors = 2U;
    imu_diagnostics.fe_errors = 3U;
    imu_diagnostics.ne_errors = 4U;
    imu_diagnostics.pe_errors = 5U;
    imu_diagnostics.rearm_errors = 6U;
    k1 = true;
    step_ms(2200U, false);
    CHECK(strstr(serial_output, "frm=12345") != NULL);
    CHECK(strstr(serial_output, "rx=54321 frm=12345 bad=7 ore=2 fe=3 ne=4 pe=5 arm=6") != NULL);
    CHECK(Stage1_GetState() == STAGE1_STATE_FAULT_STOP);
    CHECK(Stage1_GetFault() == STAGE1_FAULT_IMU_STALE && !driven());
}

static void test_initialization_failures(void)
{
    Stage1_Config_t config;

    init_at(0U, 0.0f, NULL);
    symmetric_enable_status = HAL_ERROR;
    Stage1_Init(NULL);
    CHECK(Stage1_GetState() == STAGE1_STATE_FAULT_STOP);
    CHECK(Stage1_GetFault() == STAGE1_FAULT_MOTOR_INIT && !driven());

    Stage1_LoadDefaultConfig(&config);
    config.max_pwm = NAN;
    symmetric_enable_status = HAL_OK;
    Stage1_Init(&config);
    CHECK(Stage1_GetState() == STAGE1_STATE_FAULT_STOP);
    CHECK(Stage1_GetFault() == STAGE1_FAULT_BAD_CONFIG && !driven());
}

static float wrap_angle(float heading)
{
    if (heading > 180.0f)
    {
        return heading - 360.0f;
    }
    if (heading < -180.0f)
    {
        return heading + 360.0f;
    }
    return heading;
}

static void start_turn(Stage1_Zone_t zone, float start_yaw, int direction)
{
    unsigned elapsed;

    init_at(0U, start_yaw, NULL);
    select_zone(zone);
    arm();
    wait_for_state(STAGE1_STATE_TURN_TO_TARGET, 600U);
    for (elapsed = 0U; !driven(); ++elapsed)
    {
        CHECK(elapsed < 400U && Stage1_GetState() == STAGE1_STATE_TURN_TO_TARGET);
        step_ms(1U, true);
    }
    check_turn_direction(direction);
}

static unsigned advance_turn(float start_yaw, int direction, unsigned degrees)
{
    unsigned angle;
    unsigned ms;
    unsigned first_brake_angle = 0U;
    const unsigned start_brakes = brake_entries;

    for (angle = 1U; angle <= degrees; ++angle)
    {
        imu.yaw = wrap_angle(start_yaw + (float)direction * (float)angle);
        for (ms = 0U; ms < 10U; ++ms)
        {
            step_ms(1U, true);
            check_turn_direction(direction);
        }
        if (brake_entries > start_brakes && first_brake_angle == 0U)
        {
            first_brake_angle = angle;
        }
    }
    return first_brake_angle;
}

static void test_four_routes(void)
{
    static const int directions[] = { 1, -1, -1, 1 };
    Stage1_Config_t config;
    unsigned zone;

    Stage1_LoadDefaultConfig(&config);
    for (zone = 1U; zone <= 4U; ++zone)
    {
        const int direction = directions[zone - 1U];
        const float start_yaw = (float)direction * 178.0f;
        unsigned first_brake_angle;
        unsigned elapsed;

        start_turn((Stage1_Zone_t)zone, start_yaw, direction);
        first_brake_angle = advance_turn(start_yaw, direction, 45U);
        CHECK(first_brake_angle > 0U && (float)first_brake_angle < 45.0f - STAGE1_TURN_TOL_DEG);
        CHECK(Stage1_GetState() == STAGE1_STATE_TURN_TO_TARGET);
        CHECK(!driven());
        wait_for_state(STAGE1_STATE_LEAVE_START, 700U);
        step_ms(config.launch_ramp_ms + 100U, true);
        CHECK(fabsf(wheel[0] + wheel[2] - config.right_fwd_trim_pwm) < 50.0f);
        for (elapsed = 0U; Stage1_GetState() != STAGE1_STATE_CRUISE_LEG2; ++elapsed)
        {
            CHECK(elapsed < 900U && Stage1_GetState() == STAGE1_STATE_LEAVE_START);
            step_ms(1U, true);
            check_forward();
        }
        for (elapsed = 0U; Stage1_GetState() != STAGE1_STATE_ARRIVED_STOP; ++elapsed)
        {
            CHECK(elapsed < 1100U && Stage1_GetState() == STAGE1_STATE_CRUISE_LEG2);
            step_ms(1U, true);
            check_forward();
        }
        CHECK(Stage1_GetFault() == STAGE1_FAULT_NONE && !driven());
        k1 = true;
        step_ms(1000U, true);
        CHECK(Stage1_GetState() == STAGE1_STATE_ARRIVED_STOP && !driven());
    }
}

static void test_turn_overshoot_and_stall(void)
{
    unsigned elapsed;
    unsigned recovery_drive_ms = 0U;

    start_turn(STAGE1_ZONE_2, 0.0f, -1);
    (void)advance_turn(0.0f, -1, 70U);
    CHECK(Stage1_GetState() != STAGE1_STATE_LEAVE_START);
    for (elapsed = 0U; elapsed < 600U && Stage1_GetState() != STAGE1_STATE_FAULT_STOP; ++elapsed)
    {
        step_ms(1U, true);
        check_turn_direction(-1);
    }
    CHECK(Stage1_GetState() == STAGE1_STATE_FAULT_STOP);
    CHECK(Stage1_GetFault() == STAGE1_FAULT_TURN_OVERSHOOT && !driven());

    start_turn(STAGE1_ZONE_2, 0.0f, -1);
    for (elapsed = 0U; elapsed < 2500U && Stage1_GetState() != STAGE1_STATE_FAULT_STOP; ++elapsed)
    {
        step_ms(1U, true);
        check_turn_direction(-1);
        if (fabsf(wheel[2]) > STAGE1_TURN_PWM)
        {
            ++recovery_drive_ms;
        }
    }
    CHECK(Stage1_GetState() == STAGE1_STATE_FAULT_STOP);
    CHECK(Stage1_GetFault() == STAGE1_FAULT_TURN_STALL && !driven());
    CHECK(recovery_drive_ms > 0U && recovery_drive_ms <= 160U);
}

static void push_vision(uint8_t flags, uint16_t width_px, uint16_t ybot_px, int16_t cx_err_px)
{
    vision_available = true;
    vision_obs.seq = (uint8_t)(vision_obs.seq + 1U);
    vision_obs.flags = flags;
    vision_obs.width_px = width_px;
    vision_obs.ybot_px = ybot_px;
    vision_obs.cx_err_px = cx_err_px;
    ++vision_obs.frame_count;
    vision_diagnostics.rx_bytes += STAGE1_VISION_FRAME_SIZE;
    vision_diagnostics.frame_count = vision_obs.frame_count;
    vision_diagnostics.last_byte_ms = tick;
    vision_diagnostics.last_frame_ms = tick;
}

static void test_vision_turn_trigger(void)
{
    Stage1_Config_t config;
    uint32_t leg2_start;
    float steer_right_diff;
    float steer_left_diff;
    unsigned i;

    /* 1. Diagonal mode: visual steering + visual stop after min_leg1_ms and 3 frames. */
    Stage1_LoadDefaultConfig(&config);
    config.right_fwd_trim_pwm = 0.0f;
    config.yaw_ki = 0.0f;
    init_at(0U, 0.0f, &config);
    select_zone(STAGE1_ZONE_2);
    push_vision(STAGE1_VISION_FLAG_VALID, 180U, 300U, 100);
    step_ms(1050U, true);
    CHECK(strstr(serial_output, "[S1] VIS ") != NULL);
    CHECK(strstr(serial_output, "w=180 yb=300") != NULL);

    arm();
    wait_for_state(STAGE1_STATE_TURN_TO_TARGET, 600U);
    while (!driven()) step_ms(1U, true);
    (void)advance_turn(0.0f, -1, 45U);
    wait_for_state(STAGE1_STATE_LEAVE_START, 700U);
    for (i = 0U; i < 45U && Stage1_GetState() == STAGE1_STATE_LEAVE_START; ++i)
    {
        push_vision(STAGE1_VISION_FLAG_VALID, 220U, 320U, 0);
        step_ms(20U, true);
    }
    wait_for_state(STAGE1_STATE_CRUISE_LEG2, 100U);
    leg2_start = tick;

    /* Early qualifying frames before vision_min_leg1_ms must NOT stop yet. */
    for (i = 0U; i < 4U; ++i)
    {
        push_vision(STAGE1_VISION_FLAG_VALID | STAGE1_VISION_FLAG_TURN_READY, 320U, 490U, 150);
        step_ms(20U, true);
    }
    CHECK(Stage1_GetState() == STAGE1_STATE_CRUISE_LEG2);
    /* Target to image right (cx_err=+150) steers right -> wheel[0]+wheel[2] < 0. */
    steer_right_diff = wheel[0] + wheel[2];
    CHECK(steer_right_diff < 0.0f);

    /* Non-qualifying frames with target to image left (cx_err=-150) steer left -> > 0. */
    for (i = 0U; i < 8U; ++i)
    {
        push_vision(STAGE1_VISION_FLAG_VALID, 240U, 380U, -150);
        step_ms(20U, true);
    }
    steer_left_diff = wheel[0] + wheel[2];
    CHECK(steer_left_diff > 0.0f);
    CHECK(Stage1_GetState() == STAGE1_STATE_CRUISE_LEG2);
    CHECK(tick - leg2_start >= config.vision_min_leg1_ms);

    /* 2 qualifying frames are NOT enough when vision_consec_frames == 3. */
    push_vision(STAGE1_VISION_FLAG_VALID, 300U, 465U, 0);
    step_ms(20U, true);
    push_vision(STAGE1_VISION_FLAG_VALID, 310U, 470U, 0);
    step_ms(20U, true);
    CHECK(Stage1_GetState() == STAGE1_STATE_CRUISE_LEG2);

    /* 3rd consecutive qualifying frame stops cleanly in front of center materials! */
    push_vision(STAGE1_VISION_FLAG_VALID, 320U, 475U, 0);
    step_ms(25U, true);
    CHECK(Stage1_GetState() == STAGE1_STATE_ARRIVED_STOP);
    CHECK(Stage1_GetFault() == STAGE1_FAULT_NONE && !driven());

    /* 2. Active vision stream with no stop trigger caps at vision_max_leg1_ms (1600 ms). */
    init_at(0U, 0.0f, &config);
    select_zone(STAGE1_ZONE_2);
    arm();
    wait_for_state(STAGE1_STATE_TURN_TO_TARGET, 600U);
    while (!driven()) step_ms(1U, true);
    (void)advance_turn(0.0f, -1, 45U);
    wait_for_state(STAGE1_STATE_CRUISE_LEG2, 1600U);
    leg2_start = tick;
    while (Stage1_GetState() == STAGE1_STATE_CRUISE_LEG2 && (tick - leg2_start) < 2000U)
    {
        push_vision(0U, 0U, 0U, 0);
        step_ms(20U, true);
        if (Stage1_GetState() == STAGE1_STATE_CRUISE_LEG2)
        {
            check_forward();
        }
    }
    CHECK(Stage1_GetState() == STAGE1_STATE_ARRIVED_STOP);
    CHECK(tick - leg2_start >= config.vision_max_leg1_ms);
    CHECK(tick - leg2_start < config.vision_max_leg1_ms + 2U * STAGE1_CTRL_PERIOD_MS);

    /* 3. Vision stream drops mid-cruise -> falls back cleanly to ActiveLeg2Ms() (750 ms). */
    init_at(0U, 0.0f, &config);
    select_zone(STAGE1_ZONE_2);
    arm();
    wait_for_state(STAGE1_STATE_TURN_TO_TARGET, 600U);
    while (!driven()) step_ms(1U, true);
    (void)advance_turn(0.0f, -1, 45U);
    wait_for_state(STAGE1_STATE_CRUISE_LEG2, 1600U);
    leg2_start = tick;
    for (i = 0U; i < 15U; ++i)
    {
        push_vision(STAGE1_VISION_FLAG_VALID, 200U, 340U, 0);
        step_ms(20U, true);
    }
    CHECK(Stage1_GetState() == STAGE1_STATE_CRUISE_LEG2);
    wait_for_state(STAGE1_STATE_ARRIVED_STOP, 700U);
    CHECK(tick - leg2_start >= config.leg2_ms);
    CHECK(tick - leg2_start < config.leg2_ms + config.vision_stale_ms + 40U);
}

static void push_ctrl_cam(uint8_t mode, int16_t speed_pwm, int16_t target_yaw10,
                          uint8_t plow_deg, uint8_t cam_deg)
{
    ctrl_available = true;
    vision_ctrl.seq = (uint8_t)(vision_ctrl.seq + 1U);
    vision_ctrl.mode = mode;
    vision_ctrl.speed_pwm = speed_pwm;
    vision_ctrl.target_yaw10 = target_yaw10;
    vision_ctrl.plow_deg = plow_deg;
    vision_ctrl.cam_deg = cam_deg;
    ++vision_ctrl.frame_count;
    vision_diagnostics.rx_bytes += STAGE1_VISION_FRAME_SIZE;
    vision_diagnostics.ctrl_frame_count = vision_ctrl.frame_count;
    vision_diagnostics.last_byte_ms = tick;
    vision_diagnostics.last_ctrl_ms = tick;
}

static void push_ctrl(uint8_t mode, int16_t speed_pwm, int16_t target_yaw10, uint8_t plow_deg)
{
    push_ctrl_cam(mode, speed_pwm, target_yaw10, plow_deg, STAGE1_VISION_SERVO_KEEP);
}

static void test_stage2_pilot_and_servo(void)
{
    Stage1_Config_t config;
    unsigned i;

    Stage1_LoadDefaultConfig(&config);
    config.right_fwd_trim_pwm = 0.0f;
    config.yaw_ki = 0.0f;
    init_at(0U, 0.0f, &config);

    /* 1. WAIT_START allows SERVO_ONLY calibration while motors stay completely stopped. */
    push_ctrl(STAGE1_CTRL_MODE_SERVO_ONLY, 0, 0, 45U);
    step_ms(20U, true);
    CHECK(Stage1_GetState() == STAGE1_STATE_WAIT_START && !driven());
    CHECK(plow_calls == 1U && fabsf(last_plow_deg - 45.0f) < 0.01f);
    /* Lazy U7 camera servo stays idle while cam_deg == SERVO_KEEP (0xFF). */
    CHECK(cam_start_calls == 0U && cam_calls == 0U);
    push_ctrl_cam(STAGE1_CTRL_MODE_SERVO_ONLY, 0, 0, STAGE1_VISION_SERVO_KEEP, 88U);
    step_ms(20U, true);
    CHECK(Stage1_GetState() == STAGE1_STATE_WAIT_START && !driven());
    CHECK(cam_start_calls == 1U && cam_calls == 1U && fabsf(last_cam_deg - 88.0f) < 0.01f);
    CHECK(plow_calls == 1U && fabsf(last_plow_deg - 45.0f) < 0.01f);

    /* Complete Stage-1 to ARRIVED_STOP. */
    select_zone(STAGE1_ZONE_2);
    arm();
    wait_for_state(STAGE1_STATE_TURN_TO_TARGET, 600U);
    while (!driven()) step_ms(1U, true);
    (void)advance_turn(0.0f, -1, 45U);
    wait_for_state(STAGE1_STATE_ARRIVED_STOP, 2200U);
    CHECK(!driven());

    /* 2. Fresh DRIVE_YAW (forward) transitions ARRIVED_STOP -> STAGE2_PILOT and updates plow+cam servos. */
    push_ctrl_cam(STAGE1_CTRL_MODE_DRIVE_YAW, 9000, -450, 130U, 62U);
    step_ms(40U, true);
    CHECK(Stage1_GetState() == STAGE1_STATE_STAGE2_PILOT);
    CHECK(fabsf(last_plow_deg - 130.0f) < 0.01f);
    CHECK(cam_start_calls == 1U && cam_calls == 2U && fabsf(last_cam_deg - 62.0f) < 0.01f);
    for (i = 0U; i < 6U; ++i)
    {
        push_ctrl(STAGE1_CTRL_MODE_DRIVE_YAW, 9000, -450, STAGE1_VISION_SERVO_KEEP);
        step_ms(40U, true);
    }
    check_forward();
    CHECK(fabsf(last_plow_deg - 130.0f) < 0.01f);

    /* 3. Reverse straight (negative speed_pwm) drives all 4 wheels backward with IMU heading hold. */
    for (i = 0U; i < 6U; ++i)
    {
        push_ctrl(STAGE1_CTRL_MODE_DRIVE_YAW, -8500, -450, 60U);
        step_ms(40U, true);
    }
    CHECK(wheel[0] < 0.0f && wheel[1] < 0.0f && wheel[2] > 0.0f && wheel[3] > 0.0f);
    CHECK(fabsf(last_plow_deg - 60.0f) < 0.01f);

    /* 4. TURN_YAW turns cleanly from current -45 deg to +135 deg (180 deg U-turn). */
    push_ctrl(STAGE1_CTRL_MODE_TURN_YAW, 0, 1350, STAGE1_VISION_SERVO_KEEP);
    step_ms(220U, true);
    CHECK(Stage1_GetState() == STAGE1_STATE_STAGE2_PILOT);
    for (i = 0U; i < 45U && !driven(); ++i)
    {
        push_ctrl(STAGE1_CTRL_MODE_TURN_YAW, 0, 1350, STAGE1_VISION_SERVO_KEEP);
        step_ms(20U, true);
    }
    CHECK(driven());

    /* 5. Heartbeat timeout (>250 ms) during DRIVE_YAW automatically brakes then coasts safely. */
    push_ctrl(STAGE1_CTRL_MODE_DRIVE_YAW, 9000, -450, STAGE1_VISION_SERVO_KEEP);
    step_ms(40U, true);
    CHECK(driven());
    step_ms(260U, true);
    CHECK(Stage1_GetState() == STAGE1_STATE_STAGE2_PILOT && braking && !driven());
    step_ms(200U, true);
    CHECK(!braking && !driven());

    /* 6. K2 emergency stop during STAGE2_PILOT latches FAULT_STOP; 0x02 MUST NOT unlock it. */
    push_ctrl(STAGE1_CTRL_MODE_DRIVE_YAW, 9000, -450, 90U);
    step_ms(40U, true);
    k2 = true;
    step_ms(5U, true);
    CHECK(Stage1_GetState() == STAGE1_STATE_FAULT_STOP);
    CHECK(Stage1_GetFault() == STAGE1_FAULT_MANUAL_STOP && !driven());
    k2 = false;
    push_ctrl(STAGE1_CTRL_MODE_DRIVE_YAW, 9000, -450, 120U);
    step_ms(100U, true);
    CHECK(Stage1_GetState() == STAGE1_STATE_FAULT_STOP && !driven());
}

int main(void)
{
    test_keys_and_launch();
    test_first_straight_inward_bias();
    test_emergency_stop();
    test_imu_faults();
    test_imu_recovery_observed_after_fault();
    test_initialization_failures();
    test_four_routes();
    test_turn_overshoot_and_stall();
    test_vision_turn_trigger();
    test_stage2_pilot_and_servo();
    puts("Stage1+Stage2 host passed: keys, launch, zone timing, inward bias, tick/yaw wrap, faults, stopped IMU telemetry, all zones, overshoot, stall, vision trigger, Stage-2 pilot & U8 servo");
    return EXIT_SUCCESS;
}
