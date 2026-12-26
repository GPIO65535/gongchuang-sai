"""Self-contained 5-state Stage-2 FSM controller for gray-plow competition robot.

State flow:
  SCAN -> RAM -> APPROACH -> GRAB(SETTLE/PUSH/CHECK)
       -> DELIVER(TURN_HOME/APPROACH_ZONE/RAMP_PUSH/UNLOAD/RETREAT/VERIFY/UTURN)
       -> RECOVER(BACK/TURN)

Key hardware & competition invariants:
  - U7 camera: 105 deg (high cruise) / 160 deg (low pocket check)
  - U8 gray plow: 84 deg cruise, 63 deg full open, 75 deg ramp pre-lift, 88 deg lock/ram
  - STM32H7 v=ref8b chassis: 160ms launch accel ramp, +2.5 deg left drift compensation,
    in-place turn deadband 5~7 deg (all turn arrival tolerances >= 8.0 deg)
  - Competition rules & field-map bay positions (both red & blue alliances):
      * Must visually verify >=1 ordinary_supply (0, green) in own LEFT bay before core/casualty
      * ordinary_supply (0) & core_supply (1) -> own LEFT bay (supply zone)
      * casualty (2, orange) -> own RIGHT bay (casualty zone), single block only
      * hazard (3, light blue) -> NEVER grab or push into any safe zone; open 63 deg & RECOVER
  - Never permanently enters STOPPED during the 180s match due to retries or timeouts;
    all retry-exhausted paths recover via RECOVER -> SCAN.
  - 串口、遥测或相机短暂异常只会原地暂停（hold），恢复后自动继续，不会锁死在 STOPPED。
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime
import json
import math
from pathlib import Path
from typing import Any, Callable

from .uart_mcu import (
    CTRL_MODE_DRIVE_YAW,
    CTRL_MODE_STOP,
    CTRL_MODE_TURN_YAW,
    wrap_yaw_deg,
)
from .vision_pipeline import (
    CID_BLUE_ZONE,
    CID_CASUALTY,
    CID_CORE,
    CID_HAZARD,
    CID_ORDINARY,
    CID_RED_ZONE,
    FOCAL_PX,
    ITEM_CIDS,
    OBLIQUE_MAX_DEG,
    RIM_WIDTH_M,
    TARGET_CORE_CASUALTY_CONF,
    ZONE_CIDS,
    ZONE_WIDTH_M,
    bbox_center,
    bbox_center_distance,
    bbox_iou,
    box_gap,
    compute_home_zone_yaw,
    complete_half_zone,
    compute_safe_zone_aim_x,
    dedup_same_class_items,
    ground_point,
    half_zone_sides,
    in_closed_box,
    in_gray_pocket,
    item_in_target_bay,
    obstacle_intersects_corridor,
    safe_zone_bay_bounds,
    zone_front_line,
    zone_is_partial,
    zone_rim_y_at,
)

# --- Gray plow & camera servo angles (ONLY gray plow supported) ---
CAM_UP_DEG = 105
CAM_DOWN_DEG = 160
PLOW_OPEN_DEG = 63
PLOW_PRELIFT_DEG = 75
PLOW_CRUISE_DEG = 84
PLOW_CLOSE_DEG = 88           # Slightly lifted from 92 deg so frame grips blocks without scraping floor
PLOW_PROP_DEG = 108           # Brief downward press against floor to lift chassis when stuck

# --- Field-tuned motion & vision parameters ---
RAM_MAX = 25                  # Count ONLY completed push-through rams (keep breaking big piles!)
PILE_AREA_PX = 9000           # OpenCV pile region floor (block count is judged in vision_pipeline)
RAM_PWM = 14500               # 开局撞堆推力
RAM_CHARGE_S = 0.70           # 接近堆后继续推散的时长
MID_RAM_PWM = 13200           # Controlled mid-game scatter (separates clumps without over-scattering)
MID_RAM_CHARGE_S = 0.48
SPLIT_RAM_PWM = 12200         # 2-block clump split nudge
SPLIT_RAM_S = 0.42
SOFT_RAM_PWM = 11600
SOFT_RAM_S = 0.38             # Push-through time AFTER reaching pile (y2>=440) toward home zone
TOUCH_M = 0.14                # 地面间距 <= 0.14m 视为挤在一起的物块，需要撞散
TOUCH_BLUE_M = 0.18           # 蓝块挨着目标物块更远些也要先撞开
RAM_SPOT_M = 0.35             # 同一处撞散冷却半径
RAM_SPOT_S = 15.0             # 同一处小团块 15 秒内最多撞 1 次，大堆最多 2 次
RAM_GAP_S = 5.5               # 撞堆之间的最短间隔，期间可以直接抓块
ITEM_MEM_S = 12.0             # 轻量级目标记忆时长，减少原地空扫
ITEM_MEM_MAX_M = 1.80
DUP_SCORE = 0.50              # 低头同一物块两面双框去重门限
HOME_YAW_CLAMP_DEG = 28.0     # Reject corner departure zones (+-38..50 deg off nominal axis)

BLUE_SAFE_PX = 60             # High-cam lateral buffer around blue hazards along approach corridor
BLUE_NEAR_DIST_PX = 175.0     # Never grab a block sitting right beside a blue hazard
DRIVE_PWM = 9000
PUSH_PWM = 7200               # Gentle base scoop speed; closed-loop boosts if wheel snags on blocks
PUSH_BOOST_MAX_PWM = 3200
GRAB_PUSH_EXT_MAX_S = 2.15
APPROACH_ZONE_PWM = 8600
NEAR_ZONE_PWM = 7600
CASUALTY_NEAR_ZONE_PWM = 7200 # Gentler approach for wider 2:1 orange casualty
RAMP_PWM = 7600               # Base ramp push for supplies
CASUALTY_RAMP_PWM = 7200      # Gentler ramp push for orange casualty to avoid climbing purple lip
RAMP_BOOST_MAX_PWM = 3300     # Closed-loop adaptive boost up to ~10800 PWM ONLY when wheel stalls
RAMP_PUSH_EXT_MAX_S = 2.45
BACK_PWM = -8000              # Smooth flat-ground reverse (RAM/RECOVER/DETOUR/RETRY/CLEAR)
RETREAT_PWM = -9500           # 常规退坡减速，卡坡时再用原有加力
RETREAT_STUCK_PWM = -11500    # Boosted reverse kick ONLY if actually snagged on 20mm purple rim
PROP_BACK_PWM = -11500        # Reverse kick while plow briefly props wedged chassis up

TRACK_BONUS = 450.0           # 已锁定的目标优先：须大于混装、拥挤造成的分差，否则转向中会在两块之间来回切换
LEFT_BIAS_DEG = 2.5           # Compensates slight rightward chassis drift
STEER_GAIN_DEG_PER_PX = 0.08  # >= 0.06~0.08 deg/px visual steering gain
STEER_MAX_DEG = 14.0
AIM_YAW_DEG_PER_PX = 0.065
AIM_TURN_MIN_DEG = 8.0
AIM_TURN_MAX_DEG = 36.0
AIM_DEADBAND_COMP_DEG = 4.0
TURN_TOL_DEG = 8.0            # Must be >= 7~8 deg to exceed STM32 5~7 deg turn deadband

# 斜着推坡会让物块横向滑进另一舱，因此远处先绕到舱位正前方，坡前再检查一次航向
AXIS_MAX_DEG = 48.0
AXIS_BLIND_DEG = 40.0
AXIS_STAGING_M = 0.62         # 舱位正前方的对准点，留出灰框、转向和制动距离
AXIS_SIDE_STEP_M = 0.72       # 到门前才横移，中场沿走廊斜向归拢
AXIS_SIDE_STEP_Y2 = 415
AXIS_LATERAL_M = 0.18         # 已经进入舱位走廊，直接按画面对准
FIRST_GREEN_GUARD_M = 0.56    # 越过此距离即进入推坡前的夹带检查窗口
COMMIT_MAX_OFF_DEG = 28.0     # 推坡时允许的最大斜角，超出则退回并横移到舱位正前方
HOME_AIM_FAR_Y2 = 360         # 安全区比这更近（约 0.76m 内）时，回家航向必须基本垂直于紫边，不能再偏向它
SQUARE_MAX_OFF_DEG = 22.0     # 车身斜得超过此值，必须先转正再接近紫边
CLOSE_ENTRY_Y2 = 610          # 转正时紫边已近到这里（约 0.37m），没对准就直接退，不再往前顶
CLOSE_ENTRY_MAX_PX = 150.0
SIDE_STEP_YAW_DEG = 90.0 + TURN_TOL_DEG  # 入档时有 8° 误差也不会朝围栏开
SIDE_STEP_MAX_M = 1.35
SIDE_RIM_STOP_M = 0.56
SIDE_RIM_BACK_Y2 = 500
DETOUR_BLUE_STOP_M = 0.48     # 只因近身蓝块提前结束绕行

CAM_DOWN_Y2 = 500
RAMP_PRELIFT_Y2 = 445
RAMP_COMMIT_Y2 = 480
RAMP_COMMIT_MIN_W = 280
# 推坡按“推物块的车头离紫边还有多远”闭环，不再按固定时长（2026-12-22 20:07 实车录像：
# 固定时长与 y2>=650 提前停推都会让物块停在坡前或围栏上，围栏上每块扣 10 分）
PUSHER_M = 0.20               # 相机到车头推物面的水平距离，由录像与日志反推
PUSH_INSIDE_M = 0.105         # 车头越过围栏内沿的距离
REPUSH_EXTRA_M = 0.03         # 每补推一次再多推这么深
RAMP_MIN_STOP_S = 0.34        # 推坡至少持续这么久
RAMP_PUSH_MAX_S = 1.00        # 无卡阻正常推坡时长上限（遇卡阻由闭环自动顺延至 RAMP_PUSH_EXT_MAX_S）
REPUSH_MAX_S = 1.50           # 补推要多走一段，上限放宽
RIM_TRUST_Y2 = 690            # 前沿低于此处已出画面，改用里程推算
RIM_BLIND_M = 0.30            # 前沿刚出画面时离相机的距离
# 里程估算：由实车日志中安全区前沿的变化标定，8800 PWM 约 0.85 m/s，起步约 0.6 秒到满速
ODOM_MPS_PER_PWM = 0.85 / 8800.0
ODOM_LAG_S = 0.12
ODOM_RAMP_S = 0.50
ODOM_COAST_S = 0.06
ODOM_CAL_M = 0.15             # 直行这么远就用安全区前沿的实际变化校正一次车速（电量、地面不同车速会变）
ODOM_SCALE_RANGE = (0.6, 1.5)

UNLOAD_OPEN_S = 0.28
RETREAT_STRAIGHT_S = 1.05
RETREAT_EXTRA_S = 1.20        # 撤退后画面仍没变化时再倒这么久；合计超过 2.2s 不动才允许撑地
RETREAT_VIEW_S = 0.35         # 退完仍离得太近、安全区被画面切掉时，最多再倒这么久以便看全
RETREAT_STATIC_PX = 6         # 安全区框的上沿、下沿变化都不超过此值，视为车没有动
VERIFY_HOLD_S = 0.55          # 卸货未确认时，掉头前停车稳像看清（兼容退下紫边后的惯性停稳帧）
# 退坡刹车点要给惯性留余量：实车下发停车后还会滑 0.25~0.35m，必须停在 CONFIRM_MAX_M（0.75m）以内。
# 对准单个舱时要退到 0.69m 才能看全安全区，等看全再刹车必然滑出确认窗口，因此允许一侧被画面切掉。
VERIFY_NEAR_M = 0.40          # 前沿离相机到这么远就刹车确认（已计入画面延迟）
VERIFY_CLEAR_Y2 = 615         # 前沿低于此处说明车头还没退下紫边
RETREAT_VERIFY_MIN_S = 0.38
RETREAT_COAST_S = 0.30        # 边退边刹车时，约 1 m/s 滑停要 0.5~0.7s，停稳后还要留出看清的时间
UTURN_CLEAR_M = 0.50          # 倒车途中已确认入舱时，退到这么远再掉头，灰框扫不到紫边
REVISIT_STOP_M = 0.62         # 首绿没看清时回到安全区前复查，停在这么远处
REVISIT_HOLD_S = 0.80
REVISIT_WAIT_S = 20.0         # 首绿未确认后这么久仍没送成新的，就回去复查
REPUSH_LIMIT = 2              # 物块停在坡前或围栏上时，最多就地补推几次
REPUSH_MAX_ANGLE_DEG = 14.0
REPUSH_HAZARD_M = 0.20        # 补推路线旁边这么近有蓝块就放弃
RECOVER_BACK_S = 0.55
RAM_BACK_S = 0.55
PROP_PUSH_S = 0.26            # Brief plow-down prop to lift genuinely wedged chassis
PROP_BACK_S = 0.24            # Reverse kick while propped before snapping plow back to 63 deg
STUCK_TURN_STALL_S = 2.20     # 累计下发转向 >=2.2s 而航向变化 <3 度，才算真正卡死
STUCK_TURN_MIN_ERR_DEG = 20.0
TURN_REARM_S = 1.0            # MCU 转向失败后会锁存；航向停滞这么久就微调目标角，让它重新发力
TURN_REARM_NUDGE_DEG = 3.0    # 固件要求目标角变化 >2 度才会重新开始转向
CAM_SETTLE_S = 0.25           # U7 换位期间的画面不可信，丢弃这段时间内拍到的帧
SWEEP_STEP_DEG = 50.0         # 画面视野约 83 度，每步转 50 度仍有重叠
SWEEP_TURN_S = 1.25
SWEEPS_BEFORE_MOVE = 7        # 7 步约一满圈，不再多转空圈，直接换位再找
RAM_BLOCK_S = 3.0             # 撞堆被安全区保护拦下后，这段时间内不再撞同一方位，先抓零散块
RAM_BLOCK_DEG = 20.0
HOME_YAW_HOLD_DEG = 6.0       # 回家转向中目标变化不超过此值就不更新；固件每次改目标都会重新刹车起转
ZONE_ANCHOR_MAX_S = 12.0      # 用里程推算的安全区位置判断半个框是左舱还是右舱，超时或走太远作废
ZONE_ANCHOR_MAX_M = 2.5
ZONE_SURE_S = 6.0
ZONE_ANCHOR_TOL_M = 0.15      # 左右两种解释相差 0.33m，偏差小于此值才采信
YAW_JUMP_DEG = 4.0            # 相邻两次航向差超过此值说明正在快转，画面与航向对不齐
CLOSE_ZONE_Y2 = 690           # 安全区下沿到这里，说明车已贴着紫边
CLOSE_ZONE_MEMORY_S = 4.0
RELOCATE_S = 0.55
RELOCATE_PWM = 7800
ILLEGAL_BEFORE_MOVE = 2       # 连续这么多次因混装退出，就换个位置和角度再抓
LOSS_WINDOW_S = 6.0           # 同一方位在此时间内两次锁定后又丢失，就暂时跳过
LOSS_AVOID_S = 8.0
LOSS_BEARING_DEG = 12.0
INTERRUPT_GAP_S = 1.0         # 两帧间隔超过此值时 MCU 早已自动刹停，按中断恢复处理
STUCK_BACKOFF_S = 1.5         # 撑地冷却期内仍转不动时，累计这么久就开框倒车脱困（不下压）
FRAME_TIP_M = 0.46            # 紫边比这更远时，灰框离它还有富余，可以停下来低头检查或绕行
FRAME_OVER_RIM_M = 0.34       # 灰框尖离相机约 0.32m（CAD）；紫边近到这里，框才真的压在紫边上方
FRAME_OVER_RIM_FRESH_S = 0.45
LOAD_CLOSE_S = 0.15           # 重试倒车前等框落到位，否则会把物块留在原地
LOAD_CHECK_S = 0.90
LOAD_EMPTY_FRAMES = 6
FRONT_HALF_M = 0.15           # 灰框前方会被顶着走的半宽
CARRY_GREEN_MIN_Y2 = 635     # 高位画面中灰框内绿块的近底包络
CARRY_GREEN_X = (280.0, 1000.0)
HAZARD_NEAR_M = 0.50          # 运送途中蓝块离得这么近，上坡前必须低头检查车旁
HAZARD_SIDE_M = 0.165         # 蓝块近边横向离车中线小于此值才会挡住车轮/灰框（避免 20cm 外侧误拦）
HAZARD_BESIDE_M = 0.20        # 近边在此范围内的蓝块，上坡前要低头看一眼；横移时中心在此之外的不算挡路
SIDE_CHECK_MAX_M = 0.85       # 紫边近到这里算到了安全区门口
SIDE_CHECK_GAP_S = 4.0        # 刚低头看过、车又没挪出 SIDE_CHECK_GAP_M，就不重复低头
SIDE_CHECK_GAP_M = 0.35
HAZARD_MEMORY_S = 4.0
TURN_CENTER_M = 0.13          # 转动中心在相机后方
SWEEP_RADIUS_M = 0.60         # 原地转向时灰框扫过的半径
SWEEP_PAD_DEG = 18.0
CLEAR_S = 0.55                # 转向会扫到蓝块时，先前进或后退这么久让开
BAY_BLOCK_S = 8.0             # 舱门口被蓝块堵住后，这段时间内先送另一个舱的物块
PROP_COOLDOWN_S = 8.0         # Long cooldown so plow prop NEVER fires repeatedly


@dataclass(frozen=True)
class ControlCommand:
    """Single Stage-2 command emitted each vision frame."""

    mode: int
    speed_pwm: int
    target_yaw_deg: float
    plow_deg: int
    cam_deg: int = CAM_UP_DEG


def _cx(d: dict) -> float:
    return bbox_center(d)[0]


def _aim_turn_delta(cx_err_px: float, *, comp_deg: float = 0.0) -> float:
    """Convert horizontal image error (px) to in-place turn delta (+yaw = left)."""
    err = float(cx_err_px)
    if abs(err) < 1e-3:
        return 0.0
    mag = max(AIM_TURN_MIN_DEG, min(AIM_TURN_MAX_DEG, abs(err) * AIM_YAW_DEG_PER_PX))
    mag = min(38.0, mag + float(comp_deg))
    return mag if err < 0.0 else -mag


def _steer_heading(mcu_yaw_deg: float, target_x: float) -> float:
    delta = max(-STEER_MAX_DEG, min(STEER_MAX_DEG, LEFT_BIAS_DEG - STEER_GAIN_DEG_PER_PX * (target_x - 640.0)))
    return wrap_yaw_deg(mcu_yaw_deg + delta)


def _in_any_zone(d: dict, dets: list[dict]) -> bool:
    dx = _cx(d)
    dy2 = int(d["y2"])
    for z in dets:
        if int(z["cid"]) not in ZONE_CIDS:
            continue
        x1, x2 = float(z["x1"]) - 25.0, float(z["x2"]) + 25.0
        y_hi = 720.0 if int(z["y2"]) >= 650 else float(z["y2"]) + 10.0
        if x1 <= dx <= x2 and float(z["y1"]) - 10.0 <= dy2 <= y_hi:
            return True
    return False


def _near_blue_corridor(d: dict, dets: list[dict]) -> bool:
    d_pt = ground_point(_cx(d), float(d["y2"]))
    slope = d_pt[1] / max(0.15, d_pt[0])
    for b in dets:
        if int(b["cid"]) != CID_HAZARD or float(b.get("score") or 1.0) < 0.30:
            continue
        if obstacle_intersects_corridor(d, b, target_margin_px=BLUE_SAFE_PX):
            return True
        b_pt = ground_point(_cx(b), float(b["y2"]))
        # 灰框半宽 0.15m：紧贴目标 <=0.165m 或落在前推射线上（含目标后方 0.24m 兜块冲程）才会被一并铲入
        if math.hypot(b_pt[0] - d_pt[0], b_pt[1] - d_pt[1]) <= 0.165:
            return True
        if -0.05 <= b_pt[0] - d_pt[0] <= 0.24 and abs(b_pt[1] - slope * b_pt[0]) <= 0.155:
            return True
    return False


def _hazard_blocks_approach(target: dict | None, dets: list[dict], *, turning_in_place: bool) -> bool:
    """APPROACH 阶段的轨迹级蓝块避碰：原地转向时不因侧前方远蓝块盲退，直行时只拦目标航迹内的近蓝块。"""
    if turning_in_place:
        for b in dets:
            if int(b["cid"]) != CID_HAZARD or float(b.get("score") or 1.0) < 0.35 or int(b["y2"]) < 560:
                continue
            near_edge = min(max(640.0, float(b["x1"])), float(b["x2"]))
            pt = ground_point(near_edge, float(b["y2"]))
            if pt[0] <= 0.28 and abs(pt[1]) <= 0.15:
                return True
        return False

    if target is None:
        return _hazard_blocks_delivery(dets, close_only=True)
    d_pt = ground_point(_cx(target), float(target["y2"]))
    slope = d_pt[1] / max(0.18, d_pt[0])
    for b in dets:
        if int(b["cid"]) != CID_HAZARD or float(b.get("score") or 1.0) < 0.35 or int(b["y2"]) < 460:
            continue
        b_pt = ground_point(_cx(b), float(b["y2"]))
        if b_pt[0] > min(0.55, d_pt[0] + 0.06):
            continue
        if abs(b_pt[1] - slope * b_pt[0]) <= 0.175:
            return True
    return False


def _hazard_blocks_delivery(
    dets: list[dict],
    *,
    home_zone: dict | None = None,
    off_axis_deg: float = 0.0,
    close_only: bool = False,
    max_center_m: float | None = None,
    max_forward_m: float | None = None,
    lateral_slope: float = 0.0,
) -> bool:
    """Return True if a light-blue hazard sits directly in our forward delivery path.

    只忽略完全落在蓝色安全区内部的框（多为区内蓝色底面的误检）以及位于己方安全区前沿之后的蓝块；
    按地面横向距离判断，避免把侧边车轮轨迹以外的蓝块误判成挡路导致在门口放弃推坡。
    max_center_m：近处检测框偏宽，近边会显得太靠里；给出时，中心横向超过此值的蓝块也不算挡路。
    """
    blue_zones = [d for d in dets if int(d["cid"]) == CID_BLUE_ZONE]
    rim_dist = None
    if home_zone is not None and int(home_zone["y2"]) < 680:
        rim_y = zone_rim_y_at(home_zone, 640.0, off_axis_deg)
        rim_dist = ground_point(640.0, rim_y)[0]
    min_y2 = 460 if close_only else 360
    max_fwd = 0.55 if close_only else 1.05
    if max_forward_m is not None:
        max_fwd = min(max_fwd, max_forward_m)
    route_shift_px = FOCAL_PX * lateral_slope
    route_x = 640.0 + route_shift_px
    for d in dets:
        if int(d["cid"]) != CID_HAZARD:
            continue
        if float(d.get("score") or 1.0) < 0.35:
            continue
        if int(d["y2"]) < min_y2:
            continue
        near_edge = min(max(route_x, float(d["x1"])), float(d["x2"]))
        forward, lateral = ground_point(near_edge - route_shift_px, float(d["y2"]))
        if forward > max_fwd or abs(lateral) > HAZARD_SIDE_M:
            continue
        if max_center_m is not None and abs(ground_point(_cx(d) - route_shift_px, float(d["y2"]))[1]) > max_center_m:
            continue
        if rim_dist is not None and forward > rim_dist + 0.15:
            continue
        hx, hy = bbox_center(d)
        inside_blue_zone = any(
            float(bz.get("visible_x", (bz["x1"], 0))[0]) <= hx <= float(bz.get("visible_x", (0, bz["x2"]))[1])
            and float(bz["y1"]) <= hy
            and float(d["y2"]) <= float(bz["y2"])
            for bz in blue_zones
        )
        if not inside_blue_zone:
            return True
    return False


def _in_grab_path(target: dict, other: dict) -> bool:
    if obstacle_intersects_corridor(target, other, target_margin_px=30):
        return True
    forward, lateral = ground_point(_cx(target), float(target["y2"]))
    distance, offset = ground_point(_cx(other), float(other["y2"]))
    slope = lateral / max(0.15, forward)
    return 0.0 <= distance - forward <= 0.24 and abs(offset - slope * distance) <= FRONT_HALF_M


def _green_directly_ahead(target: dict, dets: list[dict]) -> bool:
    forward, lateral = ground_point(_cx(target), float(target["y2"]))
    slope = lateral / max(0.15, forward)
    for other in dets:
        if other is target or int(other["cid"]) != CID_ORDINARY:
            continue
        distance, offset = ground_point(_cx(other), float(other["y2"]))
        if forward - distance > 0.03 and abs(offset - slope * distance) <= 0.08:
            return True
    return False


def _first_green_mixed_path(target: dict, dets: list[dict], *, separate_only: bool = False) -> bool:
    return any(
        int(o["cid"]) in (CID_CORE, CID_CASUALTY) and _in_grab_path(target, o)
        and (not separate_only or bbox_iou(target, o) < 0.65 or abs(float(target["y2"]) - float(o["y2"])) > 12.0)
        for o in dets
    )


def choose_target(
    dets: list[dict],
    need_first_green: bool,
    current: dict | None = None,
    skip: Callable[[dict], bool] | None = None,
) -> dict | None:
    """Select best grab target: strongly prefer isolated single blocks for one-by-one transport."""
    allowed = (CID_ORDINARY,) if need_first_green else (CID_ORDINARY, CID_CORE, CID_CASUALTY)

    pts_cache: dict[int, tuple[float, float]] = {
        id(o): ground_point(_cx(o), float(o["y2"]))
        for o in dets
        if int(o["cid"]) in ITEM_CIDS
    }

    def _mix_blocked(d: dict) -> bool:
        if need_first_green:
            return _first_green_mixed_path(d, dets)
        mates = () if int(d["cid"]) == CID_CASUALTY else (CID_ORDINARY, CID_CORE)
        return any(
            o is not d and int(o["cid"]) in (CID_ORDINARY, CID_CORE, CID_CASUALTY)
            and int(o["cid"]) not in mates and _in_grab_path(d, o) for o in dets
        )

    def _tracked(d: dict) -> bool:
        return (
            current is not None
            and int(current["cid"]) == int(d["cid"])
            and bbox_center_distance(current, d) < 180.0
        )

    def _rank(d: dict) -> float:
        center_err = abs(_cx(d) - 640.0)
        # 边缘绿块可以让位给高分块，已锁定的黑块沿用完整跟踪权重。
        edge_penalty = center_err > 260.0 and int(d["cid"]) != CID_CORE
        track_gain = TRACK_BONUS * (0.45 if edge_penalty else 1.0) if _tracked(d) else 0.0
        dp = pts_cache[id(d)]
        neighbors = [
            (int(o["cid"]), math.hypot(dp[0] - pts_cache[id(o)][0], dp[1] - pts_cache[id(o)][1]))
            for o in dets if o is not d and int(o["cid"]) in ITEM_CIDS
        ]
        nd_m = min((distance for _, distance in neighbors), default=9.9)
        crowded = nd_m <= TOUCH_M
        isolated_bonus = 110.0 if nd_m >= 0.19 else 0.0
        green_penalty = 0.0
        if need_first_green:
            green_penalty = 150.0 * sum(cid == CID_ORDINARY and distance <= FRONT_HALF_M for cid, distance in neighbors)
            if _green_directly_ahead(d, dets):
                green_penalty += TRACK_BONUS + 100.0
        # 规则分值：绿 5、黑 10、橙 15；单趟往返均需 15~20s，首绿解锁后显著优先高分橙/黑块
        bonus = {CID_ORDINARY: 0.0, CID_CORE: 340.0}.get(int(d["cid"]), 450.0)
        return (
            float(d["y2"])
            - 0.35 * center_err
            + bonus
            + isolated_bonus
            + track_gain
            - (500.0 if crowded else 0.0)
            - (420.0 if _mix_blocked(d) else 0.0)
            - green_penalty
        )

    candidates = [
        d
        for d in dets
        if int(d["cid"]) in allowed
        and 60.0 <= _cx(d) <= 1220.0
        and (
            int(d["y2"]) < 630
            or abs(_cx(d) - 640.0) <= 460.0
            or (
                current is not None
                and int(current["cid"]) == int(d["cid"])
                and abs(_cx(current) - _cx(d)) <= 480.0
            )
        )
        and not _in_any_zone(d, dets)
        and not _near_blue_corridor(d, dets)
        and not (skip is not None and skip(d))
        # APPROACH stops on a tracked or ambiguous overlapping detection before sending any drive command.
        and (not need_first_green or _tracked(d) or not _first_green_mixed_path(d, dets, separate_only=True))
    ]
    return max(candidates, key=_rank, default=None)


def legal_load(cids: list[int], need_first_green: bool, *, max_items: int = 2) -> int | None:
    """Evaluate competition cargo legality for items inside the gray plow pocket.

    硬规：首次送绿必须且只能送 1 个绿块（多带即违规终止本轮）；首绿确认后同舱物资最多 2 块，伤员必须单块。
    """
    limit = 1 if need_first_green else max_items
    if not (1 <= len(cids) <= limit):
        return None
    cid_set = set(int(c) for c in cids)
    allowed = {CID_ORDINARY} if need_first_green else {CID_ORDINARY, CID_CORE, CID_CASUALTY}
    if not cid_set <= allowed:
        return None
    if CID_CASUALTY in cid_set:
        return CID_CASUALTY if len(cids) == 1 else None
    return min(cid_set)


def drop_duplicates(items: list[dict]) -> list[dict]:
    """去掉低头画面里同一物块左右两面检出的重复框，同时保留真正并排的两块独立物块。"""
    out: list[dict] = []
    for d in sorted(items, key=lambda x: -float(x.get("score") or 1.0)):
        dw = float(d["x2"]) - float(d["x1"])
        dup = False
        for o in out:
            if int(o["cid"]) != int(d["cid"]):
                continue
            ow = float(o["x2"]) - float(o["x1"])
            if float(d.get("score") or 1.0) < DUP_SCORE and bbox_center_distance(o, d) < 0.8 * max(ow, dw):
                dup = True
                break
            overlap_x = min(float(o["x2"]), float(d["x2"])) - max(float(o["x1"]), float(d["x1"]))
            union_w = max(float(o["x2"]), float(d["x2"])) - min(float(o["x1"]), float(d["x1"]))
            if (
                max(ow, dw) <= 275.0
                and union_w <= 430.0
                and overlap_x >= 0.20 * min(ow, dw)
                and abs(float(o["y2"]) - float(d["y2"])) <= 35.0
            ):
                dup = True
                break
        if not dup:
            out.append(d)
    return out


def detect_ram_cluster(cv_blobs: list[dict]) -> tuple[float, int] | None:
    """返回最大的 OpenCV 大堆 (cx, y2)；只看连通区域，不看 YOLO 框数，开局也一样。"""
    top = max(cv_blobs, key=lambda b: (float(b.get("pile_score", 0.0)), int(b["area"])), default=None)
    if top is None or int(top["area"]) < PILE_AREA_PX:
        return None
    return float(top["cx"]), int(top.get("y2", 360))


def detect_yolo_cluster(
    dets: list[dict],
    need_first_green: bool,
    *,
    opening_done: bool,
    skip_in_zone: Callable[[dict], bool] | None = None,
) -> tuple[float, int, bool, bool] | None:
    """按地面距离检测挤在一起的物块团（含 2~3 块紧挨、或绿块贴着蓝/橙块）。

    返回 (cx, max_y2, is_big, has_blue)；没有挤在一起的团块时返回 None。
    """
    items: list[tuple[dict, tuple[float, float]]] = []
    for d in dets:
        cid = int(d["cid"])
        if cid not in ITEM_CIDS:
            continue
        if float(d.get("score") or 1.0) < 0.30 or int(d["y2"]) < 180:
            continue
        if not (60.0 <= _cx(d) <= 1220.0) or _in_any_zone(d, dets):
            continue
        if skip_in_zone is not None and skip_in_zone(d):
            continue
        pt = ground_point(_cx(d), float(d["y2"]))
        if 0.18 <= pt[0] <= 2.10:
            items.append((d, pt))
    n = len(items)
    if n < 2:
        return None

    adj: list[list[int]] = [[] for _ in range(n)]
    for i in range(n):
        di, pi = items[i]
        ci = int(di["cid"])
        for j in range(i + 1, n):
            dj, pj = items[j]
            cj = int(dj["cid"])
            thr = TOUCH_BLUE_M if (ci == CID_HAZARD or cj == CID_HAZARD) else TOUCH_M
            close_g = math.hypot(pi[0] - pj[0], pi[1] - pj[1]) <= thr
            touch_px = box_gap(di, dj) <= 0.15 and abs(int(di["y2"]) - int(dj["y2"])) <= 80
            if close_g or touch_px:
                adj[i].append(j)
                adj[j].append(i)

    allowed = (CID_ORDINARY,) if need_first_green else (CID_ORDINARY, CID_CORE, CID_CASUALTY)
    seen = [False] * n
    best: tuple[tuple[int, int, float], tuple[float, int, bool, bool]] | None = None
    for i in range(n):
        if seen[i] or not adj[i]:
            continue
        stack = [i]
        seen[i] = True
        comp: list[int] = []
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in adj[u]:
                if not seen[v]:
                    seen[v] = True
                    stack.append(v)
        if len(comp) < 2:
            continue
        cids = [int(items[k][0]["cid"]) for k in comp]
        has_blue = CID_HAZARD in cids
        has_non_blue = any(c != CID_HAZARD for c in cids)
        has_wanted = any(c in allowed for c in cids)
        if not opening_done:
            if not (len(comp) >= 3 and has_non_blue):
                continue
        else:
            if not has_wanted:
                continue
        cx = sum(_cx(items[k][0]) for k in comp) / float(len(comp))
        max_y2 = max(int(items[k][0]["y2"]) for k in comp)
        is_big = len(comp) >= 3
        score = (1 if is_big else 0, len(comp), float(max_y2) - 0.35 * abs(cx - 640.0))
        if best is None or score > best[0]:
            best = (score, (cx, max_y2, is_big, has_blue))
    return None if best is None else best[1]


class Stage2Controller:
    """Unified 5-state Stage-2 competition controller owning SCAN/RAM/APPROACH/GRAB/DELIVER/RECOVER."""

    version = "stage2-v3"

    def __init__(self, log_dir: Path | str | None = None) -> None:
        self.log_dir = Path(log_dir).expanduser() if log_dir is not None else None
        self.log_path: str | None = None
        if self.log_dir is not None:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            self.log_path = str(self.log_dir / f"stage2_{ts}.jsonl")

        self.state = "SCAN"
        self.phase = ""
        self.reason = "init"
        self.t0 = 0.0
        self.now = 0.0
        self.frame_t = 0.0
        self.yaw = 0.0
        self.mcu_zone = 1
        self.alliance = "red"
        self.home_cid = CID_RED_ZONE
        self.opponent_cid = CID_BLUE_ZONE
        self.opponent_ahead = False

        self.dets: list[dict] = []
        self.cv_blobs: list[dict] = []
        self.target: dict | None = None
        self.carrying_cid: int | None = None
        self.carrying_cids: tuple[int, ...] = ()

        # Progress & competition rule tracking
        self.opening_done = False
        self.ram_count = 0
        self.delivered_ordinary = 0
        self.completed_cycles: dict[int, int] = {0: 0, 1: 0, 2: 0}

        # Motion & deadline tracking
        self.deadline: float | None = None
        self.expired = False
        self.heading = 0.0
        self.last_cmd = ControlCommand(CTRL_MODE_STOP, 0, 0.0, PLOW_CRUISE_DEG, CAM_UP_DEG)
        self.last_seen_t = 0.0
        self.last_frame_t = -1.0

        # Sub-phase internal state
        self.soft_ram = False
        self.ram_is_split = False
        self.ram_has_blue = False
        self.ram_through_t: float | None = None
        self.last_pile: tuple[float, int] = (640.0, 360)
        self.ram_spots: list[tuple[float, float, float, bool]] = []   # (wx, wy, t, is_big)
        self.last_ram_t = -1e9
        self.tangle_ram_ready = False
        self.turn_goal: float | None = None
        self.turn_side = False

        self.grab_ready_t = 0.0
        self.carry_t = -1e9
        self.grab_prev_cargo: int | None = None
        self.grab_invalid_hits = 0
        self._grab_push_t0 = -1.0
        self.grab_boost_pwm = 0
        self._grab_ref: tuple[float, int, int] | None = None

        # DELIVER state
        self.home_zone_yaw = 0.0
        self.commit_yaw = 0.0
        self.retreat_yaw = 0.0
        self.uturn_yaw = 0.0
        self.plow_prelifted = False
        self.near_zone_slow = False
        self.zone_aim_yaw: float | None = None
        self.zone_aim_t0 = 0.0
        self.zone_aim_axis = False
        self.zone_aim_rounds = 0
        self.no_zone_since: float | None = None
        self.zone_scan_leg = 0
        self.zone_scan_t0: float | None = None
        self.last_zone_box: dict | None = None
        self.last_zone_seen_t: float | None = None
        self.zone_jump_since: float | None = None
        self.rim_left_m = 0.0                  # 推坡时相机到紫边前沿的剩余距离
        self._last_rim_y2 = 0
        self.push_boost_pwm = 0
        self.push_stall_hits = 0
        self._push_ref: tuple[float, float, int] = (0.0, 0.0, 0)
        self.repushing = False
        self.repush_target: dict | None = None
        self.repush_count = 0
        self.green_unverified = False          # 送过绿块但没能确认，值得回去再看一眼
        self.green_unverified_t = 0.0
        self.revisiting = False
        self.mixed_hits = 0
        self.mixed_frame_t = -1e9
        self.zone_anchor: tuple[float, float, float] | None = None   # 安全区左外角的横向位置（位置, 时间, 里程）
        self.zone_full_t = -1e9                # 最近一次真正看全安全区的时间
        self.recent_zones: list[tuple[float, float, dict]] = []      # 2s 内最近看到的安全区框 (yaw, t, box)，防单帧闪烁误抓区内块
        self.home_rim_world: tuple[float, float, float, float, float] | None = None  # (along_rim, lat_l, lat_r, t, odo_path)
        self._passive_green_hits = 0
        self._passive_frame_t = -1.0
        # 里程估算（起点任意，只用于几秒内的相对位置）
        self.odo_x = self.odo_y = self.odo_path = self.v_est = 0.0
        self.odo_signed = 0.0
        self.speed_scale = 1.0
        self._cal_ref: tuple[float, float, float] | None = None      # （前沿距离, 有向里程, 航向）
        self.side_step_m = 0.0
        self.side_start_m = 0.0
        self.side_goal_lateral: float | None = None
        self.side_back_m = 0.0
        self.side_back_goal: float | None = None
        self.staging_blocked_odo: float | None = None
        self._drive_t0: float | None = None
        self._braked = False
        # 运送途中的蓝块与装载检查
        self.hazard_mem: list[tuple[float, float, float]] = []       # （x, y, 时间）
        self.hazard_close_t = -1e9
        self.load_checked_t = -1e9
        self.load_checked_odo = 0.0
        self.door_checked = False  # 本趟在安全区门口已低头确认过车旁没有蓝块
        self.load_empty_hits = 0
        self.load_invalid_hits = 0
        self.load_invalid_seen = False
        self.load_check_fresh = 0
        self.clear_moves = 0
        self.clear_pwm = 0
        self.back_from_t = 0.0
        self.back_clear_odo = 0.0  # 抬框后退时，有向里程退到此值，灰框就离开紫边了
        self.detour_sign: float | None = None  # 单趟锁定绕行方向
        self.detour_flipped = False
        self.detour_start_m = 0.0
        self._rim_t = -1e9
        self.bay_blocked: dict[bool, float] = {}                     # {是否伤员舱: 截止时间}
        self.yaw_jump_t = -1e9
        self.close_zone_t = -1e9
        self.close_backoff_done = False
        self.deliver_retries = 0
        self.deliver_detours = 0
        self.deliver_hazard_hits = 0
        self.slot_hits = 0
        self.drop_verified = False
        self._bay_hits: dict[int, int] = {}
        self.verified_cids: set[int] = set()

        # RECOVER & stuck-prop state
        self.recover_turn_away = False
        self.recover_turn_sign = 1.0
        self.roll_deg = 0.0
        self.pitch_deg = 0.0
        self._stall_yaw: float | None = None
        self._stall_s = 0.0
        self._rearm_ref: tuple[float, float, float] | None = None
        self._rearm_nudged = False
        self._retreat_first: dict | None = None
        self._retreat_last: dict | None = None
        self._retreat_extended = False
        self._retreat_view_t: float | None = None
        self._last_prop_t = -1e9
        self.prop_count = 0
        self._prop_verify_cargo: tuple[int, tuple[int, ...], float] | None = None
        self.is_mid_ram = False
        self.ram_block: tuple[float, float] | None = None  # （截止时间, 方位角）
        self.wheel_pwm: tuple[int, int] | None = None
        self.wheel_t: float | None = None

        # 搜索防空转
        self.fruitless_sweeps = 0
        self.relocate_count = 0
        self.relocate_forced = False
        self.illegal_streak = 0
        self.target_bearing = 0.0
        self._loss_log: list[tuple[float, float]] = []
        self._avoid: list[tuple[float, float]] = []
        self.item_mem: list[dict[str, Any]] = []

        # 中断暂停与相机换位
        self.hold_reason: str | None = None
        self._prev_step_t: float | None = None
        self._cam_ready_t = -1e9

        # Telemetry / event history
        self.recent_events: list[dict[str, Any]] = []
        self.last_event = ""
        self._pending_events: list[dict[str, Any]] = []
        self._last_snap_t = -1.0

    @property
    def is_low_cam(self) -> bool:
        return self.state == "GRAB" or (self.state == "DELIVER" and self.phase == "LOAD_CHECK")

    @property
    def is_plow_closed(self) -> bool:
        return self.last_cmd.plow_deg >= int(round(0.5 * (PLOW_OPEN_DEG + PLOW_CLOSE_DEG)))

    @property
    def needs_pile_blobs(self) -> bool:
        return self.state == "RAM" or (self.state == "SCAN" and self.ram_count < RAM_MAX)

    @property
    def motion_deadline(self) -> float | None:
        if self.deadline is None:
            return None
        if self.last_cmd.mode in (CTRL_MODE_DRIVE_YAW, CTRL_MODE_TURN_YAW):
            return self.deadline
        return None

    def _enter(
        self,
        state: str,
        phase: str,
        reason: str,
        duration: float | None = None,
        *,
        mode: int | None = None,
        pwm: int = 0,
        yaw: float | None = None,
        turn: bool = False,
        plow: int | None = None,
    ) -> ControlCommand:
        self.state = state
        self.phase = phase
        self.reason = reason
        self.t0 = self.now
        self.expired = False
        self.deadline = (self.now + float(duration)) if duration is not None else None
        if state != "APPROACH":
            self.target = None
        self._pending_events.append(
            {
                "state": state,
                "phase": phase,
                "reason": reason,
                "carrying_cid": self.carrying_cid,
                "delivered_ordinary": self.delivered_ordinary,
            }
        )
        return self._cmd(pwm=pwm, yaw=yaw, turn=turn, mode=mode, plow=plow)

    def _default_plow_deg(self) -> int:
        if self.state == "RAM":
            return PLOW_OPEN_DEG if self.phase == "BACK" else PLOW_CLOSE_DEG
        if self.state == "SCAN":
            if any(int(d["cid"]) == CID_HAZARD and int(d["y2"]) >= 520 for d in self.dets) or (
                self.phase in ("TURN", "MOVE_TURN") and self._turn_sweeps_hazard(self.heading)
            ):
                return PLOW_OPEN_DEG
            return PLOW_CRUISE_DEG
        if self.state == "APPROACH":
            return PLOW_CRUISE_DEG
        if self.state == "GRAB":
            return PLOW_CLOSE_DEG if self.phase == "CHECK" else PLOW_OPEN_DEG
        if self.state == "DELIVER":
            if self.phase in ("UNLOAD", "RETREAT", "VERIFY", "UTURN"):
                return PLOW_OPEN_DEG
            if self.phase == "RAMP_PUSH" and self.repushing:
                return PLOW_OPEN_DEG
            # 后退时只有框压在紫边上方才保持预抬（见 _start_back_off），其余一律落框带走物块
            if self.phase == "RAMP_PUSH" or (
                self.plow_prelifted and self.phase in ("APPROACH_ZONE", "DETOUR_BACK", "RETRY_BACK", "SIDE_BACK")
            ):
                return PLOW_PRELIFT_DEG
            return PLOW_CLOSE_DEG
        if self.state == "RECOVER":
            if self.phase == "PROP_PUSH":
                return PLOW_PROP_DEG
            if self.phase == "PROP_BACK":
                return max(PLOW_CLOSE_DEG, PLOW_PROP_DEG - 4)
            return PLOW_OPEN_DEG
        return PLOW_OPEN_DEG

    def _cmd(
        self,
        *,
        pwm: int = 0,
        yaw: float | None = None,
        turn: bool = False,
        mode: int | None = None,
        plow: int | None = None,
        cam: int | None = None,
    ) -> ControlCommand:
        eff_mode = (
            mode
            if mode is not None
            else (CTRL_MODE_TURN_YAW if turn else (CTRL_MODE_DRIVE_YAW if pwm != 0 else CTRL_MODE_STOP))
        )
        eff_yaw = wrap_yaw_deg(self.yaw if yaw is None else yaw)
        eff_plow = self._default_plow_deg() if plow is None else int(plow)
        eff_cam = (CAM_DOWN_DEG if self.is_low_cam else CAM_UP_DEG) if cam is None else int(cam)
        return ControlCommand(eff_mode, int(pwm), eff_yaw, eff_plow, eff_cam)

    def stop(self, now: float, mcu_yaw_deg: float, reason: str) -> ControlCommand:
        """Explicit terminal stop (used ONLY for 180s match_time_up or user E-STOP)."""
        self.now = float(now)
        self.yaw = wrap_yaw_deg(mcu_yaw_deg)
        if self.state != "STOPPED":
            self._enter("STOPPED", "", reason)
        cmd = ControlCommand(CTRL_MODE_STOP, 0, self.yaw, PLOW_OPEN_DEG, CAM_UP_DEG)
        self.last_cmd = cmd
        self._flush_log(cmd)
        return cmd

    def notify_deadline_brake(self, now: float, mcu_yaw_deg: float) -> None:
        """Called by background safety timer if a timed push/turn hits its deadline before the next frame."""
        self._braked = True
        self.now = float(now)
        self.yaw = wrap_yaw_deg(mcu_yaw_deg)
        self._pending_events.append(
            {"state": self.state, "phase": self.phase, "reason": "deadline_timer_brake"}
        )

    def step(
        self,
        now: float,
        dets: list[dict],
        *,
        mcu_yaw_deg: float,
        mcu_state: str,
        mcu_zone: int,
        alliance: str,
        frame_t: float | None = None,
        cv_blobs: list[dict] | None = None,
        mcu_fault: int = 0,
        mcu_roll_deg: float = 0.0,
        mcu_pitch_deg: float = 0.0,
        serial_err: str | None = None,
        cam_err: str | None = None,
        wheel_pwm: tuple[int, int] | None = None,
        wheel_t: float | None = None,
    ) -> ControlCommand:
        self.now = float(now)
        self.wheel_pwm, self.wheel_t = wheel_pwm, wheel_t
        prev_yaw = self.yaw
        if abs(wrap_yaw_deg(float(mcu_yaw_deg) - self.yaw)) > YAW_JUMP_DEG:
            self.yaw_jump_t = self.now
        self.frame_t = self.now if frame_t is None else float(frame_t)
        self.yaw = wrap_yaw_deg(mcu_yaw_deg)
        self.roll_deg = float(mcu_roll_deg)
        self.pitch_deg = float(mcu_pitch_deg)
        self.mcu_zone = int(mcu_zone)
        self.alliance = alliance
        self.home_cid = CID_RED_ZONE if alliance == "red" else CID_BLUE_ZONE
        self.opponent_cid = CID_BLUE_ZONE if alliance == "red" else CID_RED_ZONE
        self.dets = dets
        self.cv_blobs = cv_blobs or []
        opp_nom = wrap_yaw_deg(compute_home_zone_yaw(self.mcu_zone, self.alliance) + 180.0)
        off_opp = wrap_yaw_deg(self.yaw - opp_nom)
        self.opponent_ahead = any(
            int(d["cid"]) == self.opponent_cid
            and int(d["y2"]) >= 455
            and int(d["x2"]) > 460
            and int(d["x1"]) < 820
            and zone_rim_y_at(d, min(max(640.0, float(d["x1"])), float(d["x2"])), off_opp) >= 455.0
            for d in dets
        )

        if self.state == "STOPPED":
            return ControlCommand(CTRL_MODE_STOP, 0, self.yaw, PLOW_OPEN_DEG, CAM_UP_DEG)

        prev_t = self._prev_step_t
        self._prev_step_t = self.now
        self._update_odometry(0.0 if prev_t is None else self.now - prev_t, prev_yaw if prev_t is not None else self.yaw)
        fault = (
            "mcu_fault" if mcu_fault
            else "serial_error" if serial_err
            else "camera_error" if cam_err
            else "mcu_state_invalid" if mcu_state not in ("ARRIVED_STOP", "STAGE2_PILOT")
            else None
        )
        if fault is not None:
            return self._hold(fault)

        # 相机换位过程中的帧不参与高位判断（GRAB 自己处理低位稳像）
        if self.state != "GRAB" and self.frame_t < self._cam_ready_t:
            self.dets, self.cv_blobs, self.opponent_ahead = [], [], False
        if self.is_low_cam and self.delivered_ordinary >= 1:
            self.dets = [
                d for d in self.dets
                if int(d["cid"]) != CID_CORE or float(d.get("score", 1.0)) >= TARGET_CORE_CASUALTY_CONF
            ]
        if not self.is_low_cam:
            self._track_home_zone()
            self._check_passive_first_green()
            self._track_hazards()
            self._track_items()

        gap = 0.0 if prev_t is None else self.now - prev_t
        if self.hold_reason is not None or gap > INTERRUPT_GAP_S:
            cmd = self._resume_after_interruption(self.hold_reason or "frame_gap")
        else:
            self.expired = self.deadline is not None and self.now >= self.deadline
            stuck_reason = self._check_chassis_stuck(gap)
            if stuck_reason == "stuck_turn_backoff":
                self._reset_turn_stall()
                cmd = self._start_recover(stuck_reason, turn_away=True)
            elif stuck_reason is not None:
                cmd = self._start_prop_unstuck(stuck_reason)
            else:
                handler = {
                    "SCAN": self._step_scan,
                    "RAM": self._step_ram,
                    "APPROACH": self._step_approach,
                    "GRAB": self._step_grab,
                    "DELIVER": self._step_deliver,
                    "RECOVER": self._step_recover,
                }[self.state]
                cmd = handler()
        cmd = self._rearm_turn(cmd)
        if cmd.cam_deg != self.last_cmd.cam_deg:
            self._cam_ready_t = self.now + CAM_SETTLE_S
        self.last_cmd = cmd
        self._flush_log(cmd)
        return cmd

    # ------------------------------------------------------------------
    # 中断暂停与恢复
    # ------------------------------------------------------------------
    def _hold(self, reason: str) -> ControlCommand:
        """外部异常时原地刹停并保持当前舵机角度，状态不丢；异常消失后自动恢复。"""
        if self.hold_reason != reason:
            self.hold_reason = reason
            self._pending_events.append(
                {"state": self.state, "phase": self.phase, "reason": f"hold_{reason}"}
            )
        self._reset_turn_stall()
        cmd = ControlCommand(
            CTRL_MODE_STOP, 0, self.yaw, self.last_cmd.plow_deg, self.last_cmd.cam_deg
        )
        self.last_cmd = cmd
        self._flush_log(cmd)
        return cmd

    def _resume_after_interruption(self, cause: str) -> ControlCommand:
        """中断后原计时已失效，按所处阶段从安全的步骤重新开始。"""
        reason = f"resume_{cause}"
        self.hold_reason = None
        self._reset_turn_stall()
        if self.state == "DELIVER":
            if self.phase == "LOAD_CHECK":
                if self.load_invalid_seen:
                    return self._start_recover("illegal_load")
                return self._start_load_check(self.reason)
            if self.phase == "UTURN":
                return self._enter("DELIVER", "UTURN", reason, 2.5, yaw=self.uturn_yaw, turn=True)
            if self.phase in ("UNLOAD", "RETREAT", "VERIFY"):
                return self._start_retreat(reason)
            if self.phase == "RAMP_PUSH":
                return self._handle_deliver_retry(reason, detour=False)
            return self._start_deliver(reason)
        if self.state in ("GRAB", "RECOVER"):
            return self._start_recover(reason)
        return self._rescan(reason)

    # ------------------------------------------------------------------
    # 卡死判定（只看“下发了转向但航向不变”，不使用 IMU 绝对倾角）
    # ------------------------------------------------------------------
    def _reset_turn_stall(self) -> None:
        self._stall_yaw = None
        self._stall_s = 0.0
        self._rearm_ref = None
        self._rearm_nudged = False

    def _check_chassis_stuck(self, dt: float) -> str | None:
        """累计转向指令时间：中途停顿不清零，航向变化 >=3 度或车有直行指令时清零。

        撑地冷却期内不再下压框，改为开框倒车脱困。
        """
        if self.state == "GRAB":
            self._stall_yaw, self._stall_s = None, 0.0
            return None
        if self.last_cmd.mode == CTRL_MODE_DRIVE_YAW:
            self._stall_yaw, self._stall_s = None, 0.0
            return None
        if self._stall_yaw is None or abs(wrap_yaw_deg(self.yaw - self._stall_yaw)) >= 3.0:
            self._stall_yaw, self._stall_s = self.yaw, 0.0
            return None
        err = abs(wrap_yaw_deg(self.last_cmd.target_yaw_deg - self.yaw))
        if self.last_cmd.mode == CTRL_MODE_TURN_YAW and err >= STUCK_TURN_MIN_ERR_DEG:
            # MCU 超过 250ms 收不到指令就会刹停，更长的间隔不算在使劲
            self._stall_s += min(max(0.0, dt), 0.25)
        if (self.now - self._last_prop_t) < PROP_COOLDOWN_S:
            return "stuck_turn_backoff" if self._stall_s >= STUCK_BACKOFF_S else None
        return "stuck_turn_stall" if self._stall_s >= STUCK_TURN_STALL_S else None

    def _rearm_turn(self, cmd: ControlCommand) -> ControlCommand:
        """MCU 转向堵转或过冲后会锁存停止；航向停滞时来回微调目标角，触发固件重新转向。"""
        goal = cmd.target_yaw_deg
        err = wrap_yaw_deg(goal - self.yaw)
        if cmd.mode != CTRL_MODE_TURN_YAW or abs(err) <= TURN_TOL_DEG:
            self._rearm_ref = None
            self._rearm_nudged = False
            return cmd
        ref = self._rearm_ref
        if ref is None or abs(wrap_yaw_deg(goal - ref[2])) > 2.0:
            self._rearm_ref = (self.now, self.yaw, goal)
            self._rearm_nudged = False
        elif abs(wrap_yaw_deg(self.yaw - ref[1])) >= 1.5:
            self._rearm_ref = (self.now, self.yaw, goal)
        elif self.now - ref[0] >= TURN_REARM_S:
            self._rearm_ref = (self.now, self.yaw, goal)
            self._rearm_nudged = not self._rearm_nudged
        if not self._rearm_nudged:
            return cmd
        nudged = wrap_yaw_deg(goal + math.copysign(TURN_REARM_NUDGE_DEG, err))
        if self.state == "DELIVER" and self.phase == "APPROACH_ZONE" and self.zone_aim_yaw is not None:
            # Rearm by moving the target back inside the approach limit when it is already at the edge.
            if abs(self._off_axis_deg(nudged)) > AXIS_MAX_DEG:
                nudged = wrap_yaw_deg(goal - math.copysign(TURN_REARM_NUDGE_DEG, err))
        return replace(cmd, target_yaw_deg=nudged)

    # ------------------------------------------------------------------
    # 里程、己方安全区与蓝块跟踪
    # ------------------------------------------------------------------
    def _update_odometry(self, dt: float, prev_yaw: float | None = None) -> None:
        """按上一条指令估算车速和位移（含转向时相机偏心摆动）；只用于几秒内的相对位置。"""
        dt = min(max(0.0, dt), 0.25)
        if prev_yaw is not None and abs(wrap_yaw_deg(self.yaw - prev_yaw)) > 1e-3:
            a0, a1 = math.radians(prev_yaw), math.radians(self.yaw)
            self.odo_x += (math.sin(a0) - math.sin(a1)) * TURN_CENTER_M
            self.odo_y += (math.cos(a1) - math.cos(a0)) * TURN_CENTER_M
        cmd = self.last_cmd
        driving = cmd.mode == CTRL_MODE_DRIVE_YAW and cmd.speed_pwm != 0 and not self._braked
        self._braked = False
        if not driving or cmd.speed_pwm * self.v_est < 0:
            self._drive_t0 = None
            self.v_est *= math.exp(-dt / ODOM_COAST_S)
        if driving:
            if self._drive_t0 is None:
                self._drive_t0 = self.now - dt
            elif (
                self.v_est == 0.0 and self.wheel_pwm is not None and self.wheel_t is not None
                and self.wheel_t > self._drive_t0 and max(abs(w) for w in self.wheel_pwm) == 0
                and self.now - self._drive_t0 < 0.40
            ):
                self._drive_t0 = self.now - ODOM_LAG_S    # 刚转完向，车轮还没有输出
            ramp = max(0.0, min(1.0, (self.now - self._drive_t0 - ODOM_LAG_S) / ODOM_RAMP_S))
            self.v_est = cmd.speed_pwm * ODOM_MPS_PER_PWM * self.speed_scale * ramp
        step = self.v_est * dt
        a = math.radians(self.yaw)
        self.odo_x -= math.sin(a) * step
        self.odo_y += math.cos(a) * step
        self.odo_path += abs(step)
        self.odo_signed += step

    def _calibrate_speed(self, zone: dict) -> None:
        """直行时比较“前沿实际靠近多少”和“里程估算走了多少”，修正车速系数。"""
        dist = self._rim_distance(zone)
        ref = self._cal_ref
        if not 0.33 <= dist <= 1.10 or int(zone["y2"]) >= RIM_TRUST_Y2:
            self._cal_ref = None
            return
        if ref is None or abs(wrap_yaw_deg(self.yaw - ref[2])) > 3.0:
            self._cal_ref = (dist, self.odo_signed, self.yaw)
            return
        moved = self.odo_signed - ref[1]
        if abs(moved) < ODOM_CAL_M:
            return
        ratio = (ref[0] - dist) / moved
        self._cal_ref = (dist, self.odo_signed, self.yaw)
        if 0.5 <= ratio <= 1.8:    # 差得离谱多半是框跳变，不采信
            low, high = ODOM_SCALE_RANGE
            self.speed_scale = max(low, min(high, self.speed_scale * (1.0 + 0.5 * (ratio - 1.0))))

    def _to_world(self, pt: tuple[float, float]) -> tuple[float, float]:
        """相机坐标（前, 右）换算到里程坐标。"""
        a = math.radians(self.yaw)
        return (
            self.odo_x - math.sin(a) * pt[0] + math.cos(a) * pt[1],
            self.odo_y + math.cos(a) * pt[0] + math.sin(a) * pt[1],
        )

    def _home_lateral(self, pt: tuple[float, float]) -> float:
        """沿安全区前沿方向（从左到右）的位置，与车的航向无关。"""
        h = math.radians(compute_home_zone_yaw(self.mcu_zone, self.alliance))
        wx, wy = self._to_world(pt)
        return wx * math.cos(h) + wy * math.sin(h)

    def _along_home(self, pt: tuple[float, float]) -> float:
        """沿“朝向己方安全区正面”方向的前向坐标，与车的航向无关。"""
        h = math.radians(compute_home_zone_yaw(self.mcu_zone, self.alliance))
        wx, wy = self._to_world(pt)
        return -wx * math.sin(h) + wy * math.cos(h)

    def _item_in_known_zone(self, d: dict) -> bool:
        """判断物块是否落在实时/近期防闪烁/世界坐标记忆的安全区内，绝不再去抓或撞已进舱物块。"""
        if _in_any_zone(d, self.dets):
            return True
        dx, dy2 = _cx(d), int(d["y2"])
        # 1. 2 秒内安全区防闪烁记忆（同航向 +-12 度内）
        for z_yaw, z_t, z in self.recent_zones:
            if self.now - z_t > 2.0 or abs(wrap_yaw_deg(self.yaw - z_yaw)) > 12.0:
                continue
            x1, x2 = float(z["x1"]) - 35.0, float(z["x2"]) + 35.0
            y_hi = 720.0 if int(z["y2"]) >= 650 else float(z["y2"]) + 15.0
            if x1 <= dx <= x2 and float(z["y1"]) - 15.0 <= dy2 <= y_hi:
                return True
        # 2. 己方安全区世界坐标记忆（18s / 4m 里程内）
        hr = self.home_rim_world
        if hr is not None and (self.now - hr[3]) <= 18.0 and (self.odo_path - hr[4]) <= 4.0:
            pt = ground_point(dx, float(dy2))
            if pt[0] <= 2.2:
                along = self._along_home(pt)
                lat = self._home_lateral(pt)
                if along >= hr[0] - 0.06 and hr[1] - 0.14 <= lat <= hr[2] + 0.14:
                    return True
        return False

    def _check_passive_first_green(self) -> None:
        """首绿尚未确认时，只要高位在正对范围内清晰看到完整己方安全区且左舱内有绿块连续 3 帧，即被动确认，解锁橙/黑。"""
        delivery_verifies_its_own_load = self.state == "DELIVER" or self._prop_verify_cargo is not None
        if self.delivered_ordinary >= 1 or not self.opening_done or delivery_verifies_its_own_load:
            self._passive_green_hits = 0
            return
        if self.frame_t <= self._passive_frame_t or self.now - self.yaw_jump_t < 0.20:
            return
        self._passive_frame_t = self.frame_t
        off = self._off_axis_deg(self.yaw)
        if abs(off) > 25.0:
            self._passive_green_hits = 0
            return
        clear_zones = [
            z for z in self.dets
            if int(z["cid"]) == self.home_cid
            and int(z["y2"]) < 660
            and int(z["x2"]) - int(z["x1"]) >= 340
        ]
        if not clear_zones:
            self._passive_green_hits = 0
            return
        hit = item_in_target_bay(self.dets, self.home_cid, CID_ORDINARY, off_axis_deg=off)
        self._passive_green_hits = self._passive_green_hits + 1 if hit else 0
        if self._passive_green_hits >= 3:
            self.delivered_ordinary = 1
            self.green_unverified = False
            self.completed_cycles[CID_ORDINARY] = max(1, self.completed_cycles.get(CID_ORDINARY, 0))
            self._pending_events.append(
                {
                    "state": self.state,
                    "phase": self.phase,
                    "reason": "first_green_passive_confirmed",
                    "carrying_cid": self.carrying_cid,
                    "delivered_ordinary": self.delivered_ordinary,
                }
            )

    def _track_home_zone(self) -> None:
        """记住安全区左外角的位置；只框到一部分时，用它判断看到的是左舱、右舱还是整个安全区。"""
        self.recent_zones = [rz for rz in self.recent_zones if self.now - rz[1] <= 2.0]
        all_zones = [d for d in self.dets if int(d["cid"]) in ZONE_CIDS]
        if all_zones and self.now - self.yaw_jump_t >= 0.20:
            for z in all_zones:
                if int(z["x2"]) - int(z["x1"]) >= 180:
                    self.recent_zones.append((self.yaw, self.now, dict(z)))
            if len(self.recent_zones) > 12:
                self.recent_zones = self.recent_zones[-12:]
        zones = [d for d in self.dets if int(d["cid"]) == self.home_cid]
        if not zones:
            return
        if any(int(z["y2"]) >= CLOSE_ZONE_Y2 for z in zones):
            self.close_zone_t = self.now
        off = self._off_axis_deg(self.yaw)
        if self.now - self.yaw_jump_t < 0.20 or abs(off) > OBLIQUE_MAX_DEG:
            return    # 正在快转、或斜得太厉害，位置算不准，既不更新也不推断
        anchor = self.zone_anchor
        if anchor is not None and (
            self.now - anchor[1] > ZONE_ANCHOR_MAX_S or self.odo_path - anchor[2] > ZONE_ANCHOR_MAX_M
        ):
            anchor = self.zone_anchor = None
        best = max(zones, key=lambda d: int(d["x2"]) - int(d["x1"]))
        out = []
        for d in self.dets:
            if int(d["cid"]) != self.home_cid or int(d["y2"]) >= 700:
                out.append(d)
                continue
            sides = {k: self._home_lateral(v) for k, v in half_zone_sides(d, off).items()}
            side = next(iter(sides)) if set(sides) == {"full"} else None
            clipped = (int(d["x1"]) <= 8 or int(d["x2"]) >= 1272) and d.get("div_xy") is None
            dist_z = max(0.30, ground_point(_cx(d), float(d["y2"]))[0])
            exp_half_px = (0.5 * ZONE_WIDTH_M * FOCAL_PX) / dist_z
            bad_clip = clipped and (
                (self.now - self.zone_full_t) > 2.0 or (int(d["x2"]) - int(d["x1"])) < 0.72 * exp_half_px
            )
            if side is None and not bad_clip and anchor is not None and sides:
                errs = sorted((abs(v - anchor[0]), k) for k, v in sides.items())
                if errs[0][0] <= ZONE_ANCHOR_TOL_M:
                    side = errs[0][1]
            if side in ("left", "right"):
                solved = complete_half_zone(d, side, off)
                # 太久没看全安全区时，推断只用来瞄准，不用来确认入舱
                solved["half_sure"] = self.now - self.zone_full_t <= ZONE_SURE_S
                out.append(solved)
            elif side == "full":    # 被画面切掉一侧、但与刚看全时的位置吻合，才算确定是完整安全区
                out.append(dict(d, full_sure=self.now - self.zone_full_t <= ZONE_SURE_S))
            else:
                out.append(d)
            if d is best and side is not None:
                if set(sides) == {"full"}:
                    self.zone_full_t = self.now
                if anchor is None or set(sides) == {"full"}:
                    self.zone_anchor = (sides[side], self.now, self.odo_path)
                else:    # 靠推断得到的只做小幅修正，避免一次认错就把参考带偏
                    self.zone_anchor = (anchor[0] + 0.3 * (sides[side] - anchor[0]), self.now, self.odo_path)
        self.dets = out
        if not self._zone_side_unknown(best):
            self._calibrate_speed(best)
            if int(best["y2"]) < 680 and self.zone_anchor is not None:
                rim_y = zone_rim_y_at(best, 640.0, off)
                along_rim = self._along_home(ground_point(640.0, rim_y))
                lat_l = self.zone_anchor[0]
                self.home_rim_world = (along_rim, lat_l, lat_l + ZONE_WIDTH_M, self.now, self.odo_path)

    def _track_hazards(self) -> None:
        """记住近处蓝块的位置：转向时它们常在画面外，却会被灰框扫到。"""
        self.hazard_mem = [h for h in self.hazard_mem if self.now - h[2] <= HAZARD_MEMORY_S]
        if self.now - self.yaw_jump_t < 0.20:
            return
        for d in self.dets:
            if int(d["cid"]) != CID_HAZARD or float(d.get("score") or 1.0) < 0.35:
                continue
            pt = ground_point(_cx(d), float(d["y2"]))
            if pt[0] > 1.2:
                continue
            near_edge = min(max(640.0, float(d["x1"])), float(d["x2"]))
            if pt[0] <= HAZARD_NEAR_M and abs(ground_point(near_edge, float(d["y2"]))[1]) <= HAZARD_BESIDE_M:
                self.hazard_close_t = self.now
            wx, wy = self._to_world(pt)
            self.hazard_mem = [h for h in self.hazard_mem if math.hypot(h[0] - wx, h[1] - wy) > 0.15]
            self.hazard_mem.append((wx, wy, self.now))

    def _track_items(self) -> None:
        """轻量级记住最近 12 秒看过的可抓物块，避免原地空扫转圈。"""
        self.item_mem = [m for m in self.item_mem if self.now - m["t"] <= ITEM_MEM_S]
        if self.now - self.yaw_jump_t < 0.20:
            return
        # 如果正对着记忆点却已经看不到任何目标，清理该记忆点避免反复回看空气
        if self.state == "SCAN":
            a = math.radians(self.yaw)
            fx, fy = -math.sin(a), math.cos(a)
            kept_mem: list[dict[str, Any]] = []
            for m in self.item_mem:
                dx, dy = m["x"] - self.odo_x, m["y"] - self.odo_y
                dist = math.hypot(dx, dy)
                if dist < 0.22:
                    continue
                if 0.35 <= dist <= 1.60 and (dx * fx + dy * fy) / dist >= math.cos(math.radians(18.0)):
                    # 在视野正中却没看到同色物块，且超过 0.5s 了，删掉
                    seen_here = any(
                        int(d["cid"]) == int(m["cid"])
                        and math.hypot(
                            self._to_world(ground_point(_cx(d), float(d["y2"])))[0] - m["x"],
                            self._to_world(ground_point(_cx(d), float(d["y2"])))[1] - m["y"],
                        ) <= 0.25
                        for d in self.dets
                    )
                    if not seen_here and self.now - m["t"] >= 0.45:
                        continue
                kept_mem.append(m)
            self.item_mem = kept_mem

        for d in self.dets:
            cid = int(d["cid"])
            if cid not in (CID_ORDINARY, CID_CORE, CID_CASUALTY):
                continue
            min_score = 0.35 if cid == CID_ORDINARY else 0.24
            if float(d.get("score", 1.0)) < min_score or int(d["y2"]) < 190:
                continue
            if self._item_in_known_zone(d) or _near_blue_corridor(d, self.dets):
                continue
            pt = ground_point(_cx(d), float(d["y2"]))
            if not (0.30 <= pt[0] <= 2.00):
                continue
            wx, wy = self._to_world(pt)
            kept, recalled = [], False
            for m in self.item_mem:
                if int(m["cid"]) == cid and math.hypot(m["x"] - wx, m["y"] - wy) <= 0.25:
                    recalled = recalled or m["recalled"]
                else:
                    kept.append(m)
            kept.append({"cid": cid, "x": wx, "y": wy, "t": self.now, "recalled": recalled})
            self.item_mem = kept
        # 清理已经落入己方安全区世界坐标内的旧记忆点
        hr = self.home_rim_world
        if hr is not None and (self.now - hr[3]) <= 18.0 and (self.odo_path - hr[4]) <= 4.0:
            h = math.radians(compute_home_zone_yaw(self.mcu_zone, self.alliance))
            self.item_mem = [
                m for m in self.item_mem
                if not (
                    (-m["x"] * math.sin(h) + m["y"] * math.cos(h)) >= hr[0] - 0.06
                    and hr[1] - 0.14 <= (m["x"] * math.cos(h) + m["y"] * math.sin(h)) <= hr[2] + 0.14
                )
            ]
        if len(self.item_mem) > 20:
            self.item_mem = self.item_mem[-20:]

    def _recall_item_yaw(self, need_green: bool) -> float | None:
        """找一个近期见过、还没回头看过的可抓物块方向。"""
        allowed = {CID_ORDINARY} if need_green else {CID_ORDINARY, CID_CORE, CID_CASUALTY}
        best: tuple[float, dict[str, Any], float] | None = None
        for m in self.item_mem:
            if int(m["cid"]) not in allowed or m["recalled"]:
                continue
            if self.delivered_ordinary >= 1 and self.now < self.bay_blocked.get(
                int(m["cid"]) == CID_CASUALTY, -1e9
            ):
                continue
            dx, dy = m["x"] - self.odo_x, m["y"] - self.odo_y
            dist = math.hypot(dx, dy)
            if not (0.30 <= dist <= ITEM_MEM_MAX_M):
                continue
            bearing = wrap_yaw_deg(math.degrees(math.atan2(-dx, dy)))
            if any(
                self.now < until and abs(wrap_yaw_deg(bearing - ref)) <= LOSS_BEARING_DEG
                for until, ref in self._avoid
            ):
                continue
            if abs(wrap_yaw_deg(bearing - self.yaw)) <= 22.0:
                continue
            bonus = {CID_ORDINARY: 0.0, CID_CORE: 0.25}.get(int(m["cid"]), 0.45)
            score = bonus - dist
            if best is None or score > best[0]:
                best = (score, m, bearing)
        if best is None:
            return None
        best[1]["recalled"] = True
        return best[2]

    def _turn_sweeps_hazard(self, goal_yaw: float, advance_m: float = 0.0) -> bool:
        """先直行 advance_m 再原地转到 goal_yaw，灰框是否会扫到记住的蓝块。"""
        a = math.radians(self.yaw)
        shift = advance_m - TURN_CENTER_M
        cx, cy = self.odo_x - math.sin(a) * shift, self.odo_y + math.cos(a) * shift
        turn = wrap_yaw_deg(goal_yaw - self.yaw)
        low, high = min(0.0, turn) - SWEEP_PAD_DEG, max(0.0, turn) + SWEEP_PAD_DEG
        for hx, hy, _ in self.hazard_mem:
            dx, dy = hx - cx, hy - cy
            if math.hypot(dx, dy) > SWEEP_RADIUS_M:
                continue
            rel = wrap_yaw_deg(math.degrees(math.atan2(-dx, dy)) - self.yaw)
            if low <= rel <= high:
                return True
        return False

    def _wrong_item_ahead(self, zone: dict) -> bool:
        """灰框前方、安全区前沿之外，是否有应该送进另一个舱的物块。"""
        if self.delivered_ordinary < 1:
            return self._first_green_blocker(zone) is not None
        line = zone_front_line(zone, self._off_axis_deg(self.yaw))
        casualty = self.carrying_cid == CID_CASUALTY
        for d in self.dets:
            if int(d["cid"]) not in ITEM_CIDS or int(d["cid"]) == CID_HAZARD:
                continue    # 蓝块由 _hazard_blocks_delivery 更严格地处理
            pt = ground_point(_cx(d), float(d["y2"]))
            if (int(d["cid"]) == CID_CASUALTY) != casualty and abs(pt[1]) <= FRONT_HALF_M and line.depth(pt) < 0.0:
                return True
        return False

    def _first_green_blocker(
        self, zone: dict | None, *, goal_yaw: float | None = None, allowed_item: dict | None = None
    ) -> dict | None:
        """高位图像里压到灰框前进走廊的物块，包含压在围栏上的物块。"""
        max_fwd = SIDE_CHECK_MAX_M if zone is not None else FRAME_TIP_M
        line = zone_front_line(zone, self._off_axis_deg(self.yaw)) if zone is not None else None
        slope = math.tan(math.radians(wrap_yaw_deg(self.yaw - goal_yaw))) if goal_yaw is not None else 0.0
        carrying_green = (
            self.state == "DELIVER" and self.carrying_cid == CID_ORDINARY
            and not self.revisiting and not self.repushing and allowed_item is None
        )
        visible = self.dets
        if carrying_green:
            greens = dedup_same_class_items([d for d in visible if int(d["cid"]) == CID_ORDINARY])
            visible = [d for d in visible if int(d["cid"]) != CID_ORDINARY] + greens
        blockers, possible_cargo = [], []
        for d in visible:
            if d is allowed_item or int(d["cid"]) not in ITEM_CIDS or float(d.get("score", 1.0)) < 0.25:
                continue
            y2 = float(d["y2"])
            forward, left = ground_point(float(d["x1"]), y2)
            _, right = ground_point(float(d["x2"]), y2)
            sweep = slope * forward
            if forward > max_fwd or left > max(0.0, sweep) + FRONT_HALF_M or right < min(0.0, sweep) - FRONT_HALF_M:
                continue
            if carrying_green and int(d["cid"]) == CID_ORDINARY and (
                self.phase == "RAMP_PUSH" or (y2 >= CARRY_GREEN_MIN_Y2 and CARRY_GREEN_X[0] <= _cx(d) <= CARRY_GREEN_X[1])
            ):
                possible_cargo.append(d)
            if line is not None and min(line.depth((forward, left)), line.depth((forward, right))) > RIM_WIDTH_M:
                continue
            blockers.append(d)
        if len(possible_cargo) == 1:
            blockers = [d for d in blockers if d is not possible_cargo[0]]
        return max(blockers, key=lambda d: int(d["y2"]), default=None)

    def _frame_rim_m(self) -> float | None:
        """灰框正前方紫边离相机的距离；推坡中用闭环值，其余只信刚看到且车身大致正对的安全区。"""
        if self.state == "DELIVER" and self.phase == "RAMP_PUSH":
            return self.rim_left_m
        if (
            self.last_zone_box is None
            or self.last_zone_seen_t is None
            or self.now - self.last_zone_seen_t > FRAME_OVER_RIM_FRESH_S
            or abs(self._off_axis_deg(self.yaw)) > COMMIT_MAX_OFF_DEG
        ):
            return None
        return self._rim_distance(self.last_zone_box)

    def _frame_over_rim(self) -> bool:
        """灰框前端是否真的压在紫边上方（只有这时才允许抬着框后退）。"""
        rim = self._frame_rim_m()
        return rim is not None and rim <= FRAME_OVER_RIM_M

    def _start_back_off(self, phase: str, reason: str, back_s: float) -> ControlCommand:
        """带货后退：框没压在紫边上方时，先停车落框锁住物块再退，绝不抬着框把物块留在原地。"""
        self.heading = self.yaw
        wait = 0.0
        if phase != "SIDE_BACK" and self._frame_over_rim():
            self.plow_prelifted = True
            self.back_clear_odo = self.odo_signed - (FRAME_OVER_RIM_M - self._frame_rim_m())
        else:
            if self.plow_prelifted or self.last_cmd.plow_deg <= PLOW_PRELIFT_DEG:
                wait = LOAD_CLOSE_S
            self.plow_prelifted = False
        self.back_from_t = self.now + wait
        return self._enter(
            "DELIVER", phase, reason, back_s + wait, pwm=0 if wait else BACK_PWM, yaw=self.heading
        )

    def _back_off_cmd(self) -> ControlCommand:
        """后退途中灰框一离开紫边就停车落框，此时物块还在框内，落稳后带着它继续退。"""
        if self.plow_prelifted and self.odo_signed <= self.back_clear_odo:
            self.plow_prelifted = False
            self.back_from_t = self.now + LOAD_CLOSE_S
            if self.deadline is not None:
                self.deadline += LOAD_CLOSE_S
        return self._cmd(pwm=BACK_PWM if self.now >= self.back_from_t else 0, yaw=self.heading)

    def _rim_distance(self, zone: dict) -> float:
        """车正前方到紫边前沿的距离（从相机算起）。"""
        y = zone_rim_y_at(zone, 640.0, self._off_axis_deg(self.yaw))
        return ground_point(640.0, y)[0]

    def _zone_aim_x(self, zone: dict) -> float:
        """目标舱中心；只看到半个舱又分不清左右时，先对着看到的部分靠近，不按左右舱比例瞄准。"""
        if self._zone_side_unknown(zone):
            return 0.5 * (float(zone["x1"]) + float(zone["x2"]))
        return compute_safe_zone_aim_x(zone, self.carrying_cid or CID_ORDINARY)

    def _zone_side_unknown(self, zone: dict) -> bool:
        return zone.get("half") is None and zone_is_partial(
            zone, off_axis_deg=self._off_axis_deg(self.yaw)
        )

    # ------------------------------------------------------------------
    # Safe-ramming checks
    # ------------------------------------------------------------------
    def _far_home_background(self, pile_y2: int, *, active: bool = False) -> bool:
        """True only when own safe zone is visually confirmed far in background
        (y2 < 270 to enter, hysteresis < 315 while actively ramming) and pile is close."""
        home_zones = [d for d in self.dets if int(d["cid"]) == self.home_cid]
        max_home_y2 = 315 if active else 270
        min_pile_y2 = 420 if active else 480
        return (
            bool(home_zones)
            and max(int(d["y2"]) for d in home_zones) < max_home_y2
            and pile_y2 >= min_pile_y2
        )

    def _ram_unsafe(
        self,
        aim_yaw: float,
        pile_x: float,
        pile_y2: int,
        *,
        has_blue: bool = False,
        allow_soft: bool = False,
        active: bool = False,
    ) -> bool:
        if self.opponent_ahead:
            return True
        nom_home = compute_home_zone_yaw(self.mcu_zone, self.alliance)
        d_pile = ground_point(pile_x, float(pile_y2))[0]
        toward_home = abs(wrap_yaw_deg(aim_yaw - nom_home)) < 25.0
        lane_pad_px = max(100.0, 0.24 * FOCAL_PX / d_pile) if has_blue else 100.0

        # 检查画面里所有在撞击前向通道内的安全区，按实际地面距离余量判断是否安全
        saw_home_in_lane = False
        for d in self.dets:
            cid = int(d["cid"])
            if cid not in ZONE_CIDS:
                continue
            zw = int(d["x2"]) - int(d["x1"])
            # 忽略画面最左右边缘的极窄噪点/误检角（如宽 <140px 贴边框），避免无故打断撞堆
            if zw < 140 and (int(d["x1"]) <= 4 or int(d["x2"]) >= 1276):
                continue
            in_lane = (
                int(d["x1"]) - lane_pad_px <= pile_x <= int(d["x2"]) + lane_pad_px
                or abs(_cx(d) - pile_x) < 260.0
            )
            if not in_lane:
                continue
            d_zone = ground_point(_cx(d), float(d["y2"]))[0]
            if cid == self.opponent_cid:
                min_z = 0.95 if active else 1.10
                if d_zone < min_z or (d_zone - d_pile) < 0.70:
                    return True
            else:
                saw_home_in_lane = True
                room = 0.52 if has_blue else 0.42
                min_z = 0.80 if active else 0.90
                if d_zone < min_z or (d_zone - d_pile) < room:
                    return True
                if not allow_soft and d_zone < 1.85:
                    return True

        if toward_home:
            if not saw_home_in_lane and (self.now - self.close_zone_t) <= 3.5:
                return True
            if not allow_soft:
                return True
        return False

    def _find_ram_target(self, need_green: bool) -> tuple[float, int, bool, bool] | None:
        """返回 (cx, y2, is_big, has_blue)：优先 OpenCV 大堆，其次 YOLO 地面聚团（2+ 紧挨物块）。"""
        cv_pile = detect_ram_cluster(self.cv_blobs)
        if cv_pile is not None:
            cx, y2 = cv_pile
            has_blue = any(
                int(d["cid"]) == CID_HAZARD
                and float(d.get("score") or 1.0) >= 0.30
                and abs(_cx(d) - cx) <= 220.0
                and abs(int(d["y2"]) - y2) <= 160
                for d in self.dets
            )
            return cx, y2, True, has_blue
        return detect_yolo_cluster(
            self.dets, need_green, opening_done=self.opening_done, skip_in_zone=self._item_in_known_zone
        )

    def _ram_spot_cooled_down(self, cx: float, y2: int, is_big: bool) -> bool:
        self.ram_spots = [s for s in self.ram_spots if self.now - s[2] <= RAM_SPOT_S]
        if self.opening_done and not self.tangle_ram_ready and self.now - self.last_ram_t < RAM_GAP_S:
            return True
        wx, wy = self._to_world(ground_point(cx, float(y2)))
        hits = sum(1 for sx, sy, _, _ in self.ram_spots if math.hypot(sx - wx, sy - wy) <= RAM_SPOT_M)
        limit = 2 if is_big else 1
        return hits >= limit and not self.tangle_ram_ready

    def _record_ram_spot(self, cx: float, y2: int, is_big: bool) -> None:
        wx, wy = self._to_world(ground_point(cx, float(y2)))
        self.ram_spots.append((wx, wy, self.now, is_big))
        self.last_ram_t = self.now
        self.tangle_ram_ready = False

    def _is_isolated_single(self, target: dict, *, strict_first_green: bool = False) -> bool:
        tpt = ground_point(_cx(target), float(target["y2"]))
        for o in self.dets:
            if o is target or int(o["cid"]) not in ITEM_CIDS:
                continue
            opt = ground_point(_cx(o), float(o["y2"]))
            thr = TOUCH_BLUE_M if int(o["cid"]) == CID_HAZARD else TOUCH_M
            if strict_first_green:
                thr = max(thr, FRONT_HALF_M)
            if math.hypot(tpt[0] - opt[0], tpt[1] - opt[1]) <= thr:
                return False
        return True

    def _is_clean_target(self, target: dict, need_green: bool) -> bool:
        """是否是可以放心直接单抓的干净独立目标（周围不挤、通道里没有混装异类块）。"""
        if not self._is_isolated_single(target, strict_first_green=need_green):
            return False
        mates = () if need_green or int(target["cid"]) == CID_CASUALTY else (CID_ORDINARY, CID_CORE)
        if need_green:
            forward, lateral = ground_point(_cx(target), float(target["y2"]))
            slope = lateral / max(0.15, forward)
            for other in self.dets:
                if other is target or int(other["cid"]) not in ITEM_CIDS:
                    continue
                distance, offset = ground_point(_cx(other), float(other["y2"]))
                if 0.0 <= distance - forward <= 0.24 and abs(offset - slope * distance) <= FRONT_HALF_M:
                    return False
        return not any(
            o is not target
            and int(o["cid"]) in (ITEM_CIDS if need_green else (CID_ORDINARY, CID_CORE, CID_CASUALTY))
            and int(o["cid"]) not in mates
            and obstacle_intersects_corridor(target, o, target_margin_px=30)
            for o in self.dets
        )

    # ------------------------------------------------------------------
    # State 1: SCAN
    # ------------------------------------------------------------------
    def _rescan(self, reason: str) -> ControlCommand:
        return self._enter("SCAN", "", reason)

    def _turn_away_rescan(self, reason: str, delta_deg: float = 45.0) -> ControlCommand:
        """Rotate to a fresh side angle instead of bouncing into the same blocked heading."""
        self.heading = wrap_yaw_deg(self.yaw + delta_deg)
        return self._enter("SCAN", "TURN", reason, 1.0, yaw=self.heading, turn=True)

    def _bearing(self, d: dict) -> float:
        return wrap_yaw_deg(self.yaw - AIM_YAW_DEG_PER_PX * (_cx(d) - 640.0))

    def _is_avoided(self, d: dict) -> bool:
        if self._item_in_known_zone(d):
            return True
        if self.delivered_ordinary >= 1 and self.now < self.bay_blocked.get(
            int(d["cid"]) == CID_CASUALTY, -1e9
        ):
            return True    # 目标舱门口有蓝块，先送另一个舱
        b = self._bearing(d)
        return any(
            self.now < until and abs(wrap_yaw_deg(b - ref)) <= LOSS_BEARING_DEG
            for until, ref in self._avoid
        )

    def _note_target_loss(self, bearing: float) -> None:
        """偶发漏检只丢一次，不影响重新锁定；同一方位接连丢两次才跳过，避免来回空转。"""
        self._loss_log = [e for e in self._loss_log if self.now - e[0] <= LOSS_WINDOW_S]
        self._avoid = [e for e in self._avoid if self.now < e[0]]
        if any(abs(wrap_yaw_deg(bearing - b)) <= LOSS_BEARING_DEG for _, b in self._loss_log):
            self._avoid.append((self.now + LOSS_AVOID_S, bearing))
        self._loss_log.append((self.now, bearing))

    def _start_relocate(self, *, forced: bool = False) -> ControlCommand:
        """轮换不同安全方向挪一小段换视角，避免在原地反反复复面对同一堵墙或安全区。"""
        self.relocate_forced = forced
        home = compute_home_zone_yaw(self.mcu_zone, self.alliance)
        offsets = (180.0, 90.0, -90.0, 0.0)
        offset = offsets[self.relocate_count % len(offsets)]
        if offset == 0.0 and (self.now - self.close_zone_t) <= 6.0:
            offset = 180.0
        self.heading = wrap_yaw_deg(home + offset)
        self.relocate_count += 1
        self.fruitless_sweeps = 0
        return self._enter("SCAN", "MOVE_TURN", "relocate_turn", 2.5, yaw=self.heading, turn=True)

    def _relocate_blocked(self) -> bool:
        return self.opponent_ahead or _hazard_blocks_delivery(self.dets) or any(
            int(d["cid"]) in ZONE_CIDS and int(d["y2"]) >= 400 for d in self.dets
        )

    def _step_relocate(self) -> ControlCommand:
        if self.phase == "MOVE_TURN":
            if not self.expired and abs(wrap_yaw_deg(self.heading - self.yaw)) > TURN_TOL_DEG:
                return self._cmd(yaw=self.heading, turn=True)
            self.heading = wrap_yaw_deg(self.yaw + LEFT_BIAS_DEG)
            return self._enter("SCAN", "MOVE", "relocate_drive", RELOCATE_S, yaw=self.heading)
        if self.expired or self._relocate_blocked():
            return self._enter("SCAN", "LOOK", "relocate_done", 0.12)
        return self._cmd(pwm=RELOCATE_PWM, yaw=self.heading)

    def _step_scan(self) -> ControlCommand:
        if self.relocate_forced and self.phase in ("MOVE_TURN", "MOVE"):
            return self._step_relocate()
        # Finish any intentional turn-away sweep before re-triggering RAM/APPROACH on the same angle
        if self.phase == "TURN" and self.reason == "target_near_blue":
            if not self.expired and abs(wrap_yaw_deg(self.heading - self.yaw)) > TURN_TOL_DEG:
                return self._cmd(yaw=self.heading, turn=True)
            return self._enter("SCAN", "LOOK", "scan_settle", 0.12)

        need_green = self.delivered_ordinary < 1
        if (
            need_green and self.green_unverified and self.phase == "LOOK" and self.expired
            and self.now - self.green_unverified_t >= REVISIT_WAIT_S
        ):
            return self._start_revisit()
        cooling = self.now - self.last_ram_t < RAM_GAP_S and not self.tangle_ram_ready
        goal = choose_target(
            self.dets, need_green,
            skip=lambda d: self._is_avoided(d) or (cooling and not self._is_clean_target(d, need_green)),
        )
        pile = self._find_ram_target(need_green) if self.needs_pile_blobs else None

        def _try_start_ram(p: tuple[float, int, bool, bool]) -> ControlCommand | None:
            px, py2, is_big, has_blue = p
            err = px - 640.0
            aim = wrap_yaw_deg(self.yaw + (_aim_turn_delta(err) if abs(err) > 40.0 else 0.0))
            blocked = (
                self.ram_block is not None
                and self.now < self.ram_block[0]
                and abs(wrap_yaw_deg(aim - self.ram_block[1])) <= RAM_BLOCK_DEG
            )
            if blocked or self._ram_spot_cooled_down(px, py2, is_big):
                return None
            if self._ram_unsafe(aim, px, py2, has_blue=has_blue, allow_soft=True):
                return None
            self.heading = aim
            self.last_pile = (px, py2)
            self.last_seen_t = self.now
            self.is_mid_ram = self.opening_done
            self.ram_is_split = self.opening_done and not is_big
            self.ram_has_blue = has_blue
            self.soft_ram = self._ram_unsafe(aim, px, py2, has_blue=has_blue, allow_soft=False)
            return self._enter(
                "RAM", "AIM", "pile_detected", 0.95, yaw=aim, turn=abs(err) > 40.0
            )

        # 开局或首绿前仍有大堆时，优先撞散。
        if pile is not None and (not self.opening_done or (need_green and detect_ram_cluster(self.cv_blobs) is not None)):
            ram_cmd = _try_start_ram(pile)
            if ram_cmd is not None:
                return ram_cmd

        # 2. 中场优先直接抓干净单块（少撞多送）；没有干净单块才去撞散聚团/残堆
        if goal is not None and not self.opponent_ahead and self._is_clean_target(goal, need_green):
            return self._start_approach(goal)

        # 3. 撞散挤在一起的 2~3 块 YOLO 聚团（含绿块挨着蓝/橙块）
        if pile is not None:
            ram_cmd = _try_start_ram(pile)
            if ram_cmd is not None:
                return ram_cmd

        # 4. 实在不能撞（例如紧贴安全区或刚撞过一次），还有合法目标就去抓
        if goal is not None and not self.opponent_ahead:
            return self._start_approach(goal)

        if self.phase in ("MOVE_TURN", "MOVE"):
            return self._step_relocate()

        if self.phase == "TURN" and (
            self.expired or abs(wrap_yaw_deg(self.heading - self.yaw)) <= TURN_TOL_DEG
        ):
            return self._enter("SCAN", "LOOK", "scan_settle", 0.12)
        if self.phase == "LOOK" and not self.expired:
            return self._cmd()
        if self.deadline is None or self.expired:
            recall_yaw = self._recall_item_yaw(need_green)
            if recall_yaw is not None:
                self.heading = recall_yaw
                return self._enter("SCAN", "TURN", "recall_item", 1.8, yaw=self.heading, turn=True)
            self.fruitless_sweeps += 1
            if self.fruitless_sweeps > SWEEPS_BEFORE_MOVE:
                if need_green and self.green_unverified:
                    return self._start_revisit()
                return self._start_relocate()
            self.heading = wrap_yaw_deg(self.yaw + SWEEP_STEP_DEG)
            return self._enter("SCAN", "TURN", "search_sweep", SWEEP_TURN_S, yaw=self.heading, turn=True)
        return self._cmd(yaw=self.heading, turn=True)

    # ------------------------------------------------------------------
    # State 2: RAM (opening scatter & mid-game mixed/double-orange break)
    # ------------------------------------------------------------------
    def _abort_ram_near_zone(self) -> ControlCommand:
        """撞向安全区有风险：原地改抓零散块，不再转开 45 度丢掉眼前的物块。"""
        self.opening_done = True
        self.ram_block = (self.now + RAM_BLOCK_S, self.heading)
        return self._rescan("ram_zone_guard")

    def _step_ram(self) -> ControlCommand:
        need_green = self.delivered_ordinary < 1
        found = self._find_ram_target(need_green)
        pile = (found[0], found[1]) if found is not None else None
        if found is not None:
            self.ram_has_blue = found[3]
        charge_pwm = (
            SOFT_RAM_PWM
            if self.soft_ram
            else (SPLIT_RAM_PWM if self.ram_is_split else (MID_RAM_PWM if self.is_mid_ram else RAM_PWM))
        )
        charge_through_s = (
            SOFT_RAM_S
            if self.soft_ram
            else (SPLIT_RAM_S if self.ram_is_split else (MID_RAM_CHARGE_S if self.is_mid_ram else RAM_CHARGE_S))
        )
        max_dur = 1.80 if self.soft_ram else (1.45 if self.ram_is_split else (1.60 if self.is_mid_ram else 2.05))

        if self.phase == "AIM":
            if self.expired:
                self.opening_done = True
                return self._rescan("ram_aim_timeout")
            if pile is not None and self._ram_unsafe(
                self.heading, pile[0], pile[1], has_blue=self.ram_has_blue, allow_soft=True, active=True
            ):
                return self._abort_ram_near_zone()
            if abs(wrap_yaw_deg(self.heading - self.yaw)) > TURN_TOL_DEG:
                return self._cmd(yaw=self.heading, turn=True)
            if pile is None or self.now < self.t0 + 0.10:
                return self._cmd()
            self.ram_through_t = None
            # Keep the opening pile eligible until the charge is completed.
            self.last_pile = pile
            self.last_seen_t = self.now
            self.soft_ram = self._ram_unsafe(
                self.heading, pile[0], pile[1], has_blue=self.ram_has_blue, allow_soft=False, active=True
            )
            charge_pwm = (
                SOFT_RAM_PWM
                if self.soft_ram
                else (SPLIT_RAM_PWM if self.ram_is_split else (MID_RAM_PWM if self.is_mid_ram else RAM_PWM))
            )
            max_dur = 1.80 if self.soft_ram else (1.45 if self.ram_is_split else (1.60 if self.is_mid_ram else 2.05))
            return self._enter(
                "RAM",
                "CHARGE",
                "soft_ram_charge" if self.soft_ram else ("mid_ram_charge" if self.is_mid_ram else "ram_charge"),
                max_dur,
                pwm=charge_pwm,
                yaw=self.heading,
            )

        if self.phase == "CHARGE":
            if self.ram_through_t is None and not self.expired:
                if pile is not None:
                    self.last_pile = pile
                    self.last_seen_t = self.now
                    self.heading = _steer_heading(self.yaw, pile[0])
                    self.soft_ram |= self._ram_unsafe(
                        self.heading, pile[0], pile[1], has_blue=self.ram_has_blue, allow_soft=False, active=True
                    )
                    charge_through_s = (
                        SOFT_RAM_S
                        if self.soft_ram
                        else (SPLIT_RAM_S if self.ram_is_split else (MID_RAM_CHARGE_S if self.is_mid_ram else RAM_CHARGE_S))
                    )
                    # 必须真正冲到堆前（y2>=440）才开始计冲穿时长，不能在 1.2m 外就提前刹车
                    if pile[1] >= 440:
                        self.ram_through_t = self.now + charge_through_s
                    if self.ram_through_t is not None:
                        self.deadline = min(self.t0 + max_dur, self.ram_through_t)
                    else:
                        self.deadline = self.t0 + max_dur
                else:
                    if self.last_pile[1] >= 420:
                        self.ram_through_t = self.now + min(0.32, charge_through_s)
                        self.deadline = min(self.t0 + max_dur, self.ram_through_t)
                    else:
                        self.deadline = min(self.deadline or (self.t0 + max_dur), self.last_seen_t + 0.25)

            ref_pile = pile if pile is not None else self.last_pile
            if any(
                self._ram_unsafe(y, ref_pile[0], ref_pile[1], has_blue=self.ram_has_blue, allow_soft=True, active=True)
                for y in (self.yaw, self.heading)
            ):
                return self._abort_ram_near_zone()
            if self.deadline is not None and self.now < self.deadline:
                charge_pwm = (
                    SOFT_RAM_PWM
                    if self.soft_ram
                    else (SPLIT_RAM_PWM if self.ram_is_split else (MID_RAM_PWM if self.is_mid_ram else RAM_PWM))
                )
                return self._cmd(pwm=charge_pwm, yaw=self.heading)
            if self.ram_through_t is None or self.ram_through_t > (self.deadline or 0.0):
                return self._rescan("ram_pile_lost")
            # Count ONLY completed push-through rams (never 40ms aborted guards!)
            self.ram_count += 1
            self.opening_done = True
            self.fruitless_sweeps = 0
            self._record_ram_spot(self.last_pile[0], self.last_pile[1], not self.ram_is_split)
            return self._enter("RAM", "BRAKE", "ram_charge_done", 0.15)

        if self.phase == "BRAKE":
            if not self.expired:
                return self._cmd()
            self.heading = self.yaw
            return self._enter("RAM", "BACK", "ram_back", RAM_BACK_S, pwm=BACK_PWM, yaw=self.heading)

        # RAM:BACK
        if self.expired:
            return self._rescan("ram_done")
        return self._cmd(pwm=BACK_PWM, yaw=self.heading)

    # ------------------------------------------------------------------
    # State 3: APPROACH
    # ------------------------------------------------------------------
    def _start_approach(self, target: dict) -> ControlCommand:
        self.opening_done = True
        self.target = target
        self.target_bearing = self._bearing(target)
        self.last_seen_t = self.now
        self.turn_goal = None
        self.turn_side = False
        cmd = self._enter("APPROACH", "", "target_locked", 4.0)
        return self._step_approach() if int(target["cid"]) == CID_CORE and int(target["y2"]) >= CAM_DOWN_Y2 else cmd

    def _forget_approach_target(self) -> None:
        if self.target is not None:
            wx, wy = self._to_world(ground_point(_cx(self.target), float(self.target["y2"])))
            self.item_mem = [m for m in self.item_mem if math.hypot(m["x"] - wx, m["y"] - wy) > 0.35]

    def _step_approach(self) -> ControlCommand:
        if self.opponent_ahead:
            return self._rescan("opponent_zone")
        if self.now >= self.t0 + 4.0:
            if self.target is not None and int(self.target["y2"]) >= 400:
                return self._start_recover("approach_timeout")
            # 4 秒还没靠近，多半是在两个目标之间来回切换：这个方位先跳过
            self._note_target_loss(self.target_bearing)
            self._note_target_loss(self.target_bearing)
            return self._rescan("approach_timeout")

        need_green = self.delivered_ordinary < 1
        d = choose_target(self.dets, need_green, self.target, skip=self._is_avoided)
        if d is None:
            if _hazard_blocks_approach(self.target, self.dets, turning_in_place=self.turn_goal is not None):
                self._forget_approach_target()
                return self._start_recover("approach_blue_ahead", turn_away=True)
            if self.target is not None and _near_blue_corridor(self.target, self.dets):
                self._forget_approach_target()
                self._note_target_loss(self.target_bearing)
                return self._turn_away_rescan("target_near_blue", 32.0)
            lost_grace = 0.40 if self.turn_goal is not None else 0.15
            if self.now >= self.last_seen_t + lost_grace:
                self._note_target_loss(self.target_bearing)
                return self._rescan("target_lost")
            if need_green or (self.target is not None and int(self.target["y2"]) >= 460) or any(
                int(b["cid"]) == CID_HAZARD for b in self.dets
            ):
                return self._cmd()
            return self.last_cmd

        self.target = d
        self.target_bearing = self._bearing(d)
        self.last_seen_t = self.now
        err = _cx(d) - 640.0
        if _hazard_blocks_approach(d, self.dets, turning_in_place=abs(err) > 220.0):
            self._forget_approach_target()
            return self._start_recover("approach_blue_ahead", turn_away=True)
        if need_green and (_first_green_mixed_path(d, self.dets) or _green_directly_ahead(d, self.dets)):
            self._note_target_loss(self.target_bearing)
            return self._rescan("first_green_corridor_blocked")
        if int(d["y2"]) >= CAM_DOWN_Y2 and abs(err) <= 140.0:
            self.fruitless_sweeps = 0
            return self._enter("GRAB", "SETTLE", "near_y2", 0.25)

        if abs(err) > 220.0:
            if (
                self.turn_goal is None
                or abs(wrap_yaw_deg(self.turn_goal - self.yaw)) <= TURN_TOL_DEG
                or self.turn_side != (err > 0.0)
            ):
                self.turn_goal = wrap_yaw_deg(
                    self.yaw + _aim_turn_delta(err, comp_deg=AIM_DEADBAND_COMP_DEG)
                )
                self.turn_side = err > 0.0
            return self._cmd(yaw=self.turn_goal, turn=True)

        self.turn_goal = None
        pwm = int(DRIVE_PWM * 0.85) if int(d["y2"]) >= 400 else DRIVE_PWM
        return self._cmd(pwm=pwm, yaw=_steer_heading(self.yaw, _cx(d)))

    # ------------------------------------------------------------------
    # State 4: GRAB (SETTLE -> PUSH -> CHECK)
    # ------------------------------------------------------------------
    def _step_grab(self) -> ControlCommand:
        need_green = self.delivered_ordinary < 1
        if self.phase == "SETTLE":
            if not self.expired:
                return self._cmd()
            self.grab_ready_t = self.t0 + 0.25
            self.heading = wrap_yaw_deg(self.yaw + LEFT_BIAS_DEG)
            self.grab_invalid_hits = 0
            self.last_frame_t = -1.0
            self._enter("GRAB", "PUSH", "cam_settled", 1.25, yaw=self.heading)

        if self.expired:
            if need_green and self.grab_invalid_hits:
                return self._start_recover("illegal_load")
            if self.phase == "CHECK":
                reason = "illegal_load" if self.grab_invalid_hits >= 3 else "empty_close"
                return self._start_recover(reason)
            return self._start_recover("grab_timeout")

        closed = self.phase == "CHECK"
        if not closed and self._grab_push_t0 != self.t0:
            self._grab_push_t0 = self.t0
            self.grab_boost_pwm = 0
            self._grab_ref = None
        cur_push_pwm = min(10400, PUSH_PWM + self.grab_boost_pwm)
        min_frame_t = (self.t0 + 0.35) if closed else self.grab_ready_t
        if not (min_frame_t <= self.frame_t <= self.now) or self.frame_t <= self.last_frame_t:
            stop = closed or (need_green and (self.grab_invalid_hits or self.last_frame_t < self.grab_ready_t))
            return self._cmd(pwm=0 if stop else cur_push_pwm, yaw=self.heading if not closed else self.yaw)
        self.last_frame_t = self.frame_t

        def in_pocket(d: dict, *, strict: bool = False) -> bool:
            if closed:
                return in_closed_box(d, strict_first_green=strict)
            return in_gray_pocket(d, closed=False, strict_first_green=strict)

        box_dets = [
            d for d in self.dets if in_pocket(d, strict=need_green)
        ]
        green_in_pocket = need_green and any(int(d["cid"]) == CID_ORDINARY and in_pocket(d) for d in box_dets)
        if closed or need_green:
            box_dets = drop_duplicates(box_dets)
        inside = [int(d["cid"]) for d in box_dets]
        # Hard safety rule: ANY light-blue hazard inside pocket -> immediately open 63 deg & RECOVER!
        if CID_HAZARD in inside:
            return self._start_recover("blue_after_close" if closed else "blue_in_box")

        cargo = legal_load(inside, need_green)
        if need_green and (self.grab_invalid_hits or (inside and cargo is None)):
            # Once observed, an extra block can be occluded by the target or the teeth.
            # Hold position and never close/confirm on disappearance alone.
            if inside and cargo is None:
                self.grab_invalid_hits += 1
                strong = [int(d["cid"]) for d in box_dets if float(d.get("score", 1.0)) >= 0.25]
                if (strong and legal_load(strong, True) is None) or self.grab_invalid_hits >= 2:
                    return self._start_recover("illegal_load")
            return self._cmd()
        if need_green and not green_in_pocket:
            inside, cargo = [], None
        if inside and cargo is None:
            self.grab_invalid_hits += 1
        else:
            self.grab_invalid_hits = 0

        if not closed:
            if self.grab_invalid_hits > 0:
                if self.grab_invalid_hits >= 3:
                    return self._start_recover("illegal_load")
                return self._cmd()
            if not inside:
                allowed = (CID_ORDINARY,) if need_green else (CID_ORDINARY, CID_CORE, CID_CASUALTY)
                cands = [
                    d
                    for d in self.dets
                    if int(d["cid"]) in allowed and 180.0 <= _cx(d) <= 1100.0 and 40 <= int(d["y2"]) <= 715
                ]
                best = max(cands, key=lambda d: int(d["y2"]), default=None)
                if best is not None and not self.expired:
                    by2 = int(best["y2"])
                    if self._grab_ref is None:
                        self._grab_ref = (self.now, by2, 1)
                    else:
                        rt, ry2, rn = self._grab_ref
                        rn += 1
                        if self.now - rt >= 0.24 and rn >= 3:
                            if by2 - ry2 < 16:
                                self.grab_boost_pwm = min(PUSH_BOOST_MAX_PWM, self.grab_boost_pwm + 1100)
                                if self.deadline is not None:
                                    self.deadline = min(
                                        self.t0 + GRAB_PUSH_EXT_MAX_S,
                                        max(self.deadline, self.now + 0.45),
                                    )
                            elif by2 - ry2 >= 30 and self.grab_boost_pwm > 0:
                                self.grab_boost_pwm = max(0, self.grab_boost_pwm - 1100)
                            self._grab_ref = (self.now, by2, 0)
                        else:
                            self._grab_ref = (rt, ry2, rn)
                steer_x = 640.0 + 0.55 * (_cx(best) - 640.0) if best is not None else None
                cmd_yaw = _steer_heading(self.yaw, steer_x) if steer_x is not None else self.heading
                return self._cmd(pwm=min(10400, PUSH_PWM + self.grab_boost_pwm), yaw=cmd_yaw)

            # Legal block(s) reached open pocket -> close to 92 deg and verify!
            self.grab_prev_cargo = None
            self.grab_invalid_hits = 0
            self.deliver_retries = 0
            self.deliver_detours = 0
            self.repush_count = 0
            self.revisiting = False
            self.clear_moves = 0
            self.side_step_m = 0.0
            self.door_checked = False
            self.close_backoff_done = False
            return self._enter("GRAB", "CHECK", "item_in_box", 1.10)

        # GRAB:CHECK (plow closed at 88 deg, require 2 consecutive fresh frames with same legal cargo)
        if cargo is not None and cargo == self.grab_prev_cargo:
            self.illegal_streak = 0
            self.carry_t = self.now
            self.carrying_cid = cargo
            self.carrying_cids = tuple(sorted(set(inside)))
            # 清理刚抓起位置周围的旧记忆，避免送完回头找空气
            self.item_mem = [
                m for m in self.item_mem
                if math.hypot(m["x"] - self.odo_x, m["y"] - self.odo_y) > 0.35
            ]
            return self._start_deliver("carry_confirmed")
        self.grab_prev_cargo = cargo
        return self._cmd()

    # ------------------------------------------------------------------
    # State 5: DELIVER
    #   TURN_HOME -> APPROACH_ZONE -> RAMP_PUSH -> UNLOAD -> RETREAT (-> VERIFY) -> UTURN
    #   (+ DETOUR_BACK / DETOUR_TURN / DETOUR_SIDE for hazard avoidance)
    # ------------------------------------------------------------------
    def _select_best_home_zone(self, zones: list[dict]) -> dict:
        """Pick the candidate best aligned with nominal home_zone_yaw (rejects corner pull)."""
        nom_home = compute_home_zone_yaw(self.mcu_zone, self.alliance)

        def _score(z: dict) -> float:
            est_yaw = wrap_yaw_deg(self.yaw + _aim_turn_delta(_cx(z) - 640.0))
            ang_err = abs(wrap_yaw_deg(est_yaw - nom_home))
            area = float((int(z["x2"]) - int(z["x1"])) * (int(z["y2"]) - int(z["y1"])))
            div_bonus = 25000.0 if z.get("div_xy") is not None else 0.0
            return area + div_bonus - 2500.0 * ang_err

        return max(zones, key=_score)

    def _update_home_zone_yaw_from_sight(self, zone: dict, *, hold_deg: float = 0.0) -> None:
        """看到己方安全区时微调回家航向，偏离场地法线的幅度随距离收紧。

        远处最多偏 28 度（不被角落的安全区带跑）；进入中近距后不超过到位容差；退回重试过则锁定法线，
        否则 TURN_HOME 会斜着提前结束，到坡前又因 oblique_entry 退回，循环不止。
        """
        nom_home = compute_home_zone_yaw(self.mcu_zone, self.alliance)
        if self.deliver_retries > 0:
            self.home_zone_yaw = nom_home
            return
        limit = HOME_YAW_CLAMP_DEG if int(zone["y2"]) < HOME_AIM_FAR_Y2 else TURN_TOL_DEG
        held = wrap_yaw_deg(self.home_zone_yaw - nom_home)
        if abs(held) > limit:
            self.home_zone_yaw = wrap_yaw_deg(nom_home + math.copysign(limit, held))
        if hold_deg > 0.0 and self.home_zone_yaw != nom_home and self._zone_side_unknown(zone):
            return    # 转向途中已有目标，分不清左右的框不再改它，免得目标来回跳、反复刹车起转
        cx_err = self._zone_aim_x(zone) - 640.0
        est_yaw = wrap_yaw_deg(self.yaw + _aim_turn_delta(cx_err))
        if abs(wrap_yaw_deg(est_yaw - nom_home)) > HOME_YAW_CLAMP_DEG + 12.0:
            return
        if abs(cx_err) > 150.0 or int(zone["x1"]) <= 40 or int(zone["x2"]) >= 1240:
            offset = max(-limit, min(limit, wrap_yaw_deg(est_yaw - nom_home)))
            new_yaw = wrap_yaw_deg(nom_home + offset)
            if abs(wrap_yaw_deg(new_yaw - self.home_zone_yaw)) > hold_deg:
                self.home_zone_yaw = new_yaw

    def _try_clear_hazard_turn(self, goal_yaw: float) -> ControlCommand | None:
        """原地转到 goal_yaw 会把记住的蓝块扫到车旁或安全区时，仅允许最多 1 次短促柔和倒车让开，绝不朝侧方盲目向前开出场外。"""
        if self.clear_moves >= 1 or not self._turn_sweeps_hazard(goal_yaw):
            return None
        if not self._turn_sweeps_hazard(goal_yaw, -0.30):
            self.clear_moves += 1
            self.clear_pwm, self.heading = BACK_PWM, self.yaw
            return self._enter(
                "DELIVER", "CLEAR", "clear_hazard_sweep", 0.45, pwm=BACK_PWM, yaw=self.heading
            )
        return None

    def _start_deliver(self, reason: str, *, aim_override: float | None = None) -> ControlCommand:
        if self.state != "DELIVER":
            self.detour_sign = None
            self.detour_flipped = False
            self.staging_blocked_odo = None
        nom_home = compute_home_zone_yaw(self.mcu_zone, self.alliance)
        if aim_override is not None and abs(wrap_yaw_deg(aim_override - nom_home)) <= HOME_YAW_CLAMP_DEG:
            self.home_zone_yaw = wrap_yaw_deg(aim_override)
        else:
            self.home_zone_yaw = nom_home
        self.plow_prelifted = False
        self.near_zone_slow = False
        self.zone_aim_yaw = None
        self.zone_aim_axis = False
        self.zone_aim_rounds = 0
        self.no_zone_since = None
        self.zone_scan_leg = 0
        self.zone_scan_t0 = None
        self.last_zone_box = None
        self.last_zone_seen_t = None
        self.zone_jump_since = None
        self.deliver_hazard_hits = 0
        self.repushing = False
        self.repush_target = None
        self._clear_side_step()
        self.mixed_hits = 0
        self.mixed_frame_t = -1e9
        self._reset_drop_check()
        clear_cmd = self._try_clear_hazard_turn(self.home_zone_yaw)
        if clear_cmd is not None:
            return clear_cmd
        return self._enter(
            "DELIVER", "TURN_HOME", reason, 3.0, yaw=self.home_zone_yaw, turn=True
        )

    def _start_revisit(self) -> ControlCommand:
        """首绿可能早已入舱只是没看清：找不到新绿块时回去复查，免得一直空转到终场。

        车上没有物块；是否入舱仍由画面判定，压在围栏上的则就地补推。
        """
        self.green_unverified = False
        self.fruitless_sweeps = 0
        self.carrying_cid, self.carrying_cids = CID_ORDINARY, (CID_ORDINARY,)
        self.deliver_retries = self.deliver_detours = 0
        self.repush_count = self.clear_moves = 0
        self.side_step_m = 0.0
        self.close_backoff_done = False
        self.revisiting = True
        return self._start_deliver("revisit_first_green")

    def _start_load_check(self, reason: str) -> ControlCommand:
        """落框停车、低头确认物块还在框里，顺便看车旁有没有蓝块。"""
        if self.revisiting:
            return self._start_deliver(reason)    # 车上本来就没有物块，不用检查
        self.load_empty_hits = 0
        self.load_invalid_hits = 0
        self.load_invalid_seen = False
        self.load_check_fresh = 0
        self.grab_prev_cargo = None
        self.last_frame_t = -1.0
        self.plow_prelifted = False
        return self._enter("DELIVER", "LOAD_CHECK", reason, LOAD_CHECK_S)

    def _step_load_check(self) -> ControlCommand:
        min_frame_t = max(self._cam_ready_t, self.t0 + CAM_SETTLE_S + 0.05)
        if min_frame_t <= self.frame_t <= self.now and self.frame_t > self.last_frame_t:
            cmd = self._check_load_frame()
            if cmd is not None:
                return cmd
        if self.expired:
            if self.load_invalid_seen:
                return self._start_recover("illegal_load")
            # 没见过蓝块且框一直合着、也没有连续空框：不要在安全区门口盲目扔货，直接继续送
            if not self.plow_prelifted and self.carrying_cid is not None and self.load_empty_hits < LOAD_EMPTY_FRAMES:
                self._mark_load_checked()
                return self._resume_delivery_after_load_check("load_assumed")
            return self._start_recover("load_unclear")
        return self._cmd()

    def _check_load_frame(self) -> ControlCommand | None:
        self.last_frame_t = self.frame_t
        self.load_check_fresh += 1
        need_green = self.delivered_ordinary < 1
        inside = [int(d["cid"]) for d in drop_duplicates([
            d for d in self.dets if in_closed_box(d, strict_first_green=need_green)
        ])]
        if CID_HAZARD in inside:
            return self._start_recover("blue_after_close")
        side_hazard = any(
            int(d["cid"]) == CID_HAZARD and float(d.get("score") or 1.0) >= 0.25 and int(d["y2"]) >= 240
            for d in self.dets
        )
        cargo = legal_load(inside, need_green)
        if inside and cargo is None:
            self.load_invalid_seen = True
            self.load_invalid_hits += 1
            self.load_empty_hits = 0
            self.grab_prev_cargo = None
            if self.load_invalid_hits >= 2:
                return self._start_recover("illegal_load")
            return None
        self.load_invalid_hits = 0
        if cargo is not None and cargo == self.grab_prev_cargo:
            self.load_invalid_seen = False
            self._mark_load_checked()
            self.carrying_cid, self.carrying_cids = cargo, tuple(sorted(set(inside)))
            if side_hazard:
                return self._handle_deliver_retry("hazard_beside", detour=True)
            return self._resume_delivery_after_load_check("load_confirmed")
        self.grab_prev_cargo = cargo
        if self.load_invalid_seen:
            return None
        if side_hazard:
            self._mark_load_checked()
            return self._handle_deliver_retry("hazard_beside", detour=True)
        # 仅做车旁蓝块复查（全程未抬框）：连看 3 帧确认没有蓝块就立刻继续推，不因黑块阴影漏检误弃货
        if self.reason == "hazard_side_check" and self.load_check_fresh >= 3 and not inside:
            self._mark_load_checked()
            return self._resume_delivery_after_load_check("hazard_side_clear")
        self.load_empty_hits = 0 if inside else self.load_empty_hits + 1
        if self.load_empty_hits >= LOAD_EMPTY_FRAMES:
            self.carrying_cid, self.carrying_cids = None, ()
            return self._rescan("load_lost")
        return None

    def _mark_load_checked(self) -> None:
        self.load_checked_t, self.load_checked_odo = self.now, self.odo_path

    def _hazard_in_path(self, zone: dict | None) -> bool:
        """上坡路上是否有蓝块挡着；低头确认过车旁没事后，中心在车头推物宽度之外的蓝块不再算挡路。"""
        return _hazard_blocks_delivery(
            self.dets, home_zone=zone, off_axis_deg=self._off_axis_deg(self.yaw),
            close_only=self.phase == "APPROACH_ZONE" and self.last_cmd.mode == CTRL_MODE_TURN_YAW,
            max_center_m=FRONT_HALF_M if self.door_checked else None,
        )

    def _side_check_due(self) -> bool:
        """上坡前是否还要低头看车旁蓝块。高位画面会一直看到同一块静止蓝块，看过没事就不再重复低头。"""
        if self.door_checked or self.hazard_close_t <= max(self.load_checked_t, self.carry_t):
            return False
        return (
            self.now - self.load_checked_t >= SIDE_CHECK_GAP_S
            or self.odo_path - self.load_checked_odo >= SIDE_CHECK_GAP_M
        )

    def _resume_delivery_after_load_check(self, reason: str) -> ControlCommand:
        """低头确认没问题后：车身已基本正对安全区就直接进 APPROACH_ZONE，仍斜着（如刚横移完）则先转正。"""
        if self.last_zone_box is not None and self._rim_distance(self.last_zone_box) <= SIDE_CHECK_MAX_M:
            self.door_checked = True
        if (
            abs(wrap_yaw_deg(self.home_zone_yaw - self.yaw)) <= 25.0
            and abs(self._off_axis_deg(self.yaw)) <= SQUARE_MAX_OFF_DEG
        ):
            self.no_zone_since = None
            self.zone_scan_leg = 0
            self.zone_scan_t0 = None
            self.deliver_hazard_hits = 0
            return self._enter(
                "DELIVER",
                "APPROACH_ZONE",
                reason,
                6.0,
                pwm=0,
                yaw=wrap_yaw_deg(self.home_zone_yaw + LEFT_BIAS_DEG),
            )
        return self._start_deliver(reason)

    def _handle_deliver_retry(
        self, reason: str, *, detour: bool = False, blocker: dict | None = None
    ) -> ControlCommand:
        """Retry delivery or detour; if retries exhausted, ALWAYS recover via RECOVER (never STOPPED)."""
        if detour:
            self.deliver_detours += 1
            self.door_checked = False    # 绕行后换了位置，车旁要重新看
        else:
            self.deliver_retries += 1
        if self.deliver_retries > 2 or self.deliver_detours > 3:
            if detour and self.last_zone_box is not None and self._rim_distance(self.last_zone_box) <= SIDE_CHECK_MAX_M:
                self.bay_blocked[self.carrying_cid == CID_CASUALTY] = self.now + BAY_BLOCK_S
            return self._start_recover(f"deliver_exhausted_{reason}", turn_away=True)
        phase, back_s = ("DETOUR_BACK", 0.40) if detour else ("RETRY_BACK", 0.55)
        if not detour:
            self.side_back_goal = None
            if self.side_back_m > 0.0:
                self.side_back_goal = self.odo_signed - self.side_back_m
                back_speed = abs(BACK_PWM) * ODOM_MPS_PER_PWM * self.speed_scale
                back_s = max(back_s, ODOM_LAG_S + 0.5 * ODOM_RAMP_S + self.side_back_m / back_speed)
        if detour and self.detour_sign is None:
            if blocker is None:
                blocker = max(
                    (d for d in self.dets if int(d["cid"]) == CID_HAZARD), key=lambda d: int(d["y2"]), default=None
                )
            lateral = 0.0 if blocker is None else (
                self._home_lateral(ground_point(_cx(blocker), float(blocker["y2"])))
                - self._home_lateral((0.0, 0.0))
            )
            self.detour_sign = 1.0 if lateral >= 0.0 else -1.0
        return self._start_back_off(phase, reason, back_s)

    def _off_axis_deg(self, yaw: float) -> float:
        """航向相对“正对己方安全区”的偏角，左正右负。"""
        return wrap_yaw_deg(yaw - compute_home_zone_yaw(self.mcu_zone, self.alliance))

    def _bay_ground_offset(self, zone: dict) -> tuple[float, float] | None:
        """计算目标舱前沿中心相对相机的安全区坐标系偏移 (dx_east_m, dy_north_m)。

        dx_east_m < 0 表示目标舱在车左侧（需向左横移），> 0 表示在车右侧；dy_north_m 为离紫边墙面的垂直距离。
        直接由当前可见框与航向角解算，零里程累积漂移。
        """
        if self._zone_side_unknown(zone):
            return None    # 两侧都在画面内、跨度却不够一个安全区：分不清看到的是哪一半
        off_deg = self._off_axis_deg(self.yaw)
        line = zone_front_line(zone, off_deg)
        s_target = (0.75 if self.carrying_cid == CID_CASUALTY else 0.25) * ZONE_WIDTH_M
        pt_cam: tuple[float, float] | None = None
        if line.div is not None:
            ds = s_target - 0.5 * ZONE_WIDTH_M
            pt_cam = (line.div[0] - ds * line.sin_t, line.div[1] + ds * line.cos_t)
        elif not (line.left_true and line.right_true) and self._fresh_zone_anchor():
            return (
                self.zone_anchor[0] + s_target - self._home_lateral((0.0, 0.0)),
                self._along_home(line.near) - self._along_home((0.0, 0.0)),
            )
        elif line.left_true:     # 右侧被画面切掉时，左端就是安全区的西外角（左舱左边界）
            ds = s_target
            pt_cam = (line.left[0] - ds * line.sin_t, line.left[1] + ds * line.cos_t)
        elif line.right_true:    # 左侧被画面切掉时，右端就是安全区的东外角（右舱右边界）
            ds = s_target - ZONE_WIDTH_M
            pt_cam = (line.right[0] - ds * line.sin_t, line.right[1] + ds * line.cos_t)
        else:
            aim_x = self._zone_aim_x(zone)
            pt_cam = ground_point(aim_x, zone_rim_y_at(zone, aim_x, off_deg))
        rad = math.radians(off_deg)
        dx_east = -math.sin(rad) * pt_cam[0] + math.cos(rad) * pt_cam[1]
        dy_north = math.cos(rad) * pt_cam[0] + math.sin(rad) * pt_cam[1]
        return dx_east, dy_north

    def _plan_side_step(self, zone: dict, off_signed: float) -> None:
        """接近与横移用同一个舱位坐标。"""
        self._set_side_step(*self._approach_ground_offset(zone))

    def _set_side_step(self, dx: float, depth: float) -> None:
        self.side_step_m = math.copysign(min(SIDE_STEP_MAX_M, abs(dx)), dx) if abs(dx) > 0.14 else 0.0
        self.side_goal_lateral = self._home_lateral((0.0, 0.0)) + self.side_step_m if self.side_step_m else None
        normal_component = max(0.50, math.cos(math.radians(self._off_axis_deg(self.yaw))))
        self.side_back_m = min(0.52, max(0.0, AXIS_STAGING_M - depth) / normal_component)

    def _clear_side_step(self) -> None:
        self.side_step_m = 0.0
        self.side_goal_lateral = None
        self.side_back_m = 0.0
        self.side_back_goal = None

    def _stage_lateral(self, dx: float, depth: float) -> ControlCommand:
        if self.staging_blocked_odo is not None and self.odo_path - self.staging_blocked_odo < 0.30:
            return self._handle_deliver_retry("staging_side_blocked", detour=True)
        self._set_side_step(dx, depth)
        return self._handle_deliver_retry("staging_side_step", detour=False)

    def _fresh_zone_anchor(self) -> bool:
        anchor = self.zone_anchor
        return anchor is not None and (
            self.now - anchor[1] <= ZONE_ANCHOR_MAX_S and self.odo_path - anchor[2] <= ZONE_ANCHOR_MAX_M
        )

    def _remembered_bay_offset(self) -> tuple[float, float] | None:
        rim = self.home_rim_world
        if rim is None or self.now - rim[3] > 18.0 or self.odo_path - rim[4] > 4.0:
            return None
        bay = 0.75 if self.carrying_cid == CID_CASUALTY else 0.25
        left = self.zone_anchor[0] if self._fresh_zone_anchor() else rim[1]
        return left + bay * (rim[2] - rim[1]) - self._home_lateral((0.0, 0.0)), rim[0] - self._along_home((0.0, 0.0))

    def _approach_ground_offset(self, zone: dict) -> tuple[float, float]:
        off = self._off_axis_deg(self.yaw)
        bay = self._bay_ground_offset(zone) if abs(off) <= 60.0 else None
        if bay is not None:
            return bay
        memory = self._remembered_bay_offset()
        if memory is not None:
            return memory
        # A clipped edge can guide a move to the staging area even before we can identify the bay.
        pt = ground_point(_cx(zone), float(zone["y2"]))
        return self._home_lateral(pt) - self._home_lateral((0.0, 0.0)), self._along_home(pt) - self._along_home((0.0, 0.0))

    def _approach_heading(self, yaw: float, limit: float = AXIS_MAX_DEG) -> float:
        off = self._off_axis_deg(yaw)
        return wrap_yaw_deg(yaw - off + max(-limit, min(limit, off)))

    def _axis_heading(self, dx: float, depth: float, *, limit: float = AXIS_MAX_DEG) -> float:
        lead = -math.degrees(math.atan2(dx, max(AXIS_STAGING_M, depth - AXIS_STAGING_M)))
        return self._approach_heading(compute_home_zone_yaw(self.mcu_zone, self.alliance) + lead, limit)

    def _drive_to_axis(self, heading: float, *, near_zone: dict | None = None) -> ControlCommand:
        self.plow_prelifted = False
        if abs(wrap_yaw_deg(heading - self.yaw)) > TURN_TOL_DEG:
            self.zone_aim_yaw, self.zone_aim_t0, self.zone_aim_axis = heading, self.now, True
            return self._cmd(yaw=heading, turn=True)
        drive_yaw = self._approach_heading(heading + LEFT_BIAS_DEG)
        if near_zone is not None and self.delivered_ordinary < 1:
            blocker = self._first_green_blocker(near_zone, goal_yaw=drive_yaw)
            if blocker is not None:
                return self._handle_deliver_retry("wrong_item_ahead", detour=True, blocker=blocker)
        near_pwm = CASUALTY_NEAR_ZONE_PWM if self.carrying_cid == CID_CASUALTY else NEAR_ZONE_PWM
        return self._cmd(pwm=near_pwm if self.near_zone_slow else APPROACH_ZONE_PWM, yaw=drive_yaw)

    def _side_rim_ahead(self) -> dict | None:
        sideways = abs(self._off_axis_deg(self.yaw)) >= 82.0
        stop_m = 0.48 if sideways else SIDE_RIM_STOP_M
        half_m = FRONT_HALF_M - 0.03 if sideways else FRONT_HALF_M + 0.04
        close = []
        for zone in self.dets:
            if int(zone["cid"]) != self.home_cid:
                continue
            x1, x2 = zone.get("visible_x", (zone["x1"], zone["x2"]))
            edge = min(max(640.0, float(x1)), float(x2))
            forward, lateral = ground_point(edge, float(zone["y2"]))
            if forward <= stop_m and abs(lateral) <= half_m:
                close.append(zone)
        return max(close, key=lambda zone: int(zone["y2"]), default=None)

    def _filter_plausible_home_zones(self) -> list[dict]:
        zones = [
            d for d in self.dets
            if int(d["cid"]) == self.home_cid and int(d["x2"]) - int(d["x1"]) >= 180
        ]
        if not zones or self.last_zone_box is None:
            return zones
        prev = self.last_zone_box
        prev_h = max(1, int(prev["y2"]) - int(prev["y1"]))
        ref_t = self.zone_jump_since if self.zone_jump_since is not None else self.now
        age = max(0.0, ref_t - (self.last_zone_seen_t or ref_t))
        max_jump = 200.0 + 400.0 * age
        plausible: list[dict] = []
        for z in zones:
            zh = int(z["y2"]) - int(z["y1"])
            if int(z["y2"]) - int(prev["y2"]) > max_jump and zh > 2 * prev_h:
                if self.zone_jump_since is None:
                    self.zone_jump_since = self.now
            else:
                plausible.append(z)
        return plausible

    def _check_drop_verification(self) -> None:
        if self.frame_t <= self.last_frame_t or not (0.0 <= self.now - self.frame_t <= 0.22):
            return
        self.last_frame_t = self.frame_t
        for cid in self.carrying_cids or ((self.carrying_cid,) if self.carrying_cid is not None else ()):
            hit = item_in_target_bay(
                self.dets, self.home_cid, cid, off_axis_deg=self._off_axis_deg(self.yaw)
            )
            self._bay_hits[cid] = self._bay_hits.get(cid, 0) + 1 if hit else 0
            if self._bay_hits[cid] >= 2:
                self.verified_cids.add(cid)
        self.slot_hits = max(self._bay_hits.values(), default=0)
        self.drop_verified = bool(self.verified_cids)

    def _reset_drop_check(self) -> None:
        self.slot_hits = 0
        self.drop_verified = False
        self._bay_hits = {}
        self.verified_cids = set()

    def _start_ramp_push(self, zone: dict, reason: str, max_s: float) -> ControlCommand:
        if self.delivered_ordinary < 1 and not self.repushing and not self.revisiting:
            blocker = self._first_green_blocker(zone, goal_yaw=self.commit_yaw)
            if blocker is not None:
                return self._handle_deliver_retry("wrong_item_ahead", detour=True, blocker=blocker)
        self.plow_prelifted = True
        self._rim_t = self.now
        self.rim_left_m = self._rim_distance(zone) if int(zone["y2"]) < RIM_TRUST_Y2 else RIM_BLIND_M
        self._last_rim_y2 = int(zone["y2"])
        self.push_boost_pwm = 0
        self.push_stall_hits = 0
        self._push_ref = (self.now, self.rim_left_m, 0)
        pwm = CASUALTY_RAMP_PWM if self.carrying_cid == CID_CASUALTY else RAMP_PWM
        return self._enter("DELIVER", "RAMP_PUSH", reason, max_s, pwm=pwm, yaw=self.commit_yaw)

    def _push_stop_m(self) -> float:
        """停推时相机到前沿的目标距离。"""
        extra = REPUSH_EXTRA_M * self.repush_count if self.repushing else 0.0
        return PUSHER_M - RIM_WIDTH_M - PUSH_INSIDE_M - extra

    def _update_rim_distance(self) -> bool:
        """推坡途中前沿看得见就用真实画面距离，出了画面才改用里程推算；返回本帧是否由视觉直接观测。"""
        dt = min(0.25, max(0.0, self.now - self._rim_t))
        self._rim_t = self.now
        pred = self.rim_left_m - max(0.0, self.v_est) * dt
        vis_candidates = [
            z for z in self.dets
            if int(z["cid"]) == self.home_cid
            and int(z["y2"]) < RIM_TRUST_Y2
            and int(z["x1"]) < 640 < int(z["x2"])
        ]
        if vis_candidates:
            z = max(vis_candidates, key=lambda d: int(d["y2"]))
            zy2 = int(z["y2"])
            seen = self._rim_distance(z) - max(0.0, self.v_est) * max(0.0, self.now - self.frame_t)
            # 只要框底没有突然大幅上跳（未退化成只框远端紫边），即使车轮被卡住导致 seen >> pred 也必须采信真实视觉
            if abs(seen - pred) <= 0.15 or zy2 >= self._last_rim_y2 - 45:
                self._last_rim_y2 = zy2
                self.rim_left_m = seen
                return True
        self.rim_left_m = pred
        return False

    def _find_stranded(self) -> dict | None:
        """卸货后仍停在坡前或围栏上的物块；位置合适且附近没有蓝块时返回它，用于就地补推。"""
        zones = [d for d in self.dets if int(d["cid"]) == self.home_cid and int(d["y2"]) < 700]
        if not zones or self.repush_count >= REPUSH_LIMIT:
            return None
        zone = max(zones, key=lambda d: int(d["x2"]) - int(d["x1"]))
        if self._zone_side_unknown(zone):
            return None
        line = zone_front_line(zone, self._off_axis_deg(self.yaw))
        hazards = [
            ground_point(_cx(d), float(d["y2"])) for d in self.dets
            if int(d["cid"]) == CID_HAZARD and float(d.get("score") or 1.0) >= 0.25
        ]
        best = None
        for d in self.dets:
            if int(d["cid"]) not in self.carrying_cids:
                continue
            pt = ground_point(_cx(d), float(d["y2"]))
            along, depth = line.from_left(pt), line.depth(pt)
            if along is None or not -0.12 <= depth <= 0.12:
                continue
            low = 0.5 * ZONE_WIDTH_M if int(d["cid"]) == CID_CASUALTY else 0.0
            if not low + 0.05 <= along <= low + 0.5 * ZONE_WIDTH_M - 0.05:
                continue
            slope = pt[1] / pt[0]
            if abs(math.degrees(math.atan(slope))) > REPUSH_MAX_ANGLE_DEG:
                continue
            if any(
                h[0] <= pt[0] + REPUSH_HAZARD_M and abs(h[1] - slope * h[0]) <= REPUSH_HAZARD_M + 0.03
                for h in hazards
            ):
                continue
            # 伤员只能单块补推，路线上有别的物块就不补推
            others = [o for o in self.dets if o is not d and int(o["cid"]) in ITEM_CIDS]
            if int(d["cid"]) == CID_CASUALTY and any(
                abs(p[1] - slope * p[0]) <= 0.18 and p[0] <= pt[0] + 0.10
                for p in (ground_point(_cx(o), float(o["y2"])) for o in others)
            ):
                continue
            if best is None or abs(_cx(d) - 640.0) < abs(_cx(best) - 640.0):
                best = d
        if best is None:
            return None
        return {"item": best, "zone": zone}

    def _verify_failed(self) -> ControlCommand:
        found = self._find_stranded()
        if found is None:
            return self._start_uturn("verify_done")
        target = found["item"]
        angle = math.degrees(math.atan((_cx(target) - 640.0) / FOCAL_PX))
        commit_yaw = wrap_yaw_deg(self.yaw - angle + LEFT_BIAS_DEG)
        if self.delivered_ordinary < 1 and self._first_green_blocker(
            found["zone"], goal_yaw=commit_yaw, allowed_item=target
        ) is not None:
            return self._start_uturn("verify_done")
        self.repush_count += 1
        self.repushing = True
        self.repush_target = target
        self.commit_yaw = commit_yaw
        self.deliver_hazard_hits = 0
        return self._start_ramp_push(found["zone"], "repush_stranded", REPUSH_MAX_S)

    def _start_retreat(self, reason: str) -> ControlCommand:
        self.last_frame_t = -1.0
        self._retreat_first = None
        self._retreat_last = None
        self._retreat_extended = False
        self._retreat_view_t = None
        return self._enter(
            "DELIVER", "RETREAT", reason, RETREAT_STRAIGHT_S, pwm=RETREAT_PWM, yaw=self.retreat_yaw
        )

    def _track_retreat_motion(self) -> None:
        zone = max(
            (d for d in self.dets if int(d["cid"]) == self.home_cid),
            key=lambda d: int(d["x2"]) - int(d["x1"]),
            default=None,
        )
        if zone is None:
            return
        snap = {"t": self.frame_t, "y1": int(zone["y1"]), "y2": int(zone["y2"])}
        if self._retreat_first is None:
            self._retreat_first = snap
        self._retreat_last = snap

    def _retreat_stuck(self) -> bool:
        """倒车期间安全区画面基本没变，或仍压在紫边上，说明车没有退出来。"""
        first, last = self._retreat_first, self._retreat_last
        if first is None or last is None or self.now - last["t"] > 0.30:
            return False
        static = (
            last["t"] - first["t"] >= 0.45
            and abs(last["y1"] - first["y1"]) <= RETREAT_STATIC_PX
            and abs(last["y2"] - first["y2"]) <= RETREAT_STATIC_PX
        )
        return static or last["y2"] >= 690

    def _retreat_needs_wider_view(self) -> bool:
        """卸货未确认且安全区左右被画面切掉时，允许多倒一小段；看全或到时即停。"""
        if self.drop_verified:
            return False
        if self._retreat_view_t is None:
            self._retreat_view_t = self.now
            self.deadline = self.now + RETREAT_VIEW_S    # 安全计时器随之顺延
            self.expired = False
        if self.now - self._retreat_view_t >= RETREAT_VIEW_S:
            return False
        return any(
            int(d["cid"]) == self.home_cid and d.get("half") is None
            and (int(d["x1"]) <= 4 or int(d["x2"]) >= 1276)
            for d in self.dets
        )

    def _retreat_rim_m(self, d: dict) -> float:
        """退坡时能用来确认入舱的安全区离相机多远（补上画面延迟）；看不清或还没退下紫边时返回 0。"""
        x1, x2 = int(d["x1"]), int(d["x2"])
        if int(d["cid"]) != self.home_cid or int(d["y2"]) >= VERIFY_CLEAR_Y2 or x2 - x1 < 380:
            return 0.0
        if not (d.get("div_xy") is not None or d.get("full_sure") or d.get("half_sure") or x1 > 8 or x2 < 1272):
            return 0.0    # 左右都被画面切掉又看不到隔板，停下来也分不清左右舱
        lag = min(0.22, max(0.0, self.now - self.frame_t))
        return self._rim_distance(d) + max(0.0, -self.v_est) * lag

    def _start_uturn(self, reason: str) -> ControlCommand:
        self.uturn_yaw = wrap_yaw_deg(self.retreat_yaw + 180.0)
        return self._enter("DELIVER", "UTURN", reason, 2.5, yaw=self.uturn_yaw, turn=True)

    def _finish_delivery_cycle(self, reason: str) -> ControlCommand:
        cid = self.carrying_cid
        self.carrying_cid = None
        self.carrying_cids = ()
        self.revisiting = False
        if not self.drop_verified or cid is None:
            if cid == CID_ORDINARY and self.delivered_ordinary < 1:
                self.green_unverified, self.green_unverified_t = True, self.now
            return self._rescan("drop_unverified")
        self.completed_cycles[cid] = self.completed_cycles.get(cid, 0) + 1
        # 只有绿块本身被看到落在左舱才计数；同车黑块被确认不能代替绿块
        if CID_ORDINARY in self.verified_cids:
            self.delivered_ordinary += 1
        return self._rescan(reason)

    def _step_deliver(self) -> ControlCommand:
        strict_transport = self.delivered_ordinary < 1 and not self.revisiting
        side_drive = self.phase in ("DETOUR_SIDE", "SIDE_DRIVE") or (
            self.phase in ("DETOUR_TURN", "SIDE_TURN")
            and abs(wrap_yaw_deg(self.heading - self.yaw)) <= TURN_TOL_DEG
        ) or (self.phase == "SIDE_TURN" and self.expired) or (self.phase == "CLEAR" and self.clear_pwm > 0)
        if side_drive:
            rim = self._side_rim_ahead()
            if rim is not None:
                if self.phase == "SIDE_DRIVE" and self.odo_signed - self.side_start_m < 0.12:
                    self.staging_blocked_odo = self.odo_path
                self._clear_side_step()
                if int(rim["y2"]) >= SIDE_RIM_BACK_Y2:
                    return self._start_back_off("SIDE_BACK", "side_rim_close", 0.65)
                return self._start_load_check("side_rim_ahead")
            if strict_transport:
                near_zone = next((d for d in self.dets if int(d["cid"]) == self.home_cid
                                  and ground_point(640.0, float(d["y2"]))[0] <= FIRST_GREEN_GUARD_M), None)
                if near_zone is not None:
                    blocker = self._first_green_blocker(near_zone, goal_yaw=self.heading)
                    if blocker is not None:
                        return self._handle_deliver_retry("wrong_item_ahead", detour=True, blocker=blocker)
        # --- Detour / Retry sub-phases ---
        if self.phase == "DETOUR_BACK":
            if not self.expired:
                return self._back_off_cmd()
            home = compute_home_zone_yaw(self.mcu_zone, self.alliance)
            self.heading = wrap_yaw_deg(home + 55.0 * (self.detour_sign or 1.0))
            turn_s = max(1.2, abs(wrap_yaw_deg(self.heading - self.yaw)) / 65.0 + 0.30)
            return self._enter("DELIVER", "DETOUR_TURN", "detour_turn", turn_s, yaw=self.heading, turn=True)

        if self.phase == "DETOUR_TURN":
            if self.expired:
                return self._start_deliver("detour_resume")
            if abs(wrap_yaw_deg(self.heading - self.yaw)) > TURN_TOL_DEG:
                return self._cmd(yaw=self.heading, turn=True)
            self.heading = wrap_yaw_deg(self.yaw + LEFT_BIAS_DEG)
            self.detour_start_m = self.odo_signed
            return self._enter("DELIVER", "DETOUR_SIDE", "detour_drive", 0.75, pwm=DRIVE_PWM, yaw=self.heading)

        if self.phase == "DETOUR_SIDE":
            blocked = _hazard_blocks_delivery(
                self.dets, close_only=True, max_center_m=HAZARD_BESIDE_M, max_forward_m=DETOUR_BLUE_STOP_M,
            )
            if blocked and not self.expired and not self.detour_flipped and self.odo_signed - self.detour_start_m < 0.10:
                self.detour_sign = -(self.detour_sign or 1.0)
                self.detour_flipped = True
            if self.expired or self.opponent_ahead or blocked:
                memory = None if blocked or self.opponent_ahead else self._remembered_bay_offset()
                aim = (
                    self._axis_heading(*memory, limit=HOME_YAW_CLAMP_DEG)
                    if memory is not None and memory[1] > SIDE_CHECK_MAX_M else None
                )
                return self._start_deliver("detour_done", aim_override=aim)
            return self._cmd(pwm=DRIVE_PWM, yaw=self.heading)

        if self.phase == "RETRY_BACK":
            if not self.expired:
                return self._back_off_cmd()
            if self.side_back_goal is not None and self.odo_signed > self.side_back_goal + 0.035:
                if self.now < self.t0 + 1.55:
                    self.deadline = min(self.t0 + 1.55, self.now + 0.18)
                    return self._back_off_cmd()
                self._clear_side_step()
                return self._start_load_check("side_back_short")
            if self.side_goal_lateral is not None:
                self.side_step_m = self.side_goal_lateral - self._home_lateral((-TURN_CENTER_M, 0.0))
            if abs(self.side_step_m) > 0.15 and not _hazard_blocks_delivery(self.dets, close_only=True):
                side = -1.0 if self.side_step_m > 0.0 else 1.0
                self.heading = wrap_yaw_deg(
                    compute_home_zone_yaw(self.mcu_zone, self.alliance) + side * SIDE_STEP_YAW_DEG
                )
                turn_s = max(1.6, abs(wrap_yaw_deg(self.heading - self.yaw)) / 65.0 + 0.30)
                return self._enter("DELIVER", "SIDE_TURN", "side_step_turn", turn_s, yaw=self.heading, turn=True)
            self._clear_side_step()
            return self._start_load_check("retry_load_check")

        if self.phase == "SIDE_BACK":
            return self._start_load_check("side_rim_backoff") if self.expired else self._back_off_cmd()

        if self.phase == "SIDE_TURN":
            if abs(wrap_yaw_deg(self.heading - self.yaw)) > TURN_TOL_DEG:
                if self.expired:
                    self._clear_side_step()
                    return self._start_load_check("side_turn_timeout")
                return self._cmd(yaw=self.heading, turn=True)
            self.side_start_m = self.odo_signed
            side_dur = max(0.65, min(2.95, abs(self.side_step_m) / 0.50 + 0.30))
            return self._enter(
                "DELIVER", "SIDE_DRIVE", "side_step_drive", side_dur, pwm=DRIVE_PWM,
                yaw=wrap_yaw_deg(self.heading + LEFT_BIAS_DEG),
            )

        if self.phase == "SIDE_DRIVE":
            moved = self.odo_signed - self.side_start_m
            blocked = self.opponent_ahead or _hazard_blocks_delivery(self.dets, close_only=True, max_center_m=HAZARD_BESIDE_M)
            if self.expired or moved + ODOM_COAST_S * self.v_est >= abs(self.side_step_m) or blocked:
                if blocked and moved < 0.12:
                    self.staging_blocked_odo = self.odo_path
                self._clear_side_step()
                return self._start_load_check("side_step_done")
            return self._cmd(pwm=DRIVE_PWM, yaw=wrap_yaw_deg(self.heading + LEFT_BIAS_DEG))

        if self.phase == "LOAD_CHECK":
            return self._step_load_check()

        if self.phase == "CLEAR":
            if self.expired or (
                self.clear_pwm > 0 and (self.opponent_ahead or _hazard_blocks_delivery(self.dets))
            ):
                return self._start_deliver("clear_done")
            return self._cmd(pwm=self.clear_pwm, yaw=self.heading)

        # --- TURN_HOME ---
        if self.phase == "TURN_HOME":
            zones = [d for d in self.dets if int(d["cid"]) == self.home_cid]
            if zones:
                best_z = self._select_best_home_zone(zones)
                self._update_home_zone_yaw_from_sight(best_z, hold_deg=HOME_YAW_HOLD_DEG)
            facing = abs(wrap_yaw_deg(self.home_zone_yaw - self.yaw)) <= TURN_TOL_DEG
            if (facing or self.expired) and self.frame_t < self._cam_ready_t:
                return self._cmd()   # 镜头还没抬稳，可能已贴着安全区，不能盲目前进
            if (
                facing and not zones and not self.close_backoff_done
                and self.now - self.close_zone_t <= CLOSE_ZONE_MEMORY_S
            ):
                # 抓取前车就贴着安全区，转正后却看不到它：先倒车拉开距离，不往前盲开
                self.close_backoff_done = True
                return self._start_back_off("RETRY_BACK", "zone_too_close", 0.55)
            if (
                (self.expired or facing) and zones and not self.revisiting
                and int(best_z["y2"]) >= CLOSE_ENTRY_Y2 and self.deliver_retries < 2
            ):
                # 紫边已经贴脸又没对准：往前只会斜着顶上去，直接退开并横移到舱位正前方
                off_signed, cx_err = self._off_axis_deg(self.yaw), self._zone_aim_x(best_z) - 640.0
                if abs(off_signed) > SQUARE_MAX_OFF_DEG or abs(cx_err) > CLOSE_ENTRY_MAX_PX:
                    self.last_zone_box, self.last_zone_seen_t = dict(best_z), self.now
                    self._plan_side_step(best_z, off_signed)
                    return self._handle_deliver_retry("zone_too_close", detour=False)
            if self.expired or facing:
                self.no_zone_since = None if zones else self.now
                return self._enter(
                    "DELIVER",
                    "APPROACH_ZONE",
                    "facing_home_zone" if not self.expired else "turn_home_timeout_proceed",
                    6.0,
                    pwm=0,
                    yaw=wrap_yaw_deg(self.home_zone_yaw + LEFT_BIAS_DEG),
                )
            clear_cmd = self._try_clear_hazard_turn(self.home_zone_yaw)
            if clear_cmd is not None:
                return clear_cmd
            return self._cmd(yaw=self.home_zone_yaw, turn=True)

        # --- APPROACH_ZONE ---
        if self.phase == "APPROACH_ZONE":
            if self.frame_t < self._cam_ready_t:
                return self._cmd()
            if self.opponent_ahead:
                return self._handle_deliver_retry("opponent_zone", detour=False)
            zones = self._filter_plausible_home_zones()
            best = self._select_best_home_zone(zones) if zones else None
            rim_m = self._rim_distance(best) if best is not None else None
            near_push = best is not None and (int(best["y2"]) >= RAMP_COMMIT_Y2 or rim_m <= FIRST_GREEN_GUARD_M)
            if strict_transport and near_push:
                blocker = self._first_green_blocker(best)
                if blocker is not None:
                    self.last_zone_box, self.last_zone_seen_t = dict(best), self.now
                    return self._handle_deliver_retry("wrong_item_ahead", detour=True, blocker=blocker)
            if self._hazard_in_path(best):
                self.deliver_hazard_hits += 1
            else:
                self.deliver_hazard_hits = 0
            if self.deliver_hazard_hits >= 2:
                if best is not None and rim_m > SIDE_CHECK_MAX_M:
                    heading = self._axis_heading(*self._approach_ground_offset(best))
                    turn = wrap_yaw_deg(self.yaw - heading)
                    if (
                        TURN_TOL_DEG < abs(turn) <= AXIS_MAX_DEG and not self._turn_sweeps_hazard(heading)
                        and not _hazard_blocks_delivery(
                            self.dets, lateral_slope=math.tan(math.radians(turn))
                        )
                    ):
                        return self._drive_to_axis(heading)
                return self._handle_deliver_retry("hazard_in_path", detour=True)
            if best is not None and (self.no_zone_since is not None or self.zone_scan_leg > 0):
                if self.deadline is not None:
                    self.deadline = max(self.deadline, self.now + 4.5)
                    self.expired = False
            if self.expired:
                return self._handle_deliver_retry("zone_approach_timeout", detour=False)

            if zones and best is not None:
                self.no_zone_since = None
                self.zone_scan_t0 = None
                self.zone_scan_leg = 0
                self.last_zone_seen_t = self.now
                self.zone_jump_since = None
                self.last_zone_box = dict(best)
                self._update_home_zone_yaw_from_sight(best)
                if int(best["y2"]) >= RAMP_PRELIFT_Y2 - 65:
                    self.near_zone_slow = True
                if int(best["y2"]) >= RAMP_PRELIFT_Y2:
                    self.plow_prelifted = True
            elif self.zone_jump_since is not None:
                if self.now - self.zone_jump_since >= 0.50:
                    return self._handle_deliver_retry("zone_geometry_jump", detour=False)
                return self._cmd()

            if self.revisiting and zones and self._rim_distance(best) <= REVISIT_STOP_M:
                # 复查时如果已经贴得太近（y2>=620 或 <0.45m），先倒退一点看全安全区再核对，否则 item_in_target_bay 会拒认
                if int(best["y2"]) >= 620 or self._rim_distance(best) < 0.45:
                    self.retreat_yaw = self.yaw
                    return self._start_retreat("revisit_backoff")
                self.retreat_yaw = self.yaw
                self._reset_drop_check()
                self.last_frame_t = -1.0
                return self._enter("DELIVER", "VERIFY", "revisit_check", REVISIT_HOLD_S)

            # 仅当抓起货物之后途中有蓝块真正贴近车身时，上坡前才低头复查一次
            if (
                zones and not self.revisiting and self._side_check_due()
                and FRAME_TIP_M < self._rim_distance(best) <= SIDE_CHECK_MAX_M
            ):
                return self._start_load_check("hazard_side_check")

            # 框前顶着送另一个舱的物块：再往前会把它推进错舱（扣 10 分），先绕开；每趟只绕一次
            if (
                zones and not self.revisiting and self.deliver_detours == 0
                and FRAME_TIP_M < rim_m <= SIDE_CHECK_MAX_M and self._wrong_item_ahead(best)
            ):
                if self.frame_t > self.mixed_frame_t:
                    self.mixed_hits += 1
                    self.mixed_frame_t = self.frame_t
                if self.mixed_hits >= 3:
                    blocker = self._first_green_blocker(best) if strict_transport else None
                    return self._handle_deliver_retry("wrong_item_ahead", detour=True, blocker=blocker)
            else:
                self.mixed_hits = 0

            # Active zone-aim turn if currently turning toward an off-center safe zone
            if self.zone_aim_yaw is not None:
                aim_centered = False
                if zones:
                    aim_x = self._zone_aim_x(best)
                    exit_px = 125.0 if int(best["y2"]) < RAMP_PRELIFT_Y2 else 85.0
                    aim_centered = not self.zone_aim_axis and abs(aim_x - 640.0) <= exit_px
                yaw_done = abs(wrap_yaw_deg(self.zone_aim_yaw - self.yaw)) <= TURN_TOL_DEG
                timed_out = (self.now - self.zone_aim_t0) >= 1.25
                if not (aim_centered or yaw_done or timed_out):
                    return self._cmd(yaw=self.zone_aim_yaw, turn=True)
                self.zone_aim_yaw = None

            # Zone missing: 近距或位置未知时先原地广角扫描；已知距己方区尚远（>=1.35m，如在南半场抓货）时先向北推进到中场再扫
            if not zones:
                memory = self._remembered_bay_offset()
                if (
                    not self.revisiting and memory is not None
                    and abs(memory[0]) > 0.35 and memory[1] > AXIS_SIDE_STEP_M
                ):
                    dx, depth = memory
                    limit = AXIS_BLIND_DEG - max(LEFT_BIAS_DEG, TURN_REARM_NUDGE_DEG)
                    return self._drive_to_axis(self._axis_heading(dx, depth, limit=limit))
                if self.no_zone_since is None:
                    self.no_zone_since = self.now
                recently_seen = self.last_zone_box is not None and (
                    self.last_zone_seen_t is None or (self.now - self.last_zone_seen_t) <= 0.45
                )
                hr = self.home_rim_world
                known_far = (
                    hr is not None
                    and (self.now - hr[3]) <= 25.0
                    and (self.odo_path - hr[4]) <= 4.5
                    and (hr[0] - self._along_home((0.0, 0.0))) >= 1.35
                    and (self.now - self.close_zone_t) > 3.0
                )
                wait_before_scan = 1.05 if known_far else (0.35 if recently_seen else 0.0)
                if self.now - self.no_zone_since >= wait_before_scan:
                    if self.zone_scan_t0 is None:
                        self.zone_scan_t0 = self.now
                    elif self.now - self.zone_scan_t0 >= 1.05:
                        self.zone_scan_leg += 1
                        self.zone_scan_t0 = self.now
                    if self.zone_scan_leg >= 4:
                        return self._handle_deliver_retry("zone_not_found", detour=False)
                    if self._fresh_zone_anchor():
                        lat_err = self.zone_anchor[0] + 0.5 * ZONE_WIDTH_M - self._home_lateral((0.0, 0.0))
                    elif memory is not None:
                        lat_err = memory[0]
                    else:
                        lat_err = 0.0 if self.last_zone_box is None else _cx(self.last_zone_box) - 640.0
                    first_sign = -1.0 if lat_err > 0.0 else 1.0
                    angles = (42.0 * first_sign, -42.0 * first_sign, 74.0 * first_sign, -74.0 * first_sign)
                    return self._cmd(yaw=wrap_yaw_deg(self.home_zone_yaw + angles[self.zone_scan_leg]), turn=True)
                if (
                    self.last_zone_box is not None
                    and int(self.last_zone_box["y2"]) >= RAMP_COMMIT_Y2
                ):
                    return self._cmd()   # 已贴近紫边却丢失目标：停下重找，避免冲进去顶走已送达的物块
                drive_pwm = NEAR_ZONE_PWM if self.near_zone_slow else APPROACH_ZONE_PWM
                heading = self._approach_heading(self.home_zone_yaw + LEFT_BIAS_DEG)
                if abs(self._off_axis_deg(self.yaw)) > AXIS_MAX_DEG:
                    return self._cmd(yaw=heading, turn=True)
                return self._cmd(pwm=drive_pwm, yaw=heading)

            aim_x = self._zone_aim_x(best)
            cx_err = aim_x - 640.0
            zone_w = int(best["x2"]) - int(best["x1"])
            zone_y2 = int(best["y2"])
            off_signed = self._off_axis_deg(self.yaw)
            dx, depth = self._approach_ground_offset(best)
            max_commit_err = min(165.0, max(115.0, 0.24 * zone_w))
            _, _, div_x, used_fb = safe_zone_bay_bounds(best, self.carrying_cid or CID_ORDINARY)
            wrong_side_of_div = not used_fb and (
                640.0 < div_x + 15.0 if self.carrying_cid == CID_CASUALTY else 640.0 > div_x - 15.0
            )
            on_bay_line = (
                not used_fb and not wrong_side_of_div
                and abs(cx_err) <= max_commit_err and abs(off_signed) <= COMMIT_MAX_OFF_DEG
            )
            cmd_yaw = self._approach_heading(
                self.yaw - off_signed - math.degrees(math.atan2(dx, depth))
                if strict_transport and near_push else _steer_heading(self.yaw, aim_x)
            )
            if not self.revisiting and (zone_y2 < RAMP_COMMIT_Y2 or abs(off_signed) > AXIS_MAX_DEG):
                if abs(dx) > AXIS_LATERAL_M and not on_bay_line:
                    axis_yaw = self._axis_heading(dx, depth)
                    forward_room = depth - AXIS_STAGING_M
                    midfield = max(depth, rim_m) > AXIS_SIDE_STEP_M and zone_y2 < AXIS_SIDE_STEP_Y2
                    if midfield or (forward_room > 0.0 and abs(dx) <= forward_room * math.tan(math.radians(AXIS_MAX_DEG))):
                        return self._drive_to_axis(axis_yaw, near_zone=best if near_push else None)
                    return self._stage_lateral(dx, depth)
                if abs(off_signed) > AXIS_MAX_DEG:
                    return self._cmd(yaw=self._approach_heading(compute_home_zone_yaw(self.mcu_zone, self.alliance)), turn=True)

            # Turn in-place only when far/moderately far and clearly off-center
            need_aim_turn = zone_y2 < RAMP_COMMIT_Y2 and not self.plow_prelifted and abs(cx_err) > 155.0
            if need_aim_turn and self.zone_aim_rounds < 5:
                self.zone_aim_rounds += 1
                self.zone_aim_yaw = self._approach_heading(
                    self.yaw + _aim_turn_delta(cx_err, comp_deg=AIM_DEADBAND_COMP_DEG)
                )
                self.zone_aim_t0 = self.now
                self.zone_aim_axis = False
                return self._cmd(yaw=self.zone_aim_yaw, turn=True)

            # Ready to commit onto the 20mm purple ramp (STRICT bay-alignment invariant: NEVER blind-push into wrong bay!)
            if zone_y2 >= RAMP_COMMIT_Y2:
                off_axis = abs(off_signed)
                if not self.revisiting and (
                    zone_w < RAMP_COMMIT_MIN_W or abs(cx_err) > max_commit_err or wrong_side_of_div
                ):
                    self._plan_side_step(best, off_signed)
                    return self._handle_deliver_retry("ramp_recheck", detour=False)
                if self._zone_side_unknown(best) and self.deliver_retries < 2:
                    # 分不清看到的是哪个舱，退回去看全再推，避免送错舱；斜着来的同时横移，免得按原斜线再冲一次
                    if off_axis > 5.0 or self.zone_anchor is not None:
                        self._plan_side_step(best, off_signed)
                    return self._handle_deliver_retry("zone_half_unknown", detour=False)
                # 斜角过大时框还没压到紫边，会先落框再退，物块不会丢在门外
                if (
                    off_axis > COMMIT_MAX_OFF_DEG
                    and zone_y2 < 620
                    and not self.revisiting
                    and self.deliver_retries < 2
                ):
                    self._plan_side_step(best, off_signed)
                    return self._handle_deliver_retry("oblique_entry", detour=False)
                if zone_w >= RAMP_COMMIT_MIN_W and (abs(cx_err) <= max_commit_err or self.revisiting):
                    blind_orange = self.carrying_cid == CID_CASUALTY and zone_y2 >= RIM_TRUST_Y2
                    self.commit_yaw = self.yaw if strict_transport or blind_orange else cmd_yaw
                    return self._start_ramp_push(best, "ramp_commit", RAMP_PUSH_MAX_S)

            near_pwm = CASUALTY_NEAR_ZONE_PWM if self.carrying_cid == CID_CASUALTY else NEAR_ZONE_PWM
            drive_pwm = near_pwm if self.near_zone_slow else APPROACH_ZONE_PWM
            if strict_transport and near_push:
                blocker = self._first_green_blocker(best, goal_yaw=cmd_yaw)
                if blocker is not None:
                    return self._handle_deliver_retry("wrong_item_ahead", detour=True, blocker=blocker)
            return self._cmd(pwm=drive_pwm, yaw=cmd_yaw)

        # --- RAMP_PUSH ---
        if self.phase == "RAMP_PUSH":
            ramp_zones = [d for d in self.dets if int(d["cid"]) == self.home_cid]
            ramp_zone = max(ramp_zones, key=lambda d: int(d["x2"]) - int(d["x1"]), default=None)
            if strict_transport:
                if self.repushing and self.repush_target is not None:
                    previous = self.repush_target
                    radius = min(180.0, 0.75 * (float(previous["x2"]) - float(previous["x1"])))
                    self.repush_target = min(
                        (d for d in self.dets if int(d["cid"]) == CID_ORDINARY and bbox_center_distance(d, previous) < radius),
                        key=lambda d: bbox_center_distance(d, previous), default=None,
                    )
                blocker = self._first_green_blocker(ramp_zone, goal_yaw=self.commit_yaw, allowed_item=self.repush_target)
                if blocker is not None:
                    return self._handle_deliver_retry("wrong_item_ahead", detour=True, blocker=blocker)
            if self._hazard_in_path(ramp_zone):
                self.deliver_hazard_hits += 1
            else:
                self.deliver_hazard_hits = 0
            if self.deliver_hazard_hits >= 2:
                return self._handle_deliver_retry("hazard_on_ramp", detour=True)

            saw_vis = self._update_rim_distance()
            if not self.expired and saw_vis and self.rim_left_m > self._push_stop_m() + 0.04:
                ref_t, ref_m, ref_n = self._push_ref
                ref_n += 1
                if self.now - ref_t >= 0.22 and ref_n >= 3:
                    prog = ref_m - self.rim_left_m
                    if prog < 0.025:
                        self.push_stall_hits += 1
                        self.push_boost_pwm = min(RAMP_BOOST_MAX_PWM, self.push_boost_pwm + 1100)
                        if self.deadline is not None:
                            self.deadline = min(
                                self.t0 + RAMP_PUSH_EXT_MAX_S,
                                max(self.deadline, self.now + 0.45),
                            )
                    elif prog >= 0.040 and self.push_stall_hits > 0:
                        self.push_boost_pwm = max(0, self.push_boost_pwm - 1100)
                        if self.deadline is not None:
                            self.deadline = min(
                                self.t0 + RAMP_PUSH_EXT_MAX_S + 0.30,
                                max(self.deadline, self.now + 0.35),
                            )
                    self._push_ref = (self.now, self.rim_left_m, 0)
                else:
                    self._push_ref = (ref_t, ref_m, ref_n)

            eff_v = 0.0 if (saw_vis and self.push_boost_pwm > 0) else self.v_est
            pushed = self.rim_left_m - ODOM_COAST_S * eff_v <= self._push_stop_m()
            if self.expired or (pushed and self.now - self.t0 >= RAMP_MIN_STOP_S):
                if (
                    not pushed
                    and saw_vis
                    and self.push_stall_hits >= 3
                    and self.rim_left_m > 0.22
                    and ramp_zone is not None
                    and int(ramp_zone["y2"]) < 640
                ):
                    return self._handle_deliver_retry("ramp_blocked", detour=False)
                self.retreat_yaw = self.yaw
                return self._enter(
                    "DELIVER",
                    "UNLOAD",
                    "pushed_inside" if pushed else "ramp_push_done",
                    UNLOAD_OPEN_S,
                    pwm=0,
                    yaw=self.retreat_yaw,
                )
            base_pwm = CASUALTY_RAMP_PWM if self.carrying_cid == CID_CASUALTY else RAMP_PWM
            ramp_pwm = min(10800, base_pwm + self.push_boost_pwm)
            return self._cmd(pwm=ramp_pwm, yaw=self.commit_yaw)

        # --- UNLOAD (open plow to 63 deg while stationary so blocks stay in zone) ---
        if self.phase == "UNLOAD":
            if not self.expired:
                return self._cmd(pwm=0, yaw=self.retreat_yaw)
            self._reset_drop_check()
            return self._start_retreat("unload_opened")

        # --- RETREAT (reverse off the rim and verify drop) ---
        if self.phase == "RETREAT":
            front_rim_close = any(
                int(d["cid"]) == self.home_cid and int(d["y2"]) >= VERIFY_CLEAR_Y2
                and int(d["x2"]) - int(d["x1"]) >= 260 for d in self.dets
            )
            if self.frame_t >= self.t0 + 0.35:
                self._check_drop_verification()
                self._track_retreat_motion()
            if self._retreat_extended and not front_rim_close and not self._retreat_stuck():
                # 延长倒车期间已经退出来，或已看不到安全区，都不再盲目后退
                return self._start_uturn("retreat_freed")
            if not self._retreat_extended and not front_rim_close and self.frame_t >= self.t0 + RETREAT_VERIFY_MIN_S:
                rim = max((self._retreat_rim_m(d) for d in self.dets), default=0.0)
                if self.drop_verified and rim >= UTURN_CLEAR_M:
                    return self._start_uturn("retreat_verified")
                if not self.drop_verified and rim >= VERIFY_NEAR_M:
                    return self._enter("DELIVER", "VERIFY", "drop_check_near", VERIFY_HOLD_S + RETREAT_COAST_S)
            if not self.expired:
                return self._cmd(
                    pwm=RETREAT_STUCK_PWM if self._retreat_extended else RETREAT_PWM,
                    yaw=self.retreat_yaw,
                )
            if self._retreat_stuck():
                if not self._retreat_extended:
                    self._retreat_extended = True
                    self.deadline = self.now + RETREAT_EXTRA_S
                    self.expired = False
                    return self._cmd(pwm=RETREAT_STUCK_PWM, yaw=self.retreat_yaw)
                if (self.now - self._last_prop_t) >= PROP_COOLDOWN_S:
                    return self._start_prop_unstuck("retreat_wedged")
            if self._retreat_needs_wider_view():
                return self._cmd(pwm=RETREAT_PWM, yaw=self.retreat_yaw)
            if not self.drop_verified:
                return self._enter("DELIVER", "VERIFY", "drop_recheck", VERIFY_HOLD_S)
            return self._start_uturn("retreat_done")

        # --- VERIFY（没确认时停车再看一眼：倒车末段才看得全安全区，边走边看常常只有一两帧）---
        if self.phase == "VERIFY":
            self._check_drop_verification()
            if self.drop_verified:
                return self._start_uturn("verify_done")
            off_home = self._off_axis_deg(self.yaw)
            if abs(off_home) > 22.0 and (self.now - self.t0) < 1.35:
                goal_yaw = compute_home_zone_yaw(self.mcu_zone, self.alliance)
                if self.deadline is not None:
                    self.deadline = min(self.t0 + 1.75, max(self.deadline, self.now + 0.45))
                    self.expired = False
                return self._cmd(yaw=goal_yaw, turn=True)
            if self.expired and self.slot_hits >= 1 and (self.now - self.t0) < 0.90:
                self.deadline = self.now + 0.18
                self.expired = False
                return self._cmd()
            if self.expired:
                return self._verify_failed()
            return self._cmd()

        # --- UTURN (turn 180 deg back to arena center) ---
        if abs(wrap_yaw_deg(self.uturn_yaw - self.yaw)) <= TURN_TOL_DEG:
            return self._finish_delivery_cycle("delivered")
        if self.expired:
            return self._finish_delivery_cycle("uturn_timeout")
        return self._cmd(yaw=self.uturn_yaw, turn=True)

    # ------------------------------------------------------------------
    # State 6 (Escape): RECOVER (universal unstick + brief plow ground-prop)
    # ------------------------------------------------------------------
    def _start_prop_unstuck(self, reason: str) -> ControlCommand:
        """Briefly press gray plow downward (108 deg) against floor to lift wedged chassis,
        kick backward, then snap open to 63 deg and turn away (or verify unloaded cargo first)."""
        self._last_prop_t = self.now
        self._reset_turn_stall()    # 否则冷却期的倒车脱困会立刻打断撑地动作
        self.prop_count += 1
        self.heading = self.yaw
        if (
            self.state == "DELIVER"
            and self.phase in ("RETREAT", "VERIFY", "UTURN")
            and self.carrying_cid is not None
            and not self.drop_verified
        ):
            self._prop_verify_cargo = (self.carrying_cid, self.carrying_cids, self.retreat_yaw)
        else:
            self._prop_verify_cargo = None
        self.carrying_cid = None
        self.carrying_cids = ()
        self.recover_turn_away = True
        return self._enter(
            "RECOVER", "PROP_PUSH", reason, PROP_PUSH_S, pwm=0, yaw=self.heading, plow=PLOW_PROP_DEG
        )

    def _start_recover(self, reason: str, *, turn_away: bool | None = None) -> ControlCommand:
        self._prop_verify_cargo = None
        self.heading = self.yaw
        self.carrying_cid = None
        self.carrying_cids = ()
        if reason == "illegal_load":
            self.illegal_streak += 1
            self.tangle_ram_ready = True
        if turn_away is None:
            turn_away = reason.startswith("blue")
        self.recover_turn_away = bool(turn_away)
        return self._enter(
            "RECOVER", "BACK", reason, RECOVER_BACK_S, pwm=BACK_PWM, yaw=self.heading
        )

    def _step_recover(self) -> ControlCommand:
        if self.phase == "PROP_PUSH":
            if not self.expired:
                return self._cmd(pwm=0, yaw=self.heading, plow=PLOW_PROP_DEG)
            return self._enter(
                "RECOVER",
                "PROP_BACK",
                "prop_kick_back",
                PROP_BACK_S,
                pwm=PROP_BACK_PWM,
                yaw=self.heading,
                plow=max(PLOW_CLOSE_DEG, PLOW_PROP_DEG - 4),
            )
        if self.phase == "PROP_BACK":
            if not self.expired:
                return self._cmd(
                    pwm=PROP_BACK_PWM,
                    yaw=self.heading,
                    plow=max(PLOW_CLOSE_DEG, PLOW_PROP_DEG - 4),
                )
            return self._enter(
                "RECOVER", "BACK", "prop_cleared", RECOVER_BACK_S, pwm=BACK_PWM, yaw=self.heading
            )
        if self.phase == "BACK":
            if not self.expired:
                return self._cmd(pwm=BACK_PWM, yaw=self.heading)
            if self._prop_verify_cargo is not None:
                self.carrying_cid, self.carrying_cids, self.retreat_yaw = self._prop_verify_cargo
                self._prop_verify_cargo = None
                self._reset_drop_check()
                self.last_frame_t = -1.0
                return self._enter("DELIVER", "VERIFY", "prop_unstuck_verify", VERIFY_HOLD_S)
            if self.tangle_ram_ready and self.illegal_streak < ILLEGAL_BEFORE_MOVE:
                return self._rescan("illegal_ram_ready")
            if not self.recover_turn_away and not self.opponent_ahead:
                goal = choose_target(self.dets, self.delivered_ordinary < 1, skip=self._is_avoided)
                if goal is not None and self._is_clean_target(goal, self.delivered_ordinary < 1):
                    return self._start_approach(goal)
            delta = 55.0 * self.recover_turn_sign
            self.recover_turn_sign = -self.recover_turn_sign
            self.heading = wrap_yaw_deg(self.yaw + delta)
            return self._enter("RECOVER", "TURN", "recover_turn", 1.1, yaw=self.heading, turn=True)

        if self.expired or abs(wrap_yaw_deg(self.heading - self.yaw)) <= TURN_TOL_DEG:
            if self.illegal_streak >= ILLEGAL_BEFORE_MOVE:
                self.illegal_streak = 0
                return self._start_relocate(forced=True)
            return self._rescan("recover_done")
        return self._cmd(yaw=self.heading, turn=True)

    # ------------------------------------------------------------------
    # Structured telemetry & JSONL logging
    # ------------------------------------------------------------------
    def status(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "state": self.state,
            "phase": self.phase,
            "reason": self.reason,
            "last_event": self.last_event,
            "carrying_cid": self.carrying_cid,
            "delivered_ordinary": self.delivered_ordinary,
            "first_green_confirmed": self.delivered_ordinary >= 1,
            "completed_cycles": dict(self.completed_cycles),
            "ram_count": self.ram_count,
            "ram_max": RAM_MAX,
            "prop_count": self.prop_count,
            "relocate_count": self.relocate_count,
            "opening_done": self.opening_done,
            "hold_reason": self.hold_reason,
            "home_zone_yaw": round(self.home_zone_yaw, 1),
            "slot_hits": self.slot_hits,
            "drop_verified": self.drop_verified,
            "camera_down": self.is_low_cam,
            "rim_left_m": round(self.rim_left_m, 3),
            "repush_count": self.repush_count,
            "log_path": self.log_path,
            "recent_events": list(self.recent_events[-16:]),
        }

    def _flush_log(self, cmd: ControlCommand) -> None:
        if not self._pending_events and self.now < self._last_snap_t + 0.25:
            return
        base = {
            "t": round(self.now, 4),
            "version": self.version,
            "yaw": round(self.yaw, 1),
            "mode": cmd.mode,
            "pwm": cmd.speed_pwm,
            "cmd_yaw": round(cmd.target_yaw_deg, 1),
            "plow": cmd.plow_deg,
            "cam": cmd.cam_deg,
            "frame_age_ms": round(1000.0 * (self.now - self.frame_t), 1),
            "delivered_ordinary": self.delivered_ordinary,
            "slot_hits": self.slot_hits,
            "drop_verified": self.drop_verified,
            "blobs": [
                [
                    round(float(b["cx"])),
                    int(b.get("y2", 0)),
                    int(b.get("bw", int(b.get("x2", 0)) - int(b.get("x1", 0)))),
                    int(b["area"]),
                ]
                for b in self.cv_blobs
            ],
            "dets": [
                [
                    int(d["cid"]), round(_cx(d)), int(d["y2"]), int(d["x2"]) - int(d["x1"]),
                    int(d["y1"]), round(float(d.get("score") or 0.0), 2),
                ]
                for d in self.dets
            ],
            # [类别, x1, y1, x2, y2, 隔板 x, 来源, 半舱]；半舱时 x1/x2 为补全后的范围
            "zones": [
                [
                    int(d["cid"]), int(d["x1"]), int(d["y1"]), int(d["x2"]), int(d["y2"]),
                    int(d["div_xy"][0]) if d.get("div_xy") is not None else None,
                    d.get("source"), d.get("half"),
                ]
                for d in self.dets
                if int(d["cid"]) in ZONE_CIDS
            ],
            "wheel": list(self.wheel_pwm) if self.wheel_pwm is not None else None,
            "v_est": round(self.v_est, 2),
            "v_scale": round(self.speed_scale, 2),
            "rim_m": round(self.rim_left_m, 3) if self.phase == "RAMP_PUSH" else None,
        }
        rows: list[dict[str, Any]] = []
        for ev in self._pending_events:
            rows.append({**base, "event": "transition", **ev})
        self._pending_events.clear()
        if rows:
            self.last_event = f"{self.state}:{self.phase}({rows[-1]['reason']})"
            self.recent_events.extend(rows)
            del self.recent_events[:-32]
        if self.now >= self._last_snap_t + 0.25:
            self._last_snap_t = self.now
            rows.append(
                {**base, "event": "snap", "state": self.state, "phase": self.phase, "reason": self.reason}
            )
        if self.log_path and rows:
            try:
                with open(self.log_path, "a", encoding="utf-8") as fp:
                    for row in rows:
                        fp.write(json.dumps(row, ensure_ascii=False) + "\n")
            except OSError:
                pass
