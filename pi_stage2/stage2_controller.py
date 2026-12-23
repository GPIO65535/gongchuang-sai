"""Self-contained 5-state Stage-2 FSM controller for gray-plow competition robot.

State flow:
  SCAN -> RAM -> APPROACH -> GRAB(SETTLE/PUSH/CHECK)
       -> DELIVER(TURN_HOME/APPROACH_ZONE/RAMP_PUSH/UNLOAD/RETREAT/VERIFY/UTURN)
       -> RECOVER(BACK/TURN)

Key hardware & competition invariants:
  - U7 camera: 105 deg (high cruise) / 160 deg (low pocket check)
  - U8 gray plow: 84 deg cruise, 63 deg full open, 75 deg ramp pre-lift, 92 deg lock/ram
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

import numpy as np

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
    ZONE_CIDS,
    ZONE_WIDTH_M,
    bbox_center,
    bbox_center_distance,
    compute_home_zone_yaw,
    complete_half_zone,
    compute_safe_zone_aim_x,
    ground_point,
    half_zone_sides,
    in_closed_box,
    in_gray_pocket,
    item_in_target_bay,
    obstacle_intersects_corridor,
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
PLOW_CLOSE_DEG = 92
PLOW_PROP_DEG = 108           # Brief downward press against floor to lift chassis when stuck

# --- Field-tuned motion & vision parameters ---
RAM_MAX = 40                  # 整场上限，只作保险；平时靠“有能抓的就不撞”和 RAM_GAP_S 限制
PILE_AREA_PX = 9000           # OpenCV pile region floor (block count is judged in vision_pipeline)
RAM_PWM = 16800               # 开局首撞用满力，一次把中央大堆撞散
MID_RAM_PWM = 14000           # 中场撞散：11500 时常常只是顶着走，撞不开
SOFT_RAM_PWM = 10800          # 朝安全区方向或余量不多时用较低速度，物块滑得近
# 撞堆按距离停：框尖越过物块堆前沿 *_M 就停，并保证离安全区还有余量（2026-12-22 21:00 录像：
# 原来只要物块堆在己方区方向且远于约 0.5m 就一律不撞，车只能原地转圈）
RAM_TIP_M = 0.36              # 相机到框尖的水平距离（CAD 推算 0.32，画面反推 0.42，取中间值）
RAM_DEEP_M = 0.75             # 开局大堆：从堆中间穿过去
RAM_MID_M = 0.40
RAM_SPLIT_M = 0.25            # 两三块挤在一起：框尖插进去即可
RAM_MIN_M = 0.12              # 余量不够插进这么深就不撞
RAM_ROOM_M = 0.50             # 停下时堆前物块离安全区前沿至少留这么远（被顶着走和滑行的距离）
RAM_ROOM_BLUE_M = 0.60        # 堆里有蓝块时留得更多：蓝块进任一安全区本轮直接结束，堵在舱门口也送不进货
RAM_SIDE_ROOM_M = 0.36        # 平行于围栏撞时，车道里离前沿不到这么远的物块会被框尖从侧面挤进去
RAM_STOP_M = 0.76             # 冲撞途中相机离任一安全区前沿不得小于此值
RAM_BACK_M = 0.32             # 撞完只退这么远，仍能看清物块；退太远会丢掉目标
RAM_BACK_MAX_S = 0.80
RAM_BACK_SIDE_M = 0.50         # 能抓的物块就在车旁、偏得太多转不过去时，多退到这么远再抓
RAM_BACK_SIDE_S = 1.10
RAM_SPOT_M = 0.35             # 同一处在 RAM_SPOT_S 内撞过 RAM_SPOT_MAX 次仍没散开，就先去别处
RAM_SPOT_S = 25.0
RAM_SPOT_MAX = 1               # 小堆同一处只撞一次，之后直接抓
RAM_SPOT_MAX_BIG = 2           # 大堆最多撞两次
RAM_GAP_S = 5.0                # 撞完这段时间内不再撞小堆，先找物块抓
DIG_AFTER_LOOKS = 2
ZONE_GAP_M = 2.28             # 规则图：两个安全区前沿之间的距离
RIM_MIN_SPAN_M = 0.30
RIM_JUMP_M = 0.12
ZONE_SEEN_S = 45.0            # 靠里程推算安全区距离的有效时间和里程，走得越远余量留得越多
ZONE_SEEN_M = 6.0
ZONE_DRIFT = 0.12
TOUCH_M = 0.11                # 框宽 140mm：两块中心近于此值会被同时框住，必须先撞开
TOUCH_BLUE_M = 0.16           # 蓝块离得稍远也不能一起框
BLUE_LANE_M = 0.13             # 去抓的路上，蓝块离车中线近于此值会被框住或顶着走
TANGLE_S = 15.0               # 刚在这里框到过蓝块或混装，下次先撞散再抓
REAR_M = 0.20                 # 相机到车尾的距离（CAD）
REAR_CLEAR_M = 0.35           # 倒车时车尾离任一安全区前沿至少留这么远（车尾也会顶着物块滑进去）
SIDE_BLIND_M = 0.34           # 相机看不到比这更近的地面，贴在车旁的物块只能靠记忆
SIDE_HALF_M = 0.19            # 记忆里的物块离车中线近于此值，就会被车头两角顶着走
TARGET_MATCH_PX = 160.0
GRAB_ROOM_M = 0.14            # 正对安全区抓取时，物块离前沿至少这么远，否则会把旁边的物块顶上围栏
HOME_YAW_CLAMP_DEG = 28.0     # Reject corner departure zones (+-38..50 deg off nominal axis)
HOME_KNOWN_CLAMP_DEG = 80.0   # 与里程推算的方位相符时，允许偏这么多
HOME_KNOWN_TOL_DEG = 25.0

DRIVE_PWM = 9200
PUSH_PWM = 8000
APPROACH_ZONE_PWM = 8800
NEAR_ZONE_PWM = 8000
CASUALTY_NEAR_ZONE_PWM = 7400 # Gentler approach for wider 2:1 orange casualty
RAMP_PWM = 8800
CASUALTY_RAMP_PWM = 7800      # Gentler ramp push for orange casualty to avoid climbing purple lip
RETREAT_PWM = -11200          # Magnitude >= 11000 prevents wheel snag on 20mm purple rim
PROP_BACK_PWM = -12500        # Strong reverse kick while plow briefly props chassis up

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
AXIS_MIN_OFF_DEG = 8.0        # 偏离正面小于此值时直接对准，不绕行
AXIS_GAIN = 1.6               # 指令偏角 = 1.6 倍方位偏角，车会逐渐收拢到舱位中轴线
AXIS_MAX_DEG = 45.0
AXIS_TURN_ERR_DEG = 12.0      # 航向差超过此值先原地转，否则边走边修
AXIS_MAX_ROUNDS = 6
AXIS_FAR_Y2 = 405             # 只在离紫边较远时绕行
COMMIT_MAX_OFF_DEG = 28.0     # 推坡时允许的最大斜角，超出则退回并横移到舱位正前方
SIDE_STEP_YAW_DEG = 75.0      # 横移时相对安全区正面的航向
SIDE_STEP_MAX_M = 0.80

CAM_DOWN_Y2 = 500
RAMP_PRELIFT_Y2 = 445
RAMP_COMMIT_Y2 = 480
RAMP_COMMIT_MIN_W = 280
# 推坡按“推物块的车头离紫边还有多远”闭环，不再按固定时长（2026-12-22 20:07 实车录像：
# 固定时长与 y2>=650 提前停推都会让物块停在坡前或围栏上，围栏上每块扣 10 分）
PUSHER_M = 0.20               # 相机到车头推物面的水平距离，由录像与日志反推
PUSH_INSIDE_M = 0.10          # 车头越过围栏内沿的距离；浅于 6cm 时底边被围栏挡住，无法确认。舱深 300mm
REPUSH_EXTRA_M = 0.03         # 每补推一次再多推这么深
RAMP_MIN_STOP_S = 0.34        # 推坡至少持续这么久
RAMP_PUSH_MAX_S = 1.00        # 推坡时长上限（安全计时）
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
VERIFY_HOLD_S = 0.35          # 卸货未确认时，掉头前停车再看几帧
VERIFY_NEAR_M = 0.50          # 退到前沿离相机这么远就停车确认：看得最清，掉头也扫不到紫边
REVISIT_STOP_M = 0.62         # 首绿没看清时回到安全区前复查，停在这么远处
REVISIT_HOLD_S = 0.80
REVISIT_WAIT_S = 20.0         # 首绿未确认后这么久仍没送成新的，就回去复查
LEFT_NEAR_M, LEFT_IN_M = -0.30, 0.02    # 近侧底边越过前沿的深度在这个范围内，才算“没进去”
DRAG_LIMIT = 2                # 停在错误一侧的物块最多拖出来重送几次
DRAG_REACH_M = 0.75
DRAG_MAX_ANGLE_DEG = 30.0
CORNER_S, CORNER_M = 15.0, 3.5    # 靠里程记住的安全区边角，在这段时间和里程内可用于瞄准
BAY_AIM_DEPTH_M = 0.12
REPUSH_LIMIT = 2              # 物块停在坡前或围栏上时，最多就地补推几次
REPUSH_MAX_ANGLE_DEG = 14.0
REPUSH_HAZARD_M = 0.20        # 补推路线旁边这么近有蓝块就放弃
RECOVER_BACK_S = 0.70
RECOVER_BACK_M = 0.38
PROP_PUSH_S = 0.26            # Brief plow-down prop to lift genuinely wedged chassis
PROP_BACK_S = 0.24            # Reverse kick while propped before snapping plow back to 63 deg
ROCK_STALL_S = 1.60           # 转不动时先往前冲再退：三棱锥从车尾或两侧轮间钻进车底，车头封着，只能从车尾出来
ROCK_PWM = 12000
ROCK_FWD_S = 0.45
ROCK_BACK_S = 0.30
ROCK_COOLDOWN_S = 5.0
ROCK_ZONE_M = 0.60            # 离任一安全区近于此值就不前冲，改用下压撑地再倒车
STUCK_TURN_STALL_S = 2.20     # 累计下发转向 >=2.2s 而航向变化 <3 度，才算真正卡死
STUCK_TURN_MIN_ERR_DEG = 20.0
TURN_REARM_S = 1.0            # MCU 转向失败后会锁存；航向停滞这么久就微调目标角，让它重新发力
TURN_REARM_NUDGE_DEG = 3.0    # 固件要求目标角变化 >2 度才会重新开始转向
CAM_SETTLE_S = 0.25           # U7 换位期间的画面不可信，丢弃这段时间内拍到的帧
SWEEP_STEP_DEG = 50.0         # 画面视野约 83 度，每步转 50 度仍有重叠
SWEEP_TURN_S = 1.25
SWEEPS_BEFORE_MOVE = 9        # 每步实际约转 42 度，连续这么多次没有收获即已转满一圈，换位置再找
RAM_BLOCK_S = 3.0             # 撞堆被安全区保护拦下后，这段时间内不再撞同一方位，先抓零散块
RAM_BLOCK_DEG = 20.0
HOME_YAW_HOLD_DEG = 6.0       # 回家转向中目标变化不超过此值就不更新；固件每次改目标都会重新刹车起转
ZONE_ANCHOR_MAX_S = 12.0      # 用里程推算的安全区位置判断半个框是左舱还是右舱，超时或走太远作废
ZONE_ANCHOR_MAX_M = 2.5
ZONE_SURE_S = 6.0
CLIP_TRUST_S = 3.0             # 框被画面切掉时，只有刚看全过安全区才敢按里程推算左右
ZONE_ANCHOR_TOL_M = 0.15      # 左右两种解释相差 0.33m，偏差小于此值才采信
YAW_JUMP_DEG = 4.0            # 相邻两次航向差超过此值说明正在快转，画面与航向对不齐
CLOSE_ZONE_Y2 = 690           # 安全区下沿到这里，说明车已贴着紫边
CLOSE_ZONE_MEMORY_S = 4.0
RELOCATE_S = 0.70
LOOK_S = 0.20                 # 每次重新搜索先停稳看几帧，避免一帧漏检就转走
ITEM_MEMORY_S = 25.0          # 记住看到过的物块，搜索时直接转过去，不盲目转圈
ITEM_SKIP_S = 10.0            # 看着却动不了手的物块（例如贴着安全区），这段时间内不再回头看
ITEM_MATCH_M = 0.14
RELOCATE_LOOK_M = 0.80
ILLEGAL_BEFORE_MOVE = 2       # 连续这么多次因混装退出，就换个位置和角度再抓
LOSS_WINDOW_S = 6.0           # 同一方位在此时间内两次锁定后又丢失，就暂时跳过
LOSS_AVOID_S = 8.0
LOSS_BEARING_DEG = 12.0
INTERRUPT_GAP_S = 1.0         # 两帧间隔超过此值时 MCU 早已自动刹停，按中断恢复处理
STUCK_BACKOFF_S = 1.5         # 撑地冷却期内仍转不动时，累计这么久就开框倒车脱困（不下压）
FRAME_TIP_M = 0.46            # 灰框前端离相机的距离（含余量）；紫边比这更远时倒车可以放心落框带走物块
LOAD_CLOSE_S = 0.15           # 重试倒车前等框落到位，否则会把物块留在原地
LOAD_CHECK_S = 0.90
LOAD_EMPTY_FRAMES = 4
FRONT_HALF_M = 0.15           # 灰框前方会被顶着走的半宽
HAZARD_NEAR_M = 0.60          # 运送途中蓝块离得这么近，上坡前必须低头检查车旁
HAZARD_SIDE_M = 0.20          # 蓝块横向离车中线小于此值会被车身或车轮带着走
HAZARD_MEMORY_S = 4.0
TURN_CENTER_M = 0.13          # 转动中心在相机后方
# 车身与灰框的俯视轮廓（前, 右），相机为原点；用来推算出了画面的物块被蹭到了哪里
BODY_SHAPE = ((-0.20, -0.12), (0.20, -0.12), (0.20, 0.12), (-0.20, 0.12))
FRAME_SHAPE = ((0.10, -0.07), (0.31, -0.07), (0.40, 0.0), (0.31, 0.07), (0.10, 0.07))
ITEM_RADIUS_M = 0.024
# 舱门前只有零星物块挡路时，把灰框侧边贴到它旁边再转向，横着拨到场地外侧
BRUSH_MAX = 2                 # 每趟最多拨两次
BRUSH_SIDE_M = 0.15           # 贴过去时灰框中线与物块的横向距离
BRUSH_REACH_M = 0.46          # 拨动时物块离转动中心的距离，落在灰框侧边中段
BRUSH_OUT_DEG = 40.0
BRUSH_TIP_M = 0.72            # 拨动时转动中心离前沿至少这么远，灰框前端碰不到围栏
BRUSH_ROOM_M = 0.18           # 被拨的物块离前沿至少这么远
BRUSH_PILE = 4                # 要拨的物块达到这个数就是一堆，会互相顶着滑进去，不拨
BRUSH_ROOM_BLUE_M = 0.32      # 蓝块进安全区本轮直接结束，离得近就不碰，改走绕行
SWEEP_RADIUS_M = 0.62         # 原地转向时灰框扫过的半径
ROUTE_NOSE_M = 0.36           # 抬框时车身最前端离转动中心的距离（含一个物块）
SWEEP_OPEN_M = 0.42           # 抬框后只有车身会扫到
SWEEP_PAD_DEG = 18.0
GUARD_ROOM_M = 0.18           # 转向守门：被扫到的物块最后离前沿不到这么远，就不许这样转
GUARD_DRIFT = 0.05
GUARD_PASS_M = 0.70           # 离前沿比这更近时，普通物块也可能被扫进去（首绿之前会直接结束本轮），不放行
GUARD_PAD_DEG = 10.0
GUARD_TOUCH_M = 0.32          # 离转动中心这么近就是贴着车身
GUARD_FRAME_M = 0.50          # 转动中心到框尖
LEAVE_M = 0.32                # 不许转时先直行离开这么远
SWEEP_ROOM_M = 0.10           # 蓝块被扫到后离前沿不到这么远，就算会被带进安全区
ROUTE_HALF_M = 0.20           # 直行时两侧要空出的半宽：车身半宽加一个物块
ROUTE_TURN_M = 0.78           # 离己方区近于此值就不横着原地转：框尖扫过的半径 0.55m，会把旁边的物块扫进去
ROUTE_BACK_MAX_S = 0.90
# 回舱选路：在两个安全区之间的场地上取一批途经点，按“用时”挑最快的一条完整路线，然后沿着它走到底
ROUTE_GRID_M = 0.15
ROUTE_GAP_M = 0.74            # 转动中心离任一安全区前沿至少这么远才停下转向
ROUTE_FAR_M = 0.95            # 离对方区要更远：转向时会正对着它，太近会触发对方区保护
ROUTE_SIDE_M = 1.00           # 途经点离场地中线不超过这么远，再远框尖会刮围挡
ROUTE_TIP_M = TURN_CENTER_M + FRAME_TIP_M
ROUTE_LANE_M = 0.18           # 进舱这一段两侧要空出的半宽，与 _wrong_item_ahead 一致
ROUTE_LANE_BLUE_M = 0.24      # 蓝块要留得更宽，与 _hazard_blocks_delivery 一致，否则选中的路走到一半会被拦下
ROUTE_LANE_DEG = 25.0         # 斜着进舱的最大角度
ROUTE_MPS = 0.90
ROUTE_DPS = 85.0
ROUTE_LEG_S = 0.45            # 每多一段路，起步、停车和认路多花的时间
ROUTE_BLOCKED_S = 20.0        # 用时达到这个数说明路被堵死
ROUTE_HIT_S = 0.60            # 途中碰开一个普通物块折算的时间
ROUTE_SHIFTS_M = (0.0, 0.30, 0.50, -0.30, -0.50)    # 原地转会扫到蓝块时，先前进或后退这么远再转
ROUTE_CLOSE_TURN = 2.5        # 贴着安全区转向的代价倍数
ROUTE_KEEP_S = 1.50           # 新路线至少快这么多才改道，避免左右来回改主意
# 舱门前清障（车上没货时做）：抬起灰框，平行于围栏横穿舱门，用推板把挡路的推到安全区外侧
DOZE_GAPS_M = (0.42, 0.46, 0.50, 0.54, 0.58, 0.62, 0.66)     # 可选的车身中线到前沿的距离；再近车角会碰到围栏
DOZE_COVER_M = 0.085          # 物块离车身中线在此范围内才推得稳；挨着推板靠围栏一侧的角会被挤向安全区
DOZE_EDGE_M = 0.165           # 车身半宽加物块，超过就碰不到
DOZE_BLUE_M = 0.28            # 蓝块离前沿不到这么远就不推，换路线
DOZE_ITEM_M = 0.12
DOZE_NEAR_M = 0.35            # 去起点的路上，离前沿这么近的物块不能碰
DOZE_LEAD_M = 0.27            # 起推时推板离舱门中线这么远，先越过门前物块再推
DOZE_END_M = 0.52             # 推到离安全区中线这么远为止，已在安全区侧边以外
DOZE_BACK_M = 0.25
DOZE_COOLDOWN_S = 20.0        # 推完或放弃后隔这么久才再推
DOZE_LEGS = 4
DOZE_TRIES = 2                # 去起点的路走不通时，最多换几次方案（另一头起步，或换个距离）
DUP_SCORE = 0.50               # 低头时同一物块的两个面会各出一个框，分数低于此值且贴得很近的算重复
DOOR_HALF_M = 0.24            # 舱门前要看的半宽和纵深
DOOR_DEEP_M = 0.85
DOOR_OPEN_S = 0.40            # 舱门通不通隔这么久算一次
PUSH_IN_NEAR_M = 0.28         # 舱门前本来就该进这个舱的物块：离前沿不超过这么远、左右偏差不大时直接推进去
PUSH_IN_HALF_M = 0.10
PUSH_IN_COOLDOWN_S = 12.0
# 推不动：指令一直在前进，画面里远处的参照物却没有靠近，多半顶着对方的车或围挡
STALL_MOVE_M = 0.30           # 里程以为走了这么远
STALL_SEEN_M = 0.06           # 参照物的距离变化却不到这么多
STALL_CLOSER_M = 0.10         # 冲了一整段，堆的距离缩短不到这么多，也算推不动
STALL_FAR_M = 0.75            # 只用这么远以外的参照物，近处的物块会被顶着一起走
STALL_FRAMES = 4
STALL_COOLDOWN_S = 1.5
STRANDED_S = 30.0             # 同一处的物块在这段时间内抓起来又走不通达到次数，就先不抓它
STRANDED_M = 0.25
STRANDED_MAX = 2
STILL_S = 6.0                 # 这么久既没走也没转，就强制离开
TRIP_MAX = 3                  # 规则：一次转运超过 3 个，本轮直接结束
DELIVER_MAX_S = 15.0          # 一趟送这么久还没到，就地放下重来，避免带着货来回兜圈
SIDE_CHECK_MOVE_M = 0.12      # 低头检查过车旁后，至少再走这么远才值得再查
DETOUR_LIMIT = 5
ROUTE_LEGS_MAX = 2             # 一趟最多绕两段，之后直奔安全区
ROUTE_RETREAT_M = 0.45         # 途经点最多比现在远离己方区这么多，不许背对安全区绕远
ROUTE_MEM_S = 8.0              # 只按这么近期看到的物块选路和守门；再久里程已偏，会凭空造出障碍
BAY_BLOCK_S = 40.0            # 舱门口被蓝块堵住后，这段时间内先送另一个舱的物块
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
    return any(
        int(z["cid"]) in ZONE_CIDS
        and float(z["x1"]) - 20.0 <= dx <= float(z["x2"]) + 20.0
        and float(z["y1"]) <= dy2 <= float(z["y2"])
        for z in dets
    )


def _near_blue_corridor(d: dict, dets: list[dict]) -> bool:
    """去抓 d 会不会带上蓝块：蓝块挨着它，或就在去它那条直线的窄道里。按地面距离判断。"""
    (tf, tl), reach = _ground(d), math.hypot(*_ground(d))
    for b in dets:
        if int(b["cid"]) != CID_HAZARD or float(b.get("score") or 1.0) < 0.30:
            continue
        bf, bl = _ground(b)
        if _gap(d, b) <= TOUCH_BLUE_M:
            return True
        along, side = (bf * tf + bl * tl) / reach, abs(bl * tf - bf * tl) / reach
        if 0.0 < along < reach + 0.05 and side <= BLUE_LANE_M:
            return True
    return False


def _hazard_blocks_delivery(dets: list[dict]) -> bool:
    """Return True if a light-blue hazard sits in front delivery path.

    只忽略完全落在蓝色安全区内部的框（多为区内蓝色底面的误检）；底边超出安全区下沿的，
    是停在紫边前面的真蓝块，必须避让，否则会被一起推进安全区。
    """
    blue_zones = [d for d in dets if int(d["cid"]) == CID_BLUE_ZONE]
    for d in dets:
        if int(d["cid"]) != CID_HAZARD:
            continue
        if float(d.get("score") or 1.0) < 0.35:
            continue
        if int(d["y2"]) < 360:
            continue
        # 越近车身在画面里占得越宽，按地面横向距离判断，避免漏掉贴着车轮的蓝块
        near_edge = min(max(640.0, float(d["x1"])), float(d["x2"]))
        if not (int(d["x2"]) >= 420 and int(d["x1"]) <= 860) and (
            abs(ground_point(near_edge, float(d["y2"]))[1]) > HAZARD_SIDE_M
        ):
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


def choose_target(
    dets: list[dict],
    need_first_green: bool,
    current: dict | None = None,
    skip: Callable[[dict], bool] | None = None,
) -> dict | None:
    """Select best grab target: strongly prefer isolated single blocks for one-by-one transport."""
    allowed = (CID_ORDINARY,) if need_first_green else (CID_ORDINARY, CID_CORE, CID_CASUALTY)

    def _neighbor_dist(d: dict) -> float:
        dists = [
            bbox_center_distance(d, o)
            for o in dets
            if o is not d
            and int(o["cid"]) in ITEM_CIDS
            and abs(int(o["y2"]) - int(d["y2"])) <= 95
        ]
        return min(dists, default=999.0)

    def _is_crowded(d: dict) -> bool:
        return _neighbor_dist(d) <= 145.0

    def _mix_blocked(d: dict) -> bool:
        """通往目标的路上有不能与它同车的物块，直接去抓多半会混装。"""
        mates = (CID_ORDINARY,) if need_first_green else (CID_ORDINARY, CID_CORE)
        if int(d["cid"]) == CID_CASUALTY:
            mates = ()
        return any(
            o is not d
            and int(o["cid"]) in (CID_ORDINARY, CID_CORE, CID_CASUALTY)
            and int(o["cid"]) not in mates
            and obstacle_intersects_corridor(d, o, target_margin_px=30)
            for o in dets
        )

    def _rank(d: dict) -> float:
        tracked = (
            current is not None
            and int(current["cid"]) == int(d["cid"])
            and bbox_center_distance(current, d) < 180.0
        )
        nd = _neighbor_dist(d)
        crowded = nd <= 145.0
        isolated_bonus = 120.0 if nd >= 190.0 else 0.0
        # 规则分值：绿 5、黑 10、橙 15，一趟耗时相近，优先送分值高的
        bonus = {CID_ORDINARY: 0.0, CID_CORE: 90.0}.get(int(d["cid"]), 180.0)
        return (
            float(d["y2"])
            - 0.5 * abs(_cx(d) - 640.0)
            + bonus
            + isolated_bonus
            + (TRACK_BONUS if tracked else 0.0)
            - (500.0 if crowded else 0.0)
            - (400.0 if _mix_blocked(d) else 0.0)
        )

    candidates = [
        d
        for d in dets
        if int(d["cid"]) in allowed
        and 60.0 <= _cx(d) <= 1220.0
        and (
            int(d["y2"]) < 460
            or abs(_cx(d) - 640.0) <= 300.0
            or (
                current is not None
                and int(current["cid"]) == int(d["cid"])
                and abs(_cx(current) - _cx(d)) <= 360.0
            )
        )
        and not _in_any_zone(d, dets)
        and not _near_blue_corridor(d, dets)
        and not (skip is not None and skip(d))
    ]
    return max(candidates, key=_rank, default=None)


def _ground(d: dict) -> tuple[float, float]:
    return ground_point(_cx(d), float(d["y2"]))


def _gap(a: dict, b: dict) -> float:
    """两个物块接地点之间的地面距离（米）；像素距离会随远近变化，不能直接比较。"""
    (af, al), (bf, bl) = _ground(a), _ground(b)
    return math.hypot(af - bf, al - bl)


def push_out(shape: tuple[tuple[float, float], ...], pt: tuple[float, float], radius: float) -> tuple[float, float]:
    """物块（按圆算）与凸多边形重叠时，返回被挤到边外的新位置；不重叠则原样返回。"""
    best = None
    for (f0, r0), (f1, r1) in zip(shape, shape[1:] + shape[:1]):
        n = math.hypot(f1 - f0, r1 - r0)
        nf, nr = (r1 - r0) / n, (f0 - f1) / n
        gap = (pt[0] - f0) * nf + (pt[1] - r0) * nr - radius
        if gap >= 0.0:
            return pt
        if best is None or gap > best[0]:
            best = (gap, nf, nr)
    return pt[0] - best[0] * best[1], pt[1] - best[0] * best[2]


def needs_split(target: dict, dets: list[dict], need_first_green: bool) -> bool:
    """目标旁边挤着不能一起运的物块：框下去必然混装，得先用框尖撞开。"""
    near = [
        int(o["cid"]) for o in dets
        if o is not target and int(o["cid"]) in ITEM_CIDS
        and _gap(target, o) <= (TOUCH_BLUE_M if int(o["cid"]) == CID_HAZARD else TOUCH_M)
    ]
    return bool(near) and legal_load([int(target["cid"]), *near], need_first_green) is None


def item_clusters(dets: list[dict]) -> list[list[dict]]:
    """把安全区外挤在一起的物块（含蓝块）分组；大堆检测只认大片连通色块，两三块挤在一起要靠这里。"""
    left = [d for d in dets if int(d["cid"]) in ITEM_CIDS and not _in_any_zone(d, dets)]
    groups = []
    while left:
        group = [left.pop()]
        for d in group:
            near = [
                o for o in left
                if _gap(d, o) <= (TOUCH_BLUE_M if CID_HAZARD in (int(d["cid"]), int(o["cid"])) else TOUCH_M)
            ]
            left = [o for o in left if all(o is not n for n in near)]
            group.extend(near)
        groups.append(group)
    return groups


def legal_load(cids: list[int], need_first_green: bool, *, max_items: int = 2) -> int | None:
    """Evaluate competition cargo legality for items inside the gray plow pocket.

    Prefers clean single-block transport (max_items=2 only as a safe cap if two same-bay
    supplies tumble in together; never allows 3-block jams, hazards, or mixed orange).
    首趟只能有 1 个绿块：《评分与规则》2.3(10) 规定多于 1 个时本轮直接结束。
    """
    if not (1 <= len(cids) <= (1 if need_first_green else max_items)):
        return None
    cid_set = set(int(c) for c in cids)
    allowed = {CID_ORDINARY} if need_first_green else {CID_ORDINARY, CID_CORE, CID_CASUALTY}
    if not cid_set <= allowed:
        return None
    if CID_CASUALTY in cid_set:
        return CID_CASUALTY if len(cids) == 1 else None
    return min(cid_set)


def drop_duplicates(items: list[dict]) -> list[dict]:
    """去掉低头画面里同一物块的重复框，免得把 1 块数成 2 块、误判首趟超载。"""
    out: list[dict] = []
    for d in sorted(items, key=lambda d: -float(d.get("score") or 1.0)):
        dup = float(d.get("score") or 1.0) < DUP_SCORE and any(
            o["cid"] == d["cid"]
            and bbox_center_distance(o, d) < 0.8 * max(float(o["x2"]) - float(o["x1"]), float(d["x2"]) - float(d["x1"]))
            for o in out
        )
        if not dup:
            out.append(d)
    return out


def detect_ram_cluster(cv_blobs: list[dict]) -> tuple[float, int] | None:
    """返回最大的 OpenCV 大堆 (cx, y2)；只看连通区域，不看 YOLO 框数，开局也一样。"""
    top = max(cv_blobs, key=lambda b: (float(b.get("pile_score", 0.0)), int(b["area"])), default=None)
    if top is None or int(top["area"]) < PILE_AREA_PX:
        return None
    return float(top["cx"]), int(top.get("y2", 360))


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
        self.carrying_n = 0                    # 框里有几块；一趟不能超过 3 个

        # Progress & competition rule tracking
        self.opening_done = False
        self.ram_count = 0
        self.delivered_ordinary = 0
        self.completed_cycles: dict[int, int] = {0: 0, 1: 0, 2: 0}

        # Motion & deadline tracking
        self.deadline: float | None = None
        self.expired = False
        self.heading = 0.0
        self.fwd_t0: float | None = None
        self.last_cmd = ControlCommand(CTRL_MODE_STOP, 0, 0.0, PLOW_CRUISE_DEG, CAM_UP_DEG)
        self.last_seen_t = 0.0
        self.last_frame_t = -1.0

        # Sub-phase internal state
        self.soft_ram = False
        self.ram_kind = "deep"                 # deep 开局大堆 / mid 中途大堆 / split 两三块挤在一起
        self.ram_bearing = 0.0                 # 正在撞的物块堆方位；转向时靠它在画面里对上同一堆
        self.last_ram_t = -1e9
        self.ram_from = 0.0                    # 开始对准时的方位
        self.ram_depth_m = 0.0
        self.ram_left_m = 0.0                  # 离停止点还要走多远
        self.ram_hit = False                   # 框尖已碰到物块堆
        self.ram_back_m = 0.0
        self.ram_odo = 0.0
        self.ram_spots: list[tuple[float, float, float]] = []        # 撞过的位置（x, y, 时间）
        self.field_home: tuple[float, float] | None = None           # 按“大堆在场地正中”推算的己方区（前沿, 左边界）
        self.doze: tuple[float, float, float] | None = None          # 横推：（车身中线离前沿, 起点 v, 终点 v）
        self.doze_t = -1e9
        self.doze_casualty = False
        self.still_ref: tuple[float, float, float] | None = None     # 最近一次有明显位移或转向时的（x, y, 航向）
        self.still_s = 0.0               # 从那以后累计了多久；按帧累计，主循环卡顿时不会一下子算满
        self._still_now = 0.0
        self.still_count = 0
        self.beside_hits = 0             # 低头复查时连续几帧看到框外贴着不能同趟的物块
        self.ram_from_m = 0.0            # 开始冲撞时离堆多远
        self.stranded_loads: list[tuple[float, float, float]] = []   # 抓起来却走不通的位置（x, y, 时刻）
        self.stall_ref: list[tuple[int, float, float, float]] = []   # 推不动判断的参照物（类别, 前, 右, 当时里程）
        self.stall_hits = 0
        self.stall_yaw = 0.0
        self.stall_t = -1e9
        self.stall_count = 0
        self.doze_tries = 0
        self.guard_t = -1e9
        self.push_in_t = -1e9
        self.door_open: dict[bool, tuple[bool, float]] = {}          # {是否伤员舱: (通不通, 计算时间)}
        self.tangled: list[tuple[float, float, float]] = []          # 框到过蓝块或混装的位置（x, y, 时间）
        self.home_rim: tuple[float, float, float] | None = None      # 己方区前沿沿场地轴线的位置（位置, 时间, 里程）
        self.rim_jumps = 0
        self.home_left: tuple[float, float, float] | None = None     # 己方区左外角的横向位置，只用于规划绕行
        self.item_mem: list[dict[str, float]] = []                   # 看到过的物块（含蓝块）
        self.route_m = 0.0
        self.route_cost = 0.0                  # 当前路线预计用时（秒），达到 ROUTE_BLOCKED_S 表示走不通
        self.route: list[tuple[float, float]] = []                   # 选定路线上还没走到的途经点（里程坐标）
        self.route_yaw: float | None = None    # 选定路线最后一段的航向
        self.route_shift = 0.0                 # 转向前先前进（正）或后退（负）多远，让开旁边的蓝块
        self.brush_count = 0
        self.brush_end = 0.0
        self.route_legs = 0
        self.route_from_m = 0.0
        self.turn_goal: float | None = None
        self.turn_side = False

        self.grab_ready_t = 0.0
        self.grab_prev_cargo: int | None = None
        self.grab_invalid_hits = 0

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
        self.axis_rounds = 0
        self.no_zone_since: float | None = None
        self.zone_scan_leg = 0
        self.zone_scan_t0: float | None = None
        self.last_zone_box: dict | None = None
        self.last_zone_seen_t: float | None = None
        self.zone_jump_since: float | None = None
        self.rim_left_m = 0.0                  # 推坡时相机到紫边前沿的剩余距离
        self.repushing = False
        self.repush_count = 0
        self.drag_count = 0
        self.credited = False                  # 本趟是否已记过入舱成绩
        self.green_unverified = False          # 送过绿块但没能确认，值得回去再看一眼
        self.green_unverified_t = 0.0
        self.revisiting = False
        self.mixed_hits = 0
        self.zone_anchor: tuple[float, float, float] | None = None   # 安全区左外角的横向位置（位置, 时间, 里程）
        self.zone_full_t = -1e9                # 最近一次真正看全安全区的时间
        # 里程估算（起点任意，只用于几秒内的相对位置）
        self.odo_x = self.odo_y = self.odo_path = self.v_est = 0.0
        self.odo_signed = 0.0
        self._odo_yaw: float | None = None
        self.speed_scale = 1.0
        self._cal_ref: tuple[float, float, float] | None = None      # （前沿距离, 有向里程, 航向）
        self.side_step_m = 0.0
        self.side_start_m = 0.0
        self._drive_t0: float | None = None
        self._braked = False
        # 运送途中的蓝块与装载检查
        self.hazard_mem: list[tuple[float, float, float]] = []       # （x, y, 时间）
        self.hazard_close_t = -1e9
        self.load_checked_t = -1e9
        self.load_checked_m = -1e9
        self.load_reclosed = False             # 途中抬过框又落下，可能把旁边的物块一起扣进来，要低头复查
        self.carry_t = 0.0                     # 本趟货物框住的时间
        self.load_empty_hits = 0
        self.clear_moves = 0
        self.clear_pwm = 0
        self.back_from_t = 0.0
        self.back_from_m = 0.0
        self.detour_sign = 1.0     # 绕行方向：蓝块在右就往左绕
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
        self._last_rock_t = -1e9
        self.prop_count = 0
        self.rock_count = 0
        self.ram_block: list[tuple[float, float]] = []     # 被安全区保护拦下的（截止时间, 方位角）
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
            return PLOW_OPEN_DEG if self.phase == "BACK" or self.phase.startswith("DOZE") else PLOW_CLOSE_DEG
        if self.state == "RECOVER" and self.phase in ("ROCK_FWD", "ROCK_BACK") and self.carrying_cid is not None:
            return PLOW_CLOSE_DEG    # 框里有货就别松开
        if self.state in ("SCAN", "APPROACH"):
            if self.phase == "LEAVE":
                return PLOW_OPEN_DEG
            if self.phase in ("TURN", "MOVE_TURN"):
                gap = self._home_gap_m()    # 在安全区边上转头看时先抬框，免得把物块扫进去
                if gap is not None and not ROUTE_TURN_M < gap < ZONE_GAP_M - ROUTE_TURN_M:
                    return PLOW_OPEN_DEG
            return PLOW_CRUISE_DEG
        if self.state == "GRAB":
            return PLOW_CLOSE_DEG if self.phase == "CHECK" else PLOW_OPEN_DEG
        if self.state == "DELIVER":
            if self.phase in ("UNLOAD", "RETREAT", "VERIFY", "UTURN", "DRAG_AIM", "DRAG_IN"):
                return PLOW_OPEN_DEG
            if self.revisiting and self.phase in ("TURN_HOME", "DETOUR_TURN", "DETOUR_SIDE", "CLEAR", "APPROACH_ZONE"):
                return PLOW_OPEN_DEG      # 车上没货，抬着框走，不会扫到旁边的物块
            if self.phase in ("DRAG_HOOK", "DRAG_BACK"):
                return PLOW_CRUISE_DEG    # 框底高过 20mm 紫边又低于物块顶面，能勾着物块退出来
            if self.phase == "RAMP_PUSH" and self.repushing:
                return PLOW_OPEN_DEG
            # 框已伸到紫边上方时倒车要保持预抬，避免勾住紫边；离得远则落框，把物块一起带走
            if self.phase == "RAMP_PUSH" or (
                self.plow_prelifted
                and (
                    self.phase == "APPROACH_ZONE"
                    or (self.phase in ("DETOUR_BACK", "RETRY_BACK") and self._frame_over_rim())
                )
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
        self.fwd_t0 = None
        if self.state != "STOPPED":
            self._enter("STOPPED", "", reason)
        cmd = ControlCommand(CTRL_MODE_STOP, 0, self.yaw, PLOW_OPEN_DEG, CAM_UP_DEG)
        self.last_cmd = cmd
        self._flush_log(cmd)
        return cmd

    def notify_deadline_brake(self, now: float, mcu_yaw_deg: float) -> None:
        """Called by background safety timer if a timed push/turn hits its deadline before the next frame."""
        self.fwd_t0 = None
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
        self.opponent_ahead = any(
            int(d["cid"]) == self.opponent_cid
            and int(d["y2"]) >= 400
            and int(d["x2"]) > 420
            and int(d["x1"]) < 860
            for d in dets
        )

        if self.state == "STOPPED":
            return ControlCommand(CTRL_MODE_STOP, 0, self.yaw, PLOW_OPEN_DEG, CAM_UP_DEG)

        prev_t = self._prev_step_t
        self._prev_step_t = self.now
        self._update_odometry(0.0 if prev_t is None else self.now - prev_t)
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
        self._shove_items()
        if not self.is_low_cam:
            self._track_home_zone()
            self._track_home_rim()
            self._track_hazards()
            self._track_items()

        gap = 0.0 if prev_t is None else self.now - prev_t
        if self.hold_reason is not None or gap > INTERRUPT_GAP_S:
            cmd = self._resume_after_interruption(self.hold_reason or "frame_gap")
        else:
            self.expired = self.deadline is not None and self.now >= self.deadline
            stuck_reason = self._check_chassis_stuck(gap)
            if stuck_reason is None and self._drive_stalled():
                cmd = self._start_stall_escape()
            elif stuck_reason == "stuck_turn_backoff":
                self._reset_turn_stall()
                cmd = self._start_recover(stuck_reason, turn_away=True)
            elif stuck_reason == "stuck_turn_rock":
                cmd = self._start_rock()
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
        cmd = self._limit_near_zone(self._rearm_turn(self._guard_turn(self._keep_moving(cmd))))
        if cmd.cam_deg != self.last_cmd.cam_deg:
            self._cam_ready_t = self.now + CAM_SETTLE_S
        self.last_cmd = cmd
        if cmd.mode == CTRL_MODE_DRIVE_YAW and cmd.speed_pwm > 0:
            if self.fwd_t0 is None:
                self.fwd_t0 = self.now
        else:
            self.fwd_t0 = None
        self._flush_log(cmd)
        return cmd

    # ------------------------------------------------------------------
    # 中断暂停与恢复
    # ------------------------------------------------------------------
    def _hold(self, reason: str) -> ControlCommand:
        """外部异常时原地刹停并保持当前舵机角度，状态不丢；异常消失后自动恢复。"""
        self.still_ref = None
        if self.hold_reason != reason:
            self.hold_reason = reason
            self._pending_events.append(
                {"state": self.state, "phase": self.phase, "reason": f"hold_{reason}"}
            )
        self.fwd_t0 = None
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
        self.fwd_t0 = None
        self._reset_turn_stall()
        if self.state == "DELIVER":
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
        if self._stall_s >= ROCK_STALL_S and self.now - self._last_rock_t >= ROCK_COOLDOWN_S and self._rock_clear():
            return "stuck_turn_rock"
        return "stuck_turn_stall" if self._stall_s >= STUCK_TURN_STALL_S else None

    def _drive_stalled(self) -> bool:
        """一直在往前开，远处的参照物却没靠近：顶着什么推不动（模型不认识对方的车，只能这样发现）。"""
        cmd = self.last_cmd
        if (
            cmd.mode != CTRL_MODE_DRIVE_YAW or cmd.speed_pwm <= 0 or self.is_low_cam or self.phase == "RAMP_PUSH"
            or self.now - self.stall_t < STALL_COOLDOWN_S or self.frame_t < self._cam_ready_t
        ):
            self.stall_ref, self.stall_hits = [], 0
            return False
        far = [
            (int(d["cid"]), *_ground(d)) for d in self.dets
            if int(d["y2"]) < 700 and int(d["x1"]) > 4 and int(d["x2"]) < 1275 and _ground(d)[0] >= STALL_FAR_M
        ]
        if not self.stall_ref or abs(wrap_yaw_deg(self.yaw - self.stall_yaw)) > 6.0:
            self.stall_ref, self.stall_yaw, self.stall_hits = [(*f, self.odo_signed) for f in far], self.yaw, 0
            return False
        moved = self.odo_signed - self.stall_ref[0][3]
        if moved < STALL_MOVE_M:
            return False
        near = lambda a, b, shift: a[0] == b[0] and math.hypot(a[1] - (b[1] - shift), a[2] - b[2]) <= STALL_SEEN_M
        still = sum(any(near(f, r, 0.0) for r in self.stall_ref) for f in far)
        moving = sum(any(near(f, r, k * moved) for r in self.stall_ref for k in (0.7, 1.0, 1.3)) for f in far)
        if moving or not still:
            self.stall_ref, self.stall_hits = [], 0      # 参照物确实在靠近，或已经换了一批
            return False
        self.stall_hits += 1
        return self.stall_hits >= STALL_FRAMES

    def _start_stall_escape(self) -> ControlCommand:
        """先退开再换方向；车上有货就带着货绕过去。不能一直顶着：主动冲撞对方会结束本轮。"""
        self.stall_t, self.stall_ref, self.stall_hits = self.now, [], 0
        self.stall_count += 1
        if self.state == "RAM":
            self.ram_block.append((self.now + 3.0 * RAM_BLOCK_S, self.yaw))
        elif self.target is not None:
            self._avoid.append((self.now + LOSS_AVOID_S, self.yaw))
        if self.state == "DELIVER" and not self.revisiting:
            # 把前方看不见的障碍记成要绕开的东西，选路时就会避开
            x, y = self._to_world((FRAME_TIP_M + 0.08, 0.0))
            self.item_mem.append(dict(cid=CID_HAZARD, x=x, y=y, t=self.now - ITEM_MEMORY_S + 6.0, skip=-1e9, miss=0))
            self.route = []
            self.deliver_detours += 1
            self.back_from_t, self.heading = self.now, self.yaw
            return self._enter("DELIVER", "DETOUR_BACK", "drive_stall", 0.55, pwm=RETREAT_PWM, yaw=self.heading)
        return self._start_recover("drive_stall", turn_away=True)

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
        return replace(
            cmd, target_yaw_deg=wrap_yaw_deg(goal + math.copysign(TURN_REARM_NUDGE_DEG, err))
        )

    # ------------------------------------------------------------------
    # 里程、己方安全区与蓝块跟踪
    # ------------------------------------------------------------------
    def _update_odometry(self, dt: float) -> None:
        """按上一条指令估算车速和位移；只用于几秒内的相对位置，不当作绝对定位。"""
        dt = min(max(0.0, dt), 0.25)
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
        # 转向时相机绕车体中心摆动，掉一次头就会移动二十多厘米
        if self._odo_yaw is not None:
            b = math.radians(self._odo_yaw)
            self.odo_x -= TURN_CENTER_M * (math.sin(a) - math.sin(b))
            self.odo_y += TURN_CENTER_M * (math.cos(a) - math.cos(b))
        self._odo_yaw = self.yaw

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

    def _track_home_zone(self) -> None:
        """记住安全区左外角的位置；只框到一部分时，用它判断看到的是左舱、右舱还是整个安全区。"""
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
            # 框被画面边缘切掉时，露出的多半是整个安全区的一角；当成“半个舱”去补全会凭空多出半个舱，
            # 12-23 晚唯一推出去的绿块就是这样推到区外的
            clipped = float(d["x1"]) <= 4.0 or float(d["x2"]) >= 1275.0
            if side is None and anchor is not None and sides and not (clipped and self.now - self.zone_full_t > CLIP_TRUST_S):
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
            if d is best and side is not None and set(sides) == {"full"}:
                self.home_left = (sides[side], self.now, self.odo_path)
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
            if pt[0] <= HAZARD_NEAR_M and abs(pt[1]) <= 0.30:
                self.hazard_close_t = self.now
            wx, wy = self._to_world(pt)
            self.hazard_mem = [h for h in self.hazard_mem if math.hypot(h[0] - wx, h[1] - wy) > 0.15]
            self.hazard_mem.append((wx, wy, self.now))

    def _along_home(self, wx: float, wy: float) -> float:
        """里程坐标沿“正对己方区”方向的位置。"""
        h = math.radians(compute_home_zone_yaw(self.mcu_zone, self.alliance))
        return -math.sin(h) * wx + math.cos(h) * wy

    def _track_home_rim(self) -> None:
        """由看到的任一安全区推算己方区前沿的位置；两个安全区的间距由规则图给定。"""
        if self.now - self.yaw_jump_t < 0.20:
            return
        here = self._along_home(self.odo_x, self.odo_y)
        for cid, turn in ((self.opponent_cid, 180.0), (self.home_cid, 0.0)):
            zone = max(
                (d for d in self.dets if int(d["cid"]) == cid),
                key=lambda d: int(d["x2"]) - int(d["x1"]), default=None,
            )
            off = wrap_yaw_deg(self._off_axis_deg(self.yaw) - turn)
            if zone is None or int(zone["y2"]) >= CLOSE_ZONE_Y2 or abs(off) > OBLIQUE_MAX_DEG:
                continue
            line = zone_front_line(zone, off)
            gap = -line.depth((0.0, 0.0))
            # 只露出一小条时，看到的多半是侧边而不是前沿，会把安全区算远
            if line.span < RIM_MIN_SPAN_M or not 0.2 <= gap <= ZONE_GAP_M:
                continue
            rim = here + gap if turn == 0.0 else here - gap + ZONE_GAP_M
            old = self.home_rim
            fresh = old is not None and self.now - old[1] < 3.0 and self.odo_path - old[2] < 1.0
            self.rim_jumps = self.rim_jumps + 1 if fresh and abs(rim - old[0]) > RIM_JUMP_M else 0
            if self.rim_jumps == 0 or self.rim_jumps >= 6:    # 突跳要连续多帧一致才采信
                self.home_rim, self.rim_jumps = (rim, self.now, self.odo_path), 0

    def _zone_ahead_m(self, heading: float) -> float | None:
        """沿 heading 方向到安全区前沿所在直线的距离；没有可信的参考时返回 None。"""
        rim = self.home_rim
        if rim is None or self.now - rim[1] > ZONE_SEEN_S or self.odo_path - rim[2] > ZONE_SEEN_M:
            return None
        gap = rim[0] - self._along_home(self.odo_x, self.odo_y)
        c = math.cos(math.radians(self._off_axis_deg(heading)))
        if abs(c) < 0.17:
            return 9.0    # 几乎横着走，碰不到安全区
        return (gap / c if c > 0.0 else (gap - ZONE_GAP_M) / c) - ZONE_DRIFT * (self.odo_path - rim[2])

    def _track_items(self) -> None:
        """记住安全区外物块的位置；转到别处后仍知道该往哪边找。"""
        self.item_mem = [m for m in self.item_mem if self.now - m["t"] <= ITEM_MEMORY_S]
        if self.now - self.yaw_jump_t < 0.20:
            return
        seen = []
        for d in self.dets:
            if int(d["cid"]) not in ITEM_CIDS or _in_any_zone(d, self.dets):
                continue
            pt = _ground(d)
            if pt[0] <= 2.0:
                x, y = self._to_world(pt)
                seen.append(dict(cid=int(d["cid"]), x=x, y=y, t=self.now, skip=-1e9, miss=0))
        kept = []
        for m in self.item_mem:
            match = next((
                n for n in seen if n["cid"] == m["cid"] and math.hypot(n["x"] - m["x"], n["y"] - m["y"]) <= ITEM_MATCH_M
            ), None)
            if match is not None:
                match["skip"] = max(match["skip"], m["skip"])
                continue
            dist, rel = self._item_polar(m)
            x = 640.0 - math.tan(math.radians(rel)) * FOCAL_PX
            hidden = any(float(d["x1"]) - 12.0 <= x <= float(d["x2"]) + 12.0 and _ground(d)[0] < dist for d in self.dets)
            if 0.40 <= dist <= 1.40 and abs(rel) <= 28.0 and not hidden:
                m["miss"] += 1        # 应该看得见却没看见，多半已被推走
            if m["miss"] < 8:
                kept.append(m)
        self.item_mem = kept + seen

    def _shove_items(self) -> None:
        """车身或灰框压到记住的物块时，它其实已被推开：跟着更新位置，免得以为它还在原处。"""
        shapes = [BODY_SHAPE, FRAME_SHAPE] if self.last_cmd.plow_deg >= PLOW_CRUISE_DEG - 4 else [BODY_SHAPE]
        a = math.radians(self.yaw)

        def moved(x: float, y: float) -> tuple[float, float] | None:
            dx, dy = x - self.odo_x, y - self.odo_y
            if math.hypot(dx, dy) > 0.50:
                return None
            old = pt = (-math.sin(a) * dx + math.cos(a) * dy, math.cos(a) * dx + math.sin(a) * dy)
            for shape in shapes:
                pt = push_out(shape, pt, ITEM_RADIUS_M)
            return None if pt == old else self._to_world(pt)

        for m in self.item_mem:
            new = moved(m["x"], m["y"])
            if new is not None:
                m["x"], m["y"] = new
        self.hazard_mem = [(*(moved(x, y) or (x, y)), t) for x, y, t in self.hazard_mem]

    def _item_polar(self, m: dict[str, float]) -> tuple[float, float]:
        """记住的物块相对车的（距离, 方位偏角），左正右负。"""
        dx, dy = m["x"] - self.odo_x, m["y"] - self.odo_y
        return math.hypot(dx, dy), wrap_yaw_deg(math.degrees(math.atan2(-dx, dy)) - self.yaw)

    def _wanted(self, cid: int) -> bool:
        if cid == CID_HAZARD:
            return False
        if self.delivered_ordinary < 1:
            return cid == CID_ORDINARY
        return self.now >= self.bay_blocked.get(cid == CID_CASUALTY, -1e9)

    def _recall_item(self) -> dict[str, float] | None:
        """画面外最近的、值得去看的物块。"""
        best = None
        for m in self.item_mem:
            dist, rel = self._item_polar(m)
            if self._wanted(int(m["cid"])) and self.now >= m["skip"] and abs(rel) > 32.0:
                if best is None or dist < best[0]:
                    best = (dist, m)
        return None if best is None else best[1]

    def _skip_items_in_view(self) -> None:
        for m in self.item_mem:
            if abs(self._item_polar(m)[1]) <= 36.0:
                m["skip"] = self.now + ITEM_SKIP_S

    def _turn_sweeps_in(self, goal_yaw: float, *, plow_deg: int | None = None, blue_only: bool = False) -> bool:
        """从当前位置转到 goal_yaw，会不会把蓝块（送货时还包括不能同趟的物块）扫进任一安全区。"""
        rim, turn = self.home_rim, wrap_yaw_deg(goal_yaw - self.yaw)
        if rim is None or abs(turn) <= TURN_TOL_DEG:
            return False
        frame = self._home_frame()             # 还没看全过安全区时不知道左右范围，只按前沿判断
        spare = GUARD_ROOM_M + min(0.12, GUARD_DRIFT * max(0.0, self.odo_path - rim[2] - 2.0))     # 走得越久里程越不准
        plow = self.last_cmd.plow_deg if plow_deg is None else plow_deg
        radius = SWEEP_RADIUS_M if plow >= PLOW_CRUISE_DEG - 4 else SWEEP_OPEN_M
        a = math.radians(self.yaw)
        cu, cv = self._home_uv(self.odo_x + math.sin(a) * TURN_CENTER_M, self.odo_y - math.cos(a) * TURN_CENTER_M)
        if radius + spare < rim[0] - cu < ZONE_GAP_M - radius - spare:
            return False    # 离两个安全区都够远，扫到也带不进去
        carrying = self.state == "DELIVER" and not self.revisiting
        # 首个绿块没送到之前，任何别的物块先进去都会结束本轮，空车时也要防
        single = self.delivered_ordinary < 1 or (carrying and self.carrying_cid == CID_CASUALTY)
        off, side = self._off_axis_deg(self.yaw), math.copysign(1.0, turn)
        mid = None if frame is None else frame[1] + 0.5 * ZONE_WIDTH_M
        for m in self.item_mem:
            if self.now - m["t"] > ROUTE_MEM_S:
                continue
            if m["cid"] != CID_HAZARD and (blue_only or not (single or (carrying and m["cid"] == CID_CASUALTY))):
                continue
            u, v = self._home_uv(m["x"], m["y"])
            dist = math.hypot(u - cu, v - cv)
            if dist > radius:
                continue
            rel = wrap_yaw_deg(math.degrees(math.atan2(cv - v, u - cu)) - off) * side     # 沿转动方向为正
            # 紧贴车身的物块，里程差十几厘米方位就全变了，一律按会扫到算
            if dist > GUARD_TOUCH_M and not 0.0 <= rel <= abs(turn) + GUARD_PAD_DEG:
                continue
            end = math.radians(off + side * (max(rel, abs(turn) + 12.0) if rel >= 0.0 else abs(turn) + 12.0))
            far = max(dist, GUARD_TOUCH_M)     # 贴着车身的会被车角甩到更远处
            if m["cid"] == CID_HAZARD and dist <= GUARD_TOUCH_M:
                far = GUARD_FRAME_M            # 转完放下灰框时，压在框下的蓝块会被顶到框尖外
            eu, ev = cu + far * math.cos(end), cv - far * math.sin(end)
            near_home = rim[0] - max(u, eu) < spare
            near_other = m["cid"] == CID_HAZARD and min(u, eu) - (rim[0] - ZONE_GAP_M) < spare
            if (near_home or near_other) and (
                mid is None or min(abs(v - mid), abs(ev - mid)) < 0.5 * ZONE_WIDTH_M + 0.10
            ):
                return True
        return False

    def _guard_turn(self, cmd: ControlCommand) -> ControlCommand:
        """统一守门：任何转向只要会把蓝块扫进安全区就不执行，改为先直行离开，或放下货物重来。"""
        if cmd.mode != CTRL_MODE_TURN_YAW or not self._turn_sweeps_in(cmd.target_yaw_deg, plow_deg=cmd.plow_deg):
            return cmd
        if self.state == "DELIVER":
            if self.phase in ("BRUSH_AIM", "BRUSH", "UTURN", "DRAG_AIM"):
                return cmd    # 这几步在规划时已核对过
            if self.phase in ("TURN_HOME", "DETOUR_TURN", "APPROACH_ZONE") and self.now - self.guard_t > 1.0:
                self.guard_t = self.now
                self.route = []
                cmd = self._start_deliver("sweep_guard", shift_first=True)     # 重新选路：先前进或后退让开再转
                if cmd.mode != CTRL_MODE_TURN_YAW or not self._turn_sweeps_in(cmd.target_yaw_deg, plow_deg=cmd.plow_deg):
                    return cmd
            gap = self._home_gap_m()
            if gap is not None and gap >= GUARD_PASS_M and not self._turn_sweeps_in(
                cmd.target_yaw_deg, plow_deg=cmd.plow_deg, blue_only=True
            ):
                return cmd    # 已让开过、离前沿够远、旁边又没有蓝块：照常送，不把手里的物块扔掉重来
            return self._start_recover("deliver_blocked", turn_away=False)
        return self._start_leave()

    def _keep_moving(self, cmd: ControlCommand) -> ControlCommand:
        """总保险：不管卡在哪个环节，太久没有位移也没有转向，就强制直行离开（停满 15 秒本轮结束）。"""
        dt, self._still_now = min(0.25, max(0.0, self.now - self._still_now)), self.now
        ref = self.still_ref
        if ref is None or math.hypot(self.odo_x - ref[0], self.odo_y - ref[1]) > 0.05 or (
            abs(wrap_yaw_deg(self.yaw - ref[2])) > 6.0
        ):
            self.still_ref, self.still_s = (self.odo_x, self.odo_y, self.yaw), 0.0
            return cmd
        self.still_s += dt
        if self.still_s < STILL_S or self.state == "STOPPED":
            return cmd
        self.still_s = STILL_S - 2.0      # 仍不动，2 秒后再来一次
        self.still_count += 1
        self.carrying_cid, self.carrying_cids = None, ()
        return self._start_leave()

    def _start_leave(self) -> ControlCommand:
        """贴着安全区又不能转：抬框直行离开一小段，往前往后挑离蓝块和安全区远的一头。

        两头都有蓝块时也要走：直行只会把它往前顶，只要前方离安全区够远就带不进去；
        原地干等则一直等不出结果，停满 15 秒本轮就结束。
        """
        if self.state == "RAM":
            self.ram_block.append((self.now + RAM_BLOCK_S, self.ram_bearing))
        a = math.radians(self._off_axis_deg(self.yaw))
        best = None
        for sign in (1.0, -1.0):
            ahead = self._rim_ahead_m(self.yaw if sign > 0.0 else wrap_yaw_deg(self.yaw + 180.0))
            blue = min((
                f * sign for f, r in (self._item_rel(m) for m in self.item_mem if m["cid"] == CID_HAZARD)
                if f * sign > 0.05 and abs(r) <= ROUTE_HALF_M
            ), default=9.0)
            clear = blue >= LEAVE_M + 0.30
            # 前面有蓝块时，它会被顶在车头（或车尾）前一起走
            if ahead < LEAVE_M + (0.30 if clear else FRAME_TIP_M + 0.20 if sign > 0.0 else 0.45):
                continue
            score = (2.0 if clear else 0.0) + min(blue, 1.0) - 0.5 * sign * math.cos(a)      # 优先离开己方区
            if best is None or score > best[0]:
                best = (score, sign)
        if best is None:
            return self._cmd()
        self.heading, self.route_m, self.route_from_m = self.yaw, best[1] * LEAVE_M, self.odo_signed
        pwm = DRIVE_PWM if best[1] > 0.0 else RETREAT_PWM
        return self._enter("SCAN", "LEAVE", "sweep_guard", 0.95, pwm=pwm, yaw=self.heading)

    def _rim_ahead_m(self, heading: float) -> float:
        """沿 heading 到安全区前沿的距离；太久没看到安全区时按最后记住的位置算，并多留余量。"""
        ahead = self._zone_ahead_m(heading)
        if ahead is not None:
            return ahead
        if self.home_rim is None:
            return 9.0
        gap = self.home_rim[0] - self._along_home(self.odo_x, self.odo_y)
        c = math.cos(math.radians(self._off_axis_deg(heading)))
        return 9.0 if abs(c) < 0.17 else (gap / c if c > 0.0 else (gap - ZONE_GAP_M) / c) - 0.10

    def _item_rel(self, m: dict[str, float]) -> tuple[float, float]:
        """记住的物块相对相机的（前, 右）。"""
        a = math.radians(self.yaw)
        dx, dy = m["x"] - self.odo_x, m["y"] - self.odo_y
        return -math.sin(a) * dx + math.cos(a) * dy, math.cos(a) * dx + math.sin(a) * dy

    def _wrong_item_ahead(self, zone: dict) -> dict | None:
        """返回会被一起顶进安全区、却不能与车上货物同趟的物块（蓝块由 _hazard_blocks_delivery 处理）。

        首个绿块和伤员都必须单独转运，前面或车旁再带进任何一块，本轮就会结束；
        运物资时则不能带进伤员。
        """
        line = zone_front_line(zone, self._off_axis_deg(self.yaw))
        single = self.carrying_cid == CID_CASUALTY or self.delivered_ordinary < 1
        count = self.carrying_n               # 能同趟的也会一起顶进去，合计不能超过 3 个
        for d in self.dets:
            if int(d["cid"]) not in ITEM_CIDS or int(d["cid"]) == CID_HAZARD:
                continue
            pt = _ground(d)
            half = FRONT_HALF_M + (0.05 if int(d["cid"]) == CID_CASUALTY else 0.02)
            # 压在围栏上的也会被一起推进去；斜着看时画面算出的前沿不准，里程推算认为还在外面的也算
            outside = line.depth(pt) < 0.07 or (
                self.home_rim is not None and self._along_home(*self._to_world(pt)) < self.home_rim[0]
            )
            if abs(pt[1]) > half or not outside:
                continue
            if single or int(d["cid"]) == CID_CASUALTY:
                return d
            count += 1
            if count > TRIP_MAX:
                return d
        for m in self.item_mem:     # 贴在车旁、已出画面的物块会被车头两角顶着走
            dist, rel = self._item_polar(m)
            fwd, side = dist * math.cos(math.radians(rel)), -dist * math.sin(math.radians(rel))
            if not (0.0 < fwd <= SIDE_BLIND_M and abs(side) <= SIDE_HALF_M):
                continue
            count += m["cid"] != CID_HAZARD and self.carry_t + 0.5 < m["t"] < self.now - 0.1     # 框住货物之后才看到、现在被挡住的
            if single or m["cid"] in (CID_CASUALTY, CID_HAZARD) or count > TRIP_MAX:
                return {"cid": m["cid"], "x1": 640.0 + 1e3 * side, "x2": 640.0 + 1e3 * side, "y1": 700, "y2": 719}
        return None

    def _frame_over_rim(self) -> bool:
        """灰框前端是否已伸到紫边上方。"""
        z = self.last_zone_box
        return z is not None and self._rim_distance(z) <= FRAME_TIP_M

    def _rim_distance(self, zone: dict) -> float:
        """车正前方到紫边前沿的距离（从相机算起）。"""
        y = zone_rim_y_at(zone, 640.0, self._off_axis_deg(self.yaw))
        return ground_point(640.0, y)[0]

    def _zone_aim_x(self, zone: dict) -> float:
        """目标舱中心的横坐标。

        框被画面切掉一侧时，按可见宽度的比例找舱中心会越瞄越偏（切得越多偏得越多，车跟着越转越歪，
        最后推到区外），这时改用里程记住的安全区边角；没有边角可用再退回按画面瞄准。
        """
        unknown = self._zone_side_unknown(zone)
        clipped = float(zone["x1"]) <= 4.0 or float(zone["x2"]) >= 1275.0
        seen_x = 0.5 * (float(zone["x1"]) + float(zone["x2"]))
        if clipped and abs(seen_x - 640.0) > 200.0 and self.now - self.zone_full_t > CLIP_TRUST_S:
            return seen_x      # 只露出一角：先转过去看全，不靠推算
        if unknown or (clipped and zone.get("div_xy") is None):
            x = self._bay_aim_x()
            if x is not None:
                return x
        if unknown:    # 分不清左右：先对着看到的部分靠近
            return 0.5 * (float(zone["x1"]) + float(zone["x2"]))
        return compute_safe_zone_aim_x(zone, self.carrying_cid or CID_ORDINARY)

    def _home_corner(self) -> tuple[float, float] | None:
        """里程坐标里己方区（前沿, 左边界）的位置；太久没看清就不可信。"""
        rim, left = self.home_rim, self.home_left
        if rim is None or left is None or any(
            self.now - m[1] > CORNER_S or self.odo_path - m[2] > CORNER_M for m in (rim, left)
        ):
            return None
        return rim[0], left[0]

    def _bay_aim_x(self) -> float | None:
        """按里程推算的目标舱中心在画面里的横坐标。"""
        corner = self._home_corner()
        if corner is None:
            return None
        bay = 0.75 if self.carrying_cid == CID_CASUALTY else 0.25
        ahead = corner[0] + BAY_AIM_DEPTH_M - self._along_home(self.odo_x, self.odo_y)
        side = corner[1] + bay * ZONE_WIDTH_M - self._home_lateral((0.0, 0.0))
        a = math.radians(self._off_axis_deg(self.yaw))
        fwd, right = ahead * math.cos(a) - side * math.sin(a), side * math.cos(a) + ahead * math.sin(a)
        return None if fwd <= 0.15 else 640.0 + FOCAL_PX * right / fwd

    def _zone_side_unknown(self, zone: dict) -> bool:
        return zone.get("half") is None and zone_is_partial(
            zone, off_axis_deg=self._off_axis_deg(self.yaw)
        )

    # ------------------------------------------------------------------
    # Safe-ramming checks
    # ------------------------------------------------------------------
    def _ram_room(self, heading: float, pile_x: float, dist: float) -> float | None:
        """正前方 dist 处到安全区前沿还有多远。画面里看得见就用画面，看不见用里程推算，取较小者。"""
        rooms = [
            ground_point(640.0, float(z["y2"]))[0] - dist
            for z in self.dets
            if int(z["cid"]) in ZONE_CIDS and float(z["x1"]) - 220.0 <= pile_x <= float(z["x2"]) + 220.0
        ]
        ahead = self._zone_ahead_m(heading)
        if ahead is not None:
            rooms.append(ahead - dist)
        if not rooms:
            off = abs(self._off_axis_deg(heading))
            return None if off < 22.0 or off > 158.0 else 9.0    # 正对某个安全区却不知道多远，不冒险
        return min(rooms)

    def _ram_depth(self, heading: float, pile_x: float, pile_y2: float, want: float) -> float | None:
        """允许插入物块堆的深度；离安全区太近、或不知道离多远时返回 None。"""
        if self.opponent_ahead:
            return None
        here = ground_point(pile_x, pile_y2)
        room = self._ram_room(heading, pile_x, here[0])
        if room is None:
            return None
        blue = any(int(d["cid"]) == CID_HAZARD and math.dist(_ground(d), here) <= 0.35 for d in self.dets)
        depth = min(want, room - (RAM_ROOM_BLUE_M if blue else RAM_ROOM_M))
        return depth if depth >= RAM_MIN_M else None

    def _ram_guarded(self, heading: float, pile_x: float) -> bool:
        """冲撞途中的硬保护：不管物块堆在哪，相机离安全区前沿都不得小于 RAM_STOP_M。"""
        room = self._ram_room(heading, pile_x, 0.0)
        return self.opponent_ahead or room is None or room < RAM_STOP_M

    def _near_zone_stop(self, pwm: int) -> bool:
        """再往前（或往后）走就会把物块顶进安全区。

        倒车看不见身后，抓取时低头也看不见安全区，所以按里程推算。只有正对己方区送货时不受限制。
        """
        if pwm > 0:
            if self.state == "DELIVER" and self.phase in ("APPROACH_ZONE", "RAMP_PUSH", "BRUSH_IN", "DRAG_IN"):
                return False    # BRUSH_IN、DRAG_IN 的行程在规划时已按离前沿的距离核对过
            ahead = self._zone_ahead_m(self.yaw)
            if not self.is_low_cam:    # 车轮打滑时里程会多算，看得见安全区就取两者中较近的
                seen = []
                for z in self.dets:
                    if int(z["cid"]) in ZONE_CIDS:
                        dist = ground_point(640.0, float(z["y2"]))[0]
                        side = FOCAL_PX * (FRONT_HALF_M + 0.10) / dist    # 车身半宽再加一个物块
                        if float(z["x1"]) - side <= 640.0 <= float(z["x2"]) + side:
                            seen.append(dist)
                ahead = min([a for a in (ahead, *seen) if a is not None], default=None)
            limit = ROUTE_TURN_M - 0.06 if self.state == "DELIVER" else RAM_TIP_M + GRAB_ROOM_M
            if self.phase == "DOZE_GO":
                limit = PUSHER_M + 0.06   # 抬着框，只有车头会碰到围栏；起点就在围栏附近
        else:
            ahead, limit = self._zone_ahead_m(wrap_yaw_deg(self.yaw + 180.0)), REAR_M + REAR_CLEAR_M
        return ahead is not None and ahead <= limit

    def _limit_near_zone(self, cmd: ControlCommand) -> ControlCommand:
        if cmd.mode != CTRL_MODE_DRIVE_YAW or cmd.speed_pwm == 0 or not self._near_zone_stop(cmd.speed_pwm):
            return cmd
        return replace(cmd, mode=CTRL_MODE_STOP, speed_pwm=0, target_yaw_deg=self.yaw)

    def _home_gap_m(self) -> float | None:
        """相机到己方区前沿所在直线的距离，与车头朝向无关。"""
        return self._zone_ahead_m(compute_home_zone_yaw(self.mcu_zone, self.alliance))

    def _crowded(self, d: dict) -> bool:
        """现在直接去框会不会混装：看眼前的邻块，也看刚才在这里框错过没有。"""
        if needs_split(d, self.dets, self.delivered_ordinary < 1):
            return True
        x, y = self._to_world(_ground(d))
        return any(math.hypot(h[0] - x, h[1] - y) <= TOUCH_BLUE_M for h in self.hazard_mem) or self._is_tangled(x, y)

    def _worth_grabbing(self, d: dict) -> bool:
        """挤着的物块先撞一次；撞过了、或现在不该再撞，就直接去框（旁边有蓝块的除外）。"""
        blue = any(int(o["cid"]) == CID_HAZARD and _gap(d, o) <= TOUCH_BLUE_M for o in self.dets)
        if blue or self._is_tangled(*self._to_world(_ground(d))):
            return False    # 刚抓失败过，原样再抓还是失败
        return (
            self._spot_rams(_cx(d), float(d["y2"])) >= RAM_SPOT_MAX
            or self.now - self.last_ram_t < RAM_GAP_S or self.ram_count >= RAM_MAX
        )

    def _is_tangled(self, x: float, y: float) -> bool:
        """刚在这个位置框到过蓝块或混装。"""
        return any(self.now - p[2] <= TANGLE_S and math.hypot(p[0] - x, p[1] - y) <= TOUCH_BLUE_M for p in self.tangled)

    def _note_tangle(self) -> None:
        """记下灰框正前方这个位置，下次先撞散再抓。"""
        self.tangled = [p for p in self.tangled if self.now - p[2] <= TANGLE_S]
        self.tangled.append((*self._to_world((RAM_TIP_M, 0.0)), self.now))

    def _spot_rams(self, pile_x: float, pile_y2: float) -> int:
        x, y = self._to_world(ground_point(pile_x, pile_y2))
        self.ram_spots = [p for p in self.ram_spots if self.now - p[2] <= RAM_SPOT_S]
        return sum(math.hypot(p[0] - x, p[1] - y) <= RAM_SPOT_M for p in self.ram_spots)

    def _piles(self) -> list[tuple[float, float, str]]:
        """画面里需要撞开的物块堆（cx, y2, 类型）：先是大片连通的大堆，再是由近到远挤在一起的几块。"""
        out = []
        big = detect_ram_cluster(self.cv_blobs)
        if big is not None:
            out.append((big[0], float(big[1]), "mid" if self.opening_done else "deep"))
        groups = []
        # 看了两处仍不知道哪里有要找的物块：两三块挤在一起也去撞开，
        # 要找的往往压在堆里或被挡在后面，原地转圈看不到（20:07 日志里这种画面占了 18 秒）
        dig = self.fruitless_sweeps >= DIG_AFTER_LOOKS and not any(
            self._wanted(int(m["cid"])) and self.now >= m["skip"] for m in self.item_mem
        )
        for g in item_clusters(self.dets):
            wanted = [d for d in g if int(d["cid"]) != CID_HAZARD and self._wanted(int(d["cid"]))]
            # 抓取时因为挨着蓝块而不敢下手的，也要算进来，否则既不抓也不撞，只剩原地转圈
            if not (len(g) >= (2 if dig else 4) or (wanted and (
                len(g) >= 2 or self._crowded(wanted[0]) or _near_blue_corridor(wanted[0], self.dets)
            ))):
                continue
            y2 = float(max(int(d["y2"]) for d in g))
            groups.append((sum(_cx(d) for d in g) / len(g), y2, "mid" if len(g) >= 5 else "split"))
        return out + sorted(groups, key=lambda g: -g[1])

    def _try_ram(self, *, big_only: bool = False) -> ControlCommand | None:
        """挑一个能安全撞的物块堆开始对准；没有就返回 None。"""
        if self.ram_count >= RAM_MAX:
            return None
        for x, y2, kind in self._piles():
            if big_only and kind == "split":
                continue
            failed = self._is_tangled(*self._to_world(ground_point(x, y2)))     # 抓过但失败了，值得马上补撞一次
            if kind == "split" and not failed and self.now - self.last_ram_t < RAM_GAP_S:
                continue
            if self._spot_rams(x, y2) >= (RAM_SPOT_MAX if kind == "split" and not failed else RAM_SPOT_MAX_BIG):
                continue
            err = x - 640.0
            turn = abs(err) > 40.0
            aim = wrap_yaw_deg(self.yaw + (_aim_turn_delta(err) if turn else 0.0))
            bearing = wrap_yaw_deg(self.yaw - AIM_YAW_DEG_PER_PX * err)
            if any(self.now < t and abs(wrap_yaw_deg(bearing - b)) <= RAM_BLOCK_DEG for t, b in self.ram_block):
                continue
            want = {"deep": RAM_DEEP_M, "mid": RAM_MID_M}.get(kind, RAM_SPLIT_M)
            if self._ram_depth(bearing, x, y2, want) is None or self._ram_squeezes_in(bearing, ground_point(x, y2)[0] + want):
                continue
            self.heading, self.last_pile, self.last_seen_t = aim, (x, int(y2)), self.now
            self.ram_kind, self.ram_bearing, self.ram_depth_m, self.ram_hit = kind, bearing, want, False
            self.ram_from = bearing
            self.soft_ram = self._soft_ram(bearing, x, y2)
            return self._enter("RAM", "AIM", "pile_detected", 1.40, yaw=aim, turn=turn)
        return None

    def _ram_squeezes_in(self, bearing: float, reach: float) -> bool:
        """沿 bearing 撞过去，会不会把贴着围栏的蓝块（首绿之前是任何物块）从侧面挤进安全区。"""
        rim = self.home_rim
        if rim is None:
            return False
        a = math.radians(self._off_axis_deg(bearing))
        cu, cv = self._home_uv(self.odo_x, self.odo_y)
        for m in self.item_mem:
            if m["cid"] != CID_HAZARD and self.delivered_ordinary >= 1:
                continue
            u, v = self._home_uv(m["x"], m["y"])
            along = (u - cu) * math.cos(a) - (v - cv) * math.sin(a)
            side = (u - cu) * math.sin(a) + (v - cv) * math.cos(a)
            close = rim[0] - u < RAM_SIDE_ROOM_M or (
                m["cid"] == CID_HAZARD and u - (rim[0] - ZONE_GAP_M) < RAM_SIDE_ROOM_M
            )
            if close and 0.0 < along < reach and abs(side) < 0.17:
                return True
        return False

    def _soft_ram(self, heading: float, pile_x: float, pile_y2: float) -> bool:
        off = abs(self._off_axis_deg(heading))
        room = self._ram_room(heading, pile_x, ground_point(pile_x, pile_y2)[0])
        return off < 30.0 or off > 150.0 or room is None or room < 1.1

    # ------------------------------------------------------------------
    # State 1: SCAN
    # ------------------------------------------------------------------
    def _rescan(self, reason: str) -> ControlCommand:
        return self._enter("SCAN", "LOOK", reason, LOOK_S)

    def _pick_target(self, current: dict | None = None) -> tuple[dict | None, bool]:
        """返回（抓取目标, 是否干净）。旁边没有挤着别的物块才算干净，挤在一起的只作备选。"""
        need_green = self.delivered_ordinary < 1
        if not (self._door_is_open(False) and self._door_is_open(True)):
            # 有一个舱门被堵：先抓能送得进去的
            clean = choose_target(
                self.dets, need_green, current,
                skip=lambda d: self._is_avoided(d) or self._crowded(d) or not self._door_is_open(int(d["cid"]) == CID_CASUALTY),
            )
            if clean is not None:
                return clean, True
        clean = choose_target(
            self.dets, need_green, current,
            skip=lambda d: self._is_avoided(d) or self._crowded(d),
        )
        if clean is not None:
            return clean, True
        return choose_target(self.dets, need_green, current, skip=self._is_avoided), False

    def _turn_away_rescan(self, reason: str, delta_deg: float = 45.0) -> ControlCommand:
        """Rotate to a fresh side angle instead of bouncing into the same blocked heading."""
        self.heading = wrap_yaw_deg(self.yaw + delta_deg)
        return self._enter("SCAN", "TURN", reason, 1.0, yaw=self.heading, turn=True)

    def _bearing(self, d: dict) -> float:
        return wrap_yaw_deg(self.yaw - AIM_YAW_DEG_PER_PX * (_cx(d) - 640.0))

    def _is_avoided(self, d: dict) -> bool:
        if self.delivered_ordinary >= 1 and self.now < self.bay_blocked.get(
            int(d["cid"]) == CID_CASUALTY, -1e9
        ):
            return True    # 目标舱门口有蓝块，先送另一个舱
        x, y = self._to_world(_ground(d))
        if sum(
            self.now - t <= STRANDED_S and math.hypot(x - lx, y - ly) <= STRANDED_M for lx, ly, t in self.stranded_loads
        ) >= STRANDED_MAX:
            return True    # 抓起来两次都没有路走，再抓还是一样，先去弄别的
        b = self._bearing(d)
        ahead = self._zone_ahead_m(b)
        if ahead is not None and ahead - _ground(d)[0] < GRAB_ROOM_M:
            return True    # 从这个方向抓会冲到安全区边上，换个角度再抓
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
        """挪一小段换个视角；forced 时途中不重新锁定目标。"""
        self.relocate_forced = forced
        self.heading = self._relocate_heading()
        self.relocate_count += 1
        self.fruitless_sweeps = 0
        return self._enter("SCAN", "MOVE_TURN", "relocate_turn", 2.5, yaw=self.heading, turn=True)

    def _relocate_heading(self) -> float:
        """优先朝记住的物块走；物块就在旁边却动不了手时，斜着绕开换角度；什么都没记住就往场地中间走。

        前面有蓝块的方向走不出去（刚起步就会停），换下一个候选方向，免得在原地来回转头。
        """
        home = compute_home_zone_yaw(self.mcu_zone, self.alliance)
        away = wrap_yaw_deg(home + 180.0)
        near = min(
            (self._item_polar(m) for m in self.item_mem if self._wanted(int(m["cid"]))),
            default=None,
        )
        roomy = lambda h: self._zone_ahead_m(h) or 0.0
        goals = []
        if near is not None:
            bearing = wrap_yaw_deg(self.yaw + near[1])
            if near[0] >= 0.90:
                goals.append(bearing)
            # 两个绕行方向里先选前方空地更大的那个
            goals += sorted((wrap_yaw_deg(bearing + a) for a in (70.0, -70.0)), key=roomy, reverse=True)
        ahead = self._zone_ahead_m(home)
        homeward = self.relocate_count % 2 == 1
        if ahead is not None and abs(ahead - 0.5 * ZONE_GAP_M) > 0.25:
            homeward = ahead > 0.5 * ZONE_GAP_M
        goals += [home, away] if homeward else [away, home]
        goals += [wrap_yaw_deg(home + a) for a in (90.0, -90.0)]
        return next((h for h in goals if not self._blue_on_path(h)), goals[0])

    def _blue_on_path(self, heading: float) -> bool:
        """朝 heading 直行一小段会不会碰到记住的蓝块。"""
        for m in self.item_mem:
            if m["cid"] != CID_HAZARD:
                continue
            dist, rel = self._item_polar(m)
            a = math.radians(wrap_yaw_deg(self.yaw + rel - heading))
            if 0.0 < dist * math.cos(a) <= RELOCATE_LOOK_M and abs(dist * math.sin(a)) <= ROUTE_HALF_M:
                return True
        return False

    def _relocate_blocked(self) -> bool:
        ahead = self._zone_ahead_m(self.heading)
        return self.opponent_ahead or _hazard_blocks_delivery(self.dets) or (
            ahead < RAM_STOP_M if ahead is not None
            else any(int(d["cid"]) in ZONE_CIDS and int(d["y2"]) >= 400 for d in self.dets)
        )

    def _step_relocate(self) -> ControlCommand:
        if self.phase == "MOVE_TURN":
            if not self.expired and abs(wrap_yaw_deg(self.heading - self.yaw)) > TURN_TOL_DEG:
                return self._cmd(yaw=self.heading, turn=True)
            self.heading = wrap_yaw_deg(self.yaw + LEFT_BIAS_DEG)
            return self._enter("SCAN", "MOVE", "relocate_drive", RELOCATE_S, yaw=self.heading)
        if self.expired or self._relocate_blocked():
            return self._enter("SCAN", "LOOK", "relocate_done", 0.12)
        return self._cmd(pwm=DRIVE_PWM, yaw=self.heading)

    def _step_scan(self) -> ControlCommand:
        if self.phase == "LEAVE":
            if self.expired or abs(self.odo_signed - self.route_from_m) >= abs(self.route_m) or self.opponent_ahead:
                return self._rescan("leave_done")
            return self._cmd(pwm=DRIVE_PWM if self.route_m > 0.0 else RETREAT_PWM, yaw=self.heading)
        if self.relocate_forced and self.phase in ("MOVE_TURN", "MOVE"):
            return self._step_relocate()
        need_green = self.delivered_ordinary < 1
        if (
            need_green and self.green_unverified and self.phase == "LOOK" and self.expired
            and self.now - self.green_unverified_t >= REVISIT_WAIT_S
        ):
            return self._start_revisit()
        # 顺序：开局先撞一次大堆；之后只要有能抓的就去抓，眼前没有能抓的才撞
        goal, clean = self._pick_target()
        ram = None if clean and self.opening_done else self._try_ram(big_only=clean)
        if ram is not None:
            return ram
        work = self._start_push_in()
        if work is None and goal is not None and not self._door_is_open(int(goal["cid"]) == CID_CASUALTY):
            work = self._start_doze(int(goal["cid"]) == CID_CASUALTY)     # 抓了也送不进去，先把舱门前推开
            if work is None:
                work = self._try_ram()
        if work is not None:
            return work
        if goal is not None and not self.opponent_ahead and (clean or self._worth_grabbing(goal)):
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
            self.fruitless_sweeps += 1
            self._skip_items_in_view()
            recall = self._recall_item()
            if recall is not None and self.fruitless_sweeps <= SWEEPS_BEFORE_MOVE:
                rel = self._item_polar(recall)[1]
                self.heading = wrap_yaw_deg(self.yaw + rel)
                return self._enter(
                    "SCAN", "TURN", "recall_item", 0.6 + abs(rel) / 60.0, yaw=self.heading, turn=True
                )
            # 要找的物块都看过了却没法下手，继续转圈没有意义，直接换位置
            stuck_here = self.fruitless_sweeps >= 2 and any(self._wanted(int(m["cid"])) for m in self.item_mem)
            if self.fruitless_sweeps > SWEEPS_BEFORE_MOVE or stuck_here:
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
        self.ram_block = [b for b in self.ram_block if self.now < b[0]]
        self.ram_block += [(self.now + RAM_BLOCK_S, b) for b in (self.ram_bearing, self.ram_from)]
        return self._rescan("ram_zone_guard")

    def _ram_pwm(self) -> int:
        return SOFT_RAM_PWM if self.soft_ram else (RAM_PWM if self.ram_kind == "deep" else MID_RAM_PWM)

    def _item_too_close(self) -> bool:
        """眼前没有能直接抓的，但车旁有一块干净的、只是离得太近又偏在一侧。"""
        return not self._pick_target()[1] and any(
            self._wanted(int(d["cid"])) and int(d["y2"]) >= 460 and abs(_cx(d) - 640.0) > 300.0
            and not self._crowded(d) and not _near_blue_corridor(d, self.dets) and not _in_any_zone(d, self.dets)
            for d in self.dets
        )

    def _tracked_pile(self) -> tuple[float, int] | None:
        """在当前画面里找到正在撞的那一堆；撞的过程中它会散开，因此单块也算。"""
        want_x = 640.0 + wrap_yaw_deg(self.yaw - self.ram_bearing) / AIM_YAW_DEG_PER_PX
        big = detect_ram_cluster(self.cv_blobs)
        if big is not None and self.ram_kind != "split" and abs(big[0] - want_x) <= 300.0:
            return big
        groups = [
            (sum(_cx(d) for d in g) / len(g), max(int(d["y2"]) for d in g)) for g in item_clusters(self.dets)
        ]
        groups = [g for g in groups if abs(g[0] - want_x) <= 160.0 and g[1] >= self.last_pile[1] - 60]
        return min(groups, key=lambda g: abs(g[0] - want_x), default=None)

    def _step_ram(self) -> ControlCommand:
        """AIM 对准 -> CHARGE 按距离撞入 -> BRAKE -> BACK 退一小段看清楚就去抓。"""
        if self.phase.startswith("DOZE"):
            return self._step_doze()
        if self.phase in ("AIM", "CHARGE") and not self.ram_hit:
            pile = self._tracked_pile()
            if pile is not None:
                self.last_pile, self.last_seen_t = pile, self.now
                self.ram_bearing = wrap_yaw_deg(self.yaw - AIM_YAW_DEG_PER_PX * (pile[0] - 640.0))
        else:
            pile = None

        if self.phase == "AIM":
            if self.expired:
                self.opening_done = True
                self.ram_block.append((self.now + 2.0 * RAM_BLOCK_S, self.ram_bearing))   # 对不准就先换一处，免得原地反复对
                return self._rescan("ram_aim_timeout")
            if pile is not None and self._ram_depth(self.ram_bearing, pile[0], pile[1], self.ram_depth_m) is None:
                return self._abort_ram_near_zone()
            if abs(wrap_yaw_deg(self.heading - self.yaw)) > TURN_TOL_DEG:
                return self._cmd(yaw=self.heading, turn=True)
            if pile is None or self.now < self.t0 + 0.30:
                return self._cmd()
            return self._start_charge(pile)

        if self.phase == "CHARGE":
            return self._step_charge(pile)

        if self.phase == "BRAKE":
            if not self.expired:
                return self._cmd()
            self.heading, self.ram_back_m = self.yaw, self.odo_signed
            return self._enter("RAM", "BACK", "ram_back", RAM_BACK_SIDE_S, pwm=-10500, yaw=self.heading)

        # RAM:BACK
        gone, spent = self.ram_back_m - self.odo_signed, self.now - self.t0
        done = gone >= RAM_BACK_M or spent >= RAM_BACK_MAX_S
        if self.expired or gone >= RAM_BACK_SIDE_M or self._near_zone_stop(-1) or (done and not self._item_too_close()):
            return self._rescan("ram_done")
        return self._cmd(pwm=-10500, yaw=self.heading)

    def _start_charge(self, pile: tuple[float, int]) -> ControlCommand:
        if not self.opening_done and self.ram_kind == "deep":
            # 开局大堆摆在场地正中：据此先记下己方区在哪，看不到安全区时也知道往哪边开
            u, v = self._home_uv(*self._to_world(ground_point(*pile)))
            self.field_home = (u + 0.5 * ZONE_GAP_M, v - 0.5 * ZONE_WIDTH_M)
        self.opening_done = True
        depth = self._ram_depth(self.ram_bearing, pile[0], pile[1], self.ram_depth_m)
        if depth is None:
            return self._abort_ram_near_zone()
        dist = ground_point(*pile)[0]
        self.ram_from_m = dist
        self.ram_spots.append((*self._to_world(ground_point(*pile)), self.now))
        self.ram_depth_m = depth
        self.ram_left_m = max(0.0, dist - RAM_TIP_M) + depth
        self.ram_odo = self.odo_signed
        self.soft_ram = self._soft_ram(self.ram_bearing, pile[0], pile[1])
        speed = self._ram_pwm() * ODOM_MPS_PER_PWM * self.speed_scale
        reason = "soft_ram_charge" if self.soft_ram else ("ram_charge" if self.ram_kind == "deep" else "mid_ram_charge")
        return self._enter(
            "RAM", "CHARGE", reason, 0.50 + 1.35 * self.ram_left_m / speed, pwm=self._ram_pwm(), yaw=self.heading
        )

    def _step_charge(self, pile: tuple[float, int] | None) -> ControlCommand:
        self.ram_left_m -= self.odo_signed - self.ram_odo
        self.ram_odo = self.odo_signed
        if pile is not None:
            dist = ground_point(*pile)[0]
            self.ram_left_m = max(0.0, dist - RAM_TIP_M) + self.ram_depth_m
            self.heading = _steer_heading(self.yaw, pile[0])
        self.ram_hit = self.ram_hit or self.ram_left_m <= self.ram_depth_m + 0.06
        if self._ram_guarded(self.yaw, 640.0) or self._ram_guarded(self.heading, float(self.last_pile[0])):
            return self._finish_charge() if self.ram_hit else self._abort_ram_near_zone()
        if not self.ram_hit:
            if self.now - self.last_seen_t > 0.30 and self.ram_left_m > self.ram_depth_m + 0.30:
                return self._rescan("ram_pile_lost")
            # 走近后发现旁边已有干净目标，就直接去抓
            if self.ram_kind == "split" and self.last_pile[1] < CAM_DOWN_Y2 - 40:
                goal, clean = self._pick_target()
                if clean and int(goal["y2"]) >= 400 and abs(_cx(goal) - 640.0) <= 220.0:
                    return self._start_approach(goal)
            if self.expired:
                if pile is not None and self.ram_from_m - ground_point(*pile)[0] < STALL_CLOSER_M:
                    # 时间够走到了，堆却没有变近：多半有看不见的东西（对方的车）挡在中间，不能再往同一方向冲
                    return self._start_stall_escape()
                return self._rescan("ram_pile_lost")
        elif self.expired or self.ram_left_m <= abs(self.v_est) * ODOM_COAST_S:
            return self._finish_charge()
        return self._cmd(pwm=self._ram_pwm(), yaw=self.heading)

    def _finish_charge(self) -> ControlCommand:
        self.ram_count += 1
        self.last_ram_t = self.now
        self.fruitless_sweeps = 0
        return self._enter("RAM", "BRAKE", "ram_charge_done", 0.15)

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
        return self._enter("APPROACH", "", "target_locked", 4.0)

    def _step_approach(self) -> ControlCommand:
        if self.opponent_ahead:
            self._avoid.append((self.now + LOSS_AVOID_S, self.yaw))      # 就在对方区边上，再锁定还是得退出来
            return self._rescan("opponent_zone")
        if self.now >= self.t0 + 4.0:
            if self.target is not None and int(self.target["y2"]) >= 400:
                return self._start_recover("approach_timeout")
            # 4 秒还没靠近，多半是在两个目标之间来回切换：这个方位先跳过
            self._note_target_loss(self.target_bearing)
            self._note_target_loss(self.target_bearing)
            return self._rescan("approach_timeout")

        d, clean = self._pick_target(self.target)
        if d is None or (not clean and int(d["y2"]) >= 380):
            ram = self._try_ram()    # 近看发现目标贴着蓝块或挤着别的物块：先撞开，不转走
            if ram is not None:
                return ram
            seen = d
            if seen is None and self.target is not None:    # 目标还在画面里，只是现在不能抓
                seen = min(
                    (
                        o for o in self.dets
                        if o["cid"] == self.target["cid"] and bbox_center_distance(o, self.target) <= TARGET_MATCH_PX
                    ),
                    key=lambda o: bbox_center_distance(o, self.target), default=None,
                )
            blocked = seen is not None and (
                not self._worth_grabbing(seen) if d is not None else _near_blue_corridor(seen, self.dets)
            )
            if blocked:    # 眼下既抓不了也撞不了，过一会儿再来
                x, y = self._to_world(_ground(seen))
                for m in self.item_mem:
                    if math.hypot(m["x"] - x, m["y"] - y) <= 2.0 * ITEM_MATCH_M:
                        m["skip"] = self.now + ITEM_SKIP_S
                self._avoid.append((self.now + ITEM_SKIP_S, self._bearing(seen)))
                return self._rescan("target_near_blue")
        if d is None:
            if self.now >= self.last_seen_t + 0.15:
                self._note_target_loss(self.target_bearing)
                return self._rescan("target_lost")
            if (self.target is not None and int(self.target["y2"]) >= 460) or any(
                int(b["cid"]) == CID_HAZARD for b in self.dets
            ):
                return self._cmd()
            return self.last_cmd

        self.target = d
        self.target_bearing = self._bearing(d)
        self.last_seen_t = self.now
        err = _cx(d) - 640.0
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
        if self.phase == "SETTLE":
            if not self.expired:
                return self._cmd()
            self.grab_ready_t = self.now
            self.heading = wrap_yaw_deg(self.yaw + LEFT_BIAS_DEG)
            self.grab_invalid_hits = 0
            self.last_frame_t = -1.0
            return self._enter("GRAB", "PUSH", "cam_settled", 1.25, pwm=PUSH_PWM, yaw=self.heading)

        if self.expired:
            if self.phase == "CHECK":
                reason = "illegal_load" if self.grab_invalid_hits >= 3 else "empty_close"
                return self._start_recover(reason)
            return self._start_recover("grab_timeout")

        closed = self.phase == "CHECK"
        min_frame_t = (self.t0 + 0.35) if closed else self.grab_ready_t
        if not (min_frame_t <= self.frame_t <= self.now) or self.frame_t <= self.last_frame_t:
            return self._cmd(pwm=0 if closed else PUSH_PWM, yaw=self.heading if not closed else self.yaw)
        self.last_frame_t = self.frame_t

        inside = [
            int(d["cid"])
            for d in drop_duplicates(self.dets)
            if int(d["cid"]) in ITEM_CIDS and (in_closed_box(d) if closed else in_gray_pocket(d, closed=False))
        ]
        # Hard safety rule: ANY light-blue hazard inside pocket -> immediately open 63 deg & RECOVER!
        if CID_HAZARD in inside:
            return self._start_recover("blue_after_close" if closed else "blue_in_box")

        need_green = self.delivered_ordinary < 1
        cargo = legal_load(inside, need_green)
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
                    if int(d["cid"]) in allowed and 180.0 <= _cx(d) <= 1100.0 and 40 <= int(d["y2"]) < 620
                ]
                best = max(cands, key=lambda d: int(d["y2"]), default=None)
                steer_x = 640.0 + 0.55 * (_cx(best) - 640.0) if best is not None else None
                cmd_yaw = _steer_heading(self.yaw, steer_x) if steer_x is not None else self.heading
                return self._cmd(pwm=PUSH_PWM, yaw=cmd_yaw)

            # Legal block(s) reached open pocket -> close to 92 deg and verify!
            self.grab_prev_cargo = None
            self.grab_invalid_hits = 0
            self.deliver_retries = 0
            self.deliver_detours = 0
            self.carry_t = self.now
            self.brush_count = 0
            self.route_legs = 0
            self.route = []
            self.repush_count = 0
            self.drag_count = 0
            self.credited = False
            self.revisiting = False
            self.clear_moves = 0
            self.side_step_m = 0.0
            self.close_backoff_done = False
            return self._enter("GRAB", "CHECK", "item_in_box", 1.10)

        # GRAB:CHECK (plow closed at 92 deg, require 2 consecutive fresh frames with same legal cargo)
        if cargo is not None and cargo == self.grab_prev_cargo:
            self.illegal_streak = 0
            self.carrying_cid = cargo
            self.carrying_cids, self.carrying_n = tuple(sorted(set(inside))), len(inside)
            # 框里的物块跟着车走，从记忆里去掉，免得当成留在原地的
            self.item_mem = [
                m for m in self.item_mem
                if (abs(self._item_polar(m)[1]) > 20.0 or self._item_polar(m)[0] > FRAME_TIP_M)
                # 推着走时里程有偏差，手里这块会被记成“旁边还有一块”，随后守门又把它放下，反复空转
                and not (m["cid"] in inside and self._item_polar(m)[0] <= 0.55 and abs(self._item_polar(m)[1]) <= 60.0)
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

    def _home_bearing(self) -> float | None:
        """按里程推算目标舱的方位：优先用看到过的安全区，没看全过就用开局大堆推出的场地位置。"""
        if self.home_rim is not None and self.home_left is not None:
            rim, left = self.home_rim[0], self.home_left[0]
        elif self.field_home is not None:
            rim, left = self.field_home
            rim = self.home_rim[0] if self.home_rim is not None else rim
        else:
            return None
        u, v = self._home_uv(self.odo_x, self.odo_y)
        ahead = rim + BAY_AIM_DEPTH_M - u
        side = left + (0.75 if self.carrying_cid == CID_CASUALTY else 0.25) * ZONE_WIDTH_M - v
        if ahead < 0.35:
            return None
        off = max(-HOME_KNOWN_CLAMP_DEG, min(HOME_KNOWN_CLAMP_DEG, -math.degrees(math.atan2(side, ahead))))
        return wrap_yaw_deg(compute_home_zone_yaw(self.mcu_zone, self.alliance) + off)

    def _update_home_zone_yaw_from_sight(self, zone: dict, *, hold_deg: float = 0.0) -> None:
        """Immediately update home_zone_yaw when own safe zone appears (even at FOV edges)
        while clamping to +-28 deg around nominal axis so corner departure zones never pull us."""
        nom_home = compute_home_zone_yaw(self.mcu_zone, self.alliance)
        if hold_deg > 0.0 and self.home_zone_yaw != nom_home and self._zone_side_unknown(zone):
            return    # 转向途中已有目标，分不清左右的框不再改它，免得目标来回跳、反复刹车起转
        cx_err = self._zone_aim_x(zone) - 640.0
        est_yaw = wrap_yaw_deg(self.yaw + _aim_turn_delta(cx_err))
        known, clamp = self._home_bearing(), HOME_YAW_CLAMP_DEG
        if known is not None and abs(wrap_yaw_deg(est_yaw - known)) <= HOME_KNOWN_TOL_DEG:
            clamp = HOME_KNOWN_CLAMP_DEG      # 车偏在场地一侧时，安全区本来就不在正前方
        elif abs(wrap_yaw_deg(est_yaw - nom_home)) > HOME_YAW_CLAMP_DEG + 12.0:
            return
        if abs(cx_err) > 150.0 or int(zone["x1"]) <= 40 or int(zone["x2"]) >= 1240:
            offset = max(-clamp, min(clamp, wrap_yaw_deg(est_yaw - nom_home)))
            new_yaw = wrap_yaw_deg(nom_home + offset)
            if abs(wrap_yaw_deg(new_yaw - self.home_zone_yaw)) > hold_deg:
                self.home_zone_yaw = new_yaw

    def _start_deliver(
        self, reason: str, *, aim_override: float | None = None, direct: bool = False, shift_first: bool = False
    ) -> ControlCommand:
        nom_home = compute_home_zone_yaw(self.mcu_zone, self.alliance)
        if aim_override is not None and abs(wrap_yaw_deg(aim_override - nom_home)) <= HOME_YAW_CLAMP_DEG:
            self.home_zone_yaw = wrap_yaw_deg(aim_override)
        else:
            known = self._home_bearing()
            self.home_zone_yaw = nom_home if known is None else known
        self.plow_prelifted = False
        self.near_zone_slow = False
        self.zone_aim_yaw = None
        self.zone_aim_axis = False
        self.zone_aim_rounds = 0
        self.axis_rounds = 0
        self.no_zone_since = None
        self.zone_scan_leg = 0
        self.zone_scan_t0 = None
        self.last_zone_box = None
        self.last_zone_seen_t = None
        self.zone_jump_since = None
        self.deliver_hazard_hits = 0
        self.repushing = False
        self._reset_drop_check()
        self.route_yaw = None
        self.route_shift = 0.0
        leg = None if direct or self.route_legs >= ROUTE_LEGS_MAX else self._plan_leg(shift_first=shift_first)
        if leg is None and self.route_yaw is not None and abs(self._off_axis_deg(self.route_yaw)) <= HOME_YAW_CLAMP_DEG:
            self.home_zone_yaw = self.route_yaw
        if self.route_cost >= ROUTE_BLOCKED_S and self.route_yaw is not None:
            if self.deliver_detours >= 1:
                return self._start_recover("deliver_blocked", turn_away=True)      # 到跟前看过，确实被堵住
            # 按记忆算不出好走的路：手里有货就直接往安全区开，到跟前由画面决定推不推
            leg, self.route, self.route_yaw, self.route_shift = None, [], None, 0.0
        if self.route_shift != 0.0 and self.clear_moves < 3:
            self.clear_moves += 1
            self.clear_pwm, self.heading = DRIVE_PWM if self.route_shift > 0.0 else RETREAT_PWM, self.yaw
            self.route_from_m, self.route_m = self.odo_signed, abs(self.route_shift)
            return self._enter(
                "DELIVER", "CLEAR", "clear_hazard_sweep", 0.60 + self.route_m, pwm=self.clear_pwm, yaw=self.heading
            )
        if leg is not None:
            self.route_legs += 1
            return self._start_leg(leg, "route_leg")
        return self._enter(
            "DELIVER", "TURN_HOME", reason, 3.0, yaw=self.home_zone_yaw, turn=True
        )

    def _home_uv(self, x: float, y: float) -> tuple[float, float]:
        """里程坐标换到场地坐标：u 朝己方区为正，v 朝右为正。"""
        h = math.radians(compute_home_zone_yaw(self.mcu_zone, self.alliance))
        return -math.sin(h) * x + math.cos(h) * y, math.cos(h) * x + math.sin(h) * y

    def _home_frame(self) -> tuple[float, float] | None:
        """场地坐标里己方区的（前沿 u, 左边界 v）；太久没看到就不可信，返回 None。"""
        rim, left = self.home_rim, self.home_left
        if rim is None or left is None or any(
            self.now - m[1] > ZONE_SEEN_S or self.odo_path - m[2] > ZONE_SEEN_M for m in (rim, left)
        ):
            return None
        return rim[0], left[0]

    def _plan_leg(self, *, shift_first: bool = False) -> tuple[float, float] | None:
        """选一条避开蓝块和不能同趟物块的回舱路线，返回应先走的一段（航向, 距离）。

        已能直接进舱、或信息不够时返回 None。
        """
        frame = self._home_frame()
        if frame is None:
            self.route, self.route_yaw, self.route_cost, self.route_shift = [], None, 0.0, 0.0
            return None
        bay = 0.75 if self.carrying_cid == CID_CASUALTY else 0.25
        goal = (frame[0], frame[1] + bay * ZONE_WIDTH_M)
        return self._plan_route(goal, None, lifted=self.revisiting, shift_first=shift_first)

    def _plan_route(
        self, target: tuple[float, float], face_deg: float | None, *, lifted: bool, shift_first: bool = False
    ) -> tuple[float, float] | None:
        """在两个安全区之间选一条到 target（场地坐标）的最快路线，返回第一段（航向, 距离）。

        face_deg 为 None 表示最后一段是进舱，两侧必须干净、不能太斜；否则表示走到后还要转到这个
        偏角（相对己方区方向，左正）。lifted 表示抬着框走，只有车身会碰到物块；shift_first 表示这里
        已被守门判定不能转，必须先直行让开。
        选定后沿着同一条路走，除非它被堵住或另有明显更快的。所有路线都按车的转动中心计算。
        """
        rim_u, left_v = self._home_frame()
        to_uv = self._home_uv
        axis = compute_home_zone_yaw(self.mcu_zone, self.alliance)
        a = math.radians(self.yaw)
        here = np.array([to_uv(self.odo_x + math.sin(a) * TURN_CENTER_M, self.odo_y - math.cos(a) * TURN_CENTER_M)])
        goal = np.array([target])
        # 复查或补推时车上没货，走到舱门前就停，那里的普通物块不算挡路
        single = not self.revisiting and (self.carrying_cid == CID_CASUALTY or self.delivered_ordinary < 1)
        mem = [m for m in self.item_mem if self.now - m["t"] <= ROUTE_MEM_S]
        spots = np.array([to_uv(m["x"], m["y"]) for m in mem]).reshape(-1, 2)
        blue = np.array([m["cid"] == CID_HAZARD for m in mem], dtype=bool)
        bad = np.array([
            single or m["cid"] == CID_HAZARD or (m["cid"] == CID_CASUALTY and not self.revisiting) for m in mem
        ], dtype=bool)
        yaw = -math.radians(self._off_axis_deg(self.yaw))     # 以下方向角一律：0 朝己方区，右正
        near_rim = rim_u - spots[:, 0] < DOZE_NEAR_M
        nose = ROUTE_NOSE_M if lifted else ROUTE_TIP_M
        radius = SWEEP_OPEN_M if lifted else SWEEP_RADIUS_M
        mid = left_v + 0.5 * ZONE_WIDTH_M

        def bearing(p: np.ndarray, q: np.ndarray) -> np.ndarray:
            d = q[None] - p[:, None]
            return np.arctan2(d[..., 1], d[..., 0])

        def turn_s(frm: np.ndarray, to: np.ndarray) -> np.ndarray:
            deg = np.degrees(np.abs((to - frm + math.pi) % (2.0 * math.pi) - math.pi))
            return np.where(deg > TURN_TOL_DEG, deg / ROUTE_DPS + 0.2, 0.0)

        def drive_s(p: np.ndarray, q: np.ndarray, enter: bool) -> np.ndarray:
            """p 到 q 直行的用时，加上会碰到物块的代价；enter 表示进舱的那一段，必须干净。"""
            d = q[None] - p[:, None]
            length = np.maximum(1e-6, np.hypot(d[..., 0], d[..., 1]))
            out = length / ROUTE_MPS + ROUTE_LEG_S
            if enter:
                out = out + (np.abs(np.degrees(bearing(p, q))) > ROUTE_LANE_DEG) * ROUTE_BLOCKED_S
            if not len(spots):
                return out
            rel = spots[None, None] - p[:, None, None]
            unit = (d / length[..., None])[:, :, None]
            along = (rel * unit).sum(-1)
            side = np.abs(rel[..., 1] * unit[..., 0] - rel[..., 0] * unit[..., 1])
            reach = length[..., None] + (0.0 if enter else nose)
            half = np.where(blue, ROUTE_LANE_BLUE_M, ROUTE_LANE_M) if enter else ROUTE_HALF_M
            hit = (along > 0.30) & (along < reach) & (side < half)
            if enter:
                ahead = (hit & ~bad).sum(-1)          # 能同趟的会一起推进去，但一趟不能超过 3 个
                over = (ahead + self.carrying_n > TRIP_MAX) & (not self.revisiting)
                return out + ((hit & bad).any(-1) | over) * ROUTE_BLOCKED_S + ahead * 0.2
            # 贴着围栏的物块一碰就会被顶进去
            tip = rim_u - q[None, :, 0] - nose * unit[:, :, 0, 0] < DOZE_NEAR_M      # 会被一路顶到围栏边
            stop = hit & (blue | (bad & (near_rim | tip[..., None])))
            return out + stop.any(-1) * ROUTE_BLOCKED_S + (hit & ~blue & bad).sum(-1) * ROUTE_HIT_S

        def sweep_s(p: np.ndarray, frm: np.ndarray, to: np.ndarray, enter: bool) -> np.ndarray:
            """在各点 p 从 frm 转到 to，车身和灰框扫到物块的代价（最后一维与 p 对应）。

            enter 表示转完就要进舱：扫到的物块会贴在框边一起被带进去，凡是不能同趟的都算走不通。
            其他地方转向，只有会把蓝块带到前沿附近才算走不通。
            """
            out = np.zeros(np.broadcast(frm, to).shape)
            turn = (to - frm + math.pi) % (2.0 * math.pi) - math.pi
            pad = math.radians(SWEEP_PAD_DEG)
            for spot, is_blue, is_bad in zip(spots, blue, bad):
                if not is_bad:
                    continue
                d = spot - p
                dist = np.hypot(d[:, 0], d[:, 1])
                if not (dist <= radius).any():
                    continue
                rel = (np.arctan2(d[:, 1], d[:, 0]) - frm + math.pi) % (2.0 * math.pi) - math.pi
                hit = (dist <= radius) & (np.abs(turn) > 0.14) & (
                    (rel >= np.minimum(0.0, turn) - pad) & (rel <= np.maximum(0.0, turn) + pad)
                )
                if enter or (lifted and not is_blue and rim_u - spot[0] < DOZE_NEAR_M):
                    out = out + hit * ROUTE_BLOCKED_S
                elif is_blue:
                    end = p[:, 0] + dist * np.cos(to + np.sign(turn) * 0.25)      # 被灰框侧边带到的位置
                    into = np.maximum(end, spot[0]) > rim_u - SWEEP_ROOM_M
                    out = out + hit * np.where(into, ROUTE_BLOCKED_S, 3.0)
                else:
                    out = out + hit * ROUTE_HIT_S
            return out

        def shift_s(dist: float) -> float:
            """不转向先走 dist 的用时；会碰到蓝块或贴近安全区的不可取。"""
            if dist == 0.0:
                return 0.0
            end = here[0] + dist * np.array([math.cos(yaw), math.sin(yaw)])
            gap = rim_u - end[0]
            front = nose if dist > 0.0 else -0.10
            reach = gap - front * math.cos(yaw)
            if (
                not 0.10 < reach < ZONE_GAP_M - 0.10 or gap < min(ROUTE_GAP_M, rim_u - here[0, 0]) - 0.05
                or gap > ZONE_GAP_M - 0.60 or abs(end[1] - mid) > 1.10
            ):
                return ROUTE_BLOCKED_S
            for d in (spots[blue] - here[0] if len(spots) else ()):
                along = (d[0] * math.cos(yaw) + d[1] * math.sin(yaw)) * math.copysign(1.0, dist)
                side = abs(d[1] * math.cos(yaw) - d[0] * math.sin(yaw))
                if 0.0 < along < abs(dist) + (nose if dist > 0.0 else 0.12) and side < ROUTE_HALF_M:
                    return ROUTE_BLOCKED_S
            return abs(dist) / ROUTE_MPS + ROUTE_LEG_S

        # 贴着安全区时旁边常有看不见的物块，能不在这里大角度转就不转
        crowd = 1.0 if lifted or rim_u - here[0, 0] >= ROUTE_GAP_M else ROUTE_CLOSE_TURN
        final = None if face_deg is None else np.array([-math.radians(face_deg)])

        def arrive_s(face: np.ndarray) -> np.ndarray:
            """到达后还要转到指定方向的用时。"""
            if final is None:
                return np.zeros(face.shape)
            return turn_s(face, final) + np.array([float(sweep_s(goal, f[None], final, False)[0]) for f in face])

        def total(p: np.ndarray, points: list[np.ndarray]) -> float:
            """从 p 出发沿给定途经点走完的用时。"""
            path, cost, face = [p, *points], 0.0, np.array([yaw])
            for a_, b_ in zip(path, [*path[1:], goal]):
                to, enter_ = bearing(a_, b_)[0], b_ is goal and final is None
                spin = turn_s(face, to) * (crowd if a_ is p else 1.0)
                cost += float((spin + sweep_s(a_, face, to, enter_) + drive_s(a_, b_, enter_)[0])[0])
                face = to
            return cost + float(arrive_s(face)[0])

        # 候选途经点：两个安全区之间、离两边都够远的格点
        low = max(rim_u - ZONE_GAP_M + ROUTE_FAR_M, min(float(here[0, 0]), rim_u - ROUTE_GAP_M) - ROUTE_RETREAT_M)
        us = np.arange(low, rim_u - ROUTE_GAP_M + 1e-6, ROUTE_GRID_M)
        vs = np.arange(mid - ROUTE_SIDE_M, mid + ROUTE_SIDE_M + 1e-6, ROUTE_GRID_M)
        grid = np.stack(np.meshgrid(us, vs, indexing="ij"), -1).reshape(-1, 2)
        face = bearing(grid, goal)[:, 0]
        enter = drive_s(grid, goal, final is None)[:, 0] + arrive_s(face)
        link = bearing(grid, grid)
        rest = drive_s(grid, grid, False) + turn_s(link, face[None]) + sweep_s(grid, link, face[None], final is None) + enter[None]
        best: tuple[float, float, list[np.ndarray]] = (math.inf, 0.0, [])
        for dist in ROUTE_SHIFTS_M[1:] if shift_first else ROUTE_SHIFTS_M:
            lead = shift_s(dist)
            if lead >= ROUTE_BLOCKED_S:
                continue
            p = here + dist * np.array([[math.cos(yaw), math.sin(yaw)]])
            head = bearing(p, grid)[0]
            begin = lead + turn_s(np.array([yaw]), head) * crowd + drive_s(p, grid, False)[0]
            begin = begin + sweep_s(np.repeat(p, len(grid), 0), np.array([yaw]), head, False)
            one = begin + turn_s(head, face) + sweep_s(grid, head, face, final is None) + enter
            mid_turn = sweep_s(grid, np.repeat(head[None], len(grid), 0), link.T, False).T
            two = begin[:, None] + turn_s(head[:, None], link) + mid_turn + rest
            k = int(np.argmin(one))
            m, n = np.unravel_index(int(np.argmin(two)), two.shape)
            for cost, path in (
                (lead + total(p, []), []), (float(one[k]), [grid[k:k + 1]]), (float(two[m, n]), [grid[m:m + 1], grid[n:n + 1]])
            ):
                if cost < best[0]:
                    best = (cost, dist, path)
        cost, shift, path = best
        if self.route:
            kept = [np.array([to_uv(*w)]) for w in self.route]
            if float(np.hypot(*(kept[0] - here)[0])) < 0.5 * ROUTE_GRID_M + 0.05:
                kept.pop(0)    # 这个途经点已经走到
            old = total(here, kept)
            if old < min(ROUTE_BLOCKED_S, cost + ROUTE_KEEP_S):
                cost, shift, path = old, 0.0, kept
        h = math.radians(axis)
        self.route = [
            (-math.sin(h) * w[0, 0] + math.cos(h) * w[0, 1], math.cos(h) * w[0, 0] + math.sin(h) * w[0, 1]) for w in path
        ]
        self.route_cost, self.route_shift = cost, shift
        step = shift * np.array([math.cos(yaw), math.sin(yaw)])
        to_yaw = lambda d: wrap_yaw_deg(axis - math.degrees(math.atan2(d[1], d[0])))
        last = path[-1][0] if path else here[0] + step
        self.route_yaw = to_yaw(goal[0] - last)
        if not path and final is None:
            return None
        d = (path[0] if path else goal)[0] - here[0] - step
        return to_yaw(d), float(np.hypot(*d))

    # ------------------------------------------------------------------
    # 舱门前：通不通、能不能直接推进去、要不要横着推开
    # ------------------------------------------------------------------
    def _door_items(self, casualty: bool) -> list[tuple[int, float, float]]:
        """目标舱门前记住的物块：（类别, 离前沿的距离, 相对舱门中线的横向位置）。"""
        frame = self._home_frame()
        if frame is None:
            return []
        bay = frame[1] + (0.75 if casualty else 0.25) * ZONE_WIDTH_M
        out = []
        for m in self.item_mem:
            u, v = self._home_uv(m["x"], m["y"])
            if -0.02 <= frame[0] - u <= DOOR_DEEP_M and abs(v - bay) <= 0.60:
                out.append((int(m["cid"]), frame[0] - u, v - bay))
        return out

    def _door_is_open(self, casualty: bool) -> bool:
        """有没有一条不太斜、两侧干净的直线能进这个舱。"""
        cached = self.door_open.get(casualty)
        if cached is not None and self.now - cached[1] < DOOR_OPEN_S:
            return cached[0]
        single = casualty or self.delivered_ordinary < 1
        items = self._door_items(casualty)
        opened = False
        for deg in range(-int(ROUTE_LANE_DEG), int(ROUTE_LANE_DEG) + 1, 5):
            a = math.radians(deg)
            hits = [
                cid for cid, gap, side in items
                if abs(side * math.cos(a) - gap * math.sin(a)) < (ROUTE_LANE_BLUE_M if cid == CID_HAZARD else ROUTE_LANE_M)
            ]
            legal = sum(cid in (CID_ORDINARY, CID_CORE) for cid in hits)
            if not hits or (not single and legal == len(hits) and legal < TRIP_MAX):
                opened = True
                break
        self.door_open[casualty] = (opened, self.now)
        return opened

    def _start_push_in(self) -> ControlCommand | None:
        """舱门前停着的正好都该进这个舱：抬框用推板直接推进去，不必再框一次。"""
        if self.now - self.push_in_t < PUSH_IN_COOLDOWN_S:
            return None
        for casualty in (False, True):
            if casualty and self.delivered_ordinary < 1:
                continue    # 首个绿块没送到之前，别的都不能进
            near = [i for i in self._door_items(casualty) if abs(i[2]) <= DOOR_HALF_M + (0.06 if i[0] == CID_HAZARD else 0.0)]
            kinds = [i[0] for i in near]
            single = casualty or self.delivered_ordinary < 1
            legal = {CID_CASUALTY} if casualty else ({CID_ORDINARY} if single else {CID_ORDINARY, CID_CORE})
            if not near or not set(kinds) <= legal or len(near) > (1 if single else TRIP_MAX):
                continue
            if any(gap > PUSH_IN_NEAR_M or abs(side) > PUSH_IN_HALF_M for _, gap, side in near):
                continue
            self.push_in_t = self.now
            self._begin_empty_trip(min(kinds), tuple(sorted(set(kinds))))
            return self._start_deliver("push_in")
        return None

    def _plan_doze(self, casualty: bool) -> tuple[float, float, float] | None:
        """挑一条横穿舱门的平推路线：（车身中线离前沿, 起点 v, 终点 v）；推不了或不安全时返回 None。"""
        frame = self._home_frame()
        if frame is None:
            return None
        bay, mid = frame[1] + (0.75 if casualty else 0.25) * ZONE_WIDTH_M, frame[1] + 0.5 * ZONE_WIDTH_M
        single = casualty or self.delivered_ordinary < 1
        items = [(m["cid"], frame[0] - (uv := self._home_uv(m["x"], m["y"]))[0], uv[1]) for m in self.item_mem]
        outer = 1.0 if casualty else -1.0
        best = None
        for push in (outer, -outer):                  # 优先往场地外侧推；另一头起步也行，只是要横穿两个舱门
            start, end = bay - push * DOZE_LEAD_M, mid + push * DOZE_END_M
            for gap in DOZE_GAPS_M:
                swept = [
                    (cid, g) for cid, g, v in items
                    if abs(g - gap) < DOZE_EDGE_M and min(start, end) - 0.05 < v < max(start, end) + 0.05
                ]
                if any(
                    (gap - g > DOZE_COVER_M or g < DOZE_BLUE_M) if cid == CID_HAZARD
                    else (gap - g > DOZE_COVER_M and g < DOZE_ITEM_M)
                    for cid, g in swept
                ):
                    continue
                gain = sum(
                    2.0 if cid == CID_HAZARD else 1.0 for cid, g, v in items
                    if abs(v - bay) <= DOOR_HALF_M and abs(g - gap) <= DOZE_EDGE_M - 0.04
                    and (single or cid in (CID_CASUALTY, CID_HAZARD))
                )
                if gain > 0.0 and (best is None or gain > best[0]):
                    best = (gain, (gap, start - push * (PUSHER_M + TURN_CENTER_M), end))
            if best is not None:
                plan = best[1]
                self.route = []
                self._plan_route((frame[0] - plan[0], plan[1]), -90.0 * push, lifted=True)
                if self.route_cost < ROUTE_BLOCKED_S:
                    return plan
                best = None
        return None

    def _start_doze(self, casualty: bool) -> ControlCommand | None:
        if self.now - self.doze_t < DOZE_COOLDOWN_S:
            return None
        plan = self._plan_doze(casualty)
        if plan is None:
            return None
        self.doze, self.doze_casualty, self.doze_tries = plan, casualty, 0
        self.route, self.route_legs = [], 0
        return self._doze_leg("doze_start")

    def _doze_failed(self, reason: str) -> ControlCommand:
        """去起点的路走不通：按现在看到的重新挑一条横推路线，再不行才放弃。"""
        plan = self._plan_doze(self.doze_casualty) if self.doze_tries < DOZE_TRIES else None
        if plan is None:
            self.doze_t = self.now
            return self._rescan(reason)
        self.doze, self.route, self.route_legs = plan, [], 0
        self.doze_tries += 1
        return self._doze_leg("doze_replan")

    def _doze_leg(self, reason: str) -> ControlCommand:
        """去横推起点的下一段；到了就转向，准备横推。"""
        gap, start, end = self.doze
        frame = self._home_frame()
        push = math.copysign(1.0, end - start)
        if frame is None or self.route_legs >= DOZE_LEGS:
            return self._doze_failed("doze_giveup")
        self.route_legs += 1
        leg = self._plan_route((frame[0] - gap, start), -90.0 * push, lifted=True)
        if leg is None or self.route_cost >= ROUTE_BLOCKED_S:
            return self._doze_failed("doze_blocked")
        if self.route_shift != 0.0:
            self.heading, self.route_m = self.yaw, self.route_shift
        elif leg[1] <= 0.10:
            self.heading = wrap_yaw_deg(compute_home_zone_yaw(self.mcu_zone, self.alliance) - 90.0 * push)
            return self._enter("RAM", "DOZE_FACE", "doze_face", 2.6, yaw=self.heading, turn=True)
        else:
            self.heading, self.route_m = leg
        return self._enter(
            "RAM", "DOZE_TURN", reason, 0.6 + abs(wrap_yaw_deg(self.heading - self.yaw)) / 55.0, yaw=self.heading, turn=True
        )

    def _shoves_to_rim(self, left_m: float) -> bool:
        """再往前走 left_m，会不会把车头前的物块顶到围栏边上（转弯时可能有物块滑到车头前）。"""
        ahead = self._rim_ahead_m(self.yaw)
        nose = PUSHER_M + ITEM_RADIUS_M
        return any(
            0.05 < f < nose + left_m and abs(r) < 0.17 and ahead - left_m - nose < 0.12
            for f, r in map(self._item_rel, self.item_mem)
        )

    def _step_doze(self) -> ControlCommand:
        """转向 -> 走到起点 -> 对准舱门横向 -> 平推到安全区外侧 -> 退一小段重新看。"""
        if self.phase in ("DOZE_TURN", "DOZE_FACE"):
            if not self.expired and abs(wrap_yaw_deg(self.heading - self.yaw)) > TURN_TOL_DEG:
                return self._cmd(yaw=self.heading, turn=True)
            self.route_from_m = self.odo_signed
            if self.phase == "DOZE_FACE":
                return self._enter("RAM", "DOZE", "doze_push", 2.4, pwm=PUSH_PWM, yaw=self.heading)
            limit = 0.70 + 1.4 * abs(self.route_m) / ROUTE_MPS
            return self._enter("RAM", "DOZE_GO", "doze_go", limit)
        if self.phase == "DOZE_GO":
            back = self.route_m < 0.0
            if not back and self._near_zone_stop(1):
                self.doze_tries = DOZE_TRIES      # 已经到安全区跟前，去不了更近的起点，重试也一样
                return self._doze_failed("doze_at_rim")
            gone = abs(self.odo_signed - self.route_from_m) + ODOM_COAST_S * abs(self.v_est)
            if self.expired or gone >= abs(self.route_m) or self.opponent_ahead or (
                not back and (self._blue_close_ahead() or self._shoves_to_rim(abs(self.route_m) - gone))
            ) or (back and self._near_zone_stop(-1)):
                return self._doze_leg("doze_next")
            return self._cmd(pwm=RETREAT_PWM if back else DRIVE_PWM, yaw=wrap_yaw_deg(self.heading + (0.0 if back else LEFT_BIAS_DEG)))
        if self.phase == "DOZE":
            gap, start, end = self.doze
            frame = self._home_frame()
            push = math.copysign(1.0, end - start)
            u, v = self._home_uv(*self._to_world((PUSHER_M, 0.0)))
            if frame is None or self.expired or (v - end) * push >= -ODOM_COAST_S * self.v_est:
                self.route_from_m = self.odo_signed
                self.heading = self.yaw
                return self._enter("RAM", "DOZE_BACK", "doze_done", 0.70, pwm=-10500, yaw=self.yaw)
            # 边推边修正，保持与围栏的距离：太近就往场地一侧偏
            drift = (frame[0] - u) - gap
            lean = max(-8.0, min(8.0, 60.0 * drift)) * push
            return self._cmd(pwm=PUSH_PWM, yaw=wrap_yaw_deg(self.heading + LEFT_BIAS_DEG + lean))
        if self.expired or self.route_from_m - self.odo_signed >= DOZE_BACK_M:
            self.door_open.clear()
            self.doze_t = self.now
            return self._rescan("doze_back_done")
        return self._cmd(pwm=-10500, yaw=self.heading)

    def _blue_close_ahead(self) -> bool:
        """正前方这一小段路上有蓝块，再走就会顶着它；更远的蓝块由路线规划避开。"""
        return any(
            int(d["cid"]) == CID_HAZARD and (pt := _ground(d))[0] <= FRAME_TIP_M + 0.12 and abs(pt[1]) <= FRONT_HALF_M
            for d in self.dets
        )

    def _start_leg(self, leg: tuple[float, float], reason: str) -> ControlCommand:
        self.heading, self.route_m = leg
        limit = 0.6 + abs(wrap_yaw_deg(self.heading - self.yaw)) / 55.0
        return self._enter("DELIVER", "DETOUR_TURN", reason, limit, yaw=self.heading, turn=True)

    def _start_revisit(self) -> ControlCommand:
        """首绿可能早已入舱只是没看清：找不到新绿块时回去复查，免得一直空转到终场。

        车上没有物块；是否入舱仍由画面判定，压在围栏上的则就地补推。
        """
        self.green_unverified = False
        self._begin_empty_trip(CID_ORDINARY, (CID_ORDINARY,))
        return self._start_deliver("revisit_first_green")

    def _begin_empty_trip(self, cid: int, cids: tuple[int, ...]) -> None:
        """空车去舱门前看 cids 这些物块：已进去就确认，没进去就抬框用推板补推。"""
        self.fruitless_sweeps = 0
        self.carrying_cid, self.carrying_cids, self.carrying_n = cid, cids, 0
        self.deliver_retries = self.deliver_detours = 0
        self.repush_count = self.clear_moves = 0
        self.credited = False
        self.side_step_m = 0.0
        self.close_backoff_done = False
        self.revisiting = True
        self.route, self.route_legs = [], 0
        self.carry_t = self.now

    def _start_load_check(self, reason: str) -> ControlCommand:
        """落框停车、低头确认物块还在框里，顺便看车旁有没有蓝块。"""
        if self.revisiting:
            return self._start_deliver(reason)    # 车上本来就没有物块，不用检查
        self.load_reclosed = False
        self.load_empty_hits = 0
        self.grab_prev_cargo = None
        self.last_frame_t = -1.0
        self.plow_prelifted = False
        return self._enter("DELIVER", "LOAD_CHECK", reason, LOAD_CHECK_S)

    def _step_load_check(self) -> ControlCommand:
        items = drop_duplicates([d for d in self.dets if int(d["cid"]) in ITEM_CIDS])
        if self.expired:
            held = [int(d["cid"]) for d in items if int(d["y2"]) >= 240]
            if self.carrying_cid is not None and legal_load(held, self.delivered_ordinary < 1) == self.carrying_cid:
                # 物块贴着框边、不完全在轮廓里，但看得见而且只有它：接着送，不扔掉
                self.load_checked_t, self.load_checked_m = self.now, self.odo_path
                return self._start_deliver("load_assumed")
            return self._start_recover("load_unclear")
        if not (self.t0 + CAM_SETTLE_S + 0.05 <= self.frame_t <= self.now) or self.frame_t <= self.last_frame_t:
            return self._cmd()
        self.last_frame_t = self.frame_t
        if any(
            int(d["cid"]) == CID_HAZARD and float(d.get("score") or 1.0) >= 0.25 and int(d["y2"]) >= 240
            for d in self.dets
        ):
            self.load_checked_t, self.load_checked_m = self.now, self.odo_path
            if any(in_gray_pocket(d, closed=True) for d in self.dets if int(d["cid"]) == CID_HAZARD):
                return self._start_recover("blue_after_close")
            return self._handle_deliver_retry("hazard_beside", detour=True)
        inside = [int(d["cid"]) for d in items if in_closed_box(d)]
        # 贴在框外侧的会跟着车一起进安全区；不能同趟的必须先倒车甩掉
        single = self.delivered_ordinary < 1 or CID_CASUALTY in inside
        beside = [
            int(d["cid"]) for d in items
            if int(d["cid"]) != CID_HAZARD and int(d["y2"]) >= 240 and not in_closed_box(d)
        ]
        if inside and beside and (single or CID_CASUALTY in beside or len(inside) + len(beside) > TRIP_MAX):
            self.beside_hits += 1
            if self.beside_hits >= 2:
                self.beside_hits = 0
                self.load_checked_t, self.load_checked_m = self.now, self.odo_path
                return self._handle_deliver_retry("wrong_item_beside", detour=True)
            return self._cmd()
        self.beside_hits = 0
        self.load_empty_hits = 0 if inside else self.load_empty_hits + 1
        if self.load_empty_hits >= LOAD_EMPTY_FRAMES:
            self.carrying_cid, self.carrying_cids = None, ()
            return self._rescan("load_lost")
        cargo = legal_load(inside, self.delivered_ordinary < 1)
        if cargo is not None and cargo == self.grab_prev_cargo:
            self.load_checked_t, self.load_checked_m = self.now, self.odo_path
            self.carrying_cid, self.carrying_cids = cargo, tuple(sorted(set(inside)))
            self.carrying_n = len(inside)
            return self._start_deliver("load_confirmed")
        self.grab_prev_cargo = cargo
        return self._cmd()

    def _handle_deliver_retry(self, reason: str, *, detour: bool = False) -> ControlCommand:
        """Retry delivery or detour; if retries exhausted, ALWAYS recover via RECOVER (never STOPPED)."""
        if detour and self.phase == "APPROACH_ZONE" and self.brush_count < BRUSH_MAX:
            plan = self._plan_brush(reason)
            if plan is not None:
                self.brush_count += 1
                self.heading, self.route_m, self.brush_end = plan
                self.back_from_t = self.now + (LOAD_CLOSE_S if self.plow_prelifted else 0.0)
                self.load_reclosed = self.plow_prelifted
                self.plow_prelifted = False
                return self._enter("DELIVER", "BRUSH_AIM", f"brush_{reason}", 1.5, yaw=self.heading)
        if detour:
            self.deliver_detours += 1
            self.route_legs = 0      # 亲眼看到被挡，按眼前的情况重新选路
        else:
            self.deliver_retries += 1
        if self.deliver_retries > 2 or self.deliver_detours > DETOUR_LIMIT:
            if reason.startswith("hazard"):
                self.bay_blocked[self.carrying_cid == CID_CASUALTY] = self.now + BAY_BLOCK_S
            return self._start_recover(f"deliver_exhausted_{reason}", turn_away=True)
        self.heading = self.yaw
        phase, back_s = ("DETOUR_BACK", 0.40) if detour else ("RETRY_BACK", 0.60)
        if detour:
            blocker = max(
                (d for d in self.dets if int(d["cid"]) == CID_HAZARD), key=lambda d: int(d["y2"]), default=None
            )
            if reason == "wrong_item_ahead" and self.last_zone_box is not None:
                blocker = self._wrong_item_ahead(self.last_zone_box) or blocker
            self.detour_sign = 1.0 if blocker is None or _cx(blocker) >= 640.0 else -1.0
        # 框抬着倒车会把物块留在原地：框没伸到紫边上方时，先落框再退
        wait = LOAD_CLOSE_S if self.plow_prelifted and not self._frame_over_rim() else 0.0
        self.back_from_t = self.now + wait
        self.load_reclosed = wait > 0.0
        return self._enter(
            "DELIVER", phase, reason, back_s + wait, pwm=0 if wait else RETREAT_PWM, yaw=self.heading
        )

    def _plan_brush(self, reason: str) -> tuple[float, float, float] | None:
        """规划把舱门前的物块横着拨开，返回（贴近航向, 前进距离, 拨到的航向）；不安全就返回 None。"""
        if self.home_rim is None or self._home_gap_m() is None or self.opponent_ahead:
            return None
        blue = reason.startswith("hazard")
        front = [
            pt for d in self.dets
            if int(d["cid"]) in ITEM_CIDS and (int(d["cid"]) == CID_HAZARD) == blue
            and abs((pt := _ground(d))[1]) <= ROUTE_HALF_M
        ]
        if not front:
            return None
        near = min(front)
        px, py = self._to_world((near[0] + 0.03, near[1]))
        a = math.radians(self.yaw)
        cx, cy = self.odo_x + math.sin(a) * TURN_CENTER_M, self.odo_y - math.cos(a) * TURN_CENTER_M
        span = math.hypot(px - cx, py - cy)
        if span <= BRUSH_REACH_M:
            return None    # 已经贴着灰框，转开时会往里带
        bearing = math.degrees(math.atan2(-(px - cx), py - cy))
        advance = math.sqrt(span ** 2 - BRUSH_SIDE_M ** 2) - math.sqrt(BRUSH_REACH_M ** 2 - BRUSH_SIDE_M ** 2)
        lean = math.degrees(math.asin(BRUSH_SIDE_M / span))
        outer = -1.0 if self.carrying_cid == CID_CASUALTY else 1.0    # 物资舱在左、伤员舱在右，都往外侧拨
        for side in (outer, -outer):
            head, end = wrap_yaw_deg(bearing - side * lean), wrap_yaw_deg(bearing + side * BRUSH_OUT_DEG)
            h = math.radians(head)
            nx, ny = cx - math.sin(h) * advance, cy + math.cos(h) * advance
            if self.home_rim[0] - self._along_home(nx, ny) < BRUSH_TIP_M:
                continue
            low, high = sorted((0.0, wrap_yaw_deg(end - head)))
            swept = [
                m for m in self.item_mem
                if math.hypot(m["x"] - nx, m["y"] - ny) <= SWEEP_RADIUS_M
                and low - SWEEP_PAD_DEG
                <= wrap_yaw_deg(math.degrees(math.atan2(-(m["x"] - nx), m["y"] - ny)) - head)
                <= high + SWEEP_PAD_DEG
            ]
            if 0 < len(swept) < BRUSH_PILE and all(
                self.home_rim[0] - self._along_home(m["x"], m["y"])
                >= (BRUSH_ROOM_BLUE_M if m["cid"] == CID_HAZARD else BRUSH_ROOM_M)
                for m in swept
            ):
                return head, advance, end
        return None

    def _finish_brush(self) -> ControlCommand:
        """拨完后把记忆里的物块挪到灰框外侧的新位置，再转向安全区。"""
        a = math.radians(self.yaw)
        cx, cy = self.odo_x + math.sin(a) * TURN_CENTER_M, self.odo_y - math.cos(a) * TURN_CENTER_M
        side = 1.0 if wrap_yaw_deg(self.brush_end - self.heading) >= 0.0 else -1.0
        low, high = sorted((0.0, wrap_yaw_deg(self.brush_end - self.heading)))
        b = math.radians(self.yaw + side * 14.0)

        def moved(x: float, y: float) -> tuple[float, float]:
            dist = math.hypot(x - cx, y - cy)
            rel = wrap_yaw_deg(math.degrees(math.atan2(-(x - cx), y - cy)) - self.heading)
            if dist > SWEEP_RADIUS_M or not low <= rel <= high + 14.0:
                return x, y
            return cx - math.sin(b) * dist, cy + math.cos(b) * dist

        for m in self.item_mem:
            m["x"], m["y"] = moved(m["x"], m["y"])
        self.hazard_mem = [(*moved(x, y), t) for x, y, t in self.hazard_mem]
        if self.load_reclosed:
            return self._start_load_check("reclosed_load_check")
        return self._start_deliver("brush_done", direct=True)

    def _off_axis_deg(self, yaw: float) -> float:
        """航向相对“正对己方安全区”的偏角，左正右负。"""
        return wrap_yaw_deg(yaw - compute_home_zone_yaw(self.mcu_zone, self.alliance))

    def _axis_heading(self, aim_x: float, zone_y2: int) -> float | None:
        """离得远且明显偏在一侧时，返回绕向舱位中轴线的航向；否则返回 None。"""
        if zone_y2 >= AXIS_FAR_Y2:
            return None
        off = self._off_axis_deg(self.yaw - AIM_YAW_DEG_PER_PX * (aim_x - 640.0))
        if not AXIS_MIN_OFF_DEG < abs(off) <= HOME_YAW_CLAMP_DEG + 12.0:
            return None
        lead = max(-AXIS_MAX_DEG, min(AXIS_MAX_DEG, AXIS_GAIN * off))
        return wrap_yaw_deg(compute_home_zone_yaw(self.mcu_zone, self.alliance) + lead)

    def _filter_plausible_home_zones(self) -> list[dict]:
        zones = [d for d in self.dets if int(d["cid"]) == self.home_cid]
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
        self.plow_prelifted = True
        self._rim_t = self.now
        self.rim_left_m = self._rim_distance(zone) if int(zone["y2"]) < RIM_TRUST_Y2 else RIM_BLIND_M
        pwm = CASUALTY_RAMP_PWM if self.carrying_cid == CID_CASUALTY else RAMP_PWM
        return self._enter("DELIVER", "RAMP_PUSH", reason, max_s, pwm=pwm, yaw=self.commit_yaw)

    def _push_stop_m(self) -> float:
        """停推时相机到前沿的目标距离。"""
        extra = REPUSH_EXTRA_M * self.repush_count if self.repushing else 0.0
        return PUSHER_M - RIM_WIDTH_M - PUSH_INSIDE_M - extra

    def _update_rim_distance(self) -> None:
        """推坡途中前沿看得见就用画面，出了画面改用里程推算。"""
        dt = min(0.25, max(0.0, self.now - self._rim_t))
        self._rim_t = self.now
        self.rim_left_m -= max(0.0, self.v_est) * dt
        for z in self.dets:
            if (
                int(z["cid"]) != self.home_cid or int(z["y2"]) >= RIM_TRUST_Y2
                or not int(z["x1"]) < 640 < int(z["x2"])
            ):
                continue
            seen = self._rim_distance(z) - max(0.0, self.v_est) * max(0.0, self.now - self.frame_t)
            if abs(seen - self.rim_left_m) <= 0.15:    # 只框到远端紫边的框会差得很多，不采信
                self.rim_left_m = seen

    def _left_outside(self) -> list[tuple[dict, float, float]]:
        """卸货后仍没进去的本趟货物：（物块, 离安全区左边界, 越过前沿的深度）。已经在区内的一律不碰。"""
        zones = [d for d in self.dets if int(d["cid"]) == self.home_cid and int(d["y2"]) < 700]
        if not zones:
            return []
        zone = max(zones, key=lambda d: int(d["x2"]) - int(d["x1"]))
        line = None if self._zone_side_unknown(zone) else zone_front_line(zone, self._off_axis_deg(self.yaw))
        corner = self._home_corner()
        out = []
        for d in self.dets:
            if int(d["cid"]) not in self.carrying_cids:
                continue
            pt = _ground(d)
            if line is not None and (along := line.from_left(pt)) is not None:
                out.append((d, along, line.depth(pt)))
            elif corner is not None:
                out.append((d, self._home_lateral(pt) - corner[1], self._along_home(*self._to_world(pt)) - corner[0]))
        return [o for o in out if LEFT_NEAR_M <= o[2] <= LEFT_IN_M]

    def _find_stranded(self) -> dict | None:
        """左右位置正确、只是停在坡前或围栏上的物块；附近没有蓝块时抬框用推板就地补推。"""
        zones = [d for d in self.dets if int(d["cid"]) == self.home_cid and int(d["y2"]) < 700]
        if not zones or self.repush_count >= REPUSH_LIMIT:
            return None
        best = None
        for d, along, _ in self._left_outside():
            low = 0.5 * ZONE_WIDTH_M if int(d["cid"]) == CID_CASUALTY else 0.0
            if not low + 0.05 <= along <= low + 0.5 * ZONE_WIDTH_M - 0.05:
                continue
            pt = _ground(d)
            if abs(math.degrees(math.atan2(pt[1], pt[0]))) > REPUSH_MAX_ANGLE_DEG or self._hazard_beside_lane(pt):
                continue
            # 首绿和伤员一次只能运一个：路线上有别的物块就不补推
            slope = pt[1] / pt[0]
            single = int(d["cid"]) == CID_CASUALTY or self.delivered_ordinary < 1
            if single and any(
                abs(p[1] - slope * p[0]) <= 0.18 and p[0] <= pt[0] + 0.10
                for p in (_ground(o) for o in self.dets if o is not d and int(o["cid"]) in ITEM_CIDS)
            ):
                continue
            lane = [
                int(o["cid"]) for o in self.dets
                if int(o["cid"]) in ITEM_CIDS and (p := _ground(o))[0] <= pt[0] + 0.10 and abs(p[1] - slope * p[0]) <= 0.16
            ]
            # 顶在车头前、画面看不见的，靠记忆补上
            under = [int(m["cid"]) for m in self.item_mem if 0.0 < (q := self._item_rel(m))[0] <= 0.28 and abs(q[1]) <= 0.16]
            if single and under:
                continue
            lane += under
            if not single and (CID_CASUALTY in lane or CID_HAZARD in lane or len(lane) > TRIP_MAX):
                continue    # 会把伤员带进物资舱，或一趟超过 3 个
            if best is None or abs(_cx(d) - 640.0) < abs(_cx(best) - 640.0):
                best = d
        if best is None:
            return None
        return {"item": best, "zone": max(zones, key=lambda d: int(d["x2"]) - int(d["x1"]))}

    def _hazard_beside_lane(self, pt: tuple[float, float]) -> bool:
        slope = pt[1] / pt[0]
        return any(
            h[0] <= pt[0] + REPUSH_HAZARD_M and abs(h[1] - slope * h[0]) <= REPUSH_HAZARD_M + 0.03
            for h in (
                _ground(d) for d in self.dets
                if int(d["cid"]) == CID_HAZARD and float(d.get("score") or 1.0) >= 0.25
            )
        )

    def _find_misplaced(self) -> dict | None:
        """停在错误一侧、还没进区的物块：可以框住拖出来，重新送到正确的舱。"""
        if self.drag_count >= DRAG_LIMIT:
            return None
        best = None
        for d, along, _ in self._left_outside():
            low = 0.5 * ZONE_WIDTH_M if int(d["cid"]) == CID_CASUALTY else 0.0
            pt = _ground(d)
            if (
                low + 0.05 <= along <= low + 0.5 * ZONE_WIDTH_M - 0.05    # 位置本来就对，交给补推
                or not PUSHER_M + 0.05 < pt[0] <= DRAG_REACH_M
                or abs(math.degrees(math.atan2(pt[1], pt[0]))) > DRAG_MAX_ANGLE_DEG
                or self._hazard_beside_lane(pt)
                or any(o is not d and int(o["cid"]) in ITEM_CIDS and _gap(d, o) <= TOUCH_M for o in self.dets)
            ):
                continue
            if best is None or pt[0] < _ground(best)[0]:
                best = d
        return best

    def _verify_failed(self) -> ControlCommand:
        found = self._find_stranded()
        if found is not None:
            self.repush_count += 1
            self.repushing = True
            angle = math.degrees(math.atan((_cx(found["item"]) - 640.0) / FOCAL_PX))
            self.commit_yaw = wrap_yaw_deg(self.yaw - angle + LEFT_BIAS_DEG)
            self.deliver_hazard_hits = 0
            return self._start_ramp_push(found["zone"], "repush_stranded", REPUSH_MAX_S)
        stray = None if self.revisiting else self._find_misplaced()
        if stray is not None:
            self.drag_count += 1
            pt = _ground(stray)
            self.heading = wrap_yaw_deg(self.yaw - math.degrees(math.atan2(pt[1], pt[0])))
            self.route_m = math.hypot(*pt) - PUSHER_M - 0.02
            return self._enter("DELIVER", "DRAG_AIM", "drop_misplaced", 1.2, yaw=self.heading, turn=True)
        return self._start_uturn("verify_done")

    def _drop_settled(self, reason: str) -> ControlCommand:
        """至少一块已确认入舱：先记下成绩，同趟还有没进去的就接着补推，都进去了才掉头。"""
        if self._find_stranded() is None and self._find_misplaced() is None:
            return self._start_uturn(reason)
        self._credit_delivery()
        return self._verify_failed()

    def _step_drag(self) -> ControlCommand:
        """抬框套住物块 -> 半落框勾住（高于紫边）-> 倒车拖离安全区 -> 落框低头检查后重新送。"""
        if self.phase == "DRAG_AIM":
            if not self.expired and abs(wrap_yaw_deg(self.heading - self.yaw)) > TURN_TOL_DEG:
                return self._cmd(yaw=self.heading, turn=True)
            self.route_from_m = self.odo_signed
            return self._enter("DELIVER", "DRAG_IN", "drag_in", 1.2, pwm=NEAR_ZONE_PWM, yaw=self.heading)
        if self.phase == "DRAG_IN":
            gone = self.odo_signed - self.route_from_m + ODOM_COAST_S * self.v_est
            if not self.expired and gone < self.route_m:
                return self._cmd(pwm=NEAR_ZONE_PWM, yaw=self.heading)
            return self._enter("DELIVER", "DRAG_HOOK", "drag_hook", 0.35)
        if self.phase == "DRAG_HOOK":
            if not self.expired:
                return self._cmd()
            self.route_from_m = self.odo_signed
            return self._enter("DELIVER", "DRAG_BACK", "drag_back", 1.6, pwm=RETREAT_PWM, yaw=self.heading)
        gap = self._home_gap_m()
        far = gap is not None and gap >= ROUTE_TURN_M and self.route_from_m - self.odo_signed >= 0.25
        if not self.expired and not far and not self._near_zone_stop(-1):
            return self._cmd(pwm=RETREAT_PWM, yaw=self.heading)
        self.deliver_retries = self.deliver_detours = self.route_legs = self.brush_count = 0
        self.carry_t = self.now
        return self._start_load_check("drag_load_check")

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

    def _start_uturn(self, reason: str) -> ControlCommand:
        self.uturn_yaw = wrap_yaw_deg(self.retreat_yaw + 180.0)
        return self._enter("DELIVER", "UTURN", reason, 2.5, yaw=self.uturn_yaw, turn=True)

    def _finish_delivery_cycle(self, reason: str) -> ControlCommand:
        cid = self.carrying_cid
        if self.drop_verified:
            self._credit_delivery()
        self.carrying_cid = None
        self.carrying_cids = ()
        self.revisiting = False
        if self.credited:
            return self._rescan(reason)
        if cid == CID_ORDINARY and self.delivered_ordinary < 1:
            self.green_unverified, self.green_unverified_t = True, self.now
        return self._rescan("drop_unverified")

    def _credit_delivery(self) -> None:
        if self.credited or self.carrying_cid is None:
            return
        self.credited = True
        self.completed_cycles[self.carrying_cid] = self.completed_cycles.get(self.carrying_cid, 0) + 1
        # 只有绿块本身被看到落在左舱才计数；同车黑块被确认不能代替绿块
        if CID_ORDINARY in self.verified_cids:
            self.delivered_ordinary += 1

    def _step_deliver(self) -> ControlCommand:
        if self.now - self.carry_t > DELIVER_MAX_S and self.phase in (
            "TURN_HOME", "APPROACH_ZONE", "DETOUR_TURN", "DETOUR_SIDE", "LOAD_CHECK", "CLEAR"
        ):
            return self._start_recover("deliver_timeout")
        # --- Detour / Retry sub-phases ---
        if self.phase == "DETOUR_BACK":
            gap = self._home_gap_m()    # 贴着安全区时多退一段再转，免得框把蓝块扫进去
            more = gap is not None and gap < ROUTE_TURN_M + 0.05 and self.now < self.t0 + ROUTE_BACK_MAX_S
            if more:
                self.deadline = self.now + 0.10    # 安全计时器随之顺延
            if (not self.expired or more) and not self._near_zone_stop(-1):
                return self._cmd(pwm=RETREAT_PWM if self.now >= self.back_from_t else 0, yaw=self.heading)
            if self.load_reclosed:
                return self._start_load_check("reclosed_load_check")
            leg = self._plan_leg()
            if leg is None:
                # 已在舱位前方却被挡住：横移一小段换个角度进舱，不再往前凑
                axis = compute_home_zone_yaw(self.mcu_zone, self.alliance)
                leg = (wrap_yaw_deg(axis + 70.0 * self.detour_sign), 0.30)
            return self._start_leg(leg, "detour_turn")

        if self.phase == "DETOUR_TURN":
            if self.expired:
                return self._start_deliver("detour_resume")
            if abs(wrap_yaw_deg(self.heading - self.yaw)) > TURN_TOL_DEG:
                return self._cmd(yaw=self.heading, turn=True)
            self.heading = wrap_yaw_deg(self.heading + LEFT_BIAS_DEG)
            self.route_from_m = self.odo_signed
            limit = 0.70 + 1.4 * self.route_m / ROUTE_MPS
            return self._enter("DELIVER", "DETOUR_SIDE", "detour_drive", limit, pwm=DRIVE_PWM, yaw=self.heading)

        if self.phase == "DETOUR_SIDE":
            gone = self.odo_signed - self.route_from_m + ODOM_COAST_S * self.v_est
            if (
                self.expired or gone >= self.route_m or self.opponent_ahead
                or self._blue_close_ahead() or self._near_zone_stop(1)
            ):
                return self._start_deliver("detour_done")
            return self._cmd(pwm=DRIVE_PWM, yaw=self.heading)

        if self.phase.startswith("DRAG_"):
            return self._step_drag()

        if self.phase == "BRUSH_AIM":
            if self.expired:
                return self._start_deliver("brush_giveup")
            if self.now < self.back_from_t:
                return self._cmd()    # 等框落下，免得转向时把车上的物块甩出去
            if abs(wrap_yaw_deg(self.heading - self.yaw)) > TURN_TOL_DEG:
                return self._cmd(yaw=self.heading, turn=True)
            self.route_from_m = self.odo_signed
            return self._enter(
                "DELIVER", "BRUSH_IN", "brush_in", 1.0, pwm=NEAR_ZONE_PWM, yaw=wrap_yaw_deg(self.heading + LEFT_BIAS_DEG)
            )

        if self.phase == "BRUSH_IN":
            gone = self.odo_signed - self.route_from_m + ODOM_COAST_S * self.v_est
            if not self.expired and gone < self.route_m:
                return self._cmd(pwm=NEAR_ZONE_PWM, yaw=wrap_yaw_deg(self.heading + LEFT_BIAS_DEG))
            return self._enter("DELIVER", "BRUSH", "brush_turn", 1.6, yaw=self.brush_end, turn=True)

        if self.phase == "BRUSH":
            if not self.expired and abs(wrap_yaw_deg(self.brush_end - self.yaw)) > TURN_TOL_DEG:
                return self._cmd(yaw=self.brush_end, turn=True)
            return self._finish_brush()

        if self.phase == "RETRY_BACK":
            if self.expired and abs(self.side_step_m) > 0.15 and not _hazard_blocks_delivery(self.dets):
                side = -1.0 if self.side_step_m > 0.0 else 1.0
                self.heading = wrap_yaw_deg(
                    compute_home_zone_yaw(self.mcu_zone, self.alliance) + side * SIDE_STEP_YAW_DEG
                )
                return self._enter("DELIVER", "SIDE_TURN", "side_step_turn", 1.6, yaw=self.heading, turn=True)
            if self.expired:
                return self._start_load_check("retry_load_check")
            return self._cmd(pwm=RETREAT_PWM if self.now >= self.back_from_t else 0, yaw=self.heading)

        if self.phase == "SIDE_TURN":
            if not self.expired and abs(wrap_yaw_deg(self.heading - self.yaw)) > TURN_TOL_DEG:
                return self._cmd(yaw=self.heading, turn=True)
            self.side_start_m = self.odo_signed
            return self._enter(
                "DELIVER", "SIDE_DRIVE", "side_step_drive", 1.6, pwm=DRIVE_PWM,
                yaw=wrap_yaw_deg(self.heading + LEFT_BIAS_DEG),
            )

        if self.phase == "SIDE_DRIVE":
            gone = self.odo_signed - self.side_start_m + ODOM_COAST_S * self.v_est
            if (
                self.expired or gone >= abs(self.side_step_m) or self.opponent_ahead
                or _hazard_blocks_delivery(self.dets)
            ):
                self.side_step_m = 0.0
                return self._start_load_check("side_step_done")
            return self._cmd(pwm=DRIVE_PWM, yaw=wrap_yaw_deg(self.heading + LEFT_BIAS_DEG))

        if self.phase == "LOAD_CHECK":
            return self._step_load_check()

        if self.phase == "CLEAR":
            if self.expired or abs(self.odo_signed - self.route_from_m) + ODOM_COAST_S * abs(self.v_est) >= self.route_m or (
                self.clear_pwm > 0 and (self.opponent_ahead or _hazard_blocks_delivery(self.dets))
            ) or self._near_zone_stop(self.clear_pwm):
                return self._start_deliver("clear_done")
            return self._cmd(pwm=self.clear_pwm, yaw=self.heading)

        # --- TURN_HOME ---
        if self.phase == "TURN_HOME":
            zones = [d for d in self.dets if int(d["cid"]) == self.home_cid]
            if zones:
                best_z = self._select_best_home_zone(zones)
                self._update_home_zone_yaw_from_sight(best_z, hold_deg=HOME_YAW_HOLD_DEG)
            facing = abs(wrap_yaw_deg(self.home_zone_yaw - self.yaw)) <= TURN_TOL_DEG
            if facing and self.frame_t < self._cam_ready_t:
                return self._cmd()   # 镜头还没抬稳，可能已贴着安全区，不能盲目前进
            if (
                facing and not zones and not self.close_backoff_done
                and self.now - self.close_zone_t <= CLOSE_ZONE_MEMORY_S
            ):
                # 抓取前车就贴着安全区，转正后却看不到它：先倒车拉开距离，不往前盲开
                self.close_backoff_done = True
                self.heading = self.yaw
                return self._enter(
                    "DELIVER", "RETRY_BACK", "zone_too_close", 0.60, pwm=RETREAT_PWM, yaw=self.heading
                )
            if self.expired or facing:
                self.no_zone_since = None if zones else self.now
                return self._enter(
                    "DELIVER",
                    "APPROACH_ZONE",
                    "facing_home_zone" if not self.expired else "turn_home_timeout_proceed",
                    6.0,
                    pwm=APPROACH_ZONE_PWM,
                    yaw=wrap_yaw_deg(self.home_zone_yaw + LEFT_BIAS_DEG),
                )
            return self._cmd(yaw=self.home_zone_yaw, turn=True)

        # --- APPROACH_ZONE ---
        if self.phase == "APPROACH_ZONE":
            if self.opponent_ahead:
                return self._handle_deliver_retry("opponent_zone", detour=False)
            if _hazard_blocks_delivery(self.dets):
                self.deliver_hazard_hits += 1
            else:
                self.deliver_hazard_hits = 0
            if self.deliver_hazard_hits >= 2:
                return self._handle_deliver_retry("hazard_in_path", detour=True)
            if self.expired:
                return self._handle_deliver_retry("zone_approach_timeout", detour=False)

            zones = self._filter_plausible_home_zones()
            if zones:
                self.no_zone_since = None
                self.zone_scan_t0 = None
                self.zone_scan_leg = 0
                self.last_zone_seen_t = self.now
                self.zone_jump_since = None
                best = self._select_best_home_zone(zones)
                self.last_zone_box = dict(best)
                self._update_home_zone_yaw_from_sight(best)
                if int(best["y2"]) >= RAMP_PRELIFT_Y2 - 40:
                    self.near_zone_slow = True
                if int(best["y2"]) >= RAMP_PRELIFT_Y2:
                    self.plow_prelifted = True
            elif self.zone_jump_since is not None:
                if self.now - self.zone_jump_since >= 0.50:
                    return self._handle_deliver_retry("zone_geometry_jump", detour=False)
                return self._cmd()

            # 复查时车上没有货，只看不推：斜着靠近时按车头方向算的距离偏大，所以到了上坡位置也要停
            if self.revisiting and zones and (
                self._rim_distance(best) <= REVISIT_STOP_M or int(best["y2"]) >= RAMP_COMMIT_Y2
            ):
                self.retreat_yaw = self.yaw
                self._reset_drop_check()
                self.last_frame_t = -1.0
                return self._enter("DELIVER", "VERIFY", "revisit_check", REVISIT_HOLD_S)

            # 途中有蓝块贴近过：上坡前低头看一眼，确认它没有被车身带着走
            if (
                zones and not self.revisiting and self.hazard_close_t > max(self.load_checked_t, self.t0 - 8.0)
                and FRAME_TIP_M < self._rim_distance(best) <= 0.85
                and self.odo_path - self.load_checked_m >= SIDE_CHECK_MOVE_M
                and self.deliver_hazard_hits == 0    # 蓝块就在正前方时直接绕行，反复低头检查会原地死循环
            ):
                return self._start_load_check("hazard_side_check")

            # 前面或车旁还带着不能同趟的物块：绕开它；绕不开就放弃这一趟，绝不带着它上坡
            if (
                zones and not self.revisiting and self._rim_distance(best) <= 0.85
                and self._wrong_item_ahead(best) is not None
            ):
                self.mixed_hits += 1
                if self.mixed_hits >= 3:
                    return self._handle_deliver_retry("wrong_item_ahead", detour=True)
                if int(best["y2"]) >= RAMP_COMMIT_Y2:
                    return self._cmd()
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

            # Zone temporarily missing: scan +-32 deg around home_zone_yaw
            if not zones:
                if self.no_zone_since is None:
                    self.no_zone_since = self.now
                if self.now - self.no_zone_since >= 0.45:
                    if self.zone_scan_t0 is None:
                        self.zone_scan_t0 = self.now
                    elif self.now - self.zone_scan_t0 >= 1.1 + 0.5 * self.deliver_retries:
                        self.zone_scan_leg += 1
                        self.zone_scan_t0 = self.now
                    if self.zone_scan_leg >= 2:
                        return self._handle_deliver_retry("zone_not_found", detour=False)
                    scan_offset = (32.0 + 35.0 * self.deliver_retries) * (1.0 if self.zone_scan_leg == 0 else -1.0)
                    return self._cmd(yaw=wrap_yaw_deg(self.home_zone_yaw + scan_offset), turn=True)
                if (
                    self.last_zone_box is not None
                    and int(self.last_zone_box["y2"]) >= RAMP_COMMIT_Y2
                    and self.now - self.no_zone_since >= 0.15
                ):
                    return self._cmd()   # 已贴近紫边却丢失目标：停下重找，避免冲进去顶走已送达的物块
                drive_pwm = NEAR_ZONE_PWM if self.near_zone_slow else APPROACH_ZONE_PWM
                return self._cmd(pwm=drive_pwm, yaw=wrap_yaw_deg(self.home_zone_yaw + LEFT_BIAS_DEG))

            aim_x = self._zone_aim_x(best)
            cx_err = aim_x - 640.0
            zone_w = int(best["x2"]) - int(best["x1"])
            zone_y2 = int(best["y2"])
            cmd_yaw = _steer_heading(self.yaw, aim_x)

            # 选路时已确认这条直线走得通，照着走；没有路线可依时才先绕向舱位中轴线
            axis_yaw = self._axis_heading(aim_x, zone_y2) if self.route_yaw is None else None
            if axis_yaw is not None:
                if abs(wrap_yaw_deg(axis_yaw - self.yaw)) > AXIS_TURN_ERR_DEG and self.axis_rounds < AXIS_MAX_ROUNDS:
                    self.axis_rounds += 1
                    self.zone_aim_yaw, self.zone_aim_t0, self.zone_aim_axis = axis_yaw, self.now, True
                    return self._cmd(yaw=axis_yaw, turn=True)
                return self._cmd(pwm=APPROACH_ZONE_PWM, yaw=wrap_yaw_deg(axis_yaw + LEFT_BIAS_DEG))

            # Turn in-place only when far/moderately far and clearly off-center
            need_aim_turn = (
                (zone_y2 < RAMP_COMMIT_Y2 and not self.plow_prelifted and abs(cx_err) > 155.0)
                or (zone_y2 < 550 and abs(cx_err) > 195.0)
            )
            if need_aim_turn and self.zone_aim_rounds < 4:
                self.zone_aim_rounds += 1
                self.zone_aim_yaw = wrap_yaw_deg(
                    self.yaw + _aim_turn_delta(cx_err, comp_deg=AIM_DEADBAND_COMP_DEG)
                )
                self.zone_aim_t0 = self.now
                self.zone_aim_axis = False
                return self._cmd(yaw=self.zone_aim_yaw, turn=True)

            # Ready to commit onto the 20mm purple ramp
            max_commit_err = min(155.0, max(110.0, 0.22 * zone_w))
            if zone_y2 >= RAMP_COMMIT_Y2 and zone_w >= RAMP_COMMIT_MIN_W and (
                abs(cx_err) <= max_commit_err or zone_y2 >= 550
            ):
                if abs(cx_err) > max_commit_err and zone_y2 < 620:
                    return self._handle_deliver_retry("ramp_recheck", detour=False)
                if self._zone_side_unknown(best) and self._bay_aim_x() is None and self.deliver_retries < 2:
                    # 分不清看到的是哪个舱，退回去看全再推，避免送错舱
                    return self._handle_deliver_retry("zone_half_unknown", detour=False)
                off_axis = abs(self._off_axis_deg(self.yaw))
                if off_axis > COMMIT_MAX_OFF_DEG and self.deliver_retries < 2:
                    if self.zone_anchor is not None:
                        # 只退不移会再次斜着进来：先量好离舱位中轴线的横向距离，退开后横移过去
                        bay = 0.75 if self.carrying_cid == CID_CASUALTY else 0.25
                        gap = self.zone_anchor[0] + bay * ZONE_WIDTH_M - self._home_lateral((-TURN_CENTER_M, 0.0))
                        self.side_step_m = max(-SIDE_STEP_MAX_M, min(SIDE_STEP_MAX_M, gap))
                    return self._handle_deliver_retry("oblique_entry", detour=False)
                self.commit_yaw = cmd_yaw
                return self._start_ramp_push(best, "ramp_commit", RAMP_PUSH_MAX_S)

            near_pwm = CASUALTY_NEAR_ZONE_PWM if self.carrying_cid == CID_CASUALTY else NEAR_ZONE_PWM
            drive_pwm = near_pwm if self.near_zone_slow else APPROACH_ZONE_PWM
            return self._cmd(pwm=drive_pwm, yaw=cmd_yaw)

        # --- RAMP_PUSH ---
        if self.phase == "RAMP_PUSH":
            if _hazard_blocks_delivery(self.dets):
                self.deliver_hazard_hits += 1
            else:
                self.deliver_hazard_hits = 0
            if self.deliver_hazard_hits >= 2:
                return self._handle_deliver_retry("hazard_on_ramp", detour=True)

            self._update_rim_distance()
            # 走近了才露出来的物块（原先被别的物块挡住）：框还没压上紫边，来得及退
            zones = [d for d in self.dets if int(d["cid"]) == self.home_cid]
            if (
                zones and not self.repushing and self.rim_left_m > FRAME_TIP_M - 0.06
                and self._wrong_item_ahead(self._select_best_home_zone(zones)) is not None
            ):
                return self._handle_deliver_retry("wrong_item_on_ramp", detour=True)
            pushed = self.rim_left_m - ODOM_COAST_S * self.v_est <= self._push_stop_m()
            if self.expired or (pushed and self.now - self.t0 >= RAMP_MIN_STOP_S):
                self.retreat_yaw = self.yaw
                return self._enter(
                    "DELIVER",
                    "UNLOAD",
                    "pushed_inside" if pushed else "ramp_push_done",
                    UNLOAD_OPEN_S,
                    pwm=0,
                    yaw=self.retreat_yaw,
                )
            ramp_pwm = CASUALTY_RAMP_PWM if self.carrying_cid == CID_CASUALTY else RAMP_PWM
            return self._cmd(pwm=ramp_pwm, yaw=self.commit_yaw)

        # --- UNLOAD (open plow to 63 deg while stationary so blocks stay in zone) ---
        if self.phase == "UNLOAD":
            if not self.expired:
                return self._cmd(pwm=0, yaw=self.retreat_yaw)
            self._reset_drop_check()
            return self._start_retreat("unload_opened")

        # --- RETREAT (reverse >= -11000 PWM to clear 20mm purple rim + verify drop) ---
        if self.phase == "RETREAT":
            if self.frame_t >= self.t0 + 0.35:
                self._check_drop_verification()
                self._track_retreat_motion()
            if self._retreat_extended and not self._retreat_stuck():
                # 延长倒车期间已经退出来，或已看不到安全区，都不再盲目后退
                return self._start_uturn("retreat_freed")
            if not self._retreat_extended and self.frame_t >= self.t0 + 0.40 and any(
                int(d["cid"]) == self.home_cid and int(d["y2"]) < 600
                and self._rim_distance(d) >= VERIFY_NEAR_M
                for d in self.dets
            ):
                if self.drop_verified:
                    return self._drop_settled("retreat_verified")
                return self._enter("DELIVER", "VERIFY", "drop_check_near", VERIFY_HOLD_S)
            if not self.expired:
                return self._cmd(pwm=RETREAT_PWM, yaw=self.retreat_yaw)
            if self._retreat_stuck():
                if not self._retreat_extended:
                    self._retreat_extended = True
                    self.deadline = self.now + RETREAT_EXTRA_S
                    self.expired = False
                    return self._cmd(pwm=RETREAT_PWM, yaw=self.retreat_yaw)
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
                return self._drop_settled("verify_done")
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
        kick backward, then snap open to 63 deg and turn away."""
        self._last_prop_t = self.now
        self._reset_turn_stall()    # 否则冷却期的倒车脱困会立刻打断撑地动作
        self.prop_count += 1
        self.heading = self.yaw
        self.carrying_cid = None
        self.carrying_cids = ()
        self.recover_turn_away = True
        return self._enter(
            "RECOVER", "PROP_PUSH", reason, PROP_PUSH_S, pwm=0, yaw=self.heading, plow=PLOW_PROP_DEG
        )

    def _rock_clear(self) -> bool:
        """只在远离两个安全区时往前冲。

        安全区附近转不动，多半是冲进去后骑在紫边上，要靠下压撑地再倒车退出来，不能往前冲。
        """
        if self.state == "DELIVER" and self.phase in ("RAMP_PUSH", "UNLOAD", "RETREAT", "VERIFY", "UTURN"):
            return False
        gap = self._home_gap_m()
        if gap is None or not ROCK_ZONE_M < gap < ZONE_GAP_M - ROCK_ZONE_M:
            return False
        blue = any(
            0.0 < (pt := _ground(d))[0] <= 0.60 and abs(pt[1]) <= HAZARD_SIDE_M
            for d in self.dets if int(d["cid"]) == CID_HAZARD
        )
        return not blue and not self._ram_guarded(self.yaw, 640.0)

    def _start_rock(self) -> ControlCommand:
        """往前冲一下再退回来，让钻进车底的三棱锥从车尾滚出去；货物和原来的任务都保留。"""
        self._last_rock_t = self.now
        self._reset_turn_stall()
        self.rock_count += 1
        self.heading = self.yaw
        return self._enter("RECOVER", "ROCK_FWD", "stuck_turn_rock", ROCK_FWD_S, pwm=ROCK_PWM, yaw=self.heading)

    def _step_rock(self) -> ControlCommand:
        if self.phase == "ROCK_FWD":
            if not self.expired and not self._ram_guarded(self.yaw, 640.0):
                return self._cmd(pwm=ROCK_PWM, yaw=self.heading)
            return self._enter("RECOVER", "ROCK_BACK", "rock_back", ROCK_BACK_S, pwm=-ROCK_PWM, yaw=self.heading)
        if not self.expired:
            return self._cmd(pwm=-ROCK_PWM, yaw=self.heading)
        if self.carrying_cid is not None:
            return self._start_deliver("rock_done")
        return self._rescan("rock_done")

    def _start_recover(self, reason: str, *, turn_away: bool | None = None) -> ControlCommand:
        self.heading = self.yaw
        self.carrying_cid = None
        self.carrying_cids = ()
        self.back_from_m = self.odo_signed
        if reason == "deliver_blocked":
            self.stranded_loads = [q for q in self.stranded_loads if self.now - q[2] <= STRANDED_S]
            self.stranded_loads.append((*self._to_world((PUSHER_M + 0.03, 0.0)), self.now))
        if reason in ("blue_in_box", "blue_after_close", "illegal_load"):
            self._note_tangle()
        if reason == "illegal_load":
            self.illegal_streak += 1
        if turn_away is None:
            turn_away = reason.startswith("blue") or reason in ("illegal_load",)
        self.recover_turn_away = bool(turn_away)
        return self._enter(
            "RECOVER", "BACK", reason, RECOVER_BACK_S, pwm=RETREAT_PWM, yaw=self.heading
        )

    def _step_recover(self) -> ControlCommand:
        if self.phase in ("ROCK_FWD", "ROCK_BACK"):
            return self._step_rock()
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
                "RECOVER", "BACK", "prop_cleared", RECOVER_BACK_S, pwm=RETREAT_PWM, yaw=self.heading
            )
        if self.phase == "BACK":
            if not self.expired and self.back_from_m - self.odo_signed < RECOVER_BACK_M and not self._near_zone_stop(-1):
                return self._cmd(pwm=RETREAT_PWM, yaw=self.heading)
            if self.illegal_streak < ILLEGAL_BEFORE_MOVE:
                ram = self._try_ram()    # 框里混进了别的物块：退开后直接用框尖撞散
                if ram is not None:
                    return ram
            if not self.recover_turn_away and not self.opponent_ahead:
                goal, clean = self._pick_target()
                if clean:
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
            "rock_count": self.rock_count,
            "stall_count": self.stall_count,
            "still_count": self.still_count,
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
