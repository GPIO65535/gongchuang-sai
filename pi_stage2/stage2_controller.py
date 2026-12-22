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
    ZONE_CIDS,
    bbox_center,
    bbox_center_distance,
    compute_home_zone_yaw,
    compute_safe_zone_aim_x,
    in_gray_pocket,
    item_in_target_bay,
    obstacle_intersects_corridor,
    reached_zone_rim,
    resolve_partial_zone,
    zone_full_width,
    zone_is_partial,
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
RAM_MAX = 20                  # Count ONLY completed push-through rams (keep breaking big piles!)
PILE_AREA_PX = 9000           # OpenCV pile region floor (block count is judged in vision_pipeline)
RAM_PWM = 13200               # Controlled opening center-pile break
RAM_CHARGE_S = 0.72           # Opening push-through time
MID_RAM_PWM = 11500           # Controlled mid-game scatter (breaks clumps without launching blocks)
MID_RAM_CHARGE_S = 0.48
SOFT_RAM_PWM = 10800
SOFT_RAM_S = 0.38             # Short gentle ram when home zone is far in background
HOME_YAW_CLAMP_DEG = 28.0     # Reject corner departure zones (+-38..50 deg off nominal axis)

BLUE_SAFE_PX = 85             # Extra-wide high-cam lateral buffer around blue hazards
BLUE_NEAR_DIST_PX = 175.0     # Never grab a block sitting right beside a blue hazard
DRIVE_PWM = 9200
PUSH_PWM = 8000
APPROACH_ZONE_PWM = 8800
NEAR_ZONE_PWM = 8000
CASUALTY_NEAR_ZONE_PWM = 7400 # Gentler approach for wider 2:1 orange casualty
RAMP_PWM = 8800
CASUALTY_RAMP_PWM = 7800      # Gentler ramp push for orange casualty to avoid climbing purple lip
RETREAT_PWM = -11200          # Magnitude >= 11000 prevents wheel snag on 20mm purple rim
PROP_BACK_PWM = -12500        # Strong reverse kick while plow briefly props chassis up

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
COMMIT_MAX_OFF_DEG = 28.0     # 推坡时允许的最大斜角，超出则退回重来

CAM_DOWN_Y2 = 500
RAMP_PRELIFT_Y2 = 445
RAMP_COMMIT_Y2 = 480
RAMP_COMMIT_MIN_W = 280
RAMP_ROLL_S = 0.39            # Rolling push onto 20mm ramp for green/black supplies
RAMP_STAND_S = 0.52           # Standing push compensating 160ms accel ramp for supplies
CASUALTY_RAMP_ROLL_S = 0.36   # Gentler rolling push for orange casualty
CASUALTY_RAMP_STAND_S = 0.48  # Gentler standing push for orange casualty
RAMP_OUTPUT_WAIT_S = 0.25     # 站立推坡从车轮有输出起计时，最多等这么久
RAMP_WAIT_MAX_Y2 = 540        # 起推时前沿比这更近就不补偿，否则会推过头、顶走先前送到的物块
RAMP_MIN_STOP_S = 0.34        # Lower bound for reached_rim early stop
ROLL_CONTINUOUS_MIN_S = 0.25  # Continuous forward drive threshold to count as rolling

UNLOAD_OPEN_S = 0.28
RETREAT_STRAIGHT_S = 1.05
RETREAT_EXTRA_S = 1.20        # 撤退后画面仍没变化时再倒这么久；合计超过 2.2s 不动才允许撑地
RETREAT_VIEW_S = 0.35         # 退完仍离得太近、安全区被画面切掉时，最多再倒这么久以便看全
RETREAT_STATIC_PX = 6         # 安全区框的上沿、下沿变化都不超过此值，视为车没有动
VERIFY_HOLD_S = 0.35          # 卸货未确认时，掉头前停车再看几帧
RECOVER_BACK_S = 0.70
PROP_PUSH_S = 0.26            # Brief plow-down prop to lift genuinely wedged chassis
PROP_BACK_S = 0.24            # Reverse kick while propped before snapping plow back to 63 deg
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
ZONE_REF_MAX_AGE_S = 1.5      # 用最近看清的安全区方位来判断半个框是左舱还是右舱，超时作废
YAW_JUMP_DEG = 4.0            # 相邻两次航向差超过此值说明正在快转，画面与航向对不齐
CLOSE_ZONE_Y2 = 690           # 安全区下沿到这里，说明车已贴着紫边
CLOSE_ZONE_MEMORY_S = 4.0
RELOCATE_S = 0.70
ILLEGAL_BEFORE_MOVE = 2       # 连续这么多次因混装退出，就换个位置和角度再抓
LOSS_WINDOW_S = 6.0           # 同一方位在此时间内两次锁定后又丢失，就暂时跳过
LOSS_AVOID_S = 8.0
LOSS_BEARING_DEG = 12.0
INTERRUPT_GAP_S = 1.0         # 两帧间隔超过此值时 MCU 早已自动刹停，按中断恢复处理
STUCK_BACKOFF_S = 1.5         # 撑地冷却期内仍转不动时，累计这么久就开框倒车脱困（不下压）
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
    for b in dets:
        if int(b["cid"]) != CID_HAZARD or float(b.get("score") or 1.0) < 0.30:
            continue
        if obstacle_intersects_corridor(d, b, target_margin_px=BLUE_SAFE_PX):
            return True
        if bbox_center_distance(d, b) <= BLUE_NEAR_DIST_PX and abs(int(b["y2"]) - int(d["y2"])) <= 115:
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
        if not (int(d["y2"]) >= 360 and int(d["x2"]) >= 420 and int(d["x1"]) <= 860):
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
        bonus = 0.0 if int(d["cid"]) == CID_ORDINARY else (30.0 if int(d["cid"]) == CID_CORE else 55.0)
        return (
            float(d["y2"])
            - 0.5 * abs(_cx(d) - 640.0)
            + bonus
            + isolated_bonus
            + (60.0 if tracked else 0.0)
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


def legal_load(cids: list[int], need_first_green: bool, *, max_items: int = 2) -> int | None:
    """Evaluate competition cargo legality for items inside the gray plow pocket.

    Prefers clean single-block transport (max_items=2 only as a safe cap if two same-bay
    supplies tumble in together; never allows 3-block jams, hazards, or mixed orange).
    """
    if not (1 <= len(cids) <= max_items):
        return None
    cid_set = set(int(c) for c in cids)
    allowed = {CID_ORDINARY} if need_first_green else {CID_ORDINARY, CID_CORE, CID_CASUALTY}
    if not cid_set <= allowed:
        return None
    if CID_CASUALTY in cid_set:
        return CID_CASUALTY if len(cids) == 1 else None
    return min(cid_set)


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
        self.ram_through_t: float | None = None
        self.last_pile: tuple[float, int] = (640.0, 360)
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
        self.active_ramp_push_s = RAMP_STAND_S
        self.ramp_entry_zone: dict | None = None
        self.push_t0: float | None = None      # 推坡真正开始的时间；None 表示还在等车轮输出
        self.zone_ref: tuple[float, float] | None = None   # 最近看清的己方安全区中心（时间, 方位角）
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
        return self.state == "GRAB"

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
        if self.state in ("SCAN", "APPROACH"):
            return PLOW_CRUISE_DEG
        if self.state == "GRAB":
            return PLOW_CLOSE_DEG if self.phase == "CHECK" else PLOW_OPEN_DEG
        if self.state == "DELIVER":
            if self.phase in ("UNLOAD", "RETREAT", "VERIFY", "UTURN"):
                return PLOW_OPEN_DEG
            # 从坡上退下来时保持预抬，避免框落回 92 度勾住紫边
            if self.phase == "RAMP_PUSH" or (
                self.plow_prelifted and self.phase in ("APPROACH_ZONE", "DETOUR_BACK", "RETRY_BACK")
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
        eff_cam = (CAM_DOWN_DEG if self.state == "GRAB" else CAM_UP_DEG) if cam is None else int(cam)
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
        if self.state != "GRAB":
            self._track_home_zone()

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
        return replace(
            cmd, target_yaw_deg=wrap_yaw_deg(goal + math.copysign(TURN_REARM_NUDGE_DEG, err))
        )

    # ------------------------------------------------------------------
    # 己方安全区跟踪：只看到半个舱时，用最近看清的方位判断是左舱还是右舱
    # ------------------------------------------------------------------
    def _track_home_zone(self) -> None:
        zones = [d for d in self.dets if int(d["cid"]) == self.home_cid]
        if not zones:
            return
        if any(int(z["y2"]) >= CLOSE_ZONE_Y2 for z in zones):
            self.close_zone_t = self.now
        if self.now - self.yaw_jump_t < 0.20:
            return    # 正在快转，航向与画面对不齐，既不更新也不推断
        ref_x = None
        if self.zone_ref is not None and self.now - self.zone_ref[0] <= ZONE_REF_MAX_AGE_S:
            offset = wrap_yaw_deg(self.yaw - self.zone_ref[1])
            if abs(offset) < 60.0:
                ref_x = 640.0 + FOCAL_PX * math.tan(math.radians(offset))
        self.dets = [
            (resolve_partial_zone(d, ref_x) or d)
            if int(d["cid"]) == self.home_cid and zone_is_partial(d) else d
            for d in self.dets
        ]
        best = max(
            (d for d in self.dets if int(d["cid"]) == self.home_cid),
            key=lambda d: int(d["x2"]) - int(d["x1"]),
        )
        center = self._zone_center_x(best)
        if center is not None:
            bearing = wrap_yaw_deg(self.yaw - math.degrees(math.atan((center - 640.0) / FOCAL_PX)))
            self.zone_ref = (self.now, bearing)

    @staticmethod
    def _zone_center_x(zone: dict) -> float | None:
        """完整安全区的中心横坐标；一侧被画面切掉时由另一侧推算，看不清时返回 None。"""
        x1, x2 = float(zone["x1"]), float(zone["x2"])
        if zone.get("half") is not None:
            return 0.5 * (x1 + x2)
        if zone_is_partial(zone) or int(zone["y2"]) >= 700:
            return None
        cut_left, cut_right, full_w = x1 <= 4.0, x2 >= 1276.0, zone_full_width(zone)
        if not cut_left and not cut_right:
            return 0.5 * (x1 + x2)
        if cut_left == cut_right or x2 - x1 < 0.60 * full_w:
            return None
        return x2 - 0.5 * full_w if cut_left else x1 + 0.5 * full_w

    def _zone_aim_x(self, zone: dict) -> float:
        """目标舱中心；只看到半个舱又分不清左右时，先对着看到的部分靠近，不按左右舱比例瞄准。"""
        if zone.get("half") is None and zone_is_partial(zone):
            return 0.5 * (float(zone["x1"]) + float(zone["x2"]))
        return compute_safe_zone_aim_x(zone, self.carrying_cid or CID_ORDINARY)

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
        self, aim_yaw: float, pile_x: float, pile_y2: int, *, allow_soft: bool = False, active: bool = False
    ) -> bool:
        if self.opponent_ahead:
            return True
        nom_home = compute_home_zone_yaw(self.mcu_zone, self.alliance)
        if allow_soft and self._far_home_background(pile_y2, active=active):
            return any(
                int(d["cid"]) == self.opponent_cid
                and max(240, pile_y2 - 240) <= int(d["y2"]) <= pile_y2 + 60
                and abs(_cx(d) - pile_x) < 220.0
                for d in self.dets
            )
        # Never ram toward near home zone or any opponent zone
        if abs(wrap_yaw_deg(aim_yaw - nom_home)) < 22.0:
            return True
        return any(
            int(d["cid"]) in ZONE_CIDS
            and max(240, pile_y2 - 240) <= int(d["y2"]) <= pile_y2 + 60
            and abs(_cx(d) - pile_x) < 220.0
            for d in self.dets
        )

    def _is_isolated_single(self, target: dict) -> bool:
        return not any(
            o is not target
            and int(o["cid"]) in ITEM_CIDS
            and bbox_center_distance(target, o) <= 170.0
            and abs(int(o["y2"]) - int(target["y2"])) <= 95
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
        """交替朝场地远端和己方一侧挪一小段，换个视角；forced 时途中不重新锁定目标。"""
        self.relocate_forced = forced
        home = compute_home_zone_yaw(self.mcu_zone, self.alliance)
        self.heading = wrap_yaw_deg(home + (180.0 if self.relocate_count % 2 == 0 else 0.0))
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
        return self._cmd(pwm=DRIVE_PWM, yaw=self.heading)

    def _step_scan(self) -> ControlCommand:
        if self.relocate_forced and self.phase in ("MOVE_TURN", "MOVE"):
            return self._step_relocate()
        # Finish any intentional turn-away sweep before re-triggering RAM/APPROACH on the same angle
        if self.phase == "TURN" and self.reason == "target_near_blue":
            if not self.expired and abs(wrap_yaw_deg(self.heading - self.yaw)) > TURN_TOL_DEG:
                return self._cmd(yaw=self.heading, turn=True)
            return self._enter("SCAN", "LOOK", "scan_settle", 0.12)

        need_green = self.delivered_ordinary < 1
        goal = choose_target(self.dets, need_green, skip=self._is_avoided)
        pile = detect_ram_cluster(self.cv_blobs) if self.needs_pile_blobs else None
        # Rule: whenever a big pile is present in OpenCV view, DO NOT grab — KEEP RAMMING until scattered!
        if pile is not None:
            err = pile[0] - 640.0
            aim = wrap_yaw_deg(self.yaw + (_aim_turn_delta(err) if abs(err) > 40.0 else 0.0))
            blocked = (
                self.ram_block is not None
                and self.now < self.ram_block[0]
                and abs(wrap_yaw_deg(aim - self.ram_block[1])) <= RAM_BLOCK_DEG
            )
            if not blocked and not self._ram_unsafe(aim, pile[0], pile[1], allow_soft=True):
                self.heading = aim
                self.last_pile = pile
                self.last_seen_t = self.now
                self.is_mid_ram = self.opening_done
                self.soft_ram = self._ram_unsafe(aim, pile[0], pile[1], allow_soft=False)
                return self._enter(
                    "RAM", "AIM", "pile_detected", 0.95, yaw=aim, turn=abs(err) > 40.0
                )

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
            self.fruitless_sweeps += 1
            if self.fruitless_sweeps > SWEEPS_BEFORE_MOVE:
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
        pile = detect_ram_cluster(self.cv_blobs)
        charge_pwm = SOFT_RAM_PWM if self.soft_ram else (MID_RAM_PWM if self.is_mid_ram else RAM_PWM)
        charge_through_s = SOFT_RAM_S if self.soft_ram else (MID_RAM_CHARGE_S if self.is_mid_ram else RAM_CHARGE_S)
        max_dur = 1.35 if self.soft_ram else (1.50 if self.is_mid_ram else 1.95)

        if self.phase == "AIM":
            if self.expired:
                self.opening_done = True
                return self._rescan("ram_aim_timeout")
            if pile is not None and self._ram_unsafe(self.heading, pile[0], pile[1], allow_soft=True, active=True):
                return self._abort_ram_near_zone()
            if abs(wrap_yaw_deg(self.heading - self.yaw)) > TURN_TOL_DEG:
                return self._cmd(yaw=self.heading, turn=True)
            if pile is None or self.now < self.t0 + 0.30:
                return self._cmd()
            self.ram_through_t = None
            self.opening_done = True
            self.last_pile = pile
            self.last_seen_t = self.now
            self.soft_ram = self._ram_unsafe(self.heading, pile[0], pile[1], allow_soft=False, active=True)
            charge_pwm = SOFT_RAM_PWM if self.soft_ram else (MID_RAM_PWM if self.is_mid_ram else RAM_PWM)
            max_dur = 1.35 if self.soft_ram else (1.50 if self.is_mid_ram else 1.95)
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
                    self.soft_ram |= self._ram_unsafe(self.heading, pile[0], pile[1], allow_soft=False, active=True)
                    charge_through_s = SOFT_RAM_S if self.soft_ram else (MID_RAM_CHARGE_S if self.is_mid_ram else RAM_CHARGE_S)
                    if pile[1] >= 460 or self.soft_ram:
                        self.ram_through_t = self.now + charge_through_s
                    if self.ram_through_t is not None:
                        self.deadline = min(self.t0 + max_dur, self.ram_through_t)
                    else:
                        self.deadline = self.t0 + max_dur
                else:
                    self.deadline = min(self.deadline or (self.t0 + max_dur), self.last_seen_t + 0.25)

            ref_pile = pile if pile is not None else self.last_pile
            if any(
                self._ram_unsafe(y, ref_pile[0], ref_pile[1], allow_soft=True, active=True)
                for y in (self.yaw, self.heading)
            ):
                return self._abort_ram_near_zone()
            if self.deadline is not None and self.now < self.deadline:
                charge_pwm = SOFT_RAM_PWM if self.soft_ram else (MID_RAM_PWM if self.is_mid_ram else RAM_PWM)
                return self._cmd(pwm=charge_pwm, yaw=self.heading)
            if self.ram_through_t is None or self.ram_through_t > (self.deadline or 0.0):
                return self._rescan("ram_pile_lost")
            # Count ONLY completed push-through rams (never 40ms aborted guards!)
            self.ram_count += 1
            self.fruitless_sweeps = 0
            return self._enter("RAM", "BRAKE", "ram_charge_done", 0.15)

        if self.phase == "BRAKE":
            if not self.expired:
                return self._cmd()
            self.heading = self.yaw
            return self._enter("RAM", "BACK", "ram_back", 0.80, pwm=-10500, yaw=self.heading)

        # RAM:BACK
        if self.expired:
            return self._rescan("ram_done")
        return self._cmd(pwm=-10500, yaw=self.heading)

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
            return self._rescan("opponent_zone")
        if self.now >= self.t0 + 4.0:
            if self.target is not None and int(self.target["y2"]) >= 400:
                return self._start_recover("approach_timeout")
            return self._rescan("approach_timeout")

        need_green = self.delivered_ordinary < 1
        d = choose_target(self.dets, need_green, self.target, skip=self._is_avoided)
        if d is None:
            if self.target is not None and _near_blue_corridor(self.target, self.dets):
                return self._turn_away_rescan("target_near_blue", 35.0)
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
            for d in self.dets
            if int(d["cid"]) in ITEM_CIDS and in_gray_pocket(d, closed=closed)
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
            self.close_backoff_done = False
            return self._enter("GRAB", "CHECK", "item_in_box", 1.10)

        # GRAB:CHECK (plow closed at 92 deg, require 2 consecutive fresh frames with same legal cargo)
        if cargo is not None and cargo == self.grab_prev_cargo:
            self.illegal_streak = 0
            self.carrying_cid = cargo
            self.carrying_cids = tuple(sorted(set(inside)))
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
        """Immediately update home_zone_yaw when own safe zone appears (even at FOV edges)
        while clamping to +-28 deg around nominal axis so corner departure zones never pull us."""
        nom_home = compute_home_zone_yaw(self.mcu_zone, self.alliance)
        cx_err = self._zone_aim_x(zone) - 640.0
        est_yaw = wrap_yaw_deg(self.yaw + _aim_turn_delta(cx_err))
        if abs(wrap_yaw_deg(est_yaw - nom_home)) > HOME_YAW_CLAMP_DEG + 12.0:
            return
        if abs(cx_err) > 150.0 or int(zone["x1"]) <= 40 or int(zone["x2"]) >= 1240:
            offset = max(-HOME_YAW_CLAMP_DEG, min(HOME_YAW_CLAMP_DEG, wrap_yaw_deg(est_yaw - nom_home)))
            new_yaw = wrap_yaw_deg(nom_home + offset)
            if abs(wrap_yaw_deg(new_yaw - self.home_zone_yaw)) > hold_deg:
                self.home_zone_yaw = new_yaw

    def _start_deliver(self, reason: str, *, aim_override: float | None = None) -> ControlCommand:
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
        self.axis_rounds = 0
        self.no_zone_since = None
        self.zone_scan_leg = 0
        self.zone_scan_t0 = None
        self.last_zone_box = None
        self.last_zone_seen_t = None
        self.zone_jump_since = None
        self.deliver_hazard_hits = 0
        self._reset_drop_check()
        return self._enter(
            "DELIVER", "TURN_HOME", reason, 3.0, yaw=self.home_zone_yaw, turn=True
        )

    def _handle_deliver_retry(self, reason: str, *, detour: bool = False) -> ControlCommand:
        """Retry delivery or detour; if retries exhausted, ALWAYS recover via RECOVER (never STOPPED)."""
        if detour:
            self.deliver_detours += 1
        else:
            self.deliver_retries += 1
        if self.deliver_retries > 2 or self.deliver_detours > 3:
            return self._start_recover(f"deliver_exhausted_{reason}", turn_away=True)
        self.heading = self.yaw
        if detour:
            return self._enter("DELIVER", "DETOUR_BACK", reason, 0.40, pwm=RETREAT_PWM, yaw=self.heading)
        return self._enter("DELIVER", "RETRY_BACK", reason, 0.60, pwm=RETREAT_PWM, yaw=self.heading)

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
        self.carrying_cid = None
        self.carrying_cids = ()
        if not self.drop_verified or cid is None:
            return self._rescan("drop_unverified")
        self.completed_cycles[cid] = self.completed_cycles.get(cid, 0) + 1
        # 只有绿块本身被看到落在左舱才计数；同车黑块被确认不能代替绿块
        if CID_ORDINARY in self.verified_cids:
            self.delivered_ordinary += 1
        return self._rescan(reason)

    def _step_deliver(self) -> ControlCommand:
        # --- Detour / Retry sub-phases ---
        if self.phase == "DETOUR_BACK":
            if not self.expired:
                return self._cmd(pwm=RETREAT_PWM, yaw=self.heading)
            self.heading = wrap_yaw_deg(self.yaw + 45.0)
            return self._enter("DELIVER", "DETOUR_TURN", "detour_turn", 1.0, yaw=self.heading, turn=True)

        if self.phase == "DETOUR_TURN":
            if self.expired:
                return self._start_deliver("detour_resume")
            if abs(wrap_yaw_deg(self.heading - self.yaw)) > TURN_TOL_DEG:
                return self._cmd(yaw=self.heading, turn=True)
            self.heading = wrap_yaw_deg(self.yaw + LEFT_BIAS_DEG)
            return self._enter("DELIVER", "DETOUR_SIDE", "detour_drive", 0.65, pwm=DRIVE_PWM, yaw=self.heading)

        if self.phase == "DETOUR_SIDE":
            if self.expired or self.opponent_ahead or _hazard_blocks_delivery(self.dets):
                return self._start_deliver("detour_done")
            return self._cmd(pwm=DRIVE_PWM, yaw=self.heading)

        if self.phase == "RETRY_BACK":
            if self.expired:
                return self._start_deliver("zone_retry")
            return self._cmd(pwm=RETREAT_PWM, yaw=self.heading)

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
                    elif self.now - self.zone_scan_t0 >= 1.1:
                        self.zone_scan_leg += 1
                        self.zone_scan_t0 = self.now
                    if self.zone_scan_leg >= 2:
                        return self._handle_deliver_retry("zone_not_found", detour=False)
                    scan_offset = 32.0 if self.zone_scan_leg == 0 else -32.0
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

            axis_yaw = self._axis_heading(aim_x, zone_y2)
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
                if best.get("half") is None and zone_is_partial(best) and self.deliver_retries < 2:
                    # 分不清看到的是哪个舱，退回去看全再推，避免送错舱
                    return self._handle_deliver_retry("zone_half_unknown", detour=False)
                off_axis = abs(self._off_axis_deg(self.yaw))
                if off_axis > COMMIT_MAX_OFF_DEG and self.deliver_retries < 2:
                    return self._handle_deliver_retry("oblique_entry", detour=False)
                is_rolling = (
                    self.fwd_t0 is not None and (self.now - self.fwd_t0) >= ROLL_CONTINUOUS_MIN_S
                )
                is_cas = self.carrying_cid == CID_CASUALTY
                if is_cas:
                    self.active_ramp_push_s = CASUALTY_RAMP_ROLL_S if is_rolling else CASUALTY_RAMP_STAND_S
                    ramp_pwm = CASUALTY_RAMP_PWM
                else:
                    self.active_ramp_push_s = RAMP_ROLL_S if is_rolling else RAMP_STAND_S
                    ramp_pwm = RAMP_PWM
                self.commit_yaw = cmd_yaw
                self.ramp_entry_zone = dict(best)
                if best.get("half") is not None:   # 到坡沿的判断只和真正看到的宽度比较
                    self.ramp_entry_zone["x1"], self.ramp_entry_zone["x2"] = best["visible_x"]
                self.plow_prelifted = True
                # 刚转完向时车轮要过一会儿才有输出，站立推坡等看到输出再计时
                wait_output = (
                    not is_rolling and self.wheel_pwm is not None and zone_y2 <= RAMP_WAIT_MAX_Y2
                )
                self.push_t0 = None if wait_output else self.now
                return self._enter(
                    "DELIVER",
                    "RAMP_PUSH",
                    "ramp_rolling" if is_rolling else "ramp_standing",
                    self.active_ramp_push_s + (RAMP_OUTPUT_WAIT_S if wait_output else 0.0),
                    pwm=ramp_pwm,
                    yaw=self.commit_yaw,
                )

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

            if self.push_t0 is None:
                driving = (
                    self.wheel_pwm is not None and min(self.wheel_pwm) > 0
                    and self.wheel_t is not None and self.wheel_t > self.t0
                )
                if driving or self.now - self.t0 >= RAMP_OUTPUT_WAIT_S:
                    self.push_t0 = min(self.now, self.t0 + RAMP_OUTPUT_WAIT_S)
                    self.deadline = self.push_t0 + self.active_ramp_push_s
            rim_hit = (
                self.push_t0 is not None
                and self.push_t0 + RAMP_MIN_STOP_S <= self.frame_t <= self.now
                and self.ramp_entry_zone is not None
                and reached_zone_rim(self.dets, self.home_cid, self.ramp_entry_zone)
            )
            if self.expired or rim_hit:
                self.retreat_yaw = self.yaw
                return self._enter(
                    "DELIVER",
                    "UNLOAD",
                    "reached_rim" if rim_hit else "ramp_push_done",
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
            if not self.drop_verified and any(int(d["cid"]) == self.home_cid for d in self.dets):
                return self._enter("DELIVER", "VERIFY", "drop_recheck", VERIFY_HOLD_S)
            return self._start_uturn("retreat_done")

        # --- VERIFY（没确认时停车再看一眼：倒车末段才看得全安全区，边走边看常常只有一两帧）---
        if self.phase == "VERIFY":
            self._check_drop_verification()
            if self.drop_verified or self.expired:
                return self._start_uturn("verify_done")
            return self._cmd()

        # --- UTURN (turn 180 deg back to arena center) ---
        if self.now - self.t0 <= 0.18 and abs(wrap_yaw_deg(self.yaw - self.retreat_yaw)) <= TURN_TOL_DEG:
            self._check_drop_verification()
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

    def _start_recover(self, reason: str, *, turn_away: bool | None = None) -> ControlCommand:
        self.heading = self.yaw
        self.carrying_cid = None
        self.carrying_cids = ()
        if reason == "illegal_load":
            self.illegal_streak += 1
        if turn_away is None:
            turn_away = reason.startswith("blue") or reason in ("illegal_load",)
        self.recover_turn_away = bool(turn_away)
        return self._enter(
            "RECOVER", "BACK", reason, RECOVER_BACK_S, pwm=RETREAT_PWM, yaw=self.heading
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
                "RECOVER", "BACK", "prop_cleared", RECOVER_BACK_S, pwm=RETREAT_PWM, yaw=self.heading
            )
        if self.phase == "BACK":
            if not self.expired:
                return self._cmd(pwm=RETREAT_PWM, yaw=self.heading)
            if not self.recover_turn_away and not self.opponent_ahead:
                goal = choose_target(self.dets, self.delivered_ordinary < 1, skip=self._is_avoided)
                if goal is not None:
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
            "active_ramp_push_s": self.active_ramp_push_s,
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
