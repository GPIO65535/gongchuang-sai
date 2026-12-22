"""Self-contained 5-state Stage-2 FSM controller for gray-plow competition robot.

Direct FSM ownership (ZERO DeliverStepController / PickupStepController wrapper layers):
  SCAN -> RAM -> APPROACH -> GRAB(SETTLE/PUSH/CHECK)
       -> DELIVER(TURN_HOME/APPROACH_ZONE/RAMP_PUSH/UNLOAD/RETREAT/UTURN)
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
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import json
import math
from pathlib import Path
from typing import Any

from .uart_mcu import (
    CTRL_MODE_DRIVE_YAW,
    CTRL_MODE_SERVO_ONLY,
    CTRL_MODE_STOP,
    CTRL_MODE_TURN_YAW,
    SERVO_KEEP,
    wrap_yaw_deg,
)
from .vision_pipeline import (
    CID_BLUE_ZONE,
    CID_CASUALTY,
    CID_CORE,
    CID_HAZARD,
    CID_ORDINARY,
    CID_RED_ZONE,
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
PILE_AREA_PX = 12500          # Pure OpenCV pile region threshold (validated by perspective ratio)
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

CAM_DOWN_Y2 = 500
RAMP_PRELIFT_Y2 = 445
RAMP_COMMIT_Y2 = 480
RAMP_COMMIT_MIN_W = 280
RAMP_ROLL_S = 0.39            # Rolling push onto 20mm ramp for green/black supplies
RAMP_STAND_S = 0.52           # Standing push compensating 160ms accel ramp for supplies
CASUALTY_RAMP_ROLL_S = 0.36   # Gentler rolling push for orange casualty
CASUALTY_RAMP_STAND_S = 0.48  # Gentler standing push for orange casualty
RAMP_MIN_STOP_S = 0.34        # Lower bound for reached_rim early stop
ROLL_CONTINUOUS_MIN_S = 0.25  # Continuous forward drive threshold to count as rolling

UNLOAD_OPEN_S = 0.28
RETREAT_STRAIGHT_S = 1.05
RECOVER_BACK_S = 0.70
PROP_PUSH_S = 0.26            # Brief plow-down prop to lift genuinely wedged chassis
PROP_BACK_S = 0.24            # Reverse kick while propped before snapping plow back to 63 deg
STUCK_TURN_STALL_S = 2.20     # ONLY trigger prop if TURN_YAW is genuinely motionless (<3 deg) for >=2.2s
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
    """Return True if a light-blue hazard sits in front delivery path (ignoring blue safe zone)."""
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
            float(bz["x1"]) <= hx <= float(bz["x2"]) and float(bz["y1"]) <= hy <= float(bz["y2"])
            for bz in blue_zones
        )
        if not inside_blue_zone:
            return True
    return False


def choose_target(
    dets: list[dict], need_first_green: bool, current: dict | None = None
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


def detect_ram_cluster(
    dets: list[dict],
    cv_blobs: list[dict],
    *,
    allow_yolo_opening_fallback: bool = False,
) -> tuple[float, int] | None:
    """Pure OpenCV connected-region pile trigger (NO mid-game YOLO box counting).

    Uses `detect_pile_blobs_cv` visual area/width so:
      - Dense 4~6 block clumps ALWAYS ram even if YOLO merges them into 2 boxes.
      - Last 2 loose blocks NEVER trigger a full-power ram that blasts them out of bounds.
    An opening-only 3+ YOLO fallback is kept solely when no CV blob was computed yet.
    """
    top_blob = max(cv_blobs, key=lambda b: (float(b.get("pile_score", 0.0)), int(b["area"])), default=None)
    if top_blob is not None and int(top_blob["area"]) >= PILE_AREA_PX:
        return float(top_blob["cx"]), int(top_blob.get("y2", 360))

    if not allow_yolo_opening_fallback:
        return None

    items = [d for d in dets if int(d["cid"]) in ITEM_CIDS and not _in_any_zone(d, dets)]
    if len(items) < 3:
        return None
    best_group: list[dict] | None = None
    for anchor in items:
        group = [g for g in items if bbox_center_distance(anchor, g) <= 160.0]
        if len(group) >= 3 and any(
            int(g["cid"]) in (CID_ORDINARY, CID_CORE, CID_CASUALTY) for g in group
        ):
            if best_group is None or len(group) > len(best_group):
                best_group = group
    if best_group is None:
        return None
    avg_cx = sum(_cx(g) for g in best_group) / float(len(best_group))
    max_y2 = max(int(g["y2"]) for g in best_group)
    return avg_cx, max_y2


class Stage2Controller:
    """Unified 5-state Stage-2 competition controller owning SCAN/RAM/APPROACH/GRAB/DELIVER/RECOVER."""

    version = "stage2-v2-clean"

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

        # Direct DELIVER state (no external DeliverStepController!)
        self.home_zone_yaw = 0.0
        self.commit_yaw = 0.0
        self.retreat_yaw = 0.0
        self.uturn_yaw = 0.0
        self.plow_prelifted = False
        self.near_zone_slow = False
        self.zone_aim_yaw: float | None = None
        self.zone_aim_t0 = 0.0
        self.zone_aim_rounds = 0
        self.no_zone_since: float | None = None
        self.zone_scan_leg = 0
        self.zone_scan_t0: float | None = None
        self.last_zone_box: dict | None = None
        self.last_zone_seen_t: float | None = None
        self.zone_jump_since: float | None = None
        self.active_ramp_push_s = RAMP_STAND_S
        self.ramp_entry_zone: dict | None = None
        self.deliver_retries = 0
        self.deliver_detours = 0
        self.deliver_hazard_hits = 0
        self.slot_hits = 0
        self.drop_verified = False

        # RECOVER & stuck-prop state
        self.recover_turn_away = False
        self.recover_turn_sign = 1.0
        self.roll_deg = 0.0
        self.pitch_deg = 0.0
        self._tilt_stuck_since: float | None = None
        self._turn_stall_ref: tuple[float, float] | None = None
        self._last_prop_t = -1e9
        self.prop_count = 0
        self.is_mid_ram = False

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
            if self.phase in ("UNLOAD", "RETREAT", "UTURN"):
                return PLOW_OPEN_DEG
            if self.phase == "RAMP_PUSH" or (self.phase == "APPROACH_ZONE" and self.plow_prelifted):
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
        """Explicit terminal stop (used ONLY for 180s match_time_up, user E-STOP, or fatal HW fault)."""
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
    ) -> ControlCommand:
        self.now = float(now)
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
        if mcu_fault or serial_err or cam_err:
            return self.stop(self.now, self.yaw, "hardware_fault")
        if mcu_state not in ("ARRIVED_STOP", "STAGE2_PILOT"):
            return self.stop(self.now, self.yaw, "mcu_state_invalid")

        self.expired = self.deadline is not None and self.now >= self.deadline

        stuck_reason = self._check_chassis_stuck()
        if stuck_reason is not None:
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
        self.last_cmd = cmd
        if cmd.mode == CTRL_MODE_DRIVE_YAW and cmd.speed_pwm > 0:
            if self.fwd_t0 is None:
                self.fwd_t0 = self.now
        else:
            self.fwd_t0 = None
        self._flush_log(cmd)
        return cmd

    def _check_chassis_stuck(self) -> str | None:
        """ONLY trigger ground-prop when the robot has genuinely stopped moving for >=2.2s.

        (Absolute IMU pitch/roll is intentionally NOT used because static mounting offset
        reaches -10..-15 deg on flat ground.)
        """
        if (self.now - self._last_prop_t) < PROP_COOLDOWN_S:
            self._turn_stall_ref = None
            return None
        if self.state == "RECOVER" and self.phase in ("PROP_PUSH", "PROP_BACK"):
            return None
        if self.state == "GRAB":
            self._turn_stall_ref = None
            return None

        # True long-duration turn stall: commanded turn >=25 deg away, yaw moved <3 deg over >=2.2s
        if (
            self.last_cmd.mode == CTRL_MODE_TURN_YAW
            and abs(wrap_yaw_deg(self.last_cmd.target_yaw_deg - self.yaw)) >= 25.0
        ):
            if self._turn_stall_ref is None:
                self._turn_stall_ref = (self.now, self.yaw)
            else:
                ref_t, ref_yaw = self._turn_stall_ref
                if abs(wrap_yaw_deg(self.yaw - ref_yaw)) >= 3.0:
                    self._turn_stall_ref = (self.now, self.yaw)
                elif (self.now - ref_t) >= STUCK_TURN_STALL_S:
                    self._turn_stall_ref = None
                    return "stuck_turn_stall"
        else:
            self._turn_stall_ref = None
        return None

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

    def _step_scan(self) -> ControlCommand:
        # Finish any intentional turn-away sweep before re-triggering RAM/APPROACH on the same angle
        if self.phase == "TURN" and self.reason in ("ram_zone_guard", "target_near_blue"):
            if not self.expired and abs(wrap_yaw_deg(self.heading - self.yaw)) > TURN_TOL_DEG:
                return self._cmd(yaw=self.heading, turn=True)
            return self._enter("SCAN", "LOOK", "scan_settle", 0.12)

        need_green = self.delivered_ordinary < 1
        goal = choose_target(self.dets, need_green)
        pile = (
            detect_ram_cluster(
                self.dets,
                self.cv_blobs,
                allow_yolo_opening_fallback=not self.opening_done,
            )
            if self.needs_pile_blobs
            else None
        )
        # Rule: whenever a big pile is present in OpenCV view, DO NOT grab — KEEP RAMMING until scattered!
        if pile is not None:
            err = pile[0] - 640.0
            aim = wrap_yaw_deg(self.yaw + (_aim_turn_delta(err) if abs(err) > 40.0 else 0.0))
            if not self._ram_unsafe(aim, pile[0], pile[1], allow_soft=True):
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

        if self.phase == "TURN" and (
            self.expired or abs(wrap_yaw_deg(self.heading - self.yaw)) <= TURN_TOL_DEG
        ):
            return self._enter("SCAN", "LOOK", "scan_settle", 0.12)
        if self.phase == "LOOK" and not self.expired:
            return self._cmd()
        if self.deadline is None or self.expired:
            self.heading = wrap_yaw_deg(self.yaw + 30.0)
            return self._enter("SCAN", "TURN", "search_sweep", 0.95, yaw=self.heading, turn=True)
        return self._cmd(yaw=self.heading, turn=True)

    # ------------------------------------------------------------------
    # State 2: RAM (opening scatter & mid-game mixed/double-orange break)
    # ------------------------------------------------------------------
    def _step_ram(self) -> ControlCommand:
        pile = detect_ram_cluster(
            self.dets,
            self.cv_blobs,
            allow_yolo_opening_fallback=not self.opening_done,
        )
        charge_pwm = SOFT_RAM_PWM if self.soft_ram else (MID_RAM_PWM if self.is_mid_ram else RAM_PWM)
        charge_through_s = SOFT_RAM_S if self.soft_ram else (MID_RAM_CHARGE_S if self.is_mid_ram else RAM_CHARGE_S)
        max_dur = 1.35 if self.soft_ram else (1.50 if self.is_mid_ram else 1.95)

        if self.phase == "AIM":
            if self.expired:
                self.opening_done = True
                return self._rescan("ram_aim_timeout")
            if pile is not None and self._ram_unsafe(self.heading, pile[0], pile[1], allow_soft=True, active=True):
                self.opening_done = True
                return self._turn_away_rescan("ram_zone_guard", 45.0)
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
                return self._turn_away_rescan("ram_zone_guard", 45.0)
            if self.deadline is not None and self.now < self.deadline:
                charge_pwm = SOFT_RAM_PWM if self.soft_ram else (MID_RAM_PWM if self.is_mid_ram else RAM_PWM)
                return self._cmd(pwm=charge_pwm, yaw=self.heading)
            if self.ram_through_t is None or self.ram_through_t > (self.deadline or 0.0):
                return self._rescan("ram_pile_lost")
            # Count ONLY completed push-through rams (never 40ms aborted guards!)
            self.ram_count += 1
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
        d = choose_target(self.dets, need_green, self.target)
        if d is None:
            if self.target is not None and _near_blue_corridor(self.target, self.dets):
                return self._turn_away_rescan("target_near_blue", 35.0)
            if self.now >= self.last_seen_t + 0.15:
                return self._rescan("target_lost")
            if (self.target is not None and int(self.target["y2"]) >= 460) or any(
                int(b["cid"]) == CID_HAZARD for b in self.dets
            ):
                return self._cmd()
            return self.last_cmd

        self.target = d
        self.last_seen_t = self.now
        err = _cx(d) - 640.0
        if int(d["y2"]) >= CAM_DOWN_Y2 and abs(err) <= 140.0:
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
            return self._enter("GRAB", "CHECK", "item_in_box", 1.10)

        # GRAB:CHECK (plow closed at 92 deg, require 2 consecutive fresh frames with same legal cargo)
        if cargo is not None and cargo == self.grab_prev_cargo:
            self.carrying_cid = cargo
            self.carrying_cids = tuple(sorted(set(inside)))
            return self._start_deliver("carry_confirmed")
        self.grab_prev_cargo = cargo
        return self._cmd()

    # ------------------------------------------------------------------
    # State 5: DELIVER (Direct ownership — NO DeliverStepController!)
    #   TURN_HOME -> APPROACH_ZONE -> RAMP_PUSH -> UNLOAD -> RETREAT -> UTURN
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

    def _update_home_zone_yaw_from_sight(self, zone: dict) -> None:
        """Immediately update home_zone_yaw when own safe zone appears (even at FOV edges)
        while clamping to +-28 deg around nominal axis so corner departure zones never pull us."""
        nom_home = compute_home_zone_yaw(self.mcu_zone, self.alliance)
        aim_x = compute_safe_zone_aim_x(zone, self.carrying_cid or CID_ORDINARY)
        cx_err = aim_x - 640.0
        est_yaw = wrap_yaw_deg(self.yaw + _aim_turn_delta(cx_err))
        if abs(wrap_yaw_deg(est_yaw - nom_home)) > HOME_YAW_CLAMP_DEG + 12.0:
            return
        if abs(cx_err) > 150.0 or int(zone["x1"]) <= 40 or int(zone["x2"]) >= 1240:
            offset = max(-HOME_YAW_CLAMP_DEG, min(HOME_YAW_CLAMP_DEG, wrap_yaw_deg(est_yaw - nom_home)))
            self.home_zone_yaw = wrap_yaw_deg(nom_home + offset)

    def _start_deliver(self, reason: str, *, aim_override: float | None = None) -> ControlCommand:
        nom_home = compute_home_zone_yaw(self.mcu_zone, self.alliance)
        if aim_override is not None and abs(wrap_yaw_deg(aim_override - nom_home)) <= HOME_YAW_CLAMP_DEG:
            self.home_zone_yaw = wrap_yaw_deg(aim_override)
        else:
            self.home_zone_yaw = nom_home
        self.plow_prelifted = False
        self.near_zone_slow = False
        self.zone_aim_yaw = None
        self.zone_aim_rounds = 0
        self.no_zone_since = None
        self.zone_scan_leg = 0
        self.zone_scan_t0 = None
        self.last_zone_box = None
        self.last_zone_seen_t = None
        self.zone_jump_since = None
        self.deliver_hazard_hits = 0
        self.slot_hits = 0
        self.drop_verified = False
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
            return self._enter("DELIVER", "DETOUR_BACK", reason, 0.40, pwm=-9500, yaw=self.heading)
        return self._enter("DELIVER", "RETRY_BACK", reason, 0.60, pwm=-9500, yaw=self.heading)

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
        cids_to_check = self.carrying_cids or ((self.carrying_cid,) if self.carrying_cid is not None else ())
        hit = any(item_in_target_bay(self.dets, self.home_cid, cid) for cid in cids_to_check)
        self.slot_hits = (self.slot_hits + 1) if hit else 0
        if self.slot_hits >= 2:
            self.drop_verified = True

    def _finish_delivery_cycle(self, reason: str) -> ControlCommand:
        cid = self.carrying_cid
        cids = self.carrying_cids or ((cid,) if cid is not None else ())
        self.carrying_cid = None
        self.carrying_cids = ()
        if not self.drop_verified or cid is None:
            return self._rescan("drop_unverified")
        self.completed_cycles[cid] = self.completed_cycles.get(cid, 0) + 1
        # Only count ordinary green if green was actually carried AND verified in left bay
        if CID_ORDINARY in cids:
            self.delivered_ordinary += 1
        return self._rescan(reason)

    def _step_deliver(self) -> ControlCommand:
        # --- Detour / Retry sub-phases ---
        if self.phase == "DETOUR_BACK":
            if not self.expired:
                return self._cmd(pwm=-9500, yaw=self.heading)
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
            return self._cmd(pwm=-9500, yaw=self.heading)

        # --- TURN_HOME ---
        if self.phase == "TURN_HOME":
            zones = [d for d in self.dets if int(d["cid"]) == self.home_cid]
            if zones:
                best_z = self._select_best_home_zone(zones)
                self._update_home_zone_yaw_from_sight(best_z)
            if self.expired or abs(wrap_yaw_deg(self.home_zone_yaw - self.yaw)) <= TURN_TOL_DEG:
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
                    aim_x = compute_safe_zone_aim_x(best, self.carrying_cid or CID_ORDINARY)
                    exit_px = 125.0 if int(best["y2"]) < RAMP_PRELIFT_Y2 else 85.0
                    aim_centered = abs(aim_x - 640.0) <= exit_px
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
                drive_pwm = NEAR_ZONE_PWM if self.near_zone_slow else APPROACH_ZONE_PWM
                return self._cmd(pwm=drive_pwm, yaw=wrap_yaw_deg(self.home_zone_yaw + LEFT_BIAS_DEG))

            aim_x = compute_safe_zone_aim_x(best, self.carrying_cid or CID_ORDINARY)
            cx_err = aim_x - 640.0
            zone_w = int(best["x2"]) - int(best["x1"])
            zone_y2 = int(best["y2"])
            cmd_yaw = _steer_heading(self.yaw, aim_x)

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
                return self._cmd(yaw=self.zone_aim_yaw, turn=True)

            # Ready to commit onto the 20mm purple ramp
            max_commit_err = min(155.0, max(110.0, 0.22 * zone_w))
            if zone_y2 >= RAMP_COMMIT_Y2 and zone_w >= RAMP_COMMIT_MIN_W and (
                abs(cx_err) <= max_commit_err or zone_y2 >= 550
            ):
                if abs(cx_err) > max_commit_err and zone_y2 < 620:
                    return self._handle_deliver_retry("ramp_recheck", detour=False)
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
                self.plow_prelifted = True
                return self._enter(
                    "DELIVER",
                    "RAMP_PUSH",
                    "ramp_rolling" if is_rolling else "ramp_standing",
                    self.active_ramp_push_s,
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

            elapsed = self.now - self.t0
            rim_hit = (
                elapsed >= RAMP_MIN_STOP_S
                and self.t0 + RAMP_MIN_STOP_S <= self.frame_t <= self.now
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
            self.last_frame_t = -1.0
            self.slot_hits = 0
            self.drop_verified = False
            return self._enter(
                "DELIVER",
                "RETREAT",
                "unload_opened",
                RETREAT_STRAIGHT_S,
                pwm=RETREAT_PWM,
                yaw=self.retreat_yaw,
            )

        # --- RETREAT (reverse >= -11000 PWM to clear 20mm purple rim + verify drop) ---
        if self.phase == "RETREAT":
            if self.frame_t >= self.t0 + 0.35:
                self._check_drop_verification()
            if not self.expired:
                return self._cmd(pwm=RETREAT_PWM, yaw=self.retreat_yaw)
            # If still pinned right on the purple rim after reversing, prop chassis up to break free!
            pinned_on_rim = any(
                int(d["cid"]) == self.home_cid and int(d["y2"]) >= 690 for d in self.dets
            )
            if pinned_on_rim and (self.now - self._last_prop_t) >= PROP_COOLDOWN_S:
                return self._start_prop_unstuck("pinned_on_rim_after_retreat")
            self.uturn_yaw = wrap_yaw_deg(self.retreat_yaw + 180.0)
            return self._enter(
                "DELIVER", "UTURN", "retreat_done", 2.5, yaw=self.uturn_yaw, turn=True
            )

        # --- UTURN (turn 180 deg back to arena center) ---
        if self.now - self.t0 <= 0.18 and abs(wrap_yaw_deg(self.yaw - self.retreat_yaw)) <= TURN_TOL_DEG:
            self._check_drop_verification()
        if abs(wrap_yaw_deg(self.uturn_yaw - self.yaw)) <= TURN_TOL_DEG:
            return self._finish_delivery_cycle("delivered")
        if self.expired:
            if abs(wrap_yaw_deg(self.uturn_yaw - self.yaw)) > 55.0 and (self.now - self._last_prop_t) >= PROP_COOLDOWN_S:
                return self._start_prop_unstuck("uturn_wedged")
            return self._finish_delivery_cycle("uturn_timeout")
        return self._cmd(yaw=self.uturn_yaw, turn=True)

    # ------------------------------------------------------------------
    # State 6 (Escape): RECOVER (universal unstick + brief plow ground-prop)
    # ------------------------------------------------------------------
    def _start_prop_unstuck(self, reason: str) -> ControlCommand:
        """Briefly press gray plow downward (108 deg) against floor to lift wedged chassis,
        kick backward, then snap open to 63 deg and turn away."""
        self._last_prop_t = self.now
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
                goal = choose_target(self.dets, self.delivered_ordinary < 1)
                if goal is not None:
                    return self._start_approach(goal)
            delta = 55.0 * self.recover_turn_sign
            self.recover_turn_sign = -self.recover_turn_sign
            self.heading = wrap_yaw_deg(self.yaw + delta)
            return self._enter("RECOVER", "TURN", "recover_turn", 1.1, yaw=self.heading, turn=True)

        if self.expired or abs(wrap_yaw_deg(self.heading - self.yaw)) <= TURN_TOL_DEG:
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
            "opening_done": self.opening_done,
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
                [int(d["cid"]), round(_cx(d)), int(d["y2"]), int(d["x2"]) - int(d["x1"])]
                for d in self.dets
            ],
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
