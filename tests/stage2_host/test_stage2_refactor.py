"""Comprehensive host unit & integration tests for the refactored pi_stage2 package."""

from __future__ import annotations

import json
from pathlib import Path
import struct
import time
import urllib.error
import urllib.request

import cv2
import numpy as np
import pytest

from pi_stage2.camera_hailo import (
    CameraHailoSource,
    DEFAULT_CLASSES,
    V4L2_BUFFER_COUNT,
    decode_hailo_nms,
    letterbox,
)
from pi_stage2.main import Stage2App
from pi_stage2.stage2_controller import (
    CAM_DOWN_DEG,
    CAM_UP_DEG,
    CASUALTY_RAMP_PWM,
    CASUALTY_RAMP_STAND_S,
    MID_RAM_PWM,
    PLOW_CLOSE_DEG,
    PLOW_CRUISE_DEG,
    PLOW_OPEN_DEG,
    PLOW_PRELIFT_DEG,
    PLOW_PROP_DEG,
    PROP_BACK_PWM,
    RAMP_MIN_STOP_S,
    RAMP_PWM,
    RAMP_ROLL_S,
    RAMP_STAND_S,
    RAM_PWM,
    RETREAT_PWM,
    SOFT_RAM_PWM,
    SOFT_RAM_S,
    Stage2Controller,
    TURN_TOL_DEG,
    choose_target,
    detect_ram_cluster,
    legal_load,
)
from pi_stage2.uart_mcu import (
    CTRL_MODE_DRIVE_YAW,
    CTRL_MODE_SERVO_ONLY,
    CTRL_MODE_STOP,
    CTRL_MODE_TURN_YAW,
    MSG_TYPE_CTRL,
    MSG_TYPE_TURN,
    SERVO_KEEP,
    SYNC0,
    SYNC1,
    UartMcu,
    crc8_smbus,
    pack_ctrl_frame,
    pack_turn_frame,
)
from pi_stage2.vision_pipeline import (
    CID_BLUE_ZONE,
    CID_CASUALTY,
    CID_CORE,
    CID_HAZARD,
    CID_ORDINARY,
    CID_RED_ZONE,
    VisionPipeline,
    compute_home_zone_yaw,
    compute_safe_zone_aim_x,
    detect_safe_zones_geo,
    in_gray_pocket,
    item_in_target_bay,
    reclassify_zone_by_color,
)
from pi_stage2.web_server import WebServer


def _box(cid: int, x1: int, y1: int, x2: int, y2: int, score: float = 0.9, div_xy=None, source="yolo") -> dict:
    return {
        "cid": cid,
        "x1": x1,
        "y1": y1,
        "x2": x2,
        "y2": y2,
        "score": score,
        "source": source,
        "div_xy": div_xy,
    }


def _jump(ctrl: Stage2Controller, state: str, phase: str, t0: float, deadline: float) -> None:
    """直接把控制器放到指定阶段，并清掉上一步时间，避免被当成断帧。"""
    ctrl.state, ctrl.phase, ctrl.t0, ctrl.deadline = state, phase, t0, deadline
    ctrl._prev_step_t = None


def _make_zone_image(
    *,
    is_red: bool = True,
    draw_center_divider: bool = True,
    edge_shadow_x_frac: float | None = None,
) -> np.ndarray:
    """Create a synthetic 1280x720 white-floor image with a purple-rimmed safe zone."""
    img = np.full((720, 1280, 3), 235, dtype=np.uint8)
    zx1, zy1, zx2, zy2 = 340, 220, 940, 480
    # Purple border (BGR ~ (180, 40, 160) -> HSV H~145)
    cv2.rectangle(img, (zx1, zy1), (zx2, zy2), (185, 45, 165), -1)
    # Interior red or blue
    inner_color = (30, 30, 220) if is_red else (220, 165, 30)  # red vs cyan-blue (H~100)
    cv2.rectangle(img, (zx1 + 26, zy1 + 26), (zx2 - 26, zy2 - 26), inner_color, -1)
    if draw_center_divider:
        cx = (zx1 + zx2) // 2
        cv2.rectangle(img, (cx - 10, zy1 + 26), (cx + 10, zy2 - 26), (15, 15, 15), -1)
    if edge_shadow_x_frac is not None:
        sx = zx1 + int((zx2 - zx1) * edge_shadow_x_frac)
        cv2.rectangle(img, (sx - 16, zy1 + 26), (sx + 16, zy2 - 26), (10, 10, 10), -1)
    return img


# ----------------------------------------------------------------------
# 1. Camera & Hailo tests
# ----------------------------------------------------------------------
def test_camera_buffer_and_hailo_decode(tmp_path: Path):
    assert V4L2_BUFFER_COUNT == 2

    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    rgb, transform = letterbox(frame, 640, 640)
    assert rgb.shape == (640, 640, 3)
    assert rgb.dtype == np.uint8

    # Construct a Hailo NMS detection covering center box in letterbox coords:
    # 1280x720 scaled by 0.5 -> 640x360 with top=140, left=0.
    # Original x in [320, 960] -> xmin=0.25, xmax=0.75; y in [200, 500] -> (200*0.5+140)/640=0.375, (500*0.5+140)/640=0.609375
    per_class = [[] for _ in range(6)]
    per_class[CID_ORDINARY] = [
        [0.375, 0.25, 0.609375, 0.75, 0.88],
        [0.1, 0.1, 0.2, 0.2, 0.10],  # below item_conf
    ]
    dets = decode_hailo_nms(per_class, transform, item_conf=0.25, zone_conf=0.45)
    assert len(dets) == 1
    assert dets[0]["cid"] == CID_ORDINARY
    assert abs(dets[0]["x1"] - 320) <= 2
    assert abs(dets[0]["x2"] - 960) <= 2
    assert abs(dets[0]["y1"] - 200) <= 2
    assert abs(dets[0]["y2"] - 500) <= 2

    classes_file = tmp_path / "classes.txt"
    classes_file.write_text("\n".join(DEFAULT_CLASSES) + "\n", encoding="utf-8")
    src = CameraHailoSource(
        tmp_path / "dummy.hef",
        classes_file,
        infer_fn=lambda _rgb: per_class,
    )
    src.camera.publish_external_frame(frame, frame_t=10.5)
    res1 = src.next_inference()
    assert res1 is not None and res1.frame_t == 10.5 and len(res1.raw_dets) == 1
    # Same frame is not inferred twice
    assert src.next_inference() is None


# ----------------------------------------------------------------------
# 2. STM32 UART protocol & [S1] telemetry tests
# ----------------------------------------------------------------------
def test_uart_protocol_and_s1_parser(tmp_path: Path):
    pkt_turn = pack_turn_frame(seq=7, valid=True, turn_ready=True, width_px=240, ybot_px=470, cx_err_px=-35)
    assert len(pkt_turn) == 12
    assert pkt_turn[0] == SYNC0 and pkt_turn[1] == SYNC1
    assert pkt_turn[2] == MSG_TYPE_TURN
    assert pkt_turn[-1] == crc8_smbus(pkt_turn[2:11])
    t, seq, flags, w, yb, cx = struct.unpack("<BBBHHh", pkt_turn[2:11])
    assert (t, seq, flags, w, yb, cx) == (MSG_TYPE_TURN, 7, 3, 240, 470, -35)

    pkt_ctrl = pack_ctrl_frame(seq=9, mode=CTRL_MODE_DRIVE_YAW, speed_pwm=25000, target_yaw10=-455, plow_deg=75, cam_deg=105)
    assert len(pkt_ctrl) == 12
    assert pkt_ctrl[0] == SYNC0 and pkt_ctrl[1] == SYNC1
    assert pkt_ctrl[-1] == crc8_smbus(pkt_ctrl[2:11])
    t, seq, mode, spd, yaw10, plow, cam = struct.unpack("<BBBhhBB", pkt_ctrl[2:11])
    assert (t, seq, mode, spd, yaw10, plow, cam) == (MSG_TYPE_CTRL, 9, CTRL_MODE_DRIVE_YAW, 16800, -455, 75, 105)

    mcu = UartMcu(serial_spec="none", log_dir=tmp_path)
    snap = mcu.parse_line("[S1] t=1114 z=3 st=STAGE2_PILOT flt=0 ph=1 yaw10=163 tgt10=154 dps10=44 r10=1 p10=-7 L=6743 R=-4957 frm=100", now=4.9)
    assert snap.wheel_pwm == (6743, -4957) and snap.last_status_t == 4.9
    snap = mcu.parse_line("[S1] t=1234 z=3 st=ARRIVED_STOP flt=0 ph=2 yaw10=-125 tgt10=0 dps10=0 r10=0 p10=0 L=0 R=0 frm=99", now=5.0)
    assert snap is not None
    assert snap.state == "ARRIVED_STOP"
    assert snap.zone == 3
    assert snap.yaw_deg == pytest.approx(-12.5)

    # In ARRIVED_STOP, STOP with explicit servo angle auto-promotes to SERVO_ONLY
    sent = mcu.send_ctrl_frame(CTRL_MODE_STOP, 0, 0.0, plow_deg=PLOW_OPEN_DEG, cam_deg=CAM_DOWN_DEG)
    assert sent[4] == CTRL_MODE_SERVO_ONLY
    assert sent[9] == PLOW_OPEN_DEG and sent[10] == CAM_DOWN_DEG


# ----------------------------------------------------------------------
# 3. Vision pipeline: divider [0.35, 0.65], no low_cv black, left/right bays
# ----------------------------------------------------------------------
def test_divider_constrained_to_035_065_and_geo_fusion():
    # Case A: True center divider -> detected within [0.35, 0.65]
    img_center = _make_zone_image(is_red=True, draw_center_divider=True)
    geo = detect_safe_zones_geo(img_center)
    assert len(geo) == 1
    z = geo[0]
    assert z["cid"] == CID_RED_ZONE
    assert z["div_xy"] is not None
    zw = z["x2"] - z["x1"]
    frac = (z["div_xy"][0] - z["x1"]) / float(zw)
    assert 0.35 <= frac <= 0.65

    # Case B: NO center divider, dark shadow at 15% edge -> div_xy MUST stay None (never drift to rim!)
    img_edge = _make_zone_image(is_red=True, draw_center_divider=False, edge_shadow_x_frac=0.15)
    z_raw = _box(CID_RED_ZONE, 340, 220, 940, 480, div_xy=(400, 350))  # bad drifted div_xy injected
    z_fixed = reclassify_zone_by_color(img_edge, z_raw)
    assert z_fixed["div_xy"] is None

    # Case C: Blue safe zone geo detection
    img_blue = _make_zone_image(is_red=False, draw_center_divider=True)
    geo_b = detect_safe_zones_geo(img_blue)
    assert len(geo_b) == 1 and geo_b[0]["cid"] == CID_BLUE_ZONE
    assert geo_b[0]["div_xy"] is not None


def test_low_cam_disables_low_cv_black_shadow():
    # Dark shadow rectangle next to a green block on white floor at low-cam 160 deg
    img = np.full((720, 1280, 3), 235, dtype=np.uint8)
    cv2.rectangle(img, (500, 300), (660, 460), (40, 210, 40), -1)  # green block
    cv2.rectangle(img, (660, 310), (760, 460), (20, 20, 20), -1)   # dark cast shadow!
    raw_dets = [_box(CID_ORDINARY, 500, 300, 660, 460, 0.92)]

    vp = VisionPipeline()
    vf = vp.process(img, raw_dets, frame_id=1, frame_t=1.0, low_cam=True, plow_closed=True)
    cids = [d["cid"] for d in vf.dets]
    assert cids == [CID_ORDINARY]  # ZERO synthetic low_cv black detections!
    assert in_gray_pocket(vf.dets[0], closed=True)


def test_field_map_left_supply_right_casualty_for_red_and_blue():
    # Heading mapping from uploaded competition map
    assert compute_home_zone_yaw(1, "red") == 180.0
    assert compute_home_zone_yaw(1, "blue") == 0.0
    assert compute_home_zone_yaw(3, "red") == 0.0
    assert compute_home_zone_yaw(3, "blue") == 180.0

    # Both alliances when facing own safe zone: LEFT = supply (0/1), RIGHT = casualty (2)
    for home_cid in (CID_RED_ZONE, CID_BLUE_ZONE):
        # 宽深比按实车日志取 3.2（完整安全区）；更窄的框只会是半个舱
        zone_with_div = _box(home_cid, 300, 185, 980, 332, div_xy=(640, 260))
        zone_no_div = _box(home_cid, 300, 185, 980, 332, div_xy=None)

        for z in (zone_with_div, zone_no_div):
            assert compute_safe_zone_aim_x(z, CID_ORDINARY) < 640.0
            assert compute_safe_zone_aim_x(z, CID_CORE) < 640.0
            assert compute_safe_zone_aim_x(z, CID_CASUALTY) > 640.0

            green_left = _box(CID_ORDINARY, 430, 225, 480, 280, 0.85)
            green_right = _box(CID_ORDINARY, 790, 225, 840, 280, 0.85)
            black_left = _box(CID_CORE, 440, 225, 490, 280, 0.85)
            orange_right = _box(CID_CASUALTY, 770, 225, 860, 280, 0.85)
            orange_left = _box(CID_CASUALTY, 420, 225, 510, 280, 0.85)

            assert item_in_target_bay([z, green_left], home_cid, CID_ORDINARY)
            assert not item_in_target_bay([z, green_right], home_cid, CID_ORDINARY)
            assert item_in_target_bay([z, black_left], home_cid, CID_CORE)
            assert item_in_target_bay([z, orange_right], home_cid, CID_CASUALTY)
            assert not item_in_target_bay([z, orange_left], home_cid, CID_CASUALTY)

            # Hazard inside target bay invalidates delivery verification
            haz_left = _box(CID_HAZARD, 520, 230, 565, 280, 0.80)
            assert not item_in_target_bay([z, green_left, haz_left], home_cid, CID_ORDINARY)


# ----------------------------------------------------------------------
# 4. Stage-2 5-state FSM rules, ramming, ramp push, and RECOVER tests
# ----------------------------------------------------------------------
def test_competition_rules_and_green_first():
    assert legal_load([CID_ORDINARY], need_first_green=True) == CID_ORDINARY
    assert legal_load([CID_ORDINARY, CID_ORDINARY], need_first_green=True) == CID_ORDINARY
    assert legal_load([CID_CORE], need_first_green=True) is None
    assert legal_load([CID_CASUALTY], need_first_green=True) is None
    assert legal_load([CID_ORDINARY, CID_HAZARD], need_first_green=False) is None

    # After first green verified
    assert legal_load([CID_CORE], need_first_green=False) == CID_CORE
    assert legal_load([CID_ORDINARY, CID_CORE], need_first_green=False) == CID_ORDINARY
    assert legal_load([CID_CASUALTY], need_first_green=False) == CID_CASUALTY
    assert legal_load([CID_CASUALTY, CID_CASUALTY], need_first_green=False) is None
    assert legal_load([CID_CASUALTY, CID_ORDINARY], need_first_green=False) is None

    # Pure OpenCV ramming: without an OpenCV pile blob there is never a ram
    g1 = _box(CID_ORDINARY, 560, 340, 620, 400)
    o1 = _box(CID_CASUALTY, 560, 340, 630, 410)
    assert detect_ram_cluster([]) is None
    # A valid OpenCV big-pile region triggers ramming regardless of YOLO box count
    cv_big = [{"x1": 400, "y1": 310, "x2": 760, "y2": 450, "cx": 580.0, "cy": 380.0, "area": 32000, "pile_score": 3.5}]
    assert detect_ram_cluster(cv_big) == (580.0, 450)

    # Before first green, choose_target ignores orange/black and picks green
    assert choose_target([o1, _box(CID_CORE, 500, 360, 560, 420)], need_first_green=True) is None
    assert choose_target([o1, g1], need_first_green=True) is g1


def test_hazard_in_pocket_opens_plow_and_recovers(tmp_path: Path):
    ctrl = Stage2Controller(log_dir=tmp_path)
    ctrl.state, ctrl.phase, ctrl.t0, ctrl.deadline = "GRAB", "PUSH", 1.0, 2.25
    ctrl.grab_ready_t = 1.0
    haz = _box(CID_HAZARD, 560, 260, 680, 380, 0.90)
    cmd = ctrl.step(1.2, [haz], mcu_yaw_deg=0.0, mcu_state="STAGE2_PILOT", mcu_zone=1, alliance="red", frame_t=1.2)
    assert ctrl.state == "RECOVER" and ctrl.phase == "BACK"
    assert cmd.plow_deg == PLOW_OPEN_DEG
    assert cmd.speed_pwm == RETREAT_PWM <= -11000


def test_soft_ram_only_when_home_far_background(tmp_path: Path):
    ctrl = Stage2Controller(log_dir=tmp_path)
    # Zone 3 facing red home zone (yaw=0): pile close (y2=490), red zone far in background (y2=240)
    red_far = _box(CID_RED_ZONE, 480, 180, 800, 240, 0.90)
    pile_blob = {"x1": 480, "y1": 340, "x2": 780, "y2": 490, "cx": 630.0, "cy": 415.0, "area": 55000}
    cmd = ctrl.step(1.0, [red_far], mcu_yaw_deg=0.0, mcu_state="STAGE2_PILOT", mcu_zone=3, alliance="red", cv_blobs=[pile_blob])
    assert ctrl.state == "RAM" and ctrl.phase == "AIM" and ctrl.soft_ram is True
    # Wait settle -> CHARGE should use SOFT_RAM_PWM and <= SOFT_RAM_S
    cmd = ctrl.step(1.35, [red_far], mcu_yaw_deg=0.0, mcu_state="STAGE2_PILOT", mcu_zone=3, alliance="red", cv_blobs=[pile_blob])
    assert ctrl.state == "RAM" and ctrl.phase == "CHARGE"
    assert cmd.speed_pwm == SOFT_RAM_PWM

    # If red zone is NEAR (y2=360), ram must NOT be allowed!
    ctrl2 = Stage2Controller(log_dir=tmp_path)
    red_near = _box(CID_RED_ZONE, 400, 220, 880, 360, 0.90)
    cmd2 = ctrl2.step(1.0, [red_near], mcu_yaw_deg=0.0, mcu_state="STAGE2_PILOT", mcu_zone=3, alliance="red", cv_blobs=[pile_blob])
    assert ctrl2.state != "RAM"


def test_ramp_push_rolling_vs_standing_and_rim_floor_and_full_delivery(tmp_path: Path):
    ctrl = Stage2Controller(log_dir=tmp_path)
    ctrl.carrying_cid = CID_ORDINARY
    ctrl.carrying_cids = (CID_ORDINARY,)
    ctrl.state, ctrl.phase, ctrl.t0, ctrl.deadline = "DELIVER", "APPROACH_ZONE", 1.0, 7.0
    ctrl.home_zone_yaw = 0.0
    ctrl.fwd_t0 = 1.0  # continuous forward already >= 0.25s -> ROLLING

    # Zone at commit distance (y2=490, right edge cropped by frame, left bay center = 640)
    zone_commit = _box(CID_RED_ZONE, 344, 240, 1279, 490, 0.92, div_xy=(936, 360))
    cmd = ctrl.step(1.4, [zone_commit], mcu_yaw_deg=0.0, mcu_state="STAGE2_PILOT", mcu_zone=3, alliance="red", frame_t=1.4)
    assert ctrl.state == "DELIVER" and ctrl.phase == "RAMP_PUSH"
    assert ctrl.active_ramp_push_s == pytest.approx(RAMP_ROLL_S)
    assert cmd.speed_pwm == RAMP_PWM and cmd.plow_deg == PLOW_PRELIFT_DEG

    # Early rim detection at elapsed=0.20s (< 0.34s floor) MUST NOT stop early!
    zone_rim = _box(CID_RED_ZONE, 0, 280, 1279, 670, 0.92)
    cmd = ctrl.step(1.60, [zone_rim], mcu_yaw_deg=0.0, mcu_state="STAGE2_PILOT", mcu_zone=3, alliance="red", frame_t=1.60)
    assert ctrl.phase == "RAMP_PUSH"

    # At elapsed=0.35s (>= 0.34s floor), reached_rim cleanly finishes RAMP_PUSH -> UNLOAD
    cmd = ctrl.step(1.75, [zone_rim], mcu_yaw_deg=0.0, mcu_state="STAGE2_PILOT", mcu_zone=3, alliance="red", frame_t=1.75)
    assert ctrl.phase == "UNLOAD" and cmd.plow_deg == PLOW_OPEN_DEG

    # UNLOAD -> RETREAT (-11200 PWM) -> verify green in LEFT bay (even with div_xy=None fallback!)
    cmd = ctrl.step(2.10, [], mcu_yaw_deg=0.0, mcu_state="STAGE2_PILOT", mcu_zone=3, alliance="red", frame_t=2.10)
    assert ctrl.phase == "RETREAT" and cmd.speed_pwm == RETREAT_PWM <= -11000
    zone_view = _box(CID_RED_ZONE, 320, 180, 960, 320, 0.92, div_xy=None)
    green_in_left = _box(CID_ORDINARY, 430, 215, 475, 262, 0.88)
    ctrl.step(2.55, [zone_view, green_in_left], mcu_yaw_deg=0.0, mcu_state="STAGE2_PILOT", mcu_zone=3, alliance="red", frame_t=2.55)
    zone_far = _box(CID_RED_ZONE, 335, 178, 945, 311, 0.92, div_xy=None)  # reversing -> zone shrinks
    ctrl.step(2.65, [zone_far, green_in_left], mcu_yaw_deg=0.0, mcu_state="STAGE2_PILOT", mcu_zone=3, alliance="red", frame_t=2.65)
    assert ctrl.drop_verified is True

    # Finish RETREAT -> UTURN -> yaw within 8 deg tolerance (e.g. 172.5 deg) completes delivery!
    ctrl.step(3.25, [zone_far, green_in_left], mcu_yaw_deg=0.0, mcu_state="STAGE2_PILOT", mcu_zone=3, alliance="red", frame_t=3.25)
    assert ctrl.phase == "UTURN"
    ctrl.step(3.60, [], mcu_yaw_deg=172.5, mcu_state="STAGE2_PILOT", mcu_zone=3, alliance="red", frame_t=3.60)
    assert ctrl.state == "SCAN"
    assert ctrl.delivered_ordinary == 1
    assert ctrl.completed_cycles[CID_ORDINARY] == 1

    # Verify standing ramp push (fwd_t0=None) compensates 160ms accel ramp
    ctrl2 = Stage2Controller(log_dir=tmp_path)
    ctrl2.carrying_cid = CID_ORDINARY
    ctrl2.state, ctrl2.phase, ctrl2.t0, ctrl2.deadline = "DELIVER", "APPROACH_ZONE", 1.0, 7.0
    ctrl2.fwd_t0 = None
    ctrl2.step(1.2, [zone_commit], mcu_yaw_deg=0.0, mcu_state="STAGE2_PILOT", mcu_zone=3, alliance="red", frame_t=1.2)
    assert ctrl2.phase == "RAMP_PUSH"
    assert ctrl2.active_ramp_push_s == pytest.approx(RAMP_STAND_S)


def test_exhausted_retries_always_recover_never_stopped(tmp_path: Path):
    assert TURN_TOL_DEG >= 8.0
    ctrl = Stage2Controller(log_dir=tmp_path)
    ctrl.carrying_cid = CID_ORDINARY
    ctrl.deliver_retries = 2
    ctrl.state, ctrl.phase, ctrl.t0, ctrl.deadline = "DELIVER", "APPROACH_ZONE", 1.0, 2.0
    cmd = ctrl.step(2.5, [], mcu_yaw_deg=0.0, mcu_state="STAGE2_PILOT", mcu_zone=3, alliance="red")
    assert ctrl.state == "RECOVER" and ctrl.phase == "BACK"
    assert ctrl.state != "STOPPED"
    assert cmd.plow_deg == PLOW_OPEN_DEG


def test_edge_sight_updates_home_yaw_and_blue_casualty_right_bay(tmp_path: Path):
    ctrl = Stage2Controller(log_dir=tmp_path)
    ctrl.delivered_ordinary = 1  # first green already verified
    ctrl.carrying_cid = CID_CASUALTY
    ctrl.carrying_cids = (CID_CASUALTY,)
    # Blue alliance from Zone 1 -> nominal home_zone_yaw = 0.0 deg
    ctrl.home_zone_yaw = 0.0
    ctrl.state, ctrl.phase, ctrl.t0, ctrl.deadline = "DELIVER", "TURN_HOME", 1.0, 4.0

    # Blue safe zone appears at far RIGHT edge of frame -> home_zone_yaw updates immediately (clamped to +-28 deg)
    blue_edge = _box(CID_BLUE_ZONE, 980, 240, 1275, 420, 0.90)
    ctrl.step(1.2, [blue_edge], mcu_yaw_deg=15.0, mcu_state="STAGE2_PILOT", mcu_zone=1, alliance="blue", frame_t=1.2)
    assert ctrl.home_zone_yaw < 0.0
    assert -28.0 <= ctrl.home_zone_yaw <= 28.0

    # Standing commit with casualty (cid=2) uses gentler CASUALTY_RAMP_STAND_S and CASUALTY_RAMP_PWM
    _jump(ctrl, "DELIVER", "APPROACH_ZONE", 2.0, 8.0)
    ctrl.fwd_t0 = None
    # Left edge cropped by frame; right bay centered at 640
    blue_commit = _box(CID_BLUE_ZONE, 0, 240, 936, 490, 0.92, div_xy=(344, 360))
    cmd_cas = ctrl.step(2.2, [blue_commit], mcu_yaw_deg=0.0, mcu_state="STAGE2_PILOT", mcu_zone=1, alliance="blue", frame_t=2.2)
    assert ctrl.phase == "RAMP_PUSH"
    assert ctrl.active_ramp_push_s == pytest.approx(CASUALTY_RAMP_STAND_S)
    assert cmd_cas.speed_pwm == CASUALTY_RAMP_PWM

    # Retreat verifies casualty in RIGHT bay of blue safe zone (not left bay!)
    _jump(ctrl, "DELIVER", "RETREAT", 3.0, 4.05)
    ctrl.retreat_yaw = 0.0
    blue_view = _box(CID_BLUE_ZONE, 300, 185, 980, 332, 0.92, div_xy=(640, 260))
    orange_in_right = _box(CID_CASUALTY, 770, 225, 860, 280, 0.88)
    ctrl.step(3.50, [blue_view, orange_in_right], mcu_yaw_deg=0.0, mcu_state="STAGE2_PILOT", mcu_zone=1, alliance="blue", frame_t=3.50)
    ctrl.step(3.60, [blue_view, orange_in_right], mcu_yaw_deg=0.0, mcu_state="STAGE2_PILOT", mcu_zone=1, alliance="blue", frame_t=3.60)
    assert ctrl.drop_verified is True
    blue_far = _box(CID_BLUE_ZONE, 320, 182, 960, 320, 0.92, div_xy=(640, 255))
    ctrl.step(4.10, [blue_far, orange_in_right], mcu_yaw_deg=0.0, mcu_state="STAGE2_PILOT", mcu_zone=1, alliance="blue", frame_t=4.10)
    assert ctrl.phase == "UTURN"
    ctrl.step(4.50, [], mcu_yaw_deg=174.0, mcu_state="STAGE2_PILOT", mcu_zone=1, alliance="blue", frame_t=4.50)
    assert ctrl.state == "SCAN"
    assert ctrl.completed_cycles[CID_CASUALTY] == 1


def test_departure_zone_rejected_and_ram_abort_does_not_burn_count(tmp_path: Path):
    # 1. Synthetic pink/magenta departure zone AND white-interior purple-bordered departure zone
    img_pink = np.full((720, 1280, 3), 235, dtype=np.uint8)
    # Solid magenta/pink square (BGR=(220, 40, 220) -> HSV H=150)
    cv2.rectangle(img_pink, (380, 260), (740, 460), (210, 45, 225), -1)
    assert detect_safe_zones_geo(img_pink) == []
    assert reclassify_zone_by_color(img_pink, _box(CID_RED_ZONE, 380, 260, 740, 460), expected_cid=CID_RED_ZONE) is None

    img_white_mat = np.full((720, 1280, 3), 235, dtype=np.uint8)
    cv2.rectangle(img_white_mat, (380, 260), (740, 460), (185, 55, 175), 14)  # thin purple border, white inside
    assert detect_safe_zones_geo(img_white_mat) == []
    assert reclassify_zone_by_color(img_white_mat, _box(CID_RED_ZONE, 380, 260, 740, 460), expected_cid=CID_RED_ZONE) is None

    # 2. Aborted ram_zone_guard does NOT consume ram_count and grabs loose blocks in place instead of looping
    ctrl = Stage2Controller(log_dir=tmp_path)
    red_far = _box(CID_RED_ZONE, 480, 180, 800, 250, 0.90)
    pile_blob = {"x1": 480, "y1": 340, "x2": 780, "y2": 490, "cx": 630.0, "cy": 415.0, "area": 42000}
    ctrl.step(1.0, [red_far], mcu_yaw_deg=0.0, mcu_state="STAGE2_PILOT", mcu_zone=3, alliance="red", cv_blobs=[pile_blob])
    assert ctrl.state == "RAM" and ctrl.phase == "AIM"
    # Small jitter 250 -> 280 (< 315 hysteresis) must NOT abort active soft ram!
    red_jitter = _box(CID_RED_ZONE, 480, 180, 800, 280, 0.90)
    ctrl.step(1.35, [red_jitter], mcu_yaw_deg=0.0, mcu_state="STAGE2_PILOT", mcu_zone=3, alliance="red", cv_blobs=[pile_blob])
    assert ctrl.state == "RAM" and ctrl.phase == "CHARGE"
    assert ctrl.ram_count == 0  # not incremented until charge actually finishes

    # Real near safe zone (y2=360 >= 315) aborts in place WITHOUT incrementing ram_count
    red_near = _box(CID_RED_ZONE, 420, 200, 860, 360, 0.90)
    cmd = ctrl.step(1.45, [red_near], mcu_yaw_deg=0.0, mcu_state="STAGE2_PILOT", mcu_zone=3, alliance="red", cv_blobs=[pile_blob])
    assert ctrl.state == "SCAN" and ctrl.reason == "ram_zone_guard" and cmd.speed_pwm == 0
    assert ctrl.ram_count == 0
    # 同一方位的大堆暂不再撞，改抓画面里的零散绿块
    loose = _box(CID_ORDINARY, 220, 330, 280, 390)
    ctrl.step(1.50, [red_far, loose], mcu_yaw_deg=0.0, mcu_state="STAGE2_PILOT", mcu_zone=3, alliance="red", cv_blobs=[pile_blob])
    assert ctrl.state == "APPROACH" and ctrl.target["cid"] == CID_ORDINARY

    # 3. Single-block-first: isolated green preferred over crowded green; 3-block clump rejected
    g_crowded = _box(CID_ORDINARY, 560, 380, 620, 440)
    g_neighbor = _box(CID_ORDINARY, 635, 385, 695, 445)
    g_isolated = _box(CID_ORDINARY, 260, 350, 320, 410)
    assert choose_target([g_crowded, g_neighbor, g_isolated], need_first_green=True) is g_isolated
    assert legal_load([CID_ORDINARY, CID_ORDINARY, CID_ORDINARY], need_first_green=False) is None

    # 4. Opening center pile where outer orange/blue occlude inner green (need_first_green=True):
    # MUST immediately ram instead of spinning in place!
    opening_blob = [{"x1": 575, "y1": 210, "x2": 785, "y2": 289, "cx": 680.0, "cy": 250.0, "area": 13200, "pile_score": 2.9}]
    opening_dets = [_box(CID_CASUALTY, 723, 210, 785, 274), _box(CID_HAZARD, 575, 225, 627, 279)]
    ctrl_open = Stage2Controller(log_dir=tmp_path)
    ctrl_open.step(1.0, opening_dets, mcu_yaw_deg=-50.5, mcu_state="STAGE2_PILOT", mcu_zone=3, alliance="red", cv_blobs=opening_blob)
    assert ctrl_open.state == "RAM" and ctrl_open.phase == "AIM"


def test_stuck_prop_protection_and_strict_blue_guard(tmp_path: Path):
    # 1. Static/dynamic IMU roll/pitch (-11.5/-15.2 deg on flat ground) MUST NEVER trigger PROP_PUSH!
    ctrl = Stage2Controller(log_dir=tmp_path)
    ctrl.state, ctrl.phase, ctrl.t0, ctrl.deadline = "DELIVER", "RETREAT", 10.0, 11.50
    ctrl.retreat_yaw = 0.0
    ctrl.step(10.05, [], mcu_yaw_deg=0.0, mcu_state="STAGE2_PILOT", mcu_zone=3, alliance="red", mcu_roll_deg=-11.5, mcu_pitch_deg=-15.2)
    ctrl.step(10.90, [], mcu_yaw_deg=0.0, mcu_state="STAGE2_PILOT", mcu_zone=3, alliance="red", mcu_roll_deg=-11.5, mcu_pitch_deg=-15.2)
    assert ctrl.state == "DELIVER" and ctrl.prop_count == 0

    # 2. Genuine long-duration turn stall (>=2.2s with <3 deg yaw progress) DOES trigger U8=108 deg prop!
    _jump(ctrl, "DELIVER", "UTURN", 20.0, 23.0)
    ctrl.uturn_yaw = 180.0
    for i in range(29):  # 20.05 .. 21.45 s at 20 Hz
        ctrl.step(20.05 + 0.05 * i, [], mcu_yaw_deg=0.05 * i, mcu_state="STAGE2_PILOT", mcu_zone=3, alliance="red")
    assert ctrl.state == "DELIVER"  # 1.4s is NOT enough -> no false trigger
    for i in range(29, 48):
        cmd = ctrl.step(20.05 + 0.05 * i, [], mcu_yaw_deg=1.5, mcu_state="STAGE2_PILOT", mcu_zone=3, alliance="red")
        if ctrl.state == "RECOVER":
            break
    assert ctrl.state == "RECOVER" and ctrl.phase == "PROP_PUSH"
    assert cmd.plow_deg == PLOW_PROP_DEG and cmd.speed_pwm == 0

    cmd_kick = ctrl.step(22.70, [], mcu_yaw_deg=1.5, mcu_state="STAGE2_PILOT", mcu_zone=3, alliance="red")
    assert ctrl.phase == "PROP_BACK" and cmd_kick.speed_pwm == PROP_BACK_PWM

    cmd_open = ctrl.step(23.00, [], mcu_yaw_deg=1.5, mcu_state="STAGE2_PILOT", mcu_zone=3, alliance="red")
    assert ctrl.phase == "BACK" and cmd_open.plow_deg == PLOW_OPEN_DEG

    # 3. Whenever a big OpenCV pile is visible, KEEP RAMMING even if a stray isolated green exists on the side!
    ctrl_ram = Stage2Controller(log_dir=tmp_path)
    ctrl_ram.opening_done = True
    stray_green = _box(CID_ORDINARY, 180, 360, 240, 420)
    big_blob = [{"x1": 500, "y1": 290, "x2": 820, "y2": 430, "cx": 660.0, "cy": 360.0, "bw": 320, "area": 32000, "pile_score": 3.8}]
    ctrl_ram.step(1.0, [stray_green], mcu_yaw_deg=-90.0, mcu_state="STAGE2_PILOT", mcu_zone=3, alliance="red", cv_blobs=big_blob)
    assert ctrl_ram.state == "RAM" and ctrl_ram.phase == "AIM"

    # 4. Strict blue hazard guard: target within 175px of blue is rejected; blue near open gate triggers in_gray_pocket
    g_near_blue = _box(CID_ORDINARY, 560, 360, 620, 420)
    b_beside = _box(CID_HAZARD, 700, 365, 760, 425)
    assert choose_target([g_near_blue, b_beside], need_first_green=True) is None
    assert in_gray_pocket(_box(CID_HAZARD, 185, 160, 260, 220, 0.50), closed=False) is True

    # 5. Pure OpenCV pile detection catches 5-green+black+blue clump (with >=1 YOLO anchor)
    #    and REJECTS empty off-arena lab floor blobs when dets=[]!
    from pi_stage2.vision_pipeline import detect_pile_blobs_cv

    img = np.full((720, 1280, 3), 235, dtype=np.uint8)
    cv2.rectangle(img, (440, 310), (760, 440), (35, 195, 35), -1)   # large green multi-block mass
    cv2.rectangle(img, (570, 340), (620, 435), (20, 20, 20), -1)    # black tetrahedron inside
    cv2.rectangle(img, (400, 320), (455, 420), (190, 80, 30), -1)   # blue cube beside it
    assert detect_pile_blobs_cv(img, []) == []  # NO YOLO items -> never charge empty lab floor!
    blobs = detect_pile_blobs_cv(img, [_box(CID_ORDINARY, 440, 310, 580, 440), _box(CID_ORDINARY, 590, 310, 760, 440)])
    assert len(blobs) == 1 and blobs[0]["area"] >= 12500


# ----------------------------------------------------------------------
# 5. WebServer + Stage2App HTTP API smoke tests
# ----------------------------------------------------------------------
def test_web_server_and_app_endpoints(tmp_path: Path):
    classes_file = tmp_path / "classes.txt"
    classes_file.write_text("\n".join(DEFAULT_CLASSES) + "\n", encoding="utf-8")
    app = Stage2App(
        tmp_path / "dummy.hef",
        classes_file,
        serial_spec="none",
        alliance="red",
        manual_only=True,
        mcu_log_dir=tmp_path / "mcu_logs",
        stage2_log_dir=tmp_path / "s2_logs",
        infer_fn=lambda _rgb: [[] for _ in range(6)],
    )
    frame = _make_zone_image(is_red=True, draw_center_divider=True)
    app.source.camera.publish_external_frame(frame, frame_t=time.monotonic())
    app.step_once(1, time.monotonic(), frame, [], time.monotonic())

    server = WebServer(app, host="127.0.0.1", port=0)
    port = server.httpd.server_address[1]
    server.start()
    try:
        base = f"http://127.0.0.1:{port}"
        with urllib.request.urlopen(f"{base}/api/status", timeout=2) as r:
            st = json.loads(r.read().decode("utf-8"))
            assert st["alliance"] == "red"
            assert st["auto_stage2"] is False

        # Switch alliance to blue & enable servo calib
        req = urllib.request.Request(
            f"{base}/api/config",
            data=json.dumps({"alliance": "blue", "calib_active": True, "u7_cam_deg": 160, "u8_plow_deg": 63}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=2) as r:
            resp = json.loads(r.read().decode("utf-8"))
            assert resp["ok"] is True
            assert resp["status"]["alliance"] == "blue"
            assert resp["status"]["calib_u7_deg"] == 160
            assert resp["status"]["calib_u8_deg"] == 63

        # Raw PNG capture succeeds in manual idle mode
        with urllib.request.urlopen(f"{base}/api/raw_frame.png", timeout=2) as r:
            png_bytes = r.read()
            assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"

        # Logs list endpoint works
        with urllib.request.urlopen(f"{base}/api/logs", timeout=2) as r:
            logs = json.loads(r.read().decode("utf-8"))
            assert logs["ok"] is True

        # E-STOP works cleanly
        req_stop = urllib.request.Request(
            f"{base}/api/estop",
            data=b"{}",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_stop, timeout=2) as r:
            resp = json.loads(r.read().decode("utf-8"))
            assert resp["ok"] is True
            assert resp["status"]["fsm"]["state"] == "STOPPED"
    finally:
        server.close()
        app.close()
