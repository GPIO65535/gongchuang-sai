"""实战可靠性测试：大堆判据、蓝块避让、故障自恢复、卡死判定与整场模拟。"""

from __future__ import annotations

from pathlib import Path
import random
import time

import cv2
import numpy as np
import pytest

from pi_stage2 import camera_hailo, uart_mcu
from pi_stage2.camera_hailo import CameraCapture, DEFAULT_CLASSES
from pi_stage2.main import Stage2App
from pi_stage2.stage2_controller import (
    CAM_UP_DEG,
    PLOW_OPEN_DEG,
    PLOW_PRELIFT_DEG,
    PLOW_PROP_DEG,
    RETREAT_PWM,
    Stage2Controller,
    TURN_REARM_NUDGE_DEG,
    _hazard_blocks_delivery,
    choose_target,
)
from pi_stage2.uart_mcu import (
    CTRL_MODE_DRIVE_YAW,
    CTRL_MODE_STOP,
    CTRL_MODE_TURN_YAW,
    UartMcu,
    wrap_yaw_deg,
)
from pi_stage2.vision_pipeline import (
    CID_BLUE_ZONE,
    CID_CASUALTY,
    CID_CORE,
    CID_HAZARD,
    CID_ORDINARY,
    CID_RED_ZONE,
    VisionPipeline,
    compute_safe_zone_aim_x,
    detect_pile_blobs_cv,
    detect_safe_zones_geo,
    item_in_target_bay,
    merge_zone_fragments,
    reclassify_zone_by_color,
    resolve_partial_zone,
)

from sim_match import Block, MatchSim

BGR = {CID_ORDINARY: (35, 195, 35), CID_CORE: (25, 25, 25), CID_CASUALTY: (20, 110, 240), CID_HAZARD: (230, 170, 60)}


def _box(cid, x1, y1, x2, y2, score=0.9, div_xy=None, source="yolo"):
    return dict(cid=cid, x1=x1, y1=y1, x2=x2, y2=y2, score=score, source=source, div_xy=div_xy)


def _row_scene(cids, y2):
    """在白色地面上画一排紧挨着的物块；橙块横放，宽度为单块的两倍。"""
    side = max(68.0, 0.27 * (y2 - 120))
    widths = [side * (2 if c == CID_CASUALTY else 1) for c in cids]
    x = 640 - (sum(widths) + 4 * (len(cids) - 1)) / 2
    img = np.full((720, 1280, 3), 235, np.uint8)
    dets = []
    for cid, w in zip(cids, widths):
        b = _box(cid, int(x), int(y2 - 1.1 * side), int(x + w), int(y2))
        cv2.rectangle(img, (b["x1"], b["y1"]), (b["x2"], b["y2"]), BGR[cid], -1)
        dets.append(b)
        x += w + 4
    return img, dets


def _step(ctrl, now, dets=(), *, yaw=0.0, alliance="red", zone=3, **kw):
    kw.setdefault("mcu_state", "STAGE2_PILOT")
    return ctrl.step(now, list(dets), mcu_yaw_deg=yaw, mcu_zone=zone, alliance=alliance, **kw)


def _place(ctrl, state, phase, t0, deadline):
    ctrl.state, ctrl.phase, ctrl.t0, ctrl.deadline = state, phase, t0, deadline
    ctrl._prev_step_t = None


# ---------------------------------------------------------------- 视觉
@pytest.mark.parametrize("y2", [289, 360, 450, 550])
@pytest.mark.parametrize("cids", [[0], [2], [0, 0], [2, 2], [2, 0], [0, 1]])
def test_one_or_two_loose_blocks_never_count_as_pile(cids, y2):
    img, dets = _row_scene(cids, y2)
    assert detect_pile_blobs_cv(img, dets) == []


@pytest.mark.parametrize("y2", [289, 360, 450, 550])
@pytest.mark.parametrize("cids", [[0, 0, 0], [0, 2, 3], [0, 2, 0, 3]])
def test_three_or_more_blocks_are_a_pile_even_with_one_merged_yolo_box(cids, y2):
    img, dets = _row_scene(cids, y2)
    merged = _box(CID_ORDINARY, dets[0]["x1"], dets[0]["y1"], dets[-1]["x2"], dets[-1]["y2"])
    assert len(detect_pile_blobs_cv(img, [merged])) == 1
    # 没有 YOLO 非蓝物块佐证时，再大的色块也不撞
    assert detect_pile_blobs_cv(img, []) == []
    assert detect_pile_blobs_cv(img, [d for d in dets if d["cid"] == CID_HAZARD]) == []


def test_departure_zone_with_orange_block_is_not_red_safe_zone():
    for color in ((185, 55, 175), (210, 45, 225), (150, 40, 230)):
        img = np.full((720, 1280, 3), 235, np.uint8)
        cv2.rectangle(img, (380, 260), (800, 480), color, 14)
        cv2.rectangle(img, (560, 330), (640, 400), BGR[CID_CASUALTY], -1)
        assert detect_safe_zones_geo(img) == []
        cand = _box(CID_RED_ZONE, 380, 260, 800, 480)
        assert reclassify_zone_by_color(img, cand, expected_cid=CID_RED_ZONE) is None


def test_blue_hazard_in_front_of_blue_safe_zone_blocks_delivery():
    zone = _box(CID_BLUE_ZONE, 400, 220, 880, 470)
    assert _hazard_blocks_delivery([zone, _box(CID_HAZARD, 600, 400, 690, 500)])       # 停在紫边前
    assert not _hazard_blocks_delivery([zone, _box(CID_HAZARD, 560, 300, 700, 420)])   # 区内误检


def test_cropped_zone_never_aims_at_the_wrong_bay():
    # 真实中隔板在 x=1150，右侧被切掉；残缺框的 73% 处仍属于左舱
    right_cut = _box(CID_RED_ZONE, 400, 240, 1279, 480, div_xy=(1150, 350))
    assert compute_safe_zone_aim_x(right_cut, CID_CASUALTY) > 1150
    left_cut = _box(CID_RED_ZONE, 0, 240, 880, 480, div_xy=(130, 350))
    assert compute_safe_zone_aim_x(left_cut, CID_ORDINARY) < 130


def test_green_short_of_the_rim_is_not_confirmed_when_seen_obliquely():
    # 取自闭环仿真：航向左偏约 25 度，绿块实际停在紫边外 7 厘米
    zone = _box(CID_RED_ZONE, 405, 253, 1279, 451, div_xy=(760, 350))
    short = _box(CID_ORDINARY, 504, 313, 579, 395)
    assert not item_in_target_bay([zone, short], CID_RED_ZONE, CID_ORDINARY, off_axis_deg=25.0)
    # 正对时判据不变；斜视但确实在区内的仍能确认
    assert item_in_target_bay([zone, short], CID_RED_ZONE, CID_ORDINARY)
    inside = _box(CID_ORDINARY, 560, 240, 626, 300)
    assert item_in_target_bay([zone, inside], CID_RED_ZONE, CID_ORDINARY, off_axis_deg=25.0)


def test_split_zone_boxes_are_merged_so_first_green_is_confirmed():
    """实车日志 t=251.43：安全区被中隔板拆成左右两框，首个绿块因此漏判。"""
    left, right = _box(CID_RED_ZONE, 592, 150, 920, 284), _box(CID_RED_ZONE, 928, 150, 1228, 292)
    green = _box(CID_ORDINARY, 816, 214, 867, 265)
    assert not item_in_target_bay([left, right, green], CID_RED_ZONE, CID_ORDINARY)
    dets = merge_zone_fragments([left, right, green])
    zones = [d for d in dets if d["cid"] == CID_RED_ZONE]
    assert len(zones) == 1 and (zones[0]["x1"], zones[0]["x2"]) == (592, 1228)
    assert 920 <= zones[0]["div_xy"][0] <= 928
    assert item_in_target_bay(dets, CID_RED_ZONE, CID_ORDINARY)
    # 隔得太远、或颜色不同的框不能合并
    far = _box(CID_RED_ZONE, 60, 150, 300, 284)
    assert len(merge_zone_fragments([far, right])) == 2
    assert len(merge_zone_fragments([left, _box(CID_BLUE_ZONE, 928, 150, 1228, 292)])) == 2


def test_half_zone_is_resolved_by_recent_bearing_and_never_guessed():
    """实车日志 t=271.90~272.64：右半舱被当成整个安全区，绿块瞄向了隔板附近。"""
    ctrl = Stage2Controller()
    ctrl.carrying_cid, ctrl.carrying_cids = CID_ORDINARY, (CID_ORDINARY,)
    _place(ctrl, "DELIVER", "APPROACH_ZONE", 1.0, 7.0)
    half = _box(CID_RED_ZONE, 660, 200, 1180, 440)
    _step(ctrl, 1.05, [half])
    seen = next(d for d in ctrl.dets if d["cid"] == CID_RED_ZONE)
    assert seen.get("half") is None and ctrl._zone_aim_x(seen) == 920.0   # 分不清时只对着它靠近

    _step(ctrl, 1.10, [_box(CID_RED_ZONE, 130, 200, 1150, 440, div_xy=(640, 320))])
    _step(ctrl, 1.15, [half])
    seen = next(d for d in ctrl.dets if d["cid"] == CID_RED_ZONE)
    assert seen["half"] == "right" and ctrl._zone_aim_x(seen) < 500.0     # 左舱在画面左侧


def test_half_zone_only_confirms_items_in_the_visible_bay():
    half = _box(CID_RED_ZONE, 640, 180, 940, 320)
    orange = _box(CID_CASUALTY, 750, 230, 840, 280)
    green = _box(CID_ORDINARY, 450, 230, 500, 280)
    dets = [half, orange, green]
    assert not item_in_target_bay(dets, CID_RED_ZONE, CID_CASUALTY)       # 左右未知，不确认
    solved = [resolve_partial_zone(half, 620.0), orange, green]
    assert solved[0]["half"] == "right"
    assert item_in_target_bay(solved, CID_RED_ZONE, CID_CASUALTY)
    assert not item_in_target_bay(solved, CID_RED_ZONE, CID_ORDINARY)     # 左舱没真正看到，不确认


def test_block_beside_the_zone_is_never_confirmed_from_an_angle():
    """斜看时外接矩形会包进侧边空地；用仿真相机随机摆位，核对确认结果与真实位置一致。"""
    rng, hits = random.Random(7), 0
    for _ in range(4000):
        sim = MatchSim(0, "red")
        sim.x, sim.y, sim.yaw = rng.uniform(-0.8, 0.8), rng.uniform(-0.1, 0.75), rng.uniform(5, 40) * rng.choice((-1, 1))
        block = Block(rng.choice((CID_ORDINARY, CID_CASUALTY)), rng.uniform(-0.5, 0.5), rng.uniform(1.0, 1.42))
        sim.blocks = [block]
        if item_in_target_bay(sim.view(False), CID_RED_ZONE, block.cid, off_axis_deg=sim.yaw):
            hits += 1
            assert sim._in_bay(block)
    assert hits > 60


def test_wide_black_background_is_dropped_but_real_black_block_stays():
    """实车日志 t=326.50：场外背景被认成 231 像素宽的黑块，白白追了两次。"""
    img = np.full((720, 1280, 3), 235, np.uint8)
    ghost, real = _box(CID_CORE, 1048, 150, 1279, 240), _box(CID_CORE, 516, 340, 568, 391)
    frame = VisionPipeline().process(img, [ghost, real], frame_id=1, frame_t=1.0, low_cam=False, plow_closed=False)
    assert [d["x1"] for d in frame.dets if d["cid"] == CID_CORE] == [516]


def test_low_cam_never_synthesizes_detections():
    img, _ = _row_scene([1, 2], 450)
    vf = VisionPipeline().process(img, [], frame_id=1, frame_t=1.0, low_cam=True, plow_closed=False)
    assert vf.dets == [] and vf.cv_blobs == []


# ---------------------------------------------------------------- 状态机
def test_transient_fault_holds_then_resumes_instead_of_stopping():
    ctrl = Stage2Controller()
    _step(ctrl, 1.0)
    for fault in ({"serial_err": "TX: timeout"}, {"cam_err": "x"}, {"mcu_fault": 1}):
        cmd = _step(ctrl, 1.1, **fault)
        assert cmd.mode == CTRL_MODE_STOP and ctrl.state != "STOPPED" and ctrl.hold_reason
    _step(ctrl, 1.2)
    assert ctrl.hold_reason is None and ctrl.state == "SCAN"


def test_interrupted_ramp_backs_off_with_plow_still_lifted():
    ctrl = Stage2Controller()
    ctrl.carrying_cid, ctrl.carrying_cids, ctrl.plow_prelifted = CID_ORDINARY, (CID_ORDINARY,), True
    _place(ctrl, "DELIVER", "RAMP_PUSH", 1.0, 1.5)
    _step(ctrl, 1.1, serial_err="TX: timeout")
    cmd = _step(ctrl, 1.2)
    assert (ctrl.state, ctrl.phase) == ("DELIVER", "RETRY_BACK")
    assert cmd.speed_pwm == RETREAT_PWM <= -11000 and cmd.plow_deg == PLOW_PRELIFT_DEG


def test_stalled_turn_nudges_goal_so_firmware_retries():
    ctrl = Stage2Controller()
    _place(ctrl, "DELIVER", "UTURN", 1.0, 9.0)
    ctrl.uturn_yaw = 90.0
    goals = [_step(ctrl, 1.0 + 0.05 * i).target_yaw_deg for i in range(30)]
    assert goals[0] == 90.0 and goals[-1] == 90.0 + TURN_REARM_NUDGE_DEG
    assert TURN_REARM_NUDGE_DEG > 2.0  # 固件的重新触发门限


def test_stall_accumulates_across_scan_sweeps_but_not_when_turning():
    stuck, moving = Stage2Controller(), Stage2Controller()
    yaw = 0.0
    for i in range(140):
        _step(stuck, 1.0 + 0.05 * i, yaw=0.0)
        yaw = wrap_yaw_deg(yaw + 1.5)
        _step(moving, 1.0 + 0.05 * i, yaw=yaw)
    assert stuck.prop_count == 1 and moving.prop_count == 0


def _run_retreat(zone_at):
    ctrl = Stage2Controller()
    ctrl.carrying_cid, ctrl.carrying_cids, ctrl.delivered_ordinary = CID_ORDINARY, (CID_ORDINARY,), 1
    _place(ctrl, "DELIVER", "RETREAT", 1.0, 2.05)
    log = []
    for i in range(1, 70):
        t = 1.0 + 0.05 * i
        cmd = _step(ctrl, t, [zone_at(t)])
        log.append((t, ctrl.state, ctrl.phase, cmd.plow_deg))
        if ctrl.phase != "RETREAT":
            break
    return ctrl, log


def test_retreat_props_only_after_long_motionless_reverse():
    ctrl, log = _run_retreat(lambda t: _box(CID_RED_ZONE, 200, 300, 1000, 700))
    t, state, phase, plow = log[-1]
    assert (state, phase, plow) == ("RECOVER", "PROP_PUSH", PLOW_PROP_DEG) and t - 1.0 >= 2.2

    ctrl, log = _run_retreat(lambda t: _box(CID_RED_ZONE, 200, int(300 - 60 * t), 1000, int(700 - 120 * t)))
    assert ctrl.prop_count == 0 and log[-1][2] == "VERIFY" and log[-1][0] < 2.2

    # 延长倒车途中脱开，立即掉头而不撑地
    ctrl, log = _run_retreat(lambda t: _box(CID_RED_ZONE, 200, 300, 1000, 700 if t < 2.4 else 600))
    assert ctrl.prop_count == 0 and log[-1][2] == "UTURN" and log[-1][0] < 2.6


def test_prop_cooldown_backs_off_instead_of_pressing_again():
    """实车日志 t=344.6~347.7：撑地冷却期内仍转不动，原来只会原地反复下发转向。"""
    ctrl = Stage2Controller()
    _place(ctrl, "DELIVER", "UTURN", 10.0, 20.0)
    ctrl.uturn_yaw, ctrl._last_prop_t = 180.0, 9.0
    for i in range(40):
        cmd = _step(ctrl, 10.0 + 0.05 * i)
        if ctrl.state == "RECOVER":
            break
    assert ctrl.phase == "BACK" and ctrl.reason == "stuck_turn_backoff" and ctrl.prop_count == 0
    assert cmd.plow_deg == PLOW_OPEN_DEG and cmd.speed_pwm == RETREAT_PWM
    assert 1.4 <= 0.05 * i <= 1.7


def test_standing_push_is_timed_from_wheel_output():
    """实车日志 t=310.07：站立推坡 0.48s 里车轮晚了约 0.15s 才转，橙块停在坡前。"""
    zone = _box(CID_RED_ZONE, 0, 240, 936, 490, div_xy=(344, 360))
    near = _box(CID_RED_ZONE, 0, 240, 1040, 560, div_xy=(400, 400))
    for box, wheel_from, end in ((zone, 0.15, 0.63), (zone, 9.0, 0.73), (near, 0.15, 0.48)):
        ctrl = Stage2Controller()
        ctrl.carrying_cid, ctrl.carrying_cids = CID_CASUALTY, (CID_CASUALTY,)
        _place(ctrl, "DELIVER", "APPROACH_ZONE", 0.9, 7.0)
        t = 1.0
        while t < 2.5 and ctrl.phase in ("APPROACH_ZONE", "RAMP_PUSH"):
            _step(ctrl, t, [box], wheel_pwm=(6700, 4900) if t - 1.0 >= wheel_from else (0, 0), wheel_t=t)
            t += 0.01
        assert ctrl.phase == "UNLOAD" and t - 1.0 == pytest.approx(end, abs=0.03)


def test_first_sight_does_not_jitter_the_turn_goal():
    """固件目标变化超过 2 度就重新刹车起转，回家转向中不能每帧微调。"""
    ctrl = Stage2Controller()
    ctrl.carrying_cid, ctrl.carrying_cids = CID_ORDINARY, (CID_ORDINARY,)
    _place(ctrl, "DELIVER", "TURN_HOME", 1.0, 4.0)
    goals = []
    for i, shift in enumerate((0, 25, -20, 30, 5)):
        cmd = _step(ctrl, 1.1 + 0.05 * i, [_box(CID_RED_ZONE, 850 + shift, 180, 1270, 262)], yaw=40.0)
        goals.append(cmd.target_yaw_deg)
    assert len(set(goals)) == 1 and goals[0] != 0.0


def test_backs_away_when_parked_beside_the_zone_and_cannot_see_it():
    """实车日志 t=353.28~358.14：贴着安全区抓完，转正后看不到它，却仍往前开。"""
    ctrl = Stage2Controller()
    _step(ctrl, 1.0, [_box(CID_RED_ZONE, 0, 400, 340, 719)])
    ctrl.carrying_cid, ctrl.carrying_cids = CID_CASUALTY, (CID_CASUALTY,)
    _place(ctrl, "DELIVER", "TURN_HOME", 2.0, 5.0)
    cmd = _step(ctrl, 2.5)
    assert ctrl.reason == "zone_too_close" and cmd.speed_pwm == RETREAT_PWM
    _place(ctrl, "DELIVER", "TURN_HOME", 3.0, 6.0)
    _step(ctrl, 3.2)
    assert ctrl.phase == "APPROACH_ZONE"    # 每次装载只退一次，不会来回倒车


def test_unverified_first_green_gets_a_second_look():
    ctrl = Stage2Controller()
    ctrl.carrying_cid, ctrl.carrying_cids = CID_ORDINARY, (CID_ORDINARY,)
    _place(ctrl, "DELIVER", "RETREAT", 1.0, 2.05)
    zone = lambda t: _box(CID_RED_ZONE, 320, int(220 - 20 * t), 960, int(360 - 20 * t))
    for i in range(1, 23):
        _step(ctrl, 1.0 + 0.05 * i, [zone(1.0 + 0.05 * i)])
    assert ctrl.phase == "VERIFY"
    green = _box(CID_ORDINARY, 430, 215, 475, 262)
    for t in (2.15, 2.20):
        cmd = _step(ctrl, t, [_box(CID_RED_ZONE, 320, 180, 960, 320), green])
    assert ctrl.drop_verified and ctrl.phase == "UTURN" and cmd.plow_deg == PLOW_OPEN_DEG


def test_black_in_bay_does_not_count_as_green():
    ctrl = Stage2Controller()
    ctrl.carrying_cid, ctrl.carrying_cids = CID_ORDINARY, (CID_ORDINARY, CID_CORE)
    _place(ctrl, "DELIVER", "UTURN", 5.0, 7.0)
    ctrl.verified_cids, ctrl.drop_verified, ctrl.uturn_yaw = {CID_CORE}, True, 180.0
    _step(ctrl, 5.5, yaw=178.0)
    assert ctrl.state == "SCAN" and ctrl.delivered_ordinary == 0


def test_frames_during_camera_move_are_ignored():
    ctrl = Stage2Controller()
    ctrl.carrying_cid, ctrl.carrying_cids = CID_ORDINARY, (CID_ORDINARY,)
    ctrl.grab_prev_cargo = CID_ORDINARY
    _place(ctrl, "GRAB", "CHECK", 1.0, 2.1)
    ctrl.last_cmd = ctrl._cmd()
    held = _box(CID_ORDINARY, 560, 400, 720, 560)
    cmd = _step(ctrl, 1.4, [held])
    assert ctrl.phase == "TURN_HOME" and cmd.cam_deg == CAM_UP_DEG
    ghost = _box(CID_RED_ZONE, 0, 200, 300, 500)
    _step(ctrl, 1.5, [ghost], yaw=-20.0)
    assert ctrl.home_zone_yaw == 0.0
    # 已经朝向安全区时，也要等镜头稳定才前进，避免贴着紫边盲开
    assert _step(ctrl, 1.55, [], yaw=0.0).speed_pwm == 0 and ctrl.phase == "TURN_HOME"
    _step(ctrl, 1.7, [ghost], yaw=-20.0)
    assert ctrl.home_zone_yaw != 0.0


@pytest.mark.parametrize("alliance", ["red", "blue"])
@pytest.mark.parametrize("seed", range(6))
def test_180s_random_match_never_stops_or_breaks_rules(alliance, seed):
    """随机画面加随机故障跑满 180s：不得 STOPPED，不得在首绿前运黑橙，指令必须在限幅内。"""
    rng = random.Random(seed)
    ctrl = Stage2Controller()
    home = CID_RED_ZONE if alliance == "red" else CID_BLUE_ZONE
    yaw, now, states = 0.0, 0.0, set()
    while now < 180.0:
        now += rng.choice((0.03, 0.04, 0.05)) if rng.random() > 0.002 else 1.6
        dets = []
        for _ in range(rng.randrange(4)):
            x, y = rng.randrange(60, 1100), rng.randrange(200, 560)
            dets.append(_box(rng.choice((0, 0, 1, 2, 3)), x, y, x + 110, y + 100))
        if rng.random() < 0.5:
            dets.append(_box(home, 330, 220, 950, rng.randrange(300, 700), div_xy=(640, 300)))
        blobs = [dict(cx=640.0, y2=430, area=30000, pile_score=3.5)] if rng.random() < 0.1 else []
        kw = {"serial_err": "TX: timeout"} if rng.random() < 0.01 else {}
        cmd = _step(ctrl, now, dets, yaw=yaw, alliance=alliance, cv_blobs=blobs, **kw)
        states.add(ctrl.state)
        assert ctrl.state != "STOPPED"
        assert abs(cmd.speed_pwm) <= 16800 and cmd.plow_deg in (63, 75, 84, 92, 104, 108)
        assert CID_HAZARD not in ctrl.carrying_cids
        if ctrl.delivered_ordinary == 0:
            assert set(ctrl.carrying_cids) <= {CID_ORDINARY}
        if CID_CASUALTY in ctrl.carrying_cids:
            assert ctrl.carrying_cids == (CID_CASUALTY,)
        if cmd.mode == CTRL_MODE_TURN_YAW and rng.random() < 0.9:
            err = wrap_yaw_deg(cmd.target_yaw_deg - yaw)
            yaw = wrap_yaw_deg(yaw + max(-4.0, min(4.0, err)))
    assert {"SCAN", "RAM", "APPROACH", "GRAB", "RECOVER"} <= states


def test_repeated_loss_at_same_bearing_is_skipped_but_single_flicker_is_not():
    ctrl = Stage2Controller()
    green = _box(CID_ORDINARY, 600, 320, 680, 400)
    now = 1.0
    for expected_lock in (True, True, False):
        _step(ctrl, now, [green])
        assert (ctrl.state == "APPROACH") is expected_lock
        for _ in range(5):
            now += 0.05
            _step(ctrl, now)
        now += 0.05


def test_green_behind_orange_is_deprioritized_and_repeated_mix_changes_angle():
    behind = _box(CID_ORDINARY, 600, 330, 670, 400)
    orange = _box(CID_CASUALTY, 570, 410, 700, 480)
    clear = _box(CID_ORDINARY, 250, 300, 310, 360)
    assert choose_target([behind, orange, clear], need_first_green=True) is clear

    ctrl = Stage2Controller()
    now = 1.0
    for expected in ("", "MOVE_TURN"):
        _step(ctrl, now)
        ctrl._start_recover("illegal_load")
        ctrl.phase, ctrl.heading, ctrl.deadline = "TURN", 0.0, now + 1.0
        _step(ctrl, now + 0.05, [behind])
        assert ctrl.state == "SCAN" and ctrl.phase == expected
        now += 0.1
    _step(ctrl, now, [behind])
    assert ctrl.state == "SCAN"  # 换位途中不立刻重新锁定同一目标


def test_full_fruitless_turn_relocates_and_yields_to_hazard():
    ctrl = Stage2Controller()
    yaw, now = 0.0, 0.0
    while now < 30.0 and ctrl.phase != "MOVE":
        now += 0.05
        cmd = _step(ctrl, now, yaw=yaw)
        if cmd.mode == CTRL_MODE_TURN_YAW:
            yaw = wrap_yaw_deg(yaw + max(-4.0, min(4.0, wrap_yaw_deg(cmd.target_yaw_deg - yaw))))
    assert ctrl.phase == "MOVE" and ctrl.relocate_count == 1
    cmd = _step(ctrl, now + 0.05, [_box(CID_HAZARD, 600, 400, 700, 500)], yaw=yaw)
    assert ctrl.phase == "LOOK" and cmd.speed_pwm == 0


def test_zone_lost_at_the_rim_stops_instead_of_driving_blind():
    for last_y2, moving in ((300, True), (600, False)):
        ctrl = Stage2Controller()
        ctrl.carrying_cid, ctrl.carrying_cids = CID_ORDINARY, (CID_ORDINARY,)
        _place(ctrl, "DELIVER", "APPROACH_ZONE", 1.0, 7.0)
        ctrl.last_zone_box = _box(CID_RED_ZONE, 200, 200, 1000, last_y2)
        _step(ctrl, 1.1)
        assert (_step(ctrl, 1.3).speed_pwm > 0) is moving


def test_oblique_ramp_entry_is_rejected_then_allowed_on_last_try():
    zone = _box(CID_RED_ZONE, 344, 240, 1279, 490, div_xy=(936, 360))
    for retries, phase in ((0, "RETRY_BACK"), (2, "RAMP_PUSH")):
        ctrl = Stage2Controller()
        ctrl.carrying_cid, ctrl.carrying_cids, ctrl.deliver_retries = CID_ORDINARY, (CID_ORDINARY,), retries
        _place(ctrl, "DELIVER", "APPROACH_ZONE", 1.0, 7.0)
        _step(ctrl, 1.1, [zone], yaw=40.0)
        assert ctrl.phase == phase


def test_side_approach_swings_onto_bay_axis_but_frontal_is_unchanged():
    for x_shift, turns in ((0, False), (-330, True)):
        ctrl = Stage2Controller()
        ctrl.carrying_cid, ctrl.carrying_cids = CID_ORDINARY, (CID_ORDINARY,)
        _place(ctrl, "DELIVER", "APPROACH_ZONE", 1.0, 7.0)
        zone = _box(CID_RED_ZONE, 560 + x_shift, 180, 880 + x_shift, 300, div_xy=(720 + x_shift, 240))
        cmd = _step(ctrl, 1.1, [zone])
        assert ctrl.zone_aim_axis is turns
        if turns:
            assert cmd.mode == CTRL_MODE_TURN_YAW and cmd.target_yaw_deg > 21.0  # 大于目标本身的方位


@pytest.mark.parametrize("alliance", ["red", "blue"])
@pytest.mark.parametrize("full_speed_mps", [1.2, 1.8, 2.4])
@pytest.mark.parametrize("split_zone", [False, True])
@pytest.mark.parametrize("seed", range(3))
def test_closed_loop_match_delivers_in_order(alliance, full_speed_mps, split_zone, seed):
    """闭环仿真：快慢车速、安全区框完整或被拆开，都要保证先送绿块、确认属实、绝不停机。"""
    sim = MatchSim(seed, alliance, full_speed_mps=full_speed_mps, split_zone=split_zone)
    step, checks = sim.ctrl.step, {"was": False}

    def checked_step(now, dets, **kw):
        cmd = step(now, dets, **kw)
        carrying = sim.ctrl.carrying_cids
        if set(carrying) - {CID_ORDINARY}:    # 运黑、橙之前，左舱里必须真有绿块
            assert checks.get("green") or any(b.cid == CID_ORDINARY and sim._in_bay(b) for b in sim.blocks)
            checks["green"] = True
        if sim.ctrl.drop_verified and not checks["was"]:
            assert any(b.cid in carrying and sim._in_bay(b) for b in sim.blocks)
        checks["was"] = sim.ctrl.drop_verified
        return cmd

    sim.ctrl.step = checked_step
    sim.run()
    assert sim.delivered
    # 个别摆位（绿块紧贴橙块）本来就难单独框住，这里只要求硬规则和不停机
    assert sim.ctrl.state != "STOPPED"


# ---------------------------------------------------------------- 通信、相机、主循环
class FlakySerial:
    port = "fake"

    def __init__(self):
        self.fail = False

    def is_open(self):
        return True

    def write(self, data):
        if self.fail:
            raise OSError("write timeout")
        return True

    def close(self):
        pass


def test_uart_tx_error_clears_after_next_success(tmp_path: Path):
    port = FlakySerial()
    mcu = UartMcu(serial_port=port, log_dir=tmp_path)
    port.fail = True
    mcu.send_ctrl_frame(CTRL_MODE_STOP, 0, 0.0)
    assert mcu.telemetry().serial_err.startswith("TX")
    port.fail = False
    mcu.send_ctrl_frame(CTRL_MODE_STOP, 0, 0.0)
    assert mcu.telemetry().serial_err is None


def test_uart_reopens_after_device_disappears(tmp_path: Path, monkeypatch):
    opened = []

    class Port(FlakySerial):
        def __init__(self, port, baud):
            super().__init__()
            self.alive, self.first = True, not opened
            opened.append(self)

        def is_open(self):
            return self.alive

        def read(self, n, timeout=0.0):
            if self.first:
                raise OSError("device gone")
            time.sleep(0.005)
            return b""

        def close(self):
            self.alive = False

    monkeypatch.setattr(uart_mcu, "RawSerialPort", Port)
    monkeypatch.setattr(uart_mcu, "REOPEN_INTERVAL_S", 0.01)
    mcu = UartMcu(serial_spec="/dev/fake", log_dir=tmp_path)
    mcu.start()
    try:
        end = time.monotonic() + 3.0
        while time.monotonic() < end and not (len(opened) >= 2 and mcu.telemetry().serial_err is None):
            time.sleep(0.02)
        assert len(opened) == 2 and mcu.is_open() and mcu.telemetry().serial_err is None
    finally:
        mcu.close()


def test_camera_retries_until_device_returns(monkeypatch):
    attempts = []

    class Cap:
        def __init__(self, *_):
            attempts.append(1)
            self.ok = len(attempts) >= 3

        def isOpened(self):
            return self.ok

        def set(self, *_):
            return True

        def read(self):
            time.sleep(0.005)
            return True, np.zeros((8, 8, 3), np.uint8)

        def release(self):
            pass

    monkeypatch.setattr(camera_hailo.cv2, "VideoCapture", Cap)
    monkeypatch.setattr(camera_hailo, "configure_v4l2_camera", lambda *_: None)
    monkeypatch.setattr(camera_hailo, "CAMERA_RETRY_S", 0.01)
    cam = CameraCapture()
    cam.start()
    try:
        end = time.monotonic() + 3.0
        while time.monotonic() < end and cam.latest() is None:
            time.sleep(0.01)
        assert cam.latest() is not None and cam.cam_err is None and len(attempts) == 3
    finally:
        cam.stop()


@pytest.fixture
def app(tmp_path: Path):
    classes = tmp_path / "classes.txt"
    classes.write_text("\n".join(DEFAULT_CLASSES), encoding="utf-8")
    a = Stage2App(tmp_path / "x.hef", classes, serial_spec="none", mcu_log_dir=tmp_path / "m",
                  stage2_log_dir=tmp_path / "s", infer_fn=lambda _: [[] for _ in range(6)])
    yield a
    a.close()


def test_stale_telemetry_holds_the_robot(app):
    frame = np.full((720, 1280, 3), 235, np.uint8)
    line = "[S1] t=1 z=3 st=STAGE2_PILOT flt=0 ph=0 yaw10=0 tgt10=0"
    app.mcu.parse_line(line, now=10.0)
    app.step_once(1, 10.1, frame, [], 10.1)
    assert app.controller.hold_reason is None
    app.step_once(2, 11.0, frame, [], 11.0)
    assert app.controller.hold_reason == "serial_error" and app.controller.state != "STOPPED"
    app.mcu.parse_line(line, now=11.1)
    app.step_once(3, 11.2, frame, [], 11.2)
    assert app.controller.hold_reason is None


def test_main_loop_survives_frame_exception(app, monkeypatch):
    calls = []

    def boom(*_):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("bad frame")
        app.stop_event.set()

    monkeypatch.setattr(app, "step_once", boom)
    monkeypatch.setattr(app.source, "next_inference", lambda **_: camera_hailo.InferenceResult(1, 0.0, None, [], 0.0))
    app._run_loop()
    assert len(calls) == 2 and app.loop_errors == 1


def test_drive_commands_brake_when_frames_stop_mid_push(app):
    ctrl = app.controller
    _place(ctrl, "DELIVER", "RETREAT", 1.0, 2.05)
    ctrl.last_cmd = ctrl._cmd(pwm=RETREAT_PWM)
    assert ctrl.last_cmd.mode == CTRL_MODE_DRIVE_YAW and ctrl.motion_deadline == 2.05
