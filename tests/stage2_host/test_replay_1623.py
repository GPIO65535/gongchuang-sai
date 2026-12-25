"""2026-12-25 16:23 实车日志根因复现与回归测试：

1. 推坡与抓块推力不要过猛、不要写死开环时长/假里程：
   - 平常无阻挡时柔和推进（避免 8800 PWM 猛冲爬上 20mm 紫边卡底盘）；
   - 轮子被旁边物料卡住导致画面前沿不前进时，绝不能靠开环假速度倒计时完直接在区外假卸货，
     而应根据视觉推进停滞自动阶梯增力并延长推入窗口，脱困后恢复柔和推力直至真正入舱。
2. 消除“依然只抓绿块、不抓橙/黑”的全部链路卡点：
   - 退坡脱困进 VERIFY 时留够稳像确认窗口（[0197..0199]），且车身歪斜（[0437] yaw=-48.5°）时先转正对准安全区再确认；
   - 首绿解锁后按真实回合分值权重与地面米制拥挤度选标，同场优先抓 15 分橙块 / 10 分黑块（[0718..0719]）；
   - 走廊外侧 20~21cm 的蓝块不误杀正面干净橙/黑块（[0687]、[0913]）；
   - 原地转向背离蓝块（[0708..0710]）、侧方车辙外蓝块（[0770]）与斜侧远端对方安全区边缘（[0793..0795]）不打断追抓橙/黑块。
"""

from __future__ import annotations

from pi_stage2 import stage2_controller as sc
from pi_stage2.stage2_controller import (
    PLOW_OPEN_DEG,
    PLOW_PRELIFT_DEG,
    Stage2Controller,
    choose_target,
)
from pi_stage2.vision_pipeline import (
    CID_BLUE_ZONE,
    CID_CASUALTY,
    CID_CORE,
    CID_HAZARD,
    CID_ORDINARY,
    CID_RED_ZONE,
)


def _det_cx(cid: int, cx: float, y2: int, w: int, y1: int, score: float = 0.88) -> dict:
    return {
        "cid": cid,
        "x1": int(round(cx - w / 2.0)),
        "y1": int(y1),
        "x2": int(round(cx + w / 2.0)),
        "y2": int(y2),
        "score": score,
        "source": "yolo",
        "div_xy": None,
    }


def _zone(
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    div_x: int | None = None,
    *,
    cid: int = CID_RED_ZONE,
    source: str = "yolo",
) -> dict:
    return {
        "cid": cid,
        "x1": int(x1),
        "y1": int(y1),
        "x2": int(x2),
        "y2": int(y2),
        "score": 0.80,
        "source": source,
        "div_xy": (int(div_x), int((y1 + y2) // 2)) if div_x is not None else None,
    }


def _step(ctrl: Stage2Controller, now: float, dets: list[dict], yaw: float = 0.0):
    return ctrl.step(
        now,
        [dict(d) for d in dets],
        mcu_yaw_deg=yaw,
        mcu_state="STAGE2_PILOT",
        mcu_zone=3,
        alliance="red",
        frame_t=now,
    )


def test_adaptive_ramp_push_gentle_base_and_boosts_when_wheel_snagged():
    """平常推坡力度柔和；轮子被物料卡住停在坡外时，绝不在区外假开铲卸货，而是阶梯加力延时顶入舱内。"""
    assert sc.RAMP_PWM <= 7600
    assert sc.CASUALTY_RAMP_PWM <= 7200
    assert sc.PUSH_PWM <= 7400

    ctrl = Stage2Controller()
    ctrl.opening_done = True
    _step(ctrl, 1.0, [], yaw=0.0)
    ctrl.carrying_cid, ctrl.carrying_cids = CID_ORDINARY, (CID_ORDINARY,)
    ctrl.home_zone_yaw = 0.0
    ctrl.state, ctrl.phase, ctrl.t0, ctrl.deadline = "DELIVER", "APPROACH_ZONE", 1.0, 7.0

    # 1. 进入推坡：起始推力必须柔和（== RAMP_PWM）
    z_start = _zone(275, 258, 1279, 495, div_x=879)
    cmd0 = _step(ctrl, 1.10, [z_start], yaw=-6.0)
    assert ctrl.state == "DELIVER" and ctrl.phase == "RAMP_PUSH"
    assert cmd0.speed_pwm == sc.RAMP_PWM and cmd0.plow_deg == PLOW_PRELIFT_DEG

    # 2. 模拟车轮被旁边物料卡住 0.95s（超过旧固定 1.0s 上限附近）：画面前沿一直停在 y2=515（离紫边 ~0.48m）
    #    绝不能因为开环 v_est 假扣减或 1.0s 固定到时就在坡外提前开铲 UNLOAD！且必须自动加力 > RAMP_PWM
    z_snagged = _zone(265, 260, 1279, 515, div_x=885)
    t = 1.10
    max_pwm = cmd0.speed_pwm
    while t < 2.25:
        t += 0.05
        cmd = _step(ctrl, t, [z_snagged], yaw=-6.0)
        max_pwm = max(max_pwm, cmd.speed_pwm)
        assert ctrl.phase == "RAMP_PUSH", f"Falsely unloaded/aborted at t={t:.2f}s while snagged outside bay!"
    assert max_pwm >= sc.RAMP_PWM + 1800

    # 3. 加力后车轮越过卡阻物料，安全区前沿迅速逼近并越过紫边 -> 恢复柔和平推并正常入舱 UNLOAD
    for y2 in (585, 650, 710, 719, 719, 719, 719, 719, 719, 719):
        t += 0.05
        cmd = _step(ctrl, t, [_zone(160, 305, 1279, y2, div_x=None)], yaw=-6.0)
        if ctrl.phase == "UNLOAD":
            break
    assert ctrl.phase == "UNLOAD" and cmd.plow_deg == PLOW_OPEN_DEG


def test_adaptive_grab_push_boosts_when_snagged_instead_of_early_timeout():
    """GRAB:PUSH 低头兜块时若轮子被卡住导致目标 y2 不前进，应自动加力并适度顺延，脱困后成功收入框内。"""
    ctrl = Stage2Controller()
    ctrl.opening_done = True
    ctrl.delivered_ordinary = 1
    _step(ctrl, 1.0, [], yaw=0.0)
    ctrl.grab_ready_t = 1.0
    ctrl.heading = 0.0
    ctrl.state, ctrl.phase, ctrl.t0, ctrl.deadline = "GRAB", "PUSH", 1.0, 2.25

    stalled_black = _det_cx(CID_CORE, 635, 220, 175, 45, 0.85)
    t = 1.0
    max_pwm = 0
    while t < 2.35:
        t += 0.05
        cmd = _step(ctrl, t, [stalled_black], yaw=0.0)
        max_pwm = max(max_pwm, cmd.speed_pwm)
        assert ctrl.state == "GRAB" and ctrl.phase == "PUSH"
    assert max_pwm >= sc.PUSH_PWM + 1800

    # 越过阻力后黑块滑入框内 -> 立即合框进入 GRAB:CHECK
    in_pocket_black = _det_cx(CID_CORE, 630, 520, 230, 300, 0.88)
    _step(ctrl, t + 0.05, [in_pocket_black], yaw=0.0)
    assert ctrl.state == "GRAB" and ctrl.phase == "CHECK"


def test_prop_unstuck_verify_holds_and_aligns_yaw_to_confirm_trip1_and_trip2():
    """16:23 日志 [0197..0199] 与 [0437..0440]：退坡脱困进 VERIFY 留足稳像帧，歪头 -48.5° 时先转正再确认首绿。"""
    # 场景 A：[0197..0200] 退下紫边前 0.35s 仍在后溜，第 0.36s 刚算出第 1 帧 hit=True，必须顺延拿满第 2 帧确认！
    ctrl1 = Stage2Controller()
    ctrl1.opening_done = True
    _step(ctrl1, 1.0, [], yaw=-3.2)
    ctrl1.carrying_cid, ctrl1.carrying_cids = CID_ORDINARY, (CID_ORDINARY,)
    ctrl1.retreat_yaw = -3.8
    ctrl1._reset_drop_check()
    ctrl1._enter("DELIVER", "VERIFY", "prop_unstuck_verify", sc.VERIFY_HOLD_S)

    z_197 = _zone(43, 330, 711, 719)
    g_197 = _det_cx(CID_ORDINARY, 520, 440, 89, 351, 0.61)
    z_198 = _zone(167, 295, 1222, 669)
    g_198 = _det_cx(CID_ORDINARY, 560, 382, 72, 309, 0.82)
    z_clear = _zone(212, 283, 1279, 605, source="merged")
    g_in_left = _det_cx(CID_ORDINARY, 610, 372, 69, 304, 0.82)
    # 压在中隔板上的绿块 (cx=760, from_left=0.295m) 必须严格不予确认
    g_on_divider = _det_cx(CID_ORDINARY, 760, 372, 69, 304, 0.78)
    assert not sc.item_in_target_bay([z_clear, g_on_divider], CID_RED_ZONE, CID_ORDINARY, off_axis_deg=-2.5)

    # 前 0.36s 仍在退下紫边稳像，t=1.52s (0.52s > 旧 0.35s) 拿到第 1 帧 hit=True，压哨顺延在 t=1.58s 拿满第 2 帧确认！
    _step(ctrl1, 1.20, [z_197, g_197], yaw=-3.0)
    _step(ctrl1, 1.38, [z_198], yaw=-2.8)
    _step(ctrl1, 1.52, [z_clear, g_in_left], yaw=-2.5)
    assert ctrl1.phase == "VERIFY" and ctrl1.slot_hits == 1
    _step(ctrl1, 1.58, [z_clear, g_in_left], yaw=-2.4)
    assert ctrl1.drop_verified is True and ctrl1.phase == "UTURN"

    # 场景 B：[0437..0440] RECOVER:BACK 退完车身歪到 yaw=-48.5°（3 号区红方正对角为 0°），必须先转回正对范围确认！
    ctrl2 = Stage2Controller()
    ctrl2.opening_done = True
    _step(ctrl2, 1.0, [], yaw=-48.5)
    ctrl2.carrying_cid, ctrl2.carrying_cids = CID_ORDINARY, (CID_ORDINARY,)
    ctrl2.retreat_yaw = -24.0
    ctrl2._reset_drop_check()
    ctrl2._enter("DELIVER", "VERIFY", "prop_unstuck_verify", sc.VERIFY_HOLD_S)

    yaw = -48.5
    t = 1.0
    while ctrl2.phase == "VERIFY" and t < 2.6:
        t += 0.05
        dets = [z_clear, g_in_left] if abs(yaw) <= 20.0 else [_zone(375, 340, 1279, 713)]
        cmd = _step(ctrl2, t, dets, yaw=yaw)
        if cmd.mode == sc.CTRL_MODE_TURN_YAW:
            err = sc.wrap_yaw_deg(cmd.target_yaw_deg - yaw)
            yaw = sc.wrap_yaw_deg(yaw + max(-6.0, min(6.0, err)))
    assert ctrl2.drop_verified is True and ctrl2.phase == "UTURN"


def test_unlocked_prefers_orange_and_black_over_closer_centered_green():
    """首绿解锁后，视野中同时有不拥挤的橙块、黑块与更近更居中的绿块时，必须优先选高分橙/黑块。"""
    # 橙块在左侧 (cx=180, y2=405)、黑块在左中 (cx=390, y2=395)，绿块正中且更近 (cx=615, y2=445)
    # 15 分橙块应压过正中 5 分绿块；若只有黑块与正中绿块，10 分黑块也应压过 5 分绿块
    clean_three = [
        _det_cx(CID_CASUALTY, 180, 405, 140, 295, 0.92),
        _det_cx(CID_CORE, 390, 395, 72, 335, 0.88),
        _det_cx(CID_ORDINARY, 615, 445, 110, 335, 0.90),
    ]
    picked3 = choose_target(clean_three, need_first_green=False)
    assert picked3 is not None and picked3["cid"] == CID_CASUALTY

    black_vs_green = [
        _det_cx(CID_CORE, 260, 385, 72, 320, 0.86),
        _det_cx(CID_ORDINARY, 615, 445, 110, 335, 0.90),
    ]
    picked_bg = choose_target(black_vs_green, need_first_green=False)
    assert picked_bg is not None and picked_bg["cid"] == CID_CORE

    # 近中距侧方 (y2=545 >= 460, cx=1080) 的干净黑/橙块也绝不能因旧 |cx-640|<=300 盲区被无视
    near_side_black = [_det_cx(CID_CORE, 1080, 545, 95, 450, 0.88)]
    assert choose_target(near_side_black, need_first_green=False) is not None


def test_clean_orange_and_black_not_aborted_by_side_blue_or_oblique_opponent_zone():
    """16:23 日志 [0687]、[0708..0710]、[0770]、[0793..0795]、[0913]：消除对橙/黑块的五类误杀与误打断。"""
    # 1. [0687] 正前方橙块 @(756,358)，侧方 20cm 走廊外蓝块 @(1000,400) -> 不误杀橙块
    dets_687 = [
        _det_cx(CID_HAZARD, 430, 448, 91, 359, 0.90),
        _det_cx(CID_CASUALTY, 756, 358, 81, 293, 0.89),
        _det_cx(CID_ORDINARY, 979, 425, 78, 350, 0.80),
        _det_cx(CID_CORE, 578, 442, 49, 395, 0.66),
        _det_cx(CID_HAZARD, 1000, 400, 75, 329, 0.36),
    ]
    p_687 = choose_target(dets_687, need_first_green=False)
    assert p_687 is not None and p_687["cid"] == CID_CASUALTY

    # 2. [0913] 正前方黑块 @(669,412)，侧方 21cm 走廊外蓝块 @(984,430) -> 不误杀黑块
    dets_913 = [
        _det_cx(CID_HAZARD, 984, 430, 91, 328, 0.93),
        _det_cx(CID_ORDINARY, 938, 399, 81, 306, 0.89),
        _det_cx(CID_HAZARD, 45, 426, 88, 318, 0.83),
        _det_cx(CID_CORE, 669, 412, 54, 360, 0.64),
    ]
    p_913 = choose_target(dets_913, need_first_green=False)
    assert p_913 is not None and p_913["cid"] == CID_CORE

    # 3. [0708..0710] 锁定右侧橙块 @(1099,554) 原地右转时，左侧蓝块 @(246,615) 不触发 approach_blue_ahead
    ctrl_turn = Stage2Controller()
    ctrl_turn.opening_done = True
    ctrl_turn.delivered_ordinary = 1
    dets_710 = [
        _det_cx(CID_HAZARD, 246, 615, 184, 428, 0.94),
        _det_cx(CID_CASUALTY, 1099, 554, 148, 380, 0.88),
        _det_cx(CID_CORE, 828, 279, 35, 249, 0.65),
    ]
    _step(ctrl_turn, 1.0, dets_710, yaw=-177.0)
    assert ctrl_turn.state == "APPROACH"
    cmd_turn = _step(ctrl_turn, 1.05, dets_710, yaw=-177.0)
    assert ctrl_turn.state == "APPROACH" and cmd_turn.mode == sc.CTRL_MODE_TURN_YAW

    # 4. [0765..0770] 已在 APPROACH 直行追正前方橙块 @(650,432) 时，最右侧车辙外蓝块 @(1077,563) 不触发 approach_blue_ahead
    ctrl_drive = Stage2Controller()
    ctrl_drive.opening_done = True
    ctrl_drive.delivered_ordinary = 1
    _step(ctrl_drive, 0.95, [_det_cx(CID_CASUALTY, 669, 396, 136, 294, 0.93)], yaw=-168.6)
    assert ctrl_drive.state == "APPROACH"
    dets_770 = [
        _det_cx(CID_HAZARD, 94, 410, 99, 316, 0.91),
        _det_cx(CID_CASUALTY, 650, 432, 152, 317, 0.88),
        _det_cx(CID_ORDINARY, 1002, 494, 102, 373, 0.88),
        _det_cx(CID_HAZARD, 1077, 563, 172, 392, 0.86),
        _det_cx(CID_CORE, 482, 469, 68, 397, 0.61),
    ]
    cmd_drv = _step(ctrl_drive, 1.00, dets_770, yaw=-169.8)
    assert ctrl_drive.state == "APPROACH" and cmd_drv.speed_pwm > 0
    assert ctrl_drive.target is not None and ctrl_drive.target["cid"] == CID_CASUALTY

    # 5. [0793..0795] 正前方中场黑块 @(606,415)，斜右侧远端蓝安全区 [752..1276, y2=421] -> 不触发 opponent_zone 打断
    ctrl_opp = Stage2Controller()
    ctrl_opp.opening_done = True
    ctrl_opp.delivered_ordinary = 1
    dets_795 = [
        _det_cx(CID_CORE, 606, 415, 59, 358, 0.68),
        _zone(752, 214, 1276, 421, cid=CID_BLUE_ZONE),
    ]
    _step(ctrl_opp, 1.0, dets_795, yaw=-144.3)
    assert ctrl_opp.state == "APPROACH"
    _step(ctrl_opp, 1.05, dets_795, yaw=-144.3)
    assert ctrl_opp.state == "APPROACH" and ctrl_opp.target["cid"] == CID_CORE
