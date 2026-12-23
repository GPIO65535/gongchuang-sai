"""2026-12-22 20:07 实车复盘的回归测试。坐标取自当时日志，真实结果以同步录像为准。"""

from __future__ import annotations

import pytest

from pi_stage2.stage2_controller import (
    PLOW_CLOSE_DEG,
    PLOW_PRELIFT_DEG,
    RETREAT_PWM,
    Stage2Controller,
    choose_target,
)
from pi_stage2.vision_pipeline import (
    CID_CASUALTY,
    CID_CORE,
    CID_HAZARD,
    CID_ORDINARY,
    CID_RED_ZONE,
    complete_half_zone,
    item_in_target_bay,
)
from pi_stage2.uart_mcu import CTRL_MODE_TURN_YAW
from sim_match import Block, MatchSim


def _box(cid, x1, y1, x2, y2, **kw):
    return dict(cid=cid, x1=x1, y1=y1, x2=x2, y2=y2, score=0.9, source="yolo", div_xy=None, **kw)


def _green(*xyxy):
    return _box(CID_ORDINARY, *xyxy)


def _step(ctrl, now, dets=(), yaw=0.0):
    return ctrl.step(now, list(dets), mcu_yaw_deg=yaw, mcu_state="STAGE2_PILOT", mcu_zone=3, alliance="red")


def _deliver(ctrl, phase, t0, deadline, cid=CID_ORDINARY):
    ctrl.state, ctrl.phase, ctrl.t0, ctrl.deadline = "DELIVER", phase, t0, deadline
    ctrl.carrying_cid, ctrl.carrying_cids = cid, (cid,)
    ctrl._prev_step_t = None


def _sim(blocks, *, x=-0.165, y=0.2, yaw=0.0, phase="APPROACH_ZONE", speed=1.6):
    """红方、车在己方安全区前；blocks 用场地坐标（区前沿 y=1.14，左舱 x<0）。"""
    sim = MatchSim(0, "red", full_speed_mps=speed)
    sim.x, sim.y, sim.yaw, sim.blocks = x, y, yaw, blocks
    sim.gate_closed = any(b.held for b in blocks)
    _deliver(sim.ctrl, phase, 0.0, 6.0)
    sim.ctrl.mcu_zone, sim.ctrl.alliance = 3, "red"
    return sim


def _watch(sim, seconds):
    """运行仿真，返回依次出现的 (phase, reason)。"""
    step, seen = sim.ctrl.step, []

    def spy(now, dets, **kw):
        cmd = step(now, dets, **kw)
        key = (sim.ctrl.phase, sim.ctrl.reason)
        if not seen or seen[-1] != key:
            seen.append(key)
        return cmd

    sim.ctrl.step = spy
    sim.run(seconds)
    return seen


# ---------------------------------------------------------------- 入舱确认：以录像为准
@pytest.mark.parametrize("yaw, zone, greens", [
    # 24.3s 卸货：停在坡前
    (21.1, (524, 256, 1280, 380), [(804, 332, 900, 436), (372, 324, 492, 436)]),
    (20.1, (575, 218, 1275, 327), [(754, 274, 818, 337), (452, 266, 532, 337)]),
    # 34.4s 卸货：两块都压在围栏上
    (18.0, (504, 240, 1280, 396), [(761, 268, 833, 360), (636, 262, 708, 343), (369, 294, 471, 386)]),
    (17.9, (528, 216, 1213, 312), [(642, 231, 702, 297), (744, 240, 800, 305), (436, 258, 512, 325)]),
    # 57.9s 卸货：空框把两块顶到隔板和右舱边
    (7.5, (124, 272, 1028, 548), [(142, 344, 270, 479), (366, 375, 506, 528), (46, 340, 150, 461)]),
    (7.5, (404, 224, 840, 308), [(426, 231, 488, 301), (334, 227, 402, 296), (544, 248, 600, 312)]),
])
def test_blocks_on_or_before_the_rim_are_not_confirmed(yaw, zone, greens):
    dets = [_box(CID_RED_ZONE, *zone), *(_green(*g) for g in greens)]
    assert not item_in_target_bay(dets, CID_RED_ZONE, CID_ORDINARY, off_axis_deg=yaw)


def test_blocks_really_inside_are_confirmed():
    """82.5s 和 98.4s 两次绿块确实进了左舱，当时都没确认，首绿始终没解锁。"""
    zone = dict(_box(CID_RED_ZONE, 332, 276, 1280, 440), div_xy=(831, 358))    # 右侧被画面切掉
    greens = [_green(670, 337, 802, 469), _green(638, 276, 718, 350), _green(156, 466, 376, 693)]
    assert item_in_target_bay([zone, *greens], CID_RED_ZONE, CID_ORDINARY, off_axis_deg=-7.0)

    half = complete_half_zone(_box(CID_RED_ZONE, 514, 271, 1248, 579), "left", 10.9)    # 只框到左半舱
    greens = [_green(1050, 445, 1278, 698), _green(616, 364, 728, 456), _green(900, 312, 1004, 406)]
    assert item_in_target_bay([half, *greens], CID_RED_ZONE, CID_ORDINARY, off_axis_deg=10.9)
    # 左右只靠过时的记忆推断时，不能用来确认
    assert not item_in_target_bay(
        [dict(half, half_sure=False), *greens], CID_RED_ZONE, CID_ORDINARY, off_axis_deg=10.9
    )


# ---------------------------------------------------------------- 推坡
@pytest.mark.parametrize("speed", [1.2, 1.6, 2.0])
def test_push_stops_by_distance_so_the_block_clears_the_rim(speed):
    """24.3s、34.4s：按时长或 y2 停推，物块留在坡前或围栏上。车快车慢都要整块过围栏。"""
    green = Block(CID_ORDINARY, -0.165, 0.45, held=True)
    sim = _sim([green], speed=speed)
    seen = _watch(sim, 6.0)
    assert ("UNLOAD", "pushed_inside") in seen
    assert sim._in_bay(green)


def test_block_left_on_the_rim_is_pushed_in_unless_a_hazard_is_near():
    for hazard, pushed in ((None, True), (Block(CID_HAZARD, -0.02, 1.02), False)):
        green = Block(CID_ORDINARY, -0.165, 1.15)
        sim = _sim([green] + ([hazard] if hazard else []), y=0.60, phase="VERIFY")
        sim.ctrl.deadline = 0.35
        reasons = [r for _, r in _watch(sim, 3.0)]
        assert ("repush_stranded" in reasons) is pushed
        assert sim._in_bay(green) is pushed and sim.hazard_in_zone_t is None


# ---------------------------------------------------------------- 倒车重试不丢货
def test_retry_backs_off_with_the_plow_down_and_checks_the_load():
    """47.5s：灰框抬在 75 度倒车，两块绿留在原地，之后一直空框送货。"""
    ctrl = Stage2Controller()
    _deliver(ctrl, "APPROACH_ZONE", 1.0, 7.0)
    ctrl.plow_prelifted, ctrl.last_zone_box = True, _box(CID_RED_ZONE, 400, 260, 1100, 450)    # 框还没到紫边
    ctrl.now = 1.0
    cmd = ctrl._handle_deliver_retry("zone_half_unknown")
    assert cmd.speed_pwm == 0 and cmd.plow_deg == PLOW_CLOSE_DEG      # 先落框
    assert _step(ctrl, 1.2).speed_pwm == RETREAT_PWM
    _step(ctrl, 1.8)
    assert ctrl.phase == "LOAD_CHECK" and ctrl.is_low_cam
    t = 1.8
    while ctrl.phase == "LOAD_CHECK" and t < 3.0:
        t += 0.05
        _step(ctrl, t)
    assert (ctrl.state, ctrl.reason, ctrl.carrying_cid) == ("SCAN", "load_lost", None)


def test_retry_keeps_the_plow_up_only_when_it_is_over_the_rim():
    ctrl = Stage2Controller()
    _deliver(ctrl, "APPROACH_ZONE", 1.0, 7.0)
    ctrl.plow_prelifted, ctrl.last_zone_box, ctrl.now = True, _box(CID_RED_ZONE, 200, 300, 1100, 560), 1.0
    cmd = ctrl._handle_deliver_retry("ramp_recheck")
    assert cmd.speed_pwm == RETREAT_PWM and cmd.plow_deg == PLOW_PRELIFT_DEG


# ---------------------------------------------------------------- 左右舱
def test_half_zone_side_survives_turning_and_driving():
    """43~58s：车一转，右半舱就被改判成左半舱，来回折腾 15 秒。改用里程记住安全区位置。"""
    sim = MatchSim(0, "red")
    sim.x, sim.y, sim.blocks = 0.1, 0.1, []
    ctrl, sides = sim.ctrl, []
    _deliver(ctrl, "APPROACH_ZONE", 0.0, 99.0)
    for i in range(34):
        ctrl.phase, ctrl.t0, ctrl.deadline = "APPROACH_ZONE", 0.03 * i, 99.0
        sim.yaw, dets = -5.0 + i, []
        for z in sim.view(False):
            half = dict(z, x1=z["div_xy"][0], div_xy=None) if i > 10 and z["div_xy"] else z    # 只剩右半边
            dets.append(half)
        _step(ctrl, 0.03 * (i + 1), dets, sim.yaw)
        sides += [d.get("half") for d in ctrl.dets if d["cid"] == CID_RED_ZONE and i > 10]
    assert sides.count("right") > 18 and "left" not in sides


# ---------------------------------------------------------------- 蓝块（进区即本轮结束）
def test_turn_does_not_sweep_a_remembered_hazard():
    """78.5s：绕行后回转，框把蓝块扫到右前轮旁，一路带到紫边。"""
    for blue, sweeps in (((0.30, 0.10), True), ((-0.25, -0.45), False)):    # 蓝块（前, 左）在回转扫过的一侧、另一侧
        ctrl = Stage2Controller()
        _step(ctrl, 1.0)
        ctrl.yaw = -80.0                                                      # 车头朝右，要左转回家
        ctrl.home_rim = (ctrl._along_home(ctrl.odo_x, ctrl.odo_y) + 0.50, 1.0, ctrl.odo_path)
        x, y = ctrl._to_world((blue[0], -blue[1]))
        ctrl.item_mem = [dict(cid=CID_HAZARD, x=x, y=y, t=1.0, skip=-1e9, miss=0)]
        ctrl.carrying_cid, ctrl.carrying_cids = CID_ORDINARY, (CID_ORDINARY,)
        cmd = ctrl._guard_turn(ctrl._start_deliver("detour_resume"))
        turns_home = cmd.mode == CTRL_MODE_TURN_YAW and ctrl.state == "DELIVER"
        assert turns_home is not sweeps


def test_hazard_seen_on_the_way_forces_a_side_check_before_the_ramp():
    ctrl = Stage2Controller()
    _deliver(ctrl, "APPROACH_ZONE", 1.0, 7.0)
    zone = dict(_box(CID_RED_ZONE, 380, 215, 1180, 370), div_xy=(780, 290))
    ctrl.hazard_close_t = 1.0
    _step(ctrl, 1.1, [zone])
    assert (ctrl.phase, ctrl.reason) == ("LOAD_CHECK", "hazard_side_check")
    beside = _box(CID_HAZARD, 1130, 500, 1270, 640)
    t = 1.1
    while ctrl.phase == "LOAD_CHECK" and t < 2.5:
        t += 0.05
        _step(ctrl, t, [beside])
    assert (ctrl.phase, ctrl.reason) == ("DETOUR_BACK", "hazard_beside")


# ---------------------------------------------------------------- 其他失分点
def test_wrong_item_ahead_is_never_carried_up_the_ramp():
    """24.3s：送绿块时框前还顶着一个橙块，会被推进物资舱。"""
    ctrl = Stage2Controller()
    _deliver(ctrl, "APPROACH_ZONE", 1.0, 7.0)
    zone = dict(_box(CID_RED_ZONE, 380, 215, 1180, 370), div_xy=(780, 290))
    orange = _box(CID_CASUALTY, 560, 340, 740, 440)
    for i in range(3):
        _step(ctrl, 1.1 + 0.04 * i, [zone, orange])
    assert (ctrl.phase, ctrl.reason) == ("DETOUR_BACK", "wrong_item_ahead")
    _deliver(ctrl, "APPROACH_ZONE", 2.0, 8.0)
    for i in range(3):
        _step(ctrl, 2.1 + 0.04 * i, [zone, orange])
    assert ctrl.reason == "wrong_item_ahead"      # 正式规则：首次多带一块本轮就结束，绕过一次也不能放行


def test_higher_value_item_is_preferred_at_equal_distance():
    green, black = _green(300, 330, 360, 390), _box(CID_CORE, 610, 330, 670, 390)
    orange = _box(CID_CASUALTY, 900, 330, 1000, 390)
    black_side = _box(CID_CORE, 920, 330, 980, 390)
    assert choose_target([green, orange], False) is orange
    assert choose_target([green, black_side], False) is black_side
    assert choose_target([green, black, orange], True) is green      # 首绿未解锁时只抓绿


def test_locked_target_is_kept_while_turning():
    """两个绿块得分接近时，转向中不能来回换目标。"""
    near, far = _green(610, 330, 660, 394), _green(360, 250, 410, 306)
    blocker = _box(CID_CASUALTY, 680, 466, 780, 530)
    assert choose_target([near, far, blocker], True) is far
    assert choose_target([near, far, blocker], True, current=near) is near


def test_speed_estimate_adapts_to_the_real_car():
    fast = _sim([Block(CID_ORDINARY, -0.165, -0.35, held=True)], y=-0.6, speed=2.1)
    fast.run(2.0)
    slow = _sim([Block(CID_ORDINARY, -0.165, -0.35, held=True)], y=-0.6, speed=1.2)
    slow.run(2.0)
    assert fast.ctrl.speed_scale > 1.05 > 0.95 > slow.ctrl.speed_scale


def test_oblique_entry_steps_sideways_instead_of_repeating_the_same_angle():
    green = Block(CID_ORDINARY, 0.15, 0.55, held=True)
    sim = _sim([green], x=0.42, y=0.30, yaw=38.0)
    phases = [p for p, _ in _watch(sim, 14.0)]
    assert {"SIDE_DRIVE", "DETOUR_SIDE"} & set(phases)
    assert sim._in_bay(green)


def test_target_out_of_reach_is_skipped_after_a_timeout():
    """仿真发现：蓝块在画面边缘时隐时现，车在两个绿块之间来回抖到终场。"""
    ctrl = Stage2Controller()
    _step(ctrl, 1.0)
    green = _green(600, 250, 640, 281)
    ctrl._start_approach(green)
    ctrl.t0 -= 4.0
    _step(ctrl, 1.1, [green])
    assert ctrl.reason == "approach_timeout" and ctrl._is_avoided(green)


def test_zone_slivers_and_steep_views_never_confirm():
    half = complete_half_zone(_box(CID_RED_ZONE, 205, 261, 470, 438), "left", 15.7)    # 只有 0.2m 长的碎片
    inside = _green(420, 300, 480, 380)
    assert not item_in_target_bay([half, inside], CID_RED_ZONE, CID_ORDINARY, off_axis_deg=15.7)
    zone = dict(_box(CID_RED_ZONE, 332, 276, 1280, 440), div_xy=(831, 358), full_sure=True)
    assert not item_in_target_bay([zone, _green(638, 276, 718, 350)], CID_RED_ZONE, CID_ORDINARY, off_axis_deg=-33.0)
    # 离得太远时像素误差太大，也不确认
    far = dict(_box(CID_RED_ZONE, 320, 180, 960, 320), div_xy=(640, 250))
    assert not item_in_target_bay([far, _green(455, 230, 510, 290)], CID_RED_ZONE, CID_ORDINARY)


def test_unconfirmed_first_green_is_checked_again_instead_of_idling():
    """99~127s：左舱里已有绿块却没确认，场上只剩黑、橙，空转 25 秒到终止。"""
    ctrl = Stage2Controller()
    _step(ctrl, 1.0)
    ctrl.green_unverified, ctrl.green_unverified_t = True, -30.0
    ctrl.state, ctrl.phase, ctrl.t0, ctrl.deadline = "SCAN", "LOOK", 1.0, 1.1
    _step(ctrl, 1.2)
    assert ctrl.revisiting and ctrl.delivered_ordinary == 0      # 只是回去看，不直接记成功

    green = Block(CID_ORDINARY, -0.165, 1.28)
    sim = _sim([green], y=0.0, phase="TURN_HOME")
    sim.ctrl.now = 0.0
    sim.ctrl._start_revisit()
    sim.run(6.0)
    assert sim.ctrl.delivered_ordinary == 1
    empty = _sim([], y=0.0, phase="TURN_HOME")
    empty.ctrl._start_revisit()
    empty.run(6.0)
    assert empty.ctrl.delivered_ordinary == 0
