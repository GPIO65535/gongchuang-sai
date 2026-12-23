"""绕行选路、舱门前直推与横推、转向守门、推不动退开的回归测试。

场地坐标：u 朝己方区，v 朝右；下面的物块都用（类别, 离己方区前沿的距离, 相对安全区中线的横向位置）表示。
"""

from __future__ import annotations

import math

import pytest

from pi_stage2 import stage2_controller as sc
from pi_stage2.stage2_controller import PLOW_OPEN_DEG, Stage2Controller, compute_home_zone_yaw
from pi_stage2.vision_pipeline import CID_CASUALTY, CID_CORE, CID_HAZARD, CID_ORDINARY
from sim_match import Block, PileSim
from test_pile_and_delivery import _at, _step, _watch, _zone

GREEN, BLACK, ORANGE, BLUE = CID_ORDINARY, CID_CORE, CID_CASUALTY, CID_HAZARD
LEFT = -0.165        # 物资舱中线


def _ctrl(gap=1.2, items=(), *, side=0.0, off=0.0, green_done=True, carrying=None):
    """车离前沿 gap 米、偏离安全区中线 side 米、车头偏左 off 度，记忆里有 items。"""
    ctrl = Stage2Controller()
    _step(ctrl, 1.0, [_zone(gap, left=-0.33 - side)])
    ctrl.yaw = compute_home_zone_yaw(ctrl.mcu_zone, ctrl.alliance) + off
    ctrl.delivered_ordinary = int(green_done)
    rim_u, left_v = ctrl._home_frame()
    ctrl.item_mem = []
    h = math.radians(compute_home_zone_yaw(ctrl.mcu_zone, ctrl.alliance))
    for cid, before, v in items:
        u, v = rim_u - before, left_v + 0.33 + v
        x, y = -math.sin(h) * u + math.cos(h) * v, math.cos(h) * u + math.sin(h) * v
        ctrl.item_mem.append(dict(cid=cid, x=x, y=y, t=1.0, skip=-1e9, miss=0))
    ctrl.door_open.clear()
    if carrying is not None:
        ctrl.state, ctrl.carrying_cid, ctrl.carrying_cids = "DELIVER", carrying, (carrying,)
    return ctrl


# ---------------------------------------------------------------- 绕行
WALL = [(ORANGE, 0.60, v) for v in (-0.40, -0.30, -0.20, -0.10, 0.0)]


def test_detour_goes_round_the_pile_and_ends_in_a_clean_lane():
    ctrl = _ctrl(1.4, WALL, side=LEFT, carrying=GREEN, green_done=False)
    leg = ctrl._plan_leg()
    assert leg is not None and ctrl.route_cost < sc.ROUTE_BLOCKED_S
    assert abs(ctrl._off_axis_deg(leg[0])) > 15.0                          # 不正对着堆往前开
    assert abs(ctrl._off_axis_deg(ctrl.route_yaw)) <= sc.ROUTE_LANE_DEG    # 最后一段基本正对舱门


@pytest.mark.parametrize("shift", [-0.06, 0.06])
def test_detour_keeps_the_side_it_has_chosen(shift):
    """原来每走一段就重新挑一次边，来回横穿，一趟十几秒送不到。"""
    ctrl = _ctrl(1.4, WALL, side=LEFT, carrying=GREEN, green_done=False)
    first = ctrl._off_axis_deg(ctrl._plan_leg()[0])
    for m in ctrl.item_mem:      # 物块位置估计抖动几厘米，两侧的长短略有变化
        m["x"] += shift * math.cos(math.radians(ctrl.yaw))
        m["y"] += shift * math.sin(math.radians(ctrl.yaw))
    second = ctrl._off_axis_deg(ctrl._plan_leg()[0])
    assert first * second > 0.0


def test_fully_blocked_door_is_checked_once_then_given_up():
    """记忆里的障碍常常不准，先开过去看；亲眼见到被挡住、仍无路可走才放弃。"""
    wall = [(ORANGE, 0.12, v) for v in (-0.45, -0.35, -0.25, -0.15, -0.05, 0.05)]
    ctrl = _ctrl(1.4, wall, side=LEFT, carrying=GREEN, green_done=False)
    ctrl._start_deliver("test")
    assert ctrl.state == "DELIVER"
    ctrl.deliver_detours = 1
    cmd = ctrl._start_deliver("test")
    assert ctrl.state == "RECOVER" and ctrl.reason == "deliver_blocked" and cmd.speed_pwm <= 0


@pytest.mark.parametrize("offset, clean", [(0.20, False), (0.30, True)])
def test_lane_keeps_the_same_distance_to_blue_as_the_ramp_check(offset, clean):
    """选路放行、上坡前又被拦下，会反复绕圈；两处对蓝块的留宽必须一致。"""
    ctrl = _ctrl(1.0, [(BLUE, 0.40, LEFT - offset)], side=LEFT, carrying=GREEN)
    assert (ctrl._plan_leg() is None and ctrl.route_cost < sc.ROUTE_BLOCKED_S) is clean


@pytest.mark.parametrize("ahead, blocked", [(2, False), (3, True)])
def test_no_more_than_three_blocks_enter_in_one_trip(ahead, blocked):
    """一次送进去超过 3 个，本轮就结束；框里 1 个再加前面顶着的也要算。"""
    ctrl = _ctrl(0.75, carrying=BLACK, side=LEFT)
    ctrl.carrying_n = 1
    zone = _zone(0.75, left=-0.165)
    ctrl.dets = [zone, *(_at(BLACK, 0.48, -0.06 + 0.06 * i) for i in range(ahead))]
    assert (ctrl._wrong_item_ahead(zone) is not None) is blocked


# ---------------------------------------------------------------- 舱门前：直推
@pytest.mark.parametrize("green_done, items, pushed", [
    (False, [(GREEN, 0.15, LEFT)], True),                                             # 首绿只有一块，直接推
    (False, [(GREEN, 0.15, LEFT), (GREEN, 0.15, LEFT + 0.07)], False),               # 首次只能 1 个
    (False, [(BLACK, 0.15, LEFT)], False),
    (True, [(GREEN, 0.15, LEFT), (BLACK, 0.15, LEFT + 0.06), (BLACK, 0.2, LEFT)], True),
    (True, [(BLACK, 0.15, LEFT + 0.05 * i) for i in (-1, 0, 1)] + [(GREEN, 0.21, LEFT)], False),   # 4 个，超了
    (True, [(GREEN, 0.15, LEFT), (ORANGE, 0.15, LEFT + 0.07)], False),               # 混着伤员
    (True, [(GREEN, 0.15, LEFT), (BLUE, 0.20, LEFT + 0.10)], False),                 # 混着蓝块
    (True, [(ORANGE, 0.15, -LEFT)], True),                                            # 伤员舱前只有一个伤员
    (True, [(ORANGE, 0.15, -LEFT), (ORANGE, 0.15, -LEFT + 0.08)], False),
    (True, [(GREEN, 0.15, -LEFT)], False),                                            # 放错侧，不能推
])
def test_only_a_legal_load_is_pushed_straight_in(green_done, items, pushed):
    ctrl = _ctrl(1.0, items, green_done=green_done)
    cmd = ctrl._start_push_in()
    assert (cmd is not None) is pushed
    if pushed:
        assert ctrl.state == "DELIVER" and ctrl.revisiting


def test_push_in_really_lands_in_the_bay():
    sim = PileSim(1, "red", full_speed_mps=1.4)
    green = Block(GREEN, LEFT, 0.98)
    sim.blocks, sim.speed = [green], {id(green): (0.0, 0.0)}
    sim.x, sim.y, sim.yaw = LEFT, 0.2, 0.0
    seen = [r for _, r in _watch(sim, 14.0)]
    assert "push_in" in seen and sim._in_bay(green) and sim.first_green_t is not None


# ---------------------------------------------------------------- 舱门前：横着推开
MIXED = [(ORANGE, 0.40, LEFT - 0.07), (BLACK, 0.40, LEFT), (BLUE, 0.42, LEFT + 0.07), (ORANGE, 0.45, LEFT)]


def test_mixed_pile_is_pushed_sideways_with_the_plate():
    ctrl = _ctrl(1.2, MIXED, green_done=False)
    gap, start, end = ctrl._plan_doze(False)
    assert abs(gap - 0.41) < 0.12 and abs(start - end) > 0.6      # 平行于围栏、横穿整个舱门
    assert ctrl._start_doze(False).plow_deg == PLOW_OPEN_DEG
    assert ctrl.state == "RAM" and ctrl.phase.startswith("DOZE")


@pytest.mark.parametrize("blue_gap", [0.10, 0.16, 0.20, 0.24, 0.27])
def test_blue_close_to_the_rim_is_never_pushed_sideways(blue_gap):
    """蓝块一碰到围栏本轮就结束：离围栏近的，要么整条平推带都碰不到它，要么不推。"""
    ctrl = _ctrl(1.2, [*MIXED[:2], (BLUE, blue_gap, LEFT)], green_done=False)
    plan = ctrl._plan_doze(False)
    assert plan is None or plan[0] - blue_gap >= sc.DOZE_EDGE_M
    alone = _ctrl(1.2, [(ORANGE, 0.22, LEFT), (BLUE, 0.22, LEFT + 0.07)], green_done=False)
    assert alone._plan_doze(False) is None


def test_failed_approach_to_the_start_point_is_replanned_not_repeated():
    ctrl = _ctrl(1.2, MIXED, green_done=False)
    ctrl._start_doze(False)
    ctrl.item_mem = []                                 # 到跟前发现已经没有要推的了
    ctrl._doze_failed("doze_blocked")
    assert ctrl.state == "SCAN" and ctrl._start_doze(False) is None      # 冷却期内不再原样重来


def test_sideways_push_opens_the_door_without_breaking_a_rule():
    sim = PileSim(1, "red", full_speed_mps=1.4)
    pile = [Block(c, v, 1.14 - gap) for c, gap, v in MIXED]
    green = Block(GREEN, -0.55, -0.20)
    sim.blocks = [*pile, green]
    sim.speed = {id(b): (0.0, 0.0) for b in sim.blocks}
    sim.x, sim.y, sim.yaw = LEFT, -0.35, 0.0
    phases = [p for p, _ in _watch(sim, 60.0)]
    assert "DOZE" in phases
    assert sim.hazard_in_zone_t is None and not sim.violations
    assert sim._in_bay(green)


def test_target_whose_door_is_open_is_taken_first():
    """橙块分高，但伤员舱被堵着：先抓能送进去的黑块。"""
    blockers = [(BLUE, 0.25, -LEFT + v) for v in (-0.12, 0.0, 0.12)]
    for items, want in ((blockers, BLACK), ((), ORANGE)):
        ctrl = _ctrl(1.6, items, side=0.0)
        ctrl.dets = [_at(BLACK, 0.60, -0.25), _at(ORANGE, 0.60, 0.25)]
        assert ctrl._pick_target()[0]["cid"] == want


# ---------------------------------------------------------------- 转向守门
@pytest.mark.parametrize("gap, blue, sweeps", [
    (0.50, (0.35, 0.20), True),       # 贴着己方区，蓝块在转过去的一侧
    (0.50, (0.55, -0.45), False),     # 在另一侧，扫不到
    (1.10, (0.95, 0.30), False),      # 离两个安全区都远，扫到也带不进去
])
def test_turn_near_a_zone_does_not_sweep_blue_in(gap, blue, sweeps):
    """车头朝右 80 度要左转回家：蓝块在车头左前方就会被灰框一路带到紫边。"""
    ctrl = _ctrl(gap, [(BLUE, *blue)], off=-80.0, side=0.0)
    home = compute_home_zone_yaw(ctrl.mcu_zone, ctrl.alliance)
    assert ctrl._turn_sweeps_in(home, plow_deg=sc.PLOW_CLOSE_DEG) is sweeps


def test_blue_touching_the_body_counts_up_to_the_frame_tip():
    """散块仿真：蓝块贴着车侧，转完一放框就被顶到框尖外，压上围栏，本轮结束。"""
    ctrl = _ctrl(0.51, [(BLUE, 0.20, 0.13)], off=90.0, side=0.0)
    m = ctrl.item_mem[0]
    m["x"], m["y"] = ctrl._to_world((-0.27, 0.28))      # 仿真出事前控制器记住的位置：右后方
    home = compute_home_zone_yaw(ctrl.mcu_zone, ctrl.alliance)
    assert ctrl._turn_sweeps_in(home - 16.0, plow_deg=PLOW_OPEN_DEG)


def test_pushed_block_moves_in_memory_too():
    square = ((-0.1, -0.1), (0.1, -0.1), (0.1, 0.1), (-0.1, 0.1))
    square = square if sc.push_out(square, (0.09, 0.0), 0.02) != (0.09, 0.0) else square[::-1]
    f, r = sc.push_out(square, (0.09, 0.0), 0.02)
    assert f == pytest.approx(0.12) and r == pytest.approx(0.0)
    assert sc.push_out(square, (0.30, 0.0), 0.02) == (0.30, 0.0)


# ---------------------------------------------------------------- 推不动
@pytest.mark.parametrize("real_mps, stalled", [(0.0, True), (0.8, False)])
def test_pushing_against_something_unseen_backs_off(real_mps, stalled):
    """模型不认识对方的车：一直往前开、远处安全区却不靠近，就退开换方向，不能一直顶着。"""
    ctrl = _ctrl(1.9, carrying=GREEN)
    ctrl.phase, ctrl.t0, ctrl.deadline = "DETOUR", 1.0, 9.0
    ctrl.heading, ctrl.route_m = ctrl.yaw, 3.0
    reasons, now, gap = set(), 1.0, 1.9
    while now < 2.6:
        now += 0.04
        gap -= 0.04 * real_mps
        ctrl.last_cmd = sc.replace(
            ctrl.last_cmd, mode=sc.CTRL_MODE_DRIVE_YAW, speed_pwm=9000, cam_deg=sc.CAM_UP_DEG
        )
        ctrl.now = ctrl.frame_t = now
        ctrl._cam_ready_t, ctrl.dets = 0.0, [_zone(gap)]
        ctrl.odo_signed += 0.04 * 0.8
        reasons.add(ctrl._drive_stalled())
    assert (True in reasons) is stalled


def test_stall_while_carrying_keeps_the_load_and_backs_off():
    ctrl = _ctrl(1.5, carrying=GREEN)
    cmd = ctrl._start_stall_escape()
    assert ctrl.state == "DELIVER" and ctrl.carrying_cid == GREEN and cmd.speed_pwm < 0
    assert ctrl.stall_count == 1


def test_rival_car_is_not_pushed_for_long():
    """规则：接触超过 10 秒要分开放回出发区，主动进攻结束本轮。"""
    sim = PileSim(4, "blue", full_speed_mps=1.4, rival=True)
    sim.run(90.0)
    assert sim.touch_max_s < 10.0


def test_ram_blocked_by_something_unseen_is_not_repeated():
    """对方的车挡在堆前：冲了一整段堆却没变近，就退开，且一段时间内不再往这个方向冲。"""
    ctrl = _ctrl(1.9)
    pile = [_at(ORANGE, 0.80, 0.0), _at(BLACK, 0.80, 0.07), _at(GREEN, 0.86, 0.03)]
    ctrl.state, ctrl.phase, ctrl.ram_kind, ctrl.ram_depth_m = "RAM", "CHARGE", "mid", 0.4
    ctrl.dets, ctrl.frame_t, ctrl.last_seen_t = [_zone(1.9), *pile], 1.0, 1.0
    ctrl.last_pile = (640.0, int(pile[0]["y2"]))
    ctrl.ram_from_m, ctrl.ram_left_m, ctrl.ram_hit = 0.80, 0.9, False
    ctrl.ram_odo, ctrl.expired = ctrl.odo_signed, True                          # 时间已用完
    cmd = ctrl._step_charge((640.0, int(pile[0]["y2"])))
    assert ctrl.state == "RECOVER" and ctrl.reason == "drive_stall" and cmd.speed_pwm < 0
    assert any(t > ctrl.now + 3.0 for t, _ in ctrl.ram_block)


# ---------------------------------------------------------------- 不许原地干等（停满 15 秒本轮结束）
def test_guard_always_finds_a_way_out_even_if_the_zone_was_seen_long_ago():
    """仿真 500 号：太久没看到安全区就判“没有出口”，车原地停了 140 秒。"""
    ctrl = _ctrl(0.55, [(BLUE, 0.40, 0.05), (BLUE, 0.45, -0.60), (BLUE, 0.45, 0.60)], off=100.0)
    ctrl.now = 1.0 + sc.ZONE_SEEN_S + 5.0
    assert ctrl._zone_ahead_m(ctrl.yaw) is None
    cmd = ctrl._start_leave()
    assert ctrl.phase == "LEAVE" and cmd.speed_pwm != 0


def test_standing_still_too_long_forces_a_move():
    ctrl = _ctrl(1.4)
    idle, start, cmd = ctrl._cmd(), ctrl.now, None
    ctrl.still_ref = None
    while cmd is None or cmd.speed_pwm == 0:
        ctrl.now += 0.04
        cmd = ctrl._keep_moving(idle)
        assert ctrl.now - start < 8.0                # 规则上限是 15 秒，要留足余量
    assert ctrl.now - start > 5.0 and ctrl.still_count == 1


def test_real_clock_does_not_trigger_the_standstill_guard_on_the_first_frame():
    """实车时钟是开机秒数，不从 0 开始：第一帧必须照常撞堆，不能误判“停太久”。"""
    ctrl = Stage2Controller()
    pile = [_at(ORANGE, 0.80, 0.0), _at(BLACK, 0.80, 0.07), _at(GREEN, 0.86, 0.03)]
    for i in range(6):
        _step(ctrl, 2800.0 + 0.04 * i, [_zone(1.9), *pile])
    assert ctrl.state == "RAM" and ctrl.still_count == 0
    ctrl._hold("serial")
    ctrl.now += 30.0
    assert ctrl._keep_moving(ctrl._cmd()).speed_pwm == 0 and ctrl.still_count == 0


def test_pile_that_cannot_be_aimed_at_is_skipped_for_a_while():
    ctrl = _ctrl(1.9)
    ctrl.state, ctrl.phase, ctrl.expired, ctrl.ram_bearing = "RAM", "AIM", True, ctrl.yaw
    ctrl._step_ram()
    assert ctrl.reason == "ram_aim_timeout"
    assert any(t > ctrl.now and abs(b - ctrl.yaw) < 1.0 for t, b in ctrl.ram_block)


def test_same_item_is_not_picked_up_again_and_again_when_there_is_no_way_out():
    """仿真 520 号：抓起来发现走不通、放下、再抓同一块，一场重复 61 次。"""
    ctrl = _ctrl(1.6)
    green = _at(GREEN, 0.40, 0.0)
    assert not ctrl._is_avoided(green)
    x, y = ctrl._to_world((0.40, 0.0))
    ctrl.stranded_loads = [(x, y, ctrl.now)] * sc.STRANDED_MAX
    assert ctrl._is_avoided(green)
    assert not ctrl._is_avoided(_at(GREEN, 0.70, 0.30))


def test_route_moves_aside_first_when_turning_here_was_refused():
    ctrl = _ctrl(0.90, [(BLUE, 0.90, 0.35)], off=-90.0, side=0.0, carrying=GREEN)
    ctrl._start_deliver("sweep_guard", shift_first=True)
    assert (ctrl.phase == "CLEAR" and ctrl.route_shift != 0.0) or ctrl.reason == "deliver_blocked"


@pytest.mark.parametrize("seed, alliance, speed", [(500, "blue", 1.2), (710, "blue", 1.6)])
def test_car_never_stands_still_for_long(seed, alliance, speed):
    """这两个摆位以前会整场停在原地。"""
    sim = PileSim(seed, alliance, full_speed_mps=speed)
    last, worst, step = [sim.x, sim.y, sim.yaw, 0.0], [0.0], sim.ctrl.step

    def spy(now, dets, **kw):
        if math.hypot(sim.x - last[0], sim.y - last[1]) > 0.02 or abs(sc.wrap_yaw_deg(sim.yaw - last[2])) > 4.0:
            last[:] = [sim.x, sim.y, sim.yaw, now]
        worst[0] = max(worst[0], now - last[3])
        return step(now, dets, **kw)

    sim.ctrl.step = spy
    sim.run(90.0)
    assert worst[0] < 10.0


# ---------------------------------------------------------------- 夹带
def _low(cid, cx, y2=700, half=200):
    return dict(cid=cid, x1=max(0, cx - half), y1=y2 - 380, x2=min(1279, cx + half), y2=y2, score=0.9,
                source="yolo", div_xy=None)


@pytest.mark.parametrize("green_done, beside, confirmed", [
    (True, ORANGE, False),       # 伤员贴在框外侧，会和绿块一起进区
    (False, GREEN, False),       # 首次只能 1 个，多贴一个也不行
    (True, BLACK, True),         # 能同趟的不用甩
])
def test_low_look_also_checks_what_is_stuck_to_the_side_of_the_frame(green_done, beside, confirmed):
    """仿真 1118 号：低头复查时画面边上就有橙块，只查了蓝块就放行，结果混装进区。"""
    ctrl = _ctrl(1.2, carrying=GREEN, green_done=green_done)
    ctrl.phase, ctrl.t0, ctrl.expired, ctrl.last_frame_t = "LOAD_CHECK", 1.0, False, 0.0
    ctrl.dets = [_low(GREEN, 640), dict(_low(beside, 40), x2=95)]
    for i in range(4):
        if ctrl.phase != "LOAD_CHECK":
            break
        ctrl.now = ctrl.frame_t = 1.5 + 0.04 * i
        ctrl._step_load_check()
    assert (ctrl.reason == "load_confirmed") is confirmed
    assert confirmed or ctrl.reason == "wrong_item_beside"


def test_blocks_hidden_under_the_nose_still_count_towards_the_limit():
    """仿真 1115 号：框里 2 块，车头外侧又带着 2 块，靠近后出了画面就没再计数。"""
    ctrl = _ctrl(0.75, side=LEFT, carrying=GREEN)
    ctrl.carrying_n, ctrl.carry_t, ctrl.now = 2, 1.0, 4.0
    for n, blocked in ((1, False), (2, True)):
        ctrl.item_mem = []
        for i in range(n):
            x, y = ctrl._to_world((0.25, 0.15 - 0.28 * i))
            ctrl.item_mem.append(dict(cid=GREEN, x=x, y=y, t=3.5, skip=-1e9, miss=0))
        assert (ctrl._wrong_item_ahead(_zone(0.75, left=-0.165)) is not None) is blocked


@pytest.mark.parametrize("gap, stops", [(0.60, True), (1.20, False)])
def test_way_to_the_start_point_does_not_shove_blocks_onto_the_rim(gap, stops):
    """仿真 1121 号：去横推起点时，转弯滑到车头前的绿块被顺路顶进安全区。"""
    ctrl = _ctrl(gap, [(GREEN, gap - 0.30, 0.0)])
    assert ctrl._shoves_to_rim(0.30) is stops


# ---------------------------------------------------------------- 仿真自身
def test_split_zone_halves_have_their_own_bottom_edge():
    """斜看时两半的下沿不一样高；都用整框的下沿会把围栏画近约 5cm，造成假的误确认。"""
    sim = PileSim(1, "red", full_speed_mps=1.4, split_zone=True)
    sim.blocks, sim.delivered = [], [1]
    sim.x, sim.y, sim.yaw = 0.0, 0.60, 14.0
    sim.split_until, sim.split_kind = 99.0, "both"
    whole = sim._zone_box(sim.home, -0.33, 0.33, 1.0)
    left, right = sorted(sim._split(dict(whole, div_xy=(640, 400)), sim.home, 1.0), key=lambda z: z["x1"])
    assert abs(left["y2"] - right["y2"]) > 10
