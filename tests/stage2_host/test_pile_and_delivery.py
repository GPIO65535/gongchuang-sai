"""2026-12-22 21:00 实车录像复盘的回归测试：原地转圈、堆积不撞、推完核对、放错一侧。

录像没有配套日志，画面坐标按地面模型反算；整场仿真只检查硬规则，不看得分。
"""

from __future__ import annotations

import pytest

from pi_stage2.stage2_controller import (
    PLOW_CLOSE_DEG,
    PLOW_CRUISE_DEG,
    PLOW_OPEN_DEG,
    Stage2Controller,
)
from pi_stage2.vision_pipeline import (
    CID_CASUALTY,
    CID_CORE,
    CID_HAZARD,
    CID_ORDINARY,
    CID_RED_ZONE,
    in_closed_box,
)
from sim_match import Block, MatchSim, PileSim

FOCAL, HORIZON, GROUND_K = 880.0, 120.0, 181.5


def _box(cid, x1, y1, x2, y2, **kw):
    return dict(cid=cid, x1=x1, y1=y1, x2=x2, y2=y2, score=0.9, source="yolo", div_xy=None, **kw)


def _at(cid, fwd, right):
    """相机前方 fwd 米、右侧 right 米处的物块检测框。"""
    cx, y2, w = 640 + FOCAL * right / fwd, HORIZON + GROUND_K / fwd, FOCAL * 0.055 / fwd
    return _box(cid, int(cx - w / 2), int(y2 - 1.1 * w), int(cx + w / 2), int(y2))


def _zone(gap, left=-0.33):
    """正前方 gap 米处的己方区，left 是左边界的横向位置。"""
    y2 = HORIZON + GROUND_K / gap
    x1, x2 = 640 + FOCAL * left / gap, 640 + FOCAL * (left + 0.66) / gap
    return dict(
        _box(CID_RED_ZONE, max(0, int(x1)), int(y2 - 60), min(1279, int(x2)), int(y2)),
        div_xy=(int(0.5 * (x1 + x2)), int(y2 - 40)),
    )


def _step(ctrl, now, dets=(), yaw=0.0, blobs=()):
    return ctrl.step(
        now, list(dets), mcu_yaw_deg=yaw, mcu_state="STAGE2_PILOT", mcu_zone=3, alliance="red", cv_blobs=list(blobs)
    )


def _hold(ctrl, dets, seconds=1.0, t0=1.0):
    """画面不变地跑一段时间，返回经过的状态。"""
    seen, now = [], t0
    while now < t0 + seconds:
        _step(ctrl, now, dets)
        if not seen or seen[-1] != ctrl.state:
            seen.append(ctrl.state)
        now += 0.04
    return seen


def _sim(blocks, *, x=-0.165, y=0.2, yaw=0.0, phase="APPROACH_ZONE", cid=CID_ORDINARY, cls=PileSim):
    """红方、车在己方区前；blocks 用场地坐标（区前沿 y=1.14，左舱 x<0）。"""
    sim = cls(1, "red", full_speed_mps=1.4)
    sim.x, sim.y, sim.yaw, sim.blocks = x, y, yaw, blocks
    if cls is PileSim:
        sim.speed = {id(b): (0.0, 0.0) for b in blocks}
    sim.gate_closed = any(b.held for b in blocks)
    ctrl = sim.ctrl
    ctrl.state, ctrl.phase, ctrl.t0, ctrl.deadline = "DELIVER", phase, 0.0, 6.0
    ctrl.carrying_cid, ctrl.carrying_cids = cid, (cid,)
    ctrl.mcu_zone, ctrl.alliance = 3, "red"
    return sim


def _watch(sim, seconds):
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


# ---------------------------------------------------------------- 先撞开，再去框
def test_pile_in_front_of_home_zone_is_rammed_instead_of_spinning():
    """录像：物块堆在己方区方向、一米开外，原来一律判为不安全而不撞，车只会原地转圈。"""
    ctrl = Stage2Controller()
    pile = [
        _at(CID_ORDINARY, 0.80, 0.00), _at(CID_HAZARD, 0.82, 0.06), _at(CID_CASUALTY, 0.80, -0.07),
        _at(CID_CORE, 0.87, 0.02),
    ]
    assert "RAM" in _hold(ctrl, [_zone(1.70), *pile])
    assert ctrl.last_cmd.plow_deg == PLOW_CLOSE_DEG      # 用合框后的尖角去撞


def test_first_real_frame_after_departure_is_rammed():
    """20:07 日志开局第一帧的真实检测：三橙两蓝连成一片，看不到绿块，也没有大堆检测结果。"""
    raw = [(2, 671, 310, 88, 249), (2, 574, 289, 49, 240), (2, 772, 287, 55, 234), (3, 731, 296, 54, 242),
           (3, 612, 294, 47, 245)]
    dets = [_box(c, x - w // 2, y1, x + w // 2, y2) for c, x, y2, w, y1 in raw]
    ctrl = Stage2Controller()
    ctrl.step(1.0, dets, mcu_yaw_deg=-51.8, mcu_state="STAGE2_PILOT", mcu_zone=1, alliance="red")
    assert ctrl.state == "RAM"


def test_two_touching_blocks_are_opened_when_no_green_is_known():
    """看了两处仍不知道绿块在哪：它往往压在堆里或被挡住，撞开比继续转圈有用。"""
    ctrl = Stage2Controller()
    dets = [_zone(1.90), _at(CID_CASUALTY, 0.70, 0.0), _at(CID_CORE, 0.70, 0.08)]
    _step(ctrl, 1.0, dets)
    assert ctrl.state != "RAM"
    ctrl.fruitless_sweeps = 2
    _step(ctrl, 1.1, dets)
    assert ctrl.state == "RAM"


@pytest.mark.parametrize("gap, expected", [(0.07, "RAM"), (0.30, "APPROACH")])
def test_touching_blocks_are_split_before_grabbing(gap, expected):
    ctrl = Stage2Controller()
    seen = _hold(ctrl, [_zone(1.90), _at(CID_ORDINARY, 0.70, 0.0), _at(CID_CASUALTY, 0.70, gap)])
    assert expected in seen and ({"RAM", "APPROACH"} - {expected}).isdisjoint(seen)


@pytest.mark.parametrize("other", [CID_CASUALTY, CID_HAZARD])
def test_pile_close_to_the_zone_is_not_pushed_in(other):
    ctrl = Stage2Controller()
    pile = [_at(CID_ORDINARY, 0.80, 0.0), _at(other, 0.80, 0.07), _at(CID_CORE, 0.86, 0.03)]
    assert "RAM" not in _hold(ctrl, [_zone(1.15), *pile])


def test_green_too_near_blue_to_grab_is_rammed_not_ignored():
    """仿真发现：贴着蓝块的绿块既不敢抓、又不算“挤在一起”，车会一直转到终场。"""
    ctrl = Stage2Controller()
    dets = [_zone(1.90), _at(CID_ORDINARY, 0.55, 0.12), _at(CID_HAZARD, 0.62, 0.02)]
    assert "RAM" in _hold(ctrl, dets, 1.5)


def test_opening_charge_backs_off_at_once_without_swinging():
    """12-23 实车：撞完左右摆动没有用，一次白花 1.5 秒。撞完直接退一小段去抓。"""
    sim = PileSim(3, "red", full_speed_mps=1.4)
    phases, step = [], sim.ctrl.step

    def spy(now, dets, **kw):
        cmd = step(now, dets, **kw)
        if not phases or phases[-1] != (sim.ctrl.state, sim.ctrl.phase):
            phases.append((sim.ctrl.state, sim.ctrl.phase))
        return cmd

    sim.ctrl.step = spy
    start = [(b.x, b.y) for b in sim.blocks]
    sim.run(6.0)
    i = phases.index(("RAM", "BRAKE"))
    assert phases[i + 1] == ("RAM", "BACK") and phases[i + 2][0] != "RAM"
    moved = sum((b.x - x) ** 2 + (b.y - y) ** 2 > 0.05 ** 2 for b, (x, y) in zip(sim.blocks, start))
    assert moved >= 4


def test_small_clump_is_rammed_once_then_grabbed():
    """12-23 实车：同样两三块反复撞，112 秒撞了 17 次。小堆撞一次，之后直接抓。"""
    dets = [_zone(1.90), _at(CID_ORDINARY, 0.70, 0.0), _at(CID_CASUALTY, 0.70, 0.07)]
    for used, state in ((0, "RAM"), (1, "APPROACH")):
        ctrl = Stage2Controller()
        _step(ctrl, 1.0, [_zone(1.90)])
        ctrl.opening_done = True
        ctrl.ram_spots = [(*ctrl._to_world((0.70, 0.03)), 1.0)] * used
        ctrl._rescan("test")
        _step(ctrl, 1.1, dets)
        assert ctrl.state == state


def test_clean_block_is_grabbed_even_when_a_clump_is_in_view():
    """有能直接抓的就去抓，不为了撞而撞。"""
    ctrl = Stage2Controller()
    _step(ctrl, 1.0)
    ctrl.opening_done = True
    clean = _at(CID_ORDINARY, 0.60, -0.30)
    clump = [_at(CID_CASUALTY, 0.75, 0.10), _at(CID_CORE, 0.75, 0.17)]
    ctrl._rescan("recover_done")
    _step(ctrl, 1.1, [_zone(1.95), clean, *clump])
    assert ctrl.state == "APPROACH"


# ---------------------------------------------------------------- 卡住时的两种脱困
def test_stuck_far_from_zones_drives_forward_but_near_zone_keeps_the_prop_escape():
    """三棱锥钻进车底要往前冲让它从车尾滚出；冲进安全区骑在紫边上仍是下压撑地再倒车。"""
    ctrl = Stage2Controller()
    _step(ctrl, 1.0, [_zone(1.2)])
    assert ctrl._rock_clear()
    _step(ctrl, 1.1, [_zone(0.45)])
    ctrl.home_rim = (ctrl._along_home(ctrl.odo_x, ctrl.odo_y) + 0.45, 1.1, ctrl.odo_path)
    assert not ctrl._rock_clear()
    ctrl.state, ctrl.phase = "DELIVER", "RETREAT"
    ctrl.home_rim = None
    assert not ctrl._rock_clear()


# ---------------------------------------------------------------- 送货途中
def test_single_blocker_in_front_of_the_bay_is_brushed_aside():
    """舱门前只有一个黑块挡路，原来抱着绿块来回绕二十多秒；现在用灰框侧边把它横着拨开。"""
    green, black = Block(CID_ORDINARY, -0.165, 0.43, held=True), Block(CID_CORE, -0.165, 0.80)
    sim = _sim([green, black])
    phases = [p for p, _ in _watch(sim, 14.0)]
    assert "BRUSH" in phases
    assert sim._in_bay(green) and not sim.on_or_in_zone(black) and not sim.violations


def test_blue_close_to_the_rim_is_never_brushed():
    for y, allowed in ((0.60, True), (0.95, False)):
        sim = _sim([Block(CID_ORDINARY, -0.165, 0.23, held=True), Block(CID_HAZARD, -0.165, y)], y=0.0)
        plans, plan = [], sim.ctrl._plan_brush
        sim.ctrl._plan_brush = lambda reason: plans.append(plan(reason)) or plans[-1]
        _watch(sim, 8.0)
        assert sim.hazard_in_zone_t is None
        assert any(p is not None for p in plans) is allowed


def test_visible_zone_overrides_drifted_odometry_when_approaching():
    """卡住时车轮打滑，里程多算了近一米；看得见安全区就不能再信里程往前冲。"""
    ctrl = Stage2Controller()
    _step(ctrl, 1.0, [_zone(1.5)])
    ctrl.state, ctrl.phase = "APPROACH", ""
    ctrl.dets = [_zone(0.45)]
    assert ctrl._zone_ahead_m(ctrl.yaw) > 1.0 and ctrl._near_zone_stop(1)
    ctrl.dets = [_zone(1.40)]
    assert not ctrl._near_zone_stop(1)


def test_wrong_item_is_checked_every_time_not_just_once():
    """首绿和伤员必须单独送：绕行一次后如果前面还有别的物块，仍不能带着它上坡。"""
    ctrl = Stage2Controller()
    dets = [_zone(0.72, -0.165), _at(CID_CASUALTY, 0.56, 0.02)]
    for t0 in (1.0, 3.0):
        ctrl.state, ctrl.phase, ctrl.t0, ctrl.deadline = "DELIVER", "APPROACH_ZONE", t0, t0 + 6.0
        ctrl.carrying_cid, ctrl.carrying_cids, ctrl.brush_count = CID_ORDINARY, (CID_ORDINARY,), 9
        for i in range(4):
            _step(ctrl, t0 + 0.04 * (i + 1), dets)
        # 有路就绕，没路就放下货物先清障；无论哪种都不能上坡
        assert ctrl.phase != "RAMP_PUSH" and ctrl.reason in ("wrong_item_ahead", "deliver_blocked")


def test_clipped_zone_box_does_not_pull_the_aim_to_the_visible_part():
    """安全区右侧被画面切掉时，按可见宽度的 25% 瞄准会越瞄越偏左，最后从左边推到区外。"""
    ctrl = Stage2Controller()
    ctrl.carrying_cid, ctrl.carrying_cids = CID_ORDINARY, (CID_ORDINARY,)
    _step(ctrl, 1.0, [_zone(0.90, -0.10)])                  # 看全时记住边角
    clipped = _box(CID_RED_ZONE, 860, 300, 1279, 450)
    bay_x = 640 + FOCAL * 0.065 / (0.90 + 0.12)
    assert ctrl._zone_aim_x(clipped) == pytest.approx(bay_x, abs=25)


def test_plow_lowered_again_next_to_a_blocker_rechecks_the_load():
    """靠近时预抬、遇到挡路物块又落框，可能把旁边的橙块一起扣进来，必须低头再查一次。"""
    ctrl = Stage2Controller()
    _step(ctrl, 1.0)
    ctrl.state, ctrl.phase, ctrl.t0, ctrl.deadline = "DELIVER", "APPROACH_ZONE", 1.0, 7.0
    ctrl.carrying_cid, ctrl.carrying_cids, ctrl.brush_count = CID_ORDINARY, (CID_ORDINARY,), 9
    ctrl.plow_prelifted, ctrl.last_zone_box = True, _zone(0.60)
    ctrl._handle_deliver_retry("wrong_item_ahead", detour=True)
    now = 1.0
    while ctrl.phase == "DETOUR_BACK" and now < 3.0:
        now += 0.05
        _step(ctrl, now)
    assert ctrl.phase == "LOAD_CHECK"


def test_block_at_the_plow_tip_counts_as_loaded():
    """合框后贴着框尖的橙块中心偏高，原来查不出混装。"""
    assert in_closed_box(_box(CID_CASUALTY, 380, 0, 910, 327))
    assert not in_closed_box(_box(CID_CASUALTY, 1000, 200, 1279, 440))      # 框外右侧


# ---------------------------------------------------------------- 推完核对
@pytest.mark.parametrize("y", [0.95, 1.10, 1.15])
def test_block_in_the_right_lane_but_not_in_is_pushed_again_with_the_plow_up(y):
    green = Block(CID_ORDINARY, -0.165, y)
    sim = _sim([green], y=0.60, phase="VERIFY")
    sim.ctrl.deadline = 0.35
    plows, step = [], sim.ctrl.step

    def spy(now, dets, **kw):
        cmd = step(now, dets, **kw)
        if sim.ctrl.phase == "RAMP_PUSH":
            plows.append(cmd.plow_deg)
        return cmd

    sim.ctrl.step = spy
    sim.run(3.5)
    assert plows and set(plows) == {PLOW_OPEN_DEG} and sim._in_bay(green)


def test_block_on_the_wrong_side_is_pulled_back_and_delivered_to_the_right_bay():
    """绿块停在右舱门口、还没进区：框住拖出来，再送进左舱。"""
    green = Block(CID_ORDINARY, 0.12, 1.12)
    sim = _sim([green], x=0.0, y=0.60, phase="VERIFY")
    sim.ctrl.deadline = 0.35
    plows, step = {}, sim.ctrl.step

    def spy(now, dets, **kw):
        cmd = step(now, dets, **kw)
        plows.setdefault(sim.ctrl.phase, set()).add(cmd.plow_deg)
        return cmd

    sim.ctrl.step = spy
    sim.run(14.0)
    assert plows["DRAG_BACK"] == {PLOW_CRUISE_DEG}      # 框底高过紫边，不会刮住
    assert sim._in_bay(green)


def test_block_already_inside_the_wrong_bay_is_left_alone():
    """推进去的拿不出来，车进去也难出来：不管左右对错都不再碰。"""
    green = Block(CID_ORDINARY, 0.15, 1.28)
    sim = _sim([green], x=0.0, y=0.60, phase="VERIFY")
    sim.ctrl.deadline = 0.35
    phases = [p for p, _ in _watch(sim, 3.0)]
    assert not {"RAMP_PUSH", "DRAG_AIM", "DRAG_IN"} & set(phases)
    assert (green.x, green.y) == (0.15, 1.28)


def test_second_block_left_on_the_rim_is_pushed_after_the_first_is_confirmed():
    inside, rim = Block(CID_ORDINARY, -0.22, 1.27), Block(CID_CORE, -0.12, 1.13)
    sim = _sim([inside, rim], y=0.60, phase="VERIFY")
    sim.ctrl.carrying_cids, sim.ctrl.delivered_ordinary, sim.ctrl.deadline = (CID_ORDINARY, CID_CORE), 1, 0.35
    _watch(sim, 5.0)
    assert sim._in_bay(inside) and sim._in_bay(rim)
    assert sum(sim.ctrl.completed_cycles.values()) == 1      # 同一趟只记一次


# ---------------------------------------------------------------- 整场
@pytest.mark.parametrize("seed, speed, split, jam", [
    (0, 1.2, True, 0.0), (6, 1.6, False, 0.0), (11, 1.4, True, 0.05), (2, 2.0, False, 0.0),
])
def test_full_match_from_a_pile_keeps_the_hard_rules(seed, speed, split, jam):
    sim = PileSim(seed, "red" if seed % 2 else "blue", full_speed_mps=speed, split_zone=split, jam_prob=jam)
    ctrl, step, was = sim.ctrl, sim.ctrl.step, [False]

    def spy(now, dets, **kw):
        cmd = step(now, dets, **kw)
        if ctrl.drop_verified and not was[0]:    # 确认入舱时必须真的在舱里
            assert any(b.cid in ctrl.verified_cids and sim._in_bay(b) for b in sim.blocks)
        was[0] = ctrl.drop_verified
        return cmd

    ctrl.step = spy
    sim.run(100.0)
    assert sim.hazard_in_zone_t is None and not sim.violations and sim.opponent_hits == 0
    assert sim.spin_s < 15.0 and ctrl.ram_count >= 3      # 不空转，主动撞开
    assert ctrl.state != "STOPPED"
