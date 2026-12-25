"""2026-12-23 20:26（及 20:16）实车日志根因回归测试：
1. 首绿从场地东侧（偏右）回安全区时，必须在区前先消除横向舱位偏差对准左舱，严禁贴近右舱时忽略 cx_err 直接推进右舱
2. 首绿硬规：单趟严禁抓 2 块真绿块；近距左右两框分不清是一块还是两块时，首绿阶段一律按两块拒载，首绿之后才合并
3. 被画面左右边缘截断且跨度已超单半舱的安全区框严禁当成“半个舱”补全（防左舱被误认成右舱）；左舱内真实绿块在另一侧被截断时仍可基于地面坐标确认
4. 卸货后退坡卡紫边触发 PROP_PUSH 撑地脱困时，脱困退开后必须进入 VERIFY 完成入舱确认，不得直接清空载货盲目转走
5. 首绿确认解锁后：远处背景蓝块不得按像素距离误杀近处橙/黑块；转向锁定的边缘绿块不得压过干净高分块或顶着后方异类块强抓混装
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from pi_stage2.stage2_controller import (
    Stage2Controller,
    choose_target,
    drop_duplicates,
    legal_load,
)
from pi_stage2.vision_pipeline import (
    CID_CASUALTY,
    CID_CORE,
    CID_HAZARD,
    CID_ORDINARY,
    CID_RED_ZONE,
    item_in_target_bay,
)
from sim_match import Block, MatchSim


def _det_cx(cid: int, cx: float, y2: int, w: int, y1: int, score: float = 0.9, div_x: int | None = None) -> dict:
    x1 = int(round(cx - w / 2.0))
    x2 = x1 + w
    div_xy = (int(div_x), int(round(0.5 * (y1 + y2)))) if div_x is not None else None
    return {
        "cid": cid,
        "x1": x1,
        "y1": int(y1),
        "x2": x2,
        "y2": int(y2),
        "score": float(score),
        "source": "yolo",
        "div_xy": div_xy,
    }


def _zone(x1: int, y1: int, x2: int, y2: int, div_x: int | None = None, score: float = 0.88, source: str = "yolo") -> dict:
    div_xy = (int(div_x), int(round(0.5 * (y1 + y2)))) if div_x is not None else None
    return {
        "cid": CID_RED_ZONE,
        "x1": int(x1),
        "y1": int(y1),
        "x2": int(x2),
        "y2": int(y2),
        "score": float(score),
        "source": source,
        "div_xy": div_xy,
    }


def _step(ctrl: Stage2Controller, now: float, dets=(), yaw: float = 0.0) -> object:
    return ctrl.step(
        now,
        [dict(d) for d in dets],
        mcu_yaw_deg=yaw,
        mcu_state="STAGE2_PILOT",
        mcu_zone=3,
        alliance="red",
        frame_t=now,
    )


def test_trip1_standing_in_front_of_right_bay_never_commits_ramp_push():
    """20:26 日志 [117] (+19.87s)：车停在右舱正前方（y2=719, div_x=421 在画面左侧），即使重试过也绝不能推进右舱。"""
    ctrl = Stage2Controller()
    _step(ctrl, 1.0, [], yaw=11.0)
    ctrl.state, ctrl.phase, ctrl.t0, ctrl.deadline = "DELIVER", "APPROACH_ZONE", 1.0, 7.0
    ctrl.carrying_cid, ctrl.carrying_cids = CID_ORDINARY, (CID_ORDINARY,)
    ctrl.deliver_retries = 2

    right_bay_ahead = _zone(210, 272, 1279, 719, div_x=421)
    _step(ctrl, 1.1, [right_bay_ahead], yaw=11.0)
    assert ctrl.phase != "RAMP_PUSH"


def test_trip1_far_east_pickup_delivers_first_green_into_left_bay_and_confirms():
    """20:26 日志第一趟闭环复现：在场地东侧 (x=+0.72m, yaw=-95°) 抓到首绿后回送，必须送进左舱并完成首绿确认。"""
    green = Block(CID_ORDINARY, 0.72, 0.10, held=True)
    sim = MatchSim(0, "red", full_speed_mps=1.6)
    sim.x, sim.y, sim.yaw = 0.72, 0.10, -95.0
    sim.blocks = [green]
    sim.gate_closed = True
    sim.ctrl.mcu_zone, sim.ctrl.alliance = 3, "red"
    sim.ctrl.carrying_cid, sim.ctrl.carrying_cids = CID_ORDINARY, (CID_ORDINARY,)
    sim.ctrl.now = 0.0
    sim.ctrl._start_deliver("carry_confirmed")

    sim.run(18.0)
    assert sim._in_bay(green), f"green landed at ({green.x:.3f}, {green.y:.3f}) instead of left bay!"
    assert green.x < 0.0
    assert sim.score() == 5
    assert sim.ctrl.delivered_ordinary == 1


def test_first_green_rejects_two_real_cubes_but_merges_single_cube_dual_faces():
    """20:26 日志 [080] 两块真绿块并排在框内必须拒载（首绿硬规只能 1 块）。

    [175]/[415] 这类中心相距 150~170px 的两框，与 17:30、17:34 实车两块真绿的几何一样，画面上分不开：
    首绿阶段（strict）必须按两块拒载，首绿之后仍合并为 1 块。
    """
    two_greens = [
        _det_cx(CID_ORDINARY, 502, 439, 364, 72, 0.88),
        _det_cx(CID_ORDINARY, 836, 488, 307, 102, 0.56),
    ]
    dedup_two = drop_duplicates(two_greens)
    assert len(dedup_two) == 2
    assert legal_load([d["cid"] for d in dedup_two], need_first_green=True) is None
    assert legal_load([d["cid"] for d in dedup_two], need_first_green=False) == CID_ORDINARY

    for f1, f2 in (
        (_det_cx(CID_ORDINARY, 1000, 558, 222, 335, 0.55), _det_cx(CID_ORDINARY, 831, 559, 228, 332, 0.53)),
        (_det_cx(CID_ORDINARY, 590, 546, 215, 331, 0.66), _det_cx(CID_ORDINARY, 438, 546, 226, 334, 0.51)),
    ):
        kept = drop_duplicates([f1, f2], strict=True)
        assert len(kept) == 2
        assert legal_load([d["cid"] for d in kept], need_first_green=True) is None
        dedup_one = drop_duplicates([f1, f2])
        assert len(dedup_one) == 1
        assert legal_load([d["cid"] for d in dedup_one], need_first_green=False) == CID_ORDINARY


def test_edge_clipped_zone_never_becomes_fake_right_half_and_real_left_bay_confirms():
    """20:26 日志 [596] 与 [210]、20:16 日志 [0793]：边缘截断宽框绝不误补成右半舱，且左舱内真实绿块能够确认。"""
    ctrl = Stage2Controller()
    _step(ctrl, 1.0, [_zone(180, 220, 1140, 440, div_x=660)], yaw=0.0)
    assert ctrl.zone_anchor is not None
    ctrl.zone_anchor = (ctrl.zone_anchor[0] - 0.28, 1.5, ctrl.odo_path)
    ctrl.zone_full_t = 1.5

    # [596]: 右边缘被画面切掉但物理跨度已达 ~0.56m > 单半舱 0.33m 的安全区框
    for clipped_zone in (
        _zone(551, 288, 1280, 372, div_x=None, source="geo"),
        _zone(153, 276, 1279, 591, div_x=None, source="yolo"),
    ):
        green_in_left = _det_cx(CID_ORDINARY, 752, 333, 72, 270, 0.91)
        _step(ctrl, 2.0, [clipped_zone, green_in_left], yaw=20.2)
        z_out = next(d for d in ctrl.dets if d["cid"] == CID_RED_ZONE)
        assert z_out.get("half") is None, f"Edge-clipped zone {clipped_zone} must NEVER become half='right'!"

    # [210] (+37.22s): 左外角 x1=511 完整可见，绿块在左舱正中 (dep=0.297m, from_left=0.144m)，仅右舱末端 x2=1279 被切
    z_210 = _zone(511, 289, 1279, 538, div_x=None)
    g_210_left = _det_cx(CID_ORDINARY, 688, 359, 64, 303, 0.68)
    g_210_right = _det_cx(CID_ORDINARY, 1110, 408, 87, 339, 0.71)
    assert item_in_target_bay([z_210, g_210_left, g_210_right], CID_RED_ZONE, CID_ORDINARY, off_axis_deg=-15.6)

    # [128] (+21.80s): 第一次送错进右舱的绿块绝不能确认！
    z_128 = _zone(0, 300, 1280, 668, div_x=502, source="merged")
    g_128_wrong = _det_cx(CID_ORDINARY, 720, 474, 60, 377, 0.53)
    assert not item_in_target_bay([z_128, g_128_wrong], CID_RED_ZONE, CID_ORDINARY, off_axis_deg=18.8)

    # 20:16 [0793]: 隔板 div_x=494 清晰测出，左舱内有绿块 cx=385，仅最左角 x1=0 与最右近端角 y2=720 贴边
    z_0793 = _zone(0, 314, 1277, 720, div_x=494, source="merged")
    g_0793 = _det_cx(CID_ORDINARY, 385, 383, 62, 307, 0.69)
    assert item_in_target_bay([z_0793, g_0793], CID_RED_ZONE, CID_ORDINARY, off_axis_deg=24.1)


def test_retreat_rim_wedge_prop_unstuck_verifies_unloaded_first_green():
    """20:26 日志 [189..212] (+33.5~37.7s)：卸货后退坡卡在紫边触发 PROP_PUSH 脱困，退下紫边后必须停下 VERIFY 确认首绿。"""
    ctrl = Stage2Controller()
    ctrl.opening_done = True
    _step(ctrl, 1.0, [], yaw=-17.0)
    ctrl.carrying_cid, ctrl.carrying_cids = CID_ORDINARY, (CID_ORDINARY,)
    ctrl.retreat_yaw = -17.0
    ctrl.state, ctrl.phase, ctrl.t0, ctrl.deadline = "DELIVER", "RETREAT", 1.0, 2.05

    stuck_zone = _zone(136, 448, 1280, 720, div_x=560, source="merged")
    t = 1.0
    while not (ctrl.state == "RECOVER" and ctrl.phase == "PROP_PUSH") and t < 4.5:
        t += 0.05
        _step(ctrl, t, [stuck_zone], yaw=-23.0)
    assert ctrl.state == "RECOVER" and ctrl.phase == "PROP_PUSH"

    freed_zone = _zone(260, 265, 1180, 470, div_x=720)
    green_in_left = _det_cx(CID_ORDINARY, 520, 355, 72, 285, 0.82)
    saw_verify = False
    while t < 6.5 and ctrl.delivered_ordinary == 0:
        t += 0.05
        dets = [stuck_zone] if (ctrl.state == "RECOVER" and ctrl.phase in ("PROP_PUSH", "PROP_BACK")) else [freed_zone, green_in_left]
        yaw = -20.0 if ctrl.phase != "UTURN" else 163.0
        _step(ctrl, t, dets, yaw=yaw)
        if ctrl.state == "DELIVER" and ctrl.phase == "VERIFY":
            saw_verify = True
    assert saw_verify
    assert ctrl.delivered_ordinary == 1
    assert ctrl.completed_cycles.get(CID_ORDINARY) == 1


def test_unlocked_target_selection_uses_ground_blue_dist_and_prefers_clean_high_value():
    """20:26 日志 [607]、[619..620]、[687..689]：解锁后远处蓝块不误杀近处橙块，且不死锁边缘低分绿块或混装路线。"""
    dets_607 = [
        _det_cx(CID_HAZARD, 394, 343, 65, 278, 0.88),
        _det_cx(CID_CASUALTY, 1033, 343, 90, 267, 0.85),
        _det_cx(CID_HAZARD, 894, 246, 37, 212, 0.31),
    ]
    picked_607 = choose_target(dets_607, need_first_green=False)
    assert picked_607 is not None and picked_607["cid"] == CID_CASUALTY

    green_front = _det_cx(CID_ORDINARY, 582, 359, 66, 291, 0.86)
    orange_behind = _det_cx(CID_CASUALTY, 600, 313, 74, 258, 0.77)
    clean_black = _det_cx(CID_CORE, 320, 380, 68, 315, 0.82)
    picked_619 = choose_target([green_front, orange_behind, clean_black], need_first_green=False, current=green_front)
    assert picked_619 is clean_black

    edge_green = _det_cx(CID_ORDINARY, 1112, 320, 75, 255, 0.75)
    clean_orange = _det_cx(CID_CASUALTY, 620, 320, 95, 255, 0.85)
    picked_689 = choose_target([edge_green, clean_orange], need_first_green=False, current=edge_green)
    assert picked_689 is clean_orange
