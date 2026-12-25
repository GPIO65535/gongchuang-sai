"""首趟单绿硬规专项回归测试（基于 0e13a30，仅约束首绿确认之前 delivered_ordinary < 1）：

1. 源头选标与接近：拒绝串列双绿与旁边贴着低分小黑块的目标，接近途中闪现小黑块后漏检也不盲铲；
2. 低头开框与合框：外扩五边形封死车头底部 y>676 与框边盲区，小黑块无宽高裁剪，单帧一票否决；
3. 框内绿块计数：保留单块左右双面框合并为 1 块，精准拦截并排、前后及一大加半露低分双绿；
4. 送货回舱防顶入：回舱与推坡前遇绿块或黑块挡路时先落框倒车脱开、按挡路侧反方向绕行，连拒不死循环；
5. 首绿确认后（delivered_ordinary >= 1）：完全保持原有双物资（绿+绿、绿+黑）同车策略不变。
"""

from __future__ import annotations

from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from pi_stage2.stage2_controller import (
    BACK_PWM,
    CAM_UP_DEG,
    PLOW_CLOSE_DEG,
    Stage2Controller,
    choose_target,
    count_first_greens_in_guard,
    detect_yolo_cluster,
    legal_load,
)
from pi_stage2.vision_pipeline import (
    CID_CASUALTY,
    CID_CORE,
    CID_HAZARD,
    CID_ORDINARY,
    CID_RED_ZONE,
    in_first_green_guard,
    in_gray_pocket,
)


def _det(cid: int, cx: float, y2: int, w: int, h: int | None = None, score: float = 0.85) -> dict:
    bh = w if h is None else h
    return {
        "cid": cid,
        "x1": int(round(cx - 0.5 * w)),
        "y1": int(round(y2 - bh)),
        "x2": int(round(cx + 0.5 * w)),
        "y2": int(y2),
        "score": float(score),
        "source": "yolo",
        "div_xy": None,
    }


def _zone(x1: int, y1: int, x2: int, y2: int, div_x: int | None = 640) -> dict:
    return {
        "cid": CID_RED_ZONE,
        "x1": x1,
        "y1": y1,
        "x2": x2,
        "y2": y2,
        "score": 0.92,
        "source": "yolo",
        "div_xy": (div_x, (y1 + y2) // 2) if div_x is not None else None,
    }


def _step(ctrl: Stage2Controller, now: float, dets=(), yaw: float = 0.0):
    return ctrl.step(
        now,
        [dict(d) for d in dets],
        mcu_yaw_deg=yaw,
        mcu_state="STAGE2_PILOT",
        mcu_zone=3,
        alliance="red",
        frame_t=now,
    )


def test_first_green_clean_target_rejects_tandem_green_and_adjacent_low_conf_black():
    """首绿阶段前推冲程内有第二块绿或旁边贴着低分小黑块时均判为不干净；首绿确认后恢复允许同车。"""
    ctrl = Stage2Controller()
    front_green = _det(CID_ORDINARY, 640, 440, 76)
    rear_green = _det(CID_ORDINARY, 642, 375, 64)  # 正后方约 0.19m 冲程内，一铲会进两块
    low_black = _det(CID_CORE, 705, 435, 46, h=42, score=0.26)  # 紧贴绿块右侧的低分小黑锥

    ctrl.dets = [front_green, rear_green]
    assert ctrl._is_clean_target(front_green, need_green=True) is False
    assert ctrl._is_clean_target(front_green, need_green=False) is True

    ctrl.dets = [front_green, low_black]
    assert ctrl._is_clean_target(front_green, need_green=True) is False
    # 首绿阶段低分黑块与绿块在 0.18m 内可被识别为需撞散的小聚团
    cluster = detect_yolo_cluster(ctrl.dets, need_first_green=True, opening_done=True)
    assert cluster is not None


def test_approach_aborts_scoop_when_black_flashes_beside_first_green_then_drops_out():
    """靠近首绿途中连续 2 帧同屏看到紧贴的小黑块，即使临近下铲最后一帧黑块漏检，也不盲铲混装。"""
    ctrl = Stage2Controller()
    ctrl.opening_done = True
    far_green = _det(CID_ORDINARY, 640, 340, 58)
    _step(ctrl, 1.0, [far_green])
    assert ctrl.state == "APPROACH"

    # 靠近过程中连续 2 帧闪现紧贴的小黑块（score=0.27）
    g1, b1 = _det(CID_ORDINARY, 640, 380, 66), _det(CID_CORE, 695, 378, 42, score=0.27)
    g2, b2 = _det(CID_ORDINARY, 640, 415, 74), _det(CID_CORE, 702, 412, 46, score=0.27)
    _step(ctrl, 1.1, [g1, b1])
    cmd = _step(ctrl, 1.2, [g2, b2])
    assert ctrl.state == "SCAN" and ctrl.reason == "first_target_not_clean"
    assert ctrl.tangle_ram_ready is True


def test_first_green_guard_catches_small_and_bottom_black_missed_by_standard_pocket():
    """实车小黑正三棱锥尺寸小（~90px）或卡在车头底部（y2=695>676）/侧臂时，首绿包络必须命中。"""
    small_center_black = _det(CID_CORE, 693, 540, 92, h=97, score=0.52)
    bottom_black = _det(CID_CORE, 588, 695, 95, h=110, score=0.32)
    side_arm_black = _det(CID_CORE, 295, 480, 88, h=86, score=0.28)

    # 原 in_gray_pocket 对黑块有 360..880 及 bw>=130, bh>=100 的防空抓裁剪，会漏掉上述真黑块
    assert in_gray_pocket(small_center_black, closed=True) is False
    assert in_gray_pocket(bottom_black, closed=False) is False
    assert in_gray_pocket(side_arm_black, closed=True) is False

    # 首绿防混装包络无尺寸阉割且覆盖车头底部 676..720
    for blk in (small_center_black, bottom_black, side_arm_black):
        assert in_first_green_guard(blk, closed=True) is True
        assert in_first_green_guard(blk, closed=False) is True


def test_grab_push_and_check_veto_single_frame_black_even_if_later_frames_miss_it():
    """开框推入或合框检查期间只要 1 帧露头小黑块，即使后续帧黑块躲进阴影漏检，也必须放下重抓。"""
    # 1) GRAB:PUSH 开框无阴影时露了 1 帧底部小黑块，下一帧黑块漏检而绿块进框 -> 禁止合框，直接 RECOVER
    ctrl = Stage2Controller()
    ctrl.opening_done = True
    _step(ctrl, 0.95, [_det(CID_ORDINARY, 640, 520, 95)])
    _step(ctrl, 1.0, [_det(CID_ORDINARY, 640, 520, 95)])
    assert (ctrl.state, ctrl.phase) == ("GRAB", "SETTLE")
    _step(ctrl, 1.30, [])
    assert (ctrl.state, ctrl.phase) == ("GRAB", "PUSH")

    approaching_green = _det(CID_ORDINARY, 640, 320, 180)
    flash_black = _det(CID_CORE, 590, 690, 90, h=95, score=0.29)
    _step(ctrl, 1.36, [approaching_green, flash_black])
    assert ctrl.phase == "PUSH" and ctrl.first_push_bad_hits == 1

    # 下一帧黑块漏检，绿块到达口袋触发位 -> 因刚才开框见过黑块，拒绝合框直接退回重抓
    pocket_green = _det(CID_ORDINARY, 640, 480, 220)
    _step(ctrl, 1.42, [pocket_green])
    assert (ctrl.state, ctrl.reason) == ("RECOVER", "illegal_load")

    # 2) GRAB:CHECK 合框后第 1 帧露头小黑块，哪怕后面全是干净单绿也绝不覆盖放行
    ctrl2 = Stage2Controller()
    ctrl2.opening_done = True
    _step(ctrl2, 0.95, [_det(CID_ORDINARY, 640, 520, 95)])
    _step(ctrl2, 1.0, [_det(CID_ORDINARY, 640, 520, 95)])
    _step(ctrl2, 1.30, [])
    _step(ctrl2, 1.36, [pocket_green])
    assert (ctrl2.state, ctrl2.phase) == ("GRAB", "CHECK")

    _step(ctrl2, 1.75, [pocket_green, _det(CID_CORE, 305, 510, 86, h=84, score=0.27)])
    assert (ctrl2.state, ctrl2.reason) == ("RECOVER", "illegal_load")


def test_count_first_greens_merges_dual_faces_but_catches_all_two_cube_patterns():
    """单块左右双面框计为 1；并排双绿、前后叠放双绿、整块旁露低分半块双绿均计为 2 并拒载。"""
    # 单块双面框 -> 1 块
    for f1, f2 in (
        (_det(CID_ORDINARY, 1000, 558, 222, h=223, score=0.55), _det(CID_ORDINARY, 831, 559, 228, h=227, score=0.53)),
        (_det(CID_ORDINARY, 590, 546, 215, h=215, score=0.66), _det(CID_ORDINARY, 438, 546, 226, h=212, score=0.51)),
        (_det(CID_ORDINARY, 620, 540, 220, h=200, score=0.68), _det(CID_ORDINARY, 710, 545, 210, h=200, score=0.35)),
    ):
        assert count_first_greens_in_guard([f1, f2]) == 1

    # 1) 并排两块真绿
    side_by_side = [
        _det(CID_ORDINARY, 502, 439, 364, h=367, score=0.88),
        _det(CID_ORDINARY, 836, 488, 307, h=386, score=0.56),
    ]
    # 2) 前后叠放两块绿（横向重叠但 y2 相差 165px）
    front_and_back = [
        _det(CID_ORDINARY, 640, 555, 235, h=210, score=0.78),
        _det(CID_ORDINARY, 625, 390, 205, h=185, score=0.52),
    ]
    # 3) 一块完整大框（w=355）+ 旁边阴影里露半边的低分第二块绿（w=185, score=0.36 < 0.50）
    full_plus_low_conf_second = [
        _det(CID_ORDINARY, 510, 545, 355, h=230, score=0.86),
        _det(CID_ORDINARY, 735, 540, 185, h=210, score=0.36),
    ]
    for two_pattern in (side_by_side, front_and_back, full_plus_low_conf_second):
        assert count_first_greens_in_guard(two_pattern) == 2


def test_normal_first_green_grab_requires_three_frames_and_window_before_deliver():
    """正常从 PUSH 合框进 CHECK 时，首绿需看满 3 帧且 >=0.20s 才出发，防止第二块偶发漏检 1~2 帧混过关。"""
    ctrl = Stage2Controller()
    ctrl.opening_done = True
    pocket_green = _det(CID_ORDINARY, 640, 500, 230, h=210, score=0.88)
    _step(ctrl, 0.95, [_det(CID_ORDINARY, 640, 520, 95)])
    _step(ctrl, 1.0, [_det(CID_ORDINARY, 640, 520, 95)])
    _step(ctrl, 1.30, [])
    _step(ctrl, 1.36, [pocket_green])
    assert (ctrl.state, ctrl.phase) == ("GRAB", "CHECK")

    # t0=1.36 -> min_frame_t=1.71；前两帧（1.72, 1.78）尚未满 3 帧与 +0.20s，保持停车观察
    _step(ctrl, 1.72, [pocket_green])
    assert ctrl.phase == "CHECK"
    _step(ctrl, 1.78, [pocket_green])
    assert ctrl.phase == "CHECK"
    # 第 3 帧且 >= 1.91s -> 确认单绿出发
    cmd = _step(ctrl, 1.93, [pocket_green])
    assert (ctrl.state, ctrl.phase, cmd.cam_deg) == ("DELIVER", "TURN_HOME", CAM_UP_DEG)


def test_first_delivery_detours_away_from_green_or_black_in_path_and_aborts_if_still_blocked():
    """首趟送绿回左舱途中，路上或门口挡着绿块/黑块时先落框倒车并朝反侧绕开；绕 2 次仍堵则放下重抓。"""
    ctrl = Stage2Controller()
    ctrl.opening_done = True
    _step(ctrl, 1.0, [])
    ctrl.carrying_cid, ctrl.carrying_cids = CID_ORDINARY, (CID_ORDINARY,)
    ctrl.state, ctrl.phase, ctrl.t0, ctrl.deadline = "DELIVER", "APPROACH_ZONE", 1.0, 7.0
    ctrl.last_cmd = ctrl._cmd(pwm=7600)

    zone = _zone(260, 215, 1020, 390, div_x=640)
    # 挡路黑块偏在车中线左侧（cx=585 < 640）-> 应先落框倒车，然后往右侧绕（detour_sign == -1.0）
    left_black = _det(CID_CORE, 585, 455, 58, score=0.28)
    for i in range(3):
        cmd = _step(ctrl, 1.1 + 0.04 * i, [zone, left_black])
    assert (ctrl.phase, ctrl.reason) == ("DETOUR_BACK", "wrong_item_ahead")
    assert ctrl.detour_sign == -1.0
    assert cmd.plow_deg == PLOW_CLOSE_DEG and cmd.speed_pwm <= 0

    # 走完 DETOUR_BACK 进入 DETOUR_TURN，标记已完成真实绕行
    t = 1.22
    while ctrl.phase == "DETOUR_BACK":
        t += 0.05
        _step(ctrl, t, [zone])
    assert ctrl.phase == "DETOUR_TURN" and ctrl.first_detoured_once is True

    # 绕完第 1 次回到 APPROACH_ZONE，前方又被另一块绿块挡住 -> 允许第 2 次绕行
    ctrl.phase, ctrl.t0, ctrl.deadline = "APPROACH_ZONE", t + 0.1, t + 6.0
    ahead_green = _det(CID_ORDINARY, 665, 470, 72, score=0.82)
    for i in range(3):
        _step(ctrl, t + 0.15 + 0.04 * i, [zone, ahead_green])
    assert (ctrl.phase, ctrl.reason, ctrl.deliver_detours) == ("DETOUR_BACK", "wrong_item_ahead", 2)

    # 绕完 2 次门口仍被挡死 -> 开框放下重抓，绝不顶着双块冲上坡终止本轮
    ctrl.phase, ctrl.t0, ctrl.deadline = "APPROACH_ZONE", t + 1.0, t + 7.0
    for i in range(3):
        _step(ctrl, t + 1.05 + 0.04 * i, [zone, ahead_green])
    assert (ctrl.state, ctrl.reason) == ("RECOVER", "first_path_blocked")


def test_post_first_green_behavior_unchanged_allows_two_supplies_and_ignores_same_bay_ahead():
    """首绿一旦确认（delivered_ordinary == 1），完全恢复 0e13a30 策略：绿+黑可同车，路上同舱绿/黑不绕行。"""
    assert legal_load([CID_ORDINARY, CID_CORE], need_first_green=False) == CID_ORDINARY
    assert legal_load([CID_ORDINARY, CID_ORDINARY], need_first_green=False) == CID_ORDINARY

    ctrl = Stage2Controller()
    ctrl.opening_done = True
    ctrl.delivered_ordinary = 1
    _step(ctrl, 1.0, [])
    ctrl.carrying_cid, ctrl.carrying_cids = CID_ORDINARY, (CID_ORDINARY,)
    ctrl.state, ctrl.phase, ctrl.t0, ctrl.deadline = "DELIVER", "APPROACH_ZONE", 1.0, 7.0

    zone = _zone(260, 215, 1020, 390, div_x=640)
    ahead_black = _det(CID_CORE, 635, 460, 62, score=0.80)
    for i in range(4):
        _step(ctrl, 1.1 + 0.04 * i, [zone, ahead_black])
    assert ctrl.phase == "APPROACH_ZONE" and ctrl.deliver_detours == 0


def test_repeated_first_green_illegal_load_skips_bearing_and_relocates_instead_of_looping():
    """首绿同一处连拒 2 次后，RECOVER:BACK 结束不再原地重锁同一块绿，而是转身并触发换位。"""
    ctrl = Stage2Controller()
    ctrl.opening_done = True
    tricky_green = _det(CID_ORDINARY, 640, 380, 68)
    _step(ctrl, 1.0, [tricky_green])
    assert ctrl.state == "APPROACH"

    # 模拟连续第 2 次因混装退出
    ctrl.illegal_streak = 1
    ctrl._start_recover("illegal_load")
    assert ctrl.illegal_streak == 2
    t = 1.0
    while ctrl.phase == "BACK":
        t += 0.05
        _step(ctrl, t, [tricky_green])
    # 绝不在原地直接重进 APPROACH 死循环，而是进 TURN 随后 MOVE_TURN 换位置
    assert (ctrl.state, ctrl.phase) == ("RECOVER", "TURN")
    assert ctrl._is_avoided(tricky_green) is True
