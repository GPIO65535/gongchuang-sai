"""首趟只能送 1 块绿：框里多带、送货路上顶着别的物块，都不能进区。首绿确认之后的行为不变。

画面数据取自实车日志与 2026-12-23 19:06 摄像头录像：合框低头画面里一块绿宽约 400px，常被检成两个各约 228px 的框。
"""

from __future__ import annotations

from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from pi_stage2.stage2_controller import (
    FIRST_AHEAD_DETOURS,
    PLOW_CLOSE_DEG,
    PLOW_OPEN_DEG,
    Stage2Controller,
    count_greens_in_box,
)
from pi_stage2.vision_pipeline import CID_CASUALTY, CID_CORE, CID_ORDINARY, CID_RED_ZONE


def _det(cid: int, cx: float, y2: int, w: int, y1: int, score: float = 0.9, **extra) -> dict:
    """与日志 dets 相同的字段顺序：[cid, cx, y2, w, y1, score]。"""
    x1 = int(round(cx - w / 2.0))
    return {
        "cid": cid, "x1": x1, "y1": y1, "x2": x1 + w, "y2": y2, "score": score, "source": "yolo", "div_xy": None, **extra
    }


ONE = [_det(0, 516, 686, 388, 320, 0.63)]                                             # 12-23 19:04 日志，整块一个框
ONE_1906 = [_det(0, 832, 549, 227, 334, 0.58), _det(0, 1006, 555, 220, 339, 0.35)]    # 录像证实只有一块
ONE_1730 = [_det(0, 808, 550, 228, 329, 0.51), _det(0, 668, 547, 227, 329, 0.49)]     # 两框合起来 367px，是一块的大小
ONE_WHOLE_AND_TOP = [_det(0, 764, 704, 328, 393, 0.84), _det(0, 718, 520, 231, 329, 0.44)]
TWO_2026 = [_det(0, 502, 439, 364, 72, 0.88), _det(0, 836, 488, 307, 102, 0.56)]
TWO_2007 = [_det(0, 467, 563, 344, 200, 0.91), _det(0, 872, 637, 269, 311, 0.29)]
FACES_1734 = [_det(0, 552, 503, 239, 266, 0.60), _det(0, 412, 548, 247, 313, 0.45)]
# 17:34 [0146]：左边一块出了两个框，右边 cx=960 是另一块（任务书只给了 cx，框高按同类画面取）
TWO_1734 = [*FACES_1734, _det(0, 960, 520, 235, 290, 0.50)]
TWO_1734_EDGE = [*FACES_1734, _det(0, 960, 270, 235, 60, 0.50)]                       # 第二块压在右框边上


def _step(ctrl: Stage2Controller, now: float, dets=(), yaw: float = 0.0):
    return ctrl.step(
        now, [dict(d) for d in dets], mcu_yaw_deg=yaw, mcu_state="STAGE2_PILOT", mcu_zone=3,
        alliance="red", frame_t=now,
    )


def _ctrl(delivered: int = 0) -> Stage2Controller:
    ctrl = Stage2Controller()
    ctrl.opening_done, ctrl.delivered_ordinary = True, delivered
    _step(ctrl, 1.0)
    return ctrl


def _check(frames: list[list[dict]], delivered: int = 0):
    """从 GRAB:CHECK 开始逐帧喂低头画面（最后一帧重复），返回离开 CHECK 时的控制器、指令和用时。"""
    ctrl = _ctrl(delivered)
    ctrl.state, ctrl.phase, ctrl.t0, ctrl.deadline, ctrl.grab_prev_cargo = "GRAB", "CHECK", 1.0, 2.1, None
    ctrl.last_cmd, ctrl.last_frame_t = ctrl._cmd(), -1.0
    assert ctrl.last_cmd.plow_deg == PLOW_CLOSE_DEG
    for i in range(20):
        now = 1.36 + 0.04 * i
        cmd = _step(ctrl, now, frames[min(i, len(frames) - 1)])
        if ctrl.phase != "CHECK":
            break
    return ctrl, cmd, now - 1.0


@pytest.mark.parametrize("dets, n", [
    (ONE, 1), (ONE_1906, 1), (ONE_1730, 1), (ONE_WHOLE_AND_TOP, 1), (FACES_1734, 1),
    (TWO_2026, 2), (TWO_2007, 2), (TWO_1734, 2), (TWO_1734_EDGE, 2),
])
def test_greens_are_counted_by_the_size_of_one_block(dets, n):
    assert count_greens_in_box(dets) == count_greens_in_box(dets[::-1]) == n


@pytest.mark.parametrize("frames", [
    [TWO_2026], [TWO_2007], [TWO_1734], [TWO_1734_EDGE],
    [TWO_1734, TWO_1734, FACES_1734],       # 17:34 [0146]→[0149]：后面的帧漏掉了第二块
    [ONE, ONE, ONE, TWO_2007, ONE],         # 头几帧漏检，旧代码第 2 帧就走了
    [[*ONE, _det(CID_CORE, 860, 560, 200, 380)], ONE, [*ONE, _det(CID_CORE, 860, 560, 200, 380)], ONE],
])
def test_first_trip_never_leaves_with_a_second_block(frames):
    ctrl, cmd, _ = _check(frames)
    assert (ctrl.state, ctrl.phase, ctrl.reason) == ("RECOVER", "BACK", "illegal_load")
    assert cmd.plow_deg == PLOW_OPEN_DEG and ctrl.carrying_cid is None


@pytest.mark.parametrize("frames", [
    [ONE], [ONE_1906], [ONE_1730],
    [ONE, [*ONE, _det(CID_CORE, 700, 540, 60, 470, 0.35)], ONE],     # 绿块阴影偶尔被认成黑块，只有一帧不算
])
def test_single_green_is_not_thrown_away(frames):
    ctrl, _, used = _check(frames)
    assert (ctrl.state, ctrl.reason, ctrl.carrying_cids) == ("DELIVER", "carry_confirmed", (CID_ORDINARY,))
    assert used <= 0.75


@pytest.mark.parametrize("load", [TWO_2026, [*ONE, _det(CID_CORE, 860, 560, 200, 380)]])
def test_two_supplies_stay_legal_after_the_first_green(load):
    ctrl, _, used = _check([load], delivered=1)
    assert (ctrl.state, ctrl.reason) == ("DELIVER", "carry_confirmed") and used <= 0.45


@pytest.mark.parametrize("delivered, state", [(0, "RECOVER"), (1, "DELIVER")])
def test_load_check_on_the_way_drops_a_double_first_green(delivered, state):
    ctrl = _ctrl(delivered)
    ctrl.carrying_cid, ctrl.carrying_cids = CID_ORDINARY, (CID_ORDINARY,)
    ctrl.last_cmd = ctrl._start_load_check("hazard_side_check")
    t = 1.0
    while ctrl.phase == "LOAD_CHECK" and t < 2.5:
        t += 0.04
        _step(ctrl, t, TWO_2026)
    assert ctrl.state == state and (delivered or ctrl.reason == "illegal_load")


# ---------------------------------------------------------------- 送货路上顶着别的物块
ZONE = _det(CID_RED_ZONE, 700, 380, 820, 250, div_xy=(700, 315))    # 前沿离相机约 0.70m
AHEAD = _det(CID_ORDINARY, 600, 440, 90, 345)                       # 灰框前方约 0.57m，在紫边之外


def _approach(dets, delivered: int = 0, detours: int = 0):
    ctrl = _ctrl(delivered)
    ctrl.carrying_cid, ctrl.carrying_cids = CID_ORDINARY, (CID_ORDINARY,)
    ctrl.home_zone_yaw, ctrl.deliver_detours, ctrl.deliver_retries = 0.0, detours, 0
    ctrl.state, ctrl.phase, ctrl.t0, ctrl.deadline = "DELIVER", "APPROACH_ZONE", 1.0, 7.0
    ctrl.last_cmd = ctrl._cmd()
    for i in range(1, 6):
        _step(ctrl, 1.0 + 0.04 * i, dets)
        if ctrl.phase != "APPROACH_ZONE":
            break
    return ctrl


@pytest.mark.parametrize("cid", [CID_ORDINARY, CID_CORE, CID_CASUALTY])
def test_first_trip_goes_around_a_block_in_front_of_the_frame(cid):
    ctrl = _approach([ZONE, {**AHEAD, "cid": cid}])
    assert (ctrl.phase, ctrl.reason, ctrl.deliver_detours) == ("DETOUR_BACK", "wrong_item_ahead", 1)


def test_first_trip_lets_go_when_the_way_stays_blocked():
    ctrl = _approach([ZONE, AHEAD], detours=FIRST_AHEAD_DETOURS)
    assert (ctrl.state, ctrl.reason) == ("RECOVER", "first_path_blocked")


@pytest.mark.parametrize("dets, delivered", [
    ([ZONE, _det(CID_ORDINARY, 554, 706, 205, 495)], 0),        # 20:07 日志：手中的货，底边在画面下部
    ([ZONE, _det(CID_ORDINARY, 620, 330, 70, 262)], 0),         # 已在安全区里
    ([ZONE, _det(CID_ORDINARY, 1020, 440, 90, 345)], 0),        # 在车身侧面，不会被顶到
    ([ZONE, AHEAD], 1),                                         # 首绿确认之后照旧
])
def test_first_trip_is_not_disturbed_by_harmless_blocks(dets, delivered):
    ctrl = _approach(dets, delivered)
    assert ctrl.state == "DELIVER" and ctrl.phase == "APPROACH_ZONE" and ctrl.deliver_detours == 0
