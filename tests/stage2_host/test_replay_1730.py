"""2026-12-25 17:30、17:34 实车日志根因复现与回归测试：首趟必须且只能运 1 个绿块。

1. 首绿阶段低头画面里并排的两个绿框不再当成“一块的两个面”合并；
2. 合框检查和途中复查时，任何一帧看到多块就放下，不能被后面漏检的帧盖掉；
3. 选标时只抓干净的单个绿块，挤着别的物块就先撞散或换角度，不硬抓，也不在原地来回看。
首绿确认之后的行为不变。
"""

from __future__ import annotations

import math
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from pi_stage2.stage2_controller import (
    ILLEGAL_BEFORE_MOVE,
    PLOW_CLOSE_DEG,
    PLOW_OPEN_DEG,
    Stage2Controller,
    drop_duplicates,
)
from pi_stage2.uart_mcu import wrap_yaw_deg
from pi_stage2.vision_pipeline import CID_CASUALTY, CID_CORE, CID_ORDINARY, FOCAL_PX, GROUND_K_M
from sim_match import CUBE, Block, MatchSim


def _det(cid: int, cx: float, y2: int, w: int, y1: int, score: float = 0.9) -> dict:
    """与日志 dets 相同的字段顺序：[cid, cx, y2, w, y1, score]。"""
    x1 = int(round(cx - w / 2.0))
    return {"cid": cid, "x1": x1, "y1": y1, "x2": x1 + w, "y2": y2, "score": score, "source": "yolo", "div_xy": None}


def _on_ground(cid: int, fwd: float, right: float) -> dict:
    """高位画面里，相机前方 fwd、右侧 right 米处的物块。"""
    y2 = 120.0 + GROUND_K_M / fwd
    w = 0.27 * (y2 - 120.0)
    return _det(cid, 640.0 + FOCAL_PX * right / fwd, int(round(y2)), int(round(w)), int(round(y2 - 1.1 * w)))


TWO_1730 = [_det(0, 808, 550, 228, 329, 0.51), _det(0, 668, 547, 227, 329, 0.49)]      # 17:30 [0185]
# 17:34 [0148]：分数没有记录；两框 y2 差 45，旧代码只有在一框低于 0.50 时才会合并，据此取 0.45
TWO_1734 = [_det(0, 552, 503, 239, 266, 0.60), _det(0, 412, 548, 247, 313, 0.45)]
THREE_1734 = [*TWO_1734, _det(0, 760, 520, 235, 290)]                                 # 17:34 [0146]：头两帧 3 个绿框
ONE_TWO_FACES = [_det(0, 610, 520, 228, 300, 0.80), _det(0, 670, 526, 222, 305, 0.45)]    # 几乎重合的双面框
ONE = [_det(0, 640, 520, 228, 300)]


def _step(ctrl: Stage2Controller, now: float, dets=(), yaw: float = -90.0):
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
    """从 GRAB:CHECK 开始逐帧喂低头画面（最后一帧重复），返回离开 CHECK 时的（控制器, 指令）。"""
    ctrl = _ctrl(delivered)
    ctrl.state, ctrl.phase, ctrl.t0, ctrl.deadline, ctrl.grab_prev_cargo = "GRAB", "CHECK", 1.0, 2.1, None
    ctrl.last_cmd, ctrl.last_frame_t = ctrl._cmd(), -1.0
    assert ctrl.last_cmd.plow_deg == PLOW_CLOSE_DEG
    for i in range(20):
        cmd = _step(ctrl, 1.36 + 0.04 * i, frames[min(i, len(frames) - 1)])
        if ctrl.phase != "CHECK":
            break
    return ctrl, cmd


# ---------------------------------------------------------------- 根因 1、2：载货判定
@pytest.mark.parametrize("frames", [
    [TWO_1730],
    [TWO_1734],
    [THREE_1734, THREE_1734, TWO_1734],     # 17:34 [0146]→[0149]：3 框之后只剩 2 框，旧代码合并后确认
    [ONE, TWO_1730, ONE],                   # 中间一帧看清是两块
    [TWO_1730, ONE],                        # 第一帧看清，后面被挡住
    [[*ONE, _det(CID_CORE, 760, 500, 160, 360)]],
])
def test_first_trip_never_leaves_with_more_than_one_block(frames):
    ctrl, cmd = _check(frames)
    assert (ctrl.state, ctrl.phase, ctrl.reason) == ("RECOVER", "BACK", "illegal_load")
    assert cmd.plow_deg == PLOW_OPEN_DEG and ctrl.carrying_cid is None


@pytest.mark.parametrize("faces", [ONE, ONE_TWO_FACES])
def test_single_green_is_still_confirmed_in_two_frames(faces):
    assert len(drop_duplicates(faces, strict=True)) == 1
    ctrl, _ = _check([faces])
    assert (ctrl.state, ctrl.reason, ctrl.carrying_cid) == ("DELIVER", "carry_confirmed", CID_ORDINARY)


@pytest.mark.parametrize("load, cids", [
    (TWO_1730, (CID_ORDINARY,)),
    ([_det(0, 480, 540, 200, 340), _det(0, 800, 540, 200, 340)], (CID_ORDINARY,)),
    ([_det(0, 480, 540, 200, 340), _det(CID_CORE, 760, 540, 180, 360)], (CID_ORDINARY, CID_CORE)),
])
def test_two_supplies_stay_legal_after_the_first_green(load, cids):
    ctrl, _ = _check([load], delivered=1)
    assert (ctrl.state, ctrl.reason, ctrl.carrying_cids) == ("DELIVER", "carry_confirmed", cids)


@pytest.mark.parametrize("delivered, state", [(0, "RECOVER"), (1, "DELIVER")])
def test_load_check_on_the_way_drops_a_double_first_green(delivered, state):
    ctrl = _ctrl(delivered)
    ctrl.carrying_cid, ctrl.carrying_cids = CID_ORDINARY, (CID_ORDINARY,)
    ctrl.last_cmd = ctrl._start_load_check("retry_load_check")
    t, seen = 1.0, []
    while ctrl.phase == "LOAD_CHECK" and t < 2.5:
        t += 0.05
        cmd = _step(ctrl, t, TWO_1734 if t > 1.31 else ONE, yaw=0.0)
        seen.append(ctrl.reason)
    assert ctrl.state == state
    if delivered == 0:
        assert ctrl.reason == "illegal_load" and cmd.plow_deg == PLOW_OPEN_DEG and "load_confirmed" not in seen


def test_repeated_rejection_moves_on_instead_of_regrabbing_from_the_same_angle():
    """单块绿也可能一直出两个框：连拒两次后必须换位置，不能对着同一块抓了又放。"""
    green = _on_ground(CID_ORDINARY, 0.8, 0.0)
    for streak, moves_on in ((ILLEGAL_BEFORE_MOVE - 1, False), (ILLEGAL_BEFORE_MOVE, True)):
        ctrl = _ctrl()
        ctrl.illegal_streak = streak - 1
        ctrl.last_cmd = ctrl._start_recover("illegal_load")
        t, yaw, seen = 1.0, -90.0, []
        while t < 5.0 and ctrl.phase != "MOVE_TURN" and ctrl.state != "APPROACH":
            t += 0.05
            cmd = _step(ctrl, t, [green] if abs(yaw + 90.0) < 5.0 else [], yaw)
            if cmd.mode == 2:
                yaw += max(-4.0, min(4.0, wrap_yaw_deg(cmd.target_yaw_deg - yaw)))
            seen.append(ctrl.state)
        assert (ctrl.phase == "MOVE_TURN") is moves_on
        assert ("APPROACH" in seen) is not moves_on


# ---------------------------------------------------------------- 根因 3：选标
FRONT = _on_ground(CID_ORDINARY, 0.80, 0.0)


def _scanning(delivered: int = 0) -> Stage2Controller:
    ctrl = _ctrl(delivered)
    ctrl.state, ctrl.phase, ctrl.deadline = "SCAN", "", None
    return ctrl


def test_green_with_another_right_behind_it_is_split_not_grabbed():
    ctrl = _scanning()
    _step(ctrl, 1.1, [FRONT, _on_ground(CID_ORDINARY, 1.0, 0.0)])
    assert (ctrl.state, ctrl.phase) == ("RAM", "AIM")


@pytest.mark.parametrize("other", [CID_CORE, CID_CASUALTY])
def test_crowded_green_that_cannot_be_split_is_seen_from_another_angle(other):
    """后方 0.2m、偏 0.15m：不挨着所以撞不了，但会被一起铲进来。必须换位置，不能硬抓或原地来回看。"""
    ctrl, dets = _scanning(), [FRONT, _on_ground(other, 1.0, 0.15)]
    _step(ctrl, 1.1, dets)
    assert (ctrl.state, ctrl.phase, ctrl.reason) == ("SCAN", "MOVE_TURN", "relocate_turn")



def test_crowded_green_is_only_looked_at_again_after_moving():
    ctrl = _scanning()
    _step(ctrl, 1.6, [FRONT, _on_ground(CID_CORE, 1.0, 0.15)])
    assert [m["cid"] for m in ctrl.item_mem] == [CID_ORDINARY, CID_CORE]
    ctrl.yaw = 0.0              # 已转开，绿块不在眼前
    ctrl.relocated_t = 1.0      # 看到它之后还没换过位置
    assert ctrl._recall_item_yaw(True) is None
    ctrl.relocated_t = 1.7      # 换过位置了，值得回头再看
    assert ctrl._recall_item_yaw(True) is not None


def test_green_that_would_scoop_another_green_is_not_the_target():
    behind = _on_ground(CID_ORDINARY, 1.0, 0.15)
    ctrl = _scanning()
    _step(ctrl, 1.1, [FRONT, behind])
    assert ctrl.target is None or ctrl.target["x1"] == behind["x1"]


@pytest.mark.parametrize("neighbour", [(CID_ORDINARY, 0.90, 0.06), (CID_CORE, 1.0, 0.15)])
def test_clean_green_is_preferred_over_a_closer_crowded_one(neighbour):
    clean = _on_ground(CID_ORDINARY, 1.05, -0.45)
    ctrl = _scanning()
    _step(ctrl, 1.1, [FRONT, _on_ground(*neighbour), clean])
    assert ctrl.state == "APPROACH" and ctrl.target["x1"] == clean["x1"]


def test_target_that_turns_out_crowded_is_skipped_for_a_while():
    """转正后才看到旁边还有物块：退出并跳过这个方位，否则会在两个角度之间来回锁定。"""
    ctrl = _ctrl()
    ctrl._start_approach(dict(FRONT))
    dets, t = [FRONT, _on_ground(CID_CORE, 0.95, 0.12)], 1.0
    while ctrl.state == "APPROACH" and t < 2.0:
        t += 0.05
        _step(ctrl, t, dets)
    assert (ctrl.state, ctrl.reason) == ("SCAN", "target_not_clean")
    assert ctrl._is_avoided(FRONT)


def test_target_choice_after_the_first_green_is_unchanged():
    ctrl = _scanning(delivered=1)
    _step(ctrl, 1.1, [FRONT, _on_ground(CID_ORDINARY, 1.0, 0.15)])
    assert ctrl.state == "APPROACH"


# ---------------------------------------------------------------- 闭环
class SideBySideSim(MatchSim):
    """框里有几块就并排放几块；原仿真会把它们叠在一起，画面上就像一块。"""

    def _update_blocks(self, plow: int) -> None:
        super()._update_blocks(plow)
        held = [b for b in self.blocks if b.held]
        if len(held) > 1:
            fwd = self._rel(held[0].x, held[0].y)[0]
            for i, b in enumerate(held):
                b.x, b.y = self._at(fwd, (i - 0.5 * (len(held) - 1)) * CUBE)

    def _at(self, fwd: float, right: float) -> tuple[float, float]:
        a = math.radians(self.yaw)
        return self.x - math.sin(a) * fwd + math.cos(a) * right, self.y + math.cos(a) * fwd + math.sin(a) * right


@pytest.mark.parametrize("seed", range(4))
def test_closed_loop_first_trip_carries_exactly_one_green(seed):
    """绿块成对紧挨着摆放，跑到首绿确认为止：每次确认载货时框里都只能有 1 块绿。"""
    sim = SideBySideSim(seed, "red", full_speed_mps=1.4, cids=(0, 0, 0, 0))
    base = [(-0.45, -0.10), (0.40, 0.05)]
    sim.blocks = [Block(CID_ORDINARY, x + dx, y + 0.01 * seed) for x, y in base for dx in (0.0, CUBE + 0.004)]
    sim.ctrl.opening_done = True
    step, loads = sim.ctrl.step, []

    def spy(now, dets, **kw):
        cmd = step(now, dets, **kw)
        if sim.ctrl.reason == "carry_confirmed" and sim.ctrl.delivered_ordinary < 1 and sim.ctrl.t0 == now:
            loads.append([b.cid for b in sim.blocks if b.held])
        return cmd

    sim.ctrl.step = spy
    while sim.t < 90.0 and sim.ctrl.delivered_ordinary < 1:
        sim.run(sim.t + 3.0)
    assert sim.ctrl.delivered_ordinary >= 1 and loads
    assert all(load == [CID_ORDINARY] for load in loads), loads
