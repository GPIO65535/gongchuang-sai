"""2026-12-23 晚三趟实车日志的回归测试：检测框、航向取自日志原始数据。"""

from __future__ import annotations

import math

from pi_stage2 import stage2_controller as sc
from pi_stage2.stage2_controller import Stage2Controller
from pi_stage2.vision_pipeline import CID_CASUALTY, CID_HAZARD, CID_ORDINARY, CID_RED_ZONE

HOME = 0.0


def _det(cid, cx, y2, w, y1, score=0.9):
    return dict(cid=cid, x1=cx - w // 2, y1=y1, x2=cx + w // 2, y2=y2, score=score, source="yolo", div_xy=None)


def _step(ctrl, now, dets=(), yaw=0.0):
    return ctrl.step(
        now, [dict(d) for d in dets], mcu_yaw_deg=yaw, mcu_state="STAGE2_PILOT", mcu_zone=3, alliance="red",
        frame_t=now, wheel_pwm=(0, 0), wheel_t=now,
    )


def _carry(ctrl, phase, now, limit):
    ctrl.state, ctrl.phase, ctrl.t0, ctrl.deadline, ctrl.carry_t = "DELIVER", phase, now, now + limit, now
    ctrl.carrying_cid, ctrl.carrying_cids, ctrl.carrying_n = CID_ORDINARY, (CID_ORDINARY,), 1


def test_zone_corner_at_the_frame_edge_is_not_completed_into_a_half_zone():
    """18:56 那趟 70.4s：右边缘只露出安全区一角，被当成右半舱往左补了半个舱，绿块推到区外。"""
    ctrl = Stage2Controller()
    _step(ctrl, 1.0)
    _carry(ctrl, "APPROACH_ZONE", 1.0, 9.0)
    corner = _det(CID_RED_ZONE, 1144, 517, 269, 279, 0.76)
    ctrl.zone_full_t = 1.0
    ctrl.zone_anchor = (ctrl._home_lateral((0.6, 0.0)) + 0.1, 8.0, ctrl.odo_path)    # 里程早已偏了的参考
    _step(ctrl, 8.1, [corner], 29.9)
    zone = next(d for d in ctrl.dets if d["cid"] == CID_RED_ZONE)
    assert zone.get("half") is None and ctrl._zone_aim_x(zone) > 1000


def test_one_green_seen_as_two_boxes_is_still_delivered():
    """19:04 那趟 80.9s：同一绿块的两个面各出一个框，被判“看不清载货”，扔掉后又去撞堆。"""
    ctrl = Stage2Controller()
    _step(ctrl, 1.0)
    _carry(ctrl, "LOAD_CHECK", 1.0, sc.LOAD_CHECK_S)
    ctrl.last_frame_t = -1.0
    faces = [_det(CID_ORDINARY, 832, 549, 227, 334, 0.58), _det(CID_ORDINARY, 1006, 555, 220, 339, 0.35)]
    now = 1.0
    while ctrl.phase == "LOAD_CHECK" and now < 3.0:
        now += 0.05
        _step(ctrl, now, faces, 58.5)
    assert ctrl.state == "DELIVER" and ctrl.reason in ("load_confirmed", "load_assumed")


def test_two_separate_greens_are_still_counted_as_two():
    """首趟超过 1 个绿块本轮就结束，去重不能把两块真的并成一块。"""
    far = [_det(CID_ORDINARY, 480, 549, 227, 334, 0.58), _det(CID_ORDINARY, 740, 555, 220, 339, 0.35)]
    sure = [_det(CID_ORDINARY, 600, 549, 227, 334, 0.80), _det(CID_ORDINARY, 760, 555, 220, 339, 0.70)]
    assert len(sc.drop_duplicates(far)) == 2 and len(sc.drop_duplicates(sure)) == 2


def test_stale_or_harmless_memory_does_not_make_it_drop_the_cargo():
    """19:04 那趟 101s、108s、111s：同一块绿抓起又放下三次，每次都是守门拦下转向。"""
    ctrl = Stage2Controller()
    _step(ctrl, 1.0)
    for gap, cid, dropped in ((0.72, CID_ORDINARY, False), (0.50, CID_HAZARD, True), (0.50, CID_ORDINARY, True)):
        ctrl.home_rim = (ctrl._along_home(ctrl.odo_x, ctrl.odo_y) + gap, ctrl.now, ctrl.odo_path)
        _carry(ctrl, "TURN_HOME", 1.0, 3.0)
        ctrl.yaw, ctrl.guard_t, ctrl.clear_moves = 119.0, ctrl.now, 3
        x, y = ctrl._to_world((0.10, 0.25))
        ctrl.item_mem = [dict(cid=cid, x=x, y=y, t=ctrl.now, skip=-1e9, miss=0)]
        cmd = ctrl._guard_turn(ctrl._cmd(yaw=HOME, turn=True))
        assert (ctrl.state == "RECOVER") is dropped and (cmd.speed_pwm < 0) is dropped


def test_home_bearing_is_known_from_the_opening_pile():
    """18:54 那趟 58s 起：车在场外一侧朝 0 度盲找安全区，三次都没找到。大堆在场地正中，据此可知方位。"""
    ctrl = Stage2Controller()
    _step(ctrl, 1.0)
    ctrl.ram_kind, ctrl.carrying_cid = "deep", CID_CASUALTY
    ctrl._start_charge((640.0, 330))
    home = sc.compute_home_zone_yaw(ctrl.mcu_zone, ctrl.alliance)
    h = math.radians(home)
    ctrl.odo_x += 1.2 * math.cos(h)      # 车偏到右侧 1.2 米
    ctrl.odo_y += 1.2 * math.sin(h)
    assert 25.0 < sc.wrap_yaw_deg(ctrl._home_bearing() - home) < 80.0


def test_backs_a_little_further_when_a_clean_green_sits_right_beside_the_car():
    """18:56 那趟 78.6s：绿块在车旁 0.36m、偏右 0.17m，看得见却不能抓，于是又去撞别的堆。"""
    beside, far = _det(CID_ORDINARY, 225, 625, 134, 480), _det(CID_ORDINARY, 640, 420, 90, 330)
    for dets, more in (([beside], True), ([far], False), ([], False)):
        ctrl = Stage2Controller()
        _step(ctrl, 1.0)
        ctrl.opening_done = True
        ctrl.state, ctrl.phase, ctrl.t0, ctrl.deadline = "RAM", "BACK", 1.0, 1.0 + sc.RAM_BACK_SIDE_S
        ctrl.ram_back_m = ctrl.odo_signed + sc.RAM_BACK_M + 0.02
        _step(ctrl, 1.1, dets)
        assert (ctrl.state == "RAM" and ctrl.phase == "BACK") is more
