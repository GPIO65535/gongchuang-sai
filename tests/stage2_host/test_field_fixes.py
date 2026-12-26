"""针对 c679937 实车四大问题的专项回归测试：
1. 合框上抬（PLOW_CLOSE_DEG = 88）
2. 物块挤在一起（含绿+蓝、双块贴近）能够撞散，且己方区方向有足够距离余量时允许撞散不原地转圈
3. 搜索目标记忆与 APPROACH 转向丢帧缓冲，消除原地转圈
4. 找到安全区后不因远处/侧边蓝块、门口误检或残缺角误补全而放弃推坡
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from sim_match import HELD, ZONE_FRONT, Block, MatchSim
from test_replay_1650 import CoastSim

from pi_stage2 import stage2_controller as sc
from pi_stage2 import vision_pipeline as vp
from pi_stage2.camera_hailo import CameraHailoSource, DEFAULT_CLASSES, decode_hailo_nms
from pi_stage2.stage2_controller import (
    PLOW_CLOSE_DEG,
    PLOW_CRUISE_DEG,
    PLOW_OPEN_DEG,
    PLOW_PRELIFT_DEG,
    Stage2Controller,
    _hazard_blocks_delivery,
    detect_yolo_cluster,
    drop_duplicates,
)
from pi_stage2.vision_pipeline import (
    CID_CASUALTY,
    CID_BLUE_ZONE,
    CID_CORE,
    CID_HAZARD,
    CID_ORDINARY,
    CID_RED_ZONE,
    FIRST_GREEN_CORE_CONF,
    VisionPipeline,
    in_closed_box,
)


def _det(cid, cx, y2, w, h=None, score=0.9, div_xy=None):
    h = h if h is not None else w
    return {
        "cid": cid,
        "x1": int(cx - w / 2),
        "y1": int(y2 - h),
        "x2": int(cx + w / 2),
        "y2": int(y2),
        "score": score,
        "source": "yolo",
        "div_xy": div_xy,
    }


def _step(ctrl, now, dets=(), yaw=0.0, cv_blobs=None, alliance="red"):
    return ctrl.step(
        now,
        [dict(d) for d in dets],
        mcu_yaw_deg=yaw,
        mcu_state="STAGE2_PILOT",
        mcu_zone=3,
        alliance=alliance,
        frame_t=now,
        cv_blobs=cv_blobs or [],
    )


def test_plow_close_angle_lifted_from_92_to_88():
    assert PLOW_CRUISE_DEG < PLOW_CLOSE_DEG == 88 < 92
    ctrl = Stage2Controller()
    for deg, expected_closed in (
        (PLOW_OPEN_DEG, False),
        (PLOW_PRELIFT_DEG, False),
        (PLOW_CRUISE_DEG, True),
        (PLOW_CLOSE_DEG, True),
    ):
        ctrl.last_cmd = ctrl._cmd(plow=deg)
        assert ctrl.is_plow_closed is expected_closed


def test_touching_blocks_without_opencv_blob_trigger_ram():
    """两块紧挨（例如绿块挨着蓝块或橙块），即使 OpenCV 没出大堆框，也能触发撞散。"""
    green = _det(CID_ORDINARY, 620, 420, 75)
    blue = _det(CID_HAZARD, 705, 420, 75)
    cluster = detect_yolo_cluster([green, blue], need_first_green=True, opening_done=True)
    assert cluster is not None and cluster[3] is True

    ctrl = Stage2Controller()
    ctrl.opening_done = True
    cmd = _step(ctrl, 1.0, [green, blue], yaw=-90.0)
    assert ctrl.state == "RAM" and ctrl.phase == "AIM"
    assert cmd.plow_deg == PLOW_CLOSE_DEG


def test_ram_toward_home_zone_allowed_when_far_enough_but_blocked_when_close():
    """堆在己方区方向且离安全区足够远时允许柔和撞散（避免原地转圈）；贴近安全区时仍然禁撞。"""
    ctrl = Stage2Controller()
    ctrl.opening_done = True
    green = _det(CID_ORDINARY, 610, 460, 85)
    orange = _det(CID_CASUALTY, 700, 460, 100)
    # 场景1：朝向己方区（0度），但安全区远在视野之外（中心区域）-> 允许 soft ram
    _step(ctrl, 1.0, [green, orange], yaw=0.0)
    assert ctrl.state == "RAM" and ctrl.soft_ram is True

    # 场景2：安全区近在前方 y2=420（离堆很近）-> 必须禁撞，绝不把物块撞进安全区
    ctrl2 = Stage2Controller()
    ctrl2.opening_done = True
    near_zone = _det(CID_RED_ZONE, 640, 420, 620, h=140, div_xy=(640, 350))
    _step(ctrl2, 1.0, [green, orange, near_zone], yaw=0.0)
    assert ctrl2.state != "RAM"


def test_clean_isolated_block_grabbed_before_small_clump():
    """中场如果视野里同时有干净单块和远处的 2 块小团，优先直接去抓干净单块，少撞多送。"""
    ctrl = Stage2Controller()
    ctrl.opening_done = True
    clean_green = _det(CID_ORDINARY, 400, 440, 80)
    clump_g = _det(CID_ORDINARY, 920, 320, 55)
    clump_o = _det(CID_CASUALTY, 980, 320, 70)
    _step(ctrl, 1.0, [clean_green, clump_g, clump_o], yaw=-90.0)
    assert ctrl.state == "APPROACH"


def test_side_or_behind_zone_blue_does_not_abort_delivery():
    """横向 35cm 外侧或位于安全区后方的蓝块，不应打断进舱推坡。"""
    zone = _det(CID_RED_ZONE, 640, 500, 640, h=160, div_xy=(640, 420))
    # 蓝块在 x=420, y2=365 -> 离车中心横向约 0.35m，且远于安全区前沿
    side_far_blue = _det(CID_HAZARD, 420, 365, 60)
    assert _hazard_blocks_delivery([zone, side_far_blue], home_zone=zone) is False

    # 蓝块正挡在车头正前方、安全区前面 -> 必须拦下
    blocking_blue = _det(CID_HAZARD, 640, 540, 90)
    assert _hazard_blocks_delivery([zone, blocking_blue], home_zone=zone) is True


def test_load_check_deduplicates_dual_face_and_resumes_approach():
    """门口低头复查时，同一绿块检出两个重叠框不误判超载，确认后直接进 APPROACH_ZONE 推坡。"""
    ctrl = Stage2Controller()
    _step(ctrl, 1.0, [], yaw=0.0)
    ctrl.carrying_cid, ctrl.carrying_cids = CID_ORDINARY, (CID_ORDINARY,)
    ctrl.carry_t = 0.5
    ctrl.home_zone_yaw = 0.0
    ctrl._start_load_check("hazard_side_check")
    faces = [
        _det(CID_ORDINARY, 620, 540, 220, h=200, score=0.68),
        _det(CID_ORDINARY, 710, 545, 210, h=200, score=0.35),
    ]
    assert len(drop_duplicates(faces)) == 1
    now = 1.0
    while ctrl.phase == "LOAD_CHECK" and now < 2.5:
        now += 0.05
        _step(ctrl, now, faces, yaw=0.0)
    assert ctrl.state == "DELIVER" and ctrl.phase == "APPROACH_ZONE"


def test_stale_clipped_zone_corner_not_completed_to_half_zone():
    """画面右边缘只露出一小角且久未看全安全区时，不能误补全成半舱导致推偏到区外。"""
    ctrl = Stage2Controller()
    _step(ctrl, 1.0, [], yaw=0.0)
    ctrl.state, ctrl.phase, ctrl.t0, ctrl.deadline = "DELIVER", "APPROACH_ZONE", 1.0, 9.0
    ctrl.carrying_cid, ctrl.carrying_cids = CID_ORDINARY, (CID_ORDINARY,)
    ctrl.zone_full_t = 1.0
    ctrl.zone_anchor = (ctrl._home_lateral((0.6, 0.0)) + 0.1, 8.0, ctrl.odo_path)
    corner = {
        "cid": CID_RED_ZONE,
        "x1": 1010,
        "y1": 279,
        "x2": 1279,
        "y2": 517,
        "score": 0.76,
        "source": "yolo",
        "div_xy": None,
    }
    _step(ctrl, 8.1, [corner], yaw=25.0)
    zone = next(d for d in ctrl.dets if d["cid"] == CID_RED_ZONE)
    assert zone.get("half") is None and ctrl._zone_aim_x(zone) > 1000.0


def test_scan_recalls_remembered_item_instead_of_blind_spinning():
    """看过一个可抓绿块后，视野空了会直接转向记忆点，不再盲目原地扫圈。"""
    ctrl = Stage2Controller()
    ctrl.opening_done = True
    green = _det(CID_ORDINARY, 900, 380, 75)
    # 1. 先在 yaw=0 时看见右前方的绿块（记入 item_mem）
    _step(ctrl, 1.0, [green], yaw=0.0)
    assert len(ctrl.item_mem) == 1
    # 2. 车身转到 yaw=90 看不见目标，进入 SCAN LOOK 到期 -> 应该直接 recall_item 转回绿块方向
    ctrl.state, ctrl.phase, ctrl.t0, ctrl.deadline = "SCAN", "LOOK", 1.2, 1.3
    _step(ctrl, 1.35, [], yaw=90.0)
    assert ctrl.state == "SCAN" and ctrl.phase == "TURN" and ctrl.reason == "recall_item"
    assert -40.0 <= ctrl.heading <= 15.0


def test_soft_ram_does_not_brake_before_reaching_distant_pile():
    """19:58 日志 16.7s/18.6s/27.0s：soft_ram 在堆还远（y2=320）时绝不能提前开始 0.36s 倒计时。"""
    ctrl = Stage2Controller()
    ctrl.opening_done = True
    far_green = _det(CID_ORDINARY, 620, 320, 62)
    far_orange = _det(CID_CASUALTY, 685, 320, 72)
    _step(ctrl, 1.0, [far_green, far_orange], yaw=0.0)
    assert ctrl.state == "RAM" and ctrl.phase == "AIM"
    _step(ctrl, 1.15, [far_green, far_orange], yaw=0.0)
    assert ctrl.phase == "CHARGE" and ctrl.soft_ram is True
    # 推进 0.55s 时堆还在 y2=370，仍应持续加速冲向堆，不应提前刹车
    cmd = _step(ctrl, 1.70, [_det(CID_ORDINARY, 620, 370, 74), _det(CID_CASUALTY, 690, 370, 86)], yaw=0.0)
    assert ctrl.phase == "CHARGE" and cmd.speed_pwm == sc.SOFT_RAM_PWM and ctrl.ram_through_t is None


def test_tiny_edge_zone_artifact_does_not_abort_ram():
    """19:58 日志 4.11s：画面最左侧宽 88px 的安全区边缘噪点框不应打断大堆撞散。"""
    ctrl = Stage2Controller()
    ctrl.opening_done = True
    tiny_edge_zone = {"cid": CID_RED_ZONE, "x1": 0, "y1": 400, "x2": 88, "y2": 516, "score": 0.6, "source": "yolo", "div_xy": None}
    blob = [{"cx": 278.0, "y2": 720, "bw": 540, "area": 102240, "pile_score": 4.2}]
    _step(ctrl, 1.0, [tiny_edge_zone], yaw=57.3, cv_blobs=blob)
    assert ctrl.state == "RAM"


def test_blue_20cm_off_center_does_not_block_delivery():
    """19:58 日志 54.98s/57.85s/61.35s：横向 19~22cm 外侧的蓝块不在车轮轨迹内，不应拦截送货。"""
    off_side_blue = _det(CID_HAZARD, 921, 375, 76)   # near_edge lat ~ 0.197m
    assert _hazard_blocks_delivery([off_side_blue]) is False
    in_track_blue = _det(CID_HAZARD, 700, 480, 90)   # near_edge lat ~ 0.01m
    assert _hazard_blocks_delivery([in_track_blue]) is True


def test_hazard_side_check_does_not_drop_shadowed_black_block():
    """19:58 日志 128.82s：门口仅复查车旁蓝块时，无蓝块但黑块在阴影中漏检不应判 load_lost 扔货。"""
    ctrl = Stage2Controller()
    _step(ctrl, 1.0, [], yaw=0.0)
    ctrl.carrying_cid, ctrl.carrying_cids = sc.CID_CORE, (sc.CID_CORE,)
    ctrl.carry_t = 0.5
    ctrl.home_zone_yaw = 0.0
    ctrl._start_load_check("hazard_side_check")
    for i in range(1, 12):
        _step(ctrl, 1.0 + 0.05 * i, [], yaw=0.0)
        if ctrl.phase != "LOAD_CHECK":
            break
    assert ctrl.state == "DELIVER" and ctrl.phase == "APPROACH_ZONE" and ctrl.carrying_cid == sc.CID_CORE


def test_gentler_reverse_pwms_with_stuck_retreat_boost():
    """平地倒车柔和、常规退坡稳过 20mm 紫边、卡坡延长退坡才加力。"""
    assert abs(sc.BACK_PWM) <= 8500
    assert 9500 <= abs(sc.RETREAT_PWM) <= 10500
    assert abs(sc.RETREAT_STUCK_PWM) >= 11000


def test_passive_first_green_confirmation_unlocks_orange_and_black():
    """20:16 日志 36.58s：高位清晰看到左舱内已有绿块连续 3 帧时，被动确认首绿以解锁橙/黑。"""
    ctrl = Stage2Controller()
    ctrl.opening_done = True
    zone = {"cid": CID_RED_ZONE, "x1": 296, "y1": 280, "x2": 1270, "y2": 505, "score": 0.9, "source": "yolo", "div_xy": (873, 392)}
    green_in_bay = _det(CID_ORDINARY, 554, 337, 75, h=70)
    _step(ctrl, 1.5, [], yaw=-9.3)
    for i in range(3):
        _step(ctrl, 2.0 + 0.05 * i, [zone, green_in_bay], yaw=-9.3)
    assert ctrl.delivered_ordinary == 1


def test_items_inside_flickering_or_remembered_safe_zone_are_not_regrabbed():
    """20:16 日志 42.18s / 162s：安全区单帧闪烁丢框或只检出半边时，绝不再去抓区内的绿块。"""
    ctrl = Stage2Controller()
    ctrl.opening_done = True
    zone = {"cid": CID_RED_ZONE, "x1": 100, "y1": 250, "x2": 1100, "y2": 680, "score": 0.9, "source": "yolo", "div_xy": (600, 460)}
    green_inside = _det(CID_ORDINARY, 450, 420, 90)
    _step(ctrl, 2.0, [zone, green_inside], yaw=0.0)
    # 下一帧安全区闪烁丢失（Z=[]），但 2 秒记忆仍在 -> 不应锁定区内的绿块
    _step(ctrl, 2.1, [green_inside], yaw=2.0)
    assert ctrl.state != "APPROACH"


def test_approach_zone_scans_in_place_instead_of_blind_driving_out_of_arena():
    """20:16 日志 70~95s：本趟还没看到安全区时，APPROACH_ZONE 先原地广角扫描，不盲目往前开出场外。"""
    ctrl = Stage2Controller()
    ctrl.carrying_cid, ctrl.carrying_cids = CID_ORDINARY, (CID_ORDINARY,)
    ctrl.state, ctrl.phase, ctrl.t0, ctrl.deadline = "DELIVER", "APPROACH_ZONE", 1.0, 7.0
    ctrl.home_zone_yaw = 0.0
    cmd = _step(ctrl, 1.05, [], yaw=0.0)
    assert cmd.speed_pwm == 0 and cmd.mode == sc.CTRL_MODE_TURN_YAW


@pytest.mark.parametrize("interrupt", [None, "frame_gap", "pile_lost"])
def test_opening_ram_without_cv_blobs_keeps_tracking_outer_orange_pile(interrupt):
    """2026-12-26 16:24 日志：无 OpenCV blobs、外圈仅见橙+蓝块时，开局 RAM:CHARGE 绝不能在 0.25s 误报 ram_pile_lost。"""
    ctrl = Stage2Controller()
    far_pile = [
        _det(CID_CASUALTY, 526, 344, 42, h=39),
        _det(CID_CASUALTY, 613, 359, 56, h=42),
        _det(CID_CASUALTY, 698, 348, 45, h=38),
        _det(CID_HAZARD, 662, 355, 35, h=37),
    ]
    # 进入 RAM:AIM 并等待 0.12s 切入 RAM:CHARGE（无 cv_blobs）
    _step(ctrl, 1.00, far_pile, yaw=44.0)
    assert (ctrl.state, ctrl.phase) == ("RAM", "AIM")
    _step(ctrl, 1.12, far_pile, yaw=44.0)
    assert (ctrl.state, ctrl.phase) == ("RAM", "CHARGE")
    assert ctrl.opening_done is False

    offset = 0.0
    if interrupt:
        if interrupt == "frame_gap":
            _step(ctrl, 2.20, far_pile, yaw=44.0)
            assert ctrl.reason == "resume_frame_gap"
            offset = 1.25
        else:
            _step(ctrl, 1.22, [], yaw=44.0)
            _step(ctrl, 1.40, [], yaw=44.0)
            assert ctrl.reason == "ram_pile_lost"
            offset = 0.45
        assert ctrl.state == "SCAN"
        assert not ctrl.opening_done and ctrl.ram_count == 0 and not ctrl.ram_spots
        _step(ctrl, 1.00 + offset, far_pile, yaw=44.0)
        assert (ctrl.state, ctrl.phase) == ("RAM", "AIM")
        cmd = _step(ctrl, 1.12 + offset, far_pile, yaw=44.0)
        assert (ctrl.state, ctrl.phase, cmd.speed_pwm) == ("RAM", "CHARGE", sc.RAM_PWM)

    # 跨越原 0.25s 丢堆窗口（1.12s -> 1.50s），堆仍未见绿块，必须持续冲锋不得误报 ram_pile_lost
    mid_pile = [
        _det(CID_CASUALTY, 514, 375, 48, h=44),
        _det(CID_CASUALTY, 600, 392, 62, h=48),
        _det(CID_CASUALTY, 694, 378, 50, h=42),
        _det(CID_HAZARD, 658, 386, 40, h=42),
    ]
    for t in (1.22, 1.32, 1.42, 1.52):
        cmd = _step(ctrl, t + offset, mid_pile, yaw=44.5)
        assert (ctrl.state, ctrl.phase) == ("RAM", "CHARGE")
        assert cmd.speed_pwm == sc.RAM_PWM

    # 真正冲到堆前（y2>=440）并跑完冲穿时长，才进入 BRAKE 并置 opening_done=True
    near_pile = [
        _det(CID_CASUALTY, 500, 460, 80, h=70),
        _det(CID_CASUALTY, 610, 480, 95, h=78),
        _det(CID_CASUALTY, 720, 465, 82, h=72),
        _det(CID_HAZARD, 665, 472, 65, h=68),
    ]
    _step(ctrl, 1.60 + offset, near_pile, yaw=44.5)
    assert ctrl.ram_through_t is not None
    _step(ctrl, ctrl.ram_through_t + 0.05, [], yaw=44.5)
    assert (ctrl.state, ctrl.phase, ctrl.reason) == ("RAM", "BRAKE", "ram_charge_done")
    assert ctrl.opening_done is True
    assert ctrl.ram_count == 1
    cmd = _step(ctrl, ctrl.deadline + 0.01, [], yaw=44.5)
    assert (ctrl.state, ctrl.phase, cmd.speed_pwm) == ("RAM", "BACK", sc.BACK_PWM)
    _step(ctrl, ctrl.deadline + 0.01, [], yaw=44.5)
    assert (ctrl.state, ctrl.reason) == ("SCAN", "ram_done")
    assert ctrl.opening_done and ctrl.ram_count == 1


@pytest.mark.parametrize("extra_cid", [CID_ORDINARY, CID_CORE, CID_CASUALTY])
@pytest.mark.parametrize("check_reason", ["retry_load_check", "hazard_side_check"])
def test_illegal_load_stays_blocked_when_extra_detection_disappears(extra_cid, check_reason):
    ctrl = Stage2Controller()
    _step(ctrl, 1000.0)
    ctrl.carrying_cid, ctrl.carrying_cids = CID_ORDINARY, (CID_ORDINARY,)
    ctrl.last_cmd = ctrl._start_load_check(check_reason)
    green = _det(CID_ORDINARY, 480, 540, 200)
    extra = _det(extra_cid, 800, 550, 175)
    _step(ctrl, 1000.40, [green, extra])
    _step(ctrl, 1000.45, [green])
    _step(ctrl, 1000.50, [])
    cmd = _step(ctrl, ctrl.deadline + 0.01, [])
    assert (ctrl.state, ctrl.reason, cmd.plow_deg) == ("RECOVER", "illegal_load", PLOW_OPEN_DEG)


@pytest.mark.parametrize("extra_cid", [CID_ORDINARY, CID_CORE, CID_CASUALTY])
def test_load_check_rejects_consecutive_illegal_frames(extra_cid):
    ctrl = Stage2Controller()
    _step(ctrl, 1000.0)
    ctrl.carrying_cid, ctrl.carrying_cids = CID_ORDINARY, (CID_ORDINARY,)
    ctrl.last_cmd = ctrl._start_load_check("retry_load_check")
    green = _det(CID_ORDINARY, 480, 540, 200)
    extra = _det(extra_cid, 800, 550, 175)
    _step(ctrl, 1000.40, [green, extra])
    cmd = _step(ctrl, 1000.45, [green, extra])
    assert (ctrl.state, ctrl.reason, cmd.plow_deg) == ("RECOVER", "illegal_load", PLOW_OPEN_DEG)


def test_load_check_can_reconfirm_legal_cargo_after_one_bad_frame():
    ctrl = Stage2Controller()
    _step(ctrl, 1000.0)
    ctrl.carrying_cid, ctrl.carrying_cids = CID_ORDINARY, (CID_ORDINARY,)
    ctrl.home_zone_yaw = 0.0
    ctrl.last_cmd = ctrl._start_load_check("hazard_side_check")
    green = _det(CID_ORDINARY, 480, 540, 200)
    extra = _det(CID_CORE, 1035, 708, 90, h=65, score=0.18)
    _step(ctrl, 1000.40, [green, extra])
    _step(ctrl, 1000.45, [green])
    assert ctrl.phase == "LOAD_CHECK"
    _step(ctrl, 1000.50, [green])
    assert (ctrl.state, ctrl.reason) == ("DELIVER", "load_confirmed")


@pytest.mark.parametrize("last_frame", ["at_deadline", "interrupted"])
@pytest.mark.parametrize("extras", [
    [_det(CID_CASUALTY, 800, 550, 175)],
    [_det(CID_CORE, 710, 545, 165), _det(CID_ORDINARY, 990, 560, 140)],
])
def test_nonfirst_load_check_cannot_bypass_illegal_load(last_frame, extras):
    ctrl = Stage2Controller()
    _step(ctrl, 1000.0)
    ctrl.delivered_ordinary = 1
    ctrl.carrying_cid, ctrl.carrying_cids = CID_ORDINARY, (CID_ORDINARY,)
    ctrl.last_cmd = ctrl._start_load_check("hazard_side_check")
    illegal = [_det(CID_ORDINARY, 480, 540, 200), *extras]
    if last_frame == "at_deadline":
        _step(ctrl, ctrl.deadline + 0.01, illegal)
    else:
        _step(ctrl, 1000.40, illegal)
        _step(ctrl, 1001.50)
    assert (ctrl.state, ctrl.reason) == ("RECOVER", "illegal_load")


def test_low_core_threshold_from_hailo_to_strict_pocket(tmp_path):
    classes_file = tmp_path / "classes.txt"
    classes_file.write_text("\n".join(DEFAULT_CLASSES), encoding="utf-8")
    raw = [[] for _ in DEFAULT_CLASSES]
    raw[CID_CORE] = [[0.50, 0.77, 0.55, 0.82, 0.18]]
    raw[CID_ORDINARY] = [[0.50, 0.77, 0.55, 0.82, 0.18]]
    assert decode_hailo_nms(raw, (0.5, 0.5, 0, 140)) == []
    source = CameraHailoSource(
        tmp_path / "unused.hef", classes_file, infer_fn=lambda _: raw, core_conf=FIRST_GREEN_CORE_CONF,
    )
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    source.camera.publish_external_frame(frame, frame_t=1000.0)
    result = source.next_inference()
    assert [d["cid"] for d in result.raw_dets] == [CID_CORE]
    pipeline = VisionPipeline(geo_zone_fusion=False)
    kwargs = dict(frame_id=1, frame_t=1000.0, plow_closed=True)
    assert pipeline.process(frame, result.raw_dets, low_cam=False, **kwargs).dets == []
    low = pipeline.process(frame, result.raw_dets, low_cam=True, **kwargs).dets
    assert len(low) == 1 and in_closed_box(low[0], strict_first_green=True)
    assert not in_closed_box(low[0])


@pytest.mark.parametrize("core", [
    _det(CID_CORE, 1040, 708, 299, h=192, score=0.74),
    _det(CID_CORE, 1056, 708, 100, h=66, score=0.18),
    _det(CID_CORE, 290, 630, 86, h=65, score=0.19),
])
def test_first_green_grab_stops_for_core_at_the_teeth_before_closing(core):
    ctrl = Stage2Controller()
    _step(ctrl, 1000.0)
    ctrl._enter("GRAB", "SETTLE", "near_y2", 0.25)
    _step(ctrl, 1000.26)
    green = _det(CID_ORDINARY, 615, 550, 220)
    cmd = _step(ctrl, 1000.31, [green, core])
    assert cmd.plow_deg == PLOW_OPEN_DEG and cmd.speed_pwm <= 0
    cmd = _step(ctrl, 1000.36, [green, core])
    assert (ctrl.state, ctrl.reason, cmd.plow_deg) == ("RECOVER", "illegal_load", PLOW_OPEN_DEG)


@pytest.mark.parametrize("faces", [
    [_det(CID_ORDINARY, 590, 546, 215, h=215, score=0.66), _det(CID_ORDINARY, 438, 546, 226, h=212, score=0.51)],
    [_det(CID_ORDINARY, 1000, 558, 222, h=223, score=0.55), _det(CID_ORDINARY, 831, 559, 228, h=227, score=0.53)],
])
def test_first_green_grab_accepts_dual_face_and_ignores_core_outside_teeth(faces):
    ctrl = Stage2Controller()
    _step(ctrl, 1000.0)
    ctrl._enter("GRAB", "SETTLE", "near_y2", 0.25)
    faces = [*faces, _det(CID_CORE, 1220, 708, 80, h=65, score=0.74)]
    _step(ctrl, 1000.26, faces)
    _step(ctrl, 1000.31, faces)
    assert (ctrl.state, ctrl.phase) == ("GRAB", "CHECK")
    _step(ctrl, 1000.67, faces)
    _step(ctrl, 1000.72, faces)
    assert (ctrl.state, ctrl.reason, ctrl.carrying_cids) == ("DELIVER", "carry_confirmed", (CID_ORDINARY,))


def test_first_green_grab_cannot_close_after_weak_core_disappears():
    ctrl = Stage2Controller()
    _step(ctrl, 1000.0)
    ctrl._enter("GRAB", "SETTLE", "near_y2", 0.25)
    _step(ctrl, 1000.26)
    green = _det(CID_ORDINARY, 615, 550, 220)
    core = _det(CID_CORE, 1040, 708, 95, h=65, score=0.18)
    _step(ctrl, 1000.31, [green, core])
    for time in (1000.40, 1000.80, 1001.20):
        cmd = _step(ctrl, time, [green])
        assert (ctrl.phase, cmd.plow_deg, cmd.speed_pwm) == ("PUSH", PLOW_OPEN_DEG, 0)
    _step(ctrl, ctrl.deadline + 0.01, [green])
    assert (ctrl.state, ctrl.reason) == ("RECOVER", "illegal_load")


def test_first_green_check_rejects_core_appearing_only_after_close():
    ctrl = Stage2Controller()
    _step(ctrl, 1000.0)
    ctrl._enter("GRAB", "SETTLE", "near_y2", 0.25)
    green = _det(CID_ORDINARY, 615, 550, 220)
    _step(ctrl, 1000.26, [green])
    assert ctrl.phase == "CHECK"
    core = _det(CID_CORE, 1056, 708, 278, h=171, score=0.66)
    cmd = _step(ctrl, 1000.63, [green, core])
    assert (ctrl.state, ctrl.reason, cmd.plow_deg) == ("RECOVER", "illegal_load", PLOW_OPEN_DEG)


def test_first_green_approach_does_not_drive_through_unavailable_green_in_front(monkeypatch):
    target = _det(CID_ORDINARY, 640, 380, 72)
    in_front = _det(CID_ORDINARY, 640, 455, 95)
    ctrl = Stage2Controller()
    _step(ctrl, 1000.0, [target])
    assert ctrl.state == "APPROACH"
    monkeypatch.setattr(ctrl, "_is_avoided", lambda d: d["y2"] == in_front["y2"])
    cmd = _step(ctrl, 1000.10, [target, in_front])
    assert (ctrl.state, ctrl.reason, cmd.speed_pwm) == ("SCAN", "first_green_corridor_blocked", 0)


def test_first_green_beside_other_greens_can_be_grabbed_when_ram_is_unsafe():
    ctrl = Stage2Controller()
    ctrl.opening_done = True
    zone = _det(CID_RED_ZONE, 790, 420, 790, h=187, div_xy=(790, 305))
    greens = [_det(CID_ORDINARY, x, 455, 92) for x in (490, 705, 920)]
    assert detect_yolo_cluster(greens, need_first_green=True, opening_done=True) is not None
    _step(ctrl, 1000.0, [zone, *greens])
    assert ctrl.state == "APPROACH" and sc._cx(ctrl.target) in (490, 920)
    cmd = _step(ctrl, 1000.10, [zone, *greens])
    assert ctrl.state == "APPROACH" and cmd.speed_pwm > 0


@pytest.mark.parametrize("cid", [CID_CORE, CID_CASUALTY])
def test_first_green_does_not_enter_a_foreign_grab_corridor(cid):
    ctrl = Stage2Controller()
    target = _det(CID_ORDINARY, 640, 465, 95)
    foreign = _det(cid, 650, 525, 110)
    assert sc.choose_target([target, foreign], True) is None
    _step(ctrl, 1000.0, [target])
    cmd = _step(ctrl, 1000.10, [target, foreign])
    assert ctrl.state != "GRAB" and cmd.speed_pwm == 0


def test_first_green_approach_does_not_drive_on_overlapping_foreign_detection():
    ctrl = Stage2Controller()
    ctrl.opening_done = True
    target = _det(CID_ORDINARY, 590, 400, 60)
    foreign = _det(CID_CASUALTY, 595, 410, 70)
    assert sc.choose_target([target, foreign], True) is target
    _step(ctrl, 1000.0, [target])
    cmd = _step(ctrl, 1000.10, [target, foreign])
    assert (ctrl.state, ctrl.reason, cmd.speed_pwm) == ("SCAN", "first_green_corridor_blocked", 0)


@pytest.mark.parametrize("cid", [CID_ORDINARY, CID_CORE, CID_CASUALTY, CID_HAZARD])
@pytest.mark.parametrize("phase", ["APPROACH_ZONE", "RAMP_PUSH"])
def test_first_green_delivery_never_pushes_extra_item_after_last_detour(cid, phase):
    ctrl = Stage2Controller()
    _step(ctrl, 1000.0)
    ctrl.carrying_cid, ctrl.carrying_cids = CID_ORDINARY, (CID_ORDINARY,)
    ctrl._enter("DELIVER", phase, "detour_done", 6.0)
    ctrl.deliver_detours = 3
    zone = _det(CID_RED_ZONE, 780, 560, 930, h=230, div_xy=(780, 480))
    extra = _det(cid, 645, 605, 95)
    cargo = _det(CID_ORDINARY, 530, 719, 105, h=155)
    cmd = _step(ctrl, 1000.10, [zone, cargo, extra])
    assert cmd.speed_pwm <= 0
    assert (ctrl.state, ctrl.reason, cmd.plow_deg) == (
        "RECOVER", "deliver_exhausted_wrong_item_ahead", PLOW_OPEN_DEG,
    )


@pytest.mark.parametrize("cx,y2,w,y1", [
    (690, 719, 199, 541), (488, 719, 264, 577), (361, 719, 168, 604),
    (548, 719, 220, 527), (785, 718, 242, 571),
])
def test_first_green_approach_ignores_own_cargo_seen_through_plow(cx, y2, w, y1):
    ctrl = _delivery_at("APPROACH_ZONE", cid=CID_ORDINARY)
    zone = dict(_det(CID_RED_ZONE, 787, 474, 984, h=250, div_xy=(849, 350)), x1=295, x2=1279)
    cargo = _det(CID_ORDINARY, cx, y2, w, h=y2 - y1)
    for i in range(1, 5):
        _step(ctrl, 1000.0 + i * 0.05, [zone, cargo])
    assert ctrl.state == "DELIVER" and ctrl.deliver_detours == 0
    assert ctrl._first_green_blocker(zone) is None


@pytest.mark.parametrize("y2", [480, 671, 719])
def test_first_green_ramp_treats_one_independent_green_as_payload(y2):
    ctrl = _delivery_at("RAMP_PUSH", cid=CID_ORDINARY)
    ctrl.rim_left_m, ctrl._rim_t = 0.45, 1000.0
    zone = _det(CID_RED_ZONE, 780, 560, 930, h=230, div_xy=(780, 480))
    cargo = _det(CID_ORDINARY, 777, y2, 180, h=170)
    duplicate = _det(CID_ORDINARY, 788, y2 - 4, 170, h=164, score=0.65)
    cmd = _step(ctrl, 1000.10, [zone, cargo, duplicate])
    assert (ctrl.state, ctrl.phase, ctrl.deliver_detours) == ("DELIVER", "RAMP_PUSH", 0)
    assert cmd.speed_pwm > 0


def test_first_green_approach_does_not_ignore_two_distinct_boxes_near_plow():
    ctrl = _delivery_at("APPROACH_ZONE", cid=CID_ORDINARY)
    ctrl.dets = [_det(CID_ORDINARY, 435, 719, 140), _det(CID_ORDINARY, 830, 712, 158)]
    assert ctrl._first_green_blocker(None) in ctrl.dets


@pytest.mark.parametrize("empty_count", [4, 5, 6])
def test_first_green_load_check_waits_six_fresh_empty_frames(empty_count):
    ctrl = _delivery_at("RETRY_BACK", cid=CID_ORDINARY)
    ctrl.last_cmd = ctrl._start_load_check("retry_load_check")
    for i in range(empty_count):
        _step(ctrl, 1000.36 + 0.035 * i)
    if empty_count == 6:
        assert (ctrl.state, ctrl.reason, ctrl.carrying_cid) == ("SCAN", "load_lost", None)
    else:
        assert ctrl.phase == "LOAD_CHECK" and ctrl.load_empty_hits == empty_count
        ctrl.frame_t = ctrl.last_frame_t
        ctrl.now, ctrl.expired = ctrl.deadline, True
        ctrl._step_load_check()
        assert (ctrl.state, ctrl.reason, ctrl.carrying_cid) == ("DELIVER", "load_assumed", CID_ORDINARY)


def test_first_green_repush_does_not_treat_new_green_as_the_stranded_target():
    ctrl = Stage2Controller()
    _step(ctrl, 1000.0)
    ctrl.carrying_cid, ctrl.carrying_cids = CID_ORDINARY, (CID_ORDINARY,)
    ctrl._enter("DELIVER", "RAMP_PUSH", "repush_stranded", 1.0)
    ctrl.repushing = True
    ctrl.repush_target = _det(CID_ORDINARY, 750, 500, 100)
    zone = _det(CID_RED_ZONE, 780, 560, 930, h=230, div_xy=(780, 480))
    new_green = _det(CID_ORDINARY, 645, 605, 95)
    cmd = _step(ctrl, 1000.10, [zone, new_green])
    assert (ctrl.phase, ctrl.reason) == ("DETOUR_BACK", "wrong_item_ahead")
    assert cmd.speed_pwm <= 0


def test_approach_zone_waits_for_camera_after_load_check():
    ctrl = Stage2Controller()
    _step(ctrl, 1000.0)
    ctrl.carrying_cid, ctrl.carrying_cids = CID_ORDINARY, (CID_ORDINARY,)
    ctrl.home_zone_yaw = 0.0
    ctrl.last_cmd = ctrl._start_load_check("hazard_side_check")
    green = _det(CID_ORDINARY, 480, 540, 200)
    _step(ctrl, 1000.40, [green])
    _step(ctrl, 1000.45, [green])
    assert ctrl.phase == "APPROACH_ZONE"
    cmd = _step(ctrl, 1000.50, [])
    assert cmd.speed_pwm == 0


def _delivery_at(phase, yaw=0.0, alliance="red", cid=CID_CASUALTY):
    ctrl = Stage2Controller()
    _step(ctrl, 1000.0, yaw=yaw, alliance=alliance)
    ctrl.opening_done = True
    ctrl.delivered_ordinary = int(cid != CID_ORDINARY)
    ctrl.carrying_cid, ctrl.carrying_cids = cid, (cid,)
    ctrl.home_zone_yaw = 0.0 if alliance == "red" else 180.0
    ctrl.last_cmd = ctrl._enter("DELIVER", phase, "regression", 6.0)
    return ctrl


@pytest.mark.parametrize("alliance,off,x1,x2,y2", [
    ("red", -38.0, 975, 1279, 320), ("red", 3.0, 867, 1279, 330),
    ("blue", 38.0, 0, 305, 320), ("blue", -3.0, 0, 413, 330),
])
def test_delivery_acquires_edge_zone_without_steering_into_its_side(alliance, off, x1, x2, y2):
    normal = 0.0 if alliance == "red" else 180.0
    yaw = sc.wrap_yaw_deg(normal + off)
    ctrl = _delivery_at("APPROACH_ZONE", yaw, alliance)
    zone = dict(_det(ctrl.home_cid, 640, y2, 400, h=105), x1=x1, x2=x2)
    for i in range(1, 5):
        cmd = _step(ctrl, 1000.0 + i * 0.05, [zone], yaw=yaw, alliance=alliance)
        if ctrl.phase == "APPROACH_ZONE":
            assert abs(sc.wrap_yaw_deg(cmd.target_yaw_deg - normal)) <= 48.0
        else:
            assert ctrl.phase == "RETRY_BACK" and cmd.speed_pwm <= 0
            break


@pytest.mark.parametrize("phase", ["SIDE_DRIVE", "DETOUR_SIDE"])
@pytest.mark.parametrize("x1,x2,y2,cid", [(87, 836, 491, CID_CASUALTY), (0, 796, 719, CID_ORDINARY)])
def test_sideways_delivery_stops_for_visible_own_rim(phase, x1, x2, y2, cid):
    ctrl = _delivery_at(phase, yaw=-75.0, cid=cid)
    ctrl.side_step_m, ctrl.side_start_m, ctrl.heading = 0.65, ctrl.odo_signed, -75.0
    zone = dict(_det(CID_RED_ZONE, 640, y2, 600, h=200), x1=x1, x2=x2)
    cmd = _step(ctrl, 1000.06, [zone], yaw=-75.0)
    assert ctrl.phase not in ("SIDE_DRIVE", "DETOUR_SIDE") and cmd.speed_pwm <= 0
    assert cmd.plow_deg == PLOW_CLOSE_DEG
    if y2 >= 500:
        assert cmd.speed_pwm < 0 and ctrl.phase != "LOAD_CHECK"


@pytest.mark.parametrize("side", [-1.0, 1.0])
def test_lateral_move_has_no_inward_component(side):
    ctrl = _delivery_at("RETRY_BACK")
    ctrl.side_step_m = side * 0.65
    ctrl.deadline = 1000.05
    turn = _step(ctrl, 1000.06)
    assert ctrl.phase == "SIDE_TURN"
    assert math.cos(math.radians(turn.target_yaw_deg)) <= 0.0
    drive = _step(ctrl, 1000.25, yaw=turn.target_yaw_deg)
    assert ctrl.phase == "SIDE_DRIVE" and drive.speed_pwm > 0
    assert math.cos(math.radians(drive.target_yaw_deg)) <= 0.0
    assert turn.plow_deg == drive.plow_deg == PLOW_CLOSE_DEG


def test_lateral_move_waits_for_backoff_distance_when_the_retry_timer_expires():
    ctrl = _delivery_at("APPROACH_ZONE")
    ctrl._set_side_step(0.60, 0.32)
    ctrl.last_cmd = ctrl._handle_deliver_retry("staging_side_step")
    ctrl.deadline = 1000.05
    cmd = _step(ctrl, 1000.06)
    assert ctrl.phase == "RETRY_BACK" and cmd.speed_pwm < 0
    ctrl.odo_signed = ctrl.side_back_goal
    _step(ctrl, ctrl.deadline + 0.01)
    assert ctrl.phase == "SIDE_TURN"


def test_approach_steering_rearm_stays_within_the_zone_normal_limit():
    ctrl = _delivery_at("APPROACH_ZONE")
    ctrl.zone_aim_yaw = 48.0
    cmd = ctrl._cmd(yaw=48.0, turn=True)
    ctrl._rearm_ref = (ctrl.now - sc.TURN_REARM_S - 0.01, ctrl.yaw, cmd.target_yaw_deg)
    assert ctrl._rearm_turn(cmd).target_yaw_deg == pytest.approx(45.0)


@pytest.mark.parametrize("along_left", [0.48, 1.25])
@pytest.mark.parametrize("side", [-1, 1])
def test_delivery_without_zone_scans_near_rim_and_rejoins_from_midfield(along_left, side):
    ctrl = _delivery_at("APPROACH_ZONE")
    left = ctrl._home_lateral((0.0, 0.0)) + side * 0.80 - 0.75 * 0.66
    ctrl.home_rim_world = (ctrl._along_home((0.0, 0.0)) + along_left, left, left + 0.66, ctrl.now, ctrl.odo_path)
    cmd = _step(ctrl, 1000.06)
    if along_left < 0.70:
        assert (ctrl.phase, ctrl.deliver_retries, cmd.speed_pwm) == ("APPROACH_ZONE", 0, 0)
        assert cmd.mode == sc.CTRL_MODE_TURN_YAW and side * cmd.target_yaw_deg < 0.0
    else:
        assert ctrl.phase == "APPROACH_ZONE" and -40.0 <= side * cmd.target_yaw_deg < -8.0


@pytest.mark.parametrize("sim_cls", [MatchSim, CoastSim])
@pytest.mark.parametrize("alliance", ["red", "blue"])
@pytest.mark.parametrize("x,y,off,cid,remember", [
    (0.85, 0.75, 45.0, CID_ORDINARY, True),
    (-1.15, 0.73, -52.0, CID_CASUALTY, False),
    (-0.95, 0.53, 0.0, CID_ORDINARY, False),
    (1.05, 0.34, 0.0, CID_CASUALTY, True),
])
def test_extreme_side_delivery_retains_cargo_and_reaches_correct_bay(sim_cls, alliance, x, y, off, cid, remember):
    sim = sim_cls(5, alliance, full_speed_mps=1.6)
    sim.x, sim.y = x * sim.sign, y * sim.sign
    sim.yaw = sc.wrap_yaw_deg(off + (0.0 if alliance == "red" else 180.0))
    a = math.radians(sim.yaw)
    cargo = Block(cid, sim.x - math.sin(a) * HELD, sim.y + math.cos(a) * HELD, held=True)
    sim.blocks, sim.gate_closed = [cargo], True
    ctrl = sim.ctrl
    ctrl.mcu_zone, ctrl.alliance = 3, alliance
    ctrl.opening_done, ctrl.delivered_ordinary = True, int(cid == CID_CASUALTY)
    ctrl.yaw = sim.yaw
    ctrl.carrying_cid, ctrl.carrying_cids = cid, (cid,)
    if remember:
        left = -0.33 - x
        ctrl.home_rim_world = (ZONE_FRONT - y, left, left + 0.66, ctrl.now, ctrl.odo_path)
    ctrl.last_cmd = ctrl._start_deliver("carry_confirmed")
    step, transitions = ctrl.step, []
    active = True

    def monitor(now, dets, **kwargs):
        nonlocal active
        before = (ctrl.state, ctrl.phase, ctrl.reason)
        cmd = step(now, dets, **kwargs)
        after = (ctrl.state, ctrl.phase, ctrl.reason)
        if active:
            if before != after:
                transitions.append((round(now, 2), after, round(sim.x, 2), round(sim.y, 2), round(sim.yaw, 1)))
            if after[1] in ("SIDE_TURN", "SIDE_DRIVE"):
                assert cargo.held and cmd.plow_deg == PLOW_CLOSE_DEG, transitions
            assert after[1] != "PROP_PUSH" and after[2] != "load_lost", transitions
            if after[1] in ("SIDE_DRIVE", "DETOUR_SIDE") and cmd.speed_pwm > 0:
                assert abs(sim.x) > 0.48 or sim.y * sim.sign < ZONE_FRONT - 0.32, transitions
            if before[0] == "DELIVER" and after[0] != "DELIVER":
                assert after[0] == "SCAN" and ctrl.completed_cycles.get(cid) == 1, transitions
                active = False
        return cmd

    ctrl.step = monitor
    sim.run(22.0)
    assert not active and sim._in_bay(cargo), transitions


@pytest.mark.parametrize("visible", [True, False])
def test_delivery_at_midfield_offsets_drives_to_axis_before_lateral_retry(monkeypatch, visible):
    ctrl = _delivery_at("APPROACH_ZONE", yaw=-45.0, cid=CID_ORDINARY)
    zone = _det(CID_RED_ZONE, 825, 282, 480, h=94)
    monkeypatch.setattr(ctrl, "_approach_ground_offset", lambda _: (0.78, 1.17))
    monkeypatch.setattr(ctrl, "_remembered_bay_offset", lambda: (0.78, 0.79))
    cmd = _step(ctrl, 1000.06, [zone] if visible else [], yaw=-45.0)
    assert ctrl.phase == "APPROACH_ZONE" and ctrl.deliver_retries == 0
    assert cmd.speed_pwm > 0 and -48.0 <= cmd.target_yaw_deg < 0.0


def test_laterally_blocked_delivery_changes_route_before_retrying_same_position(monkeypatch):
    ctrl = _delivery_at("SIDE_DRIVE", yaw=-98.0, cid=CID_ORDINARY)
    ctrl.side_start_m, ctrl.side_step_m = ctrl.odo_signed, 0.65
    _step(ctrl, 1000.06, [_det(CID_HAZARD, 640, 555, 115)], yaw=-98.0)
    assert ctrl.phase == "LOAD_CHECK"
    ctrl.last_cmd = ctrl._start_deliver("load_confirmed")
    ctrl.phase = "APPROACH_ZONE"
    monkeypatch.setattr(ctrl, "_remembered_bay_offset", lambda: (0.70, 0.65))
    edge = _det(CID_RED_ZONE, 68, 356, 136, h=76)
    cmd = _step(ctrl, 1000.40, [edge])
    assert ctrl.phase == "APPROACH_ZONE" and cmd.speed_pwm == 0
    ctrl.door_checked = True
    monkeypatch.setattr(ctrl, "_approach_ground_offset", lambda _: (0.70, 0.65))
    _step(ctrl, 1000.45, [_det(CID_RED_ZONE, 800, 450, 600, h=170)])
    assert (ctrl.phase, ctrl.reason, ctrl.deliver_retries) == ("DETOUR_BACK", "staging_side_blocked", 0)


def test_detour_drives_past_midrange_blue_and_locks_side_until_close_block():
    ctrl = _delivery_at("APPROACH_ZONE", cid=CID_ORDINARY)
    right = _det(CID_HAZARD, 790, 474, 110)
    left = _det(CID_HAZARD, 510, 474, 110)
    ctrl._handle_deliver_retry("hazard_in_path", detour=True, blocker=right)
    ctrl.last_cmd = ctrl._start_deliver("detour_done")
    ctrl.last_cmd = ctrl._handle_deliver_retry("hazard_in_path", detour=True, blocker=left)
    assert ctrl.detour_sign == 1.0
    turn = _step(ctrl, ctrl.deadline + 0.01)
    assert ctrl.phase == "DETOUR_TURN" and turn.target_yaw_deg == 55.0
    _step(ctrl, ctrl.now + 0.08, yaw=55.0)
    assert ctrl.phase == "DETOUR_SIDE" and ctrl.deadline - ctrl.t0 == pytest.approx(0.75)
    midrange = _det(CID_HAZARD, 680, 474, 110)
    cmd = _step(ctrl, ctrl.now + 0.04, [midrange], yaw=55.0)
    assert ctrl.phase == "DETOUR_SIDE" and cmd.speed_pwm == sc.DRIVE_PWM
    close = _det(CID_HAZARD, 660, 560, 120)
    _step(ctrl, ctrl.now + 0.04, [close], yaw=55.0)
    assert ctrl.phase == "TURN_HOME"
    ctrl._handle_deliver_retry("hazard_in_path", detour=True, blocker=right)
    assert ctrl.detour_sign == -1.0
    ctrl.phase, ctrl.detour_start_m = "DETOUR_SIDE", ctrl.odo_signed
    _step(ctrl, ctrl.now + 0.04, [close], yaw=55.0)
    assert ctrl.detour_sign == -1.0


def test_rear_wall_geo_strip_does_not_replace_yolo_front_rim(monkeypatch):
    rear = dict(_det(CID_RED_ZONE, 874, 388, 812, h=72, div_xy=(870, 350)), source="geo")
    yolo = dict(_det(CID_RED_ZONE, 906.5, 719, 741, h=419), x1=536, x2=1277)
    monkeypatch.setattr(vp, "detect_safe_zones_geo", lambda _: [rear])
    monkeypatch.setattr(vp, "reclassify_zone_by_color", lambda _, d, **kwargs: dict(d))
    result = VisionPipeline().process(
        np.zeros((720, 1280, 3), dtype=np.uint8), [yolo], frame_id=1, frame_t=1000.0,
        low_cam=False, plow_closed=False,
    )
    zones = [d for d in result.dets if d["cid"] == CID_RED_ZONE]
    assert len(zones) == 1
    assert (zones[0]["x1"], zones[0]["y2"], zones[0]["div_xy"]) == (536, 719, (870, 350))


def test_retreat_does_not_brake_on_a_rear_wall_when_front_rim_is_under_the_car():
    ctrl = _delivery_at("RETREAT", cid=CID_ORDINARY)
    front = _det(CID_RED_ZONE, 906, 719, 742, h=419, div_xy=(875, 390))
    rear = dict(_det(CID_RED_ZONE, 874, 388, 812, h=72), source="geo")
    cmd = _step(ctrl, 1000.42, [front, rear])
    assert ctrl.phase == "RETREAT" and cmd.speed_pwm == sc.RETREAT_PWM


@pytest.mark.parametrize("yaw,zone,green", [
    (14.6, _det(CID_RED_ZONE, 788.5, 477, 903, h=230, div_xy=(733, 346)), _det(CID_ORDINARY, 456.5, 382, 71)),
    (16.3, _det(CID_RED_ZONE, 830, 480, 900, h=212), _det(CID_ORDINARY, 510, 382, 80)),
    (18.0, _det(CID_RED_ZONE, 894, 468, 772, h=208, div_xy=(1013, 364)), _det(CID_ORDINARY, 894, 395, 94)),
])
def test_1716_clean_first_green_is_verified(yaw, zone, green):
    assert vp.item_in_target_bay([zone, green], CID_RED_ZONE, CID_ORDINARY, off_axis_deg=yaw)


def test_1716_verification_still_rejects_item_on_rim_or_divider():
    zone = _det(CID_RED_ZONE, 788.5, 477, 903, h=230, div_xy=(733, 346))
    on_rim = _det(CID_ORDINARY, 456.5, 391, 71)
    assert not vp.item_in_target_bay([zone, on_rim], CID_RED_ZONE, CID_ORDINARY, off_axis_deg=14.6)
    zone = _det(CID_RED_ZONE, 894, 468, 772, h=208, div_xy=(1013, 364))
    across_divider = _det(CID_ORDINARY, 894, 395, 248)
    assert not vp.item_in_target_bay([zone, across_divider], CID_RED_ZONE, CID_ORDINARY, off_axis_deg=18.0)


def test_1716_ramp_retune_still_boosts_before_unloading_when_snagged():
    ctrl = _delivery_at("APPROACH_ZONE", yaw=-6.0, cid=CID_ORDINARY)
    start = _det(CID_RED_ZONE, 777, 495, 1004, h=237, div_xy=(879, 368))
    cmd = _step(ctrl, 1000.10, [start], yaw=-6.0)
    assert (ctrl.phase, cmd.speed_pwm) == ("RAMP_PUSH", 7600)
    assert sc.CASUALTY_RAMP_PWM == 7200 and sc.PUSH_INSIDE_M == 0.105
    snagged = _det(CID_RED_ZONE, 770, 515, 1014, h=255, div_xy=(885, 387))
    peak_pwm = 0
    t = 1000.10
    for _ in range(23):
        t += 0.05
        cmd = _step(ctrl, t, [snagged], yaw=-6.0)
        assert ctrl.phase == "RAMP_PUSH"
        peak_pwm = max(peak_pwm, cmd.speed_pwm)
    assert peak_pwm >= sc.RAMP_PWM + 1800
    for y2 in (585, 650, 710, 719, 719, 719, 719, 719, 719, 719):
        t += 0.05
        cmd = _step(ctrl, t, [_det(CID_RED_ZONE, 719.5, y2, 1119, h=y2 - 305)], yaw=-6.0)
        if ctrl.phase == "UNLOAD":
            break
    assert ctrl.phase == "UNLOAD" and cmd.plow_deg == PLOW_OPEN_DEG


def test_1752_side_drive_ignores_parallel_rim_but_stops_for_head_on_rim():
    ctrl = _delivery_at("SIDE_DRIVE", yaw=91.8)
    ctrl.heading = 98.0
    ctrl.side_step_m, ctrl.side_start_m = -0.65, ctrl.odo_signed
    side = _det(CID_RED_ZONE, 1118.5, 466, 321, h=241)
    cmd = _step(ctrl, 1000.06, [side], yaw=91.8)
    assert ctrl.phase == "SIDE_DRIVE" and cmd.speed_pwm > 0

    ahead = _det(CID_RED_ZONE, 640, 505, 400, h=241)
    cmd = _step(ctrl, 1000.12, [ahead], yaw=98.0)
    assert ctrl.reason in ("side_rim_ahead", "side_rim_close") and cmd.speed_pwm <= 0


@pytest.mark.parametrize("yaw,width", [(5.8, 297), (-6.0, 270)])
def test_1752_near_clipped_zone_backs_off_toward_staging(yaw, width):
    ctrl = _delivery_at("APPROACH_ZONE", yaw=yaw)
    zone = _det(CID_RED_ZONE, width / 2, 493, width, h=234)
    cmd = _step(ctrl, 1000.10, [zone], yaw=yaw)
    assert (ctrl.phase, ctrl.reason) == ("RETRY_BACK", "ramp_recheck")
    assert cmd.mode != sc.CTRL_MODE_TURN_YAW
    assert ctrl.side_step_m < 0.0 and ctrl.side_back_goal < ctrl.odo_signed
    assert _step(ctrl, ctrl.back_from_t + 0.01, [zone], yaw=yaw).speed_pwm < 0


@pytest.mark.parametrize("rim_y2", [280, 493])
def test_1752_exhausted_detour_only_blocks_casualty_at_the_bay(rim_y2):
    ctrl = _delivery_at("APPROACH_ZONE")
    ctrl.last_zone_box = _det(CID_RED_ZONE, 640, rim_y2, 600, h=150)
    ctrl.deliver_detours = 3
    ctrl._handle_deliver_retry("hazard_in_path", detour=True)
    assert (ctrl.state, ctrl.reason) == ("RECOVER", "deliver_exhausted_hazard_in_path")
    if rim_y2 == 493:
        assert ctrl.bay_blocked[True] == ctrl.now + 8.0
    else:
        assert ctrl.bay_blocked.get(True, 0.0) <= ctrl.now


def test_1752_low_core_at_teeth_closes_and_weak_small_core_confirms():
    ctrl = Stage2Controller()
    _step(ctrl, 1000.0)
    ctrl.delivered_ordinary = 1
    ctrl._enter("GRAB", "SETTLE", "near_y2", 0.25)
    _step(ctrl, 1000.26)
    assert ctrl.phase == "PUSH"

    at_teeth = _det(CID_CORE, 640, 660, 160, h=120)
    _step(ctrl, 1000.31, [at_teeth])
    assert (ctrl.phase, ctrl.reason) == ("CHECK", "item_in_box")

    small = _det(CID_CORE, 930, 440, 90, h=68, score=0.21)
    assert vp.in_gray_pocket(small, closed=True)
    _step(ctrl, 1000.67, [small])
    _step(ctrl, 1000.72, [small])
    assert (ctrl.state, ctrl.reason, ctrl.carrying_cids) == ("DELIVER", "carry_confirmed", (CID_CORE,))


def test_1752_reacquiring_zone_extends_expired_approach_deadline():
    ctrl = _delivery_at("APPROACH_ZONE")
    ctrl.home_rim_world = (0.95, -0.10, 0.40, ctrl.now, ctrl.odo_path)
    assert _step(ctrl, 1000.05).target_yaw_deg == -42.0

    ctrl.deadline = 1000.08
    zone = _det(CID_RED_ZONE, 640, 310, 650, h=170)
    _step(ctrl, 1000.10, [zone])
    assert ctrl.phase == "APPROACH_ZONE" and ctrl.deadline == pytest.approx(1004.60)


def test_ram_with_blue_respects_rim_beside_pile():
    ctrl = _delivery_at("APPROACH_ZONE", alliance="blue")
    ctrl.dets = [_det(CID_RED_ZONE, 251, 342, 502, h=130)]
    assert ctrl._ram_unsafe(0.0, 640, 288, has_blue=True, allow_soft=True, active=True)
    assert not ctrl._ram_unsafe(0.0, 640, 288, allow_soft=True, active=True)

