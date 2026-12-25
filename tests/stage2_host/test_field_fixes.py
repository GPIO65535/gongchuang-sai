"""针对 c679937 实车四大问题的专项回归测试：
1. 合框上抬（PLOW_CLOSE_DEG = 88）
2. 物块挤在一起（含绿+蓝、双块贴近）能够撞散，且己方区方向有足够距离余量时允许撞散不原地转圈
3. 搜索目标记忆与 APPROACH 转向丢帧缓冲，消除原地转圈
4. 找到安全区后不因远处/侧边蓝块、门口误检或残缺角误补全而放弃推坡
"""

from __future__ import annotations

from pi_stage2 import stage2_controller as sc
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
    CID_HAZARD,
    CID_ORDINARY,
    CID_RED_ZONE,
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


def _step(ctrl, now, dets=(), yaw=0.0, cv_blobs=None):
    return ctrl.step(
        now,
        [dict(d) for d in dets],
        mcu_yaw_deg=yaw,
        mcu_state="STAGE2_PILOT",
        mcu_zone=3,
        alliance="red",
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
    # 两框中心距为框宽的 0.41 倍、重叠 0.60，首绿阶段的严格去重会当成两块拒载（宁可重抓也不冒多带的风险），
    # 因此这里检验的是首绿确认之后的行为
    ctrl.delivered_ordinary = 1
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


