"""2026-12-25 16:50 实车日志根因复现与回归测试（橙块入右舱、侧边进区）：

1. 门口侧边的静止蓝块只低头看一次，看过没事就推进上坡，不再反复低头抬头；
2. 灰框没压在紫边上方时，先落框锁住橙块再后退，绝不挂着 75° 倒车；
3. 大斜角、单侧裁切时按真实外角算横移量，TURN_HOME 转回法线，最终推进右舱；
4. 退坡提前刹车，惯性滑行后仍停在 0.75m 确认窗口内，完成入舱确认。
"""

from __future__ import annotations

import math
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from pi_stage2 import stage2_controller as sc
from pi_stage2.stage2_controller import (
    BACK_PWM,
    LOAD_CLOSE_S,
    PLOW_CLOSE_DEG,
    PLOW_PRELIFT_DEG,
    TURN_TOL_DEG,
    Stage2Controller,
)
from pi_stage2.uart_mcu import CTRL_MODE_DRIVE_YAW, CTRL_MODE_TURN_YAW
from pi_stage2.vision_pipeline import CID_CASUALTY, CID_HAZARD, CID_RED_ZONE, CONFIRM_MAX_M
from sim_match import HELD, ZONE_FRONT, Block, MatchSim


def _box(cid: int, x1: int, y1: int, x2: int, y2: int, div_x: int | None = None) -> dict:
    return {
        "cid": cid, "x1": x1, "y1": y1, "x2": x2, "y2": y2, "score": 0.9, "source": "yolo",
        "div_xy": (div_x, (y1 + y2) // 2) if div_x is not None else None,
    }


def _step(ctrl: Stage2Controller, now: float, dets=(), yaw: float = 0.0):
    return ctrl.step(
        now, [dict(d) for d in dets], mcu_yaw_deg=yaw, mcu_state="STAGE2_PILOT", mcu_zone=3,
        alliance="red", frame_t=now,
    )


def _carrying_orange(phase: str, yaw: float = 0.0) -> Stage2Controller:
    ctrl = Stage2Controller()
    ctrl.opening_done, ctrl.delivered_ordinary = True, 1
    _step(ctrl, 1.0, yaw=yaw)
    ctrl.carrying_cid, ctrl.carrying_cids, ctrl.carry_t = CID_CASUALTY, (CID_CASUALTY,), 0.5
    ctrl.state, ctrl.phase, ctrl.t0, ctrl.deadline = "DELIVER", phase, 1.0, 9.0
    ctrl.last_cmd = ctrl._cmd()
    return ctrl


ORANGE_IN_BOX = _box(CID_CASUALTY, 480, 330, 800, 560)


class CoastSim(MatchSim):
    """停车后按实车那样再滑行一段（约 0.25~0.35m），原仿真几乎一停就住。"""

    coast_s = 0.28

    def _move(self, cmd, dt: float) -> None:
        before = self.vel
        super()._move(cmd, dt)
        if cmd.mode != CTRL_MODE_DRIVE_YAW or cmd.speed_pwm == 0:
            vel = before * math.exp(-dt / self.coast_s)
            a, extra = math.radians(self.yaw), (vel - self.vel) * dt
            self.x, self.y, self.vel = self.x - math.sin(a) * extra, self.y + math.cos(a) * extra, vel


class BlurredCoastSim(CoastSim):
    """倒车时画面发虚：测不到中隔板和区内物块，只有停稳后才看得清（16:50 日志里 6 次退坡都是这样）。"""

    def view(self, low: bool) -> list[dict]:
        dets = super().view(low)
        if low or self.vel > -0.12:
            return dets
        return [dict(d, div_xy=None) for d in dets if d["cid"] == CID_RED_ZONE]


def _orange_run(sim: MatchSim, x: float, y: float, yaw: float, seconds: float = 16.0):
    """红方车头朝 yaw、框里带着橙块，从 APPROACH_ZONE 开始送；返回（橙块, 每帧记录）。"""
    a = math.radians(yaw)
    orange = Block(CID_CASUALTY, x - math.sin(a) * HELD, y + math.cos(a) * HELD, held=True)
    sim.x, sim.y, sim.yaw, sim.blocks, sim.gate_closed = x, y, yaw, [orange], True
    ctrl, log = sim.ctrl, []
    ctrl.mcu_zone, ctrl.alliance, ctrl.opening_done, ctrl.delivered_ordinary = 3, "red", True, 1
    ctrl.carrying_cid, ctrl.carrying_cids = CID_CASUALTY, (CID_CASUALTY,)
    ctrl._start_deliver("carry_confirmed")
    ctrl.phase, ctrl.deadline = "APPROACH_ZONE", 6.0
    step = ctrl.step

    def spy(now, dets, **kw):
        was = ctrl.phase
        cmd = step(now, dets, **kw)
        if not log or log[-1]["state"] == "DELIVER":
            log.append({
                "was": was, "state": ctrl.state, "phase": ctrl.phase, "reason": ctrl.reason, "yaw": sim.yaw,
                "pwm": cmd.speed_pwm, "plow": cmd.plow_deg, "rim": ZONE_FRONT - sim.y, "v": sim.vel,
            })
        return cmd

    ctrl.step = spy
    sim.run(seconds)
    return orange, log


# ---------------------------------------------------------------- 根因 1：门口反复低头
@pytest.mark.parametrize("blue", [
    _box(CID_HAZARD, 1037, 560, 1279, 719),     # 日志 138.6s：cx=1158、y2=719，贴着画面右下角
    _box(CID_HAZARD, 60, 520, 215, 690),
])
def test_static_blue_beside_the_door_is_checked_once_then_ramps(blue):
    ctrl = _carrying_orange("APPROACH_ZONE")
    t, y2, looks, seen = 1.0, 395.0, 0, []
    while ctrl.phase in ("APPROACH_ZONE", "LOAD_CHECK") and t < 9.0:
        was = ctrl.phase
        if ctrl.is_low_cam:     # 低头：橙块在框里，蓝块远在框外
            dets = [ORANGE_IN_BOX, _box(CID_HAZARD, 1140, 120, 1270, 225)]
        else:
            dets = [_box(CID_RED_ZONE, 0, 220, 936, int(y2), div_x=344), blue]
        t += 0.05
        cmd = _step(ctrl, t, dets)
        y2 += 5.0 if cmd.speed_pwm > 0 else 0.0
        looks += ctrl.phase == "LOAD_CHECK" and was != "LOAD_CHECK"
        seen.append((ctrl.phase, ctrl.reason))
    assert looks == 1
    assert ctrl.phase == "RAMP_PUSH", seen[-3:]


def test_door_check_is_repeated_only_after_a_detour_and_real_blockers_still_stop_us():
    zone = _box(CID_RED_ZONE, 0, 220, 936, 440, div_x=344)
    ctrl = _carrying_orange("APPROACH_ZONE")
    ctrl.last_zone_box, ctrl.last_zone_seen_t = dict(zone), 1.0
    ctrl._resume_delivery_after_load_check("load_confirmed")
    ctrl.hazard_close_t = ctrl.now + 0.1
    assert ctrl.door_checked and not ctrl._side_check_due()
    ahead = _box(CID_HAZARD, 660, 440, 760, 540)       # 确认过之后，正前方冒出来的蓝块仍要拦
    for i in range(2):
        _step(ctrl, 1.1 + 0.05 * i, [zone, ahead])
    assert (ctrl.phase, ctrl.reason) == ("DETOUR_BACK", "hazard_in_path")
    assert not ctrl.door_checked and ctrl._side_check_due()


# ---------------------------------------------------------------- 根因 2：抬着框倒车
@pytest.mark.parametrize("yaw, zone", [
    (50.3, _box(CID_RED_ZONE, 380, 210, 900, 506)),       # 日志 154.77s
    (35.8, _box(CID_RED_ZONE, 330, 230, 1000, 540, 700)),   # 日志 161.10s
    (-42.0, _box(CID_RED_ZONE, 330, 230, 1000, 512)),
])
def test_oblique_retry_drops_the_plow_before_reversing(yaw, zone):
    ctrl = _carrying_orange("APPROACH_ZONE", yaw)
    ctrl.plow_prelifted = True
    ctrl.last_cmd = ctrl._cmd(pwm=7200)
    assert ctrl.last_cmd.plow_deg == PLOW_PRELIFT_DEG
    ctrl.last_zone_box, ctrl.last_zone_seen_t = dict(zone), 1.0
    assert not ctrl._frame_over_rim()
    ctrl.now = 1.0
    cmd = ctrl._handle_deliver_retry("oblique_entry")
    assert (cmd.speed_pwm, cmd.plow_deg) == (0, PLOW_CLOSE_DEG)     # 先停车落框
    ctrl.last_cmd, reversed_ = cmd, 0
    for i in range(1, 13):
        cmd = _step(ctrl, 1.0 + 0.05 * i, [zone], yaw)
        if ctrl.phase != "RETRY_BACK":
            break
        assert cmd.plow_deg == PLOW_CLOSE_DEG
        assert (cmd.speed_pwm < 0) is (0.05 * i >= LOAD_CLOSE_S - 1e-6)
        reversed_ += cmd.speed_pwm == BACK_PWM
    assert reversed_ >= 8


def test_plow_stays_up_only_while_really_over_the_rim():
    square = _box(CID_RED_ZONE, 0, 300, 1000, 665, div_x=350)
    ctrl = _carrying_orange("APPROACH_ZONE")
    ctrl.last_zone_box, ctrl.last_zone_seen_t, ctrl.now = square, 1.0, 1.1
    assert ctrl._frame_over_rim()
    ctrl.now = 1.6                                          # 观测过期
    assert not ctrl._frame_over_rim()
    ctrl.now, ctrl.yaw = 1.1, 35.0                          # 车身太斜
    assert not ctrl._frame_over_rim()
    ctrl.yaw, ctrl.last_zone_box = 0.0, dict(square, y2=560)    # 离紫边还有 0.41m
    assert not ctrl._frame_over_rim()

    # 推坡中退回：框压着紫边时保持预抬；一退离紫边就停车落框，再带着橙块继续退
    ctrl = _carrying_orange("RAMP_PUSH")
    ctrl.plow_prelifted, ctrl.rim_left_m, ctrl.now = True, 0.28, 1.0
    ctrl.last_cmd = ctrl._handle_deliver_retry("ramp_blocked")
    assert (ctrl.last_cmd.speed_pwm, ctrl.last_cmd.plow_deg) == (BACK_PWM, PLOW_PRELIFT_DEG)
    cmds, t = [], 1.0
    while ctrl.phase == "RETRY_BACK" and t < 3.0:
        t += 0.033
        cmds.append(_step(ctrl, t))
    down = next(i for i, c in enumerate(cmds) if c.plow_deg == PLOW_CLOSE_DEG)
    assert down > 2 and cmds[down].speed_pwm == 0
    assert cmds[-2].speed_pwm == BACK_PWM and cmds[-2].plow_deg == PLOW_CLOSE_DEG
    assert ctrl.phase == "LOAD_CHECK"


# ---------------------------------------------------------------- 根因 3：侧边进区
@pytest.mark.parametrize("yaw, zone, expect", [
    (35.8, _box(CID_RED_ZONE, 0, 239, 767, 719), -0.44),       # 日志 176.1s：东侧贴脸，左边被切掉
    (-35.8, _box(CID_RED_ZONE, 513, 239, 1279, 719), 0.77),    # 镜像：西侧贴脸，右边被切掉
])
def test_clipped_zone_uses_its_visible_outer_corner(yaw, zone, expect):
    """右舱中心距东外角 0.165m、距西外角 0.495m，横移量必须由看得见的真实外角推出。"""
    ctrl = _carrying_orange("APPROACH_ZONE", yaw)
    dx, dy = ctrl._bay_ground_offset(zone)
    assert dx == pytest.approx(expect, abs=0.03) and 0.10 < dy < 0.30
    ctrl._plan_side_step(zone, ctrl._off_axis_deg(yaw))
    assert ctrl.side_step_m == pytest.approx(dx)


def test_unknown_half_seen_from_the_side_also_plans_a_side_step():
    """日志 154.8s：y2=506 分不清左右舱时，原来只直退，又按原斜线冲上去。"""
    zone = _box(CID_RED_ZONE, 490, 260, 790, 506)
    ctrl = _carrying_orange("APPROACH_ZONE", 24.0)
    ctrl.fwd_t0 = 0.5
    _step(ctrl, 1.05, [zone], 24.0)
    assert (ctrl.phase, ctrl.reason) == ("RETRY_BACK", "zone_half_unknown")
    assert ctrl.side_step_m < -0.15                            # 车头朝左，安全区在左边


def test_turn_home_returns_to_the_normal_after_a_side_step():
    """日志 130.9~136.5s：横移后 home_zone_yaw 被拉到 -28°，-34° 就提前结束转正，反复 oblique_entry。"""
    seen_left = _box(CID_RED_ZONE, 60, 215, 420, 350)
    ctrl = _carrying_orange("TURN_HOME", -75.0)
    ctrl.deliver_retries, yaw, t = 1, -75.0, 1.0
    while ctrl.phase == "TURN_HOME" and t < 5.0:
        t += 0.05
        cmd = _step(ctrl, t, [seen_left] if yaw > -50.0 else [], yaw)
        assert ctrl.home_zone_yaw == 0.0
        if cmd.mode == CTRL_MODE_TURN_YAW:
            yaw += max(-4.0, min(4.0, cmd.target_yaw_deg - yaw))
    assert ctrl.phase == "APPROACH_ZONE" and abs(yaw) <= TURN_TOL_DEG

    # 第一次送、但安全区已在中近距：偏离法线不得超过到位容差；远处仍可按画面修正
    for y2, limit in ((420, TURN_TOL_DEG), (300, sc.HOME_YAW_CLAMP_DEG)):
        ctrl = _carrying_orange("TURN_HOME", -20.0)
        ctrl.home_zone_yaw = -28.0
        ctrl._update_home_zone_yaw_from_sight(_box(CID_RED_ZONE, 900, 200, 1270, y2))
        assert -limit <= ctrl.home_zone_yaw < 0.0


def test_load_check_resumes_straight_only_when_square_to_the_zone():
    for yaw, phase in ((-34.0, "TURN_HOME"), (-24.0, "TURN_HOME"), (-12.0, "APPROACH_ZONE")):
        ctrl = _carrying_orange("LOAD_CHECK", yaw)
        ctrl.home_zone_yaw = -28.0
        ctrl._resume_delivery_after_load_check("load_confirmed")
        assert ctrl.phase == phase


@pytest.mark.parametrize("zone", [
    _box(CID_RED_ZONE, 620, 300, 1279, 650),       # 右舱明显偏右
    _box(CID_RED_ZONE, 0, 300, 560, 640),
])
def test_turn_home_never_noses_into_a_rim_it_is_not_lined_up_with(zone):
    ctrl = _carrying_orange("TURN_HOME")
    cmd = _step(ctrl, 1.05, [zone])
    assert (ctrl.phase, ctrl.reason) == ("RETRY_BACK", "zone_too_close")
    assert cmd.speed_pwm <= 0 and cmd.plow_deg == PLOW_CLOSE_DEG


def test_side_drive_ignores_blue_outside_its_lane():
    """日志 162.4s：横移刚走 0.06s，就被画面左侧 cx=246 的蓝块打断。"""
    for blue, phase in (
        (_box(CID_HAZARD, 164, 370, 328, 522), "SIDE_DRIVE"),
        (_box(CID_HAZARD, 560, 370, 720, 522), "LOAD_CHECK"),
    ):
        ctrl = _carrying_orange("SIDE_DRIVE", 75.0)
        ctrl.heading, ctrl.side_step_m, ctrl.side_start_m = 75.0, -0.5, ctrl.odo_signed
        _step(ctrl, 1.06, [blue], 75.0)
        assert ctrl.phase == phase


@pytest.mark.parametrize("sim_cls", [MatchSim, CoastSim])
@pytest.mark.parametrize("x, y, yaw", [
    (-0.60, 0.35, -45.0), (-0.45, 0.50, -36.0), (0.55, 0.50, 36.0), (0.65, 0.35, 45.0), (0.85, 0.35, 52.0),
])
def test_orange_from_the_side_ends_up_in_the_right_bay(sim_cls, x, y, yaw):
    sim = sim_cls(0, "red", full_speed_mps=1.6)
    orange, log = _orange_run(sim, x, y, yaw)
    assert sim._in_bay(orange), (round(orange.x, 3), round(orange.y, 3), log[-1])
    assert "load_lost" not in {r["reason"] for r in log}
    for r in log:
        if r["was"] == "TURN_HOME" and r["phase"] == "APPROACH_ZONE":
            assert abs(r["yaw"]) <= TURN_TOL_DEG + 4.0         # 转正后才接近，不会停在 ±28~34°
        if r["phase"] in ("RETRY_BACK", "DETOUR_BACK") and r["pwm"] < 0:
            assert r["plow"] == PLOW_CLOSE_DEG


# ---------------------------------------------------------------- 根因 4：退坡滑出确认窗口
@pytest.mark.parametrize("speed", [1.2, 1.6, 2.0])
def test_retreat_coasts_to_a_stop_inside_the_confirm_window(speed):
    sim = BlurredCoastSim(0, "red", full_speed_mps=speed)
    orange, log = _orange_run(sim, 0.165, 0.30, 0.0, seconds=9.0)
    stops = [r["rim"] for r in log if r["phase"] == "VERIFY"]
    assert sim._in_bay(orange) and sim.ctrl.completed_cycles[CID_CASUALTY] == 1
    assert "drop_unverified" not in {r["reason"] for r in log}
    assert stops and max(stops) < CONFIRM_MAX_M - 0.03
