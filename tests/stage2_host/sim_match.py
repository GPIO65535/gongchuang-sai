"""简化闭环仿真：检验 Stage-2 整场流程与规则，不能代替实车标定。

坐标单位为米，北为 +y；航向 0 度朝北、左转为正。相机用针孔地面模型，与视觉代码中
“单块宽度 = 0.27 * (y2 - 120)”的透视关系一致。速度和场地尺寸为假设值。
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import random

from pi_stage2.stage2_controller import CAM_DOWN_DEG, PLOW_CLOSE_DEG, Stage2Controller
from pi_stage2.uart_mcu import CTRL_MODE_DRIVE_YAW, CTRL_MODE_TURN_YAW, wrap_yaw_deg
from pi_stage2.vision_pipeline import CID_BLUE_ZONE, CID_CASUALTY, CID_RED_ZONE

F_PX = 880.0   # 与控制器标定的 0.065 度/像素一致
CUBE = 0.05
GROUND_K = F_PX * CUBE / 0.27
ZONE_HALF_W, ZONE_FRONT, ZONE_BACK, WALL = 0.32, 1.12, 1.45, 1.42


@dataclass
class Block:
    cid: int
    x: float
    y: float
    held: bool = False


class MatchSim:
    def __init__(self, seed: int, alliance: str, *, full_speed_mps: float = 1.8) -> None:
        self.speed_per_pwm = full_speed_mps / 16800.0   # 真实车速未测，按假设值扫描
        self.rng = random.Random(seed)
        self.alliance = alliance
        self.home = CID_RED_ZONE if alliance == "red" else CID_BLUE_ZONE
        self.sign = 1.0 if alliance == "red" else -1.0   # 红区在北，蓝区在南
        self.ctrl = Stage2Controller()
        self.x, self.y, self.yaw = 0.0, -0.75 * self.sign, 0.0 if alliance == "red" else 180.0
        self.vel, self.turn_goal, self.turn_done = 0.0, None, True
        self.gate_closed = False
        self.t = 0.0
        self.blocks = [
            Block(c, 0.42 * i - 0.9 + self.rng.uniform(-0.05, 0.05), self.rng.uniform(-0.25, 0.35) * self.sign)
            for i, c in enumerate((0, 1, 0, 2, 0))
        ]
        self.delivered: list[tuple[int, bool]] = []
        self.states: set[str] = set()

    def _rel(self, x: float, y: float) -> tuple[float, float]:
        """返回相对车体的（前方距离，右侧偏移）。"""
        a = math.radians(self.yaw)
        dx, dy = x - self.x, y - self.y
        return -math.sin(a) * dx + math.cos(a) * dy, math.cos(a) * dx + math.sin(a) * dy

    def _box(self, cid, cx, w, y1, y2):
        x1, x2 = max(0, int(cx - w / 2)), min(1279, int(cx + w / 2))
        y1, y2 = max(0, int(y1)), min(719, int(y2))
        if x2 - x1 < 12 or y2 - y1 < 8:
            return None
        return dict(cid=cid, x1=x1, y1=y1, x2=x2, y2=y2, score=0.9, source="yolo", div_xy=None)

    def view(self, low: bool) -> list[dict]:
        out = []
        for b in self.blocks:
            fwd, lat = self._rel(b.x, b.y)
            size = 1.4 if b.cid == CID_CASUALTY else 1.0
            if low:
                if 0.02 < fwd < 0.40:
                    cy = 640 - 1500 * (fwd - 0.02)
                    out.append(self._box(b.cid, 640 + 2400 * lat, 170 * size, cy - 80, cy + 80))
            elif fwd > 0.15 and not b.held:
                w = F_PX * CUBE / fwd * size
                y2 = 120 + GROUND_K / fwd
                out.append(self._box(b.cid, 640 + F_PX * lat / fwd, w, y2 - 1.1 * w / size, y2))
        if not low:
            for cid, s in ((CID_RED_ZONE, 1.0), (CID_BLUE_ZONE, -1.0)):
                corners = [
                    self._rel(x, y * s)
                    for x in (-ZONE_HALF_W, 0.0, ZONE_HALF_W)
                    for y in (ZONE_FRONT, ZONE_BACK)
                ]
                pts = [(640 + F_PX * r / f, 120 + GROUND_K / f) for f, r in corners if f > 0.15]
                if len(pts) < 4:
                    continue
                xs, ys = [q[0] for q in pts], [q[1] for q in pts]
                z = self._box(cid, (min(xs) + max(xs)) / 2, max(xs) - min(xs), min(ys) - 25, max(ys))
                mid = [q for q in corners[2:4] if q[0] > 0.15]
                if z is not None:
                    if mid:
                        div = sum(640 + F_PX * r / f for f, r in mid) / len(mid)
                        z["div_xy"] = (int(div), (z["y1"] + z["y2"]) // 2)
                    out.append(z)
        return [d for d in out if d is not None]

    def _move(self, cmd, dt: float) -> None:
        turn = 0.0
        if cmd.mode == CTRL_MODE_TURN_YAW:
            target_v = 0.0
            if self.turn_goal is None or abs(wrap_yaw_deg(cmd.target_yaw_deg - self.turn_goal)) > 2.0:
                self.turn_goal, self.turn_done = cmd.target_yaw_deg, False
            err = wrap_yaw_deg(self.turn_goal - self.yaw)
            self.turn_done = self.turn_done or abs(err) <= 5.0
            turn = 0.0 if self.turn_done else math.copysign(min(abs(err), 85.0 * dt), err)
        else:
            self.turn_goal = None
            target_v = cmd.speed_pwm * self.speed_per_pwm if cmd.mode == CTRL_MODE_DRIVE_YAW else 0.0
            if target_v:
                err = wrap_yaw_deg(cmd.target_yaw_deg - 2.5 - self.yaw)   # 直行时略微右偏
                turn = max(-60.0 * dt, min(60.0 * dt, err))
        self.vel += (target_v - self.vel) * min(1.0, dt / 0.08)
        self.yaw = wrap_yaw_deg(self.yaw + turn)
        a = math.radians(self.yaw)
        self.x = max(-WALL, min(WALL, self.x - math.sin(a) * self.vel * dt))
        self.y = max(-WALL, min(WALL, self.y + math.cos(a) * self.vel * dt))

    def _update_blocks(self, plow: int) -> None:
        a = math.radians(self.yaw)
        gate_down = plow >= 75
        closing = plow >= PLOW_CLOSE_DEG and not self.gate_closed   # 只有落框瞬间能框住物块
        self.gate_closed = gate_down if not gate_down else self.gate_closed or closing
        for b in self.blocks:
            fwd, lat = self._rel(b.x, b.y)
            if b.held and not gate_down:
                b.held = False
                self.delivered.append((b.cid, self._in_bay(b)))
            elif not b.held and closing and 0.04 <= fwd <= 0.26 and abs(lat) <= 0.12:
                b.held = True
            if b.held:
                fwd, lat = 0.17, max(-0.05, min(0.05, lat))
            elif gate_down and -0.02 < fwd < 0.27 and abs(lat) < 0.14:
                fwd = 0.27    # 框已落下，外面的物块只会被框的前端顶着走
            elif -0.02 < fwd < 0.10 and abs(lat) < 0.14:
                fwd = 0.10    # 推铲顶着物块往前走
            else:
                continue
            b.x = self.x - math.sin(a) * fwd + math.cos(a) * lat
            b.y = self.y + math.cos(a) * fwd + math.sin(a) * lat
            b.x, b.y = max(-WALL, min(WALL, b.x)), max(-WALL, min(WALL, b.y))   # 围挡

    def _in_bay(self, b: Block) -> bool:
        if not ZONE_FRONT < b.y * self.sign < ZONE_BACK or abs(b.x) >= ZONE_HALF_W:
            return False
        right = b.x * self.sign > 0
        return right == (b.cid == CID_CASUALTY)

    def in_any_zone(self, b: Block) -> bool:
        return abs(b.x) < ZONE_HALF_W and ZONE_FRONT < abs(b.y) < ZONE_BACK

    def run(self, seconds: float = 180.0, dt: float = 0.033) -> None:
        dets, frame_t = [], 0.0
        while self.t < seconds:
            self.t += dt
            cmd = self.ctrl.step(
                self.t, dets, mcu_yaw_deg=self.yaw, mcu_state="STAGE2_PILOT", mcu_zone=3,
                alliance=self.alliance, frame_t=frame_t,
            )
            self.states.add(self.ctrl.state)
            self._move(cmd, dt)
            self._update_blocks(cmd.plow_deg)
            dets, frame_t = self.view(cmd.cam_deg == CAM_DOWN_DEG), self.t

