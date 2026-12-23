"""简化闭环仿真：检验 Stage-2 整场流程与规则，不能代替实车标定。

坐标单位为米，北为 +y；航向 0 度朝北、左转为正。相机用针孔地面模型，尺度与视觉代码一致。
场地尺寸取自规则图；车头位置、起步快慢和落点深浅按 2026-12-22 20:07 的录像与日志校准。
"""

from __future__ import annotations

from dataclasses import dataclass
import inspect
import math
import random

from pi_stage2.stage2_controller import CAM_DOWN_DEG, PLOW_CLOSE_DEG, Stage2Controller
from pi_stage2.uart_mcu import CTRL_MODE_DRIVE_YAW, CTRL_MODE_TURN_YAW, wrap_yaw_deg
from pi_stage2 import vision_pipeline
from pi_stage2.vision_pipeline import CID_BLUE_ZONE, CID_CASUALTY, CID_RED_ZONE

F_PX = 880.0   # 与控制器标定的 0.065 度/像素一致
GROUND_K = vision_pipeline.GROUND_K_M
CUBE = 0.27 * GROUND_K / F_PX       # 与视觉代码“单块宽度 = 0.27 * (y2 - 120)”一致
ZONE_HALF_W, ZONE_FRONT, ZONE_BACK, WALL = 0.33, 1.14, 1.50, 1.46   # 围栏外沿
RIM, HALF_CUBE = 0.03, 0.5 * CUBE
LOW_HALF_PX = {0: 200, 1: 100, 2: 270, 3: 200}    # 低头画面里各类物块的半宽（像素，实车日志）
PUSHER, HELD, TIP = 0.20, 0.20 + HALF_CUBE, 0.42    # 车头推物面、框内物块、灰框前端离相机的距离
CENTER = 0.13                                       # 转动中心在相机后方


@dataclass
class Block:
    cid: int
    x: float
    y: float
    held: bool = False


class MatchSim:
    def __init__(
        self, seed: int, alliance: str, *, full_speed_mps: float = 1.6, split_zone: bool = False,
        cids: tuple[int, ...] = (0, 1, 0, 2, 0),
    ) -> None:
        # split_zone：按 2026-12-22 实车日志的现象，首次卸货后安全区框时常被拆开或只剩一半
        self.split_zone, self.split_rng = split_zone, random.Random(seed + 1000)
        self.split_kind, self.split_until = "full", 0.0
        self.wheel, self.wheel_t, self.drive_since, self.drive_pwm = (0, 0), 0.0, None, 0
        self.box_rng = random.Random(seed + 3000)
        self.lag_rng, self.start_lag = random.Random(seed + 2000), 0.12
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
            Block(c, 2.0 * (i + 0.5) / len(cids) - 1.1 + self.rng.uniform(-0.05, 0.05), self.rng.uniform(-0.25, 0.35) * self.sign)
            for i, c in enumerate(cids)
        ]
        self.delivered: list[tuple[int, bool]] = []
        self.states: set[str] = set()
        self.hazard_in_zone_t: float | None = None    # 蓝块进区（含围栏）即本轮结束

    def _rel(self, x: float, y: float) -> tuple[float, float]:
        """返回相对车体的（前方距离，右侧偏移）。"""
        a = math.radians(self.yaw)
        dx, dy = x - self.x, y - self.y
        return -math.sin(a) * dx + math.cos(a) * dy, math.cos(a) * dx + math.sin(a) * dy

    def _box(self, cid, cx, w, y1, y2):
        y2 += self.box_rng.gauss(0.0, 1.5)     # 检测框逐帧抖动
        x1, x2 = max(0, int(cx - w / 2)), min(1279, int(cx + w / 2))
        y1, y2 = max(0, int(y1)), min(719, int(y2))
        if x2 - x1 < 12 or y2 - y1 < 8:
            return None
        return dict(cid=cid, x1=x1, y1=y1, x2=x2, y2=y2, score=0.9, source="yolo", div_xy=None)

    def _rim_ahead(self, b: Block, fwd: float, lat: float) -> float | None:
        """物块已上围栏或在围栏后面时，返回视线方向上围栏外沿的距离。"""
        depth = abs(b.y) + HALF_CUBE - ZONE_FRONT
        if depth <= 0.005 or abs(b.x) > ZONE_HALF_W or abs(self.y) > abs(b.y):
            return None
        a = max(0.4, abs(math.cos(math.radians(self.yaw))))
        return max(0.15, fwd - (abs(b.y) - ZONE_FRONT) / a)

    def _visible(self, p, q, s: float) -> list[tuple[float, float]]:
        """地面线段 pq 落在画面内部分的两个端点（像素）；检测框只包住看得见的部分。"""
        (f0, r0), (f1, r1) = self._rel(p[0], p[1] * s), self._rel(q[0], q[1] * s)
        lo, hi = 0.0, 1.0
        for a, b in (   # 约束 a + b*t >= 0：在相机前方、在左右边界之内
            (f0 - 0.16, f1 - f0),
            (640 * f0 + F_PX * r0, 640 * (f1 - f0) + F_PX * (r1 - r0)),
            (639 * f0 - F_PX * r0, 639 * (f1 - f0) - F_PX * (r1 - r0)),
        ):
            if abs(b) < 1e-12:
                if a < 0:
                    return []
            elif b > 0:
                lo = max(lo, -a / b)
            else:
                hi = min(hi, -a / b)
        if lo >= hi:
            return []
        out = []
        for t in (lo, hi):
            f, r = f0 + t * (f1 - f0), r0 + t * (r1 - r0)
            out.append((640 + F_PX * r / f, 120 + GROUND_K / f))
        return out

    def view(self, low: bool) -> list[dict]:
        out = []
        for b in self.blocks:
            fwd, lat = self._rel(b.x, b.y)
            size = 1.4 if b.cid == CID_CASUALTY else 1.0
            if low:
                # 低头画面按实车日志标定：灰框内宽 140mm 约 750px，绿块宽约 400px，只看得到框和框边十来厘米
                cx, cy = 640 + 5200 * lat, 640 - 4000 * (fwd - PUSHER - HALF_CUBE)
                half = LOW_HALF_PX[b.cid]
                if abs(cx - 640) < 640 + 0.6 * half and -0.6 * half < cy < 720 + 0.6 * half:
                    out.append(self._box(b.cid, cx, 2 * half, cy - 0.75 * half, cy + 0.75 * half))
            elif fwd > 0.15 and not b.held:
                w = F_PX * CUBE / fwd * size
                near = fwd - HALF_CUBE
                if near < 0.15:
                    continue
                front = self._rim_ahead(b, fwd, lat)
                if front is not None:   # 围栏高 20mm，会把底边抬高或挡住
                    climb = max(0.0, min(1.0, (near - front) / RIM))
                    near = max(near, (front + RIM * climb) * (1 + 0.111 * climb))
                y2 = 120 + GROUND_K / near
                out.append(self._box(b.cid, 640 + F_PX * lat / fwd, w, y2 - 1.1 * w / size, y2))
        if not low:
            for cid, s in ((CID_RED_ZONE, 1.0), (CID_BLUE_ZONE, -1.0)):
                front, back = ZONE_FRONT, ZONE_BACK
                z = self._zone_box(cid, -ZONE_HALF_W, ZONE_HALF_W, s)
                if z is None:
                    continue
                mid = self._visible((0.0, front), (0.0, back), s)
                if mid:
                    div = sum(q[0] for q in mid) / len(mid)
                    z["div_xy"] = (int(div), (z["y1"] + z["y2"]) // 2)
                out.extend(self._split(z, cid, s) if z["div_xy"] is not None else [z])
        out = [d for d in out if d is not None]
        merge = getattr(vision_pipeline, "merge_zone_fragments", None)
        return merge(out) if merge is not None else out

    def _zone_box(self, cid: int, x0: float, x1: float, s: float) -> dict | None:
        """安全区（或其中一半）看得见的部分的外接框。"""
        ring = [(x0, ZONE_FRONT), (x1, ZONE_FRONT), (x1, ZONE_BACK), (x0, ZONE_BACK)]
        pts = [p for k in range(4) for p in self._visible(ring[k - 1], ring[k], s)]
        if len(pts) < 3:
            return None
        xs, ys = [q[0] for q in pts], [q[1] for q in pts]
        return self._box(cid, (min(xs) + max(xs)) / 2, max(xs) - min(xs), min(ys) - 25, max(ys))

    def _split(self, z: dict, cid: int, s: float) -> list[dict]:
        if not self.split_zone or cid != self.home or not self.delivered:
            return [z]
        if self.t >= self.split_until:
            self.split_until = self.t + self.split_rng.uniform(0.2, 1.2)
            self.split_kind = self.split_rng.choices(("full", "both", "right", "left"), (3, 2, 3, 2))[0]
        if self.split_kind == "full":
            return [z]
        # 每一半各自贴着看得见的部分：斜着看时两半的下沿不一样高，不能都用整框的下沿
        halves = [self._zone_box(cid, -ZONE_HALF_W, -0.01, s), self._zone_box(cid, 0.01, ZONE_HALF_W, s)]
        left, right = sorted((h for h in halves if h), key=lambda h: h["x1"] + h["x2"]) if all(halves) else (None, None)
        if left is None:
            return [z]
        parts = {"both": [left, right], "left": [left], "right": [right]}[self.split_kind]
        return [p for p in parts if p["x2"] - p["x1"] >= 24]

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
            driving = cmd.mode == CTRL_MODE_DRIVE_YAW and cmd.speed_pwm != 0
            if not driving:
                self.drive_since = None
            elif self.drive_since is None or (cmd.speed_pwm > 0) != (self.drive_pwm > 0):    # 换向时要重新起步
                self.drive_since, self.start_lag = self.t, self.lag_rng.uniform(0.06, 0.15)
            self.drive_pwm = cmd.speed_pwm
            # 车轮有输出后仍要约 0.5s 才到满速（由日志中安全区前沿的变化反推）
            age = self.t - self.drive_since - self.start_lag if driving else 0.0
            target_v = cmd.speed_pwm * self.speed_per_pwm * max(0.0, min(1.0, age / 0.50)) if driving else 0.0
            if driving:
                err = wrap_yaw_deg(cmd.target_yaw_deg - 2.5 - self.yaw)   # 直行时略微右偏
                turn = max(-60.0 * dt, min(60.0 * dt, err))
        if cmd.mode == CTRL_MODE_TURN_YAW:
            self.drive_since = None
        if self.t - self.wheel_t >= 0.12:    # [S1] 状态行每 120ms 一条
            pwm = cmd.speed_pwm if target_v else 0
            self.wheel, self.wheel_t = (pwm, pwm), self.t
        self.vel += (target_v - self.vel) * min(1.0, dt / 0.05)
        a = math.radians(self.yaw)          # 绕车体中心转，相机随之平移
        self.x += math.sin(a) * CENTER
        self.y -= math.cos(a) * CENTER
        self.yaw = wrap_yaw_deg(self.yaw + turn)
        a = math.radians(self.yaw)
        self.x -= math.sin(a) * CENTER
        self.y += math.cos(a) * CENTER
        self.x = max(-WALL, min(WALL, self.x - math.sin(a) * self.vel * dt))
        self.y = max(-WALL, min(WALL, self.y + math.cos(a) * self.vel * dt))

    def _update_blocks(self, plow: int) -> None:
        a = math.radians(self.yaw)
        gate_down = plow >= 80              # 75 度时框已抬离地面，倒车会把物块留在原地（录像 47.5s）
        if plow <= 63 or (plow < 80 and self.vel < -0.02):
            for b in self.blocks:
                if b.held:
                    b.held = False
                    self.delivered.append((b.cid, self._in_bay(b)))
        closing = plow >= PLOW_CLOSE_DEG and not self.gate_closed   # 只有落框瞬间能框住物块
        self.gate_closed = gate_down and (self.gate_closed or closing)
        for b in self.blocks:
            fwd, lat = self._rel(b.x, b.y)
            size = CUBE if b.cid != CID_CASUALTY else 1.4 * CUBE
            if not b.held and closing and PUSHER - 0.02 <= fwd <= TIP - 0.02 and abs(lat) <= 0.12:
                b.held = True
            if b.held:
                fwd, lat = HELD, max(-0.05, min(0.05, lat))
            elif gate_down and 0.0 < fwd < TIP + 0.5 * size and abs(lat) < 0.14:
                fwd = TIP + 0.5 * size    # 框已落下，外面的物块只会被框的前端顶着走
            elif gate_down and 0.0 < fwd < TIP and 0.14 <= abs(lat) < 0.17:
                lat = math.copysign(0.17, lat)   # 转向时被框边扫着走
            elif -0.10 < fwd < PUSHER + 0.5 * size and abs(lat) < 0.14:
                fwd = PUSHER + 0.5 * size
            else:
                continue
            b.x = self.x - math.sin(a) * fwd + math.cos(a) * lat
            b.y = self.y + math.cos(a) * fwd + math.sin(a) * lat
            b.x, b.y = max(-WALL, min(WALL, b.x)), max(-WALL, min(WALL, b.y))   # 围挡
        # 前面的物块被后面的顶着走
        for p in self.blocks:
            for q in self.blocks:
                dx, dy = q.x - p.x, q.y - p.y
                gap = math.hypot(dx, dy)
                if p is not q and 1e-6 < gap < CUBE and (p.held or self._ahead(q) > self._ahead(p)) and not q.held:
                    q.x, q.y = p.x + dx / gap * CUBE, p.y + dy / gap * CUBE
        if any(b.cid == 3 and self.on_or_in_zone(b) for b in self.blocks):
            self.hazard_in_zone_t = self.hazard_in_zone_t or self.t

    def _ahead(self, b: Block) -> float:
        return self._rel(b.x, b.y)[0]

    def _in_bay(self, b: Block) -> bool:
        """整块越过围栏、落在正确的舱内；压在围栏或隔板上不算。"""
        edge = RIM + HALF_CUBE - 0.005
        if not ZONE_FRONT + edge < b.y * self.sign < ZONE_BACK or abs(b.x) > ZONE_HALF_W - edge:
            return False
        if abs(b.x) < HALF_CUBE:
            return False
        return (b.x * self.sign > 0) == (b.cid == CID_CASUALTY)

    def on_or_in_zone(self, b: Block) -> bool:
        return abs(b.x) < ZONE_HALF_W + HALF_CUBE and abs(b.y) + HALF_CUBE > ZONE_FRONT + 0.005

    def score(self) -> int:
        """按规则计分：绿 5、黑 10、橙 15；放错舱、压围栏或隔板每块 -10；蓝块进区本轮记 0。"""
        if self.hazard_in_zone_t is not None:
            return 0
        total = 0
        for b in self.blocks:
            if b.held or b.y * self.sign < 0 or not self.on_or_in_zone(b):
                continue
            total += {0: 5, 1: 10, 2: 15}.get(b.cid, 0) if self._in_bay(b) else -10
        return total

    def run(self, seconds: float = 180.0, dt: float = 0.033) -> None:
        dets, frame_t = [], 0.0
        has_wheel = "wheel_pwm" in inspect.signature(Stage2Controller.step).parameters
        while self.t < seconds:
            self.t += dt
            cmd = self.ctrl.step(
                self.t, dets, mcu_yaw_deg=self.yaw, mcu_state="STAGE2_PILOT", mcu_zone=3,
                alliance=self.alliance, frame_t=frame_t,
                **({"wheel_pwm": self.wheel, "wheel_t": self.wheel_t} if has_wheel else {}),
            )
            self.states.add(self.ctrl.state)
            self._move(cmd, dt)
            self._update_blocks(cmd.plow_deg)
            dets, frame_t = self.view(cmd.cam_deg == CAM_DOWN_DEG), self.t



# 规则图中央物块堆：6 列 4 行，每格 40mm；橙块横占两格
PILE_LAYOUT = (
    (2, -2.0, 1.5), (1, -0.5, 1.5), (3, 0.5, 1.5), (2, 2.0, 1.5),
    (3, -2.5, 0.5), (0, -1.5, 0.5), (0, -0.5, 0.5), (0, 0.5, 0.5), (0, 1.5, 0.5), (1, 2.5, 0.5),
    (1, -2.5, -0.5), (0, -1.5, -0.5), (0, -0.5, -0.5), (0, 0.5, -0.5), (0, 1.5, -0.5), (3, 2.5, -0.5),
    (2, -2.0, -1.5), (3, -0.5, -1.5), (1, 0.5, -1.5), (2, 2.0, -1.5),
)
RADIUS = {0: 0.024, 1: 0.019, 2: 0.033, 3: 0.024}
FRAME = ((0.10, -0.07), (TIP - 0.09, -0.07), (TIP, 0.0), (TIP - 0.09, 0.07), (0.10, 0.07))
BODY = ((-0.05, -0.12), (PUSHER, -0.12), (PUSHER, 0.12), (-0.05, 0.12))


RIVAL_GAP = 0.34      # 两车中心近于此值就是碰上了


class PileSim(MatchSim):
    """物块开局挤成一堆的整场仿真：物块之间、物块与车体按碰撞推挤，撞出去后靠摩擦停下。

    只看“会不会一直空转、会不会违规”，散开的形状与实物有差别，得分不能当作实际得分。
    """

    def __init__(self, seed: int, alliance: str, *, full_speed_mps: float = 1.6, split_zone: bool = False,
                 jam_prob: float = 0.0, corner: int | None = None, rival: bool = False) -> None:
        super().__init__(seed, alliance, full_speed_mps=full_speed_mps, split_zone=split_zone)
        self.blocks = [Block(c, 0.041 * x, 0.041 * y) for c, x, y in PILE_LAYOUT]
        self.speed = {id(b): (0.0, 0.0) for b in self.blocks}
        k = self.rng.randrange(4) if corner is None else corner
        sx, sy = (1 if k & 1 else -1), (1 if k & 2 else -1)
        d = self.rng.uniform(0.50, 0.70)           # Stage-1 结束时已停在堆前
        self.x, self.y = sx * d, sy * d
        self.yaw = wrap_yaw_deg(math.degrees(math.atan2(self.x, -self.y)) + self.rng.uniform(-8.0, 8.0))
        self.jam_rng, self.jam_prob = random.Random(seed + 4000), jam_prob
        # 对方的车：检测不到，只会挡路；每隔几秒换个地方
        self.rival_rng = random.Random(seed + 5000)
        self.rival = [0.9 * -sx, 0.9 * -sy, 0.0, 0.0, 0.0] if rival else None      # x, y, 目标 x, 目标 y, 换位时刻
        self.touch_s = self.touch_max_s = self.touch_total_s = 0.0
        self.jammed: Block | None = None
        self.jam_exit = 0.0
        self.jam_s = 0.0
        self.jam_count = 0
        self.spin_s = 0.0                           # 搜索时转向的累计时间
        self.first_green_t: float | None = None
        self.violations: list[tuple[float, str]] = []
        self.entered: dict[int, tuple[float, int]] = {}
        self.opponent_hits = 0
        self._in_opponent = False

    # ---- 视觉 ----
    def view(self, low: bool) -> list[dict]:
        out = super().view(low)
        if low:
            return out
        items = sorted((d for d in out if d["cid"] < 4), key=lambda d: -d["y2"])
        shown: list[dict] = []
        for d in items:                             # 后排被前排挡住大半时，检测不到
            fwd = GROUND_K / max(1.0, d["y2"] - 120)
            cover = sum(
                max(0, min(d["x2"], n["x2"]) - max(d["x1"], n["x1"])) for n in shown
                if 0.02 < fwd - GROUND_K / max(1.0, n["y2"] - 120) < 0.10 + 0.10 * fwd
            )
            if cover < 0.7 * (d["x2"] - d["x1"]):
                shown.append(d)
        return [d for d in out if d["cid"] >= 4] + shown

    def blobs(self, dets: list[dict]) -> list[dict]:
        """模拟 OpenCV 大堆检测的门槛：连成一片、够宽够大、蓝块不能太多。"""
        left, out = [d for d in dets if d["cid"] < 4], []
        while left:
            group = [left.pop()]
            for d in group:
                near = [o for o in left if o["x1"] - 36 < d["x2"] and d["x1"] - 36 < o["x2"]
                        and o["y1"] - 28 < d["y2"] and d["y1"] - 28 < o["y2"]]
                left = [o for o in left if all(o is not n for n in near)]
                group.extend(near)
            x1, x2 = min(d["x1"] for d in group), max(d["x2"] for d in group)
            y1, y2 = min(d["y1"] for d in group), max(d["y2"] for d in group)
            area = {c: sum(0.75 * (d["x2"] - d["x1"]) * (d["y2"] - d["y1"]) for d in group if d["cid"] == c) for c in range(4)}
            total, single = sum(area.values()), max(68.0, 0.27 * (y2 - 120)) ** 2
            if (x2 - x1 < 90 or y2 < 245 or total < 9000 or total < 2.3 * single
                    or area[3] > 0.45 * total or total / single < 2.7):
                continue
            out.append(dict(x1=x1, y1=y1, x2=x2, y2=y2, cx=0.5 * (x1 + x2), cy=0.5 * (y1 + y2), bw=x2 - x1,
                            area=int(total), pile_score=total / single))
        return out

    # ---- 物理 ----
    @staticmethod
    def _push_out(poly, f: float, r: float, rad: float) -> tuple[float, float] | None:
        """圆与凸多边形重叠时，返回把圆推出去的最小位移。"""
        best = None
        for (f0, r0), (f1, r1) in zip(poly, poly[1:] + poly[:1]):
            ef, er = f1 - f0, r1 - r0
            n = math.hypot(ef, er)
            nf, nr = er / n, -ef / n
            gap = (f - f0) * nf + (r - r0) * nr - rad
            if gap >= 0.0:
                return None
            if best is None or gap > best[0]:
                best = (gap, nf, nr)
        return -best[0] * best[1], -best[0] * best[2]

    def _move_rival(self, dt: float) -> None:
        r = self.rival
        if self.t >= r[4]:
            r[2], r[3], r[4] = self.rival_rng.uniform(-1.0, 1.0), self.rival_rng.uniform(-0.8, 0.8), self.t + self.rival_rng.uniform(4.0, 9.0)
        d = math.hypot(r[2] - r[0], r[3] - r[1])
        step = min(d, 0.5 * dt)
        nx, ny = (r[0] + (r[2] - r[0]) / d * step, r[1] + (r[3] - r[1]) / d * step) if d > 1e-6 else (r[0], r[1])
        if math.hypot(nx - self.x, ny - self.y) > RIVAL_GAP:      # 对方碰到我们就停下，不顶着走
            r[0], r[1] = nx, ny

    def _move(self, cmd, dt: float) -> None:
        if self.rival is not None:
            self._move_rival(dt)
            x, y = self.x, self.y
            self._move_free(cmd, dt)
            a = math.radians(self.yaw)
            cx, cy = self.x - 0.10 * math.sin(a), self.y + 0.10 * math.cos(a)      # 车头部位
            gap, was = math.hypot(cx - self.rival[0], cy - self.rival[1]), math.hypot(x - 0.10 * math.sin(a) - self.rival[0], y + 0.10 * math.cos(a) - self.rival[1])
            hit = gap < RIVAL_GAP and gap < was + 1e-9 and abs(self.vel) > 0.05
            if hit:
                self.x, self.y, self.vel = x, y, 0.2 * self.vel
            self.touch_s = self.touch_s + dt if hit or (gap < RIVAL_GAP + 0.01 and self.touch_s > 0.0) else 0.0
            self.touch_max_s, self.touch_total_s = max(self.touch_max_s, self.touch_s), self.touch_total_s + (dt if hit else 0.0)
            return
        self._move_free(cmd, dt)

    def _move_free(self, cmd, dt: float) -> None:
        if self.jammed is None:
            before = (self.yaw, self.x, self.y)
            super()._move(cmd, dt)
            self._maybe_jam(before)
            return
        # 车底卡住：转不动、走不快；往前开时三棱锥才会从车尾滚出去
        x, y, yaw = self.x, self.y, self.yaw
        super()._move(cmd, dt)
        self.x, self.y = x + 0.1 * (self.x - x), y + 0.1 * (self.y - y)
        self.yaw = wrap_yaw_deg(yaw + 0.01 * wrap_yaw_deg(self.yaw - yaw))
        self.jam_s += dt
        self.jam_exit += dt if cmd.mode == CTRL_MODE_DRIVE_YAW and cmd.speed_pwm > 0 else 0.0
        if self.jam_exit > 0.25 or self.jam_s > 25.0:
            a = math.radians(self.yaw)
            self.jammed.x, self.jammed.y = self.x + math.sin(a) * 0.12, self.y - math.cos(a) * 0.12
            self.blocks.append(self.jammed)
            self.jammed = None

    def _maybe_jam(self, before) -> None:
        if self.jam_prob <= 0.0 or (abs(self.yaw - before[0]) < 0.3 and self.vel > -0.05):
            return
        for b in self.blocks:
            f, r = self._rel(b.x, b.y)
            if b.cid == 1 and not b.held and -0.09 < f < 0.12 and abs(r) < 0.15 and self.jam_rng.random() < self.jam_prob:
                self.blocks.remove(b)
                self.jammed, self.jam_exit = b, 0.0
                self.jam_count += 1
                return

    def _update_blocks(self, plow: int) -> None:
        dt = 0.033
        a = math.radians(self.yaw)
        world = lambda f, r: (self.x - math.sin(a) * f + math.cos(a) * r, self.y + math.cos(a) * f + math.sin(a) * r)
        down = plow >= 80
        if plow <= 63 or (plow < 80 and self.vel < -0.02):
            for b in self.blocks:
                if b.held:
                    b.held = False
                    self.delivered.append((b.cid, self._in_bay(b)))
        closing = down and not self.gate_closed
        self.gate_closed = down and (self.gate_closed or closing)
        start = {id(b): (b.x, b.y) for b in self.blocks}
        for b in self.blocks:
            f, r = self._rel(b.x, b.y)
            if closing and not b.held and PUSHER - 0.02 <= f <= TIP - 0.05 and abs(r) <= 0.07:
                b.held = True
            if b.held:
                b.x, b.y = world(max(PUSHER + RADIUS[b.cid], min(TIP - 0.06, f)), max(-0.045, min(0.045, r)))
            else:
                vx, vy = self.speed.get(id(b), (0.0, 0.0))
                b.x, b.y = b.x + vx * dt, b.y + vy * dt
        shapes = [BODY, FRAME] if down else [BODY]
        for _ in range(8):
            for b in self.blocks:
                if b.held:
                    continue
                for poly in shapes:
                    f, r = self._rel(b.x, b.y)
                    push = self._push_out(poly, f, r, RADIUS[b.cid])
                    if push is not None:
                        b.x, b.y = world(f + push[0], r + push[1])
            for i, p in enumerate(self.blocks):
                for q in self.blocks[i + 1:]:
                    dx, dy, need = q.x - p.x, q.y - p.y, RADIUS[p.cid] + RADIUS[q.cid] - 0.008
                    gap = math.hypot(dx, dy)
                    if gap >= need or gap < 1e-6 or (p.held and q.held):
                        continue
                    wp = 0.0 if p.held else 1.0 if q.held else 0.5
                    ux, uy, over = dx / gap, dy / gap, need - gap
                    p.x, p.y = p.x - ux * over * wp, p.y - uy * over * wp
                    q.x, q.y = q.x + ux * over * (1.0 - wp), q.y + uy * over * (1.0 - wp)
        for b in self.blocks:
            b.x, b.y = max(-WALL, min(WALL, b.x)), max(-WALL, min(WALL, b.y))
            vx, vy = (b.x - start[id(b)][0]) / dt, (b.y - start[id(b)][1]) / dt
            v = math.hypot(vx, vy)
            keep = 0.0 if b.held or v < 0.05 else max(0.0, min(v, 1.6) - 3.0 * dt) / v    # 摩擦减速约 3 m/s²
            self.speed[id(b)] = (vx * keep, vy * keep)
        self._check_rules()

    def _check_rules(self) -> None:
        if any(b.cid == 3 and self.on_or_in_zone(b) for b in self.blocks):
            self.hazard_in_zone_t = self.hazard_in_zone_t or self.t
        a = math.radians(self.yaw)
        reach = PUSHER + 0.02
        x, y = self.x - math.sin(a) * reach, self.y + math.cos(a) * reach
        inside = abs(x) < ZONE_HALF_W and -y * self.sign > ZONE_FRONT
        self.opponent_hits += inside and not self._in_opponent
        self._in_opponent = inside
        # 3 秒内先后碰到己方区的算同一趟：首趟只许 1 个绿块，伤员必须单独运
        mine = [b for b in self.blocks if b.y * self.sign > 0 and self.on_or_in_zone(b)]
        for b in mine:
            if id(b) in self.entered:
                continue
            self.entered[id(b)] = (self.t, b.cid)
            trip = [c for t, c in self.entered.values() if self.t - t < 3.0]
            if len(trip) > 3 or (len(trip) > 1 and 2 in trip):
                self.violations.append((self.t, "casualty_mixed" if 2 in trip else "over_three"))
            elif self.first_green_t is None and (len(trip) > 1 or b.cid != 0):
                self.violations.append((self.t, "first_trip"))
        if self.first_green_t is None and any(b.cid == 0 and self._in_bay(b) and not b.held for b in mine):
            self.first_green_t = self.t

    def run(self, seconds: float = 180.0, dt: float = 0.033) -> None:
        dets, blobs, frame_t = [], [], 0.0
        while self.t < seconds and self.hazard_in_zone_t is None:
            self.t += dt
            cmd = self.ctrl.step(
                self.t, dets, mcu_yaw_deg=self.yaw, mcu_state="STAGE2_PILOT", mcu_zone=3, alliance=self.alliance,
                frame_t=frame_t, wheel_pwm=self.wheel, wheel_t=self.wheel_t, cv_blobs=blobs,
            )
            self.states.add(self.ctrl.state)
            self.spin_s += dt if self.ctrl.state == "SCAN" and cmd.mode == CTRL_MODE_TURN_YAW else 0.0
            self._move(cmd, dt)
            self._update_blocks(cmd.plow_deg)
            low = cmd.cam_deg == CAM_DOWN_DEG
            dets, frame_t = self.view(low), self.t
            blobs = [] if low or not self.ctrl.needs_pile_blobs else self.blobs(dets)
