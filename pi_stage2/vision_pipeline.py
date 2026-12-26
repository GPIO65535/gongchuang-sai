"""Vision post-processing pipeline for gray-plow competition robot (1280x720).

Design principles:
  - Gray plow ONLY (masks and pocket polygons below are all gray-plow geometry).
  - High-cam (U7=105 deg): v3 YOLO + purple-rim geometric safe-zone fusion + robust divider
    `div_xy` strictly constrained to horizontal [0.35, 0.65] of safe-zone width + CV big-pile
    connected-component detector + Stage-1 center-material cluster.
  - Low-cam (U7=160 deg): v3 YOLO primary (ZERO low_cv black/orange synthesis to avoid green
    shadow false positives) + GRAY_OPEN / GRAY_CLOSED polygon pocket checks.
  - Field-map bay geometry (180-deg symmetric for both red & blue alliances):
      Facing own safe zone -> LEFT bay = supplies (0: green, 1: black),
                              RIGHT bay = casualty (2: orange, single only).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping

import cv2
import numpy as np

from .uart_mcu import wrap_yaw_deg

# Class IDs matching ~/classes.txt
CID_ORDINARY = 0   # green -> own LEFT bay (supply zone; must deliver >=1 first)
CID_CORE = 1       # black -> own LEFT bay (supply zone)
CID_CASUALTY = 2   # orange -> own RIGHT bay (casualty zone; single only)
CID_HAZARD = 3     # light blue -> NEVER grab or push into any safe zone
CID_RED_ZONE = 4   # red safe zone
CID_BLUE_ZONE = 5  # blue safe zone

ITEM_CIDS = (CID_ORDINARY, CID_CORE, CID_CASUALTY, CID_HAZARD)
SUPPLY_CIDS = (CID_ORDINARY, CID_CORE)
ZONE_CIDS = (CID_RED_ZONE, CID_BLUE_ZONE)

# Calibrated 1280x720 gray-plow geometry (U7/U8 = 105/63, 160/63, 160/92)
GRAY_HIGH_MASK = ((448, 719), (646, 568), (836, 719))
GRAY_POCKET_BOTTOM_Y = 676
GRAY_OPEN = (
    (178, 0),
    (1092, 0),
    (1173, 80),
    (1241, 240),
    (1236, GRAY_POCKET_BOTTOM_Y),
    (37, GRAY_POCKET_BOTTOM_Y),
    (26, 240),
    (96, 80),
)
GRAY_CLOSED = (
    (258, GRAY_POCKET_BOTTOM_Y),
    (302, 310),
    (650, 100),
    (998, 310),
    (1074, GRAY_POCKET_BOTTOM_Y),
)
GRAY_TOOTH_LEFT = 269
GRAY_TOOTH_RIGHT = 1066
FIRST_GREEN_CORE_CONF = 0.16
TARGET_CORE_CASUALTY_CONF = 0.20

# Divider horizontal constraint (strictly prevents drifting to left/right rims)
DIV_X_MIN_FRAC = 0.35
DIV_X_MAX_FRAC = 0.65
HIGH_CAM_HORIZON_Y2 = 145
# 高位相机的近似地面透视：地平线约在 y=120，水平方向约 0.065 度/像素（焦距约 880 像素）
GROUND_HORIZON_Y = 120.0
FOCAL_PX = 880.0

# 安全区完整框的 宽/(y2-120)：2026-12-22 实车日志稳定在 3.1~3.3，只框到半个舱时为 1.0~2.0
ZONE_FULL_RATIO = 3.2
ZONE_MERGE_MAX_RATIO = 3.9     # 合并后仍不超过此值，才可能是同一个安全区
OBLIQUE_MAX_DEG = 30.0         # 斜得更厉害时，压在围栏上的物块与舱内物块分不开，不确认
OBLIQUE_CHECK_DEG = 3.0        # 航向偏离正面超过此值时，入舱确认还要复核左右位置

# 地面尺度（米）：由规则图的安全区外宽 660mm 与 ZONE_FULL_RATIO 换算，前方距离 = GROUND_K_M/(y2-120)
ZONE_WIDTH_M = 0.66
ZONE_DEPTH_M = 0.36
SIDE_CLEAR_M = 0.068           # 物块中心离侧边外沿、离中隔板中线至少这么远，才不会压在上面
DIVIDER_CLEAR_M = 0.045
TILT_CHECK_DEG = 15.0          # 斜得超过此值时左右定位误差变大，余量再加 TILT_CLEAR_M
TILT_CLEAR_M = 0.010
RIM_WIDTH_M = 0.03             # 紫边围栏宽度；压在围栏上按规则扣 10 分，不算入舱
GROUND_K_M = ZONE_WIDTH_M * FOCAL_PX / ZONE_FULL_RATIO
RIM_HIDE_FRAC = 0.05           # 远于近距标定点时，给围栏遮挡底边留额外余量
RIM_HIDE_REF_M = 0.42          # 近距标定点以内只使用围栏实宽和固定净空
RIM_HIDE_OTHER_FRAC = 0.111    # 橙块和黑块保留原遮挡余量
GREEN_FACE_M = 0.27 * GROUND_K_M / FOCAL_PX
RIM_CLEAR_M = 0.005
CONFIRM_MAX_M = 0.75           # 离前沿更远时，几个像素的误差就有 2cm 以上，分不清是否压在围栏或隔板上
ZONE_SURE_FULL_M = 0.58        # 实车框折算的前沿长度：半舱 0.40~0.53m，完整 0.64~0.80m
ZONE_SURE_CLIPPED_M = 0.38     # 单半舱仅 0.33m 宽：单侧被画面截断但可见跨度已超此值时，必为完整安全区而非半舱
HALF_MIN_SPAN_M = 0.28         # 前沿比这更短的只是碎片，连半个舱（0.33m）都不到，不用来确认入舱
BLACK_MAX_WIDTH_RATIO = 3.0    # 黑块宽度与单块宽度之比：实车真黑块 <=1.4，场外背景误检 >=5.7

# 大堆判据：把连通区域按颜色拆开，用面积折算“相当于几块”，与 YOLO 框数无关。
# 橙块是 2:1 长方体，横放时按 2 倍单块面积折算，避免把 1~2 块零散橙块当成大堆。
PILE_MIN_BLOCKS = 2.7          # 折算块数下限：1~2 块不撞，3 块及以上才撞（需实车复核）
PILE_FRAGMENT_FRAC = 0.35      # 小于单块面积此比例的碎片按面积折算，不算整块
PILE_DARK_MAX_BLOCKS = 0.4     # 黑色区域可能是阴影，最多只折算这么多

# Low-cam pocket capture thresholds (gray plow, U7=160 deg)
GRAB_OPEN_CY_MIN = 260
GRAB_OPEN_Y2_MIN = 360


@dataclass(frozen=True)
class VisionFrame:
    """Processed detections and optional CV pile blobs for one frame."""

    frame_id: int
    frame_t: float
    low_cam: bool
    dets: list[dict]
    cv_blobs: list[dict]
    stage1_cluster: dict | None


def bbox_center(box: Mapping[str, Any]) -> tuple[float, float]:
    return (
        0.5 * (float(box["x1"]) + float(box["x2"])),
        0.5 * (float(box["y1"]) + float(box["y2"])),
    )


def bbox_center_distance(a: Mapping[str, Any], b: Mapping[str, Any]) -> float:
    ax, ay = bbox_center(a)
    bx, by = bbox_center(b)
    return math.hypot(ax - bx, ay - by)


def bbox_iou(a: Mapping[str, Any], b: Mapping[str, Any]) -> float:
    x1 = max(float(a["x1"]), float(b["x1"]))
    y1 = max(float(a["y1"]), float(b["y1"]))
    x2 = min(float(a["x2"]), float(b["x2"]))
    y2 = min(float(a["y2"]), float(b["y2"]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, float(a["x2"]) - float(a["x1"])) * max(0.0, float(a["y2"]) - float(a["y1"]))
    area_b = max(0.0, float(b["x2"]) - float(b["x1"])) * max(0.0, float(b["y2"]) - float(b["y1"]))
    denom = area_a + area_b - inter
    return (inter / denom) if denom > 0.0 else 0.0


def box_gap(a: Mapping[str, Any], b: Mapping[str, Any]) -> float:
    width = max(1.0, min(float(a["x2"]) - float(a["x1"]), float(b["x2"]) - float(b["x1"])))
    gx = max(float(a["x1"]), float(b["x1"])) - min(float(a["x2"]), float(b["x2"]))
    gy = max(float(a["y1"]), float(b["y1"])) - min(float(a["y2"]), float(b["y2"]))
    return max(gx, gy) / width


def point_in_polygon(cx: float, cy: float, poly: tuple[tuple[int, int], ...]) -> bool:
    """Ray-casting point-in-polygon check."""
    inside = False
    n = len(poly)
    x0, y0 = float(cx), float(cy)
    j = n - 1
    for i in range(n):
        xi, yi = float(poly[i][0]), float(poly[i][1])
        xj, yj = float(poly[j][0]), float(poly[j][1])
        if ((yi > y0) != (yj > y0)) and (
            x0 < (xj - xi) * (y0 - yi) / ((yj - yi) + 1e-12) + xi
        ):
            inside = not inside
        j = i
    return inside


def _in_first_green_envelope(det: Mapping[str, Any], *, closed: bool) -> bool:
    """Project the middle half of the block's footprint onto the tooth opening.

    Near the camera the footprint can fall below the drawn gray-frame polygon.
    Project it back onto the last ground row of the calibrated opening.
    """
    y2 = float(det["y2"])
    if y2 < (190.0 if closed else GRAB_OPEN_CY_MIN):
        return False
    x, _ = bbox_center(det)
    quarter_width = (float(det["x2"]) - float(det["x1"])) * 0.25
    ground_y = min(y2 - 10.0, GRAY_POCKET_BOTTOM_Y - 1.0)
    ground_x = min(GRAY_TOOTH_RIGHT, max(GRAY_TOOTH_LEFT, x))
    if abs(x - ground_x) > quarter_width:
        return False
    return point_in_polygon(ground_x, ground_y, GRAY_CLOSED if closed else GRAY_OPEN) or (
        closed and y2 >= GRAB_OPEN_Y2_MIN and point_in_polygon(ground_x, ground_y, GRAY_OPEN)
    )


def in_closed_box(det: Mapping[str, Any], *, strict_first_green: bool = False) -> bool:
    """合框后物块是否在框里，含贴着框尖那一侧的。

    靠框尖的物块在画面上方，中心偏高，in_gray_pocket 会漏掉它，混装就查不出来；
    灰框轮廓是贴地的，所以再看物块底边是否落在轮廓内。
    """
    cid = int(det["cid"])
    core_conf = FIRST_GREEN_CORE_CONF if strict_first_green else TARGET_CORE_CASUALTY_CONF
    if cid == CID_CORE and float(det.get("score", 1.0)) < core_conf:
        return False
    if in_gray_pocket(det, closed=True, strict_first_green=strict_first_green):
        return True
    x, y2 = bbox_center(det)[0], float(det["y2"])
    return int(det["cid"]) in ITEM_CIDS and y2 >= 190.0 and point_in_polygon(x, y2 - 10.0, GRAY_CLOSED)


def in_gray_pocket(det: Mapping[str, Any], *, closed: bool, strict_first_green: bool = False) -> bool:
    """Check whether a low-cam (160 deg) YOLO detection lies inside the gray plow pocket.

    Blue hazards (cid=3) use an extra-wide safety envelope so they can NEVER enter the box.
    """
    cid = int(det["cid"])
    if cid not in ITEM_CIDS:
        return False
    core_conf = FIRST_GREEN_CORE_CONF if strict_first_green else TARGET_CORE_CASUALTY_CONF
    if cid == CID_CORE and float(det.get("score", 1.0)) < core_conf:
        return False
    if strict_first_green and _in_first_green_envelope(det, closed=closed):
        return cid != CID_HAZARD or float(det.get("score", 1.0)) >= 0.25
    x, y = bbox_center(det)
    if cid == CID_HAZARD:
        if float(det.get("score") or 1.0) < 0.25:
            return False
        if closed:
            # Closed gate: reject ANY hazard inside or pressing against the gate
            return point_in_polygon(x, y, GRAY_CLOSED) or (
                220.0 <= x <= 1110.0 and y >= 140.0 and int(det["y2"]) >= 240
            )
        # Open gate: abort early as soon as any blue hazard nears the gate opening
        return (
            point_in_polygon(x, y, GRAY_OPEN)
            and 180.0 <= x <= 1100.0
            and int(det["y2"]) >= 180
        )

    poly = GRAY_CLOSED if closed else GRAY_OPEN
    if not point_in_polygon(x, y, poly):
        return False
    if closed:
        if y < 220.0 or int(det["y2"]) < 300:
            return False
        if cid == CID_CORE:
            bw = int(det["x2"]) - int(det["x1"])
            bh = int(det["y2"]) - int(det["y1"])
            return 300.0 <= x <= 960.0 and bw >= 72 and bh >= 52
        return True
    # Open gray gate capture zone (strictly inside left/right teeth)
    if not (GRAY_TOOTH_LEFT <= x <= GRAY_TOOTH_RIGHT):
        return False
    return (
        340.0 <= x <= 940.0
        and y >= GRAB_OPEN_CY_MIN
        and int(det["y2"]) >= GRAB_OPEN_Y2_MIN
    )


def compute_home_zone_yaw(mcu_zone: int, alliance: str) -> float:
    """IMU absolute heading facing own safe zone.

    Field geometry:
      - Zones 1 & 2 start facing South (yaw=0 -> blue safe zone, yaw=180 -> red safe zone)
      - Zones 3 & 4 start facing North (yaw=0 -> red safe zone, yaw=180 -> blue safe zone)
    """
    is_red = alliance == "red"
    if int(mcu_zone) in (3, 4):
        return 0.0 if is_red else 180.0
    return 180.0 if is_red else 0.0


def expected_zone_cid_from_heading(
    mcu_zone: int,
    mcu_yaw_deg: float,
    mcu_state: str,
    max_half_angle_deg: float = 65.0,
) -> int | None:
    if mcu_state in ("WAIT_START", "UNKNOWN", "FAULT_STOP"):
        return None
    yaw = wrap_yaw_deg(mcu_yaw_deg)
    red_yaw = compute_home_zone_yaw(mcu_zone, "red")
    blue_yaw = compute_home_zone_yaw(mcu_zone, "blue")
    if abs(wrap_yaw_deg(yaw - red_yaw)) <= max_half_angle_deg:
        return CID_RED_ZONE
    if abs(wrap_yaw_deg(yaw - blue_yaw)) <= max_half_angle_deg:
        return CID_BLUE_ZONE
    return None


def _is_valid_div_x(x1: float, x2: float, div_x: float) -> bool:
    w = x2 - x1
    if w <= 1.0:
        return False
    return (x1 + DIV_X_MIN_FRAC * w) <= div_x <= (x1 + DIV_X_MAX_FRAC * w)


def estimate_zone_divider(
    hsv_roi: np.ndarray,
    x_offset: int,
    y_offset: int,
    zone_x1: int,
    zone_x2: int,
    zone_y1: int,
    zone_y2: int,
) -> tuple[int, int] | None:
    """Estimate black center divider strictly within horizontal [0.35, 0.65] of safe zone.

    Uses vertical column support of dark neutral pixels so floor shadows or outer edges
    cannot pull div_xy toward the left or right purple rim.
    """
    if hsv_roi.size == 0:
        return None
    rh, rw = hsv_roi.shape[:2]
    if rw < 4 or rh < 4:
        return None

    dark = (hsv_roi[:, :, 1] <= 120) & (hsv_roi[:, :, 2] <= 65)
    col_counts = dark.sum(axis=0)
    total_dark = int(col_counts.sum())
    peak = int(col_counts.max()) if col_counts.size else 0
    if total_dark < 12 or peak < max(3, int(round(0.22 * rh))):
        return None

    strong_cols = col_counts >= max(3.0, 0.55 * float(peak))
    ys, xs = np.nonzero(dark & strong_cols[np.newaxis, :])
    if xs.size == 0:
        return None
    div_x = x_offset + float(xs.mean())
    div_y = y_offset + float(ys.mean())
    if not _is_valid_div_x(float(zone_x1), float(zone_x2), div_x):
        return None
    if not (zone_y1 < div_y < zone_y2):
        return None
    return int(round(div_x)), int(round(div_y))


def safe_zone_bay_bounds(
    zone_box: Mapping[str, Any], carrying_cid: int = CID_ORDINARY
) -> tuple[float, float, float, bool]:
    """Return (bay_left, bay_right, div_x, used_fallback) for the target compartment.

    Field map rule (180-deg symmetric for both red & blue alliances when facing own zone):
      - Supplies (0=ordinary_supply green, 1=core_supply black) -> LEFT bay  [x1, div_x]
      - Casualty (2=casualty orange)                            -> RIGHT bay [div_x, x2]
    """
    x1 = float(zone_box["x1"])
    x2 = float(zone_box["x2"])
    div_xy = zone_box.get("div_xy")
    used_fallback = True
    div_x = 0.5 * (x1 + x2)
    if div_xy is not None and len(div_xy) >= 1:
        cand = float(div_xy[0])
        w = x2 - x1
        clipped_side = (x1 <= 8.0) != (x2 >= 1272.0)
        valid_div = (
            (x1 + 0.12 * w <= cand <= x2 - 0.12 * w and 8.0 < cand < 1272.0)
            if clipped_side and w > 1.0
            else _is_valid_div_x(x1, x2, cand)
        )
        if valid_div:
            div_x = cand
            used_fallback = False
    if int(carrying_cid) == CID_CASUALTY:
        return div_x, x2, div_x, used_fallback
    return x1, div_x, div_x, used_fallback


def compute_safe_zone_aim_x(
    zone_box: Mapping[str, Any], carrying_cid: int = CID_ORDINARY, *, frame_w: int = 1280
) -> float:
    """Aim at the center of the target bay: LEFT for supplies (0/1), RIGHT for casualty (2)."""
    x1 = float(zone_box["x1"])
    x2 = float(zone_box["x2"])
    w = max(1.0, x2 - x1)
    bay_left, bay_right, _, used_fallback = safe_zone_bay_bounds(zone_box, carrying_cid)
    if not used_fallback:
        return 0.5 * (bay_left + bay_right)
    # 只有目标舱一侧被画面切掉时，残缺框的几何中心会落在另一舱；
    # 此时朝被切的一侧瞄准，让车转到能看全目标舱为止。
    cut_left, cut_right = x1 <= 4.0, x2 >= float(frame_w - 4)
    casualty = int(carrying_cid) == CID_CASUALTY
    if cut_left != cut_right and cut_right == casualty:
        return (x1 + 0.95 * w) if casualty else (x1 + 0.05 * w)
    # Slightly away from 50% center divider when falling back to geometry
    return (x1 + 0.73 * w) if int(carrying_cid) == CID_CASUALTY else (x1 + 0.27 * w)


def zone_is_partial(
    zone: Mapping[str, Any], *, frame_w: int = 1280, off_axis_deg: float = 0.0
) -> bool:
    """框明显窄于完整安全区、又没有被画面左右边缘切掉，说明只框到了一部分。

    斜着看时完整安全区本来就显得窄，所以按 off_axis_deg 换算后再比较。
    """
    x1, x2, y2 = float(zone["x1"]), float(zone["x2"]), float(zone["y2"])
    if x1 <= 4.0 or x2 >= float(frame_w - 4) or y2 >= 700.0:
        return False
    return zone_front_line(zone, off_axis_deg, frame_w=frame_w).span < ZONE_SURE_FULL_M


def half_zone_sides(
    zone: Mapping[str, Any], off_axis_deg: float, *, frame_w: int = 1280
) -> dict[str, tuple[float, float]]:
    """不完整的框可能是哪一部分：返回 {"left"/"right"/"full": 该解释下安全区左外角的地面坐标}。

    框的一侧可能是外角，也可能是中隔板（另一半被挡住或没识别出来）。只看单帧分不清时返回多个解释；
    框足够长、只能是完整安全区时只返回 "full"。
    """
    line = zone_front_line(zone, off_axis_deg, frame_w=frame_w)
    along = (-line.sin_t, line.cos_t)
    cut_left, cut_right = float(zone["x1"]) <= 4.0, float(zone["x2"]) >= float(frame_w - 4)

    def shift(end: tuple[float, float], dist: float) -> tuple[float, float]:
        return end[0] - dist * along[0], end[1] - dist * along[1]

    half_w = 0.5 * ZONE_WIDTH_M
    if cut_left and cut_right:
        return {}
    if line.span >= ZONE_SURE_FULL_M:
        return {"full": line.left if not cut_left else shift(line.right, ZONE_WIDTH_M)}
    if cut_right:
        if line.span >= ZONE_SURE_CLIPPED_M:
            return {"full": line.left}
        return {"full": line.left, "right": shift(line.left, half_w)}
    if cut_left:
        if line.span >= ZONE_SURE_CLIPPED_M:
            return {"full": shift(line.right, ZONE_WIDTH_M)}
        return {"full": shift(line.right, ZONE_WIDTH_M), "left": shift(line.right, half_w)}
    return {"left": line.left, "right": shift(line.right, ZONE_WIDTH_M)}


def complete_half_zone(
    zone: Mapping[str, Any], side: str, off_axis_deg: float, *, frame_w: int = 1280
) -> dict:
    """把半舱补全成完整安全区；half 标明看到的是哪一半，visible_x 为真正看到的范围。"""
    line = zone_front_line(zone, off_axis_deg, frame_w=frame_w)
    end, sign = (line.left, 1.0) if side == "left" else (line.right, -1.0)

    def column(dist: float) -> int:
        fwd = max(0.08, end[0] - sign * dist * line.sin_t)
        lat = end[1] + sign * dist * line.cos_t
        return int(round(max(-6000.0, min(7280.0, 0.5 * frame_w + FOCAL_PX * lat / fwd))))

    out = dict(zone, half=side, visible_x=(float(zone["x1"]), float(zone["x2"])))
    out["x2" if side == "left" else "x1"] = column(ZONE_WIDTH_M)
    # 中隔板就是看得见的那一半的内侧边
    out["div_xy"] = (
        int(zone["x2"] if side == "left" else zone["x1"]),
        int(round(0.5 * (float(zone["y1"]) + float(zone["y2"])))),
    )
    if not _is_valid_div_x(float(out["x1"]), float(out["x2"]), float(out["div_xy"][0])):
        out["div_xy"] = None
    return out


def merge_zone_fragments(dets: list[dict], raw_frame: np.ndarray | None = None) -> list[dict]:
    """把同一安全区被中隔板或前方物块拆开的多个框合并成一个。

    只合并同色、深度相近、中间空隙不大，且合并后不超过一个安全区应有宽度的框。
    """
    out = [d for d in dets if int(d["cid"]) not in ZONE_CIDS]
    for cid in ZONE_CIDS:
        zones = sorted((dict(d) for d in dets if int(d["cid"]) == cid), key=lambda d: int(d["x1"]))
        merged = True
        while merged and len(zones) > 1:
            merged = False
            for i in range(len(zones)):
                for j in range(i + 1, len(zones)):
                    joined = _join_zone_pair(zones[i], zones[j], raw_frame)
                    if joined is not None:
                        zones = [z for k, z in enumerate(zones) if k not in (i, j)] + [joined]
                        merged = True
                        break
                if merged:
                    break
        out.extend(zones)
    return out


def _join_zone_pair(a: dict, b: dict, raw_frame: np.ndarray | None) -> dict | None:
    if int(a["x1"]) > int(b["x1"]):
        a, b = b, a
    x1, x2 = min(int(a["x1"]), int(b["x1"])), max(int(a["x2"]), int(b["x2"]))
    y1, y2 = min(int(a["y1"]), int(b["y1"])), max(int(a["y2"]), int(b["y2"]))
    depth = max(1.0, y2 - GROUND_HORIZON_Y)
    width, gap = float(x2 - x1), float(int(b["x1"]) - int(a["x2"]))
    if width > ZONE_MERGE_MAX_RATIO * depth or gap > 0.40 * width:
        return None
    # 斜着看时近端那一半的前沿更低，允许有差别，但差太多就不是同一个安全区
    if abs(int(a["y2"]) - int(b["y2"])) > 0.40 * depth:
        return None

    wide = max(a, b, key=lambda d: int(d["x2"]) - int(d["x1"]))
    out = dict(max(a, b, key=lambda d: float(d.get("score") or 0.0)))
    out.update(x1=x1, y1=y1, x2=x2, y2=y2, div_xy=None, source="merged")

    # 半个框里估出的“隔板”没有意义；只有本来就接近完整的框，隔板位置才保留
    div = wide.get("div_xy")
    if (
        div is not None
        and int(wide["x2"]) - int(wide["x1"]) >= 0.80 * width
        and _is_valid_div_x(float(x1), float(x2), float(div[0]))
    ):
        out["div_xy"] = tuple(div)
    if out["div_xy"] is None and raw_frame is not None:
        out["div_xy"] = _estimate_divider_in_box(raw_frame, x1, y1, x2, y2)
    if out["div_xy"] is None and gap >= 0.0:
        mid = 0.5 * (int(a["x2"]) + int(b["x1"]))
        if _is_valid_div_x(float(x1), float(x2), mid):
            out["div_xy"] = (int(round(mid)), int(round(0.5 * (y1 + y2))))
    return out


def _estimate_divider_in_box(
    raw_frame: np.ndarray, x1: int, y1: int, x2: int, y2: int
) -> tuple[int, int] | None:
    """在框中部 [0.35, 0.65] 的范围内寻找黑色中隔板。"""
    bw, bh = x2 - x1, y2 - y1
    ix1 = x1 + int(math.floor(bw * DIV_X_MIN_FRAC))
    ix2 = x1 + int(math.ceil(bw * DIV_X_MAX_FRAC))
    iy1 = y1 + int(bh * 0.25)
    iy2 = y1 + int(bh * 0.78)
    if ix2 <= ix1 or iy2 <= iy1:
        return None
    sub_hsv = cv2.cvtColor(raw_frame[iy1:iy2, ix1:ix2], cv2.COLOR_BGR2HSV)
    return estimate_zone_divider(sub_hsv, ix1, iy1, x1, x2, y1, y2)


def ground_point(x: float, y2: float, *, frame_w: int = 1280) -> tuple[float, float]:
    """图像接地点换算成相对相机的地面坐标（前方距离，右侧偏移），单位米。"""
    fwd = GROUND_K_M / max(1.0, float(y2) - GROUND_HORIZON_Y)
    return fwd, fwd * (float(x) - 0.5 * frame_w) / FOCAL_PX


@dataclass(frozen=True)
class ZoneFrontLine:
    """安全区前沿（紫边外沿）在地面上的直线；left/right 为看得见的左右端点。"""

    near: tuple[float, float]
    left: tuple[float, float]
    right: tuple[float, float]
    left_true: bool      # 端点确实是安全区的外角，而不是被画面或遮挡截断的位置
    right_true: bool
    sin_t: float
    cos_t: float
    span: float          # 左右端点之间沿前沿的长度
    div: tuple[float, float] | None = None   # 实测中隔板在前沿上的地面坐标（距左外角 0.5 * ZONE_WIDTH_M）

    def depth(self, pt: tuple[float, float]) -> float:
        """越过前沿的深度，负值表示还在紫边外。"""
        return (pt[0] - self.near[0]) * self.cos_t + (pt[1] - self.near[1]) * self.sin_t

    def from_left(self, pt: tuple[float, float]) -> float | None:
        """沿前沿到安全区左外角的距离；两端与中隔板都不可靠、或完整两端间距不足时返回 None。"""
        if self.left_true and self.right_true and self.span < ZONE_WIDTH_M - 0.08:
            return None
        for end, true, base in (
            (self.left, self.left_true, 0.0),
            (self.right, self.right_true, ZONE_WIDTH_M),
            (self.div, self.div is not None, 0.5 * ZONE_WIDTH_M),
        ):
            if true and end is not None:
                return base - (pt[0] - end[0]) * self.sin_t + (pt[1] - end[1]) * self.cos_t
        return None


def zone_front_line(zone: Mapping[str, Any], off_axis_deg: float, *, frame_w: int = 1280) -> ZoneFrontLine:
    """由安全区框和航向偏角（左正右负）还原前沿。

    框的下沿只对应看得见的部分里离车最近的那个角。半舱补全出来的一侧、以及画面外的部分都没有
    真正看到，不能当作近端，否则会把前沿算得太远，漏掉已经入舱的物块。
    """
    theta = math.radians(max(-60.0, min(60.0, float(off_axis_deg))))
    sin_t, cos_t = math.sin(theta), math.cos(theta)
    half = zone.get("half")
    vx1, vx2 = zone["visible_x"] if half is not None else (zone["x1"], zone["x2"])
    vx1, vx2 = max(0.0, float(vx1)), min(float(frame_w - 1), float(vx2))
    tan1, tan2 = (vx1 - 0.5 * frame_w) / FOCAL_PX, (vx2 - 0.5 * frame_w) / FOCAL_PX
    near_tan = tan1 if sin_t < 0.0 else tan2
    near_seen = vx1 > 4.0 if sin_t < 0.0 else vx2 < float(frame_w - 4)
    near = ground_point(vx1 if sin_t < 0.0 else vx2, float(zone["y2"]), frame_w=frame_w)
    # 斜得厉害时，近端一侧的竖边其实是后角；安全区深度已知，由后角推回前角
    side = -1.0 if sin_t < 0.0 else 1.0
    from_back = near_seen and side * near_tan < side * sin_t / cos_t
    if from_back:
        near = near[0], near_tan * (near[0] + ZONE_DEPTH_M * cos_t) - ZONE_DEPTH_M * sin_t

    def at(tan_x: float) -> tuple[float, float]:
        run = (tan_x * near[0] - near[1]) / max(0.05, cos_t + tan_x * sin_t)
        return near[0] - run * sin_t, near[1] + run * cos_t

    left = near if from_back and sin_t < 0.0 else at(tan1)
    right = near if from_back and sin_t > 0.0 else at(tan2)
    _, _, div_x, used_fb = safe_zone_bay_bounds(zone, CID_ORDINARY)
    div_pt = at((div_x - 0.5 * frame_w) / FOCAL_PX) if not used_fb and 8.0 < div_x < float(frame_w - 8) else None
    return ZoneFrontLine(
        near, left, right,
        left_true=vx1 > 4.0 and half != "right",
        right_true=vx2 < float(frame_w - 4) and half != "left",
        sin_t=sin_t, cos_t=cos_t, span=math.hypot(right[0] - left[0], right[1] - left[1]),
        div=div_pt,
    )


def zone_rim_y_at(zone: Mapping[str, Any], x: float, off_axis_deg: float, *, frame_w: int = 1280) -> float:
    """安全区前沿在图像第 x 列的纵坐标；斜着看时远端的前沿比框下沿更高。"""
    line = zone_front_line(zone, off_axis_deg, frame_w=frame_w)
    tan_x = (float(x) - 0.5 * frame_w) / FOCAL_PX
    run = (tan_x * line.near[0] - line.near[1]) / max(0.05, line.cos_t + tan_x * line.sin_t)
    return GROUND_HORIZON_Y + GROUND_K_M / max(0.05, line.near[0] - run * line.sin_t)


def item_in_target_bay(
    dets: list[dict],
    home_cid: int,
    carrying_cid: int,
    *,
    frame_w: int = 1280,
    off_axis_deg: float = 0.0,
) -> bool:
    """Trustworthy verification that the delivered item sits inside the correct safe-zone bay.

    - Uses measured `div_xy` when strictly within [0.35, 0.65] of safe-zone width.
    - When `div_xy` is momentarily lost, falls back to geometric center (x1 + x2) / 2 ONLY if
      the safe zone is uncropped on both horizontal edges and has valid aspect ratio (w >= 1.5*h).
    - Supplies (0/1) must land in LEFT bay; casualty (2) must land in RIGHT bay.
    - Rejects if a hazard (3) is also inside the same bay.
    """
    zones = [d for d in dets if int(d["cid"]) == int(home_cid)]
    if not zones:
        return False
    z = max(zones, key=lambda d: int(d["x2"]) - int(d["x1"]))
    x1, y1, x2, y2 = float(z["x1"]), float(z["y1"]), float(z["x2"]), float(z["y2"])
    w, h = x2 - x1, y2 - y1
    if w < 120.0 or h < 45.0 or y1 >= 640.0:
        return False

    line = zone_front_line(z, off_axis_deg, frame_w=frame_w)
    cut_left, cut_right = x1 <= 4.0, x2 >= float(frame_w - 4)
    clipped_full = (cut_left != cut_right) and line.span >= ZONE_SURE_CLIPPED_M

    if z.get("half_sure") is False or (
        z.get("half") is not None and line.span < HALF_MIN_SPAN_M
    ):
        return False
    if (
        z.get("half") is None
        and not z.get("full_sure")
        and not clipped_full
        and line.span < ZONE_SURE_FULL_M
    ):
        return False    # 只看到一部分又分不清是哪一部分，不能确认

    bay_left, bay_right, _, used_fallback = safe_zone_bay_bounds(z, carrying_cid)
    casualty = int(carrying_cid) == CID_CASUALTY
    target_outer_unclipped = (not cut_right) if casualty else (not cut_left)
    near_corner_unclipped = (not cut_left) if off_axis_deg < 0.0 else (not cut_right)
    if used_fallback:
        # 无实测中隔板时，目标舱外角必须可见。近角被裁切时还要实见接近整个前沿的宽度。
        valid_clipped_fb = (
            clipped_full
            and target_outer_unclipped
            and (near_corner_unclipped or line.span >= ZONE_SURE_FULL_M)
            and y2 < 680.0
            and abs(off_axis_deg) <= 20.0
        )
        if not valid_clipped_fb:
            if cut_left or cut_right or w < 1.50 * h:
                return False
    else:
        div_xy = z.get("div_xy")
        if div_xy is not None and len(div_xy) >= 2:
            if not (y1 < float(div_xy[1]) < y2):
                return False

    if used_fallback and not clipped_full and (bay_left <= 4.0 or bay_right >= float(frame_w - 4)):
        return False
    if not used_fallback and line.div is None and (bay_left <= 4.0 or bay_right >= float(frame_w - 4)):
        return False

    if z.get("half") is not None:
        # 半个舱：物块必须落在真正看到的那一半里，被挡住的一半只是推算，不能用来确认
        vis_left, vis_right = z["visible_x"]
        bay_left, bay_right = max(bay_left, float(vis_left)), min(bay_right, float(vis_right))
        if bay_right - bay_left < 0.25 * w:
            return False

    def lateral_ok(d: Mapping[str, Any], margin_x: float) -> bool:
        left_ok = float(d["x1"]) > 16.0 if (bay_left <= 4.0 and line.div is not None) else (bay_left + margin_x < float(d["x1"]))
        right_ok = float(d["x2"]) < float(frame_w - 16) if (bay_right >= float(frame_w - 4) and line.div is not None) else (float(d["x2"]) < bay_right - margin_x)
        return left_ok and right_ok

    # 目标舱里有蓝块时一律不确认
    for d in dets:
        if int(d["cid"]) == CID_HAZARD and float(d.get("score") or 0.0) >= 0.40:
            hx, _ = bbox_center(d)
            if bay_left <= hx <= bay_right and y1 <= float(d["y2"]) <= y2:
                return False

    oblique = abs(off_axis_deg) >= OBLIQUE_CHECK_DEG or (used_fallback and clipped_full) or bay_left <= 4.0 or bay_right >= float(frame_w - 4)
    for d in dets:
        if int(d["cid"]) != int(carrying_cid) or float(d.get("score") or 0.0) < 0.38:
            continue
        if float(d["x1"]) <= 12.0 or float(d["x2"]) >= float(frame_w - 12):
            continue
        if zone_rim_y_at(z, bbox_center(d)[0], off_axis_deg, frame_w=frame_w) >= 712.0:
            continue
        # 斜看或单侧截断时外接矩形比例不可靠，强制走地面米制坐标判断左右
        if not oblique and not lateral_ok(d, 0.05 * w):
            continue
        if y1 + 0.08 * h < float(d["y2"]) and _inside_bay_on_ground(
            z, d, carrying_cid, off_axis_deg, frame_w=frame_w, require_along=oblique
        ):
            return True
    return False


def _inside_bay_on_ground(
    zone: Mapping[str, Any],
    item: Mapping[str, Any],
    cid: int,
    off_axis_deg: float,
    *,
    frame_w: int = 1280,
    require_along: bool = False,
) -> bool:
    """在地面坐标里复核物块是否越过围栏、落在目标舱内。"""
    if abs(off_axis_deg) > OBLIQUE_MAX_DEG:
        return False
    line = zone_front_line(zone, off_axis_deg, frame_w=frame_w)
    if line.near[0] > CONFIRM_MAX_M:
        return False
    pt = ground_point(bbox_center(item)[0], float(item["y2"]), frame_w=frame_w)
    depth = line.depth(pt)
    rim_range = pt[0] - depth + RIM_WIDTH_M
    if cid == CID_ORDINARY:
        hidden = RIM_HIDE_FRAC * max(0.0, rim_range - RIM_HIDE_REF_M)
    else:
        hidden = RIM_HIDE_OTHER_FRAC * max(0.0, rim_range)
    if depth <= RIM_WIDTH_M + RIM_CLEAR_M + hidden:
        return False
    if depth > ZONE_DEPTH_M:
        return False
    if cid == CID_ORDINARY:
        # When the box looks like one face of a cube, its scale can reject a falsely high bottom edge.
        width = float(item["x2"]) - float(item["x1"])
        scale = width * pt[0] / (GREEN_FACE_M * FOCAL_PX)
        if 0.90 <= scale <= 1.10:
            center_from_width = (pt[0] / scale, pt[1] / scale)
            if line.depth(center_from_width) <= RIM_WIDTH_M + RIM_CLEAR_M + 0.30 * GREEN_FACE_M:
                return False
    along = line.from_left(pt)
    if along is None:
        return not require_along and abs(off_axis_deg) < OBLIQUE_CHECK_DEG
    # 整块都要离开侧边围栏和中隔板
    casualty = int(cid) == CID_CASUALTY
    if casualty:
        along = ZONE_WIDTH_M - along
    extra = TILT_CLEAR_M if abs(off_axis_deg) > TILT_CHECK_DEG else 0.0
    divider_extra = extra
    if line.div is not None:
        div_x = float(zone["div_xy"][0])
        gap = float(item["x1"]) - div_x if casualty else div_x - float(item["x2"])
        if gap <= 0.0:
            return False
        if cid == CID_ORDINARY and gap * pt[0] / FOCAL_PX >= TILT_CLEAR_M + RIM_CLEAR_M:
            divider_extra = 0.0
    return SIDE_CLEAR_M + extra < along < 0.5 * ZONE_WIDTH_M - DIVIDER_CLEAR_M - divider_extra


def obstacle_intersects_corridor(
    target: Mapping[str, Any],
    obstacle: Mapping[str, Any],
    *,
    frame_w: int = 1280,
    frame_h: int = 720,
    entry_half_w: int = 135,
    target_margin_px: int = 55,
    rear_pad_px: float | None = None,
) -> bool:
    """Ground-contact intersection test between obstacle box and forward push trapezoid."""
    ox1, oy1 = float(obstacle["x1"]), float(obstacle["y1"])
    ox2, oy2 = float(obstacle["x2"]), float(obstacle["y2"])
    if ox2 < ox1 or oy2 < oy1:
        return False

    target_h = max(1.0, float(target["y2"]) - float(target["y1"]))
    pad = min(20.0, max(10.0, 0.25 * target_h)) if rear_pad_px is None else float(rear_pad_px)
    y_top = max(0.0, min(float(frame_h), float(target["y2"]) - pad))
    y_bot = float(frame_h)
    if oy2 < y_top or oy1 > y_bot:
        return False

    tx_left = max(0.0, min(float(frame_w), float(target["x1"]) - float(target_margin_px)))
    tx_right = max(0.0, min(float(frame_w), float(target["x2"]) + float(target_margin_px)))
    cx_mid = 0.5 * float(frame_w)
    bx_left = max(0.0, min(float(frame_w), cx_mid - float(entry_half_w)))
    bx_right = max(0.0, min(float(frame_w), cx_mid + float(entry_half_w)))

    cy1 = max(oy1, y_top)
    cy2 = min(oy2, y_bot)
    if cy2 < cy1:
        return False

    def edges_at(y: float) -> tuple[float, float]:
        if y_bot <= y_top:
            return tx_left, tx_right
        t = (y - y_top) / (y_bot - y_top)
        return tx_left + t * (bx_left - tx_left), tx_right + t * (bx_right - tx_right)

    left_top, right_top = edges_at(cy1)
    left_bottom, right_bottom = edges_at(cy2)
    start, end = 0.0, 1.0
    for top_gap, bottom_gap in (
        (ox2 - left_top, ox2 - left_bottom),
        (right_top - ox1, right_bottom - ox1),
    ):
        if top_gap < 0.0 and bottom_gap < 0.0:
            return False
        if top_gap < 0.0:
            start = max(start, -top_gap / (bottom_gap - top_gap))
        elif bottom_gap < 0.0:
            end = min(end, top_gap / (top_gap - bottom_gap))
    return start <= end


def dedup_same_class_items(
    dets: list[dict], *, iou_thr: float = 0.45, contain_thr: float = 0.72
) -> list[dict]:
    """Suppress overlapping same-class duplicates (never suppresses cid=3 hazards)."""
    zones = [d for d in dets if int(d["cid"]) not in ITEM_CIDS]
    items = [d for d in dets if int(d["cid"]) in ITEM_CIDS]
    items_sorted = sorted(
        items,
        key=lambda d: (
            float(d.get("score", 0.0)),
            (int(d["x2"]) - int(d["x1"])) * (int(d["y2"]) - int(d["y1"])),
        ),
        reverse=True,
    )
    kept: list[dict] = []
    for cand in items_sorted:
        if int(cand["cid"]) == CID_HAZARD:
            kept.append(cand)
            continue
        c_area = max(1, (int(cand["x2"]) - int(cand["x1"])) * (int(cand["y2"]) - int(cand["y1"])))
        suppressed = False
        for k in kept:
            if int(k["cid"]) != int(cand["cid"]):
                continue
            if bbox_iou(cand, k) >= iou_thr:
                suppressed = True
                break
            ix1 = max(int(cand["x1"]), int(k["x1"]))
            iy1 = max(int(cand["y1"]), int(k["y1"]))
            ix2 = min(int(cand["x2"]), int(k["x2"]))
            iy2 = min(int(cand["y2"]), int(k["y2"]))
            inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            k_area = max(1, (int(k["x2"]) - int(k["x1"])) * (int(k["y2"]) - int(k["y1"])))
            if inter / float(min(c_area, k_area)) >= contain_thr:
                suppressed = True
                break
        if not suppressed:
            kept.append(cand)
    return kept + zones


def dedup_cross_class_zones(dets: list[dict], iou_thr: float = 0.35) -> list[dict]:
    """Suppress overlapping red/blue safe-zone duplicates, preserving valid div_xy."""
    non_zones = [d for d in dets if int(d["cid"]) not in ZONE_CIDS]
    zones = [d for d in dets if int(d["cid"]) in ZONE_CIDS]
    zones_sorted = sorted(
        zones,
        key=lambda d: (1 if d.get("source") == "geo" else 0, float(d.get("score", 0.0))),
        reverse=True,
    )
    kept: list[dict] = []
    for z in zones_sorted:
        dup_of = None
        for k in kept:
            if bbox_iou(z, k) >= iou_thr:
                dup_of = k
                break
        if dup_of is not None:
            if dup_of.get("div_xy") is None and z.get("div_xy") is not None:
                dup_of["div_xy"] = z["div_xy"]
            continue
        kept.append(z)
    return non_zones + kept


def _zone_color_metrics(raw_frame: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> dict[str, float]:
    """Compute true-red, blue, purple-rim, magenta, and white-floor ratios for a candidate zone."""
    roi = raw_frame[y1:y2, x1:x2]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    full_area = float(max(1, H.size))

    purp_full = float(np.count_nonzero((H >= 118) & (H <= 152) & (S >= 45) & (V >= 35))) / full_area

    bh, bw = roi.shape[:2]
    px = max(1, int(bw * 0.10))
    py = max(1, int(bh * 0.16))
    core = hsv[py : max(py + 1, bh - py), px : max(px + 1, bw - px)]
    cH, cS, cV = core[:, :, 0], core[:, :, 1], core[:, :, 2]
    core_area = float(max(1, cH.size))

    # Strict true red (H<=7 or H>=173) excludes pink/magenta departure zones (H~150..172)
    core_red = float(np.count_nonzero(((cH <= 7) | (cH >= 173)) & (cS >= 80) & (cV >= 45))) / core_area
    core_blue = float(np.count_nonzero((cH >= 90) & (cH <= 112) & (cS >= 55) & (cV >= 50))) / core_area
    core_mag = float(np.count_nonzero((cH >= 152) & (cH <= 172) & (cS >= 45) & (cV >= 45))) / core_area
    core_white = float(np.count_nonzero((cS <= 45) & (cV >= 150))) / core_area

    return {
        "purp_full": purp_full,
        "core_red": core_red,
        "core_blue": core_blue,
        "core_mag": core_mag,
        "core_white": core_white,
    }


def is_valid_safe_zone(raw_frame: np.ndarray, det: dict) -> bool:
    """Reject departure zones (white interior / pink-magenta border) and red floor lines."""
    cid = int(det["cid"])
    if cid not in ZONE_CIDS:
        return True
    fh, fw = raw_frame.shape[:2]
    x1 = max(0, min(fw - 1, int(det["x1"])))
    y1 = max(0, min(fh - 1, int(det["y1"])))
    x2 = max(0, min(fw, int(det["x2"])))
    y2 = max(0, min(fh, int(det["y2"])))
    bw, bh = x2 - x1, y2 - y1
    if bw < 24 or bh < 12:
        return False

    m = _zone_color_metrics(raw_frame, x1, y1, x2, y2)
    far = y2 < 270
    if cid == CID_RED_ZONE:
        # Departure zone on mat has white floor interior (>42% white) and ~0% true red
        if m["core_white"] > 0.42 and m["core_red"] < 0.14:
            return False
        # Solid pink/magenta departure zone has magenta dominating true red
        if m["core_mag"] > m["core_red"] * 1.15 and m["core_red"] < 0.14:
            return False
        min_red = 0.015 if far else 0.055
        if m["core_red"] < min_red:
            return False
        # Must show either raised purple rim or strong zoomed-in solid red interior
        if m["purp_full"] < 0.05 and m["core_red"] < 0.25:
            return False
        return True

    # CID_BLUE_ZONE
    if m["core_white"] > 0.45 and m["core_blue"] < 0.14:
        return False
    min_blue = 0.015 if far else 0.055
    if m["core_blue"] < min_blue:
        return False
    if m["purp_full"] < 0.05 and m["core_blue"] < 0.25:
        return False
    return True


def reclassify_zone_by_color(
    raw_frame: np.ndarray,
    det: dict,
    *,
    expected_cid: int | None = None,
) -> dict | None:
    """Validate red/blue safe-zone class via strict interior HSV ratios & estimate constrained div_xy.

    Returns None if the candidate fails departure-zone / floor-line rejection.
    """
    if int(det["cid"]) not in ZONE_CIDS:
        return det
    fh, fw = raw_frame.shape[:2]
    x1 = max(0, min(fw - 1, int(det["x1"])))
    y1 = max(0, min(fh - 1, int(det["y1"])))
    x2 = max(0, min(fw, int(det["x2"])))
    y2 = max(0, min(fh, int(det["y2"])))
    bw, bh = x2 - x1, y2 - y1
    if bw < 24 or bh < 12:
        return None

    m = _zone_color_metrics(raw_frame, x1, y1, x2, y2)
    rr = m["core_red"]
    br = m["core_blue"]

    out = dict(det)
    if br >= 0.015 and br > rr * 1.5:
        out["cid"] = CID_BLUE_ZONE
    elif rr >= 0.015 and rr > br * 1.5:
        out["cid"] = CID_RED_ZONE

    if expected_cid == CID_RED_ZONE and rr >= 0.015 and not (br >= 0.08 and br > rr * 3.0):
        out["cid"] = CID_RED_ZONE
    elif expected_cid == CID_BLUE_ZONE and br >= 0.015 and not (rr >= 0.08 and rr > br * 3.0):
        out["cid"] = CID_BLUE_ZONE

    if not is_valid_safe_zone(raw_frame, out):
        return None

    # Validate or re-estimate div_xy strictly inside [0.35, 0.65] horizontal window
    existing_div = out.get("div_xy")
    if existing_div is not None:
        if len(existing_div) < 2 or not _is_valid_div_x(float(x1), float(x2), float(existing_div[0])):
            out["div_xy"] = None

    if out.get("div_xy") is None:
        out["div_xy"] = _estimate_divider_in_box(raw_frame, x1, y1, x2, y2)
    return out


def detect_safe_zones_geo(frame: np.ndarray) -> list[dict]:
    """Fast (~2ms) gray-plow purple-rim + red/blue interior safe-zone detector on 320x180."""
    fh, fw = frame.shape[:2]
    sw, sh = 320, 180
    sx, sy = fw / float(sw), fh / float(sh)
    small = cv2.resize(frame, (sw, sh), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)

    horizon = int(sh * 0.18)
    plow_mask = np.zeros((sh, sw), dtype=np.uint8)
    pts = np.rint(np.array(GRAY_HIGH_MASK, dtype=np.float64) / (sx, sy)).astype(np.int32)
    cv2.fillConvexPoly(plow_mask, pts, 255)

    # Tighten purple Hue upper bound to 152 so pink/magenta departure zones (H~153..172) are excluded
    purple = cv2.inRange(hsv, (118, 45, 35), (152, 255, 255))
    purple[:horizon, :] = 0
    purple[plow_mask > 0] = 0
    closed = cv2.morphologyEx(
        purple, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 5))
    )
    closed = cv2.dilate(closed, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)), iterations=1)

    # Strict true-red Hue [0..6] U [173..180] prevents magenta departure zones from matching red
    red1 = cv2.inRange(hsv, (0, 80, 45), (6, 255, 255))
    red2 = cv2.inRange(hsv, (173, 80, 45), (180, 255, 255))
    red_m = cv2.bitwise_or(red1, red2)
    red_m[plow_mask > 0] = 0
    blue_m = cv2.inRange(hsv, (92, 60, 55), (110, 255, 255))
    blue_m[plow_mask > 0] = 0

    cnts, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out: list[dict] = []
    for cnt in cnts:
        x, y, bw, bh = cv2.boundingRect(cnt)
        if bw < 28 or bh < 14 or bw * bh < 420:
            continue
        row_support = np.count_nonzero(purple[y : y + bh, x : x + bw], axis=1)
        supported_y = np.flatnonzero(row_support >= max(4.0, 0.08 * bw))
        if len(supported_y) < 2:
            continue
        y += int(supported_y[0])
        bh = int(supported_y[-1] - supported_y[0] + 1)
        col_support = np.count_nonzero(purple[y : y + bh, x : x + bw], axis=0)
        supported_x = np.flatnonzero(col_support >= max(3.0, 0.08 * bh))
        if len(supported_x) < 2:
            continue
        x += int(supported_x[0])
        bw = int(supported_x[-1] - supported_x[0] + 1)
        if (bw * sx) / max(bh * sy, 1.0) < 1.55:
            continue

        area = float(bw * bh)
        p_ratio = float(np.count_nonzero(purple[y : y + bh, x : x + bw])) / area
        if p_ratio < 0.08:
            continue
        r_ratio = float(np.count_nonzero(red_m[y : y + bh, x : x + bw])) / area
        b_ratio = float(np.count_nonzero(blue_m[y : y + bh, x : x + bw])) / area
        cid = None
        if r_ratio > 0.055 and r_ratio > b_ratio * 1.35:
            cid = CID_RED_ZONE
        elif b_ratio > 0.055 and b_ratio > r_ratio * 1.35:
            cid = CID_BLUE_ZONE
        if cid is None:
            continue

        zx1, zy1 = int(round(x * sx)), int(round(y * sy))
        zx2, zy2 = int(round((x + bw) * sx)), int(round((y + bh) * sy))

        cand = {
            "cid": cid,
            "x1": zx1,
            "y1": zy1,
            "x2": zx2,
            "y2": zy2,
            "score": 0.90,
            "source": "geo",
            "div_xy": None,
        }
        if not is_valid_safe_zone(frame, cand):
            continue

        # Estimate divider on full-res interior strictly within [0.35, 0.65] of width
        cand["div_xy"] = _estimate_divider_in_box(frame, zx1, zy1, zx2, zy2)
        out.append(cand)
    return out


def _count_blocks_by_area(
    mask: np.ndarray, *, px_area: float, sx: float, single_w: float, long_blocks: bool = False
) -> float:
    """按连通区域面积折算块数；long_blocks=True 时横放的 2:1 橙块按两倍单块面积折算。"""
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    single_area = single_w * single_w
    total = 0.0
    for i in range(1, n):
        area = float(stats[i, cv2.CC_STAT_AREA]) * px_area
        width = float(stats[i, cv2.CC_STAT_WIDTH]) * sx
        unit = 2.0 * single_area if long_blocks and width >= 1.5 * single_w else single_area
        blocks = area / unit
        total += 1.0 if PILE_FRAGMENT_FRAC <= blocks < 1.0 else blocks
    return total


def detect_pile_blobs_cv(
    raw_frame: np.ndarray,
    dets: list[dict],
    *,
    plow_closed: bool = False,
) -> list[dict]:
    """Pure OpenCV connected-region big-pile detector on 320x180 (NO YOLO box counting).

    Decides whether a mass is a multi-block pile strictly from its visual footprint on the
    white arena floor (green + orange + blue + dark core blocks), normalized by perspective
    depth `y2`. Never lets YOLO box merging suppress a real 4~6 block pile, and never lets
    2 isolated/loose blocks trigger a full-power ram.
    """
    if raw_frame is None or raw_frame.size == 0:
        return []
    fh, fw = raw_frame.shape[:2]
    sw, sh = 320, 180
    sx, sy = fw / float(sw), fh / float(sh)
    small = cv2.resize(raw_frame, (sw, sh), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    roi = np.zeros((sh, sw), dtype=np.uint8)
    y_horizon = max(0, min(sh, int(round(176.0 / sy))))
    roi[y_horizon:, :] = 255

    if plow_closed:
        plow_pts = np.array(
            [[int(sw * 0.22), sh], [int(sw * 0.50), int(sh * 0.72)], [int(sw * 0.78), sh]],
            dtype=np.int32,
        )
    else:
        plow_pts = np.rint(np.array(GRAY_HIGH_MASK, dtype=np.float64) / (sx, sy)).astype(np.int32)
    cv2.fillConvexPoly(roi, plow_pts, 0)

    purple_rim = ((H >= 118) & (H <= 155) & (S >= 45) & (V >= 35)).astype(np.uint8) * 255
    purple_rim = cv2.dilate(purple_rim, np.ones((5, 7), dtype=np.uint8))
    roi[purple_rim > 0] = 0

    for d in dets:
        if int(d["cid"]) in ZONE_CIDS:
            zx1 = max(0, int(math.floor((float(d["x1"]) - 42.0) / sx)))
            zy1 = max(0, int(math.floor((float(d["y1"]) - 28.0) / sy)))
            zx2 = min(sw, int(math.ceil((float(d["x2"]) + 42.0) / sx)))
            zy2 = min(sh, int(math.ceil((float(d["y2"]) + 28.0) / sy)))
            if zx2 > zx1 and zy2 > zy1:
                roi[zy1:zy2, zx1:zx2] = 0

    green_m = (H >= 36) & (H <= 88) & (S >= 75) & (V >= 55)
    orange_m = (H >= 4) & (H <= 22) & (S >= 105) & (V >= 75)
    blue_m = (H >= 85) & (H <= 122) & (S >= 75) & (V >= 60)
    dark_m = (S <= 110) & (V <= 55)

    k_open = np.ones((3, 3), dtype=np.uint8)
    green_clean = cv2.morphologyEx((green_m & (roi > 0)).astype(np.uint8) * 255, cv2.MORPH_OPEN, k_open)
    orange_clean = cv2.morphologyEx((orange_m & (roi > 0)).astype(np.uint8) * 255, cv2.MORPH_OPEN, k_open)
    supply_clean = cv2.bitwise_or(green_clean, orange_clean)
    blue_clean = cv2.morphologyEx((blue_m & (roi > 0)).astype(np.uint8) * 255, cv2.MORPH_OPEN, k_open)
    # Include dark core blocks only when adjacent to colored blocks (avoids floor text/lines)
    color_fg = cv2.bitwise_or(supply_clean, blue_clean)
    color_halo = cv2.dilate(color_fg, np.ones((7, 7), dtype=np.uint8))
    dark_clean = cv2.morphologyEx(
        ((dark_m & (roi > 0) & (color_halo > 0))).astype(np.uint8) * 255, cv2.MORPH_OPEN, k_open
    )

    fg = cv2.bitwise_or(color_fg, dark_clean)
    grouped = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 7)))
    cnts, _ = cv2.findContours(grouped, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    yolo_supplies = [
        d
        for d in dets
        if int(d["cid"]) in (CID_ORDINARY, CID_CORE, CID_CASUALTY)
        and int(d["y2"]) >= 200
        and (d.get("score") is None or float(d["score"]) >= 0.28)
    ]

    blobs: list[dict] = []
    for cnt in cnts:
        x, y, bw_s, bh_s = cv2.boundingRect(cnt)
        x1, y1 = int(round(x * sx)), int(round(y * sy))
        x2, y2 = int(round((x + bw_s) * sx)), int(round((y + bh_s) * sy))
        bw, bh = x2 - x1, y2 - y1
        # Ignore tiny fragments, single close bumper blocks (y1 >= 520), and giant off-arena room floor blobs (bw >= 900)
        if bw < 90 or bw >= 900 or bh < 35 or y2 < 245 or y1 >= 520:
            continue
        # Require at least 1 real YOLO supply/casualty box overlapping the blob (NOT counting boxes —
        # purely guarantees we are looking at actual blocks rather than lab floor/furniture outside the mat!)
        has_yolo_anchor = any(
            int(d["x2"]) >= x1 - 24
            and int(d["x1"]) <= x2 + 24
            and int(d["y2"]) >= y1 - 24
            and int(d["y1"]) <= y2 + 24
            for d in yolo_supplies
        )
        if not has_yolo_anchor:
            continue

        c_mask = np.zeros((bh_s, bw_s), dtype=np.uint8)
        cv2.drawContours(c_mask, [cnt - [x, y]], -1, 255, -1)
        sub_sup = (supply_clean[y : y + bh_s, x : x + bw_s] > 0) & (c_mask > 0)
        sub_grn = (green_clean[y : y + bh_s, x : x + bw_s] > 0) & (c_mask > 0)
        sub_org = (orange_clean[y : y + bh_s, x : x + bw_s] > 0) & (c_mask > 0)
        sub_blu = (blue_clean[y : y + bh_s, x : x + bw_s] > 0) & (c_mask > 0)
        sub_drk = (dark_clean[y : y + bh_s, x : x + bw_s] > 0) & (c_mask > 0)

        sup_px = int(np.count_nonzero(sub_sup))
        drk_px = int(np.count_nonzero(sub_drk))
        blu_px = int(np.count_nonzero(sub_blu))
        tot_px = sup_px + drk_px + blu_px
        if tot_px <= 0 or sup_px <= 0:
            continue

        sup_area = float(sup_px) * sx * sy
        tot_area = float(tot_px) * sx * sy
        if tot_area >= 180000.0:
            continue
        bbox_area = float(bw * bh)
        grn_area = float(np.count_nonzero(sub_grn)) * sx * sy
        org_area = float(np.count_nonzero(sub_org)) * sx * sy
        mixed_colors = grn_area >= 1200.0 and org_area >= 1200.0
        # Reject tiny fragments or pure-blue hazard clusters (never ram pure blue!)
        if sup_area < 3600.0:
            continue
        sup_ratio = float(sup_px + drk_px) / float(tot_px)
        blue_ratio = float(blu_px) / float(tot_px)
        if sup_ratio < 0.50 or blue_ratio > 0.45:
            continue
        if (x1 <= 2 or x2 >= fw - 3) and bw < 160 and tot_area < 12000.0:
            continue

        # Perspective-normalized single-cube footprint at depth y2:
        # Pure OpenCV region check — catches all 3+ block piles (including green+black+blue)
        # while ignoring isolated single blocks and loose 2-block leftovers!
        single_w = max(68.0, 0.27 * (float(y2) - 120.0))
        single_area = single_w * single_w
        wide_pile = bw >= max(150.0, 2.15 * single_w) and tot_area >= max(9000.0, 1.75 * single_area)
        dense_pile = tot_area >= max(11000.0, 2.30 * single_area)
        packed_mixed = mixed_colors and bw >= max(145.0, 1.95 * single_w) and tot_area >= max(9000.0, 1.65 * single_area)
        if not (wide_pile or dense_pile or packed_mixed):
            continue
        area_kw = {"px_area": sx * sy, "sx": sx, "single_w": single_w}
        est_blocks = (
            _count_blocks_by_area(sub_grn, **area_kw)
            + _count_blocks_by_area(sub_org, long_blocks=True, **area_kw)
            + _count_blocks_by_area(sub_blu, **area_kw)
            + min(PILE_DARK_MAX_BLOCKS, _count_blocks_by_area(sub_drk, **area_kw))
        )
        if est_blocks < PILE_MIN_BLOCKS:
            continue

        fg_sub = sub_sup | sub_drk | sub_blu
        fg_ys, fg_xs = np.nonzero(fg_sub)
        cx = (float(x) + float(fg_xs.mean())) * sx
        cy = (float(y) + float(fg_ys.mean())) * sy
        blobs.append(
            {
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "cx": round(cx, 1),
                "cy": round(cy, 1),
                "bw": bw,
                "bh": bh,
                "area": int(round(tot_area)),
                "bbox_area": int(round(bbox_area)),
                "supply_area": int(round(sup_area)),
                "supply_ratio": round(sup_ratio, 3),
                "mixed_colors": bool(mixed_colors),
                "blue_ratio": round(blue_ratio, 3),
                "pile_score": round(tot_area / max(1.0, single_area), 2),
                "est_blocks": round(est_blocks, 2),
                "source": "cv_pile",
            }
        )
    blobs.sort(key=lambda b: (b["pile_score"], b["area"]), reverse=True)
    return blobs


def compute_stage1_cluster(dets: list[dict]) -> dict | None:
    """Compute Stage-1 approach target (w, y_bot, cx_err) from foreground center items."""
    zones = [d for d in dets if int(d["cid"]) in ZONE_CIDS]
    candidates: list[dict] = []
    for d in dets:
        if int(d["cid"]) not in (CID_ORDINARY, CID_CORE, CID_CASUALTY):
            continue
        cx, cy = bbox_center(d)
        near_zone = any(
            float(z["x1"]) - 60.0 <= cx <= float(z["x2"]) + 60.0
            and float(z["y1"]) - 40.0 <= cy <= float(z["y2"]) + 40.0
            for z in zones
        )
        if not near_zone:
            candidates.append(d)
    if not candidates:
        return None
    anchor = max(
        candidates,
        key=lambda d: (int(d["y2"]), -abs(bbox_center(d)[0] - 640.0)),
    )
    anchor_cx = bbox_center(anchor)[0]
    anchor_y2 = int(anchor["y2"])
    cluster = [
        d
        for d in candidates
        if int(d["y2"]) >= anchor_y2 - 110 and abs(bbox_center(d)[0] - anchor_cx) <= 360.0
    ] or [anchor]
    x0 = min(int(d["x1"]) for d in cluster)
    x1 = max(int(d["x2"]) for d in cluster)
    y1 = max(int(d["y2"]) for d in cluster)
    areas = [max(1, (int(d["x2"]) - int(d["x1"])) * (int(d["y2"]) - int(d["y1"]))) for d in cluster]
    cx = sum(bbox_center(d)[0] * a for d, a in zip(cluster, areas)) / float(sum(areas))
    return {"w": x1 - x0, "y_bot": y1, "cx_err": int(round(cx - 640.0))}


def _filter_high_cam_dets(
    raw_frame: np.ndarray, dets: list[dict], *, plow_closed: bool, item_conf: float
) -> list[dict]:
    """Filter horizon background noise, gray-plow nose self-hits, and green-over-orange ghosts."""
    greens = [
        d
        for d in dets
        if int(d["cid"]) == CID_ORDINARY
        and d.get("source") == "yolo"
        and float(d.get("score") or 0.0) >= 0.70
    ]
    kept: list[dict] = []
    for d in dets:
        cid = int(d["cid"])
        if cid in ITEM_CIDS:
            y1, y2 = int(d["y1"]), int(d["y2"])
            if y2 <= HIGH_CAM_HORIZON_Y2 or (y1 <= 10 and y2 <= 165):
                continue
            # 场外深色背景会被误认成很宽的黑块；同一深度的真黑块不可能宽这么多
            single_w = 0.27 * (y2 - GROUND_HORIZON_Y)
            if cid == CID_CORE:
                if float(d.get("score", 1.0)) < min(item_conf, TARGET_CORE_CASUALTY_CONF):
                    continue
                if int(d["x2"]) - int(d["x1"]) > BLACK_MAX_WIDTH_RATIO * single_w:
                    continue
            if not plow_closed and cid in (CID_ORDINARY, CID_CORE, CID_CASUALTY):
                cx, cy = bbox_center(d)
                if point_in_polygon(cx, cy, GRAY_HIGH_MASK):
                    continue
            if (
                cid == CID_CASUALTY
                and d.get("source") == "yolo"
                and float(d.get("score") or 0.0) < 0.28
                and any(bbox_iou(d, g) >= 0.90 for g in greens)
            ):
                continue
        kept.append(d)
    return kept


def _geo_matches_yolo_zone(geo: dict, yolo: dict) -> bool:
    if int(geo["cid"]) != int(yolo["cid"]):
        return False
    if bbox_iou(geo, yolo) >= 0.25:
        return True
    overlap_x = min(geo["x2"], yolo["x2"]) - max(geo["x1"], yolo["x1"])
    narrow_width = min(geo["x2"] - geo["x1"], yolo["x2"] - yolo["x1"])
    overlap_y = min(geo["y2"], yolo["y2"]) - max(geo["y1"], yolo["y1"])
    in_upper_part = geo["y1"] >= yolo["y1"] - 40 and geo["y2"] <= yolo["y2"] + 25
    return narrow_width > 0 and overlap_x >= 0.55 * narrow_width and (overlap_y > 0 or in_upper_part)


class VisionPipeline:
    """Stateless-per-frame fusion pipeline separating high-cam (105 deg) and low-cam (160 deg)."""

    def __init__(self, *, geo_zone_fusion: bool = True) -> None:
        self.geo_zone_fusion = bool(geo_zone_fusion)

    def process(
        self,
        raw_frame: np.ndarray,
        raw_dets: list[dict],
        *,
        frame_id: int,
        frame_t: float,
        low_cam: bool,
        plow_closed: bool,
        need_pile_blobs: bool = False,
        mcu_zone: int = 1,
        mcu_yaw_deg: float = 0.0,
        mcu_state: str = "UNKNOWN",
        item_conf: float = 0.25,
    ) -> VisionFrame:
        if low_cam:
            # Low-cam (160 deg): v3 YOLO primary ONLY, ZERO low_cv black/orange synthesis.
            items_only = [dict(d) for d in raw_dets if int(d["cid"]) in ITEM_CIDS]
            dets = dedup_same_class_items(items_only)
            return VisionFrame(
                frame_id=frame_id,
                frame_t=frame_t,
                low_cam=True,
                dets=dets,
                cv_blobs=[],
                stage1_cluster=None,
            )

        expected_cid = expected_zone_cid_from_heading(mcu_zone, mcu_yaw_deg, mcu_state)
        yolo_zones: list[dict] = []
        dets: list[dict] = []
        for raw_d in raw_dets:
            d = dict(raw_d)
            if int(d["cid"]) in ZONE_CIDS:
                d = reclassify_zone_by_color(raw_frame, d, expected_cid=expected_cid)
                if d is None:
                    continue
                yolo_zones.append(d)
            dets.append(d)

        if self.geo_zone_fusion:
            for gz in detect_safe_zones_geo(raw_frame):
                gz = reclassify_zone_by_color(raw_frame, gz, expected_cid=expected_cid)
                if gz is None:
                    continue
                matched = max(
                    (yz for yz in yolo_zones if _geo_matches_yolo_zone(gz, yz)),
                    key=lambda yz: bbox_iou(gz, yz), default=None,
                )
                if matched is None:
                    dets.append(gz)
                    continue
                front_seen_by_yolo = matched["y2"] > gz["y2"] + 45
                if not front_seen_by_yolo and gz["x2"] - gz["x1"] > 1.25 * (matched["x2"] - matched["x1"]):
                    # YOLO 只框到半个舱而几何框更完整：以几何框为准
                    for key in ("x1", "y1", "x2", "y2", "div_xy"):
                        matched[key] = gz[key]
                else:
                    divider = matched.get("div_xy")
                    geo_divider = gz.get("div_xy")
                    valid_divider = divider is not None and _is_valid_div_x(matched["x1"], matched["x2"], divider[0]) and (
                        matched["y1"] < divider[1] < matched["y2"]
                    )
                    if not valid_divider and (
                        geo_divider is not None and _is_valid_div_x(matched["x1"], matched["x2"], geo_divider[0])
                        and matched["y1"] < geo_divider[1] < matched["y2"]
                    ):
                        matched["div_xy"] = geo_divider

        dets = merge_zone_fragments(dedup_cross_class_zones(dets), raw_frame)
        dets = dedup_same_class_items(dets)
        dets = _filter_high_cam_dets(raw_frame, dets, plow_closed=plow_closed, item_conf=item_conf)

        cv_blobs = (
            detect_pile_blobs_cv(raw_frame, dets, plow_closed=plow_closed)
            if need_pile_blobs
            else []
        )
        s1_cluster = compute_stage1_cluster(dets)
        return VisionFrame(
            frame_id=frame_id,
            frame_t=frame_t,
            low_cam=False,
            dets=dets,
            cv_blobs=cv_blobs,
            stage1_cluster=s1_cluster,
        )
