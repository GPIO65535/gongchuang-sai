"""Independent V4L2 double-buffered camera capture + Hailo-8L INT8 inference module.

Hardware baseline preserved strictly:
  - /dev/video0, 1280x720 MJPG @ 60fps + ROTATE_180
  - v4l2-ctl: exposure_dynamic_framerate=0, power_line_frequency=1
  - CAP_PROP_BUFFERSIZE = 2 (count=1 starves V4L2 DMA and halves 60fps -> 29fps)
  - Hailo-8L HEF (640x640 RGB letterbox uint8 -> float32 per-class NMS output)
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
import subprocess
import threading
import time
from time import perf_counter
from typing import Callable

import cv2
import numpy as np

DEFAULT_HEF_PATH = Path.home() / "gc_v3_20261222_hailo8l.hef"
DEFAULT_CLASSES_PATH = Path.home() / "classes.txt"

DEFAULT_CLASSES = (
    "ordinary_supply",  # 0: green -> own left bay (must deliver >=1 first)
    "core_supply",      # 1: black tetrahedron -> own left bay
    "casualty",         # 2: orange 2:1 -> own right bay (single only)
    "hazard",           # 3: light blue -> never grab or push into any safe zone
    "red_safe_zone",    # 4: red safe zone (purple 20mm rim + black divider)
    "blue_safe_zone",   # 5: blue safe zone (purple 20mm rim + black divider)
)

FRAME_W = 1280
FRAME_H = 720
CAMERA_FPS = 60
CAMERA_RETRY_S = 1.0         # 相机打不开或断流后的重试间隔
CAMERA_STALL_S = 1.5         # 连续这么久读不到帧就重新打开设备
V4L2_BUFFER_COUNT = 2  # MUST stay 2; 1 halves V4L2 MJPG capture rate 60 -> 29fps.


@dataclass(frozen=True)
class FrameSnapshot:
    """Immutable captured camera frame paired with its monotonic timestamp."""

    frame_id: int
    frame_t: float
    frame: np.ndarray


@dataclass(frozen=True)
class InferenceResult:
    """Raw Hailo-8L detections mapped back to 1280x720 pixel coordinates."""

    frame_id: int
    frame_t: float
    frame: np.ndarray
    raw_dets: list[dict]
    infer_ms: float


def load_class_names(classes_path: Path | str) -> list[str]:
    path = Path(classes_path).expanduser()
    names = [
        line.strip()
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    if not names:
        raise ValueError(f"empty classes file: {path}")
    return names


def letterbox(
    frame: np.ndarray, width: int = 640, height: int = 640
) -> tuple[np.ndarray, tuple[float, float, int, int]]:
    """Resize BGR frame into (height, width, 3) RGB uint8 canvas with 114 padding."""
    sh, sw = frame.shape[:2]
    scale = min(width / float(sw), height / float(sh))
    rw = max(1, round(sw * scale))
    rh = max(1, round(sh * scale))
    left = (width - rw) // 2
    top = (height - rh) // 2
    bgr = cv2.resize(frame, (rw, rh), interpolation=cv2.INTER_LINEAR)
    rgb = np.full((height, width, 3), 114, dtype=np.uint8)
    rgb[top : top + rh, left : left + rw] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return rgb, (rw / float(sw), rh / float(sh), left, top)


def decode_hailo_nms(
    per_class: list | np.ndarray,
    transform: tuple[float, float, int, int],
    *,
    frame_w: int = FRAME_W,
    frame_h: int = FRAME_H,
    model_w: int = 640,
    model_h: int = 640,
    num_classes: int = 6,
    item_conf: float = 0.25,
    zone_conf: float = 0.45,
    core_conf: float | None = None,
    casualty_conf: float | None = None,
) -> list[dict]:
    """Decode Hailo NMS per-class [ymin, xmin, ymax, xmax, score] boxes to image pixels."""
    sx, sy, left, top = transform
    dets: list[dict] = []
    limit = min(num_classes, len(per_class))
    for cid in range(limit):
        raw_dets = per_class[cid]
        if raw_dets is None or len(raw_dets) == 0:
            continue
        thr = zone_conf if cid in (4, 5) else item_conf
        if cid == 1 and core_conf is not None:
            thr = min(thr, core_conf)
        elif cid == 2 and casualty_conf is not None:
            thr = min(thr, casualty_conf)
        for row in raw_dets:
            ymin, xmin, ymax, xmax, score = row[:5]
            if score < thr or not np.isfinite((ymin, xmin, ymax, xmax, score)).all():
                continue
            x1 = int(np.clip(np.rint((float(xmin) * model_w - left) / sx), 0, frame_w - 1))
            x2 = int(np.clip(np.rint((float(xmax) * model_w - left) / sx), 0, frame_w - 1))
            y1 = int(np.clip(np.rint((float(ymin) * model_h - top) / sy), 0, frame_h - 1))
            y2 = int(np.clip(np.rint((float(ymax) * model_h - top) / sy), 0, frame_h - 1))
            if x1 >= x2 or y1 >= y2:
                continue
            dets.append(
                {
                    "cid": cid,
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                    "score": float(score),
                    "source": "yolo",
                    "div_xy": None,
                }
            )
    return dets


def configure_v4l2_camera(device: str) -> None:
    """Lock V4L2 exposure framerate and 50Hz anti-flicker before opening VideoCapture."""
    try:
        subprocess.run(
            [
                "v4l2-ctl",
                "-d",
                device,
                "-c",
                "exposure_dynamic_framerate=0",
                "-c",
                "power_line_frequency=1",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=2,
            check=False,
        )
    except Exception:
        pass


class CameraCapture:
    """Dedicated capture thread owning /dev/video0 with double-buffered MJPG 60fps."""

    def __init__(
        self,
        device: str = "/dev/video0",
        *,
        rotate: int = 180,
        width: int = FRAME_W,
        height: int = FRAME_H,
        fps: int = CAMERA_FPS,
    ) -> None:
        if rotate not in (0, 180):
            raise ValueError(f"rotate must be 0 or 180, got {rotate}")
        self.device = device
        self.rotate = rotate
        self.width = width
        self.height = height
        self.fps = fps

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._latest: FrameSnapshot | None = None
        self._frame_id = 0
        self.cam_fps = 0.0
        self.cam_err: str | None = None

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._capture_loop, daemon=True, name="cam-capture"
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def latest(self) -> FrameSnapshot | None:
        with self._lock:
            return self._latest

    def publish_external_frame(self, frame: np.ndarray, frame_t: float | None = None) -> FrameSnapshot:
        """Inject a frame directly (useful for offline replay and unit tests)."""
        ts = time.monotonic() if frame_t is None else float(frame_t)
        with self._lock:
            self._frame_id += 1
            snap = FrameSnapshot(self._frame_id, ts, frame)
            self._latest = snap
            return snap

    def _open_device(self) -> cv2.VideoCapture | None:
        configure_v4l2_camera(self.device)
        cap = cv2.VideoCapture(self.device, cv2.CAP_V4L2)
        if not cap.isOpened():
            cap.release()
            return None
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, V4L2_BUFFER_COUNT)
        return cap

    def _capture_loop(self) -> None:
        """采集主循环：打不开或断流都会重试，比赛中相机松动后可自行恢复。"""
        while not self._stop_event.is_set():
            cap = self._open_device()
            if cap is None:
                with self._lock:
                    self.cam_err = f"Cannot open {self.device}"
                self._stop_event.wait(CAMERA_RETRY_S)
                continue
            try:
                self._read_until_stall(cap)
            finally:
                cap.release()

    def _read_until_stall(self, cap: cv2.VideoCapture) -> None:
        t0 = perf_counter()
        last_ok = t0
        n = 0
        while not self._stop_event.is_set():
            ok, frame = cap.read()
            now = perf_counter()
            if not ok or frame is None:
                if now - last_ok >= CAMERA_STALL_S:
                    with self._lock:
                        self.cam_err = f"No frames from {self.device}"
                        self.cam_fps = 0.0
                    return
                time.sleep(0.05)
                continue
            last_ok = now
            if self.rotate == 180:
                frame = cv2.rotate(frame, cv2.ROTATE_180)
            ts = time.monotonic()
            with self._lock:
                self._frame_id += 1
                self._latest = FrameSnapshot(self._frame_id, ts, frame)
                self.cam_err = None
            n += 1
            if now - t0 >= 1.0:
                with self._lock:
                    self.cam_fps = round(n / (now - t0), 1)
                t0 = now
                n = 0


class HailoInferencer:
    """Thin Hailo-8L HEF inference wrapper with clean open/close lifecycle."""

    def __init__(
        self,
        hef_path: Path | str,
        class_names: list[str],
        *,
        item_conf: float = 0.25,
        zone_conf: float = 0.45,
        core_conf: float | None = None,
        casualty_conf: float | None = None,
        infer_fn: Callable[[np.ndarray], list] | None = None,
    ) -> None:
        self.hef_path = Path(hef_path).expanduser()
        self.class_names = list(class_names)
        self.item_conf = float(item_conf)
        self.zone_conf = float(zone_conf)
        self.core_conf = core_conf
        self.casualty_conf = casualty_conf
        self._infer_fn = infer_fn

        self.model_w = 640
        self.model_h = 640
        self._input_name = ""
        self._output_name = ""
        self._vdevice = None
        self._activated = None
        self._pipeline = None
        self.latencies_ms: deque[float] = deque(maxlen=120)

    def __enter__(self) -> HailoInferencer:
        self.open()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def open(self) -> None:
        if self._infer_fn is not None:
            return
        from hailo_platform import (
            ConfigureParams,
            FormatType,
            HEF,
            HailoSchedulingAlgorithm,
            HailoStreamInterface,
            InferVStreams,
            InputVStreamParams,
            OutputVStreamParams,
            VDevice,
        )

        hef = HEF(str(self.hef_path))
        (input_info,) = hef.get_input_vstream_infos()
        (output_info,) = hef.get_output_vstream_infos()
        self.model_h, self.model_w, _ = input_info.shape
        self._input_name = input_info.name
        self._output_name = output_info.name

        vdevice_params = VDevice.create_params()
        vdevice_params.scheduling_algorithm = HailoSchedulingAlgorithm.NONE

        self._vdevice = VDevice(vdevice_params)
        self._vdevice.__enter__()
        try:
            (network,) = self._vdevice.configure(
                hef, ConfigureParams.create_from_hef(hef, HailoStreamInterface.PCIe)
            )
            inputs = InputVStreamParams.make(network, format_type=FormatType.UINT8)
            outputs = OutputVStreamParams.make(network, format_type=FormatType.FLOAT32)
            self._activated = network.activate(network.create_params())
            self._activated.__enter__()
            self._pipeline = InferVStreams(network, inputs, outputs)
            self._pipeline.__enter__()
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        for obj_attr in ("_pipeline", "_activated", "_vdevice"):
            obj = getattr(self, obj_attr, None)
            if obj is not None:
                try:
                    obj.__exit__(None, None, None)
                except Exception:
                    pass
                setattr(self, obj_attr, None)

    def infer(
        self,
        frame: np.ndarray,
        *,
        item_conf: float | None = None,
        zone_conf: float | None = None,
    ) -> tuple[list[dict], float]:
        """Run Hailo-8L inference on one 1280x720 BGR frame and return (raw_dets, infer_ms)."""
        st = perf_counter()
        rgb, transform = letterbox(frame, self.model_w, self.model_h)
        if self._infer_fn is not None:
            per_class = self._infer_fn(rgb)
        else:
            if self._pipeline is None:
                raise RuntimeError("HailoInferencer is not opened")
            out = self._pipeline.infer({self._input_name: rgb[np.newaxis]})
            per_class = out[self._output_name][0]
        infer_ms = (perf_counter() - st) * 1000.0
        self.latencies_ms.append(infer_ms)

        fh, fw = frame.shape[:2]
        dets = decode_hailo_nms(
            per_class,
            transform,
            frame_w=fw,
            frame_h=fh,
            model_w=self.model_w,
            model_h=self.model_h,
            num_classes=len(self.class_names),
            item_conf=self.item_conf if item_conf is None else float(item_conf),
            zone_conf=self.zone_conf if zone_conf is None else float(zone_conf),
            core_conf=self.core_conf,
            casualty_conf=self.casualty_conf,
        )
        return dets, infer_ms

    @property
    def p50_ms(self) -> float:
        if not self.latencies_ms:
            return 0.0
        return round(float(np.median(self.latencies_ms)), 1)


class CameraHailoSource:
    """High-level facade pairing CameraCapture with HailoInferencer."""

    def __init__(
        self,
        hef_path: Path | str,
        classes_path: Path | str,
        *,
        device: str = "/dev/video0",
        rotate: int = 180,
        item_conf: float = 0.25,
        zone_conf: float = 0.45,
        core_conf: float | None = None,
        casualty_conf: float | None = None,
        infer_fn: Callable[[np.ndarray], list] | None = None,
    ) -> None:
        self.class_names = load_class_names(classes_path)
        self.camera = CameraCapture(device=device, rotate=rotate)
        self.detector = HailoInferencer(
            hef_path,
            self.class_names,
            item_conf=item_conf,
            zone_conf=zone_conf,
            core_conf=core_conf,
            casualty_conf=casualty_conf,
            infer_fn=infer_fn,
        )
        self._last_frame_id = -1
        self.infer_fps = 0.0
        self._fps_t0 = perf_counter()
        self._fps_n = 0

    def start_camera(self) -> None:
        self.camera.start()

    def stop_camera(self) -> None:
        self.camera.stop()

    def next_inference(
        self, *, item_conf: float | None = None, zone_conf: float | None = None
    ) -> InferenceResult | None:
        """Infer on the latest unseen camera frame; returns None if no new frame arrived."""
        snap = self.camera.latest()
        if snap is None or snap.frame_id == self._last_frame_id:
            return None
        self._last_frame_id = snap.frame_id
        raw_dets, infer_ms = self.detector.infer(
            snap.frame, item_conf=item_conf, zone_conf=zone_conf
        )
        self._fps_n += 1
        now = perf_counter()
        if now - self._fps_t0 >= 1.0:
            self.infer_fps = round(self._fps_n / (now - self._fps_t0), 1)
            self._fps_t0 = now
            self._fps_n = 0
        return InferenceResult(
            frame_id=snap.frame_id,
            frame_t=snap.frame_t,
            frame=snap.frame,
            raw_dets=raw_dets,
            infer_ms=infer_ms,
        )
