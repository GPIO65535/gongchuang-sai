#!/usr/bin/env python3
"""Entry point orchestrating CameraHailo, VisionPipeline, UartMcu, Stage2Controller, and WebServer.

Usage on Raspberry Pi 5:
  python3 -m pi_stage2.main --alliance red
  python3 -m pi_stage2.main --alliance blue --manual-only
"""

from __future__ import annotations

import argparse
from http import HTTPStatus
import os
from pathlib import Path
import sys
import threading
import time
from time import perf_counter
import traceback
from typing import Any

# Support direct execution (`python3 pi_stage2/main.py`) as well as `python3 -m pi_stage2.main`
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pi_stage2.camera_hailo import (
    CameraHailoSource,
    DEFAULT_CLASSES_PATH,
    DEFAULT_HEF_PATH,
)
from pi_stage2.stage2_controller import (
    CAM_DOWN_DEG,
    CAM_UP_DEG,
    ControlCommand,
    PLOW_CLOSE_DEG,
    PLOW_CRUISE_DEG,
    PLOW_OPEN_DEG,
    Stage2Controller,
)
from pi_stage2.uart_mcu import (
    CTRL_MODE_DRIVE_YAW,
    CTRL_MODE_SERVO_ONLY,
    CTRL_MODE_STOP,
    CTRL_MODE_TURN_YAW,
    McuTelemetry,
    SERVO_KEEP,
    UartMcu,
    wrap_yaw_deg,
)
from pi_stage2.vision_pipeline import FIRST_GREEN_CORE_CONF, VisionPipeline
from pi_stage2.web_server import (
    WebServer,
    list_log_files,
    read_log_tail,
    render_annotated_jpeg,
)

MATCH_DURATION_S = 180.0
# 固件状态行周期：行驶中 120ms，停车等待时 1000ms；超过下列时间没更新则航向不可信
TELEM_STALE_PILOT_S = 0.8
TELEM_STALE_IDLE_S = 3.0
ACTIVE_MATCH_STATES = (
    "PRE_MOVE",
    "PRE_MOVE_WAIT",
    "LEAVE_START",
    "LEG1",
    "CRUISE_LEG1",
    "TURN",
    "TURN_TO_TARGET",
    "LEG2",
    "CRUISE_LEG2",
    "ARRIVED_STOP",
    "STAGE2_PILOT",
)


class Stage2App:
    """Thin coordinator connecting capture/inference, vision, FSM, UART, and Web UI."""

    def __init__(
        self,
        hef_path: Path | str = DEFAULT_HEF_PATH,
        classes_path: Path | str = DEFAULT_CLASSES_PATH,
        *,
        device: str = "/dev/video0",
        rotate: int = 180,
        serial_spec: str = "auto",
        baud: int = 115200,
        alliance: str = "red",
        manual_only: bool = False,
        item_conf: float = 0.25,
        zone_conf: float = 0.45,
        stop_ybot: int = 265,
        consec: int = 1,
        mcu_log_dir: Path | str = Path.home() / "gc_mcu_logs",
        stage2_log_dir: Path | str = Path.home() / "gc_stage2_logs",
        infer_fn=None,
        serial_port=None,
    ) -> None:
        if alliance not in ("red", "blue"):
            raise ValueError(f"alliance must be red or blue, got {alliance}")
        self.lock = threading.RLock()
        self.stop_event = threading.Event()

        self.alliance = alliance
        self.auto_stage2 = not manual_only
        self.manual_only = bool(manual_only)
        self.item_conf = float(item_conf)
        self.zone_conf = float(zone_conf)
        self.stop_ybot = int(stop_ybot)
        self.consec = max(1, int(consec))
        self.stage1_consec_hits = 0

        # Servo calibration & manual pilot override
        self.calib_active = False
        self.calib_u7_deg = CAM_UP_DEG
        self.calib_u8_deg = PLOW_CRUISE_DEG
        self.pilot_override: dict[str, Any] | None = None

        # Match timer & deadline safety brake
        self.match_started_at: float | None = None
        self.match_expired = False
        self._match_timer: threading.Timer | None = None
        self._deadline_timer: threading.Timer | None = None
        self._deadline_key: tuple[Any, ...] | None = None
        self._last_wait_cam_lock_t = -1e9

        # Preview state
        self._latest_jpg_id = 0
        self._latest_jpg: bytes | None = None
        self._last_encode_t = 0.0
        self._infer_thread: threading.Thread | None = None
        self.loop_errors = 0
        self.last_loop_error: str | None = None

        self.mcu_log_dir = Path(mcu_log_dir).expanduser()
        self.stage2_log_dir = Path(stage2_log_dir).expanduser()

        self.source = CameraHailoSource(
            hef_path,
            classes_path,
            device=device,
            rotate=rotate,
            item_conf=self.item_conf,
            zone_conf=self.zone_conf,
            core_conf=FIRST_GREEN_CORE_CONF,
            casualty_conf=0.20,
            infer_fn=infer_fn,
        )
        self.vision = VisionPipeline(geo_zone_fusion=True)
        self.controller = Stage2Controller(log_dir=self.stage2_log_dir)
        self.mcu = UartMcu(
            serial_spec=serial_spec,
            baud=baud,
            log_dir=self.mcu_log_dir,
            serial_port=serial_port,
            on_boot=self._on_mcu_boot,
            on_status=self._on_mcu_status,
        )

    def start(self) -> None:
        self.stop_event.clear()
        self.mcu.start()
        self.source.start_camera()
        self._infer_thread = threading.Thread(
            target=self._run_loop, daemon=True, name="stage2-main-loop"
        )
        self._infer_thread.start()

    def close(self) -> None:
        self.stop_event.set()
        self._cancel_timers()
        if self._infer_thread is not None:
            self._infer_thread.join(timeout=3.0)
            self._infer_thread = None
        self.source.stop_camera()
        self.mcu.close()

    # ------------------------------------------------------------------
    # MCU lifecycle hooks & 180s match timer
    # ------------------------------------------------------------------
    def _cancel_timers(self) -> None:
        if self._match_timer is not None:
            self._match_timer.cancel()
            self._match_timer = None
        self._cancel_deadline_timer()

    def _cancel_deadline_timer(self) -> None:
        self._deadline_key = None
        if self._deadline_timer is not None:
            self._deadline_timer.cancel()
            self._deadline_timer = None

    def _on_mcu_boot(self, now: float) -> None:
        with self.lock:
            self._reset_round(now)

    def _on_mcu_status(self, now: float, telem: McuTelemetry, prev_state: str) -> None:
        with self.lock:
            if telem.state == "WAIT_START" and self.match_started_at is not None:
                self._reset_round(now)
                return
            if self.match_started_at is None and telem.state in ACTIVE_MATCH_STATES:
                self._start_match_timer(now)

    def _reset_round(self, now: float) -> None:
        self._cancel_timers()
        self.match_started_at = None
        self.match_expired = False
        self.pilot_override = None
        self.stage1_consec_hits = 0
        self.controller = Stage2Controller(log_dir=self.stage2_log_dir)

    def _start_match_timer(self, started_at: float) -> None:
        self.match_started_at = started_at
        self.match_expired = False

        def _expire() -> None:
            with self.lock:
                if self.stop_event.is_set() or self.match_started_at != started_at:
                    return
                self.match_expired = True
                self._cancel_deadline_timer()
                telem = self.mcu.telemetry()
                cmd = self.controller.stop(time.monotonic(), telem.yaw_deg, "match_time_up")
                self._send_stage2_cmd(cmd)

        timer = threading.Timer(MATCH_DURATION_S, _expire)
        timer.daemon = True
        self._match_timer = timer
        timer.start()

    def _arm_deadline_timer(self, now: float, cmd: ControlCommand) -> None:
        dl = self.controller.motion_deadline
        if not self.auto_stage2 or dl is None:
            self._cancel_deadline_timer()
            return
        key = (id(self.controller), self.controller.state, self.controller.phase, dl)
        if self._deadline_key == key:
            return
        self._cancel_deadline_timer()
        self._deadline_key = key

        def _brake() -> None:
            with self.lock:
                if self.stop_event.is_set() or self._deadline_key != key:
                    return
                telem = self.mcu.telemetry()
                self.controller.notify_deadline_brake(time.monotonic(), telem.yaw_deg)
                self.mcu.send_ctrl_frame(
                    CTRL_MODE_STOP,
                    0,
                    telem.yaw_deg,
                    telem.last_plow_deg,
                    cmd.cam_deg,
                    allow_arrived_servo_only=False,
                )

        timer = threading.Timer(max(0.0, dl - now), _brake)
        timer.daemon = True
        self._deadline_timer = timer
        timer.start()

    # ------------------------------------------------------------------
    # Frame processing & dispatch
    # ------------------------------------------------------------------
    def _is_low_cam(self) -> bool:
        if self.auto_stage2:
            return self.controller.is_low_cam
        # 手动模式按最近一次实际下发的 U7 角度判断，点动和标定都适用
        cam = self.mcu.telemetry().last_cam_deg
        return abs(cam - CAM_DOWN_DEG) < abs(cam - CAM_UP_DEG)

    @staticmethod
    def _link_error(telem: McuTelemetry, now: float) -> str | None:
        """串口报错或 [S1] 状态长时间不更新，都视为链路异常。"""
        if telem.serial_err is not None:
            return telem.serial_err
        if telem.last_status_t is None:
            return None
        limit = TELEM_STALE_PILOT_S if telem.state == "STAGE2_PILOT" else TELEM_STALE_IDLE_S
        return "telemetry_stale" if now - telem.last_status_t > limit else None

    def _send_stage2_cmd(self, cmd: ControlCommand) -> None:
        self.mcu.send_ctrl_frame(
            cmd.mode, cmd.speed_pwm, cmd.target_yaw_deg, cmd.plow_deg, cmd.cam_deg
        )

    def step_once(self, frame_id: int, frame_t: float, frame, raw_dets: list[dict], now: float) -> None:
        """Process one inferred frame (callable directly in unit tests without hardware)."""
        with self.lock:
            telem = self.mcu.telemetry()
            low_cam = self._is_low_cam()
            plow_closed = telem.last_plow_deg >= int(round(0.5 * (PLOW_OPEN_DEG + PLOW_CLOSE_DEG)))
            need_blobs = self.auto_stage2 and self.controller.needs_pile_blobs and not low_cam
            alliance = self.alliance
            item_conf = self.item_conf

        vframe = self.vision.process(
            frame,
            raw_dets,
            frame_id=frame_id,
            frame_t=frame_t,
            low_cam=low_cam,
            plow_closed=plow_closed,
            need_pile_blobs=need_blobs,
            mcu_zone=telem.zone,
            mcu_yaw_deg=telem.yaw_deg,
            mcu_state=telem.state,
            item_conf=item_conf,
        )

        with self.lock:
            telem = self.mcu.telemetry()
            # 1. Stage-1 visual guidance whenever MCU is in WAIT_START or Stage-1 legs
            if telem.state not in ("ARRIVED_STOP", "STAGE2_PILOT"):
                s1 = vframe.stage1_cluster
                valid = s1 is not None
                qualify = valid and int(s1["y_bot"]) >= self.stop_ybot
                self.stage1_consec_hits = min(255, self.stage1_consec_hits + 1) if qualify else 0
                self.mcu.send_turn_frame(
                    valid,
                    self.stage1_consec_hits >= self.consec,
                    int(s1["w"]) if s1 else 0,
                    int(s1["y_bot"]) if s1 else 0,
                    int(s1["cx_err"]) if s1 else 0,
                )

            # 2. Automatic Stage-2 FSM
            if self.auto_stage2:
                if self.match_expired:
                    cmd = self.controller.stop(now, telem.yaw_deg, "match_time_up")
                    self._send_stage2_cmd(cmd)
                    self._cancel_deadline_timer()
                elif telem.state in ("ARRIVED_STOP", "STAGE2_PILOT"):
                    cmd = self.controller.step(
                        now,
                        vframe.dets,
                        mcu_yaw_deg=telem.yaw_deg,
                        mcu_state=telem.state,
                        mcu_zone=telem.zone,
                        alliance=alliance,
                        frame_t=vframe.frame_t,
                        cv_blobs=vframe.cv_blobs,
                        mcu_fault=telem.fault,
                        mcu_roll_deg=telem.roll_deg,
                        mcu_pitch_deg=telem.pitch_deg,
                        serial_err=self._link_error(telem, now),
                        cam_err=self.source.camera.cam_err,
                        wheel_pwm=telem.wheel_pwm,
                        wheel_t=telem.last_status_t,
                    )
                    self._send_stage2_cmd(cmd)
                    self._arm_deadline_timer(now, cmd)
                elif (
                    telem.state == "WAIT_START"
                    and telem.fault == 0
                    and telem.serial_err is None
                    and (now - self._last_wait_cam_lock_t) >= 0.5
                ):
                    # Keep U7 locked at 105 deg before Stage-1 launch (v=ref8b lazy U7 boot)
                    self._last_wait_cam_lock_t = now
                    self.mcu.send_ctrl_frame(
                        CTRL_MODE_SERVO_ONLY, 0, telem.yaw_deg, PLOW_CRUISE_DEG, CAM_UP_DEG
                    )
            else:
                self._cancel_deadline_timer()
                # 3. Manual servo calibration or timed jog override
                if self.calib_active and telem.state in ("WAIT_START", "ARRIVED_STOP", "STAGE2_PILOT"):
                    self.mcu.send_ctrl_frame(
                        CTRL_MODE_SERVO_ONLY,
                        0,
                        telem.yaw_deg,
                        self.calib_u8_deg,
                        self.calib_u7_deg,
                    )
                elif self.pilot_override is not None:
                    ov = self.pilot_override
                    if now < ov["until_t"]:
                        self.mcu.send_ctrl_frame(
                            ov["mode"],
                            ov["speed_pwm"],
                            ov["target_yaw_deg"],
                            ov.get("plow_deg", SERVO_KEEP),
                            ov.get("cam_deg", SERVO_KEEP),
                        )
                    else:
                        self.pilot_override = None
                        self.mcu.send_ctrl_frame(CTRL_MODE_STOP, 0, telem.yaw_deg, SERVO_KEEP, SERVO_KEEP)

            # Prepare HUD lines before encoding outside the lock
            now_p = perf_counter()
            need_encode = (now_p - self._last_encode_t) >= 0.08
            if need_encode:
                self._last_encode_t = now_p
                rem = self._match_remaining_s(now)
                st = self.controller.status()
                hud_lines = [
                    f"CAM {self.source.camera.cam_fps:.1f}fps | HAILO {self.source.infer_fps:.1f}fps ({self.source.detector.p50_ms:.1f}ms) | {alliance.upper()} | {'AUTO' if self.auto_stage2 else 'MANUAL'} | T-{rem:.0f}s",
                    f"MCU {telem.state} z={telem.zone} yaw={telem.yaw_deg:.1f} | FSM {st['state']}:{st['phase']} ({st['reason']}) | G={st['delivered_ordinary']} CYC={st['completed_cycles']}",
                ]
            else:
                hud_lines = []

        if need_encode:
            jpg = render_annotated_jpeg(
                frame,
                vframe.dets,
                vframe.cv_blobs,
                self.source.class_names,
                low_cam=vframe.low_cam,
                plow_closed=plow_closed,
                hud_lines=hud_lines,
            )
            if jpg is not None:
                with self.lock:
                    self._latest_jpg = jpg
                    self._latest_jpg_id += 1

    def _run_loop(self) -> None:
        with self.source.detector:
            while not self.stop_event.is_set():
                try:
                    with self.lock:
                        item_conf = self.item_conf
                        zone_conf = self.zone_conf
                    res = self.source.next_inference(item_conf=item_conf, zone_conf=zone_conf)
                    if res is None:
                        time.sleep(0.002)
                        continue
                    self.step_once(res.frame_id, res.frame_t, res.frame, res.raw_dets, time.monotonic())
                except Exception as exc:
                    # 单帧异常只丢这一帧；不再下发指令时，MCU 会在 250ms 内自动刹停
                    self._note_loop_error(exc)
                    time.sleep(0.02)

    def _note_loop_error(self, exc: Exception) -> None:
        self.loop_errors += 1
        text = f"{type(exc).__name__}: {exc}"
        if text != self.last_loop_error or self.loop_errors % 100 == 0:
            print(f"[GC Stage-2] frame error #{self.loop_errors}: {text}", flush=True)
            traceback.print_exc()
        self.last_loop_error = text

    # ------------------------------------------------------------------
    # WebServer RuntimeApp implementation
    # ------------------------------------------------------------------
    def _match_remaining_s(self, now: float) -> float:
        if self.match_started_at is None:
            return MATCH_DURATION_S
        return round(max(0.0, MATCH_DURATION_S - (now - self.match_started_at)), 1)

    def status(self) -> dict[str, Any]:
        now = time.monotonic()
        with self.lock:
            telem = self.mcu.telemetry()
            return {
                "alliance": self.alliance,
                "auto_stage2": self.auto_stage2,
                "manual_only": self.manual_only,
                "calib_active": self.calib_active,
                "calib_u7_deg": self.calib_u7_deg,
                "calib_u8_deg": self.calib_u8_deg,
                "item_conf": self.item_conf,
                "zone_conf": self.zone_conf,
                "match_remaining_s": self._match_remaining_s(now),
                "match_expired": self.match_expired,
                "cam_fps": self.source.camera.cam_fps,
                "cam_err": self.source.camera.cam_err,
                "loop_errors": self.loop_errors,
                "last_loop_error": self.last_loop_error,
                "infer_fps": self.source.infer_fps,
                "infer_p50_ms": self.source.detector.p50_ms,
                "mcu": {
                    "state": telem.state,
                    "fault": telem.fault,
                    "zone": telem.zone,
                    "yaw_deg": round(telem.yaw_deg, 1),
                    "target_yaw_deg": round(telem.target_yaw_deg, 1),
                    "rx_bytes": telem.rx_bytes,
                    "rx_lines": telem.rx_lines,
                    "tx_turn_frames": telem.tx_turn_frames,
                    "tx_ctrl_frames": telem.tx_ctrl_frames,
                    "last_plow_deg": telem.last_plow_deg,
                    "last_cam_deg": telem.last_cam_deg,
                    "serial_err": telem.serial_err,
                    "log_path": str(self.mcu.log_path),
                },
                "fsm": self.controller.status(),
            }

    def latest_jpeg(self) -> tuple[int, bytes | None]:
        with self.lock:
            return self._latest_jpg_id, self._latest_jpg

    def get_raw_frame_for_export(self):
        with self.lock:
            if self.auto_stage2 or self.pilot_override is not None:
                return 0, None, "manual_idle_required"
        snap = self.source.camera.latest()
        if snap is None or (time.monotonic() - snap.frame_t) > 1.5:
            return 0, None, "no_fresh_frame"
        return snap.frame_id, snap.frame, None

    def recent_mcu_lines(self, n: int) -> list[str]:
        return self.mcu.recent_lines(n)

    def list_logs(self, limit: int) -> list[dict[str, Any]]:
        return list_log_files([self.mcu_log_dir, self.stage2_log_dir], limit=limit)

    def read_log(self, filename: str, n: int) -> tuple[bool, str, list[str]]:
        return read_log_tail([self.mcu_log_dir, self.stage2_log_dir], filename, n=n)

    def handle_estop(self) -> tuple[int, dict[str, Any]]:
        now = time.monotonic()
        with self.lock:
            self.auto_stage2 = False
            self.pilot_override = None
            self.calib_active = False
            self._cancel_deadline_timer()
            telem = self.mcu.telemetry()
            cmd = self.controller.stop(now, telem.yaw_deg, "user_estop")
            self._send_stage2_cmd(cmd)
        return int(HTTPStatus.OK), {"ok": True, "status": self.status()}

    def handle_config(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        with self.lock:
            if "alliance" in body:
                if body["alliance"] not in ("red", "blue"):
                    return int(HTTPStatus.BAD_REQUEST), {"ok": False, "error": "invalid_alliance"}
                self.alliance = body["alliance"]
            if "auto_stage2" in body:
                want_auto = bool(body["auto_stage2"])
                if want_auto:
                    self.calib_active = False
                    self.pilot_override = None
                    if self.controller.state == "STOPPED":
                        self.controller = Stage2Controller(log_dir=self.stage2_log_dir)
                self.auto_stage2 = want_auto
            if "calib_active" in body:
                if self.auto_stage2 and bool(body["calib_active"]):
                    return int(HTTPStatus.CONFLICT), {"ok": False, "error": "disable_auto_first"}
                self.calib_active = bool(body["calib_active"])
            if "u7_cam_deg" in body:
                self.calib_u7_deg = max(0, min(180, int(body["u7_cam_deg"])))
            if "u8_plow_deg" in body:
                self.calib_u8_deg = max(0, min(180, int(body["u8_plow_deg"])))
            if "item_conf" in body:
                self.item_conf = max(0.05, min(0.95, float(body["item_conf"])))
            if "zone_conf" in body:
                self.zone_conf = max(0.10, min(0.95, float(body["zone_conf"])))
        return int(HTTPStatus.OK), {"ok": True, "status": self.status()}

    def handle_pilot(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        with self.lock:
            if self.auto_stage2:
                return int(HTTPStatus.CONFLICT), {"ok": False, "error": "disable_auto_first"}
            mode = int(body.get("mode", CTRL_MODE_STOP))
            if mode not in (CTRL_MODE_STOP, CTRL_MODE_DRIVE_YAW, CTRL_MODE_TURN_YAW, CTRL_MODE_SERVO_ONLY):
                return int(HTTPStatus.BAD_REQUEST), {"ok": False, "error": "invalid_mode"}
            dur = max(0.05, min(3.0, float(body.get("duration_s", 0.4))))
            telem = self.mcu.telemetry()
            self.pilot_override = {
                "mode": mode,
                "speed_pwm": max(-16800, min(16800, int(body.get("speed_pwm", 0)))),
                "target_yaw_deg": wrap_yaw_deg(float(body.get("target_yaw_deg", telem.yaw_deg))),
                "plow_deg": int(body.get("plow_deg", SERVO_KEEP)),
                "cam_deg": int(body.get("cam_deg", SERVO_KEEP)),
                "until_t": time.monotonic() + dur,
            }
        return int(HTTPStatus.OK), {"ok": True, "status": self.status()}


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Raspberry Pi 5 + Hailo-8L + STM32H7 Refactored Stage-2 Controller"
    )
    parser.add_argument("hef", nargs="?", type=Path, default=DEFAULT_HEF_PATH)
    parser.add_argument("classes", nargs="?", type=Path, default=DEFAULT_CLASSES_PATH)
    parser.add_argument("--alliance", choices=("red", "blue"), default="red")
    parser.add_argument("--device", default="/dev/video0")
    parser.add_argument("--rotate", type=int, default=180, choices=(0, 180))
    parser.add_argument("--serial", default="auto")
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--item-conf", type=float, default=0.25)
    parser.add_argument("--zone-conf", type=float, default=0.45)
    parser.add_argument("--stop-ybot", type=int, default=265)
    parser.add_argument("--consec", type=int, default=1)
    parser.add_argument("--log-dir", default=os.path.expanduser("~/gc_mcu_logs"))
    parser.add_argument("--stage2-log-dir", default=os.path.expanduser("~/gc_stage2_logs"))
    parser.add_argument(
        "--manual-only",
        action="store_true",
        help="Disable automatic Stage-2 FSM on startup for bench/field calibration",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    app = Stage2App(
        args.hef,
        args.classes,
        device=args.device,
        rotate=args.rotate,
        serial_spec=args.serial,
        baud=args.baud,
        alliance=args.alliance,
        manual_only=args.manual_only,
        item_conf=args.item_conf,
        zone_conf=args.zone_conf,
        stop_ybot=args.stop_ybot,
        consec=args.consec,
        mcu_log_dir=args.log_dir,
        stage2_log_dir=args.stage2_log_dir,
    )
    server = WebServer(app, host="0.0.0.0", port=args.port)
    app.start()
    print(
        f"[GC Stage-2] Ready http://0.0.0.0:{args.port} | alliance={args.alliance} | "
        f"mode={'MANUAL' if args.manual_only else 'AUTO'} | hef={args.hef.name} | "
        f"serial={app.mcu.port_name}@{args.baud}",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.close()
        app.close()


if __name__ == "__main__":
    main()
