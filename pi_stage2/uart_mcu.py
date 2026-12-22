"""Full-duplex 115200 8N1 UART protocol & lossless [S1] telemetry logger for STM32H7 (v=ref8b).

Binary protocol (strictly compatible with BSP/Stage1Vision.h/.c):
  - Header: 0xAA 0x55
  - Payload: 9 bytes [type, seq, ...], followed by CRC8-SMBUS (poly 0x07, init 0x00)
  - Type 0x01 (Stage-1 vision): <BBBHHh  (type, seq, flags, width_px, ybot_px, cx_err_px)
  - Type 0x02 (Stage-2 ctrl):   <BBBhhBB (type, seq, mode, speed_pwm, target_yaw10, plow_deg, cam_deg)
    * mode: 0=STOP, 1=DRIVE_YAW, 2=TURN_YAW, 3=SERVO_ONLY
    * speed_pwm: [-16800, 16800]
    * target_yaw10: [-1800, 1800] (units: 0.1 deg, +yaw = CCW/left)
    * plow_deg / cam_deg: 0..180, or 255 = SERVO_KEEP
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime
import os
from pathlib import Path
import re
import select
import struct
import threading
import time
from typing import Callable

SYNC0 = 0xAA
SYNC1 = 0x55
MSG_TYPE_TURN = 0x01
MSG_TYPE_CTRL = 0x02

FLAG_VALID = 1 << 0
FLAG_TURN_READY = 1 << 1

CTRL_MODE_STOP = 0
CTRL_MODE_DRIVE_YAW = 1
CTRL_MODE_TURN_YAW = 2
CTRL_MODE_SERVO_ONLY = 3
SERVO_KEEP = 255

MAX_PWM = 16800
REOPEN_INTERVAL_S = 1.0       # 串口断开后的重连间隔
RX_ERRORS_BEFORE_REOPEN = 3   # 连续读失败这么多次才判定设备已掉线

RE_S1_STATUS = re.compile(
    r"\[S1\] t=(\d+) z=(\d+) st=(\w+) flt=(\d+) ph=(\d+) yaw10=(-?\d+) tgt10=(-?\d+)"
    r"(?: dps10=(-?\d+) r10=(-?\d+) p10=(-?\d+)(?: L=(-?\d+) R=(-?\d+))?)?"
)


def crc8_smbus(data: bytes) -> int:
    """CRC-8/SMBUS (poly 0x07, init 0x00), identical to Stage1Vision_Crc8()."""
    crc = 0
    for byte in data:
        crc ^= byte
        for _ in range(8):
            if crc & 0x80:
                crc = ((crc << 1) ^ 0x07) & 0xFF
            else:
                crc = (crc << 1) & 0xFF
    return crc


def wrap_yaw_deg(deg: float) -> float:
    val = float(deg)
    while val > 180.0:
        val -= 360.0
    while val <= -180.0:
        val += 360.0
    return val


def pack_turn_frame(
    seq: int,
    valid: bool,
    turn_ready: bool,
    width_px: int,
    ybot_px: int,
    cx_err_px: int,
) -> bytes:
    """Pack 12-byte Stage-1 visual guidance frame (type=0x01)."""
    flags = (FLAG_VALID if valid else 0) | (FLAG_TURN_READY if turn_ready else 0)
    w = max(0, min(65535, int(width_px)))
    yb = max(0, min(65535, int(ybot_px)))
    cx = max(-32768, min(32767, int(cx_err_px)))
    payload = struct.pack("<BBBHHh", MSG_TYPE_TURN, seq & 0xFF, flags, w, yb, cx)
    return bytes((SYNC0, SYNC1)) + payload + bytes((crc8_smbus(payload),))


def pack_ctrl_frame(
    seq: int,
    mode: int,
    speed_pwm: int,
    target_yaw10: int,
    plow_deg: int = SERVO_KEEP,
    cam_deg: int = SERVO_KEEP,
) -> bytes:
    """Pack 12-byte Stage-2 motion & servo frame (type=0x02)."""
    spd = max(-MAX_PWM, min(MAX_PWM, int(speed_pwm)))
    yaw10 = max(-1800, min(1800, int(target_yaw10)))
    plow = SERVO_KEEP if plow_deg == SERVO_KEEP else max(0, min(180, int(plow_deg)))
    cam = SERVO_KEEP if cam_deg == SERVO_KEEP else max(0, min(180, int(cam_deg)))
    payload = struct.pack(
        "<BBBhhBB", MSG_TYPE_CTRL, seq & 0xFF, mode & 0xFF, spd, yaw10, plow, cam
    )
    return bytes((SYNC0, SYNC1)) + payload + bytes((crc8_smbus(payload),))


def resolve_serial_port(spec: str) -> str:
    if spec.lower() != "auto":
        return spec
    for candidate in ("/dev/ttyAMA0", "/dev/ttyUSB0", "/dev/ttyACM0", "/dev/serial0"):
        if os.path.exists(candidate):
            return candidate
    return "none"


class RawSerialPort:
    """Full-duplex 115200 8N1 serial using pyserial if installed, else POSIX termios."""

    def __init__(self, port: str, baud: int = 115200) -> None:
        self.port = port
        self.baud = int(baud)
        self._pyserial = None
        self._fd: int | None = None
        self._wr_lock = threading.Lock()
        if port and port.lower() != "none":
            self._open()

    def _open(self) -> None:
        try:
            import serial  # type: ignore

            self._pyserial = serial.Serial(
                self.port, self.baud, timeout=0.05, write_timeout=0.05
            )
            return
        except Exception:
            self._pyserial = None

        import termios

        fd = os.open(self.port, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
        attrs = termios.tcgetattr(fd)
        attrs[0] = 0
        attrs[1] = 0
        attrs[2] = termios.CS8 | termios.CREAD | termios.CLOCAL
        attrs[3] = 0
        speed = getattr(termios, f"B{self.baud}", termios.B115200)
        attrs[4] = speed
        attrs[5] = speed
        termios.tcsetattr(fd, termios.TCSANOW, attrs)
        self._fd = fd

    def write(self, data: bytes) -> bool:
        with self._wr_lock:
            if self._pyserial is not None:
                self._pyserial.write(data)
                self._pyserial.flush()
                return True
            if self._fd is not None:
                os.write(self._fd, data)
                return True
            return False

    def read(self, max_bytes: int = 256, timeout: float = 0.05) -> bytes:
        if self._pyserial is not None:
            return self._pyserial.read(max_bytes)
        if self._fd is not None:
            readable, _, _ = select.select([self._fd], [], [], timeout)
            if readable:
                try:
                    return os.read(self._fd, max_bytes)
                except BlockingIOError:
                    return b""
        time.sleep(timeout)
        return b""

    def is_open(self) -> bool:
        return self._pyserial is not None or self._fd is not None

    def close(self) -> None:
        if self._pyserial is not None:
            try:
                self._pyserial.close()
            except Exception:
                pass
            self._pyserial = None
        if self._fd is not None:
            try:
                os.close(self._fd)
            except Exception:
                pass
            self._fd = None


@dataclass(frozen=True)
class McuTelemetry:
    """Atomic snapshot of latest STM32 [S1] status and link counters."""

    state: str = "UNKNOWN"
    fault: int = 0
    zone: int = 1
    phase: int = 0
    mcu_ms: int = 0
    yaw_deg: float = 0.0
    target_yaw_deg: float = 0.0
    yaw_rate_dps: float = 0.0
    roll_deg: float = 0.0
    pitch_deg: float = 0.0
    wheel_pwm: tuple[int, int] | None = None   # 固件实际输出的左、右轮 PWM
    last_rx_t: float = 0.0
    last_status_t: float | None = None   # 最近一条 [S1] 状态行的时间；从未收到则为 None
    rx_bytes: int = 0
    rx_lines: int = 0
    tx_turn_frames: int = 0
    tx_ctrl_frames: int = 0
    last_plow_deg: int = 63
    last_cam_deg: int = 105
    last_boot_line: str = ""
    serial_err: str | None = None


class UartMcu:
    """Lossless STM32 UART RX/TX manager, [S1] telemetry parser, and log recorder."""

    def __init__(
        self,
        serial_spec: str = "auto",
        baud: int = 115200,
        log_dir: Path | str = Path.home() / "gc_mcu_logs",
        *,
        serial_port: RawSerialPort | None = None,
        on_boot: Callable[[float], None] | None = None,
        on_status: Callable[[float, McuTelemetry, str], None] | None = None,
    ) -> None:
        self.port_name = (
            serial_port.port if serial_port is not None else resolve_serial_port(serial_spec)
        )
        self.baud = int(baud)
        self.log_dir = Path(log_dir).expanduser()
        self.log_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_path = self.log_dir / f"mcu_{ts}.log"

        self._on_boot = on_boot
        self._on_status = on_status
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._rx_thread: threading.Thread | None = None

        self._seq = 0
        self._lines: deque[str] = deque(maxlen=2000)
        self._serial_err: str | None = None
        self._serial_spec = serial_spec
        self._auto_reopen = serial_port is None and self.port_name.lower() != "none"
        if serial_port is not None:
            self._ser: RawSerialPort | None = serial_port
        else:
            self._ser = None
            try:
                self._ser = RawSerialPort(self.port_name, self.baud)
            except Exception as exc:
                self._serial_err = str(exc)

        self._state = "UNKNOWN"
        self._fault = 0
        self._zone = 1
        self._phase = 0
        self._mcu_ms = 0
        self._yaw_deg = 0.0
        self._target_yaw_deg = 0.0
        self._yaw_rate_dps = 0.0
        self._roll_deg = 0.0
        self._pitch_deg = 0.0
        self._wheel_pwm: tuple[int, int] | None = None
        self._last_rx_t = 0.0
        self._last_status_t: float | None = None
        self._rx_bytes = 0
        self._rx_lines = 0
        self._tx_turn_frames = 0
        self._tx_ctrl_frames = 0
        self._last_plow_deg = 63
        self._last_cam_deg = 105
        self._last_boot_line = ""

    def start(self) -> None:
        if self._rx_thread is not None and self._rx_thread.is_alive():
            return
        self._stop_event.clear()
        self._rx_thread = threading.Thread(
            target=self._rx_loop, daemon=True, name="mcu-uart-rx"
        )
        self._rx_thread.start()

    def close(self) -> None:
        self._stop_event.set()
        if self._rx_thread is not None:
            self._rx_thread.join(timeout=2.0)
            self._rx_thread = None
        if self._ser is not None:
            self._ser.close()

    def is_open(self) -> bool:
        return self._ser is not None and self._ser.is_open()

    def telemetry(self) -> McuTelemetry:
        with self._lock:
            return McuTelemetry(
                state=self._state,
                fault=self._fault,
                zone=self._zone,
                phase=self._phase,
                mcu_ms=self._mcu_ms,
                yaw_deg=self._yaw_deg,
                target_yaw_deg=self._target_yaw_deg,
                yaw_rate_dps=self._yaw_rate_dps,
                roll_deg=self._roll_deg,
                pitch_deg=self._pitch_deg,
                wheel_pwm=self._wheel_pwm,
                last_rx_t=self._last_rx_t,
                last_status_t=self._last_status_t,
                rx_bytes=self._rx_bytes,
                rx_lines=self._rx_lines,
                tx_turn_frames=self._tx_turn_frames,
                tx_ctrl_frames=self._tx_ctrl_frames,
                last_plow_deg=self._last_plow_deg,
                last_cam_deg=self._last_cam_deg,
                last_boot_line=self._last_boot_line,
                serial_err=self._serial_err,
            )

    def _clear_err(self, kind: str) -> None:
        """同方向通信恢复正常后清除错误，避免一次写超时让整场比赛停摆。"""
        if self._serial_err is not None and self._serial_err.startswith(kind):
            self._serial_err = None

    def _reopen(self) -> None:
        """重新打开掉线的串口；失败时保留错误信息，等下一轮再试。"""
        port = resolve_serial_port(self._serial_spec)
        try:
            ser = RawSerialPort(port, self.baud)
            if not ser.is_open():
                raise OSError(f"serial port not found: {self._serial_spec}")
        except Exception as exc:
            with self._lock:
                self._serial_err = f"OPEN: {exc}"
            return
        with self._lock:
            self._ser = ser
            self.port_name = port
            self._serial_err = None

    def recent_lines(self, n: int = 80) -> list[str]:
        with self._lock:
            n = max(1, min(2000, int(n)))
            return list(self._lines)[-n:]

    def send_turn_frame(
        self,
        valid: bool,
        turn_ready: bool,
        width_px: int,
        ybot_px: int,
        cx_err_px: int,
    ) -> bytes:
        with self._lock:
            pkt = pack_turn_frame(
                self._seq, valid, turn_ready, width_px, ybot_px, cx_err_px
            )
            self._seq = (self._seq + 1) & 0xFF
            if self._ser is not None and self._ser.is_open():
                try:
                    if self._ser.write(pkt):
                        self._tx_turn_frames += 1
                        self._clear_err("TX")
                except Exception as exc:
                    self._serial_err = f"TX: {exc}"
            return pkt

    def send_ctrl_frame(
        self,
        mode: int,
        speed_pwm: int,
        target_yaw_deg: float,
        plow_deg: int = SERVO_KEEP,
        cam_deg: int = SERVO_KEEP,
        *,
        allow_arrived_servo_only: bool = True,
    ) -> bytes:
        with self._lock:
            eff_mode = int(mode)
            # STM32 ARRIVED_STOP only updates servos when mode == SERVO_ONLY (not STOP).
            if (
                allow_arrived_servo_only
                and eff_mode == CTRL_MODE_STOP
                and self._state == "ARRIVED_STOP"
                and (plow_deg != SERVO_KEEP or cam_deg != SERVO_KEEP)
            ):
                eff_mode = CTRL_MODE_SERVO_ONLY
            yaw10 = int(round(wrap_yaw_deg(target_yaw_deg) * 10.0))
            pkt = pack_ctrl_frame(
                self._seq, eff_mode, speed_pwm, yaw10, plow_deg, cam_deg
            )
            self._seq = (self._seq + 1) & 0xFF
            if self._ser is not None and self._ser.is_open():
                try:
                    if self._ser.write(pkt):
                        self._tx_ctrl_frames += 1
                        self._clear_err("TX")
                        if plow_deg != SERVO_KEEP:
                            self._last_plow_deg = max(0, min(180, int(plow_deg)))
                        if cam_deg != SERVO_KEEP:
                            self._last_cam_deg = max(0, min(180, int(cam_deg)))
                except Exception as exc:
                    self._serial_err = f"TX: {exc}"
            return pkt

    def parse_line(self, text: str, now: float | None = None) -> McuTelemetry | None:
        """Feed one decoded ASCII line from STM32 (also usable directly in unit tests)."""
        t_now = time.monotonic() if now is None else float(now)
        clean = text.strip()
        if not clean:
            return None
        stamp = datetime.now().strftime("%H:%M:%S.%f")[:-3]
        entry = f"[{stamp}] {clean}"

        boot_cb = None
        status_cb = None
        prev_state = ""
        snap: McuTelemetry | None = None

        with self._lock:
            self._lines.append(entry)
            self._rx_lines += 1
            self._last_rx_t = t_now
            if "[S1] BOOT" in clean:
                self._last_boot_line = entry
                self._state = "UNKNOWN"
                self._fault = 0
                self._yaw_deg = 0.0
                boot_cb = self._on_boot
            m = RE_S1_STATUS.search(clean)
            if m:
                prev_state = self._state
                self._last_status_t = t_now
                self._mcu_ms = int(m.group(1))
                self._zone = int(m.group(2))
                self._state = m.group(3)
                self._fault = int(m.group(4))
                self._phase = int(m.group(5))
                self._yaw_deg = int(m.group(6)) * 0.1
                self._target_yaw_deg = int(m.group(7)) * 0.1
                if m.group(8) is not None:
                    self._yaw_rate_dps = int(m.group(8)) * 0.1
                    self._roll_deg = int(m.group(9)) * 0.1
                    self._pitch_deg = int(m.group(10)) * 0.1
                if m.group(11) is not None:
                    self._wheel_pwm = (int(m.group(11)), int(m.group(12)))
                snap = self.telemetry()
                status_cb = self._on_status

        if boot_cb is not None:
            boot_cb(t_now)
        if status_cb is not None and snap is not None:
            status_cb(t_now, snap, prev_state)
        return snap

    def _rx_loop(self) -> None:
        buf = bytearray()
        rx_errors = 0
        with open(self.log_path, "a", encoding="utf-8", buffering=1) as fp:
            while not self._stop_event.is_set():
                if self._ser is None or not self._ser.is_open():
                    if self._auto_reopen:
                        self._stop_event.wait(REOPEN_INTERVAL_S)
                        if not self._stop_event.is_set():
                            self._reopen()
                    else:
                        time.sleep(0.1)
                    continue
                try:
                    chunk = self._ser.read(256, timeout=0.05)
                except Exception as exc:
                    rx_errors += 1
                    with self._lock:
                        self._serial_err = f"RX: {exc}"
                        if self._auto_reopen and rx_errors >= RX_ERRORS_BEFORE_REOPEN:
                            self._ser.close()
                            buf.clear()
                            rx_errors = 0
                    time.sleep(0.2)
                    continue
                rx_errors = 0
                if chunk:
                    with self._lock:
                        self._clear_err("RX")
                if not chunk:
                    continue
                with self._lock:
                    self._rx_bytes += len(chunk)
                buf.extend(chunk)
                while b"\n" in buf:
                    nl = buf.index(b"\n")
                    raw_line = bytes(buf[:nl]).rstrip(b"\r")
                    del buf[: nl + 1]
                    text = raw_line.decode("ascii", errors="replace").strip()
                    if not text:
                        continue
                    stamp = datetime.now().strftime("%H:%M:%S.%f")[:-3]
                    entry = f"[{stamp}] {text}"
                    fp.write(entry + "\n")
                    self.parse_line(text)
                    if any(
                        tag in text
                        for tag in (
                            "[S1] BOOT",
                            "[S1] SUM",
                            "FAULT_STOP",
                            "ARRIVED_STOP",
                            "STAGE2_PILOT",
                        )
                    ):
                        print(f"[MCU] {entry}", flush=True)
