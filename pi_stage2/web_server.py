"""Lightweight HTTP dashboard, MJPEG annotated stream, and REST control API."""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import socket
import threading
import time
from typing import Any, Protocol
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

from .vision_pipeline import (
    CID_BLUE_ZONE,
    CID_CASUALTY,
    CID_CORE,
    CID_HAZARD,
    CID_ORDINARY,
    CID_RED_ZONE,
    GRAY_CLOSED,
    GRAY_HIGH_MASK,
    GRAY_OPEN,
    ZONE_CIDS,
    safe_zone_bay_bounds,
)

CLASS_COLORS = {
    CID_ORDINARY: (40, 225, 40),
    CID_CORE: (230, 230, 230),
    CID_CASUALTY: (0, 145, 255),
    CID_HAZARD: (255, 220, 40),
    CID_RED_ZONE: (60, 60, 255),
    CID_BLUE_ZONE: (255, 95, 40),
}


class RuntimeApp(Protocol):
    stop_event: Any

    def status(self) -> dict[str, Any]: ...
    def latest_jpeg(self) -> tuple[int, bytes | None]: ...
    def get_raw_frame_for_export(self) -> tuple[int, np.ndarray | None, str | None]: ...
    def recent_mcu_lines(self, n: int) -> list[str]: ...
    def list_logs(self, limit: int) -> list[dict[str, Any]]: ...
    def read_log(self, filename: str, n: int) -> tuple[bool, str, list[str]]: ...
    def handle_estop(self) -> tuple[int, dict[str, Any]]: ...
    def handle_config(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]: ...
    def handle_pilot(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]: ...


def render_annotated_jpeg(
    raw_frame: np.ndarray,
    dets: list[dict],
    cv_blobs: list[dict],
    class_names: list[str],
    *,
    low_cam: bool,
    plow_closed: bool,
    hud_lines: list[str],
    jpeg_quality: int = 80,
) -> bytes | None:
    """Draw detections, safe-zone divider + LEFT(SUPPLY)/RIGHT(CASUALTY) bays, gray pocket, and HUD."""
    frame = raw_frame.copy()
    fh, fw = frame.shape[:2]

    if low_cam:
        poly = GRAY_CLOSED if plow_closed else GRAY_OPEN
        cv2.polylines(frame, [np.array(poly, dtype=np.int32)], True, (0, 235, 255), 2, cv2.LINE_AA)
    elif not plow_closed:
        cv2.polylines(frame, [np.array(GRAY_HIGH_MASK, dtype=np.int32)], True, (90, 90, 90), 1, cv2.LINE_AA)

    if not low_cam and cv_blobs:
        for bl in cv_blobs:
            bx1, by1 = max(0, int(bl["x1"])), max(0, int(bl["y1"]))
            bx2, by2 = min(fw - 1, int(bl["x2"])), min(fh - 1, int(bl["y2"]))
            cv2.rectangle(frame, (bx1, by1), (bx2, by2), (255, 0, 255), 2)
            cv2.drawMarker(
                frame,
                (int(round(float(bl["cx"]))), int(round(float(bl["cy"])))),
                (255, 0, 255),
                cv2.MARKER_CROSS,
                16,
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                f"PILE A={bl['area']} N={bl.get('est_blocks', 0)}",
                (bx1, max(18, by1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 0, 255),
                2,
                cv2.LINE_AA,
            )

    for d in dets:
        cid = int(d["cid"])
        color = CLASS_COLORS.get(cid, (60, 220, 90))
        thick = 3 if cid in (CID_HAZARD, CID_RED_ZONE, CID_BLUE_ZONE) else 2
        x1, y1, x2, y2 = int(d["x1"]), int(d["y1"]), int(d["x2"]), int(d["y2"])
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thick)
        name = class_names[cid] if 0 <= cid < len(class_names) else str(cid)
        tag = "[GEO]" if d.get("source") == "geo" else f"{float(d.get('score', 0.0)):.2f}"
        cv2.putText(
            frame,
            f"{name} {tag}",
            (x1, max(18, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            color,
            2,
            cv2.LINE_AA,
        )
        if cid in ZONE_CIDS:
            _, _, div_x, fallback = safe_zone_bay_bounds(d, CID_ORDINARY)
            dx = int(round(div_x))
            div_color = (0, 255, 255) if not fallback else (180, 180, 180)
            cv2.line(frame, (dx, y1), (dx, y2), div_color, 2, cv2.LINE_AA)
            cv2.putText(
                frame,
                "L:SUP",
                (x1 + 6, min(fh - 6, y2 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (120, 255, 120),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                "R:CAS",
                (min(fw - 60, dx + 6), min(fh - 6, y2 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (80, 190, 255),
                1,
                cv2.LINE_AA,
            )

    # Top translucent HUD bar
    if hud_lines:
        bar_h = 10 + 22 * len(hud_lines)
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (fw, bar_h), (15, 18, 24), -1)
        cv2.addWeighted(overlay, 0.62, frame, 0.38, 0, frame)
        for idx, line in enumerate(hud_lines):
            cv2.putText(
                frame,
                line,
                (12, 22 + idx * 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.56,
                (235, 242, 248),
                1,
                cv2.LINE_AA,
            )

    ok, enc = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, int(jpeg_quality)])
    return enc.tobytes() if ok else None


HTML_DASHBOARD = """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>GC Stage-2 Vision & Control</title>
<style>
body{margin:0;font-family:system-ui,-apple-system,sans-serif;background:#0f141c;color:#e6edf3;display:grid;grid-template-columns:minmax(0,2fr) minmax(320px,1fr);gap:12px;padding:12px}
@media(max-width:960px){body{grid-template-columns:1fr}}
.card{background:#161d27;border:1px solid #283344;border-radius:10px;padding:12px}
img{width:100%;border-radius:8px;background:#000;display:block}
h3{margin:0 0 8px;font-size:15px;color:#8cc4ff}
.row{display:flex;flex-wrap:wrap;gap:6px;margin:6px 0;align-items:center}
button{background:#233145;color:#eef;border:1px solid #384d6b;border-radius:6px;padding:6px 10px;cursor:pointer;font-size:13px}
button:hover{background:#2f4360}
.estop{background:#b91c1c;border-color:#ef4444;font-weight:700;padding:8px 16px}
.estop:hover{background:#dc2626}
.active{background:#1d4ed8;border-color:#60a5fa}
pre{background:#0b0f16;border:1px solid #222d3d;border-radius:6px;padding:8px;max-height:220px;overflow:auto;font-size:12px;margin:6px 0 0;white-space:pre-wrap}
.kv{display:grid;grid-template-columns:120px 1fr;gap:4px 8px;font-size:13px}
.k{color:#8b9ab0}
</style></head><body>
<div class="card">
  <img src="/stream" alt="live stream">
  <div class="row" style="margin-top:8px">
    <button class="estop" onclick="post('/api/estop',{})">E-STOP 急停</button>
    <button id="btnAuto" onclick="toggleAuto()">切换自动/手动</button>
    <button id="btnRed" onclick="setCfg({alliance:'red'})">红方 RED</button>
    <button id="btnBlue" onclick="setCfg({alliance:'blue'})">蓝方 BLUE</button>
    <a href="/api/raw_frame.png" target="_blank"><button type="button">抓拍原图 PNG</button></a>
  </div>
</div>
<div style="display:flex;flex-direction:column;gap:12px">
  <div class="card">
    <h3>实时遥测</h3>
    <div id="kv" class="kv"></div>
  </div>
  <div class="card">
    <h3>舵机标定（手动模式生效）</h3>
    <div class="row">
      <button onclick="setCalib(true,105,null)">U7 高位 105°</button>
      <button onclick="setCalib(true,160,null)">U7 低位 160°</button>
      <button onclick="setCalib(false,null,null)">退出标定</button>
    </div>
    <div class="row">
      <button onclick="setCalib(true,null,63)">U8 全开 63°</button>
      <button onclick="setCalib(true,null,75)">U8 预抬 75°</button>
      <button onclick="setCalib(true,null,84)">U8 巡航 84°</button>
      <button onclick="setCalib(true,null,88)">U8 合框 88°</button>
    </div>
    <div class="row">
      <label>U7:</label><input id="sU7" type="range" min="40" max="175" value="105" oninput="vU7.textContent=this.value" onchange="setCalib(true,+this.value,null)"><span id="vU7">105</span>°
      <label style="margin-left:10px">U8:</label><input id="sU8" type="range" min="45" max="110" value="84" oninput="vU8.textContent=this.value" onchange="setCalib(true,null,+this.value)"><span id="vU8">84</span>°
    </div>
  </div>
  <div class="card">
    <h3>手动单步点动</h3>
    <div class="row">
      <button onclick="pilot(1,8500,0,0.45)">前进 0.45s</button>
      <button onclick="pilot(1,-11200,0,0.45)">后退 0.45s</button>
      <button onclick="pilot(2,0,30,0.9)">左转 +30°</button>
      <button onclick="pilot(2,0,-30,0.9)">右转 -30°</button>
    </div>
  </div>
  <div class="card">
    <h3>最近 MCU 日志</h3>
    <pre id="logs">加载中...</pre>
  </div>
</div>
<script>
let lastStatus={};
async function post(url,body){
  const r=await fetch(url,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
  return r.json();
}
function setCfg(body){post('/api/config',body).then(refresh);}
function toggleAuto(){setCfg({auto_stage2:!lastStatus.auto_stage2});}
function setCalib(active,u7,u8){
  const body={calib_active:active};
  if(u7!==null) body.u7_cam_deg=u7;
  if(u8!==null) body.u8_plow_deg=u8;
  setCfg(body);
}
function pilot(mode,pwm,dyaw,dur){
  const yaw=(lastStatus.mcu?.yaw_deg||0)+dyaw;
  post('/api/pilot',{mode,speed_pwm:pwm,target_yaw_deg:yaw,duration_s:dur}).then(refresh);
}
async function refresh(){
  try{
    const s=await (await fetch('/api/status')).json();
    lastStatus=s;
    const m=s.mcu||{}, f=s.fsm||{};
    document.getElementById('btnRed').className=s.alliance==='red'?'active':'';
    document.getElementById('btnBlue').className=s.alliance==='blue'?'active':'';
    document.getElementById('btnAuto').textContent=s.auto_stage2?'当前: 自动 AUTO (切手动)':'当前: 手动 MANUAL (切自动)';
    const rows=[
      ['FPS / 延迟', `${s.cam_fps} cam / ${s.infer_fps} infer (${s.infer_p50_ms} ms)`],
      ['阵营 / 模式', `${(s.alliance||'').toUpperCase()} / ${s.auto_stage2?'AUTO':'MANUAL'} (剩余 ${s.match_remaining_s}s)`],
      ['MCU 状态', `${m.state} z=${m.zone} flt=${m.fault} yaw=${m.yaw_deg}°`],
      ['Stage-2 FSM', `${f.state}:${f.phase} (${f.reason})`],
      ['得分统计', `绿=${f.delivered_ordinary} 周期=${JSON.stringify(f.completed_cycles||{})} 撞散=${f.ram_count}/${f.ram_max}`],
      ['异常', `暂停=${f.hold_reason||'无'} 串口=${m.serial_err||'正常'} 相机=${s.cam_err||'正常'} 丢帧异常=${s.loop_errors}`],
      ['舵机角度', `U7=${m.last_cam_deg}°  U8=${m.last_plow_deg}°  calib=${s.calib_active}`],
    ];
    document.getElementById('kv').innerHTML=rows.map(([k,v])=>`<div class="k">${k}</div><div>${v}</div>`).join('');
  }catch(e){}
}
async function refreshLogs(){
  try{
    const d=await (await fetch('/api/mcu_log?n=25')).json();
    document.getElementById('logs').textContent=(d.lines||[]).join('\\n');
  }catch(e){}
}
setInterval(refresh,400);
setInterval(refreshLogs,1200);
refresh(); refreshLogs();
</script></body></html>"""


def make_handler(app: RuntimeApp):
    page_bytes = HTML_DASHBOARD.encode("utf-8")

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def setup(self):
            super().setup()
            try:
                self.request.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass

        def log_message(self, fmt, *args):
            pass

        def _send_json(self, payload: dict[str, Any], code: int = HTTPStatus.OK) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            parsed = urlparse(self.path)
            path = parsed.path
            qs = parse_qs(parsed.query)

            if path in ("/", "/index.html"):
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(page_bytes)))
                self.end_headers()
                self.wfile.write(page_bytes)
                return

            if path == "/api/status":
                self._send_json(app.status())
                return

            if path == "/api/raw_frame.png":
                fid, raw, err = app.get_raw_frame_for_export()
                if err == "manual_idle_required":
                    self._send_json({"ok": False, "error": err}, HTTPStatus.CONFLICT)
                    return
                if err is not None or raw is None:
                    self._send_json({"ok": False, "error": err or "no_fresh_frame"}, HTTPStatus.SERVICE_UNAVAILABLE)
                    return
                ok, png = cv2.imencode(".png", raw)
                if not ok:
                    self._send_json({"ok": False, "error": "png_encode_failed"}, HTTPStatus.INTERNAL_SERVER_ERROR)
                    return
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Disposition", f'attachment; filename="raw_{fid}.png"')
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(png.nbytes))
                self.end_headers()
                self.wfile.write(png.tobytes())
                return

            if path == "/api/mcu_log":
                n = int(qs.get("n", ["60"])[0])
                lines = app.recent_mcu_lines(n)
                if qs.get("fmt", ["json"])[0] == "txt":
                    body = ("\n".join(lines) + ("\n" if lines else "")).encode("utf-8")
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/plain; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self._send_json({"ok": True, "lines": lines})
                return

            if path == "/api/logs":
                filename = qs.get("file", [""])[0]
                if not filename:
                    limit = int(qs.get("limit", ["30"])[0])
                    self._send_json({"ok": True, "files": app.list_logs(limit)})
                    return
                n = int(qs.get("n", ["300"])[0])
                ok, path_str, lines = app.read_log(filename, n)
                if not ok:
                    self._send_json({"ok": False, "error": "log_not_found"}, HTTPStatus.NOT_FOUND)
                    return
                self._send_json({"ok": True, "file": filename, "path": path_str, "lines": lines})
                return

            if path == "/stream":
                self.close_connection = True
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Connection", "close")
                self.end_headers()
                last_id = -1
                try:
                    while not app.stop_event.is_set():
                        jpg_id, jpg = app.latest_jpeg()
                        if jpg is not None and jpg_id != last_id:
                            last_id = jpg_id
                            self.wfile.write(
                                b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                + str(len(jpg)).encode("ascii")
                                + b"\r\n\r\n"
                                + jpg
                                + b"\r\n"
                            )
                            self.wfile.flush()
                        else:
                            time.sleep(0.015)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    return
                return

            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self):
            path = urlparse(self.path).path
            try:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                body = json.loads(raw.decode("utf-8") or "{}")
            except (ValueError, UnicodeDecodeError) as exc:
                self._send_json({"ok": False, "error": f"invalid_json: {exc}"}, HTTPStatus.BAD_REQUEST)
                return
            if not isinstance(body, dict):
                self._send_json({"ok": False, "error": "json_object_required"}, HTTPStatus.BAD_REQUEST)
                return

            if path == "/api/estop":
                code, resp = app.handle_estop()
                self._send_json(resp, code)
                return
            handler = {"/api/config": app.handle_config, "/api/pilot": app.handle_pilot}.get(path)
            if handler is not None:
                try:
                    code, resp = handler(body)
                except (TypeError, ValueError) as exc:
                    code, resp = HTTPStatus.BAD_REQUEST, {"ok": False, "error": f"invalid_value: {exc}"}
                self._send_json(resp, code)
                return

            self.send_error(HTTPStatus.NOT_FOUND)

    return Handler


class WebServer:
    """Managed threaded HTTP server wrapper."""

    def __init__(self, app: RuntimeApp, host: str = "0.0.0.0", port: int = 8765) -> None:
        self.host = host
        self.port = int(port)
        ThreadingHTTPServer.allow_reuse_address = True
        ThreadingHTTPServer.daemon_threads = True
        self.httpd = ThreadingHTTPServer((self.host, self.port), make_handler(app))
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._thread = threading.Thread(
            target=self.httpd.serve_forever, daemon=True, name="web-server"
        )
        self._thread.start()

    def serve_forever(self) -> None:
        self.httpd.serve_forever()

    def close(self) -> None:
        try:
            self.httpd.shutdown()
        except Exception:
            pass
        try:
            self.httpd.server_close()
        except Exception:
            pass


def list_log_files(directories: list[Path], limit: int = 30) -> list[dict[str, Any]]:
    """List recent .log / .jsonl files across configured log directories."""
    entries: list[tuple[float, Path]] = []
    for d in directories:
        if not d.exists():
            continue
        for p in d.iterdir():
            if p.is_file() and p.suffix in (".log", ".jsonl"):
                try:
                    entries.append((p.stat().st_mtime, p))
                except OSError:
                    pass
    entries.sort(key=lambda item: item[0], reverse=True)
    out: list[dict[str, Any]] = []
    for mtime, p in entries[: max(1, min(100, int(limit)))]:
        out.append({"name": p.name, "size": p.stat().st_size, "mtime": round(mtime, 1)})
    return out


def read_log_tail(directories: list[Path], filename: str, n: int = 300) -> tuple[bool, str, list[str]]:
    """Safely read the last N lines of a log file by basename (no path traversal)."""
    clean = Path(filename).name
    if not clean or clean != filename:
        return False, "", []
    for d in directories:
        cand = d / clean
        if cand.is_file():
            try:
                lines = cand.read_text(encoding="utf-8", errors="replace").splitlines()
                return True, str(cand), lines[-max(1, min(2000, int(n))) :]
            except OSError:
                return False, "", []
    return False, "", []
