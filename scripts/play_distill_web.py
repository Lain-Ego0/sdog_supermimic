# Copyright (c) 2026-2027 zh
"""
内容：
    在完整 ROBOCON2027 场地上运行深度蒸馏学生，提供类似 ROBOCON-Legged-Map 的
    HTTP + 浏览器键盘遥操作页面：服务端渲染 3D 画面与实时深度，浏览器只收 MJPEG。

用法：
    python -B scripts/play_distill_web.py --checkpoint <student>.pt --device cuda:0 --port 8080

打开 http://localhost:8080 ，直接按 W/A/S/D/Q/E，空格停车。
"""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import sys
import threading
from types import SimpleNamespace
import time
from urllib.parse import urlparse

import torch
from PIL import Image

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.record_distill import _overlay
from src.tasks.locomotion.sdog_supermimic.config.loading import load_task_config
from src.tasks.locomotion.sdog_supermimic.rl.distill_playback import (
    ProofDistillPlayEnv,
    _PlaybackDistillAdapter,
    checkpoint_student,
)

WEB = Path(__file__).resolve().parent / "web_distill"
FIELD_ASSET = "src/assets/terrains/robocon2027_field.npz"
KEY_MAP = {
    "KeyW": "w", "KeyS": "s", "KeyA": "a", "KeyD": "d",
    "KeyQ": "q", "KeyE": "e", "Space": "space",
}


class TeleopState:
    """保存浏览器按键并生成机体速度指令。"""

    def __init__(self):
        self._lock = threading.Lock()
        self._keys: set[str] = set()
        self._command = (0.0, 0.0, 0.0)
        self._step = 0
        self._fps = 0.0
        self._status = "RUNNING"
        self._depth_valid = 1.0
        self._yaw = 0.0
        self._position = (0.0, 0.0, 0.0)
        self._reset = False

    def set_keys(self, keys: list[str]) -> None:
        with self._lock:
            if "space" in keys:
                self._keys.clear()
            else:
                self._keys = {key for key in keys if key in {"w", "a", "s", "d", "q", "e"}}
            vx = 0.6 * (("w" in self._keys) - ("s" in self._keys))
            vy = 0.2 * (("a" in self._keys) - ("d" in self._keys))
            wz = 0.6 * (("q" in self._keys) - ("e" in self._keys))
            self._command = (float(vx), float(vy), float(wz))

    def request_reset(self) -> None:
        with self._lock:
            self._reset = True

    def take_reset(self) -> bool:
        with self._lock:
            reset, self._reset = self._reset, False
            return reset

    def command(self) -> tuple[float, float, float]:
        with self._lock:
            return self._command

    def update(self, *, step: int, fps: float, status: str, depth_valid: float,
               yaw: float, position: tuple[float, float, float]) -> None:
        with self._lock:
            self._step = step
            self._fps = fps
            self._status = status
            self._depth_valid = depth_valid
            self._yaw = yaw
            self._position = position

    def snapshot(self) -> dict:
        with self._lock:
            return {"step": self._step, "fps": self._fps, "status": self._status,
                    "command": self._command, "depth_valid": self._depth_valid,
                    "yaw": self._yaw, "position": self._position}


class FrameBuffer:
    """向 MJPEG 客户端发布最新帧。"""

    def __init__(self):
        self._lock = threading.Lock()
        self._frame = b""
        self._id = 0

    def publish(self, frame: bytes) -> None:
        with self._lock:
            self._frame = frame
            self._id += 1

    def latest(self) -> tuple[bytes, int]:
        with self._lock:
            return self._frame, self._id


class _Handler(BaseHTTPRequestHandler):
    server_version = "SDogDistillWeb/1.0"

    def log_message(self, fmt: str, *args) -> None:
        return

    @property
    def app(self):
        return self.server.app

    def _json(self, payload: dict, code: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _file(self, path: Path, content_type: str) -> None:
        body = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path == "/":
            return self._file(WEB / "index.html", "text/html; charset=utf-8")
        if path == "/stream.mjpg":
            return self._stream()
        if path == "/api/state":
            return self._json(self.app.teleop.snapshot())
        if path.startswith("/static/"):
            target = (WEB / path.removeprefix("/static/")).resolve()
            target.relative_to(WEB.resolve())
            content_type = {".js": "application/javascript", ".css": "text/css"}[target.suffix]
            return self._file(target, content_type)
        self.send_error(404)

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        if path == "/api/keys":
            length = min(int(self.headers["Content-Length"]), 8192)
            payload = json.loads(self.rfile.read(length))
            self.app.teleop.set_keys([str(key) for key in payload["keys"]])
            return self._json({"ok": True})
        if path == "/api/reset":
            self.app.teleop.request_reset()
            return self._json({"ok": True})
        self.send_error(404)

    def _stream(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        last_id = -1
        try:
            while True:
                frame, frame_id = self.app.frames.latest()
                if frame_id == last_id or not frame:
                    time.sleep(0.01)
                    continue
                last_id = frame_id
                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: ")
                self.wfile.write(str(len(frame)).encode())
                self.wfile.write(b"\r\n\r\n")
                self.wfile.write(frame)
                self.wfile.write(b"\r\n")
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            return


class _NoopManager:
    """指令由键盘状态直接写入 adapter，禁用 Viser 的滑杆覆盖。"""

    def update(self) -> bool:
        return False


def _field_config(cfg) -> None:
    cfg.env.num_envs = 1
    cfg.terrain.asset_path = str(Path(__file__).resolve().parents[1] / FIELD_ASSET)
    cfg.terrain.arrive_exit = False
    cfg.terrain.use_terrace_termination = False
    cfg.terrain.curriculum = False
    cfg.viewer.distance = 4.5
    cfg.viewer.elevation = -30.0
    cfg.viewer.azimuth = 90.0
    cfg.reset.base_offset = {
        "pose_range": {"x": (0.0, 0.0), "y": (0.0, 0.0), "z": (0.01, 0.05), "yaw": (0.0, 0.0)},
        "velocity_range": {},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Full-field S-Dog depth student web teleop.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    student = checkpoint_student(checkpoint).to(args.device)
    cfg, _ = load_task_config(args.checkpoint.parent / "task_config.json")
    _field_config(cfg)
    adapter = _PlaybackDistillAdapter(
        cfg, device=args.device, play=True, num_envs=1, render_mode="rgb_array",
        video_height=args.height, video_width=args.width,
    )
    env = ProofDistillPlayEnv(adapter, student)
    env.command_manager = _NoopManager()
    env.reset()

    teleop = TeleopState()
    frames = FrameBuffer()
    server = ThreadingHTTPServer(("0.0.0.0", args.port), _Handler)
    server.app = SimpleNamespace(teleop=teleop, frames=frames)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"[INFO] Web UI: http://localhost:{args.port}", flush=True)
    print("[INFO] Keys: W/S forward-back, A/D lateral, Q/E yaw, Space stop", flush=True)

    step = 0
    fps = 0.0
    fps_started = time.perf_counter()
    fps_last_step = 0
    last_render_step = -2
    try:
        while True:
            if teleop.take_reset():
                env.reset()
                adapter.set_play_commands((0.0, 0.0, 0.0))
                step = 0
                last_render_step = -2
            command = teleop.command()
            adapter.set_play_commands(command)
            observations = env.get_observations()
            with torch.no_grad():
                action = student(observations["history"].flatten(1), observations["depth_image"])
            observations, _, terminated, truncated, _ = env.step(action)
            step += 1
            status = "RESET" if bool(terminated[0]) or bool(truncated[0]) else "RUNNING"
            if step - last_render_step >= 2:
                last_render_step = step
                frame = adapter.raw_env.render()
                overlay = _overlay(
                    frame, observations["depth_image"],
                    f"FULL FIELD  |  DEPTH STUDENT  |  step {step}",
                    f"vx={command[0]:.2f}  vy={command[1]:.2f}  wz={command[2]:.2f}  "
                    f"depth_valid={float(observations['depth_valid_mask'].mean()):.0f}",
                )
                buffer = io.BytesIO()
                Image.fromarray(overlay).save(buffer, format="JPEG", quality=85)
                frames.publish(buffer.getvalue())
            now = time.perf_counter()
            if now - fps_started >= 0.5:
                fps = (step - fps_last_step) / (now - fps_started)
                fps_last_step = step
                fps_started = now
            state = adapter.get_state()
            position = adapter.task.world_position(state)[0]
            teleop.update(step=step, fps=fps, status=status,
                          depth_valid=float(observations["depth_valid_mask"].mean()),
                          yaw=float(adapter.task.yaw(state)[0]),
                          position=(float(position[0]), float(position[1]), float(position[2])))
            elapsed = time.perf_counter() - now
            if elapsed < 0.02:
                time.sleep(0.02 - elapsed)
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        env.close()


if __name__ == "__main__":
    main()
