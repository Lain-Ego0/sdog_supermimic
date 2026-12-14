# Copyright (c) 2026-2027 zh
"""
内容：
    浏览器 web play 的本地静态服务：只暴露页面、打包产物、生成资产、机器人网格与 npm 依赖，
    并补齐 wasm MIME 与跨源隔离响应头（ONNX Runtime Web 的多线程 wasm 需要）。

用法：
    python -B tools/web_play/serve.py --port 8091
    然后打开 http://localhost:8091
"""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

WEB = Path(__file__).resolve().parent
ROOT = WEB.parents[1]
MESH_ROOT = ROOT / "src/assets/robots/sdog/xmls/meshes"
MIME = {".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8",
        ".js": "application/javascript; charset=utf-8", ".mjs": "application/javascript; charset=utf-8",
        ".json": "application/json; charset=utf-8", ".wasm": "application/wasm",
        ".onnx": "application/octet-stream", ".obj": "text/plain; charset=utf-8",
        ".map": "application/json; charset=utf-8", ".png": "image/png", ".svg": "image/svg+xml"}


def _resolve(path: str) -> Path:
    """把 URL 映射到允许暴露的文件，越界路径直接报错。"""
    if path in ("/", "/index.html"):
        return WEB / "index.html"
    if path.startswith("/dist/"):
        target = WEB / path.lstrip("/")
    elif path.startswith("/assets/"):
        target = WEB / path.lstrip("/")
    elif path.startswith("/meshes/"):
        target = MESH_ROOT / path.removeprefix("/meshes/")
    elif path.startswith("/vendor/"):
        target = WEB / "node_modules" / path.removeprefix("/vendor/")
    elif path.startswith("/styles.css"):
        target = WEB / "styles.css"
    else:
        raise FileNotFoundError(path)
    resolved = target.resolve()
    allowed = (WEB.resolve(), MESH_ROOT.resolve())
    if not any(resolved.is_relative_to(base) for base in allowed):
        raise FileNotFoundError(path)
    return resolved


class Handler(BaseHTTPRequestHandler):
    server_version = "SDogWebPlay/1.0"

    def log_message(self, fmt: str, *args) -> None:
        return

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path == "/favicon.ico":
            self.send_response(204)
            self.end_headers()
            return
        try:
            target = _resolve(path)
            body = target.read_bytes()
        except FileNotFoundError:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", MIME.get(target.suffix, "application/octet-stream"))
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header("Cross-Origin-Resource-Policy", "cross-origin")
        self.end_headers()
        self.wfile.write(body)


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve the in-browser S-Dog policy playground.")
    parser.add_argument("--port", type=int, default=8091)
    args = parser.parse_args()
    server = ThreadingHTTPServer(("0.0.0.0", args.port), Handler)
    print(f"[INFO] Web play: http://localhost:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
