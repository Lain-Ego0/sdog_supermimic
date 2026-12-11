# Copyright (c) 2026-2027 zh
"""
内容：
    视频录制共用工具：画面叠加、片段拼接与固定地形出生点。

用法：
    由 scripts/record_parkour.py 与 scripts/record_robocon2027.py 导入。
"""

from __future__ import annotations

from pathlib import Path
import subprocess

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HEADER = 64
FONT_PATH = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"  # 中文标签需要 CJK 字体
FONT_TITLE = ImageFont.truetype(FONT_PATH, 30)
FONT_INFO = ImageFont.truetype(FONT_PATH, 20)


def overlay(frame: np.ndarray, title: str, status: str, failed: bool) -> np.ndarray:
    """在画面上方叠加标题与状态，失败时追加红色提示条。"""
    image = Image.fromarray(frame)
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, image.width, HEADER), fill=(0, 0, 0))
    draw.text((18, 12), title.upper(), font=FONT_TITLE, fill=(255, 255, 255))
    draw.text((image.width - 18 - draw.textlength(status, font=FONT_INFO), 20), status, font=FONT_INFO,
              fill=(255, 255, 255))
    if failed:
        draw.rectangle((0, HEADER, 150, HEADER + 34), fill=(150, 0, 0))
        draw.text((14, HEADER + 4), "FAILED", font=FONT_INFO, fill=(255, 255, 255))
    return np.asarray(image)


def concat(clips: list[Path], output: Path) -> None:
    """按录制顺序无损拼接片段，避免二次编码。"""
    listing = output.parent / "_concat.txt"
    listing.write_text("".join(f"file '{clip.resolve().as_posix()}'\n" for clip in clips), encoding="utf-8")
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-f", "concat", "-safe", "0",
                    "-i", str(listing), "-c", "copy", str(output)], check=True)
    listing.unlink()


def fix_terrain(adapter, family_id: int, level: int, approach: float = 0.0) -> None:
    """固定地形族/等级与入口前助跑；出生 z 按出生点局部地表取值。"""
    def fixed(ids):
        curriculum = adapter.terrain_curriculum
        curriculum.family_ids[ids] = family_id
        curriculum.levels[ids] = level
        terrain = adapter.raw_env.scene.terrain
        entry = curriculum.origins(ids)
        spawn = entry.clone()
        if approach != 0.0:
            spawn[:, 0] -= approach
            spawn[:, 2] = adapter.surface.height(spawn[:, :2])
            adapter.approach[ids] = approach
            adapter.spawn_offset[ids, 0] = approach
            adapter.spawn_offset[ids, 2] = entry[:, 2] - spawn[:, 2]
        else:
            adapter.spawn_offset[ids] = 0
        terrain.env_origins[ids] = spawn
        terrain.terrain_levels[ids] = level + adapter.map.row_offset
        terrain.terrain_types[ids] = family_id + adapter.map.rings

    adapter._set_origins = fixed
