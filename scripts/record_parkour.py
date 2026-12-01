# Copyright (c) 2026-2027 zh
"""
内容：
    录制 Parkour teacher 在固定地形族与等级下的演示视频，逐族拼接为单个 mp4，
    画面内叠加地形名、等级、行进距离与失败标记。

用法：
    python scripts/record_parkour.py --checkpoint <teacher>/model.pt --output logs/videos/demo.mp4
    python scripts/record_parkour.py --checkpoint <teacher>/model.pt --output logs/videos/gap.mp4 \
        --families gap --level 8
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path
import sys

import imageio.v2 as imageio
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.tasks.locomotion.sdog_supermimic.rl.playback import make_playback

HEADER = 64
FONT_TITLE = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 30)
FONT_INFO = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 20)


# ---------- 画面叠加 ----------

def _overlay(frame: np.ndarray, family: str, level: int, distance: float, failed: bool, label: str) -> np.ndarray:
    """在画面上方叠加地形/等级/距离，失败时追加红色提示条。"""
    image = Image.fromarray(frame)
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, image.width, HEADER), fill=(0, 0, 0))
    draw.text((18, 12), family.replace("_", " ").upper(), font=FONT_TITLE, fill=(255, 255, 255))
    status = "FAILED" if failed else f"{distance:.1f} m"
    text = f"{label}  L{level}  {status}"
    draw.text((image.width - 18 - draw.textlength(text, font=FONT_INFO), 20), text, font=FONT_INFO,
              fill=(255, 255, 255))
    if failed:
        draw.rectangle((0, HEADER, 150, HEADER + 34), fill=(150, 0, 0))
        draw.text((14, HEADER + 4), "FAILED", font=FONT_INFO, fill=(255, 255, 255))
    return np.asarray(image)


# ---------- 单族录制 ----------

def _fix_terrain(adapter, family_id: int, level: int) -> None:
    """把全部播放大厅固定在指定地形族与等级，沿用评估脚本的出生原点。"""
    def fixed(ids):
        curriculum = adapter.terrain_curriculum
        curriculum.family_ids[ids] = family_id
        curriculum.levels[ids] = level
        terrain = adapter.raw_env.scene.terrain
        terrain.env_origins[ids] = curriculum.origins(ids)
        terrain.terrain_levels[ids] = level + adapter.map.row_offset
        terrain.terrain_types[ids] = family_id + adapter.map.rings

    adapter._set_origins = fixed


def _record_episode(env, policy, family: str, level: int, args, path: Path) -> tuple[bool, float]:
    """从固定地形起点跑到成功距离、失败或超步数，帧直接流式写入单个片段。"""
    adapter = env.adapter
    task = adapter.task
    label = f"scale {adapter.cfg.terrain.scale:g}  {args.label}"
    adapter.set_play_commands((args.speed, 0.0, 0.0))
    env.reset()
    start = task.world_position(adapter.get_state())[:, :2].clone()
    maximum, failed = 0.0, False
    writer = imageio.get_writer(path, fps=args.fps, codec="libx264", macro_block_size=None)
    try:
        for _ in range(args.steps):
            action = policy(env.get_observations())
            _, _, terminated, truncated, info = env.step(action)
            position = task.world_position(info["final_state"])[:, :2]
            distance = float(torch.linalg.norm(position - start, dim=-1)[0])
            maximum = max(maximum, distance)
            failed = failed or bool(terminated[0])
            writer.append_data(_overlay(env.render(), family, level, maximum, failed, label))
            if failed or bool(truncated[0]) or maximum >= args.success_distance:
                break
    finally:
        writer.close()
    return failed, maximum


# ---------- 拼接 ----------

def _concat(clips: list[Path], output: Path) -> None:
    """按录制顺序无损拼接片段，避免二次编码。"""
    listing = output.parent / "_concat.txt"
    listing.write_text("".join(f"file '{clip.resolve().as_posix()}'\n" for clip in clips), encoding="utf-8")
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-f", "concat", "-safe", "0",
                    "-i", str(listing), "-c", "copy", str(output)], check=True)
    listing.unlink()


# ---------- 主入口 ----------

def main() -> None:
    parser = argparse.ArgumentParser(description="Record a fixed-family Parkour teacher demo video.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--level", type=int, default=5)
    parser.add_argument("--families", nargs="+", default=None)
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--attempts", type=int, default=3)
    parser.add_argument("--speed", type=float, default=0.7)
    parser.add_argument("--success-distance", type=float, default=4.0)
    parser.add_argument("--fps", type=int, default=50)
    parser.add_argument("--label", default="solid stepping", help="画面右上角地形说明。")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--camera-distance", type=float, default=2.2)
    parser.add_argument("--camera-elevation", type=float, default=-20.0)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    env, policy = make_playback("SDog-SuperMimic-Parkour", checkpoint_file=args.checkpoint, agent="trained",
                                num_envs=1, device=args.device, render_mode="rgb_array",
                                video_height=args.height, video_width=args.width)
    camera = env.adapter.raw_env._offline_renderer._cam
    camera.distance = args.camera_distance
    camera.elevation = args.camera_elevation
    work = Path("logs/videos/_record_parkour")
    work.mkdir(parents=True, exist_ok=True)
    clips = []
    try:
        families = args.families if args.families is not None else list(dict.fromkeys(env.adapter.map.family_names))
        for family in families:
            _fix_terrain(env.adapter, env.adapter.map.family_names.index(family), args.level)
            best_path, best_distance, best_failed = None, -1.0, True
            for attempt in range(1, args.attempts + 1):
                path = work / f"{family}_{attempt}.mp4"
                failed, distance = _record_episode(env, policy, family, args.level, args, path)
                success = not failed and distance >= args.success_distance
                print(f"[INFO] {family} L{args.level} attempt={attempt} distance={distance:.2f} "
                      f"success={success}", flush=True)
                if success:
                    if best_path is not None:
                        best_path.unlink()
                    best_path, best_distance, best_failed = path, distance, False
                    break
                if distance > best_distance:
                    if best_path is not None:
                        best_path.unlink()
                    best_path, best_distance, best_failed = path, distance, True
                else:
                    path.unlink()
            clips.append(best_path)
            print(f"[INFO] kept {best_path.name} distance={best_distance:.2f} failed={best_failed}", flush=True)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        _concat(clips, args.output)
        print(f"[INFO] WROTE {args.output}", flush=True)
        shutil.rmtree(work)
    finally:
        env.close()


if __name__ == "__main__":
    main()
