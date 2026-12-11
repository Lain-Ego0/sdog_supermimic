# Copyright (c) 2026-2027 zh
"""
内容：
    录制 PROOF 深度学生播放视频，画面内实时叠加当前深度图、门控与深度有效性。

用法：
    python -B scripts/record_distill.py --checkpoint logs/proof_distill/实验目录/student_7000.pt \
        --output logs/videos/distill_play_depth.mp4 --device cuda:0
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import imageio.v2 as imageio
import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config.sdog.robocon2027_obstacles import FORWARD_RANGES
from src.tasks.locomotion.sdog_supermimic.config.loading import load_task_config
from src.tasks.locomotion.sdog_supermimic.rl.distill_playback import (
    ProofDistillPlayEnv,
    _PlaybackDistillAdapter,
    checkpoint_student,
)
from src.tasks.locomotion.sdog_supermimic.rl.transition_adapter import SdogTransitionAdapter

PANEL = (320, 176)


def _font(size: int):
    return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", size)


def _depth_panel(depth: torch.Tensor) -> Image.Image:
    image = depth[0, -1].detach().cpu().numpy()
    image = np.clip(image, 0.0, 1.0)
    color = (matplotlib.colormaps["turbo"](image)[..., :3] * 255).astype(np.uint8)
    return Image.fromarray(color).resize(PANEL, Image.Resampling.NEAREST)


def _overlay(frame: np.ndarray, depth: torch.Tensor, title: str, status: str) -> np.ndarray:
    image = Image.fromarray(frame)
    draw = ImageDraw.Draw(image)
    width = image.width
    draw.rectangle((0, 0, width, 52), fill=(0, 0, 0))
    draw.text((18, 8), title, font=_font(26), fill=(255, 255, 255))
    draw.text((18, 58), status, font=_font(20), fill=(255, 255, 255))
    panel = Image.new("RGB", (PANEL[0] + 8, PANEL[1] + 32), (0, 0, 0))
    panel.paste(_depth_panel(depth), (4, 28))
    ImageDraw.Draw(panel).text((6, 4), "realtime depth (near=blue, far=red)", font=_font(13), fill=(255, 255, 255))
    image.paste(panel, (width - panel.width - 10, 82))
    return np.asarray(image)


def _heading_command(speed: float, target_yaw: float, yaw: torch.Tensor) -> torch.Tensor:
    error = torch.atan2(torch.sin(target_yaw - yaw), torch.cos(target_yaw - yaw))
    return torch.stack((torch.full_like(yaw, speed), torch.zeros_like(yaw), (0.8 * error).clamp(-0.3, 0.3)), -1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Record successful PROOF depth student obstacle traversals with live depth inset.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--families", nargs="+", default=["flat", "frame", "wall", "gully", "gully_ramp", "tires"])
    parser.add_argument("--level", type=int, default=9)
    parser.add_argument("--steps", type=int, default=700)
    parser.add_argument("--attempts", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=50)
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    student = checkpoint_student(checkpoint).to(args.device)
    cfg, _ = load_task_config(args.checkpoint.parent / "task_config.json")
    adapter = _PlaybackDistillAdapter(
        cfg, device=args.device, play=True, num_envs=1, render_mode="rgb_array",
        video_height=args.height, video_width=args.width,
    )
    env = ProofDistillPlayEnv(adapter, student)
    camera = adapter.raw_env._offline_renderer._cam
    camera.distance = 2.2
    camera.elevation = -18.0
    base_set_origins = SdogTransitionAdapter._set_origins
    clips = []
    try:
        for family_index, family in enumerate(args.families):
            family_id = adapter.map.family_names.index(family)
            level = min(args.level, adapter.map.rows - 1)

            def fixed(ids, family_id=family_id, level=level):
                adapter.terrain_curriculum.family_ids[ids] = family_id
                adapter.terrain_curriculum.levels[ids] = level
                base_set_origins(adapter, ids)

            adapter._set_origins = fixed
            speed = sum(FORWARD_RANGES[family]) / 2
            task = adapter.task
            best = None
            for attempt in range(args.attempts):
                torch.manual_seed(args.seed * 100000 + family_index * 1000 + attempt)
                adapter.set_play_commands((speed, 0.0, 0.0))
                env.reset()
                adapter.set_play_commands((speed, 0.0, 0.0))
                frames, passed, failed = [], False, False
                for step in range(args.steps):
                    adapter.set_play_commands(_heading_command(
                        speed, 0.0, adapter.raw_env.scene["robot"].data.heading_w))
                    observations = env.get_observations()
                    with torch.no_grad():
                        action, context = student.forward_with_context(
                            observations["history"].flatten(1), observations["depth_image"])
                    observations, _, terminated, truncated, info = env.step(action)
                    passed = bool(task.course_success(info["final_state"])[0])
                    failed = bool(terminated[0]) or bool(truncated[0])
                    status = (f"step {step:03d}  vx={speed:.2f}  gate={float(context['gate'].mean()):.2f}  "
                              f"depth_valid={float(observations['depth_valid_mask'].mean()):.0f}  "
                              f"{'PASS' if passed else 'FAILED' if failed else 'RUNNING'}")
                    frames.append(_overlay(adapter.raw_env.render(), observations["depth_image"],
                                           f"{family.upper()}  L{level}  |  {args.checkpoint.stem}  "
                                           f"attempt {attempt + 1}", status))
                    if passed or failed:
                        break
                print(f"[INFO] {family} attempt={attempt + 1} passed={passed} failed={failed} "
                      f"frames={len(frames)}", flush=True)
                if passed:
                    frames.extend([frames[-1]] * 25)
                    clips.append(frames)
                    break
                if best is None or len(frames) > len(best):
                    best = frames
            else:
                print(f"[WARN] {family}: no successful attempt; skipped", flush=True)
    finally:
        env.close()

    if not clips:
        raise RuntimeError("No successful obstacle traversal recorded")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(args.output, fps=args.fps, codec="libx264", macro_block_size=None)
    for clip in clips:
        for frame in clip:
            writer.append_data(frame)
    writer.close()
    print(f"[INFO] wrote {args.output} frames={sum(len(clip) for clip in clips)} "
          f"clips={len(clips)}", flush=True)


if __name__ == "__main__":
    main()
