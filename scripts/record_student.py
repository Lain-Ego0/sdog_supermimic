# Copyright (c) 2026-2027 zh
"""
内容：
    录制 S-Dog PROOF depth student 的 sim 闭环视频，并在画面内叠加深度图。

用法：
    python scripts/record_student.py --student logs/student/student.pt \
        --teacher <teacher>/model_10000.pt --output logs/videos/student_clean.mp4
    python scripts/record_student.py ... --corrupt --output logs/videos/student_corrupt.mp4
"""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import sys

import imageio.v2 as imageio
import matplotlib
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agents.proof_student.data import corrupt_depth, preprocess_depth
from agents.proof_student.model import DepthStudent
from src.config.sdog.sdog_supermimic_config import SdogCfg
from src.tasks.locomotion.sdog_supermimic.rl.checkpoints import checkpoint_actor
from src.tasks.locomotion.sdog_supermimic.rl.playback import make_playback

FAMILIES = (("gap", 5, "GAP"), ("climb", 5, "CLIMB"), ("hurdle", 5, "HURDLE"),
            ("stairs_inv_high_straight", 5, "HIGH INVERTED STAIRS"),
            ("stairs_30", 5, "STAIRS"), ("slope", 5, "SLOPE"))
PANEL = (300, 156)


def _font(size: int):
    try:
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", size)
    except OSError:
        return ImageFont.load_default()


def _depth_image(depth: torch.Tensor) -> Image.Image:
    image = depth[0].detach().cpu().numpy()
    # 训练输入是固定 [0.1,2.0] 归一化，直接显示对比度很低；这里只做逐帧自动对比度用于可视化。
    image = (image - image.min()) / (image.max() - image.min() + 1e-6)
    color = (matplotlib.colormaps["inferno"](np.clip(image, 0.0, 1.0))[..., :3] * 255).astype(np.uint8)
    return Image.fromarray(color).resize(PANEL, Image.Resampling.NEAREST)


def _overlay(frame: np.ndarray, depth: torch.Tensor, title: str, status: str, corrupted: bool) -> np.ndarray:
    image = Image.fromarray(frame)
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 1280, 48), fill=(0, 0, 0))
    draw.text((18, 8), f"{title}  {status.split('|')[0]}  {'CORRUPTED DEPTH' if corrupted else 'CLEAN DEPTH'}",
              font=_font(28), fill=(255, 255, 255))
    panel = Image.new("RGB", (PANEL[0] + 8, PANEL[1] + 34), (0, 0, 0))
    panel.paste(_depth_image(depth), (4, 30))
    ImageDraw.Draw(panel).text((6, 4), "depth input (auto contrast)", font=_font(14), fill=(255, 255, 255))
    image.paste(panel, (1280 - panel.width - 10, 56))
    if "FAILED" in status:
        draw.rectangle((0, 48, 1280, 86), fill=(120, 0, 0))
        draw.text((18, 55), "FAILED", font=_font(24), fill=(255, 255, 255))
    return np.asarray(image)


def main() -> None:
    parser = argparse.ArgumentParser(description="Record a depth-student sim video with depth inset.")
    parser.add_argument("--student", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--corrupt", action="store_true")
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--allow-failure", action="store_true")
    args = parser.parse_args()

    work = Path("logs/videos/_record_student")
    work.mkdir(parents=True, exist_ok=True)
    shutil.copy2(args.teacher, work / "model.pt")
    config = __import__("json").loads((args.teacher.parent / "task_config.json").read_text())["config"]
    if "student" not in config:
        config["student"] = SdogCfg().to_dict()["student"]
    config["student"]["enabled"] = True
    (work / "task_config.json").write_text(__import__("json").dumps({"config": config}), encoding="utf-8")
    env, _ = make_playback("SDog-SuperMimic-Parkour", checkpoint_file=work / "model.pt", agent="trained",
                           num_envs=1, device=args.device, render_mode="rgb_array",
                           video_height=720, video_width=1280)
    adapter = env.adapter
    camera = adapter.raw_env.scene["depth_camera"]
    teacher, _ = checkpoint_actor(torch.load(args.teacher, map_location="cpu", weights_only=False))
    teacher = teacher.to(args.device)
    payload = torch.load(args.student, map_location="cpu", weights_only=True)
    student = DepthStudent(teacher, latent_dim=64, history=2).to(args.device)
    student.load_state_dict(payload["student"], strict=True)
    student.eval()

    clips = []
    for family, level, label in FAMILIES:
        for attempt in range(3):
            fid = adapter.map.family_names.index(family)
            def fixed(ids):
                curriculum = adapter.terrain_curriculum
                curriculum.family_ids[ids] = fid
                curriculum.levels[ids] = level
                terrain = adapter.raw_env.scene.terrain
                terrain.env_origins[ids] = curriculum.origins(ids)
                terrain.terrain_levels[ids] = level
                terrain.terrain_types[ids] = fid
            adapter._set_origins = fixed
            adapter.set_play_commands((0.7, 0.0, 0.0))
            env.reset()
            depth = preprocess_depth(camera.data.depth, adapter.cfg)
            depth_history = depth[:, None].expand(-1, 2, -1, -1).contiguous()
            if args.corrupt:
                depth_history, _ = corrupt_depth(depth_history, 1.0)
            start = adapter.raw_env.scene.env_origins[:, :2].clone()
            frames, max_distance, failed = [], 0.0, False
            try:
                for _ in range(args.steps):
                    observations = env.get_observations()
                    action, _, _, _, _ = student(observations["history"], depth_history, use_hysteresis=True)
                    observations, _, terminated, truncated, info = env.step(action)
                    frame = env.render()
                    status = f"L{level}|{'FAILED' if (failed or terminated[0]) else 'OK'}"
                    frames.append(_overlay(frame, depth_history[:, -1], label, status, args.corrupt))
                    world = adapter.task.world_position(info["final_state"])[:, :2]
                    max_distance = max(max_distance, float(torch.linalg.norm(world - start, dim=-1)[0]))
                    failed |= bool(terminated[0])
                    if terminated[0] or truncated[0]:
                        break
                    depth = preprocess_depth(camera.data.depth, adapter.cfg)
                    depth_history = torch.cat((depth_history[:, 1:], depth[:, None]), 1)
                    if args.corrupt:
                        depth_history, _ = corrupt_depth(depth_history, 1.0)
            finally:
                pass
            success = not failed and max_distance > 3.0 and len(frames) > 80
            print(f"{family} L{level}: failed={failed} dist={max_distance:.2f} frames={len(frames)}")
            if success or (args.corrupt and args.allow_failure and failed):
                clips.append(frames)
                break
            level = max(0, level - 1)
        else:
            print(f"skip {family}")
    env.close()
    if not clips:
        raise RuntimeError("No clips recorded")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(args.output, fps=50, codec="libx264", macro_block_size=None)
    for clip in clips:
        for frame in clip:
            writer.append_data(frame)
    writer.close()
    print(f"WROTE {args.output} frames={sum(len(clip) for clip in clips)}")


if __name__ == "__main__":
    main()
