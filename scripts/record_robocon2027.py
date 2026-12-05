# Copyright (c) 2026-2027 zh
"""
内容：
    录制 ROBOCON2027 各障碍的演示视频：固定地形族与规则等级（规则尺寸单行，默认 L0），
    逐族挑选最佳片段并拼接为单个 mp4，画面叠加障碍名、等级、行进距离与通过/失败。

用法：
    python scripts/record_robocon2027.py --checkpoint <teacher>/model_20000.pt \
        --output logs/videos/robocon2027_obstacles.mp4 --level 0
    python scripts/record_robocon2027.py --checkpoint <frame_skill>/model_4000.pt \
        --families frame --output logs/videos/robocon2027_frame.mp4
"""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import sys

import imageio.v2 as imageio
import torch

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from record_common import concat, fix_terrain, overlay
from src.config.sdog.robocon2027_obstacles import FORWARD_RANGES, LABELS
from src.tasks.locomotion.sdog_supermimic.rl.playback import make_playback

SUCCESS_DISTANCE_M = 3.2


def _heading_command(speed: float, target_yaw: float, yaw: torch.Tensor) -> torch.Tensor:
    """速度命令 + 航向保持：与评估脚本一致，避免初值偏航造成横向漂移。"""
    error = torch.atan2(torch.sin(target_yaw - yaw), torch.cos(target_yaw - yaw))
    return torch.stack((torch.full_like(yaw, speed), torch.zeros_like(yaw), (0.8 * error).clamp(-0.3, 0.3)), -1)


def _record_episode(env, policy, family: str, level: int, args, path: Path) -> tuple[bool, float]:
    """从固定地形起点跑到通过距离、失败或超步数，帧直接流式写入单个片段。"""
    adapter = env.adapter
    task = adapter.task
    speed = sum(FORWARD_RANGES[family]) / 2
    label = f"{LABELS[family]}  L{level}"
    env.reset()
    start = task.world_position(adapter.get_state())[:, :2].clone()
    maximum, failed = 0.0, False
    writer = imageio.get_writer(path, fps=args.fps, codec="libx264", macro_block_size=None)
    try:
        for _ in range(args.steps):
            adapter.set_play_commands(_heading_command(speed, 0.0, adapter.raw_env.scene["robot"].data.heading_w))
            action = policy(env.get_observations())
            _, _, terminated, truncated, info = env.step(action)
            position = task.world_position(info["final_state"])[:, :2]
            distance = float(torch.linalg.norm(position - start, dim=-1)[0])
            maximum = max(maximum, distance)
            failed = failed or bool(terminated[0])
            writer.append_data(overlay(env.render(), f"ROBOCON2027  {family}", f"{label}  {maximum:.2f} m", failed))
            if failed or bool(truncated[0]) or maximum >= args.success_distance:
                break
    finally:
        writer.close()
    return failed, maximum


def main() -> None:
    parser = argparse.ArgumentParser(description="Record a fixed-family ROBOCON2027 demo video.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--level", type=int, default=0)
    parser.add_argument("--families", nargs="+", default=None)
    parser.add_argument("--steps", type=int, default=700)
    parser.add_argument("--attempts", type=int, default=3)
    parser.add_argument("--success-distance", type=float, default=SUCCESS_DISTANCE_M)
    parser.add_argument("--fps", type=int, default=50)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--camera-distance", type=float, default=2.4)
    parser.add_argument("--camera-elevation", type=float, default=-22.0)
    parser.add_argument("--keep-clips", action="store_true", help="保留逐族片段（用于自定义拼接顺序）。")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    env, policy = make_playback("SDog-SuperMimic-Robocon2027", checkpoint_file=args.checkpoint, agent="trained",
                                num_envs=1, device=args.device, render_mode="rgb_array",
                                video_height=args.height, video_width=args.width)
    camera = env.adapter.raw_env._offline_renderer._cam
    camera.distance = args.camera_distance
    camera.elevation = args.camera_elevation
    work = Path("logs/videos/_record_robocon2027")
    work.mkdir(parents=True, exist_ok=True)
    clips = []
    try:
        families = args.families if args.families is not None else list(dict.fromkeys(env.adapter.map.family_names))
        for family in families:
            fix_terrain(env.adapter, env.adapter.map.family_names.index(family), args.level)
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
        concat(clips, args.output)
        print(f"[INFO] WROTE {args.output}", flush=True)
        if args.keep_clips:
            for clip in clips:
                print(f"[INFO] clip {clip}", flush=True)
        else:
            shutil.rmtree(work)
    finally:
        env.close()


if __name__ == "__main__":
    main()
