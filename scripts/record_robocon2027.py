# Copyright (c) 2026-2027 zh
"""
内容：
    录制 ROBOCON2027 各障碍的演示视频：固定地形族与规则尺寸行（默认 rows-1），
    默认按该族/该行的 meta 采样助跑距离，逐族挑选规则判定通过的片段并拼接为单个 mp4。

用法：
    python scripts/record_robocon2027.py --checkpoint <teacher>/model_20000.pt \
        --output logs/videos/robocon2027_obstacles.mp4 --level 9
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


def _record_episode(env, policy, family: str, level: int, args, path: Path, proxy: bool) -> tuple[bool, float, bool]:
    """从固定地形起点跑到规则通过、失败或超步数，帧直接流式写入单个片段。"""
    adapter = env.adapter
    task = adapter.task
    speed = sum(FORWARD_RANGES[family]) / 2
    label = f"{LABELS[family]}  L{level}"
    env.reset()
    start = task.world_position(adapter.get_state())[:, :2].clone()
    maximum, failed, passed = 0.0, False, False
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
            reached = bool(task.course_success(info["final_state"])[0]) or (
                family == "flat" and distance >= args.success_distance)
            passed = reached and not proxy
            status = "PASS" if passed else ("PROXY" if reached else "")
            writer.append_data(overlay(env.render(), f"ROBOCON2027  {family}",
                                       f"{label}  {maximum:.2f} m  {status}", failed))
            if failed or bool(truncated[0]) or reached or (
                    family == "flat" and maximum >= args.success_distance):
                break
    finally:
        writer.close()
    return failed, maximum, passed


def main() -> None:
    parser = argparse.ArgumentParser(description="Record a fixed-family ROBOCON2027 demo video.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--level", type=int, default=None,
                        help="难度行；默认规则尺寸行 rows-1。")
    parser.add_argument("--approach", type=float, default=None,
                        help="入口前助跑距离（米）；缺省按该族/该行的 meta 采样。")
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
    level = args.level if args.level is not None else env.adapter.map.rows - 1
    if level < 0 or level >= env.adapter.map.rows:
        raise ValueError(f"--level {level} out of range for asset with {env.adapter.map.rows} rows")
    clips = []
    try:
        families = args.families if args.families is not None else list(dict.fromkeys(env.adapter.map.family_names))
        for family in families:
            family_id = env.adapter.map.family_names.index(family)
            if args.approach is None:
                low = float(env.adapter.task.rules.approach_low[level, family_id])
                high = float(env.adapter.task.rules.approach_high[level, family_id])
                approach = low + float(torch.rand(1)) * (high - low)
            else:
                approach = args.approach
            proxy = bool(env.adapter.task.rules.proxy[level, family_id])
            print(f"[INFO] {family} L{level} approach={approach:.2f} m proxy={proxy}", flush=True)
            fix_terrain(env.adapter, family_id, level, approach)
            best_path, best_distance, best_failed = None, -1.0, True
            for attempt in range(1, args.attempts + 1):
                path = work / f"{family}_{attempt}.mp4"
                failed, distance, passed = _record_episode(env, policy, family, level, args, path, proxy)
                success = passed and not failed
                print(f"[INFO] {family} L{level} attempt={attempt} distance={distance:.2f} "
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
