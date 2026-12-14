# Copyright (c) 2026-2027 zh
"""
内容：
    为每个 ROBOCON2027 障碍单独录制学生成功通过视频；每条视频前后各保留约两秒。

用法：
    python -B scripts/record_distill_obstacles.py \
        --checkpoint logs/proof_distill/实验目录/student_7000.pt \
        --output-dir logs/videos/distill_obstacles --device cuda:0
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import imageio.v2 as imageio
import torch

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.record_distill import _overlay
from scripts.trajectory import heading_command
from src.config.sdog.robocon2027_obstacles import FORWARD_RANGES
from src.tasks.locomotion.sdog_supermimic.config.loading import load_task_config
from src.tasks.locomotion.sdog_supermimic.rl.distill_playback import (
    ProofDistillPlayEnv,
    _PlaybackDistillAdapter,
    checkpoint_student,
)
from src.tasks.locomotion.sdog_supermimic.rl.transition_adapter import SdogTransitionAdapter

FAMILIES = ("frame", "wall", "gully", "gully_ramp", "pit", "tires", "stepping", "plank")


def _status(frame: np.ndarray, depth: torch.Tensor, title: str, status: str) -> np.ndarray:
    return _overlay(frame, depth, title, status)


def main() -> None:
    parser = argparse.ArgumentParser(description="Record one successful video per ROBOCON2027 obstacle.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--families", nargs="+", default=list(FAMILIES))
    parser.add_argument("--max-level", type=int, default=9)
    parser.add_argument("--min-level", type=int, default=0)
    parser.add_argument("--attempts", type=int, default=4)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--pre-steps", type=int, default=100, help="障碍前静止/接近画面帧数（50 fps 下两秒）。")
    parser.add_argument("--post-steps", type=int, default=100, help="通过后继续播放帧数（50 fps 下两秒）。")
    parser.add_argument("--post-speed", type=float, default=None,
                        help="通过后继续行走速度；缺省沿用障碍命令，0 表示停下观察。")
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
    args.output_dir.mkdir(parents=True, exist_ok=True)
    recorded = []
    try:
        for family_index, family in enumerate(args.families):
            speed = sum(FORWARD_RANGES[family]) / 2
            success_clip = None
            for level in range(args.max_level, args.min_level - 1, -1):
                for attempt in range(args.attempts):
                    torch.manual_seed(args.seed * 100000 + family_index * 1000 + level * 10 + attempt)

                    def fixed(ids, family_id=adapter.map.family_names.index(family), level=level):
                        adapter.terrain_curriculum.family_ids[ids] = family_id
                        adapter.terrain_curriculum.levels[ids] = level
                        base_set_origins(adapter, ids)

                    adapter._set_origins = fixed
                    adapter.set_play_commands(torch.zeros((1, 3), device=env.device))
                    env.reset()
                    frames = []
                    # 前两秒：在原地保持零指令，给障碍前留出完整观察窗口。
                    for _ in range(args.pre_steps):
                        observations = env.get_observations()
                        with torch.no_grad():
                            action, context = student.forward_with_context(
                                observations["history"].flatten(1), observations["depth_image"])
                        observations, _, terminated, truncated, _ = env.step(action)
                        frames.append(_status(adapter.raw_env.render(), observations["depth_image"],
                                              f"{family.upper()}  L{level}  |  {args.checkpoint.stem}",
                                              f"pre-roll  gate={float(context['gate'].mean()):.2f}  "
                                              f"depth_valid={float(observations['depth_valid_mask'].mean()):.0f}"))
                        if bool(terminated[0]) or bool(truncated[0]):
                            break
                    adapter.set_play_commands(heading_command(
                        speed, 0.0, adapter.raw_env.scene["robot"].data.heading_w))
                    passed = False
                    failed = False
                    pass_frame = None
                    for step in range(args.steps):
                        adapter.set_play_commands(heading_command(
                            speed, 0.0, adapter.raw_env.scene["robot"].data.heading_w))
                        observations = env.get_observations()
                        with torch.no_grad():
                            action, context = student.forward_with_context(
                                observations["history"].flatten(1), observations["depth_image"])
                        observations, _, terminated, truncated, info = env.step(action)
                        passed = bool(adapter.task.course_success(info["final_state"])[0])
                        failed = bool(terminated[0]) or bool(truncated[0])
                        pass_frame = _status(adapter.raw_env.render(), observations["depth_image"],
                                             f"{family.upper()}  L{level}  |  {args.checkpoint.stem}",
                                             f"step {step:03d}  gate={float(context['gate'].mean()):.2f}  "
                                             f"depth_valid={float(observations['depth_valid_mask'].mean()):.0f}  "
                                             f"{'PASS' if passed else 'FAILED' if failed else 'RUNNING'}")
                        frames.append(pass_frame)
                        if passed or failed:
                            break
                    if not passed:
                        continue
                    # 后两秒：继续向前走；若提前失败，用 PASS 帧补齐两秒。
                    post_played = 0
                    post_speed = speed if args.post_speed is None else args.post_speed
                    for post in range(args.post_steps):
                        adapter.set_play_commands(heading_command(
                            post_speed, 0.0, adapter.raw_env.scene["robot"].data.heading_w))
                        observations = env.get_observations()
                        with torch.no_grad():
                            action, _ = student.forward_with_context(
                                observations["history"].flatten(1), observations["depth_image"])
                        observations, _, terminated, truncated, _ = env.step(action)
                        frames.append(_status(adapter.raw_env.render(), observations["depth_image"],
                                              f"{family.upper()}  L{level}  |  {args.checkpoint.stem}",
                                              f"post-roll {post:03d}  vx={post_speed:.2f}  PASS"))
                        post_played += 1
                        if bool(terminated[0]) or bool(truncated[0]):
                            break
                    while post_played < args.post_steps:
                        frames.append(frames[-1])
                        post_played += 1
                    success_clip = (level, attempt + 1, frames)
                    break
                if success_clip is not None:
                    break
            if success_clip is None:
                print(f"[WARN] {family}: no success at L{args.max_level}..L{args.min_level}; skipped", flush=True)
                continue
            level, attempt, frames = success_clip
            output = args.output_dir / f"{args.checkpoint.stem}_{family}_L{level}.mp4"
            writer = imageio.get_writer(output, fps=args.fps, codec="libx264", macro_block_size=None)
            for frame in frames:
                writer.append_data(frame)
            writer.close()
            print(f"[OK] {family}: L{level} attempt={attempt} frames={len(frames)} -> {output}", flush=True)
            recorded.append(output)
    finally:
        env.close()

    print(f"[INFO] recorded {len(recorded)} obstacle videos in {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
