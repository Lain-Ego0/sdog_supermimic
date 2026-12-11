# Copyright (c) 2026-2027 zh
"""
内容：
    复现场景诊断蒸馏学生通过障碍后的机身俯仰、高度与速度，定位前倾来源。

用法：
    python -B scripts/diagnose_distill_pitch.py --checkpoint <student> --family wall
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.record_distill import _heading_command
from src.config.sdog.robocon2027_obstacles import FORWARD_RANGES
from src.tasks.locomotion.sdog_supermimic.config.loading import load_task_config
from src.tasks.locomotion.sdog_supermimic.mdp.reference_rotations import quat_to_mat
from src.tasks.locomotion.sdog_supermimic.rl.distill_playback import (
    ProofDistillPlayEnv,
    _PlaybackDistillAdapter,
    checkpoint_student,
)
from src.tasks.locomotion.sdog_supermimic.rl.transition_adapter import SdogTransitionAdapter

FAMILIES = ("frame", "wall", "gully", "gully_ramp", "pit", "tires", "stepping", "plank")
SEEDS = {"frame": (9, 1), "wall": (9, 0), "gully": (9, 0), "gully_ramp": (9, 0),
         "pit": (9, 0), "tires": (9, 0), "stepping": (4, 2), "plank": (9, 1)}


def _pitch(robot) -> float:
    rotation = quat_to_mat(robot.data.root_link_quat_w[0:1])[0]
    return float(torch.asin((-rotation[2, 0]).clamp(-1.0, 1.0)))


def main() -> None:
    parser = argparse.ArgumentParser(description="Diagnose body pitch after PROOF depth student obstacle crossing.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--family", choices=FAMILIES, default=None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pre-steps", type=int, default=100)
    parser.add_argument("--post-steps", type=int, default=100)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--post-speed", type=float, default=None,
                        help="通过后继续行走的速度；缺省沿用该障碍命令。")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    student = checkpoint_student(checkpoint).to(args.device)
    cfg, _ = load_task_config(args.checkpoint.parent / "task_config.json")
    adapter = _PlaybackDistillAdapter(cfg, device=args.device, play=True, num_envs=1)
    env = ProofDistillPlayEnv(adapter, student)
    base_set_origins = SdogTransitionAdapter._set_origins
    families = (args.family,) if args.family else FAMILIES
    results = {}
    try:
        for family_index, family in enumerate(FAMILIES):
            if family not in families:
                continue
            level, attempt = SEEDS[family]
            speed = sum(FORWARD_RANGES[family]) / 2

            def fixed(ids, family_id=adapter.map.family_names.index(family), level=level):
                adapter.terrain_curriculum.family_ids[ids] = family_id
                adapter.terrain_curriculum.levels[ids] = level
                base_set_origins(adapter, ids)

            adapter._set_origins = fixed
            torch.manual_seed(family_index * 1000 + level * 10 + attempt)
            adapter.set_play_commands(torch.zeros((1, 3), device=env.device))
            env.reset()
            for _ in range(args.pre_steps):
                observations = env.get_observations()
                with torch.no_grad():
                    action, _ = student.forward_with_context(
                        observations["history"].flatten(1), observations["depth_image"])
                env.step(action)
            adapter.set_play_commands(_heading_command(speed, 0.0, adapter.raw_env.scene["robot"].data.heading_w))
            pass_step = None
            traces = []
            for step in range(args.steps):
                adapter.set_play_commands(_heading_command(
                    speed, 0.0, adapter.raw_env.scene["robot"].data.heading_w))
                observations = env.get_observations()
                with torch.no_grad():
                    action, _ = student.forward_with_context(
                        observations["history"].flatten(1), observations["depth_image"])
                observations, _, terminated, truncated, info = env.step(action)
                pitch = _pitch(adapter.raw_env.scene["robot"])
                height = float(adapter.task.world_position(info["final_state"])[0, 2])
                traces.append({"step": step, "pitch": pitch, "height": height,
                               "x": float(adapter.task.world_position(info["final_state"])[0, 0])})
                if bool(adapter.task.course_success(info["final_state"])[0]):
                    pass_step = step
                    break
                if bool(terminated[0]) or bool(truncated[0]):
                    break
            post = []
            if pass_step is not None:
                post_speed = speed if args.post_speed is None else args.post_speed
                for _ in range(args.post_steps):
                    adapter.set_play_commands(_heading_command(
                        post_speed, 0.0, adapter.raw_env.scene["robot"].data.heading_w))
                    observations = env.get_observations()
                    with torch.no_grad():
                        action, _ = student.forward_with_context(
                            observations["history"].flatten(1), observations["depth_image"])
                    observations, _, terminated, truncated, info = env.step(action)
                    post.append({"pitch": _pitch(adapter.raw_env.scene["robot"]),
                                 "height": float(adapter.task.world_position(info["final_state"])[0, 2])})
                    if bool(terminated[0]) or bool(truncated[0]):
                        break
            pitches = [row["pitch"] for row in post]
            results[family] = {
                "level": level, "attempt": attempt, "passed": pass_step is not None,
                "pass_step": pass_step,
                "pitch_at_pass": traces[-1]["pitch"] if traces else None,
                "post_max_pitch": max(pitches) if pitches else None,
                "post_min_pitch": min(pitches) if pitches else None,
                "post_mean_pitch": sum(pitches) / len(pitches) if pitches else None,
                "post_height_mean": sum(row["height"] for row in post) / len(post) if post else None,
                "post": post,
                "trace": traces,
            }
            print(f"[DIAG] {family} L{level} passed={pass_step is not None} pass_step={pass_step} "
                  f"pitch_pass={results[family]['pitch_at_pass']} "
                  f"post_pitch_mean={results[family]['post_mean_pitch']} "
                  f"post_pitch_max={results[family]['post_max_pitch']}", flush=True)
    finally:
        env.close()
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"[INFO] wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
