# Copyright (c) 2026-2027 zh
"""
内容：
    诊断教师在同一障碍与指令下的机身俯仰，用于对照蒸馏学生通过后的前倾。

用法：
    python -B scripts/diagnose_teacher_pitch.py \
        --checkpoint logs/supermimic/.../model_20000.pt --output logs/verification/teacher_pitch.json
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
from src.tasks.locomotion.sdog_supermimic.mdp.reference_rotations import quat_to_mat
from src.tasks.locomotion.sdog_supermimic.rl.checkpoints import checkpoint_actor, load_playback_source
from src.tasks.locomotion.sdog_supermimic.rl.transition_adapter import SdogTransitionAdapter

FAMILIES = ("frame", "wall", "gully", "gully_ramp", "pit", "tires", "stepping", "plank")
SEEDS = {"frame": (9, 1), "wall": (9, 0), "gully": (9, 0), "gully_ramp": (9, 0),
         "pit": (9, 0), "tires": (9, 0), "stepping": (4, 2), "plank": (9, 1)}


def _pitch(robot) -> float:
    rotation = quat_to_mat(robot.data.root_link_quat_w[0:1])[0]
    return float(torch.asin((-rotation[2, 0]).clamp(-1.0, 1.0)))


def main() -> None:
    parser = argparse.ArgumentParser(description="Diagnose teacher body pitch after obstacle crossing.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--families", nargs="+", default=list(FAMILIES))
    parser.add_argument("--pre-steps", type=int, default=100)
    parser.add_argument("--post-steps", type=int, default=100)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    source = load_playback_source("SDog-SuperMimic-Robocon2027", args.checkpoint)
    actor, _ = checkpoint_actor(source.checkpoint)
    actor = actor.to(args.device)
    cfg = source.cfg
    cfg.env.num_envs = 1
    cfg.terrain.curriculum = False
    env = SdogTransitionAdapter(cfg, device=args.device, play=True, num_envs=1)
    base_set_origins = SdogTransitionAdapter._set_origins
    results = {}
    try:
        for family_index, family in enumerate(FAMILIES):
            if family not in args.families:
                continue
            level, attempt = SEEDS[family]
            speed = sum(FORWARD_RANGES[family]) / 2

            def fixed(ids, family_id=env.map.family_names.index(family), level=level):
                env.terrain_curriculum.family_ids[ids] = family_id
                env.terrain_curriculum.levels[ids] = level
                base_set_origins(env, ids)

            env._set_origins = fixed
            torch.manual_seed(family_index * 1000 + level * 10 + attempt)
            env.set_play_commands(torch.zeros((1, 3), device=env.device))
            state = env.reset()
            history = env.task.observe(state)[:, None].expand(-1, env.task.spec.history_length, -1).contiguous()
            for _ in range(args.pre_steps):
                with torch.no_grad():
                    action = actor(history, env.task.actor_heightmap(state), env.task.actor_mask(state))
                result = env.step(action)
                state = result.next_state
                history = torch.cat((history[:, 1:], env.task.observe(state)[:, None]), 1)
            env.set_play_commands(_heading_command(speed, 0.0, env.raw_env.scene["robot"].data.heading_w))
            pass_step = None
            trace = []
            for step in range(args.steps):
                env.set_play_commands(_heading_command(
                    speed, 0.0, env.raw_env.scene["robot"].data.heading_w))
                with torch.no_grad():
                    action = actor(history, env.task.actor_heightmap(state), env.task.actor_mask(state))
                result = env.step(action)
                state = result.next_state
                trace.append({"step": step, "pitch": _pitch(env.raw_env.scene["robot"]),
                              "height": float(env.task.world_position(result.final_state)[0, 2])})
                if bool(env.task.course_success(result.final_state)[0]):
                    pass_step = step
                    history = torch.cat((history[:, 1:], env.task.observe(state)[:, None]), 1)
                    break
                done = result.terminated | result.truncated
                history = torch.cat((history[:, 1:], env.task.observe(state)[:, None]), 1)
                if done.any():
                    break
            post = []
            if pass_step is not None:
                for _ in range(args.post_steps):
                    env.set_play_commands(_heading_command(
                        speed, 0.0, env.raw_env.scene["robot"].data.heading_w))
                    with torch.no_grad():
                        action = actor(history, env.task.actor_heightmap(state), env.task.actor_mask(state))
                    result = env.step(action)
                    state = result.next_state
                    post.append({"pitch": _pitch(env.raw_env.scene["robot"]),
                                 "height": float(env.task.world_position(result.final_state)[0, 2])})
                    done = result.terminated | result.truncated
                    history = torch.cat((history[:, 1:], env.task.observe(state)[:, None]), 1)
                    if done.any():
                        break
            pitches = [row["pitch"] for row in post]
            results[family] = {
                "level": level, "passed": pass_step is not None, "pass_step": pass_step,
                "pitch_at_pass": trace[-1]["pitch"] if trace else None,
                "post_max_pitch": max(pitches) if pitches else None,
                "post_mean_pitch": sum(pitches) / len(pitches) if pitches else None,
                "post_height_mean": sum(row["height"] for row in post) / len(post) if post else None,
                "post": post,
            }
            print(f"[TEACHER] {family} L{level} passed={pass_step is not None} pass_step={pass_step} "
                  f"pitch_pass={results[family]['pitch_at_pass']} "
                  f"post_pitch_mean={results[family]['post_mean_pitch']} "
                  f"post_pitch_max={results[family]['post_max_pitch']}", flush=True)
    finally:
        env.close()
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"[INFO] wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
