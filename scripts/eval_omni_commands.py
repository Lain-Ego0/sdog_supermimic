# Copyright (c) 2026-2027 zh
"""
内容：
    在平地族上给教师固定的 W/S/A/D/Q/E 速度指令，统计机体坐标系实测速度与指令的跟踪误差。

用法：
    python scripts/eval_omni_commands.py --checkpoint <teacher>/model_5000.pt \
        --output logs/experiments/robocon2027_omni_probe_commands.json
    python scripts/eval_omni_commands.py --checkpoint <old_teacher>/model_20000.pt \
        --output logs/experiments/robocon2027_forward_teacher_commands.json --steps 150
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.tasks.locomotion.sdog_supermimic.rl.checkpoints import checkpoint_actor, load_playback_source
from src.tasks.locomotion.sdog_supermimic.rl.transition_adapter import SdogTransitionAdapter

# 与 Web 遥操作按键一致：W/S 前后、A/D 横移、Q/E 偏航。
COMMANDS = (
    ("W", (0.6, 0.0, 0.0)),
    ("S", (-0.4, 0.0, 0.0)),
    ("A", (0.0, 0.4, 0.0)),
    ("D", (0.0, -0.4, 0.0)),
    ("Q", (0.0, 0.0, 0.6)),
    ("E", (0.0, 0.0, -0.6)),
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fixed-command velocity tracking check on flat terrain.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--steps", type=int, default=150)
    parser.add_argument("--warmup", type=int, default=40, help="统计前丢弃的起步控制步数。")
    parser.add_argument("--family", default="flat")
    parser.add_argument("--level", type=int, default=None, help="地形行；缺省为最后一行规则尺寸。")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    source = load_playback_source("SDog-SuperMimic-Robocon2027", args.checkpoint)
    actor, _ = checkpoint_actor(source.checkpoint)
    actor = actor.to(args.device)
    cfg = source.cfg
    cfg.env.num_envs = args.num_envs
    cfg.terrain.curriculum = False
    cfg.reset.base_offset = {"pose_range": {"x": (0.0, 0.0), "y": (0.0, 0.0), "z": (0.0, 0.02),
                                            "yaw": (0.0, 0.0)}, "velocity_range": {}}
    env = SdogTransitionAdapter(cfg, device=args.device, play=True, no_terminations=True)
    robot = env.raw_env.scene["robot"]
    family_id = env.map.family_names.index(args.family)
    level = env.map.rows - 1 if args.level is None else args.level
    original_set_origins = env._set_origins

    def fixed(ids, base_set_origins=original_set_origins):
        curriculum = env.terrain_curriculum
        curriculum.family_ids[ids] = family_id
        curriculum.levels[ids] = level
        base_set_origins(ids)

    env._set_origins = fixed
    rows = []
    for index, (label, command) in enumerate(COMMANDS):
        torch.manual_seed(args.seed * 1000 + index)
        env.set_play_commands(command)
        state = env.reset()
        history = env.task.observe(state)[:, None].expand(-1, cfg.env.num_obs_history, -1).contiguous()
        samples = []
        for step in range(args.steps):
            with torch.no_grad():
                action = actor(history, env.task.actor_heightmap(state), env.task.actor_mask(state))
            result = env.step(action)
            state = result.next_state
            history = torch.cat((history[:, 1:], env.task.observe(state)[:, None]), 1)
            if step >= args.warmup:
                linear = robot.data.root_link_lin_vel_b[:, :2]
                samples.append(torch.stack((linear[:, 0], linear[:, 1], robot.data.root_link_ang_vel_b[:, 2]), -1))
        measured = torch.cat(samples)
        mean = measured.mean(0)
        std = measured.std(0)
        row = {"command": label, "target": list(command), "mean": mean.tolist(), "std": std.tolist(),
               "abs_error": (mean - measured.new_tensor(command)).abs().tolist()}
        rows.append(row)
        print(f"{label} target=({command[0]:+.2f},{command[1]:+.2f},{command[2]:+.2f}) "
              f"mean=({mean[0]:+.2f},{mean[1]:+.2f},{mean[2]:+.2f}) "
              f"std=({std[0]:.2f},{std[1]:.2f},{std[2]:.2f})", flush=True)
    env.close()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"checkpoint": str(args.checkpoint), "family": args.family,
                                       "level": level, "steps": args.steps, "warmup": args.warmup,
                                       "num_envs": args.num_envs, "rows": rows}, indent=2), encoding="utf-8")
    print(f"wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
