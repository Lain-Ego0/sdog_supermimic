# Copyright (c) 2026-2027 zh
"""
内容：
    对 SuperMimic 粗糙地形检查点做逐级评测：固定地形等级，跑完整回合，统计跌倒与跟踪误差。

用法：
    uv run --no-sync python -B scripts/eval_rough_levels.py \
        --task SDog-SuperMimic-Rough \
        --checkpoint logs/supermimic/sdog_supermimic/<run>/model_20000.pt \
        --device cuda:0 --num-envs 64 --steps 1000
"""

import argparse
from pathlib import Path
import sys

import torch

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.tasks.locomotion import task_module


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--steps", type=int, default=1000)
    args = parser.parse_args()

    playback = task_module(args.task, "rl.playback")
    env, policy = playback.make_playback(args.task, checkpoint_file=args.checkpoint, agent="trained",
                                         num_envs=args.num_envs, device=args.device)
    adapter = env.adapter
    state = {"level": 0}

    def fixed_origins(ids):
        curriculum = adapter.terrain_curriculum
        curriculum.family_ids[ids] = torch.randint(adapter.map.cols, (ids.numel(),), device=adapter.device)
        curriculum.levels[ids] = state["level"]
        terrain = adapter.raw_env.scene.terrain
        terrain.env_origins[ids] = curriculum.origins(ids)
        terrain.terrain_levels[ids] = curriculum.levels[ids] + adapter.map.row_offset
        terrain.terrain_types[ids] = curriculum.family_ids[ids] + adapter.map.rings

    adapter._set_origins = fixed_origins
    try:
        for level in range(adapter.map.rows):
            state["level"] = level
            env.reset()
            obs = env.get_observations()
            falls, error = 0, 0.0
            with torch.no_grad():
                for _ in range(args.steps):
                    obs, _, terminated, _, _ = env.step(policy(obs))
                    falls += int(terminated.sum())
                    current = adapter.get_state()
                    velocity = adapter.task.tracking_velocity(current)
                    error += float((velocity[:, :2] - current.command[:, :2]).square().sum(-1).mean())
            print(f"[INFO] level {level}: falls={falls}/{args.num_envs}, "
                  f"planar track mse={error / args.steps:.4f}", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
