# Copyright (c) 2026-2027 zh
"""
内容：
    固定地形族/等级评估 Parkour teacher，输出成功率、失败率与最大位移。

用法：
    python scripts/eval_parkour.py --checkpoint <teacher>/model.pt --output logs/experiments/eval.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import torch

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.tasks.locomotion.sdog_supermimic.rl.checkpoints import checkpoint_actor, load_playback_source
from src.tasks.locomotion.sdog_supermimic.rl.transition_adapter import SdogTransitionAdapter

CROSS_DISTANCE_M = 4.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Fixed-level Parkour teacher evaluation.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--levels", type=int, nargs="+", default=(0, 2, 5, 8))
    parser.add_argument("--families", nargs="+", default=None, help="限定评估的地形族；默认全部。")
    parser.add_argument("--num-envs", type=int, default=32)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0, help="每族每等级重置前的固定随机种子。")
    parser.add_argument("--terrain-asset", type=Path, default=None, help="覆盖检查点快照中的地形资产路径。")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    source = load_playback_source("SDog-SuperMimic-Parkour", args.checkpoint)
    actor, _ = checkpoint_actor(source.checkpoint)
    actor = actor.to(args.device)
    cfg = source.cfg
    cfg.env.num_envs = args.num_envs
    if args.terrain_asset is not None:
        cfg.terrain.asset_path = str(args.terrain_asset.expanduser().resolve())
    cfg.terrain.curriculum = False
    env = SdogTransitionAdapter(cfg, device=args.device, play=True)
    task = env.task
    env.set_play_commands((0.7, 0.0, 0.0))
    families = tuple(dict.fromkeys(env.map.family_names))
    if args.families is not None:
        missing = [name for name in args.families if name not in families]
        if missing:
            raise ValueError(f"Unknown terrain families: {missing}")
        families = tuple(dict.fromkeys(args.families))
    rows = []
    started = time.perf_counter()
    case = 0
    for family in families:
        family_id = env.map.family_names.index(family)
        for level in args.levels:
            torch.manual_seed(args.seed * 100000 + case)
            case += 1
            def fixed(ids):
                curriculum = env.terrain_curriculum
                curriculum.family_ids[ids] = family_id
                curriculum.levels[ids] = level
                terrain = env.raw_env.scene.terrain
                terrain.env_origins[ids] = curriculum.origins(ids)
                terrain.terrain_levels[ids] = level
                terrain.terrain_types[ids] = family_id
            env._set_origins = fixed
            state = env.reset()
            start = task.world_position(state)[:, :2].clone()
            maximum = torch.zeros(args.num_envs, device=env.device)
            failed = torch.zeros(args.num_envs, dtype=torch.bool, device=env.device)
            crossed_step = torch.full((args.num_envs,), -1, dtype=torch.long, device=env.device)
            history = task.observe(state)[:, None].expand(-1, cfg.env.num_obs_history, -1).contiguous()
            for step in range(args.steps):
                with torch.no_grad():
                    action = actor(history, task.actor_heightmap(state), task.actor_mask(state))
                result = env.step(action)
                state = result.next_state
                maximum = torch.maximum(maximum, torch.linalg.norm(task.world_position(state)[:, :2] - start, dim=-1))
                crossed_step[(crossed_step < 0) & (maximum >= CROSS_DISTANCE_M)] = step
                failed |= result.terminated
                history = torch.cat((history[:, 1:], task.observe(state)[:, None]), 1)
            crossed = crossed_step >= 0
            fail_before = failed & ~crossed
            success = crossed & ~fail_before
            rows.append({"family": family, "level": level, "success_rate": float(success.float().mean()),
                         "crossing_rate": float(crossed.float().mean()),
                         "failure_before_cross_rate": float(fail_before.float().mean()),
                         "failure_after_cross_rate": float((failed & crossed).float().mean()),
                         "mean_cross_step_s": float((crossed_step[crossed].float().mean() * 0.02).item())
                         if bool(crossed.any()) else None,
                         "mean_max_distance_m": float(maximum.mean()),
                         "median_max_distance_m": float(maximum.median())})
            print(f"{family:28s} L{level} success={rows[-1]['success_rate']:.3f} "
                  f"cross={rows[-1]['crossing_rate']:.3f} fail_before={rows[-1]['failure_before_cross_rate']:.3f} "
                  f"fail_after={rows[-1]['failure_after_cross_rate']:.3f} "
                  f"dist={rows[-1]['mean_max_distance_m']:.2f}", flush=True)
    env.close()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"checkpoint": str(args.checkpoint), "steps": args.steps,
                                      "num_envs": args.num_envs, "seconds": time.perf_counter() - started,
                                      "rows": rows}, indent=2), encoding="utf-8")
    print(f"wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
