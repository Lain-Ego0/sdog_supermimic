# Copyright (c) 2026-2027 zh
"""
内容：
    ROBOCON2027 障碍课程环境与地形资产的轻量冒烟检查。

用法：
    python -B tests/robocon2027_smoke.py --device cuda:1
    python -B tests/robocon2027_smoke.py --device cuda:1 --checkpoint <teacher>/model_15000.pt

预算与验收：
    2 个环境、8 个零动作控制步，不启动训练；核对观测 45 维、历史 10 帧、高程 162 点、
    特权 285 维、动作 12 维、10 行×9 列课程、逐行判据表、入口随机化与出生高度，且奖励有限。
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config.sdog.sdog_robocon2027_config import COURSE_FAMILIES, robocon2027_config
from src.tasks.locomotion.sdog_supermimic.mdp.families import terrain_families
from src.config.sdog.sdog_supermimic_config import SdogCfg
from src.tasks.locomotion.sdog_supermimic.rl.transition_adapter import SdogTransitionAdapter


def main() -> None:
    parser = argparse.ArgumentParser(description="ROBOCON2027 environment smoke check.")
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--checkpoint", type=Path, default=None)
    args = parser.parse_args()
    cfg = robocon2027_config(SdogCfg())
    env = SdogTransitionAdapter(cfg, device=args.device, num_envs=len(COURSE_FAMILIES))
    assert tuple(env.map.family_names) == COURSE_FAMILIES, env.map.family_names
    assert (env.map.rows, env.map.cols) == (10, len(COURSE_FAMILIES)), (env.map.rows, env.map.cols)
    assert env.task.arrive_exit and env.task.course_columns == COURSE_FAMILIES
    state = env.reset()
    family_ids = terrain_families("robocon").names
    families_present = {env.map.family_names[int(idx)] for idx in env.terrain_curriculum.family_ids}
    assert families_present == set(COURSE_FAMILIES), families_present
    # 判据表按族号索引；出生点必须落在入口后方，斜坡族出生在 z=0.36 的平台上。
    for column, name in enumerate(COURSE_FAMILIES):
        family = family_ids.index(name)
        rows = (env.terrain_curriculum.family_ids == column).nonzero().flatten()
        assert rows.numel() == 1, (name, rows)
        row = int(env.terrain_curriculum.levels[rows[0]])
        assert float(env.task.rules.span[row, family]) >= 0.0
        if env.task.rules.goal_enabled[row, family]:
            assert 0.0 < float(env.task.rules.goal_forward[row, family]) < env.map.size[0] - 3.0
            assert float(env.task.rules.lateral_low[row, family]) <= 0.0
        assert float(env.approach[rows[0]]) >= float(env.task.rules.approach_low[row, family]) - 1e-6
        assert abs(float(env.spawn_offset[rows[0], 0]) - float(env.approach[rows[0]])) < 1e-6
    assert 0.17 < float(env.raw_env.scene.env_origins[COURSE_FAMILIES.index("gully_ramp"), 2]) < 0.37
    assert state.physical.shape == (9, 151), state.physical.shape
    assert env.task.observe(state).shape == (9, 45)
    assert env.task.privileged(state).shape == (9, 285)
    assert env.task.actor_heightmap(state).shape == (9, 162)
    assert env.task.model_input_dim == 411 and env.task.spec.context_dim == 90
    for _ in range(8):
        result = env.step(torch.zeros((9, 12), device=env.device))
        assert result.reward.shape == (9,) and torch.isfinite(result.reward).all()
    print(f"[OK] ROBOCON2027 env: families={env.map.family_names} rows={env.map.rows}", flush=True)
    if args.checkpoint is not None:
        from src.tasks.locomotion.sdog_supermimic.rl.checkpoints import checkpoint_actor

        actor, _ = checkpoint_actor(torch.load(args.checkpoint, map_location="cpu", weights_only=False))
        actor = actor.to(env.device)
        state = env.reset()
        history = env.task.observe(state)[:, None].expand(-1, cfg.env.num_obs_history, -1).contiguous()
        env.set_play_commands((0.4, 0.0, 0.0))
        for _ in range(10):
            with torch.no_grad():
                action = actor(history, env.task.actor_heightmap(state), env.task.actor_mask(state))
            result = env.step(action)
            state = result.next_state
            assert torch.isfinite(action).all() and torch.isfinite(result.reward).all()
            history = torch.cat((history[:, 1:], env.task.observe(state)[:, None]), 1)
        print(f"[OK] checkpoint rollout: {args.checkpoint}", flush=True)
    env.close()


if __name__ == "__main__":
    main()
