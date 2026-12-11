# Copyright (c) 2026-2027 zh
"""
内容：
    S-Dog 旧版盲策略任务与旧检查点播放的轻量冒烟检查。

用法：
    python -B tests/sdog_blind_smoke.py --device cuda:1
    python -B tests/sdog_blind_smoke.py --device cuda:1 \
        --rough-checkpoint logs/supermimic/sdog_supermimic/2026-11-28_19-10-38_983514_sdog_rough_baseline/model_20000.pt

预算与验收：
    每个任务2个环境、3个零动作控制步；不启动训练。
    验收：47维观测、129维物理状态、12维动作且奖励有限；
    提供旧检查点时额外验证旧格式严格加载与5步播放动作有限。
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config.sdog.sdog_blind_config import SdogBlindCfg
from src.tasks.locomotion.sdog_supermimic_blind.config.env_cfgs import resolve_sdog_supermimic_cfg
from src.tasks.locomotion.sdog_supermimic_blind.rl.transition_adapter import SdogTransitionAdapter


def check_env(task_id: str, mode: str, device: str, checkpoint: Path | None) -> None:
    cfg = resolve_sdog_supermimic_cfg(SdogBlindCfg(), terrain_mode=mode)
    cfg.env.num_envs = 2
    env = SdogTransitionAdapter(cfg, device=device, play=True)
    try:
        state = env.reset()
        assert state.physical.shape == (2, 129), task_id
        assert env.task.observe(state).shape == (2, 47), task_id
        for _ in range(3):
            result = env.step(torch.zeros((2, 12), device=env.device))
            assert result.reward.shape == (2,) and torch.isfinite(result.reward).all(), task_id
        print(f"[OK] {task_id}: env step dimensions")
        if checkpoint is None:
            return
        from src.tasks.locomotion.sdog_supermimic_blind.rl.playback import make_playback

        play_env, policy = make_playback(task_id, checkpoint_file=checkpoint, agent="trained",
                                        num_envs=1, device=device)
        try:
            observations = play_env.get_observations()
            for _ in range(5):
                actions = policy(observations)
                observations, reward, _, _, _ = play_env.step(actions)
                assert torch.isfinite(actions).all() and torch.isfinite(reward).all(), task_id
            print(f"[OK] {task_id}: legacy checkpoint playback")
        finally:
            play_env.close()
    finally:
        env.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="S-Dog legacy blind task smoke check.")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--rough-checkpoint", type=Path)
    parser.add_argument("--flat-checkpoint", type=Path)
    args = parser.parse_args()
    check_env("SDog-SuperMimic-Rough-Blind", "rough", args.device, args.rough_checkpoint)
    check_env("SDog-SuperMimic-Flat-Blind", "flat", args.device, args.flat_checkpoint)


if __name__ == "__main__":
    main()
