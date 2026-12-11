# Copyright (c) 2026-2027 zh
"""
内容：
    S-Dog 高程教师 Rough/Parkour 环境与检查点播放的轻量冒烟检查。

用法：
    python -B tests/sdog_heightmap_smoke.py --device cuda:1
    python -B tests/sdog_heightmap_smoke.py --device cuda:1 \
        --rough-checkpoint logs/supermimic/sdog_supermimic/<run>/model_10000.pt \
        --parkour-checkpoint logs/supermimic/sdog_supermimic/parkour/<run>/model_10000.pt

预算与验收：
    每个任务2个环境、4个零动作控制步；不启动训练。
    验收：观测45维、历史10帧、高程162点、特权285维、动作12维且全部有限；
    提供检查点时额外验证严格加载与10步确定性播放动作/奖励有限。
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config.sdog.sdog_parkour_config import parkour_config
from src.config.sdog.sdog_supermimic_config import SdogCfg
from src.tasks.locomotion.sdog_supermimic.config.env_cfgs import resolve_sdog_supermimic_cfg
from src.tasks.locomotion.sdog_supermimic.rl.transition_adapter import SdogTransitionAdapter


def check_env(name: str, cfg, device: str, checkpoint: Path | None) -> None:
    """构造环境、执行固定步数并核对任务维度与检查点播放。"""
    env = SdogTransitionAdapter(cfg, device=device, play=True, num_envs=2)
    try:
        state = env.reset()
        assert state.physical.shape == (2, 151), (name, state.physical.shape)
        assert state.memory.shape == (2, 60), (name, state.memory.shape)
        assert env.task.observe(state).shape == (2, 45), name
        assert env.task.privileged(state).shape == (2, 285), name
        assert env.task.actor_heightmap(state).shape == (2, 162), name
        spec = env.task.spec
        assert spec.history_length == 10 and spec.observation_dim * spec.history_length == 450, name
        assert spec.action_dim == 12 and spec.delta_dim == 102 and env.task.model_input_dim == 411, name
        assert spec.context_dim == 90, name
        if name == "Parkour":
            points, velocities = env.task.kinematics.foot_volume_points(
                *env.task.generalized_state(state), env.task.volume_offsets)
            assert points.shape == (2, 16, 3) and torch.isfinite(points).all(), name
            assert velocities.shape == (2, 16, 3) and torch.isfinite(velocities).all(), name
        for _ in range(4):
            result = env.step(torch.zeros((2, 12), device=env.device))
            assert result.reward.shape == (2,) and torch.isfinite(result.reward).all(), name
        print(f"[OK] {name}: env step and observation dimensions")
        if checkpoint is None:
            return
        from src.tasks.locomotion.sdog_supermimic.rl.playback import make_playback

        task_id = "SDog-SuperMimic-" + name
        play_env, policy = make_playback(task_id, checkpoint_file=checkpoint, agent="trained",
                                        num_envs=1, device=device)
        try:
            observations = play_env.get_observations()
            for _ in range(10):
                actions = policy(observations)
                observations, reward, _, _, _ = play_env.step(actions)
                assert torch.isfinite(actions).all() and torch.isfinite(reward).all(), task_id
            assert observations["heightmap"].shape == (1, 162), task_id
            print(f"[OK] {name}: checkpoint playback")
        finally:
            play_env.close()
    finally:
        env.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="S-Dog heightmap teacher smoke check.")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--rough-checkpoint", type=Path)
    parser.add_argument("--parkour-checkpoint", type=Path)
    args = parser.parse_args()
    check_env("Rough", resolve_sdog_supermimic_cfg(SdogCfg(), terrain_mode="rough"), args.device, args.rough_checkpoint)
    check_env("Parkour", parkour_config(SdogCfg()), args.device, args.parkour_checkpoint)


if __name__ == "__main__":
    main()
