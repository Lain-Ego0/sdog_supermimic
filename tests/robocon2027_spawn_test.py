# Copyright (c) 2026-2027 zh
"""
内容：
    ROBOCON2027 出生高度/助跑回归：验证高台补丁按出生点地表取 z，
    入口 z 只写入判据原点，且 gully_rev 不会因入口高台被误判带内触地。

用法：
    .venv/bin/python -B tests/robocon2027_spawn_test.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config.sdog.sdog_robocon2027_config import COURSE_FAMILIES, robocon2027_config
from src.config.sdog.sdog_supermimic_config import SdogCfg
from src.tasks.locomotion.sdog_supermimic.mdp.reference_state import POSE
from src.tasks.locomotion.sdog_supermimic.rl.transition_adapter import SdogTransitionAdapter

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    cfg = robocon2027_config(SdogCfg())
    cfg.terrain.asset_path = "src/assets/terrains/robocon2027_gully_rev_curriculum.npz"
    cfg.terrain.course_meta_path = "src/assets/terrains/robocon2027_gully_rev_curriculum_meta.json"
    env = SdogTransitionAdapter(cfg, device="cpu", num_envs=2)
    try:
        state = env.reset()
        level = env.terrain_curriculum.levels
        column = env.terrain_curriculum.family_ids
        entry_z = env.raw_env.scene.terrain.terrain_origins[level, column][:, 2]
        assert (env.raw_env.scene.env_origins[:, 2] == 0.0).all(), env.raw_env.scene.env_origins[:, 2]
        assert (env.spawn_offset[:, 2] == entry_z).all(), (env.spawn_offset[:, 2], entry_z)
        assert (state.context[:, 16 + 2] == entry_z).all(), state.context[:, 16:19]
        assert not bool(env.task._terrace_contact(state.physical, state.context)[0].any())
        assert not bool(env.task.rule_termination(state).any())
        # 站上 0.18 m 平台时净空相对地板仍为 0.18 m，不能按入口 z 误判触地。
        platform = state.detached_clone()
        platform.physical[:, POSE][:, 0] += 0.8
        assert not bool(env.task._terrace_contact(platform.physical, platform.context)[0].any())
    finally:
        env.close()

    cfg = robocon2027_config(SdogCfg())
    cfg.env.num_envs = len(COURSE_FAMILIES)
    env = SdogTransitionAdapter(cfg, device="cpu", num_envs=len(COURSE_FAMILIES))
    try:
        state = env.reset()
        column = COURSE_FAMILIES.index("gully_ramp")
        row = env.terrain_curriculum.levels[column]
        entry_z = env.raw_env.scene.terrain.terrain_origins[row, column][2]
        assert abs(float(env.raw_env.scene.env_origins[column, 2]) - float(entry_z)) < 1e-6
        assert abs(float(env.spawn_offset[column, 2])) < 1e-6
        assert abs(float(state.context[column, 16 + 2]) - float(entry_z)) < 1e-6
    finally:
        env.close()
    print("[OK] robocon2027 spawn height and run-up")


if __name__ == "__main__":
    main()
