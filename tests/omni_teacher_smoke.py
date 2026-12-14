# Copyright (c) 2026-2027 zh
"""
内容：
    全向 PROOF 教师命令空间的轻量冒烟检查：逐族范围、定向比例、环境分配与一步环境推进。

用法：
    python -B tests/omni_teacher_smoke.py --device cuda:1

预算与验收：
    900 个环境、2 个零动作控制步，不启动训练；核对 flat 约占 25% 环境、障碍族定向比例
    0.85–0.9、定向样本只含逐族前向速度、全向样本落在逐族 vy/wz 范围内且奖励有限。
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config.sdog.robocon2027_obstacles import COURSE_FAMILIES, FORWARD_RANGES
from src.config.sdog.sdog_omni_parkour_config import COMMAND_RANGES, FORWARD_FRACTION, omni_robocon2027_config
from src.config.sdog.sdog_supermimic_config import SdogCfg
from src.tasks.locomotion.sdog_supermimic.mdp.commands import sample_commands
from src.tasks.locomotion.sdog_supermimic.mdp.curriculums import CommandCurriculum
from src.tasks.locomotion.sdog_supermimic.mdp.families import terrain_families
from src.tasks.locomotion.sdog_supermimic.mdp.reference_state import HEIGHT, KNEES, POSE
from src.tasks.locomotion.sdog_supermimic.mdp.state_spec import CONTEXT_ORIGIN, CONTEXT_DIM, CONTEXT_RANGES, CONTEXT_TERRAIN_FAMILY
from src.tasks.locomotion.sdog_supermimic.rl.transition_adapter import SdogTransitionAdapter


def check_command_space(cfg) -> None:
    """按逐族上下文抽样，核对定向比例、定向速度与全向范围。"""
    families = terrain_families("robocon")
    curriculum = CommandCurriculum(cfg.commands, COURSE_FAMILIES, families.forward, "cpu")
    per_family = 4000
    context = torch.zeros((len(COURSE_FAMILIES) * per_family, CONTEXT_DIM), device="cpu")
    context[:, CONTEXT_RANGES] = curriculum.range_table.repeat_interleave(per_family, 0)
    family_ids = torch.tensor([families.names.index(name) for name in COURSE_FAMILIES], device="cpu")
    context[:, CONTEXT_TERRAIN_FAMILY] = family_ids.repeat_interleave(per_family).float()
    command, _, _, _, forward = sample_commands(cfg.commands, families, context, torch.zeros(context.shape[0]))
    rows = forward.reshape(len(COURSE_FAMILIES), per_family)
    samples = command.reshape(len(COURSE_FAMILIES), per_family, 3)
    for col, name in enumerate(COURSE_FAMILIES):
        rate = float(rows[col].float().mean())
        assert abs(rate - FORWARD_FRACTION[name]) < 0.02, (name, rate)
        directed = samples[col][rows[col]]
        low, high = FORWARD_RANGES[name]
        assert float(directed[:, 0].min()) >= low - 1e-6, (name, float(directed[:, 0].min()), low)
        assert float(directed[:, 0].max()) <= high + 1e-6, (name, float(directed[:, 0].max()), high)
        assert torch.count_nonzero(directed[:, 1:]) == 0, name
        omni = samples[col][~rows[col]]
        vx, vy, wz = COMMAND_RANGES[name][:2], COMMAND_RANGES[name][2:4], COMMAND_RANGES[name][4:]
        if omni.numel():
            assert float(omni[:, 0].min()) >= vx[0] - 1e-6 and float(omni[:, 0].max()) <= vx[1] + 1e-6, name
            assert float(omni[:, 1].min()) >= vy[0] - 1e-6 and float(omni[:, 1].max()) <= vy[1] + 1e-6, name
            assert float(omni[:, 2].min()) >= wz[0] - 1e-6 and float(omni[:, 2].max()) <= wz[1] + 1e-6, name
    print(f"[OK] command space: {len(COURSE_FAMILIES)} families, directed rates "
          f"{[round(float(value), 3) for value in rows.float().mean(-1)]}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Omni PROOF teacher command-space smoke check.")
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--num-envs", type=int, default=900)
    args = parser.parse_args()
    cfg = omni_robocon2027_config(SdogCfg())
    assert cfg.terrain.mode == "robocon"
    assert tuple(COMMAND_RANGES) == COURSE_FAMILIES, tuple(COMMAND_RANGES)
    assert cfg.to_dict()["reward"]["scales"]["knee_ground_contact"] == -5.0
    check_command_space(cfg)
    env = SdogTransitionAdapter(cfg, device=args.device, num_envs=args.num_envs)
    assert tuple(env.map.family_names) == COURSE_FAMILIES, env.map.family_names
    proportions = dict(zip(COURSE_FAMILIES, env.map.proportions, strict=True))
    assert abs(proportions["flat"] - 0.25) < 1e-6, proportions
    env_families = [env.map.family_names[index] for index in env.terrain_curriculum.family_ids.cpu().tolist()]
    flat_rate = env_families.count("flat") / len(env_families)
    assert abs(flat_rate - 0.25) < 0.01, (flat_rate, len(env_families))
    state = env.reset()
    # 在机身正下方单独降低一个膝点，核对真实奖励系数、净空方向和想象端梯度。
    sample = state.detached_clone()
    physical = sample.physical
    physical[:, KNEES] = 0
    physical[:, KNEES.start + 2] = cfg.terrain.knee_clearance_m - physical[:, HEIGHT.start]
    sample.data.requires_grad_()
    penalty = env.task.dt * env.task.reward_scales["knee_ground_contact"] * env.task._knee_ground(sample)
    torch.testing.assert_close(penalty, torch.full_like(penalty, -0.05), atol=1e-5, rtol=0)
    gradient, = torch.autograd.grad(penalty.sum(), sample.data)
    assert (gradient[:, KNEES.start + 2] > 0).all()
    # 框架下的平地与横梁顶面必须分开，贴地时仍然计入。
    frame = state.detached_clone()
    mask = state.context[:, CONTEXT_TERRAIN_FAMILY] == env.task.families.names.index("frame")
    frame.physical[:, POSE.start:POSE.start + 2] = frame.context[:, CONTEXT_ORIGIN][:, :2]
    frame.physical[:, POSE.start] += 0.02
    frame.physical[:, KNEES] = 0
    xy = frame.physical[:, POSE][:, :2]
    surface = env.task.surface_height(xy)
    assert mask.any() and (surface[mask] > 0.28).all()
    frame.physical[:, HEIGHT.start] = 0.12 - surface
    actual = env.task.base_clearance(frame)[mask]
    torch.testing.assert_close(actual, torch.full_like(actual, 0.12))
    assert not env.task._knee_ground(frame, soft=False)[mask].any()
    frame.physical[:, HEIGHT.start] -= 0.10
    assert env.task._knee_ground(frame, soft=False)[mask].all()
    for _ in range(2):
        result = env.step(torch.zeros((args.num_envs, 12), device=env.device))
        assert result.reward.shape == (args.num_envs,) and torch.isfinite(result.reward).all()
    print(f"[OK] omni env: flat={flat_rate:.3f}, families={tuple(dict.fromkeys(env_families))}", flush=True)


if __name__ == "__main__":
    main()
