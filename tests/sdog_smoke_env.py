# Copyright (c) 2026-2027 zh
"""
内容：
    校验 S-Dog 资产的集成结果：结构、可微正运动学与 Mujoco 一致、平地环境可重置可步进。

用法：
    .venv/bin/python -B tests/sdog_smoke_env.py --device cuda:0 --steps 50
"""

import argparse
from pathlib import Path
import sys

import mujoco
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.assets.robots.sdog.sdog_reference import SDOG_XML
from src.config.sdog.sdog_supermimic_config import SdogCfg
from src.tasks.locomotion.sdog_supermimic.mdp.reference_kinematics import SdogKinematics
from src.tasks.locomotion.sdog_supermimic.mdp.reference_rotations import quat_to_mat
from src.tasks.locomotion.sdog_supermimic.mdp.state_spec import FOOT_NAMES, JOINT_NAMES
from src.tasks.locomotion.sdog_supermimic.rl.transition_adapter import make_sdog_supermimic_env


def check_structure() -> None:
    model = mujoco.MjModel.from_xml_path(str(SDOG_XML))
    names = [model.body(i).name for i in range(model.nbody)]
    assert names[0] == "world" and names[1] == "base", names[:3]
    assert model.body_jntnum[1] == 1, "base must own the free joint"
    joint_names = [model.joint(i).name for i in range(model.njnt)]
    assert tuple(joint_names[1:]) == JOINT_NAMES, joint_names[1:]
    for leg in FOOT_NAMES:
        site = model.site(leg)
        assert model.body(model.site_bodyid[site.id]).name == f"{leg}_foot", leg
    model.sensor("root_angmom")
    print(f"[OK] structure: nq={model.nq} nv={model.nv} mass={model.body_mass.sum():.3f} "
          f"sites={[model.site(i).name for i in range(model.nsite)]}")


def check_kinematics(seed: int = 0) -> None:
    model = mujoco.MjModel.from_xml_path(str(SDOG_XML))
    data = mujoco.MjData(model)
    torch.manual_seed(seed)
    batch = 4
    position = torch.zeros(batch, 3)
    quaternion = torch.nn.functional.normalize(torch.randn(batch, 4), dim=-1)
    rotation = quat_to_mat(quaternion)
    velocity = torch.zeros(batch, 3)
    angular = torch.zeros(batch, 3)
    q = torch.zeros(batch, len(JOINT_NAMES))
    q[:, 1::3] = -0.8
    q[:, 2::3] = 1.7
    qd = torch.randn(batch, len(JOINT_NAMES)) * 0.1
    kinematics = SdogKinematics(device="cpu")
    limbs, feet_velocity = kinematics.forward(position, rotation, velocity, angular, q, qd)
    for row in range(batch):
        data.qpos[:3] = 0.0
        data.qpos[3:7] = quaternion[row].numpy()
        for index, name in enumerate(JOINT_NAMES):
            data.qpos[model.jnt_qposadr[model.joint(name).id]] = float(q[row, index])
            data.qvel[model.jnt_dofadr[model.joint(name).id]] = float(qd[row, index])
        mujoco.mj_forward(model, data)
        # 任务约定顺序：四腿大腿、四腿小腿、四足端site，均相对机身原点。
        base = data.xpos[model.body("base").id]
        expected = [data.xpos[model.body(f"{leg}_thigh").id] - base for leg in FOOT_NAMES]
        expected += [data.xpos[model.body(f"{leg}_calf").id] - base for leg in FOOT_NAMES]
        expected += [data.site_xpos[model.site(leg).id] - base for leg in FOOT_NAMES]
        expected = np.stack(expected)
        actual = limbs[row].detach().numpy()
        assert np.allclose(actual, expected, atol=1e-5), np.abs(actual - expected).max()
    print(f"[OK] kinematics matches mujoco for {batch} random base orientations, "
          f"foot velocity shape {tuple(feet_velocity.shape)}")


def check_env(device: str, steps: int) -> None:
    cfg = SdogCfg()
    cfg.env.num_envs = 64
    env = make_sdog_supermimic_env(cfg, device=device)
    try:
        assert tuple(env.robot.joint_names) == JOINT_NAMES
        state = env.reset()
        assert torch.isfinite(state.physical).all()
        generator = torch.Generator(device=env.device).manual_seed(0)
        for _ in range(steps):
            action = torch.rand((env.num_envs, 12), generator=generator, device=env.device) * 2 - 1
            step = env.step(action * 0.3)
            assert torch.isfinite(step.reward).all(), "reward must stay finite"
            assert torch.isfinite(step.final_state.physical).all(), "physical state must stay finite"
        physical = step.final_state.physical
        print(f"[OK] env stepped {steps} control steps: height={physical[:, 0].mean():.3f} m, "
              f"reward_sum={step.reward.sum():.3f}, terminated={int(step.terminated.sum())}, "
              f"truncated={int(step.truncated.sum())}")
        print("[INFO] metrics " + ", ".join(f"{name}={float(value):.4f}" for name, value in env.last_metrics.items()
                                           if name.startswith(("reward/track", "reward/pose", "base_height"))))
    finally:
        env.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--steps", type=int, default=50)
    args = parser.parse_args()
    check_structure()
    check_kinematics()
    check_env(args.device, args.steps)
    print("[OK] sdog asset integration passed")


if __name__ == "__main__":
    main()
