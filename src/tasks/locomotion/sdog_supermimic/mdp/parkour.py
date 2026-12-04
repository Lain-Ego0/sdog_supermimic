# Copyright (c) 2026-2027 zh
"""内容：提供障碍课程地形的乘法关节重置。"""

import torch
from mjlab.envs.mdp.events import resolve_env_ids


def reset_parkour_joints(env, env_ids, scale_range, asset_cfg):
    """沿用上游默认角乘均匀比例、软关节限位及零速度重置。"""
    env_ids = resolve_env_ids(env, env_ids)
    robot = env.scene[asset_cfg.name]
    position = robot.data.default_joint_pos[env_ids][:, asset_cfg.joint_ids].clone()
    position *= torch.empty_like(position).uniform_(*scale_range)
    limits = robot.data.soft_joint_pos_limits[env_ids][:, asset_cfg.joint_ids]
    position = position.clamp(limits[..., 0], limits[..., 1])
    robot.write_joint_state_to_sim(position, torch.zeros_like(position), joint_ids=asset_cfg.joint_ids, env_ids=env_ids)
