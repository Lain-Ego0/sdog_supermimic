# Copyright (c) 2026-2027 zh
"""内容：实现HIM速度采样与heading反馈，真实和想象使用同一命令状态。"""

import torch
from mjlab.utils.lab_api.math import wrap_to_pi

from .state_spec import COMMAND_OVERRIDE, COMMAND_TIMER, CONTEXT_TERRAIN_FAMILY, FORWARD, HEADING_TARGET, STANDING


def sample_commands(cfg, families, context, yaw):
    """按阶段采样命令与航向，二阶段使用互斥仅 x 模式。"""
    bounds = context[:, 19:25].reshape(-1, 3, 2)
    random = torch.rand_like(bounds[..., 0])
    command = bounds[..., 0] + random * (bounds[..., 1] - bounds[..., 0])
    if cfg.parkour:
        family = context[:, CONTEXT_TERRAIN_FAMILY].long()
        heading_table = context.new_tensor([cfg.forward_heading_range if name in families.forward else cfg.heading_range
                                           for name in families.names])
        limits = heading_table[family]
        heading = limits[:, 0] + torch.rand_like(yaw) * (limits[:, 1] - limits[:, 0])
        command = torch.cat((command[:, :2] * (command[:, :2].norm(dim=-1) > cfg.zero_velocity_threshold)[:, None],
                             command[:, 2:]), -1)
        mode = torch.rand_like(yaw)
        standing = mode < cfg.rel_standing_envs
        if cfg.family_forward_fraction:
            # 逐族定向环境比例：该比例的环境只执行逐族前向速度，其余保留全向采样。
            rate = context.new_tensor(
                [dict(cfg.family_forward_fraction)[name] for name in families.names])[family]
            forward = (mode >= cfg.rel_standing_envs) & (mode < cfg.rel_standing_envs + rate)
            speeds = dict(cfg.family_forward_speed)
            speed = context.new_tensor([speeds[name] for name in families.names])[family]
            directed = torch.cat((speed[:, :1] + torch.rand_like(yaw)[:, None] * (speed[:, 1:] - speed[:, :1]),
                                  torch.zeros_like(command[:, 1:])), -1)
        else:
            forward = (mode >= cfg.rel_standing_envs) & (mode < cfg.rel_standing_envs + cfg.rel_forward_envs)
            directed = torch.cat((command[:, :1], torch.zeros_like(command[:, 1:])), -1)
        command = torch.where(forward[:, None], directed, command)
    else:
        heading = cfg.heading_range[0] + torch.rand_like(yaw) * (cfg.heading_range[1] - cfg.heading_range[0])
        standing = torch.rand_like(yaw) <= cfg.rel_standing_envs
        forward = torch.rand_like(yaw) <= cfg.rel_forward_envs
        command = torch.stack((torch.where(forward, command[:, 0].abs().clamp_min(0.3), command[:, 0]),
                               torch.where(forward, torch.zeros_like(yaw), command[:, 1]), command[:, 2]), -1)
    lower, upper = cfg.resampling_time
    timer = lower + (upper - lower) * torch.rand_like(yaw)
    return command, timer, heading, standing, forward


def heading_command(cfg, command, yaw, heading, standing, forward, context):
    """普通阶段用heading反馈覆盖偏航；Parkour定向环境对准航向，全向环境保留采样wz。"""
    error = wrap_to_pi(heading - yaw)
    angular = cfg.heading_control_stiffness * error
    if cfg.parkour:
        bounds = context[:, 19:25].reshape(-1, 3, 2)[:, 2]
        angular = angular.clamp(bounds[:, 0], bounds[:, 1])
        # 仅“正向”环境使用 heading 反馈；全向环境保留采样到的 wz 指令。
        result = torch.where(forward[:, None].bool(),
                             torch.cat((command[:, :2], angular[:, None]), -1), command)
    else:
        angular = angular.clamp(*cfg.initial_ranges[2])
        result = torch.cat((command[:, :2], angular[:, None]), -1)
    return torch.where(standing[:, None].bool(), torch.zeros_like(result), result)


def advance_commands(cfg, families, state, physical, dt):
    """在终点yaw刷新下一决策命令；固定覆盖命令不受heading重写。"""
    memory = state.memory
    sampled, timer, heading, standing, forward = sample_commands(cfg, families, state.context, physical[:, 72])
    expired = memory[:, COMMAND_TIMER] - dt <= 0.0
    command = torch.where(expired[:, None], sampled, state.command)
    timer = torch.where(expired, timer, memory[:, COMMAND_TIMER] - dt)
    heading = torch.where(expired, heading, memory[:, HEADING_TARGET])
    standing = torch.where(expired, standing, memory[:, STANDING].bool())
    forward = torch.where(expired, forward, memory[:, FORWARD].bool())
    command = heading_command(cfg, command, physical[:, 72], heading, standing, forward, state.context)
    command = torch.where(memory[:, COMMAND_OVERRIDE, None].bool(), state.command, command)
    return command, timer, heading, standing, forward
