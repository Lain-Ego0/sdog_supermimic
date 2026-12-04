# Copyright (c) 2026-2027 zh
"""内容：组合 ROBOCON2027 障碍课程的教师地形、逐族速度、奖励与域随机化配置。"""

from math import pi

from .robocon2027_obstacles import FAMILIES, FORWARD_RANGES
from .sdog_parkour_config import ParkourRewardScales
from .sdog_supermimic_config import SdogCfg


def robocon2027_config(source: SdogCfg) -> SdogCfg:
    """原地替换为障碍课程配方：8 族 ×10 行课程、逐族前向速度、二阶段奖励。"""
    cfg = source
    cfg.terrain.mode = "robocon"
    cfg.terrain.seed = 2027
    cfg.terrain.scale = 1.0
    cfg.terrain.asset_path = "src/assets/terrains/robocon2027.npz"
    cfg.terrain.core_rows, cfg.terrain.num_cols = 10, len(FAMILIES)
    cfg.terrain.patch_size_m = (8.0, 8.0)
    cfg.terrain.outer_flat_width_m = 20.0
    cfg.terrain.max_init_level = 0
    cfg.terrain.curriculum = True
    cfg.terrain.use_pit_termination = True
    # 梅花桩规则：桩阵带内 ≥2 足触地即失败，训练与想象都按该判据终止。
    cfg.terrain.use_terrace_termination = True
    cfg.terrain.terrace_families = ("stepping",)
    cfg.terrain.terrace_band = (1.3, 4.7)
    cfg.teacher.exteroceptive_dropout = 0.4
    # 障碍课程复用二阶段命令模式：逐族前向速度 + 小范围 heading 指令。
    cfg.commands.parkour = True
    cfg.commands.family_forward_speed = tuple(FORWARD_RANGES.items())
    cfg.commands.initial_ranges = ((-0.5, 1.1), (-0.5, 0.5), (-1.5, 1.5))
    cfg.commands.forward_ranges = ((0.3, 0.9), (0.0, 0.0), (-0.3, 0.3))
    cfg.commands.heading_range = (-pi, pi)
    cfg.commands.forward_heading_range = (-0.4, 0.4)
    cfg.commands.zero_velocity_threshold = 0.2
    cfg.commands.resampling_time = (4.0, 6.0)
    cfg.commands.heading_command = True
    cfg.commands.heading_control_stiffness = 0.8
    cfg.commands.rel_heading_envs = 1.0
    cfg.commands.rel_standing_envs = 0.0
    cfg.commands.rel_forward_envs = 0.3
    cfg.commands.zero_probability_start = cfg.commands.zero_probability_end = 0.0
    cfg.commands.stages = []
    cfg.reset.base_offset = {
        "pose_range": {"x": (-0.25, 0.25), "y": (-0.2, 0.2), "z": (0.0, 0.10), "yaw": (-0.3, 0.3)},
        "velocity_range": {},
    }
    cfg.reset.joint_scale_range = (0.7, 1.3)
    cfg.domain_randomization.enabled = True
    cfg.domain_randomization.parkour_enabled = True
    cfg.domain_randomization.friction_range = (0.2, 1.5)
    cfg.domain_randomization.com_range = {axis: (-0.05, 0.05) for axis in ("x", "y", "z")}
    cfg.domain_randomization.base_mass_range = (-1.0, 1.0)
    cfg.domain_randomization.limb_mass_scale_range = (0.8, 1.2)
    cfg.domain_randomization.pd_gain_range = (0.9, 1.1)
    cfg.domain_randomization.joint_friction_range = (0.0, 0.2)
    cfg.domain_randomization.joint_armature_range = (0.0, 0.01)
    cfg.domain_randomization.joint_parameter_mode = "startup"
    cfg.domain_randomization.push_enabled = True
    cfg.domain_randomization.push_interval_s = 10.0
    cfg.domain_randomization.push_velocity_range = {"x": (-0.5, 0.5), "y": (-0.5, 0.5)}
    cfg.reward.scales = ParkourRewardScales()
    return cfg
