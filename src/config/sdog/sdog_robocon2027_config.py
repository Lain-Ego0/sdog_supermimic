# Copyright (c) 2026-2027 zh
"""内容：组合 ROBOCON2027 逐障碍课程的教师地形、逐族速度、规则判据奖励与域随机化配置。"""

from math import pi

from .robocon2027_obstacles import FORWARD_RANGES
from .sdog_parkour_config import ParkourRewardScales
from .sdog_supermimic_config import SdogCfg

# 与 tools/build_robocon2027_course.py 的默认列顺序一致（规则尺寸、单行）。
COURSE_FAMILIES = ("flat", "frame", "wall", "gully", "gully_ramp", "pit", "tires", "stepping", "plank")


def robocon2027_config(source: SdogCfg) -> SdogCfg:
    """原地替换为逐障碍课程配方：XML 规则尺寸地形、入口→出口判据、助跑随机化。"""
    cfg = source
    cfg.terrain.mode = "robocon"
    cfg.terrain.seed = 2027
    cfg.terrain.scale = 1.0
    cfg.terrain.asset_path = "src/assets/terrains/robocon2027_course10.npz"
    cfg.terrain.course_meta_path = "src/assets/terrains/robocon2027_course10_meta.json"
    # 0–8 行为程序化难度，第 9 行为地图 XML 规则几何；课程先易后难。
    cfg.terrain.core_rows, cfg.terrain.num_cols = 10, len(COURSE_FAMILIES)
    cfg.terrain.patch_size_m = (8.0, 8.0)
    cfg.terrain.outer_flat_width_m = 20.0
    cfg.terrain.max_init_level = 0
    cfg.terrain.curriculum = True
    cfg.terrain.use_pit_termination = True
    # 规则判据（逐族通行带 / 触地区 / 出口目标）全部从 course_meta 读取。
    cfg.terrain.use_terrace_termination = True
    cfg.terrain.arrive_exit = True
    cfg.teacher.exteroceptive_dropout = 0.4
    # 障碍课程沿用二阶段命令模式：逐族前向速度 + 小范围 heading 修正。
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
    # 助跑由 adapter 沿进入方向后移出生点；这里只保留小抖动，避免重复随机化。
    cfg.reset.base_offset = {
        "pose_range": {"x": (-0.05, 0.05), "y": (-0.1, 0.1), "z": (0.0, 0.05), "yaw": (-0.1, 0.1)},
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
    # 压低默认步态：实测 0.355 m，名义站姿 0.2634 m；-10 在 0.30 m 处约 -0.013/s，避免 -20 的过蹲。
    cfg.reward.scales.base_height_l2 = -10.0
    # 出口成功终止保留；成功奖励置零：稀疏 +8 会让价值目标被少量事件主导（实测 Loss/value 爆到数百）。
    cfg.reward.scales.course_success = 0.0
    return cfg
