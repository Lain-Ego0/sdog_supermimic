# Copyright (c) 2026-2027 zh
"""内容：在 ROBOCON2027 课程上启用逐族全向速度命令，训练可前后/侧移/偏航的 PROOF 教师。"""

from __future__ import annotations

from .sdog_robocon2027_config import robocon2027_config
from .sdog_supermimic_config import SdogCfg


# 族名 -> (vx_min, vx_max, vy_min, vy_max, wz_min, wz_max)；只用于非定向环境。
COMMAND_RANGES = {
    "flat": (-0.5, 1.0, -0.5, 0.5, -1.0, 1.0),
    "frame": (-0.2, 0.5, -0.3, 0.3, -0.6, 0.6),
    "wall": (-0.2, 0.9, -0.3, 0.3, -0.6, 0.6),
    "gully": (-0.2, 0.8, -0.2, 0.2, -0.4, 0.4),
    "gully_ramp": (-0.2, 0.5, -0.2, 0.2, -0.4, 0.4),
    "pit": (-0.2, 0.6, -0.4, 0.4, -0.6, 0.6),
    "tires": (-0.2, 0.6, -0.4, 0.4, -0.6, 0.6),
    "stepping": (-0.2, 0.55, -0.4, 0.4, -0.6, 0.6),
    "plank": (-0.2, 0.65, -0.2, 0.2, -0.4, 0.4),
}
# 定向环境比例：障碍族以旧教师同分布的前向命令为主，平地主要学习全向运控。
FORWARD_FRACTION = {
    "flat": 0.15,
    "frame": 0.85,
    "wall": 0.9,
    "gully": 0.9,
    "gully_ramp": 0.9,
    "pit": 0.85,
    "tires": 0.85,
    "stepping": 0.85,
    "plank": 0.9,
    # 下列三族不在 10 行×9 列课程资产中，只为共享族表补全命令空间。
    "slalom": 0.15,
    "stepping_w": 0.85,
    "gully_rev": 0.9,
}
# 环境分配比例：平地约占四分之一，其余八族均分。
FAMILY_PROPORTIONS = {
    "flat": 0.25,
    "frame": 0.09375,
    "wall": 0.09375,
    "gully": 0.09375,
    "gully_ramp": 0.09375,
    "pit": 0.09375,
    "tires": 0.09375,
    "stepping": 0.09375,
    "plank": 0.09375,
}


def omni_robocon2027_config(source: SdogCfg) -> SdogCfg:
    """保留 ROBOCON 地形/奖励，加入逐族有符号 vx/vy/wz 与直接偏航命令。"""
    cfg = robocon2027_config(source)
    cfg.commands.family_command_ranges = tuple(COMMAND_RANGES.items())
    cfg.commands.family_forward_fraction = tuple(FORWARD_FRACTION.items())
    cfg.terrain.family_proportions = tuple(FAMILY_PROPORTIONS.items())
    cfg.commands.resampling_time = (4.0, 8.0)
    return cfg
